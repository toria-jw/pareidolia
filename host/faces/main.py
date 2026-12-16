"""The handheld app.

python -m faces.main          # device with firmware/face_terminal
python -m faces.main --sim    # laptop window + webcam (keys: see SimDevice)

camera button          take a photo; the new face appears once developed (~30 s)
turn encoder / jolt    the face reacts

What each moment looks, sounds and lights like (design: docs/interaction):
switch on      "hmm?" (firmware WAKE), black-white flash, heart flashes
face alive     no sound, the face idles, heart breathes
photo taken    squeak, the face dissolves to white, heart off
processing     no sound, dots, heart dim
new face       music box, the new face is happy, heart breathes
no face found  bubbling, ?_? face, heart blinks
poked          "huh?", jolt, heart beats 60
annoyed        growl, annoyed face, heart blinks
angry          yawn and stretch, angry face, heart beats 160
startled       pop + giggle, surprised, heart beats 60
calms down     "eep!", back to idling, heart breathes
held upright   (UPRIGHT_CHECK) no sound, the photo with a scan line, heart off
"""
from __future__ import annotations

import argparse
import asyncio
import random
import time
from pathlib import Path

import numpy as np

from . import camera, config, pipeline, reactions, store
from .device import Device, SerialDevice, SimDevice
from .models import Button, Developed, Event, FaceState, Motion, Press, Turn
from .player import Player
from .protocol import HeartMode
from .screen import black, blank, confused_frames, dissolve, dots, photo_frame, place, scan

# tunes for the speaker: (hz, ms) notes, 0 Hz = rest, at most protocol.TUNE_MAX_NOTES
SHUTTER = ((1200, 60), (1800, 90)) # photo taken: squeak
NO_FACE = ((520, 18), (830, 18), (0, 70), (780, 18), (1250, 18), (0, 60), (440, 18), (700, 18),
           (0, 80), (900, 18), (1440, 18), (0, 60), (600, 18), (960, 18)) # bubbling
NEW_FACE = ((1047, 110), (0, 20), (1319, 110), (0, 20), (1568, 110), (0, 20), (2093, 260)) # music box
POKED = ((250, 60), (0, 10), (260, 60), (300, 40), (350, 40), (400, 40), (430, 60)) # "huh?"
ANNOYED = ((95, 45), (0, 12), (90, 45), (0, 12), (100, 45), (0, 12), (85, 70)) # growl
ANGRY = ((300, 80), (350, 80), (420, 80), (500, 120), (450, 100), (380, 100), (300, 160)) # yawn and stretch
STARTLED = ((900, 20), (500, 20), (250, 20), (0, 60), (1300, 50), (0, 40), (1400, 50), (0, 40),
            (1500, 50), (0, 40), (1650, 70)) # pop + giggle
CALMED = ((520, 30), (900, 40), (1150, 60), (1000, 60)) # "eep!"
# switch on ("hmm?") is played by the firmware itself: WAKE in sound.cpp

FADE_FRAMES = 5 # photo taken: the face dissolves to white
CONFUSED_FRAMES = 10 # ?_? stays ~4 s, then back to the last face
SCAN_FRAMES = 6
BLANK = blank()


def load_face(path: Path) -> Developed | None:
    """Rebuild a capture folder or sample without claude. None if it has no usable face."""
    if store.is_capture(path):
        if not pipeline.confident_face(store.read_find(path)):
            return None
    elif not store.is_sample(path):
        return None
    image, found, hints, strokes = store.load_any(path)
    if not pipeline.confident_face(found):
        return None
    params = store.read_params(path) if path.is_dir() else None
    try:
        draft = pipeline.develop(image, found, hints, strokes, params)
    except pipeline.FaceProblems:
        return None
    return Developed(found, draft.clips, path, draft.traits)


def latest_face(want: str | None = None) -> Developed | None:
    """Newest capture with a face. `want`: a path, or a folder / face name to match."""
    if want and Path(want).exists():
        return load_face(Path(want).resolve())
    for path in store.captures():
        try:
            if want and not _matches(path, want):
                continue
            if face := load_face(path):
                return face
        except Exception as e:
            print(f"skipping {path.name}: {type(e).__name__}: {e}")
    return None


def _matches(path: Path, want: str) -> bool:
    if path.name == want:
        return True
    try:
        return store.read_find(path).name.lower() == want.lower()
    except (OSError, ValueError, KeyError):
        return False


class App:
    """What the screen shows. Runs on one asyncio thread."""

    def __init__(self, device: Device, rng: random.Random | None = None) -> None:
        self.device = device
        self.player = Player(device)
        self.rng = rng or random.Random()
        self.developing = False
        self.face: Developed | None = None # None = white screen
        self.state = FaceState()
        self.clip, self.frame_i = "idle", 0
        self.changed = asyncio.Event() # wakes the display loop early
        self._jolt_until = 0.0
        self._poke_until = 0.0
        self.develop_task: asyncio.Task | None = None
        # a whole-screen animation instead of the face: flash | fadeout | dots | confused | scan
        self.overlay: str | None = None
        self.overlay_i = 0
        self._fade_from = BLANK
        self._scan_photo: np.ndarray | None = None
        self._reacting = False # a reaction clip is playing; the heart goes back to breathing after
        self._upset = False # was annoyed or angry; "eep!" once it has calmed down
        self._gravity: tuple[float, float, float] | None = None
        self._light: HeartMode | None = None
        self._tasks: set[asyncio.Task] = set()

    def show_face(self, face: Developed, clip: str = "idle") -> None:
        self.face, self.state = face, FaceState()
        self.clip, self.frame_i = clip, 0
        self._reacting = self._upset = False
        self.player.reset()
        self.changed.set()

    def set_overlay(self, name: str | None) -> None:
        self.overlay, self.overlay_i = name, 0
        self.changed.set()

    # --- sound and light -------------------------------------------------------------
    async def _tune(self, notes: tuple[tuple[int, int], ...]) -> None:
        try:
            await self.device.tune(notes)
        except TimeoutError as e: # a lost sound never stops the face
            print(f"{e}; tune dropped")

    def light(self, mode: HeartMode) -> None:
        """Set the heart LED; sent in the background, only when it changes."""
        if mode is self._light:
            return
        self._light = mode
        self._spawn(self._send_light(mode))

    async def _send_light(self, mode: HeartMode) -> None:
        try:
            await self.device.light(mode)
        except TimeoutError as e:
            print(f"{e}; heart light not set")

    def _spawn(self, coro) -> None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError: # no event loop (tests calling next_frame directly)
            coro.close()
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # --- input ---------------------------------------------------------------------
    async def handle(self, ev: Event) -> None:
        if isinstance(ev, Motion):
            self._gravity = ev.accel_g
        if isinstance(ev, Motion) and reactions.to_stimulus(ev) is None:
            return
        if isinstance(ev, Press) and ev.button is Button.CAMERA:
            if ev.down and not self.developing and self.overlay != "scan":
                await self.shutter()
        elif isinstance(ev, Motion) and time.monotonic() < self._jolt_until:
            pass
        elif isinstance(ev, Turn) and time.monotonic() < self._poke_until:
            return
        elif self.overlay: # photo, processing or ?_? on screen: the face isn't there to react
            pass
        elif self.face and (stim := reactions.to_stimulus(ev)) is not None:
            if isinstance(ev, Motion):
                self._jolt_until = time.monotonic() + config.JOLT_COOLDOWN_S
            else:
                self._poke_until = time.monotonic() + config.POKE_COOLDOWN_S
            clip, self.state = reactions.react(stim, self.face.traits, self.state, self.rng)
            self.clip, notes, heart = self._reaction(ev, clip)
            self.frame_i = 0
            self._reacting = True
            self.light(heart)
            await self._tune(notes)
        self.changed.set()

    def _reaction(self, ev: Event, clip: str) -> tuple[str, tuple[tuple[int, int], ...], HeartMode]:
        """Mood clip -> (clip shown, tune, heart)."""
        if isinstance(ev, Motion):
            return "surprised", STARTLED, HeartMode.BEAT60
        if clip in ("annoyed", "angry"):
            self._upset = True
            return (clip, ANNOYED, HeartMode.BLINK) if clip == "annoyed" else (clip, ANGRY, HeartMode.BEAT160)
        return "jolt", POKED, HeartMode.BEAT60

    def _upright(self) -> bool:
        g = self._gravity
        return config.UPRIGHT_CHECK and g is not None and abs(g[config.UPRIGHT_AXIS]) > config.UPRIGHT_G

    async def shutter(self) -> None:
        try:
            photo = await asyncio.to_thread(camera.capture)
        except RuntimeError as e:
            print(e)
            await self.no_face()
            return
        if self._upright(): # no photo: scan, and wait for it to be turned
            self._scan_photo = photo_frame(photo)
            self.set_overlay("scan")
            self.light(HeartMode.OFF)
            return
        self.developing = True
        self._fade_from = self._face_on_screen()
        self.set_overlay("fadeout")
        self.light(HeartMode.OFF)
        await self._tune(SHUTTER)
        self.develop_task = asyncio.create_task(self.develop(photo))

    async def no_face(self) -> None:
        self.set_overlay("confused")
        self.light(HeartMode.BLINK)
        await self._tune(NO_FACE)

    async def develop(self, photo: np.ndarray) -> None:
        try:
            result = await asyncio.to_thread(pipeline.run, photo)
        except Exception as e: # never kill the app
            print(f"develop failed: {type(e).__name__}: {e}")
            result = None
        self.developing = False
        if isinstance(result, Developed):
            print(f"{result.found.name} -> {result.capture_dir}")
            self.set_overlay(None)
            self.show_face(result, clip="happy")
            self.light(HeartMode.BREATHE)
            await self._tune(NEW_FACE)
        else:
            if result is not None:
                print(f"no face: {result.reason}")
            await self.no_face()

    # --- output --------------------------------------------------------------------
    def next_frame(self, dt: float) -> tuple[np.ndarray, float]:
        """(frame, seconds until the next one)."""
        if self.overlay and (frame := self._overlay_frame()) is not None:
            return frame, config.FRAME_INTERVAL_S
        if self.face:
            return self._face_frame(self.face, dt), config.FRAME_INTERVAL_S
        return BLANK, 0.5

    def _overlay_frame(self) -> np.ndarray | None:
        """The overlay's next frame; None once it's over (the face comes back)."""
        i, o = self.overlay_i, self.overlay
        self.overlay_i += 1
        if o == "flash" and i < 2:
            return black() if i == 0 else BLANK
        if o == "fadeout":
            if i < FADE_FRAMES:
                return dissolve(self._fade_from, BLANK, (i + 1) / FADE_FRAMES)
            self.overlay, self.overlay_i, o, i = "dots", 1, "dots", 0
            self.light(HeartMode.DIM)
        if o == "dots" and self.developing:
            return dots(i % 4)
        if o == "confused" and i < CONFUSED_FRAMES:
            frames = confused_frames()
            return frames[i % len(frames)]
        if o == "scan" and i < SCAN_FRAMES and self._scan_photo is not None:
            return scan(self._scan_photo, i * 50 % config.SCREEN_H)
        self.overlay = None
        self.light(HeartMode.BREATHE if self.face else HeartMode.DIM)
        return None

    def _face_on_screen(self) -> np.ndarray:
        if not self.face:
            return BLANK
        frames = self.face.clips[self.clip].frames
        return place(frames[min(max(self.frame_i - 1, 0), len(frames) - 1)])

    def _face_frame(self, face: Developed, dt: float) -> np.ndarray:
        self.state = reactions.decay(self.state, face.traits, dt)
        if self._upset and self.state.annoyance == 0:
            self._upset = False
            self._spawn(self._tune(CALMED))
            self.light(HeartMode.BREATHE)
        frames = face.clips[self.clip].frames
        if self.frame_i >= len(frames):
            self.clip, self.frame_i = reactions.idle(face.traits, self.rng), 0
            frames = face.clips[self.clip].frames
            if self._reacting:
                self._reacting = False
                self.light(HeartMode.BREATHE)
        frame = place(frames[self.frame_i])
        self.frame_i += 1
        return frame

    async def display(self) -> None:
        last = time.monotonic()
        while True:
            self.changed.clear() # clear first, so an input during the refresh still wakes the wait
            now = time.monotonic()
            frame, wait = self.next_frame(now - last)
            last = now
            try:
                await self.player.show(frame)
            except TimeoutError as e: # the next frame resends the whole screen
                print(f"{e}; resending")
            left = wait - (time.monotonic() - now)
            if left > 0:
                try:
                    await asyncio.wait_for(self.changed.wait(), left)
                except asyncio.TimeoutError:
                    pass

    async def inputs(self) -> None:
        async for ev in self.device.events():
            await self.handle(ev)


async def run(sim: bool, face_name: str | None = None) -> None:
    device: Device = SimDevice() if sim else SerialDevice()
    print(f"connected: {getattr(device, 'port', 'simulator')}")
    app = App(device)
    face_name = face_name or (str(config.DEFAULT_FACE) if config.DEFAULT_FACE else None)
    print(f"loading {face_name}..." if face_name else "loading the last saved face...")
    if face := await asyncio.to_thread(latest_face, face_name):
        print(f"showing {face.found.name} ({face.capture_dir.name})")
        app.show_face(face)
    elif face_name:
        print(f"no usable face called {face_name!r} in {config.CAPTURES_DIR}: white screen")
    else:
        print("no saved face yet: white screen until the first photo")
    app.set_overlay("flash") # switch on: black, white, then the face
    # inputs ends when the device is unplugged (raises) or the simulator closes
    tasks = [asyncio.create_task(app.inputs()), asyncio.create_task(app.display())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            t.result() # re-raise
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try: # leave the panel white; fails at once if the device was unplugged
            await asyncio.wait_for(device.clear(), 12)
        except (Exception, asyncio.CancelledError) as e:
            print(f"screen not cleared: {type(e).__name__}")
        camera.close()
        device.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true", help="use the simulator instead of the device")
    parser.add_argument("--face", help="saved face to show: name (Fuzzlo), capture folder "
                        "(20261125-163615) or a capture/sample path; default: config.DEFAULT_FACE")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.sim, args.face))
    except KeyboardInterrupt:
        pass
    except ConnectionError as e:
        raise SystemExit(f"{e} (or it lost power: a motor or servo drawing too much?)")


if __name__ == "__main__":
    main()
