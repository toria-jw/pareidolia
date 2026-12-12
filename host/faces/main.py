"""The handheld app.

python -m faces.main          # device with firmware/face_terminal
python -m faces.main --sim    # laptop window + webcam (keys: see SimDevice)

camera button          take a photo; the new face appears once developed (~30 s)
turn encoder / jolt    the face reacts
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
from .screen import blank, place

SHUTTER = (1600, 60) # hz, ms
NO_FACE = (220, 400)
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

    def show_face(self, face: Developed) -> None:
        self.face, self.state = face, FaceState()
        self.clip, self.frame_i = "idle", 0
        self.player.reset()
        self.changed.set()

    # --- input ---------------------------------------------------------------------
    async def handle(self, ev: Event) -> None:
        if isinstance(ev, Motion) and reactions.to_stimulus(ev) is None:
            return
        if isinstance(ev, Press) and ev.button is Button.CAMERA:
            if ev.down and not self.developing:
                await self.shutter()
        elif isinstance(ev, Motion) and time.monotonic() < self._jolt_until:
            pass
        elif isinstance(ev, Turn) and time.monotonic() < self._poke_until:
            return
        elif self.face and (stim := reactions.to_stimulus(ev)) is not None:
            if isinstance(ev, Motion):
                self._jolt_until = time.monotonic() + config.JOLT_COOLDOWN_S
            else:
                self._poke_until = time.monotonic() + config.POKE_COOLDOWN_S
            self.clip, self.state = reactions.react(stim, self.face.traits, self.state, self.rng)
            self.frame_i = 0
        self.changed.set()

    async def shutter(self) -> None:
        try:
            photo = await asyncio.to_thread(camera.capture)
        except RuntimeError as e:
            print(e)
            await self.device.tone(*NO_FACE)
            return
        self.developing = True
        await self.device.tone(*SHUTTER)
        self.develop_task = asyncio.create_task(self.develop(photo))

    async def develop(self, photo: np.ndarray) -> None:
        try:
            result = await asyncio.to_thread(pipeline.run, photo)
        except Exception as e: # never kill the app
            print(f"develop failed: {type(e).__name__}: {e}")
            result = None
        self.developing = False
        if isinstance(result, Developed):
            print(f"{result.found.name} -> {result.capture_dir}")
            self.show_face(result)
        else:
            if result is not None:
                print(f"no face: {result.reason}")
            await self.device.tone(*NO_FACE)

    # --- output --------------------------------------------------------------------
    def next_frame(self, dt: float) -> tuple[np.ndarray, float]:
        """(frame, seconds until the next one)."""
        if self.face:
            return self._face_frame(self.face, dt), config.FRAME_INTERVAL_S
        return BLANK, 0.5

    def _face_frame(self, face: Developed, dt: float) -> np.ndarray:
        self.state = reactions.decay(self.state, face.traits, dt)
        frames = face.clips[self.clip].frames
        if self.frame_i >= len(frames):
            self.clip, self.frame_i = reactions.idle(face.traits, self.rng), 0
            frames = face.clips[self.clip].frames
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
