"""App state machine with a fake device, camera and pipeline (no hardware, no claude)."""
import asyncio
import json
import random
from pathlib import Path

import numpy as np

from faces import camera, config, main, pipeline
from faces.models import (Button, Clip, Developed, Failure, FindResult, Motion, Press, Traits,
                          Turn)


class FakeDevice:
    def __init__(self):
        self.shown, self.tones, self.lights, self.clears = [], [], [], 0
        self.timeouts = 0  # this many shows raise TimeoutError first

    async def show(self, frame, full=False):
        if self.timeouts:
            self.timeouts -= 1
            raise TimeoutError("no ACK")
        self.shown.append((frame.copy(), full))

    async def clear(self):
        self.clears += 1

    async def tone(self, hz, ms):
        self.tones.append((hz, ms))

    async def tune(self, notes):
        self.tones.append(notes)

    async def light(self, mode):
        self.lights.append(mode)

    async def events(self):
        return
        yield


def fake_face(name="bob", warmth=0, patience=0):
    clips = {c: Clip(c, tuple(np.full((config.SPRITE_H, config.SPRITE_W), i % 2 == 0)
                              for i in range(n))) for c, n in config.CLIPS.items()}
    found = FindResult(True, 0.9, "mug", 0.9, None, (), Traits(warmth=warmth, patience=patience), name)
    return Developed(found, clips, Path("/tmp"), found.claude_traits)


def photo():
    return np.full((480, 640, 3), 128, np.uint8)


def run(coro):
    return asyncio.run(coro)


def test_click_develops_a_face(monkeypatch):
    monkeypatch.setattr(camera, "capture", photo)
    monkeypatch.setattr(pipeline, "run", lambda img: fake_face())

    async def go():
        app = main.App(FakeDevice(), random.Random(0))
        app.show_face(fake_face("old"))
        await app.handle(Press(Button.CAMERA, True))  # click: photo
        assert app.developing and app.device.tones == [main.SHUTTER]
        await app.handle(Press(Button.CAMERA, False))  # release does nothing
        app.next_frame(0)
        assert app.face.found.name == "old"  # the old face stays up
        await app.develop_task
        return app

    app = run(go())
    assert not app.developing and app.face.found.name == "bob" and app.clip == "happy"
    assert app.device.tones == [main.SHUTTER, main.NEW_FACE]


def test_no_face_beeps_and_returns_to_last_face(monkeypatch):
    monkeypatch.setattr(camera, "capture", photo)
    monkeypatch.setattr(pipeline, "run", lambda img: Failure("no_face"))

    async def go():
        app = main.App(FakeDevice())
        app.show_face(fake_face())
        await app.handle(Press(Button.CAMERA, True))
        await app.develop_task
        return app

    app = run(go())
    assert app.face and app.device.tones == [main.SHUTTER, main.NO_FACE]


def test_no_face_and_nothing_saved_goes_blank(monkeypatch):
    monkeypatch.setattr(camera, "capture", photo)
    monkeypatch.setattr(pipeline, "run", lambda img: Failure("no_face"))

    async def go():
        app = main.App(FakeDevice())
        await app.handle(Press(Button.CAMERA, True))
        await app.develop_task
        confused = [app.next_frame(0)[0] for _ in range(main.CONFUSED_FRAMES)]
        frame, _ = app.next_frame(0)
        return app, confused, frame

    app, confused, frame = run(go())
    assert app.face is None and all(f.any() for f in confused) and not frame.any()


def test_latest_face_skips_non_faces_and_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path)
    assert main.latest_face() is None
    d = tmp_path / "20990101-000000"
    d.mkdir()
    (d / "photo.jpg").write_bytes(b"")
    f = fake_face().found
    (d / "find.json").write_text(json.dumps({**f.to_dict(), "is_face": False}))
    assert main.latest_face() is None


def test_camera_ignored_while_developing(monkeypatch):
    async def go():
        app = main.App(FakeDevice())
        app.developing = True
        await app.handle(Press(Button.CAMERA, True))
        return app

    app = run(go())
    assert app.develop_task is None and app.device.tones == []


def test_turning_the_encoder_pokes():
    async def go():
        app = main.App(FakeDevice(), random.Random(0))
        app.show_face(fake_face("a", warmth=50, patience=50))
        app.frame_i = 3
        await app.handle(Turn(-1))  # either direction
        assert app.clip == "jolt" and app.frame_i == 0  # a poke shows the jolt clip
        assert app.device.tones == [main.POKED]
        assert app.state.pokes_total == 1
        app.frame_i = 2
        await app.handle(Turn(3))  # same spin: one poke, and the reaction keeps playing
        assert app.state.pokes_total == 1 and app.frame_i == 2
        app._poke_until = 0.0  # cooldown over
        await app.handle(Turn(1))
        assert app.state.pokes_total == 2
        await app.handle(Motion((0, 0, 1), (0, 0, 0)))  # resting: not a jolt
        assert app.state.pokes_total == 2

    run(go())


def test_clip_ends_then_idles():
    async def go():
        app = main.App(FakeDevice(), random.Random(0))
        app.show_face(fake_face())
        app.clip = "wink"
        for _ in range(config.CLIPS["wink"]):
            app.next_frame(0.1)
        app.next_frame(0.1)
        return app

    app = run(go())
    assert app.frame_i == 1 and app.clip in config.CLIPS


def test_player_skips_repeats_and_full_refreshes_periodically():
    async def go():
        dev = FakeDevice()
        p = main.Player(dev)
        a = np.zeros((config.SCREEN_H, config.SCREEN_W), bool)
        b = a.copy(); b[0, 0] = True
        await p.show(a, full_every=2)
        await p.show(a, full_every=2)  # same: skipped
        for f in (b, a, b):
            await p.show(f, full_every=2)
        return [full for _, full in dev.shown]

    assert run(go()) == [True, False, False, True]


def test_panel_is_reset_at_start_and_for_every_new_face():
    async def go():
        app = main.App(FakeDevice())
        seen = []
        for name in (None, "a", "b"):
            if name:
                app.show_face(fake_face(name))
            for _ in range(2):  # the second frame must not reset again
                await app.player.show(app.next_frame(0)[0])
            seen.append(app.device.clears)
        return seen

    assert run(go()) == [1, 2, 3]


def test_display_survives_a_lost_ack():
    async def go():
        dev = FakeDevice()
        dev.timeouts = 1
        app = main.App(dev)
        task = asyncio.create_task(app.display())
        await asyncio.sleep(0.7)  # first frame times out, the next one is sent
        task.cancel()
        return dev

    assert len(run(go()).shown) == 1


def test_load_face_from_a_sample():
    sample = config.SAMPLES_DIR / "IMG_0350.jpg"
    face = main.latest_face(str(sample))
    assert face is not None and set(face.clips) == set(config.CLIPS)


def test_resting_motion_does_not_wake_the_display():
    async def go():
        app = main.App(FakeDevice())
        app.changed.clear()
        await app.handle(Motion((0, 0, 1), (0, 0, 0)))
        return app.changed.is_set()

    assert run(go()) is False


def test_photo_fades_out_then_shows_dots_while_developing(monkeypatch):
    monkeypatch.setattr(camera, "capture", photo)
    gate = asyncio.Event()

    async def slow_run(img):
        await gate.wait()
        return fake_face("new")

    async def go():
        app = main.App(FakeDevice())
        app.show_face(fake_face("old"))
        monkeypatch.setattr(pipeline, "run", lambda img: asyncio.run_coroutine_threadsafe(slow_run(img), loop).result())
        await app.handle(Press(Button.CAMERA, True))
        frames = [app.next_frame(0)[0] for _ in range(main.FADE_FRAMES + 2)]
        overlay = app.overlay
        gate.set()
        await app.develop_task
        await asyncio.sleep(0)
        return app, frames, overlay

    loop = None

    async def outer():
        nonlocal loop
        loop = asyncio.get_running_loop()
        return await go()

    app, frames, overlay = asyncio.run(outer())
    assert not frames[main.FADE_FRAMES - 1].any()  # faded to white
    assert overlay == "dots" and frames[-1].any()  # dots while developing
    assert app.overlay is None and app.clip == "happy"
    assert app.device.lights[:2] == [main.HeartMode.OFF, main.HeartMode.DIM]
    assert app.device.lights[-1] == main.HeartMode.BREATHE


def test_moods_pick_their_own_sound_and_light():
    async def go():
        app = main.App(FakeDevice(), random.Random(0))
        app.show_face(fake_face())  # patience 0: annoyed on the 1st poke, angry on the 2nd
        await app.handle(Turn(1))
        first = (app.clip, app.device.tones[-1])
        app._poke_until = 0.0
        await app.handle(Turn(1))
        second = (app.clip, app.device.tones[-1])
        app._jolt_until = 0.0
        await app.handle(Motion((0, 0, 3), (0, 0, 0)))
        third = (app.clip, app.device.tones[-1])
        await asyncio.sleep(0)
        return first, second, third, app.device.lights

    first, second, third, lights = run(go())
    assert first == ("annoyed", main.ANNOYED) and second == ("angry", main.ANGRY)
    assert third == ("surprised", main.STARTLED)
    assert lights == [main.HeartMode.BLINK, main.HeartMode.BEAT160, main.HeartMode.BEAT60]


def test_eep_once_it_calms_down():
    async def go():
        app = main.App(FakeDevice(), random.Random(0))
        app.show_face(fake_face())
        await app.handle(Turn(1))  # annoyed
        app.next_frame(1000)  # long enough to calm down completely
        await asyncio.sleep(0)
        app.next_frame(1)
        await asyncio.sleep(0)
        return app.device.tones

    assert run(go()) == [main.ANNOYED, main.CALMED]


def test_upright_press_scans_instead_of_shooting(monkeypatch):
    monkeypatch.setattr(camera, "capture", photo)
    monkeypatch.setattr(config, "UPRIGHT_CHECK", True)

    async def go():
        app = main.App(FakeDevice())
        app.show_face(fake_face())
        axis = [0, 0, 0]
        axis[config.UPRIGHT_AXIS] = 1
        await app.handle(Motion(tuple(axis), (0, 0, 0)))
        await app.handle(Press(Button.CAMERA, True))
        frames = [app.next_frame(0)[0] for _ in range(main.SCAN_FRAMES + 1)]
        return app, frames

    app, frames = run(go())
    assert app.develop_task is None and app.device.tones == []
    assert app.overlay is None and frames[0][:3].all()  # the scan line starts at the top


def test_switch_on_flashes_black_then_white():
    app = main.App(FakeDevice())
    app.show_face(fake_face())
    app.set_overlay("flash")
    frames = [app.next_frame(0)[0] for _ in range(3)]
    assert frames[0].all() and not frames[1].any() and app.overlay is None
