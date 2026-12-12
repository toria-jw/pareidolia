import numpy as np

from faces import config
from faces.models import Masks
from faces.stages import animate, checks, stylize


def _masks(eye_r_size=10):
    body = np.zeros((200, 200), bool); body[20:180, 20:180] = True
    def sq(x, y, r):
        m = np.zeros_like(body); m[y - r:y + r, x - r:x + r] = True; return m
    return Masks(body, {"eye_l": sq(70, 70, 10), "eye_r": sq(130, 70, eye_r_size), "mouth": sq(100, 140, 15)})


def test_dither_is_stable_and_ordered():
    tone = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    a, b = stylize.ordered_dither(tone), stylize.ordered_dither(tone.copy())
    assert (a == b).all()
    assert a[:8].mean() > a[-8:].mean() # darker tones -> more black


def test_checks():
    assert checks.problems(_masks()) == []
    assert "eyes differ too much in size" in checks.problems(_masks(eye_r_size=30))


def test_every_clip_has_its_frame_count():
    for name, n in config.CLIPS.items():
        assert len(animate.poses(name, n)) == n


def test_animate_end_to_end():
    img = np.full((200, 200, 3), 150, np.uint8)
    m = _masks()
    for f in m.features.values():
        img[f] = 30
    layers = stylize.stylize(img, m, stylize.Params())
    clips = animate.animate(layers, None)
    assert set(clips) == set(config.CLIPS)
    assert clips["blink"].frames[0].shape == (config.SPRITE_H, config.SPRITE_W)


def test_straighten_levels_tilted_eyes():
    import cv2
    m = _masks()
    rot = cv2.getRotationMatrix2D((100, 100), -15, 1.0) # tilt the whole face 15 degrees
    turn = lambda a: cv2.warpAffine(a.astype(np.uint8), rot, (200, 200), flags=cv2.INTER_NEAREST) > 0
    tilted = Masks(turn(m.body), {n: turn(v) for n, v in m.features.items()})
    assert abs(stylize.eye_tilt(tilted)) > 10
    img = np.full((200, 200, 3), 150, np.uint8)
    _, fixed = stylize.straighten(img, tilted, 35)
    assert abs(stylize.eye_tilt(fixed)) < 2
