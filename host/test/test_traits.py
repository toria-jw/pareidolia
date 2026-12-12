import numpy as np

from faces.extras.traits import claude_share, final_traits, image_scores, split_points
from faces.models import Masks, Traits


def test_claude_share():
    assert claude_share(0.9) == 72
    assert claude_share(2.0) == 80


def test_split_sums_exactly():
    t = split_points({"energy": 0.3, "warmth": 0.9, "patience": 0.1}, 28)
    assert t.total() == 28
    assert t.warmth > t.energy > t.patience


def test_split_all_zero_scores():
    assert split_points({}, 20).total() == 20


def _object(bgr):
    img = np.full((200, 200, 3), bgr, np.uint8)
    body = np.zeros((200, 200), bool); body[20:180, 20:180] = True
    eye = np.zeros_like(body); eye[60:80, 60:80] = True
    img[eye] = 0
    return img, Masks(body, {"eye_l": eye, "eye_r": np.roll(eye, 60, axis=1)})


def test_red_object_is_warmer_and_livelier_than_grey():
    red, grey = image_scores(*_object((30, 30, 220))), image_scores(*_object((128, 128, 128)))
    assert red["warmth"] > 0.9 and abs(grey["warmth"] - 0.5) < 0.05
    assert red["energy"] > grey["energy"]
    assert all(0 <= v <= 1 for v in red.values())


def test_final_traits_add_to_100_even_if_claude_miscounts():
    mine, image = final_traits(Traits(energy=50, warmth=50), 0.5, {"mischief": 1.0})
    assert mine.total() == 40 and image.total() == 60 and image.mischief == 60
