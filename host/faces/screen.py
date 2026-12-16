"""Screen frames: SCREEN_H x SCREEN_W bool, True = black."""
from __future__ import annotations

import cv2
import numpy as np

from . import config

PAPER_BGR = (214, 224, 226)
INK_BGR = (40, 34, 34)


def blank() -> np.ndarray:
    return np.zeros((config.SCREEN_H, config.SCREEN_W), bool)


def place(sprite: np.ndarray) -> np.ndarray:
    screen = blank()
    y = (config.SCREEN_H - sprite.shape[0]) // 2
    x = (config.SCREEN_W - sprite.shape[1]) // 2
    screen[y:y + sprite.shape[0], x:x + sprite.shape[1]] = sprite
    return screen


def pack_rows(frame: np.ndarray) -> list[bytes]:
    """One packed byte string per row, MSB = leftmost pixel."""
    assert frame.shape == (config.SCREEN_H, config.SCREEN_W)
    return [row.tobytes() for row in np.packbits(frame, axis=1)]


def render_eink(frame: np.ndarray, scale: int = 2) -> np.ndarray:
    """Frame -> BGR image that looks like the panel."""
    img = np.where(frame[..., None], np.array(INK_BGR, np.uint8), np.array(PAPER_BGR, np.uint8))
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


# --- whole-screen animations (no face needed) ---------------------------------------
_FIELD = np.random.default_rng(7).random((config.SCREEN_H, config.SCREEN_W)) # dissolve order
_BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
_confused: list[np.ndarray] = []


def black() -> np.ndarray:
    return np.ones((config.SCREEN_H, config.SCREEN_W), bool)


def dissolve(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """a turning into b, pixel by pixel; p 0-1."""
    return np.where(_FIELD < p, b, a)


def dots(n: int) -> np.ndarray:
    """White screen with n (0-3) dots in the middle: still working."""
    img = np.zeros((config.SCREEN_H, config.SCREEN_W), np.uint8)
    for k in range(n):
        cv2.circle(img, (config.SCREEN_W // 2 - 40 + 40 * k, config.SCREEN_H // 2), 10, 255, -1)
    return img > 0


def photo_frame(photo_bgr: np.ndarray) -> np.ndarray:
    """A camera photo, cropped to fill the screen and dithered to 1 bit."""
    h, w = photo_bgr.shape[:2]
    s = max(config.SCREEN_W / w, config.SCREEN_H / h)
    big = cv2.resize(photo_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    y, x = (big.shape[0] - config.SCREEN_H) // 2, (big.shape[1] - config.SCREEN_W) // 2
    tone = cv2.cvtColor(big[y:y + config.SCREEN_H, x:x + config.SCREEN_W], cv2.COLOR_BGR2GRAY) / 255
    th = np.tile(_BAYER4, (config.SCREEN_H // 4 + 1, config.SCREEN_W // 4 + 1))[:config.SCREEN_H, :config.SCREEN_W]
    return np.clip((tone - 0.5) * 1.5 + 0.5, 0, 1) < th


def scan(frame: np.ndarray, y: int) -> np.ndarray:
    out = frame.copy()
    out[y:y + 3] = True
    return out


def confused_frames() -> list[np.ndarray]:
    """The ?_? face (assets/confused.gif), shown when no face is found."""
    if not _confused:
        from PIL import Image, ImageSequence
        with Image.open(config.CONFUSED_GIF) as gif:
            for f in ImageSequence.Iterator(gif):
                g = np.asarray(f.convert("L").resize((config.SCREEN_W, config.SCREEN_H), Image.NEAREST))
                _confused.append(g < 128)
    return _confused
