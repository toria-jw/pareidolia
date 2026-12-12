"""Screen frames: SCREEN_H x SCREEN_W bool, True = black."""
from __future__ import annotations

import cv2
import numpy as np

from . import config
from .stages.stylize import ordered_dither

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


def from_photo(image: np.ndarray) -> np.ndarray:
    """BGR photo -> centre-cropped 4:3 dithered frame."""
    h, w = image.shape[:2]
    target = config.SCREEN_W / config.SCREEN_H
    if w / h > target:
        cw = int(h * target)
        image = image[:, (w - cw) // 2:(w + cw) // 2]
    else:
        ch = int(w / target)
        image = image[(h - ch) // 2:(h + ch) // 2]
    gray = cv2.cvtColor(cv2.resize(image, (config.SCREEN_W, config.SCREEN_H),
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    tone = cv2.normalize(gray.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    return ordered_dither(tone)


def render_eink(frame: np.ndarray, scale: int = 2) -> np.ndarray:
    """Frame -> BGR image that looks like the panel."""
    img = np.where(frame[..., None], np.array(INK_BGR, np.uint8), np.array(PAPER_BGR, np.uint8))
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
