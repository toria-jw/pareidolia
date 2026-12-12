"""USB webcam, opened on the first photo and kept open."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import config

STALE_FRAMES = 5 # queued frames to drop so the photo is current

_cam: cv2.VideoCapture | None = None
_lock = threading.Lock()


def _open() -> cv2.VideoCapture:
    global _cam
    if _cam is None or not _cam.isOpened():
        cam = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cam.isOpened():
            raise RuntimeError(f"can't open camera {config.CAMERA_INDEX} "
                               "(change CAMERA_INDEX in config.py)")
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(5): # exposure settling
            cam.read()
        _cam = cam
    return _cam


def capture() -> np.ndarray:
    """One fresh BGR frame."""
    with _lock:
        cam = _open()
        for _ in range(STALE_FRAMES):
            cam.grab()
        ok, image = cam.read()
    if not ok:
        raise RuntimeError("camera returned no frame")
    return image


def close() -> None:
    global _cam
    with _lock:
        if _cam is not None:
            _cam.release()
            _cam = None
