"""Sends frames to the Device, with periodic full refreshes."""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .device import Device


class Player:
    def __init__(self, device: Device) -> None:
        self.device = device
        self._partials = 0
        self._last: np.ndarray | None = None
        self._reset = True
        # FACES_FRAME_DUMP=<folder>: save every frame sent (debugging)
        dump = os.environ.get("FACES_FRAME_DUMP")
        self._dump = Path(dump) if dump else None
        if self._dump:
            self._dump.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        """Reset the panel to white before the next frame (new face)."""
        self._reset = True

    async def show(self, screen: np.ndarray, full_every: int = config.FULL_REFRESH_EVERY) -> None:
        """Show one frame. Identical frames are skipped; every `full_every` partials is a full refresh."""
        if self._reset:
            await self.device.clear()
            self._reset, self._last = False, None
        if self._last is not None and np.array_equal(screen, self._last):
            return
        full = self._last is None or self._partials >= full_every
        if self._dump:
            name = time.strftime("%H%M%S") + f"-{time.time() % 1 * 1000:03.0f}"
            cv2.imwrite(str(self._dump / f"{name}{'-full' if full else ''}.png"),
                        np.where(screen, 0, 255).astype(np.uint8))
        await self.device.show(screen, full=full)
        self._partials = 0 if full else self._partials + 1
        self._last = screen
