"""Device: the handheld over USB (SerialDevice) or a laptop window (SimDevice)."""
from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol

import cv2
import numpy as np
import serial  # type: ignore[import-untyped]

from . import config, protocol
from .models import Button, Event, Motion, Press, Turn
from .screen import blank, pack_rows, render_eink


class Device(Protocol):
    def events(self) -> AsyncIterator[Event]: # async generator
        """Ends (or raises) when the device goes away."""
        ...

    async def show(self, frame: np.ndarray, full: bool = False) -> None:
        """Send a SCREEN_H x SCREEN_W bool frame (True = black) and refresh.
        Raises TimeoutError if the device stops answering.
        """
        ...

    async def clear(self) -> None:
        """Reset the panel and make it white."""
        ...

    async def tone(self, freq_hz: int, duration_ms: int) -> None: ...

    async def tune(self, notes: tuple[tuple[int, int], ...]) -> None:
        """(freq_hz, duration_ms) notes played back to back; freq 0 = rest."""
        ...

    async def light(self, mode: protocol.HeartMode) -> None: ...

    def close(self) -> None: ...


def changed_rows(prev: list[bytes] | None, new: list[bytes]) -> list[tuple[int, list[bytes]]]:
    """Runs of changed rows as (first_row, rows); prev None = every row."""
    runs: list[tuple[int, list[bytes]]] = []
    for i, row in enumerate(new):
        if prev is not None and prev[i] == row:
            continue
        if runs and runs[-1][0] + len(runs[-1][1]) == i:
            runs[-1][1].append(row)
        else:
            runs.append((i, [row]))
    return runs


ARDUINO_VIDS = {0x2341, 0x2A03, 0x1B4F} # arduino, arduino.org, sparkfun


def find_port() -> str:
    from serial.tools import list_ports  # type: ignore[import-untyped]

    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in ARDUINO_VIDS:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "ttyACM" in p.device:
            return p.device
    raise RuntimeError("no pro micro found: plug it in (if it still doesn't show, "
                       "double-tap RST to GND and re-upload firmware/face_terminal)")


def to_event(pkt: protocol.Packet) -> Event | None:
    if pkt.type == protocol.PacketType.BTN and len(pkt.payload) == 2:
        try:
            return Press(Button(pkt.payload[0]), bool(pkt.payload[1]))
        except ValueError:
            return None
    if pkt.type == protocol.PacketType.ENC and len(pkt.payload) == 1:
        return Turn(int.from_bytes(pkt.payload, "little", signed=True))
    if pkt.type == protocol.PacketType.IMU and len(pkt.payload) == protocol.IMU.size:
        ax, ay, az, gx, gy, gz = protocol.IMU.unpack(pkt.payload)
        # mpu-6050 defaults: 16384 per g, 131 per deg/s
        return Motion((ax / 16384, ay / 16384, az / 16384), (gx / 131, gy / 131, gz / 131))
    return None


_UNPLUGGED: Any = object()


class SerialDevice:
    """Pro Micro over USB serial. Commands go one at a time, each waiting for its ACK."""

    def __init__(self, port: str | None = config.SERIAL_PORT, conn: Any = None) -> None:
        """`conn` replaces the real port in tests."""
        self.port = port or (None if conn else find_port())
        if conn is None:
            try: # exclusive: macOS otherwise lets two programs share the port
                conn = serial.Serial(self.port, config.SERIAL_BAUD, timeout=0.1, exclusive=True)
            except serial.SerialException as e:
                raise RuntimeError(f"{self.port} is in use by another program (is faces.main "
                                   "already running in another terminal?)") from e
            # the board only sends while DTR is high; macOS doesn't reliably raise it on open
            conn.dtr = False
            time.sleep(0.05)
            conn.dtr = True
        self._conn = conn
        self._decoder = protocol.Decoder()
        self._last_rows: list[bytes] | None = None # what the panel shows; None = unknown
        self._warned_busy = False
        self._replies: queue.Queue[protocol.Packet] = queue.Queue()
        self._events: queue.Queue[Event] = queue.Queue()
        self._hello = threading.Event()
        self._closed = threading.Event()
        self._lock = asyncio.Lock()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        # HELLO only comes after a reset; otherwise ping (the board may still be starting)
        if not self._hello.wait(2.0) and not any(self._ping_blocking() for _ in range(3)):
            self.close()
            raise RuntimeError(f"{self.port}: no HELLO or PONG. is firmware/face_terminal "
                               "uploaded? (the prototype sketch doesn't speak the protocol)")

    # --- background reader -------------------------------------------------------
    def _read_loop(self) -> None:
        while not self._closed.is_set():
            try:
                data = self._conn.read(self._conn.in_waiting or 1)
            except (OSError, serial.SerialException):
                if not self._closed.is_set():
                    self._events.put(_UNPLUGGED)
                return
            for pkt in self._decoder.feed(data):
                if pkt.type == protocol.PacketType.HELLO:
                    self._hello.set()
                elif pkt.type in (protocol.PacketType.ACK, protocol.PacketType.PONG):
                    self._replies.put(pkt)
                elif (ev := to_event(pkt)) is not None:
                    self._events.put(ev)

    def _ping_blocking(self) -> bool:
        self._conn.write(protocol.encode(protocol.Packet(protocol.PacketType.PING)))
        try:
            return self._replies.get(timeout=1.0).type == protocol.PacketType.PONG
        except queue.Empty:
            return False

    # --- sending -----------------------------------------------------------------
    async def _send(self, pkt: protocol.Packet) -> protocol.Packet:
        """Returns the ACK. Caller holds the lock."""
        # drop late replies to commands that timed out
        while not self._replies.empty():
            self._replies.get_nowait()
        self._conn.write(protocol.encode(pkt))
        deadline = time.monotonic() + config.ACK_TIMEOUT_S
        while (left := deadline - time.monotonic()) > 0:
            if not self._reader.is_alive():
                raise ConnectionError(f"{self.port}: device unplugged")
            try: # short waits, so cancelling never leaves a blocked thread
                ack = await asyncio.to_thread(self._replies.get, True, min(left, 0.2))
            except queue.Empty:
                continue
            if ack.type == protocol.PacketType.ACK and ack.payload[:1] == bytes([pkt.type]):
                return ack
        raise TimeoutError(f"no ACK for {pkt.type.name} within {config.ACK_TIMEOUT_S} s")

    async def _draw(self, runs: list[tuple[int, list[bytes]]], both: bool = False) -> None:
        for first, run in runs:
            for pkt in protocol.draw_packets(first, run, both):
                await self._send(pkt)

    async def _refresh(self, full: bool) -> bool:
        """False if the panel hung and was reset (its RAM is lost)."""
        mode = protocol.RefreshMode.FULL if full else protocol.RefreshMode.PARTIAL
        ack = protocol.parse_panel_ack(await self._send(protocol.refresh_packet(mode)))
        if not ack.busy_seen and not self._warned_busy:
            self._warned_busy = True
            print("e-paper BUSY line never went high during a refresh: check the BUSY wire")
        return ack.ok

    # --- Device ------------------------------------------------------------------
    async def events(self) -> AsyncIterator[Event]:
        while True:
            try:
                ev = await asyncio.to_thread(self._events.get, True, 0.2)
            except queue.Empty:
                continue
            if ev is _UNPLUGGED:
                raise ConnectionError(f"{self.port}: device unplugged")
            yield ev

    async def show(self, frame: np.ndarray, full: bool = False) -> None:
        rows = pack_rows(frame)
        async with self._lock:
            # a partial refresh needs known panel contents
            full = full or self._last_rows is None
            # stays None if sending fails, so the next frame resends everything
            prev, self._last_rows = self._last_rows, None
            if full: # resend every row, so garbled ones are repaired
                prev = None
            await self._draw(changed_rows(prev, rows))
            if not await self._refresh(full):
                print("e-paper stopped responding; it was reset, redrawing the whole screen")
                prev = None # its RAM is blank now
                await self._draw(changed_rows(None, rows))
                if not await self._refresh(True):
                    print("e-paper still not responding: check its wiring and power")
                    return
            # both image RAMs must match the screen before the next partial refresh
            await self._draw(changed_rows(prev, rows), both=True)
            self._last_rows = rows

    async def clear(self) -> None:
        async with self._lock:
            self._last_rows = None
            ack = protocol.parse_panel_ack(await self._send(protocol.Packet(protocol.PacketType.CLEAR)))
            if ack.ok:
                self._last_rows = pack_rows(blank())

    async def tone(self, freq_hz: int, duration_ms: int) -> None:
        async with self._lock:
            await self._send(protocol.tone_packet(freq_hz, duration_ms))

    async def tune(self, notes: tuple[tuple[int, int], ...]) -> None:
        async with self._lock:
            await self._send(protocol.tune_packet(notes))

    async def light(self, mode: protocol.HeartMode) -> None:
        async with self._lock:
            await self._send(protocol.light_packet(mode))

    def close(self) -> None:
        self._closed.set()
        self._reader.join(timeout=1.0)
        self._conn.close()


class SimDevice:
    """Laptop window standing in for the handheld (keep it focused).

    enter / space   camera button       s   shake
    p               turn encoder: poke
    q / esc         quit
    """

    WINDOW = "pareidolia"
    SCALE = 2 # window px per screen px
    FLASH_S = 0.3 # black, then white, this long each
    SHAKE_G = 2.0
    KEYS: dict[int, tuple[Event, ...]] = {
        **{k: (Press(Button.CAMERA, True), Press(Button.CAMERA, False)) for k in (13, 10, 32)},
        ord("p"): (Turn(1),),
        ord("s"): (Motion((SHAKE_G, 0.0, 0.0), (0.0, 0.0, 0.0)),),
    }

    def __init__(self) -> None:
        self.port = "simulator"
        self.frame = blank()
        cv2.namedWindow(self.WINDOW)
        self._draw(self.frame)

    def _draw(self, frame: np.ndarray) -> None:
        cv2.imshow(self.WINDOW, render_eink(frame, self.SCALE))

    async def events(self) -> AsyncIterator[Event]:
        while True:
            key = cv2.waitKey(10) & 0xFF # also keeps the window painting
            if key in (ord("q"), 27) or cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
            for ev in self.KEYS.get(key, ()):
                yield ev
            await asyncio.sleep(0.01)

    async def show(self, frame: np.ndarray, full: bool = False) -> None:
        if full:
            for flash in (~blank(), blank()):
                self._draw(flash)
                await asyncio.sleep(self.FLASH_S)
        self.frame = frame.copy()
        self._draw(self.frame)
        if not full:
            await asyncio.sleep(config.FRAME_INTERVAL_S)

    async def clear(self) -> None:
        await self.show(blank(), full=True)

    async def tone(self, freq_hz: int, duration_ms: int) -> None:
        print(f"(beep {freq_hz} Hz, {duration_ms} ms)")

    async def tune(self, notes: tuple[tuple[int, int], ...]) -> None:
        print(f"(tune {' '.join(f'{hz}:{ms}' for hz, ms in notes)})")

    async def light(self, mode: protocol.HeartMode) -> None:
        print(f"(heart light: {mode.name.lower()})")

    def close(self) -> None:
        cv2.destroyWindow(self.WINDOW)
