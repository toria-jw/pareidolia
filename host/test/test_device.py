"""SerialDevice against a fake port that answers like firmware/face_terminal."""
import asyncio
import threading

import numpy as np
import pytest

from faces import config
from faces.device import SerialDevice, to_event
from faces.models import Button, Motion, Press, Turn
from faces.protocol import IMU, Decoder, Packet, PacketType, encode


class FakePort:
    """ACKs every command; `hello` = board just reset."""

    def __init__(self, hello: bool = True, answer: bool = True) -> None:
        self._out = bytearray(encode(Packet(PacketType.HELLO)) if hello else b"")
        self._cv = threading.Condition()
        self._dec = Decoder()
        self.answer = answer
        self.received: list[Packet] = []
        self.closed = False

    def push(self, pkt: Packet) -> None:  # device -> laptop
        with self._cv:
            self._out += encode(pkt)
            self._cv.notify()

    @property
    def in_waiting(self) -> int:
        return len(self._out)

    def read(self, n: int) -> bytes:
        with self._cv:
            if not self._out:
                self._cv.wait(0.05)
            data, self._out[:] = bytes(self._out[:n]), self._out[n:]
            return data

    def write(self, data: bytes) -> None:  # laptop -> device
        for pkt in self._dec.feed(data):
            self.received.append(pkt)
            if not self.answer:
                continue
            if pkt.type == PacketType.PING:
                self.push(Packet(PacketType.PONG))
            else:
                self.push(Packet(PacketType.ACK, bytes([pkt.type])))

    def close(self) -> None:
        self.closed = True


def blank() -> np.ndarray:
    return np.zeros((config.SCREEN_H, config.SCREEN_W), bool)


def test_connects_with_hello_or_ping():
    for hello in (True, False):
        port = FakePort(hello=hello)
        SerialDevice(conn=port).close()
        assert port.received == ([] if hello else [Packet(PacketType.PING)])


def test_no_answer_raises():
    with pytest.raises(RuntimeError, match="face_terminal"):
        SerialDevice(conn=FakePort(hello=False, answer=False))


def test_show_sends_only_changed_rows_then_refresh():
    port = FakePort()
    dev = SerialDevice(conn=port)

    async def go():
        await dev.show(blank(), full=True)
        first = list(port.received)
        port.received.clear()
        f = blank()
        f[100:103, :8] = True  # 3 changed rows
        await dev.show(f)
        return first

    first = asyncio.run(go())
    dev.close()
    draws = [p for p in first if p.type == PacketType.DRAW]
    assert sum(p.payload[2] for p in draws) == config.SCREEN_H  # whole screen the first time
    refresh = [p for p in first if p.type == PacketType.REFRESH]
    assert refresh == [Packet(PacketType.REFRESH, b"\x01")]
    old = [p for p in first if p.type == PacketType.DRAW_BOTH]
    assert sum(p.payload[2] for p in old) == config.SCREEN_H  # both image RAMs synced
    assert [p.type for p in port.received] == [PacketType.DRAW, PacketType.REFRESH,
                                               PacketType.DRAW_BOTH]
    assert port.received[2].payload == port.received[0].payload  # same rows, both RAMs
    assert port.received[0].payload[:3] == bytes([100, 0, 3])  # first_row 100, 3 rows
    assert port.received[0].payload[3] == 0xFF  # 1 = black, msb = leftmost pixel
    assert port.received[1] == Packet(PacketType.REFRESH, b"\x00")


def test_events_decoded():
    port = FakePort()
    dev = SerialDevice(conn=port)
    port.push(Packet(PacketType.BTN, bytes([0, 1])))
    port.push(Packet(PacketType.ENC, (-2).to_bytes(1, "little", signed=True)))

    async def take(n):
        out = []
        async for ev in dev.events():
            out.append(ev)
            if len(out) == n:
                return out

    assert asyncio.run(take(2)) == [Press(Button.CAMERA, True), Turn(-2)]
    dev.close()


def test_to_event_imu_and_unknown():
    ev = to_event(Packet(PacketType.IMU, IMU.pack(16384, 0, -8192, 131, 0, 0)))
    assert ev == Motion((1.0, 0.0, -0.5), (1.0, 0.0, 0.0))
    assert to_event(Packet(PacketType.BTN, bytes([99, 1]))) is None  # unknown button
    assert to_event(Packet(PacketType.ACK, b"\x11")) is None


def _acking_port(fails: list[bool]) -> FakePort:
    """REFRESH/CLEAR ACKs report a panel reset while `fails` has items."""
    port = FakePort()

    def write(data):
        for pkt in port._dec.feed(data):
            port.received.append(pkt)
            if pkt.type in (PacketType.REFRESH, PacketType.CLEAR):
                payload = bytes([pkt.type, 0 if fails and fails.pop() else 1])
            else:
                payload = bytes([pkt.type])
            port.push(Packet(PacketType.ACK, payload))

    port.write = write
    return port


def test_hung_panel_is_redrawn_in_full():
    fails: list[bool] = []
    port = _acking_port(fails)
    dev = SerialDevice(conn=port)
    f = blank()
    f[5, :8] = True

    async def go():
        await dev.show(blank(), full=True)
        port.received.clear()
        fails.append(True)  # this refresh reports the panel was reset
        await dev.show(f)

    asyncio.run(go())
    dev.close()
    refreshes = [p.payload for p in port.received if p.type == PacketType.REFRESH]
    assert refreshes == [b"\x00", b"\x01"]  # the partial failed, then a full redraw
    draws = [p for p in port.received if p.type == PacketType.DRAW]
    assert sum(p.payload[2] for p in draws) == 1 + config.SCREEN_H  # changed row, then all


def test_full_refresh_resends_every_row():
    port = FakePort()
    dev = SerialDevice(conn=port)

    async def go():
        await dev.show(blank())
        port.received.clear()
        await dev.show(blank(), full=True)  # nothing changed, but rows may be garbled

    asyncio.run(go())
    dev.close()
    for kind in (PacketType.DRAW, PacketType.DRAW_BOTH):
        assert sum(p.payload[2] for p in port.received if p.type == kind) == config.SCREEN_H


def test_unknown_screen_forces_full_refresh():
    """First frame, failed redraw or failed clear: resend everything with a full refresh."""
    fails: list[bool] = []
    port = _acking_port(fails)
    dev = SerialDevice(conn=port)

    def last_show():
        refresh = [p.payload for p in port.received if p.type == PacketType.REFRESH]
        rows = sum(p.payload[2] for p in port.received if p.type == PacketType.DRAW)
        port.received.clear()
        return refresh, rows

    async def go():
        out = []
        await dev.show(blank())  # first frame: nothing known yet
        out.append(last_show())
        fails.extend([True, True])  # partial and its full redraw both fail
        f = blank()
        f[5, :8] = True  # a real change, so there is a refresh to fail
        await dev.show(f)
        port.received.clear()
        await dev.show(blank())
        out.append(last_show())
        fails.append(True)  # the clear's refresh fails
        await dev.clear()
        port.received.clear()
        await dev.show(blank())
        out.append(last_show())
        await dev.show(blank())  # all known again: partial, nothing to send
        out.append(last_show())
        return out

    results = asyncio.run(go())
    dev.close()
    full_redraw = ([b"\x01"], config.SCREEN_H)
    assert results == [full_redraw, full_redraw, full_redraw, ([b"\x00"], 0)]


def test_unplugging_fails_at_once():
    port = FakePort()
    dev = SerialDevice(conn=port)

    def gone(n):
        raise OSError("device not configured")

    port.read, port.answer = gone, False

    async def go():
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(dev.clear(), 2)  # far below ACK_TIMEOUT_S

    asyncio.run(go())
    dev.close()


def test_late_ack_is_not_taken_for_the_next_command(monkeypatch):
    """A late ACK must not count for the next command."""
    monkeypatch.setattr(config, "ACK_TIMEOUT_S", 0.3)
    port = FakePort()
    dev = SerialDevice(conn=port)
    port.answer = False

    async def go():
        with pytest.raises(TimeoutError):
            await dev.tone(440, 10)
        port.push(Packet(PacketType.ACK, bytes([PacketType.TONE])))  # the late reply
        await asyncio.sleep(0.1)
        with pytest.raises(TimeoutError):  # not answered: the late ACK mustn't count
            await dev.tone(440, 10)

    asyncio.run(go())
    dev.close()
