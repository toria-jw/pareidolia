"""Serial packets between laptop and Pro Micro.

START | type | len_lo | len_hi | payload[len] | checksum     (little-endian)
checksum = (type + len_lo + len_hi + sum(payload)) & 0xFF

After any change run `python tools/gen_protocol_h.py` to regenerate protocol.h.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

START = 0xA5
MAX_PAYLOAD = 256
HEADER_LEN = 4 # start, type, len_lo, len_hi


class PacketType(IntEnum):
    # device -> laptop
    HELLO = 0x01
    BTN = 0x02 # button id (u8), down (u8)
    ENC = 0x03 # steps (i8)
    IMU = 0x04 # ax, ay, az, gx, gy, gz (i16 each, raw)
    ACK = 0x05 # acknowledged type (u8), then any extras below
    PONG = 0x06 # BUSY level (u8), row writes made while busy (u8)
    # laptop -> device
    PING = 0x10
    DRAW = 0x11 # first_row (u16), row_count (u8), rows
    REFRESH = 0x12 # RefreshMode (u8). ACK extras: ok, busy_seen
    CLEAR = 0x13 # ACK extras: ok
    TONE = 0x14 # freq_hz (u16), duration_ms (u16)
    DRAW_BOTH = 0x15 # like DRAW, into both image RAMs; sent after every refresh
    TUNE = 0x16 # up to TUNE_MAX_NOTES x (freq_hz (u16), duration_ms (u16)); freq 0 = rest
    LIGHT = 0x17 # HeartMode (u8)


class HeartMode(IntEnum):
    """What the heart LED does. EXCITE: beats faster as the body gets excited (the old default)."""

    EXCITE = 0
    OFF = 1
    DIM = 2
    BREATHE = 3
    BLINK = 4
    FLASH = 5 # one bright flash, then dim
    BEAT60 = 6
    BEAT160 = 7


TUNE_MAX_NOTES = 16


class RefreshMode(IntEnum):
    """Partial takes ~0.4 s; full flashes and clears ghosting."""

    PARTIAL = 0
    FULL = 1


@dataclass(frozen=True)
class Packet:
    type: PacketType
    payload: bytes = b""


def checksum(ptype: int, payload: bytes) -> int:
    n = len(payload)
    return (ptype + (n & 0xFF) + (n >> 8) + sum(payload)) & 0xFF


def encode(packet: Packet) -> bytes:
    if len(packet.payload) > MAX_PAYLOAD:
        raise ValueError(f"payload {len(packet.payload)} > {MAX_PAYLOAD}")
    n = len(packet.payload)
    return (bytes([START, packet.type, n & 0xFF, n >> 8]) + packet.payload
            + bytes([checksum(packet.type, packet.payload)]))


class Decoder:
    """Byte stream -> packets. Handles split reads; skips garbage and bad checksums."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Packet]:
        self._buf += data
        out: list[Packet] = []
        while True:
            start = self._buf.find(START)
            if start < 0:
                self._buf.clear()
                return out
            del self._buf[:start]
            if len(self._buf) < HEADER_LEN:
                return out
            ptype, n = self._buf[1], self._buf[2] | (self._buf[3] << 8)
            if n > MAX_PAYLOAD or ptype not in PacketType._value2member_map_:
                del self._buf[0] # bad header: resync on next START
                continue
            end = HEADER_LEN + n
            if len(self._buf) < end + 1:
                return out
            payload = bytes(self._buf[HEADER_LEN:end])
            if self._buf[end] == checksum(ptype, payload):
                out.append(Packet(PacketType(ptype), payload))
                del self._buf[:end + 1]
            else:
                del self._buf[0]


# --- payload helpers (the only place payload layouts are written down) ---------
DRAW_HEADER = struct.Struct("<HB")
TONE = struct.Struct("<HH")
IMU = struct.Struct("<6h")


def draw_packets(first_row: int, rows: list[bytes], both: bool = False) -> list[Packet]:
    ptype = PacketType.DRAW_BOTH if both else PacketType.DRAW
    if not rows:
        return []
    row_len = len(rows[0])
    per_packet = (MAX_PAYLOAD - DRAW_HEADER.size) // row_len
    packets = []
    for i in range(0, len(rows), per_packet):
        chunk = rows[i:i + per_packet]
        packets.append(Packet(ptype,
                              DRAW_HEADER.pack(first_row + i, len(chunk)) + b"".join(chunk)))
    return packets


def refresh_packet(mode: RefreshMode) -> Packet:
    return Packet(PacketType.REFRESH, bytes([mode]))


@dataclass(frozen=True)
class PanelAck:
    """ok False: the panel hung and was reset, so its RAM is lost.
    busy_seen False: BUSY never rose, the firmware waited a fixed time.
    """

    ok: bool
    busy_seen: bool


def parse_panel_ack(ack: Packet) -> PanelAck:
    """Missing bytes count as fine (older firmware)."""
    p = ack.payload
    return PanelAck(ok=len(p) < 2 or p[1] == 1, busy_seen=len(p) < 3 or p[2] == 1)


def tone_packet(freq_hz: int, duration_ms: int) -> Packet:
    return Packet(PacketType.TONE, TONE.pack(freq_hz, duration_ms))


def tune_packet(notes: tuple[tuple[int, int], ...]) -> Packet:
    """The firmware plays the notes back to back, so USB timing can't stretch them."""
    if not 0 < len(notes) <= TUNE_MAX_NOTES:
        raise ValueError(f"{len(notes)} notes, want 1-{TUNE_MAX_NOTES}")
    return Packet(PacketType.TUNE, b"".join(TONE.pack(hz, ms) for hz, ms in notes))


def light_packet(mode: HeartMode) -> Packet:
    return Packet(PacketType.LIGHT, bytes([mode]))
