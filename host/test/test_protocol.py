from faces import protocol
from faces.protocol import Decoder, Packet, PacketType, encode


def test_round_trip():
    p = Packet(PacketType.TONE, b"\x01\x02\x03")
    assert Decoder().feed(encode(p)) == [p]


def test_skips_garbage_and_split_reads():
    a, b = Packet(PacketType.PING), Packet(PacketType.BTN, b"\x01\x01")
    data = b"\x00\x13" + encode(a) + b"\xff" + encode(b)
    d = Decoder()
    out = d.feed(data[:5]) + d.feed(data[5:])
    assert out == [a, b]


def test_bad_checksum_dropped():
    raw = bytearray(encode(Packet(PacketType.BTN, b"\x00\x01")))
    raw[-1] ^= 0xFF
    assert Decoder().feed(bytes(raw)) == []


def test_draw_packets_fit():
    rows = [bytes(50)] * 12
    pkts = protocol.draw_packets(10, rows)
    assert all(len(p.payload) <= protocol.MAX_PAYLOAD for p in pkts)
    assert sum(p.payload[2] for p in pkts) == 12


def test_firmware_header_is_up_to_date():
    import sys
    from pathlib import Path
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    import gen_protocol_h
    assert gen_protocol_h.OUT.read_text() == gen_protocol_h.header(), \
        "protocol.h is stale: run python tools/gen_protocol_h.py"


def test_panel_ack():
    ok = protocol.parse_panel_ack(Packet(PacketType.ACK, bytes([PacketType.REFRESH, 1, 0])))
    assert ok == protocol.PanelAck(ok=True, busy_seen=False)
    assert not protocol.parse_panel_ack(Packet(PacketType.ACK, bytes([PacketType.CLEAR, 0]))).ok


def test_tune_and_light_packets():
    from faces.protocol import HeartMode, TUNE_MAX_NOTES, light_packet, tune_packet
    p = tune_packet(((440, 10), (0, 20)))
    assert p.type == PacketType.TUNE and p.payload == bytes([0xB8, 1, 10, 0, 0, 0, 20, 0])
    assert light_packet(HeartMode.BREATHE).payload == bytes([HeartMode.BREATHE])
    import pytest
    with pytest.raises(ValueError):
        tune_packet(((440, 10),) * (TUNE_MAX_NOTES + 1))
