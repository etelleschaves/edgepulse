"""Tests for EdgePulse binary, Modbus TCP, and MQTT v3.1.1 wire-protocol codecs."""

from __future__ import annotations

import struct
import zlib

import pytest

from edgepulse.models import TelemetryFrame
from edgepulse.protocols import (
    EDGEPULSE_MAGIC,
    EDGEPULSE_VERSION,
    _decode_mqtt_remaining_length,
    _encode_mqtt_remaining_length,
    decode_edgepulse_frame,
    decode_modbus_response,
    decode_mqtt_publish,
    encode_edgepulse_frame,
    encode_modbus_response,
    encode_mqtt_publish,
    modbus_registers_to_frame,
)


# ---------------------------------------------------------------------------
# EdgePulse Binary Frame Codec
# ---------------------------------------------------------------------------
class TestEdgePulseBinaryCodec:
    def test_roundtrip_standard_frame(self) -> None:
        frame = TelemetryFrame(
            sensor_id="bearing-drive-01",
            seq_no=42,
            timestamp_ns=1_735_000_123_456_789,
            sample_rate_hz=12_000.0,
            values=(0.0, -1.25, 3.5, 1024.75, -0.0005),
            protocol="edgepulse",
        )
        wire = encode_edgepulse_frame(frame)

        # Verify wire layout: 31-byte header + 16-byte sensor_id + 5*4-byte values + 4-byte CRC
        assert wire[:4] == EDGEPULSE_MAGIC
        assert wire[4] == EDGEPULSE_VERSION
        assert len(wire) == 31 + len(frame.sensor_id.encode("utf-8")) + 4 * len(frame.values) + 4

        decoded = decode_edgepulse_frame(wire)
        assert decoded.sensor_id == frame.sensor_id
        assert decoded.seq_no == frame.seq_no
        assert decoded.timestamp_ns == frame.timestamp_ns
        assert decoded.sample_rate_hz == pytest.approx(frame.sample_rate_hz, rel=1e-6)
        assert decoded.values == pytest.approx(frame.values, rel=1e-6)
        assert decoded.protocol == "edgepulse"
        assert decoded.corrupted is False

    def test_roundtrip_empty_values_and_utf8_sensor_id(self) -> None:
        frame = TelemetryFrame(
            sensor_id="motor-α-β-09",
            seq_no=(1 << 63) + 7,
            timestamp_ns=(1 << 62) + 999,
            sample_rate_hz=25600.0,
            values=(),
        )
        wire = encode_edgepulse_frame(frame)
        decoded = decode_edgepulse_frame(wire)

        assert decoded.sensor_id == frame.sensor_id
        assert decoded.seq_no == frame.seq_no
        assert decoded.timestamp_ns == frame.timestamp_ns
        assert decoded.sample_rate_hz == pytest.approx(frame.sample_rate_hz, rel=1e-6)
        assert decoded.values == ()

    @pytest.mark.parametrize(
        "flip_index",
        [
            5,  # inside seq_no
            14,  # inside timestamp_ns
            22,  # inside sample_rate_hz
            32,  # inside sensor_id
            -8,  # inside float32 values
            -1,  # inside trailing CRC32
        ],
    )
    def test_bit_flip_triggers_crc_failure(self, flip_index: int) -> None:
        frame = TelemetryFrame(
            sensor_id="pump-01",
            seq_no=101,
            timestamp_ns=1_700_000_000_000_000_000,
            sample_rate_hz=4096.0,
            values=(1.0, 2.0, 3.0, 4.0),
        )
        wire = bytearray(encode_edgepulse_frame(frame))
        wire[flip_index] ^= 0x01

        with pytest.raises(ValueError, match="CRC32"):
            decode_edgepulse_frame(bytes(wire))

    def test_bad_magic_raises(self) -> None:
        frame = TelemetryFrame(
            sensor_id="s1",
            seq_no=1,
            timestamp_ns=10,
            sample_rate_hz=1000.0,
            values=(0.5,),
        )
        wire = bytearray(encode_edgepulse_frame(frame))
        wire[0:4] = b"EP99"
        # Recompute CRC so we specifically verify magic check
        crc = zlib.crc32(wire[:-4]) & 0xFFFFFFFF
        wire[-4:] = struct.pack(">I", crc)

        with pytest.raises(ValueError, match="magic"):
            decode_edgepulse_frame(bytes(wire))

    def test_unsupported_version_raises(self) -> None:
        frame = TelemetryFrame(
            sensor_id="s1",
            seq_no=1,
            timestamp_ns=10,
            sample_rate_hz=1000.0,
            values=(0.5,),
        )
        wire = bytearray(encode_edgepulse_frame(frame))
        wire[4] = 2
        crc = zlib.crc32(wire[:-4]) & 0xFFFFFFFF
        wire[-4:] = struct.pack(">I", crc)

        with pytest.raises(ValueError, match="version"):
            decode_edgepulse_frame(bytes(wire))

    @pytest.mark.parametrize("cut", [0, 3, 20, 34, 36, -1, -4])
    def test_truncated_buffer_raises(self, cut: int) -> None:
        frame = TelemetryFrame(
            sensor_id="sensor-trunc",
            seq_no=7,
            timestamp_ns=99,
            sample_rate_hz=1000.0,
            values=(1.0, 2.0, 3.0),
        )
        wire = encode_edgepulse_frame(frame)
        truncated = wire[:cut] if cut >= 0 else wire[: len(wire) + cut]

        with pytest.raises(ValueError, match="Truncated"):
            decode_edgepulse_frame(truncated)

    def test_trailing_bytes_raises(self) -> None:
        frame = TelemetryFrame(
            sensor_id="s1",
            seq_no=1,
            timestamp_ns=10,
            sample_rate_hz=1000.0,
            values=(0.5,),
        )
        wire = encode_edgepulse_frame(frame) + b"\x00"
        with pytest.raises(ValueError, match="Trailing"):
            decode_edgepulse_frame(wire)

    def test_encode_invalid_uint64_raises(self) -> None:
        frame = TelemetryFrame(
            sensor_id="s1",
            seq_no=-1,
            timestamp_ns=10,
            sample_rate_hz=1000.0,
            values=(0.5,),
        )
        with pytest.raises(ValueError, match="seq_no"):
            encode_edgepulse_frame(frame)


# ---------------------------------------------------------------------------
# Modbus TCP Codec
# ---------------------------------------------------------------------------
class TestModbusTCPCodec:
    @pytest.mark.parametrize("function_code", [0x03, 0x04])
    def test_roundtrip_signed_16bit_registers(self, function_code: int) -> None:
        registers = [-32768, -12345, -1, 0, 1, 12345, 32767]
        wire = encode_modbus_response(
            transaction_id=0x1234,
            unit_id=0x07,
            function_code=function_code,
            registers=registers,
        )

        # Verify 7-byte MBAP + 2-byte PDU header + 2*N register bytes
        tx_id, proto_id, length, unit_id, fc, byte_count = struct.unpack_from(">HHHBBB", wire, 0)
        assert tx_id == 0x1234
        assert proto_id == 0
        assert length == 1 + 2 + 2 * len(registers)
        assert unit_id == 0x07
        assert fc == function_code
        assert byte_count == 2 * len(registers)
        assert len(wire) == 9 + 2 * len(registers)

        dec_tx, dec_unit, dec_fc, dec_regs = decode_modbus_response(wire)
        assert dec_tx == 0x1234
        assert dec_unit == 0x07
        assert dec_fc == function_code
        assert dec_regs == registers

    def test_modbus_registers_to_frame(self) -> None:
        registers = [-32768, -1000, 0, 1500, 32767]
        wire = encode_modbus_response(
            transaction_id=55,
            unit_id=1,
            function_code=0x04,
            registers=registers,
        )

        frame = modbus_registers_to_frame(
            wire,
            sensor_id="plc-compressor-3",
            seq_no=99,
            timestamp_ns=1_735_000_000_000_000_000,
            sample_rate_hz=2000.0,
            scale=0.001,
        )

        assert frame.sensor_id == "plc-compressor-3"
        assert frame.seq_no == 99
        assert frame.timestamp_ns == 1_735_000_000_000_000_000
        assert frame.sample_rate_hz == 2000.0
        assert frame.protocol == "modbus_tcp"
        assert frame.corrupted is False
        assert frame.values == pytest.approx((-32.768, -1.0, 0.0, 1.5, 32.767))

    def test_empty_and_max_registers(self) -> None:
        wire_empty = encode_modbus_response(1, 1, 0x03, [])
        assert decode_modbus_response(wire_empty) == (1, 1, 0x03, [])

        max_regs = [i - 64 for i in range(127)]
        wire_max = encode_modbus_response(65535, 255, 0x04, max_regs)
        assert decode_modbus_response(wire_max) == (65535, 255, 0x04, max_regs)

        with pytest.raises(ValueError, match="Too many"):
            encode_modbus_response(1, 1, 0x03, [0] * 128)

    @pytest.mark.parametrize("bad_reg", [-32769, 32768])
    def test_register_out_of_int16_range_raises(self, bad_reg: int) -> None:
        with pytest.raises(ValueError, match="int16"):
            encode_modbus_response(1, 1, 0x03, [bad_reg])

    def test_modbus_decode_validation_errors(self) -> None:
        valid = bytearray(encode_modbus_response(10, 2, 0x03, [100, -100]))

        # Truncated header
        with pytest.raises(ValueError, match="Truncated"):
            decode_modbus_response(bytes(valid[:6]))

        # Truncated register data
        with pytest.raises(ValueError, match="Truncated"):
            decode_modbus_response(bytes(valid[:-1]))

        # Trailing byte
        with pytest.raises(ValueError, match="Trailing"):
            decode_modbus_response(bytes(valid) + b"\x00")

        # Non-zero protocol_id
        bad_proto = bytearray(valid)
        bad_proto[2:4] = struct.pack(">H", 1)
        with pytest.raises(ValueError, match="protocol_id"):
            decode_modbus_response(bytes(bad_proto))

        # Unsupported / exception function code
        bad_fc = bytearray(valid)
        bad_fc[7] = 0x83
        with pytest.raises(ValueError, match="function code"):
            decode_modbus_response(bytes(bad_fc))

        # Odd byte_count
        odd_bc = bytearray(valid)
        odd_bc[8] = 3
        with pytest.raises(ValueError, match="even"):
            decode_modbus_response(bytes(odd_bc))

        # MBAP length mismatch
        bad_len = bytearray(valid)
        bad_len[4:6] = struct.pack(">H", 99)
        with pytest.raises(ValueError, match="MBAP length"):
            decode_modbus_response(bytes(bad_len))


# ---------------------------------------------------------------------------
# MQTT v3.1.1 PUBLISH Packet Codec
# ---------------------------------------------------------------------------
class TestMQTTPublishCodec:
    @pytest.mark.parametrize(
        ("value", "expected_bytes"),
        [
            (0, b"\x00"),
            (127, b"\x7f"),
            (128, b"\x80\x01"),
            (16_383, b"\xff\x7f"),
            (16_384, b"\x80\x80\x01"),
            (2_097_151, b"\xff\xff\x7f"),
            (2_097_152, b"\x80\x80\x80\x01"),
            (268_435_455, b"\xff\xff\xff\x7f"),
        ],
    )
    def test_remaining_length_varint_boundaries(self, value: int, expected_bytes: bytes) -> None:
        encoded = _encode_mqtt_remaining_length(value)
        assert encoded == expected_bytes
        decoded_val, next_pos = _decode_mqtt_remaining_length(b"\x30" + encoded, offset=1)
        assert decoded_val == value
        assert next_pos == 1 + len(expected_bytes)

    @pytest.mark.parametrize("qos,packet_id", [(0, None), (1, 1), (1, 65535), (2, 4242)])
    def test_small_payload_1byte_remaining_length(self, qos: int, packet_id: int | None) -> None:
        topic = "edge/motor1/vib"
        payload = b"hello-edgepulse"  # total remaining length < 127
        packet = encode_mqtt_publish(topic, payload, qos=qos, packet_id=packet_id)

        assert packet[0] == (0x30 | (qos << 1))
        # Remaining length fits in 1 byte (MSB clear)
        assert (packet[1] & 0x80) == 0

        dec_topic, dec_payload, dec_qos, dec_pid = decode_mqtt_publish(packet)
        assert dec_topic == topic
        assert dec_payload == payload
        assert dec_qos == qos
        assert dec_pid == packet_id

    @pytest.mark.parametrize("qos,packet_id", [(0, None), (1, 1024)])
    def test_medium_payload_2byte_remaining_length(self, qos: int, packet_id: int | None) -> None:
        topic = "plant/line4/bearing"
        payload = bytes(range(200))  # 200B -> remaining length > 127 -> 2-byte varint
        packet = encode_mqtt_publish(topic, payload, qos=qos, packet_id=packet_id)

        assert packet[0] == (0x30 | (qos << 1))
        # 2-byte remaining length: byte 1 has continuation bit set, byte 2 clear
        assert (packet[1] & 0x80) != 0
        assert (packet[2] & 0x80) == 0

        dec_topic, dec_payload, dec_qos, dec_pid = decode_mqtt_publish(packet)
        assert dec_topic == topic
        assert dec_payload == payload
        assert dec_qos == qos
        assert dec_pid == packet_id

    @pytest.mark.parametrize("qos,packet_id", [(0, None), (1, 7777)])
    def test_large_payload_3byte_remaining_length(self, qos: int, packet_id: int | None) -> None:
        topic = "plant/turbine/raw"
        payload = b"\xde\xad\xbe\xef" * 5000  # 20,000B (>16,384B) -> 3-byte varint
        packet = encode_mqtt_publish(topic, payload, qos=qos, packet_id=packet_id)

        assert packet[0] == (0x30 | (qos << 1))
        # 3-byte remaining length: bytes 1 & 2 have continuation bit set, byte 3 clear
        assert (packet[1] & 0x80) != 0
        assert (packet[2] & 0x80) != 0
        assert (packet[3] & 0x80) == 0

        dec_topic, dec_payload, dec_qos, dec_pid = decode_mqtt_publish(packet)
        assert dec_topic == topic
        assert dec_payload == payload
        assert dec_qos == qos
        assert dec_pid == packet_id

    def test_edgepulse_frame_over_mqtt_publish(self) -> None:
        frame = TelemetryFrame(
            sensor_id="turbine-07",
            seq_no=512,
            timestamp_ns=1_735_000_000_555_000,
            sample_rate_hz=8000.0,
            values=tuple(float(i) * 0.25 for i in range(64)),
        )
        ep_bytes = encode_edgepulse_frame(frame)
        mqtt_pkt = encode_mqtt_publish("telemetry/turbine-07", ep_bytes, qos=1, packet_id=512)

        topic, payload, qos, pid = decode_mqtt_publish(mqtt_pkt)
        assert topic == "telemetry/turbine-07"
        assert qos == 1
        assert pid == 512

        decoded_frame = decode_edgepulse_frame(payload)
        assert decoded_frame.sensor_id == frame.sensor_id
        assert decoded_frame.seq_no == frame.seq_no
        assert decoded_frame.values == pytest.approx(frame.values, rel=1e-6)

    def test_mqtt_encode_and_decode_errors(self) -> None:
        # QoS validation
        with pytest.raises(ValueError, match="QoS"):
            encode_mqtt_publish("a/b", b"x", qos=3)
        with pytest.raises(ValueError, match="packet_id"):
            encode_mqtt_publish("a/b", b"x", qos=0, packet_id=1)
        with pytest.raises(ValueError, match="packet_id"):
            encode_mqtt_publish("a/b", b"x", qos=1, packet_id=None)
        with pytest.raises(ValueError, match="packet_id"):
            encode_mqtt_publish("a/b", b"x", qos=1, packet_id=0)
        with pytest.raises(ValueError, match="empty"):
            encode_mqtt_publish("", b"x", qos=0)

        # Wrong packet type (e.g., CONNECT 0x10)
        with pytest.raises(ValueError, match="packet type"):
            decode_mqtt_publish(b"\x10\x05hello")

        # Invalid QoS = 3 in fixed header (0x36)
        with pytest.raises(ValueError, match="QoS"):
            decode_mqtt_publish(b"\x36\x05\x00\x01a\x00\x01")

        # Malformed 5-byte remaining length (continuation bit set on 4th byte)
        with pytest.raises(ValueError, match="exceeds 4 bytes"):
            decode_mqtt_publish(b"\x30\x80\x80\x80\x80\x01")

        # Truncated remaining length
        with pytest.raises(ValueError, match="Truncated"):
            decode_mqtt_publish(b"\x30\x80")

        # Truncated payload & trailing bytes
        valid = encode_mqtt_publish("a/b", b"payload", qos=1, packet_id=9)
        with pytest.raises(ValueError, match="Truncated"):
            decode_mqtt_publish(valid[:-1])
        with pytest.raises(ValueError, match="Trailing"):
            decode_mqtt_publish(valid + b"\x00")
