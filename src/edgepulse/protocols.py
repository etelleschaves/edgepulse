"""Binary wire-protocol codecs for EdgePulse telemetry, Modbus TCP, and MQTT v3.1.1."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence

from edgepulse.models import TelemetryFrame

# ---------------------------------------------------------------------------
# EdgePulse Binary Frame Codec
# ---------------------------------------------------------------------------
# Big-endian wire layout:
#   magic          : 4s      (b"EP01")
#   version        : uint8   (1)
#   seq_no         : uint64
#   timestamp_ns   : uint64
#   sample_rate_hz : float32
#   sensor_id_len  : uint16  (byte length of UTF-8 sensor_id)
#   n_values       : uint32  (number of float32 samples)
#   sensor_id      : <sensor_id_len> bytes (UTF-8)
#   values         : <n_values> * float32 (big-endian)
#   crc32          : uint32  (zlib.crc32 of all preceding bytes)

EDGEPULSE_MAGIC = b"EP01"
EDGEPULSE_VERSION = 1
_EP_HEADER_STRUCT = struct.Struct(">4sBQQfHI")
_EP_CRC_STRUCT = struct.Struct(">I")
_EP_MIN_FRAME_LEN = _EP_HEADER_STRUCT.size + _EP_CRC_STRUCT.size

_UINT16_MAX = 0xFFFF
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_INT16_MIN = -32768
_INT16_MAX = 32767

# ---------------------------------------------------------------------------
# Modbus TCP Constants
# ---------------------------------------------------------------------------
# MBAP header (7 bytes): transaction_id (u16), protocol_id (u16=0),
# length (u16 = 1 + len(pdu)), unit_id (u8)
# PDU response: function_code (u8: 0x03 or 0x04), byte_count (u8),
# registers (signed int16 big-endian)

MODBUS_PROTOCOL_ID = 0
MODBUS_VALID_FUNCTION_CODES = frozenset({0x03, 0x04})
_MODBUS_HEADER_STRUCT = struct.Struct(">HHHBBB")  # MBAP (7B) + fc (1B) + byte_count (1B) = 9B
_MODBUS_MAX_REGISTERS = 127  # byte_count is uint8 and even -> max 254 bytes

# ---------------------------------------------------------------------------
# MQTT v3.1.1 Constants
# ---------------------------------------------------------------------------
_MQTT_PACKET_TYPE_PUBLISH = 0x30
_MQTT_MAX_REMAINING_LENGTH = 268_435_455  # 128**4 - 1 (4-byte variable-length int max)


def encode_edgepulse_frame(frame: TelemetryFrame) -> bytes:
    """Serialize a TelemetryFrame into a big-endian EdgePulse binary frame with CRC32."""
    sensor_id_bytes = frame.sensor_id.encode("utf-8")
    if len(sensor_id_bytes) > _UINT16_MAX:
        raise ValueError(f"sensor_id UTF-8 length exceeds {_UINT16_MAX} bytes")
    if not (0 <= frame.seq_no <= _UINT64_MAX):
        raise ValueError(f"seq_no out of uint64 range: {frame.seq_no}")
    if not (0 <= frame.timestamp_ns <= _UINT64_MAX):
        raise ValueError(f"timestamp_ns out of uint64 range: {frame.timestamp_ns}")
    n_values = len(frame.values)
    if n_values > _UINT32_MAX:
        raise ValueError(f"Number of values exceeds uint32 range: {n_values}")

    header = _EP_HEADER_STRUCT.pack(
        EDGEPULSE_MAGIC,
        EDGEPULSE_VERSION,
        frame.seq_no,
        frame.timestamp_ns,
        frame.sample_rate_hz,
        len(sensor_id_bytes),
        n_values,
    )
    values_bytes = struct.pack(f">{n_values}f", *frame.values) if n_values else b""
    body = header + sensor_id_bytes + values_bytes
    crc = zlib.crc32(body) & _UINT32_MAX
    return body + _EP_CRC_STRUCT.pack(crc)


def decode_edgepulse_frame(data: bytes) -> TelemetryFrame:
    """Deserialize and CRC32-verify a big-endian EdgePulse binary frame."""
    if len(data) < _EP_MIN_FRAME_LEN:
        raise ValueError(
            f"Truncated EdgePulse frame: expected at least {_EP_MIN_FRAME_LEN} bytes, got {len(data)}"
        )

    (
        magic,
        version,
        seq_no,
        timestamp_ns,
        sample_rate_hz,
        sensor_id_len,
        n_values,
    ) = _EP_HEADER_STRUCT.unpack_from(data, 0)

    if magic != EDGEPULSE_MAGIC:
        raise ValueError(f"Invalid EdgePulse magic: expected {EDGEPULSE_MAGIC!r}, got {magic!r}")
    if version != EDGEPULSE_VERSION:
        raise ValueError(
            f"Unsupported EdgePulse version: expected {EDGEPULSE_VERSION}, got {version}"
        )

    values_offset = _EP_HEADER_STRUCT.size + sensor_id_len
    crc_offset = values_offset + 4 * n_values
    expected_len = crc_offset + _EP_CRC_STRUCT.size

    if len(data) < expected_len:
        raise ValueError(
            f"Truncated EdgePulse frame: expected {expected_len} bytes, got {len(data)}"
        )
    if len(data) > expected_len:
        raise ValueError(
            f"Trailing bytes in EdgePulse frame: expected {expected_len} bytes, got {len(data)}"
        )

    (expected_crc,) = _EP_CRC_STRUCT.unpack_from(data, crc_offset)
    actual_crc = zlib.crc32(memoryview(data)[:crc_offset]) & _UINT32_MAX
    if actual_crc != expected_crc:
        raise ValueError(
            f"EdgePulse frame CRC32 mismatch: expected 0x{expected_crc:08x}, computed 0x{actual_crc:08x}"
        )

    sensor_id_raw = data[_EP_HEADER_STRUCT.size : values_offset]
    try:
        sensor_id = sensor_id_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in EdgePulse sensor_id") from exc

    values = struct.unpack_from(f">{n_values}f", data, values_offset) if n_values else ()

    return TelemetryFrame(
        sensor_id=sensor_id,
        seq_no=seq_no,
        timestamp_ns=timestamp_ns,
        sample_rate_hz=sample_rate_hz,
        values=values,
        protocol="edgepulse",
        corrupted=False,
    )


def encode_modbus_response(
    transaction_id: int,
    unit_id: int,
    function_code: int,
    registers: Sequence[int],
) -> bytes:
    """Encode a Modbus TCP Read Holding/Input Registers response (MBAP + PDU)."""
    if not (0 <= transaction_id <= _UINT16_MAX):
        raise ValueError(f"transaction_id out of uint16 range: {transaction_id}")
    if not (0 <= unit_id <= 0xFF):
        raise ValueError(f"unit_id out of uint8 range: {unit_id}")
    if function_code not in MODBUS_VALID_FUNCTION_CODES:
        raise ValueError(
            f"Unsupported Modbus function code: 0x{function_code:02x} (expected 0x03 or 0x04)"
        )
    if len(registers) > _MODBUS_MAX_REGISTERS:
        raise ValueError(
            f"Too many Modbus registers: {len(registers)} exceeds maximum {_MODBUS_MAX_REGISTERS}"
        )

    for idx, reg in enumerate(registers):
        if not (_INT16_MIN <= reg <= _INT16_MAX):
            raise ValueError(
                f"Register[{idx}] value {reg} out of signed int16 range [{_INT16_MIN}, {_INT16_MAX}]"
            )

    byte_count = 2 * len(registers)
    mbap_length = 1 + 2 + byte_count  # unit_id (1) + function_code (1) + byte_count (1) + data
    header = _MODBUS_HEADER_STRUCT.pack(
        transaction_id,
        MODBUS_PROTOCOL_ID,
        mbap_length,
        unit_id,
        function_code,
        byte_count,
    )
    reg_bytes = struct.pack(f">{len(registers)}h", *registers) if registers else b""
    return header + reg_bytes


def decode_modbus_response(data: bytes) -> tuple[int, int, int, list[int]]:
    """Decode a Modbus TCP Read Holding/Input Registers response into (tx_id, unit_id, fc, registers)."""
    if len(data) < _MODBUS_HEADER_STRUCT.size:
        raise ValueError(
            f"Truncated Modbus TCP response: expected at least {_MODBUS_HEADER_STRUCT.size} bytes, "
            f"got {len(data)}"
        )

    (
        transaction_id,
        protocol_id,
        mbap_length,
        unit_id,
        function_code,
        byte_count,
    ) = _MODBUS_HEADER_STRUCT.unpack_from(data, 0)

    if protocol_id != MODBUS_PROTOCOL_ID:
        raise ValueError(f"Invalid Modbus TCP protocol_id: expected 0, got {protocol_id}")
    if function_code not in MODBUS_VALID_FUNCTION_CODES:
        raise ValueError(
            f"Unsupported Modbus function code: 0x{function_code:02x} (expected 0x03 or 0x04)"
        )
    if byte_count % 2 != 0:
        raise ValueError(f"Invalid Modbus register byte_count (must be even): {byte_count}")

    expected_mbap_length = 3 + byte_count
    if mbap_length != expected_mbap_length:
        raise ValueError(
            f"Modbus MBAP length mismatch: header declares {mbap_length}, "
            f"byte_count implies {expected_mbap_length}"
        )

    expected_total_len = _MODBUS_HEADER_STRUCT.size + byte_count
    if len(data) < expected_total_len:
        raise ValueError(
            f"Truncated Modbus TCP response: expected {expected_total_len} bytes, got {len(data)}"
        )
    if len(data) > expected_total_len:
        raise ValueError(
            f"Trailing bytes in Modbus TCP response: expected {expected_total_len} bytes, "
            f"got {len(data)}"
        )

    n_registers = byte_count // 2
    registers = (
        list(struct.unpack_from(f">{n_registers}h", data, _MODBUS_HEADER_STRUCT.size))
        if n_registers
        else []
    )
    return transaction_id, unit_id, function_code, registers


def modbus_registers_to_frame(
    data: bytes,
    sensor_id: str,
    seq_no: int,
    timestamp_ns: int,
    sample_rate_hz: float,
    scale: float = 0.001,
) -> TelemetryFrame:
    """Decode a Modbus TCP response packet and scale signed int16 registers into a TelemetryFrame."""
    _, _, _, registers = decode_modbus_response(data)
    values = tuple(reg * scale for reg in registers)
    return TelemetryFrame(
        sensor_id=sensor_id,
        seq_no=seq_no,
        timestamp_ns=timestamp_ns,
        sample_rate_hz=sample_rate_hz,
        values=values,
        protocol="modbus_tcp",
        corrupted=False,
    )


def _encode_mqtt_remaining_length(length: int) -> bytes:
    """Encode an MQTT v3.1.1 variable-length remaining length integer (1-4 bytes)."""
    if not (0 <= length <= _MQTT_MAX_REMAINING_LENGTH):
        raise ValueError(
            f"MQTT remaining length out of range [0, {_MQTT_MAX_REMAINING_LENGTH}]: {length}"
        )
    out = bytearray()
    while True:
        encoded_byte = length % 128
        length //= 128
        if length > 0:
            encoded_byte |= 0x80
        out.append(encoded_byte)
        if length == 0:
            break
    return bytes(out)


def _decode_mqtt_remaining_length(data: bytes, offset: int = 1) -> tuple[int, int]:
    """Decode an MQTT v3.1.1 variable-length remaining length integer; returns (value, next_offset)."""
    multiplier = 1
    value = 0
    pos = offset
    for _ in range(4):
        if pos >= len(data):
            raise ValueError("Truncated MQTT remaining length")
        encoded_byte = data[pos]
        pos += 1
        value += (encoded_byte & 0x7F) * multiplier
        if (encoded_byte & 0x80) == 0:
            return value, pos
        multiplier *= 128
    raise ValueError("Malformed MQTT remaining length (exceeds 4 bytes)")


def encode_mqtt_publish(
    topic: str,
    payload: bytes,
    qos: int = 0,
    packet_id: int | None = None,
) -> bytes:
    """Encode an MQTT v3.1.1 PUBLISH packet with variable-length remaining length."""
    if qos not in (0, 1, 2):
        raise ValueError(f"Invalid MQTT QoS level: {qos} (expected 0, 1, or 2)")
    if qos == 0:
        if packet_id is not None:
            raise ValueError("MQTT PUBLISH with QoS 0 must not include a packet_id")
    else:
        if packet_id is None or not (1 <= packet_id <= _UINT16_MAX):
            raise ValueError(
                f"MQTT PUBLISH with QoS {qos} requires packet_id in [1, {_UINT16_MAX}], "
                f"got {packet_id!r}"
            )

    topic_bytes = topic.encode("utf-8")
    if not topic_bytes:
        raise ValueError("MQTT topic must not be empty")
    if len(topic_bytes) > _UINT16_MAX:
        raise ValueError(f"MQTT topic UTF-8 length exceeds {_UINT16_MAX} bytes")

    variable_header = struct.pack(">H", len(topic_bytes)) + topic_bytes
    if qos > 0:
        assert packet_id is not None
        variable_header += struct.pack(">H", packet_id)

    remaining_length = len(variable_header) + len(payload)
    fixed_header = bytes([_MQTT_PACKET_TYPE_PUBLISH | (qos << 1)]) + _encode_mqtt_remaining_length(
        remaining_length
    )
    return fixed_header + variable_header + payload


def decode_mqtt_publish(data: bytes) -> tuple[str, bytes, int, int | None]:
    """Decode an MQTT v3.1.1 PUBLISH packet into (topic, payload, qos, packet_id)."""
    if len(data) < 2:
        raise ValueError(
            f"Truncated MQTT PUBLISH packet: expected at least 2 bytes, got {len(data)}"
        )

    first_byte = data[0]
    if (first_byte & 0xF0) != _MQTT_PACKET_TYPE_PUBLISH:
        raise ValueError(
            f"Invalid MQTT packet type: expected PUBLISH (0x30), got 0x{first_byte & 0xF0:02x}"
        )

    qos = (first_byte >> 1) & 0x03
    if qos not in (0, 1, 2):
        raise ValueError(f"Invalid MQTT PUBLISH QoS bits: {qos}")

    remaining_length, pos = _decode_mqtt_remaining_length(data, offset=1)
    expected_end = pos + remaining_length
    if len(data) < expected_end:
        raise ValueError(
            f"Truncated MQTT PUBLISH packet: expected {expected_end} bytes, got {len(data)}"
        )
    if len(data) > expected_end:
        raise ValueError(
            f"Trailing bytes in MQTT PUBLISH packet: expected {expected_end} bytes, got {len(data)}"
        )

    if pos + 2 > expected_end:
        raise ValueError("Truncated MQTT PUBLISH topic length")
    (topic_len,) = struct.unpack_from(">H", data, pos)
    pos += 2
    if topic_len == 0:
        raise ValueError("MQTT PUBLISH topic must not be empty")
    if pos + topic_len > expected_end:
        raise ValueError("Truncated MQTT PUBLISH topic name")

    try:
        topic = data[pos : pos + topic_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in MQTT PUBLISH topic") from exc
    pos += topic_len

    packet_id: int | None = None
    if qos > 0:
        if pos + 2 > expected_end:
            raise ValueError("Truncated MQTT PUBLISH packet_id")
        (packet_id,) = struct.unpack_from(">H", data, pos)
        pos += 2
        if packet_id == 0:
            raise ValueError("Invalid MQTT PUBLISH packet_id: 0 is forbidden for QoS > 0")

    payload = bytes(data[pos:expected_end])
    return topic, payload, qos, packet_id
