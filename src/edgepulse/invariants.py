"""Reusable mathematical and wire-integrity invariant verification helpers."""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence

import numpy as np

PARSEVAL_REL_TOL: float = 1e-6
MQTT_MAX_REMAINING_LENGTH: int = 268_435_455  # 0x0FFFFFFF = 128**4 - 1
CRC32_MASK: int = 0xFFFFFFFF


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample upper conformal quantile at miscoverage level ``alpha``.

    Returns ``+inf`` when ``ceil((1 - alpha) * (n + 1)) > n`` (honest abstention under tiny ``n``).
    """
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0 or alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float("-inf")
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k > n:
        return float("inf")
    # 1-indexed k-th order statistic -> 0-indexed k - 1
    return float(np.partition(arr, k - 1)[k - 1])


def verify_parseval_energy(
    samples: np.ndarray,
    window: np.ndarray,
) -> tuple[float, float, float]:
    """Verify Parseval's energy conservation theorem for a windowed real signal.

    Computes the discrete time-domain energy ``sum((samples * window) ** 2)``,
    the one-sided real FFT frequency-domain energy, and their relative error.
    Uses exact power-of-two exponent scaling internally so subnormal inputs do
    not suffer asymmetric underflow between time and frequency domains.

    Returns ``(time_energy, freq_energy, rel_error)`` where ``rel_error < 1e-6``
    confirms Parseval's theorem holds within floating-point tolerance.
    """
    x = np.asarray(samples, dtype=np.float64)
    w = np.asarray(window, dtype=np.float64)
    if x.ndim != 1 or w.ndim != 1:
        raise ValueError("samples and window must be 1D arrays")
    if x.size == 0:
        raise ValueError("samples must be non-empty")
    if x.size != w.size:
        raise ValueError(f"samples length ({x.size}) must match window length ({w.size})")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w))):
        raise ValueError("samples and window must contain only finite values")

    windowed = x * w
    if not np.all(np.isfinite(windowed)):
        raise OverflowError("samples * window overflowed float64")

    max_abs = float(np.max(np.abs(windowed)))
    if max_abs == 0.0:
        return (0.0, 0.0, 0.0)

    _, exp = math.frexp(max_abs)
    shift = max(-1000, min(1000, -exp))
    scale = math.ldexp(1.0, shift)
    scaled = windowed * scale

    scaled_time = float(np.sum(scaled * scaled))

    spectrum = np.fft.rfft(scaled)
    power = (spectrum.real * spectrum.real) + (spectrum.imag * spectrum.imag)
    weights = np.full(spectrum.size, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if scaled.size % 2 == 0:
        weights[-1] = 1.0
    scaled_freq = float(np.sum(power * weights) / scaled.size)

    denom = max(scaled_time, scaled_freq)
    rel_error = 0.0 if denom == 0.0 else abs(scaled_time - scaled_freq) / denom

    time_energy = math.ldexp(scaled_time, -2 * shift)
    freq_energy = math.ldexp(scaled_freq, -2 * shift)
    return (time_energy, freq_energy, rel_error)


def verify_crc32_integrity(payload: bytes, checksum: int) -> bool:
    """Return True iff ``checksum`` matches the unsigned IEEE 802.3 CRC32 of ``payload``."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be a bytes-like object")
    if isinstance(checksum, bool) or not isinstance(checksum, int):
        return False
    if not (0 <= checksum <= CRC32_MASK):
        return False
    return (zlib.crc32(payload) & CRC32_MASK) == checksum


def encode_mqtt_remaining_length(length: int) -> bytes:
    """Encode a non-negative integer into MQTT 1-4 byte base-128 variable-length format."""
    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError("length must be an integer")
    if not (0 <= length <= MQTT_MAX_REMAINING_LENGTH):
        raise ValueError(
            f"MQTT remaining length must be in [0, {MQTT_MAX_REMAINING_LENGTH}], got {length}"
        )

    out = bytearray()
    value = length
    while True:
        encoded_byte = value & 0x7F
        value >>= 7
        if value > 0:
            encoded_byte |= 0x80
        out.append(encoded_byte)
        if value == 0:
            break
    return bytes(out)


def decode_mqtt_remaining_length(
    data: bytes | bytearray | memoryview,
    offset: int = 0,
) -> tuple[int, int]:
    """Decode an MQTT 1-4 byte base-128 variable-length integer starting at ``offset``.

    Returns ``(length, bytes_consumed)``. Raises ``ValueError`` if truncated,
    exceeds 4 bytes, or uses a non-minimal encoding.
    """
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")

    multiplier = 1
    value = 0
    pos = offset
    total_len = len(data)

    for i in range(4):
        if pos >= total_len:
            raise ValueError("Truncated MQTT remaining length encoding")
        encoded_byte = data[pos]
        pos += 1
        value += (encoded_byte & 0x7F) * multiplier
        if (encoded_byte & 0x80) == 0:
            if i > 0 and encoded_byte == 0:
                raise ValueError("Non-minimal MQTT remaining length encoding")
            return value, i + 1
        multiplier *= 128

    raise ValueError("Malformed MQTT remaining length: exceeds 4 bytes")


def _expected_mqtt_encoded_len(length: int) -> int:
    if length < 128:
        return 1
    if length < 16_384:
        return 2
    if length < 2_097_152:
        return 3
    return 4


def verify_mqtt_remaining_length_roundtrip(length: int) -> bool:
    """Verify MQTT 1-4 byte base-128 varint encoding/decoding bijection for ``length``.

    Returns ``False`` for out-of-range inputs outside ``[0, 268435455]``.
    """
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or not (0 <= length <= MQTT_MAX_REMAINING_LENGTH)
    ):
        return False

    encoded = encode_mqtt_remaining_length(length)
    expected_len = _expected_mqtt_encoded_len(length)
    if len(encoded) != expected_len:
        return False
    if any((b & 0x80) == 0 for b in encoded[:-1]) or (encoded[-1] & 0x80) != 0:
        return False

    decoded, consumed = decode_mqtt_remaining_length(encoded)
    if decoded != length or consumed != len(encoded):
        return False

    return encode_mqtt_remaining_length(decoded) == encoded


def verify_conformal_quantile_monotonicity(
    scores: np.ndarray,
    alphas: Sequence[float],
) -> bool:
    """Verify ``q(alpha_1) >= q(alpha_2)`` whenever ``alpha_1 < alpha_2``.

    Uses :func:`finite_sample_conformal_quantile`.
    """
    alpha_list = [float(a) for a in alphas]
    if any(math.isnan(a) for a in alpha_list):
        raise ValueError("alphas must not contain NaN")
    if len(alpha_list) < 2:
        return True

    sorted_alphas = sorted(alpha_list)
    arr = np.asarray(scores, dtype=np.float64)
    quantiles = [finite_sample_conformal_quantile(arr, alpha) for alpha in sorted_alphas]

    for i in range(len(quantiles) - 1):
        q1 = quantiles[i]
        q2 = quantiles[i + 1]
        if math.isnan(q1) or math.isnan(q2):
            return False
        if sorted_alphas[i] < sorted_alphas[i + 1] and q1 < q2:
            return False
    return True
