"""Hypothesis property-based fuzz tests for mathematical and wire-integrity invariants."""

from __future__ import annotations

import zlib

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from stopcast.conformal import finite_sample_conformal_quantile

from edgepulse.invariants import (
    MQTT_MAX_REMAINING_LENGTH,
    PARSEVAL_REL_TOL,
    decode_mqtt_remaining_length,
    encode_mqtt_remaining_length,
    verify_conformal_quantile_monotonicity,
    verify_crc32_integrity,
    verify_mqtt_remaining_length_roundtrip,
    verify_parseval_energy,
)

# ---------------------------------------------------------------------------
# 1. Parseval's theorem energy conservation
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    data=st.data(),
    n=st.integers(min_value=64, max_value=2048),
    window_kind=st.sampled_from(["hann", "hamming", "blackman", "rectangular", "random"]),
)
def test_fuzz_parseval_energy_conservation(
    data: st.DataObject,
    n: int,
    window_kind: str,
) -> None:
    """Parseval's theorem holds within < 1e-6 relative error for arbitrary finite arrays."""
    samples = data.draw(
        hnp.arrays(
            dtype=np.float64,
            shape=n,
            elements=st.floats(
                min_value=-1e6,
                max_value=1e6,
                allow_nan=False,
                allow_infinity=False,
            ),
        )
    )
    if window_kind == "hann":
        window = np.hanning(n)
    elif window_kind == "hamming":
        window = np.hamming(n)
    elif window_kind == "blackman":
        window = np.blackman(n)
    elif window_kind == "rectangular":
        window = np.ones(n, dtype=np.float64)
    else:
        window = data.draw(
            hnp.arrays(
                dtype=np.float64,
                shape=n,
                elements=st.floats(
                    min_value=0.0,
                    max_value=1.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
            )
        )

    time_energy, freq_energy, rel_error = verify_parseval_energy(samples, window)
    assert time_energy >= 0.0
    assert freq_energy >= 0.0
    assert rel_error < PARSEVAL_REL_TOL


def test_parseval_edge_cases() -> None:
    """Verify zero signals, odd/even lengths, subnormals, and input validation."""
    zeros = np.zeros(128, dtype=np.float64)
    t_e, f_e, err = verify_parseval_energy(zeros, np.hanning(128))
    assert (t_e, f_e, err) == (0.0, 0.0, 0.0)

    # Odd length (tests Nyquist-free rfft weighting)
    odd_samples = np.linspace(-3.0, 3.0, 127, dtype=np.float64)
    t_e, f_e, err = verify_parseval_energy(odd_samples, np.hanning(127))
    assert t_e > 0.0 and f_e > 0.0 and err < PARSEVAL_REL_TOL

    # Tiny values where naive per-sample squaring underflows to 0.0 while FFT energy does not
    tiny = np.full(1024, 1e-162, dtype=np.float64)
    t_e, f_e, err = verify_parseval_energy(tiny, np.ones(1024, dtype=np.float64))
    assert t_e > 0.0 and f_e > 0.0 and err < PARSEVAL_REL_TOL

    with pytest.raises(ValueError):
        verify_parseval_energy(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        verify_parseval_energy(np.array([1.0, np.nan]), np.array([1.0, 1.0]))


# ---------------------------------------------------------------------------
# 2. MQTT variable-length remaining-length bijection (1..4 bytes)
# ---------------------------------------------------------------------------

_MQTT_LENGTH_STRATEGY = st.one_of(
    st.integers(min_value=0, max_value=127),  # 1-byte
    st.integers(min_value=128, max_value=16_383),  # 2-byte
    st.integers(min_value=16_384, max_value=2_097_151),  # 3-byte
    st.integers(min_value=2_097_152, max_value=MQTT_MAX_REMAINING_LENGTH),  # 4-byte
)


@settings(max_examples=100, deadline=None)
@given(length=_MQTT_LENGTH_STRATEGY)
@example(length=0)
@example(length=1)
@example(length=127)
@example(length=128)
@example(length=16_383)
@example(length=16_384)
@example(length=2_097_151)
@example(length=2_097_152)
@example(length=MQTT_MAX_REMAINING_LENGTH)
def test_fuzz_mqtt_remaining_length_bijection(length: int) -> None:
    """MQTT 1-4 byte base-128 varint encoding/decoding is a canonical bijection."""
    assert verify_mqtt_remaining_length_roundtrip(length)

    encoded = encode_mqtt_remaining_length(length)
    decoded, consumed = decode_mqtt_remaining_length(encoded)
    assert decoded == length
    assert consumed == len(encoded)
    assert 1 <= consumed <= 4

    # Trailing payload bytes after the varint must not alter decoding
    decoded_with_trailer, consumed_with_trailer = decode_mqtt_remaining_length(
        encoded + b"\xde\xad\xbe\xef"
    )
    assert decoded_with_trailer == length
    assert consumed_with_trailer == consumed


@settings(max_examples=100, deadline=None)
@given(a=_MQTT_LENGTH_STRATEGY, b=_MQTT_LENGTH_STRATEGY)
def test_fuzz_mqtt_remaining_length_injectivity(a: int, b: int) -> None:
    """Distinct lengths produce distinct byte sequences (injectivity)."""
    enc_a = encode_mqtt_remaining_length(a)
    enc_b = encode_mqtt_remaining_length(b)
    assert (a == b) == (enc_a == enc_b)


def test_mqtt_remaining_length_invalid_inputs() -> None:
    """Out-of-range integers and malformed wire bytes are rejected."""
    assert not verify_mqtt_remaining_length_roundtrip(-1)
    assert not verify_mqtt_remaining_length_roundtrip(MQTT_MAX_REMAINING_LENGTH + 1)
    assert not verify_mqtt_remaining_length_roundtrip(True)

    with pytest.raises(ValueError):
        encode_mqtt_remaining_length(-1)
    with pytest.raises(ValueError):
        encode_mqtt_remaining_length(MQTT_MAX_REMAINING_LENGTH + 1)
    with pytest.raises(ValueError):
        decode_mqtt_remaining_length(b"")
    with pytest.raises(ValueError):
        decode_mqtt_remaining_length(b"\x80")
    with pytest.raises(ValueError):
        decode_mqtt_remaining_length(b"\x80\x00")  # non-minimal encoding of 0
    with pytest.raises(ValueError):
        decode_mqtt_remaining_length(b"\x80\x80\x80\x80")  # > 4 bytes


# ---------------------------------------------------------------------------
# 3. CRC32 single-bit-flip detection (1..4096 bytes)
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    payload=st.binary(min_size=1, max_size=4096),
    data=st.data(),
)
def test_fuzz_crc32_single_bit_flip_detection(
    payload: bytes,
    data: st.DataObject,
) -> None:
    """Any single-bit flip in the payload or checksum is detected by CRC32."""
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    assert verify_crc32_integrity(payload, checksum)

    byte_idx = data.draw(st.integers(min_value=0, max_value=len(payload) - 1))
    bit_idx = data.draw(st.integers(min_value=0, max_value=7))
    corrupted = bytearray(payload)
    corrupted[byte_idx] ^= 1 << bit_idx
    assert not verify_crc32_integrity(bytes(corrupted), checksum)

    checksum_bit = data.draw(st.integers(min_value=0, max_value=31))
    assert not verify_crc32_integrity(payload, checksum ^ (1 << checksum_bit))


def test_crc32_invalid_checksum_bounds() -> None:
    """Out-of-range or boolean checksums fail verification."""
    payload = b"edgepulse-telemetry"
    valid = zlib.crc32(payload) & 0xFFFFFFFF
    assert verify_crc32_integrity(payload, valid)
    assert not verify_crc32_integrity(payload, -1)
    assert not verify_crc32_integrity(payload, valid + (1 << 32))
    assert not verify_crc32_integrity(payload, True)


# ---------------------------------------------------------------------------
# 4. Conformal quantile monotonicity
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    scores=hnp.arrays(
        dtype=np.float64,
        shape=st.integers(min_value=1, max_value=512),
        elements=st.floats(
            min_value=-1e6,
            max_value=1e6,
            allow_nan=False,
            allow_infinity=False,
        ),
    ),
    alpha_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    alpha_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_fuzz_conformal_quantile_monotonicity_pairs(
    scores: np.ndarray,
    alpha_a: float,
    alpha_b: float,
) -> None:
    """For any sorted alpha pair alpha_1 < alpha_2, q(alpha_1) >= q(alpha_2)."""
    alpha_1, alpha_2 = sorted((alpha_a, alpha_b))
    assert verify_conformal_quantile_monotonicity(scores, (alpha_1, alpha_2))

    q1 = finite_sample_conformal_quantile(scores, alpha_1)
    q2 = finite_sample_conformal_quantile(scores, alpha_2)
    assert q1 >= q2


@settings(max_examples=100, deadline=None)
@given(
    scores=hnp.arrays(
        dtype=np.float64,
        shape=st.integers(min_value=0, max_value=256),
        elements=st.floats(
            min_value=-1e6,
            max_value=1e6,
            allow_nan=False,
            allow_infinity=False,
        ),
    ),
    alphas=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=20,
    ),
)
def test_fuzz_conformal_quantile_monotonicity_grids(
    scores: np.ndarray,
    alphas: list[float],
) -> None:
    """Conformal quantiles are non-increasing across arbitrary alpha grids and score sizes."""
    assert verify_conformal_quantile_monotonicity(scores, sorted(alphas))
    assert verify_conformal_quantile_monotonicity(scores, alphas)
