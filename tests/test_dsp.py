"""Unit tests for strictly causal DSP feature extraction and sliding-window streaming."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgepulse.dsp import SlidingWindowProcessor, extract_spectral_features
from edgepulse.models import TelemetryFrame


def _sine_wave(
    *,
    amplitude: float,
    freq_hz: float,
    sample_rate_hz: float,
    n_samples: int,
    dc_offset: float = 0.0,
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    return dc_offset + amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def test_pure_sine_wave_features_and_parseval() -> None:
    sample_rate_hz = 12_000.0
    n = 1024
    amplitude = 2.5
    # Exact bin-aligned frequency (10 cycles in window -> 117.1875 Hz, inside low band 10-250 Hz)
    bin_hz = sample_rate_hz / n
    freq_hz = 10.0 * bin_hz
    samples = _sine_wave(
        amplitude=amplitude,
        freq_hz=freq_hz,
        sample_rate_hz=sample_rate_hz,
        n_samples=n,
    )

    feat = extract_spectral_features(
        samples,
        sensor_id="motor-1",
        window_idx=0,
        timestamp_ns=1_000_000_000,
        sample_rate_hz=sample_rate_hz,
    )

    expected_rms = amplitude / math.sqrt(2.0)
    expected_energy = (amplitude**2) / 2.0

    assert feat.stuck_signal is False
    assert abs(feat.dominant_freq_hz - freq_hz) <= bin_hz
    assert feat.rms == pytest.approx(expected_rms, rel=1e-9)
    assert feat.peak_to_peak == pytest.approx(2.0 * amplitude, rel=1e-2)
    assert feat.crest_factor == pytest.approx(math.sqrt(2.0), rel=1e-2)
    assert 0.0 <= feat.spectral_entropy < 0.25
    assert feat.total_spectral_energy == pytest.approx(expected_energy, rel=1e-2)
    assert feat.band_low_energy == pytest.approx(feat.total_spectral_energy, rel=1e-3)
    assert feat.band_mid_energy < 1e-6 * feat.total_spectral_energy
    assert feat.band_high_energy < 1e-6 * feat.total_spectral_energy
    assert feat.harmonic_ratio < 1e-3


@pytest.mark.parametrize(
    ("freq_hz", "expected_band"),
    [
        (120.0, "low"),
        (750.0, "mid"),
        (3200.0, "high"),
    ],
)
def test_pure_sine_band_energy_placement(freq_hz: float, expected_band: str) -> None:
    sample_rate_hz = 16_000.0
    n = 1024
    bin_hz = sample_rate_hz / n
    samples = _sine_wave(
        amplitude=1.8,
        freq_hz=freq_hz,
        sample_rate_hz=sample_rate_hz,
        n_samples=n,
        dc_offset=5.0,  # Verify DC removal does not pollute spectrum
    )

    feat = extract_spectral_features(
        samples,
        sensor_id="pump-a",
        window_idx=3,
        timestamp_ns=2_000_000_000,
        sample_rate_hz=sample_rate_hz,
    )

    assert abs(feat.dominant_freq_hz - freq_hz) <= bin_hz
    assert feat.spectral_entropy < 0.25
    assert feat.total_spectral_energy == pytest.approx((1.8**2) / 2.0, rel=0.03)

    bands = {
        "low": feat.band_low_energy,
        "mid": feat.band_mid_energy,
        "high": feat.band_high_energy,
    }
    assert bands[expected_band] > 0.98 * feat.total_spectral_energy
    for name, energy in bands.items():
        if name != expected_band:
            assert energy < 0.01 * feat.total_spectral_energy


def test_multi_harmonic_signal_harmonic_ratio() -> None:
    sample_rate_hz = 12_000.0
    n = 1024
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    f0 = 120.0
    samples = (
        1.0 * np.sin(2.0 * np.pi * f0 * t)
        + 0.6 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )

    feat = extract_spectral_features(
        samples,
        sensor_id="gearbox-1",
        window_idx=1,
        timestamp_ns=3_000_000_000,
        sample_rate_hz=sample_rate_hz,
    )

    bin_hz = sample_rate_hz / n
    assert abs(feat.dominant_freq_hz - f0) <= bin_hz
    # Expected energy ratio: (0.6^2 + 0.45^2) / (1.0^2 + 0.6^2 + 0.45^2) ~= 0.36
    assert feat.harmonic_ratio > 0.2
    assert feat.harmonic_ratio == pytest.approx(0.5625 / 1.5625, abs=0.05)


def test_impulsive_fault_spike_kurtosis_and_crest_factor_jump() -> None:
    sample_rate_hz = 12_000.0
    n = 1024
    baseline = _sine_wave(
        amplitude=1.0,
        freq_hz=120.0,
        sample_rate_hz=sample_rate_hz,
        n_samples=n,
    )
    spiked = baseline.copy()
    spiked[512] += 18.0

    healthy = extract_spectral_features(
        baseline,
        sensor_id="bearing-1",
        window_idx=0,
        timestamp_ns=100,
        sample_rate_hz=sample_rate_hz,
    )
    faulty = extract_spectral_features(
        spiked,
        sensor_id="bearing-1",
        window_idx=1,
        timestamp_ns=200,
        sample_rate_hz=sample_rate_hz,
    )

    assert faulty.kurtosis > healthy.kurtosis + 50.0
    assert faulty.crest_factor > healthy.crest_factor * 4.0
    assert faulty.stuck_signal is False


@pytest.mark.parametrize("constant_value", [0.0, 4.25, -12.7])
def test_constant_stuck_signal_safe_and_finite(constant_value: float) -> None:
    samples = np.full(1024, constant_value, dtype=np.float64)

    feat = extract_spectral_features(
        samples,
        sensor_id="stuck-sensor",
        window_idx=7,
        timestamp_ns=9_000_000,
        sample_rate_hz=10_000.0,
    )

    assert feat.stuck_signal is True
    assert feat.peak_to_peak == 0.0
    assert feat.rms == pytest.approx(abs(constant_value))
    assert feat.kurtosis == 0.0
    assert feat.skewness == 0.0
    assert feat.dominant_freq_hz == 0.0
    assert feat.spectral_centroid_hz == 0.0
    assert feat.spectral_entropy == 0.0
    assert feat.band_low_energy == 0.0
    assert feat.band_mid_energy == 0.0
    assert feat.band_high_energy == 0.0
    assert feat.total_spectral_energy == 0.0
    assert feat.harmonic_ratio == 0.0
    assert all(math.isfinite(v) for v in feat.as_vector())


def test_sliding_window_processor_hop_by_hop_streaming() -> None:
    sample_rate_hz = 12_000.0
    window_size = 1024
    hop_size = 512
    chunk_size = 256
    total_samples = 2560  # 10 chunks -> windows at [0:1024], [512:1536], [1024:2048], [1536:2560]

    signal = _sine_wave(
        amplitude=1.5,
        freq_hz=300.0,
        sample_rate_hz=sample_rate_hz,
        n_samples=total_samples,
    )

    proc = SlidingWindowProcessor(window_size=window_size, hop_size=hop_size)
    emitted_counts: list[int] = []
    emitted_features = []

    for seq_no in range(total_samples // chunk_size):
        start = seq_no * chunk_size
        chunk = tuple(float(v) for v in signal[start : start + chunk_size])
        frame = TelemetryFrame(
            sensor_id="motor-1",
            seq_no=seq_no,
            timestamp_ns=(seq_no + 1) * 1_000_000,
            sample_rate_hz=sample_rate_hz,
            values=chunk,
        )
        out = proc.push_frame(frame)
        emitted_counts.append(len(out))
        emitted_features.extend(out)

    # Chunks of 256: emit on chunk 3 (1024), 5 (1536), 7 (2048), 9 (2560)
    assert emitted_counts == [0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
    assert len(emitted_features) == 4
    assert proc.window_count("motor-1") == 4
    assert proc.pending_samples("motor-1") == 512

    for idx, feat in enumerate(emitted_features):
        slice_start = idx * hop_size
        expected = extract_spectral_features(
            signal[slice_start : slice_start + window_size],
            sensor_id="motor-1",
            window_idx=idx,
            timestamp_ns=feat.timestamp_ns,
            sample_rate_hz=sample_rate_hz,
        )
        assert feat == expected


def test_sliding_window_processor_large_frame_and_multi_sensor_isolation() -> None:
    sample_rate_hz = 12_000.0
    proc = SlidingWindowProcessor(window_size=512, hop_size=256)

    sig_a = _sine_wave(amplitude=1.0, freq_hz=150.0, sample_rate_hz=sample_rate_hz, n_samples=1024)
    sig_b = _sine_wave(amplitude=2.0, freq_hz=800.0, sample_rate_hz=sample_rate_hz, n_samples=512)

    # Push 1024 samples in a single frame for sensor A -> emits 3 windows: [0:512], [256:768], [512:1024]
    out_a = proc.push_frame(
        TelemetryFrame(
            sensor_id="sensor-a",
            seq_no=0,
            timestamp_ns=10_000,
            sample_rate_hz=sample_rate_hz,
            values=tuple(float(v) for v in sig_a),
        )
    )
    assert [f.window_idx for f in out_a] == [0, 1, 2]
    assert all(f.sensor_id == "sensor-a" for f in out_a)

    # Corrupted frame for sensor B must be ignored
    out_corrupt = proc.push_frame(
        TelemetryFrame(
            sensor_id="sensor-b",
            seq_no=0,
            timestamp_ns=11_000,
            sample_rate_hz=sample_rate_hz,
            values=(999.0,) * 512,
            corrupted=True,
        )
    )
    assert out_corrupt == []
    assert proc.pending_samples("sensor-b") == 0

    # Valid frame for sensor B emits independently starting at window_idx=0
    out_b = proc.push_frame(
        TelemetryFrame(
            sensor_id="sensor-b",
            seq_no=1,
            timestamp_ns=12_000,
            sample_rate_hz=sample_rate_hz,
            values=tuple(float(v) for v in sig_b),
        )
    )
    assert len(out_b) == 1
    assert out_b[0].sensor_id == "sensor-b"
    assert out_b[0].window_idx == 0
    assert abs(out_b[0].dominant_freq_hz - 800.0) <= sample_rate_hz / 512
    assert abs(out_a[0].dominant_freq_hz - 150.0) <= sample_rate_hz / 512

    proc.reset("sensor-a")
    assert proc.pending_samples("sensor-a") == 0
    assert proc.window_count("sensor-a") == 0
    assert proc.window_count("sensor-b") == 1


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="sample_rate_hz"):
        extract_spectral_features(
            [1.0, 2.0, 3.0],
            sensor_id="s",
            window_idx=0,
            timestamp_ns=0,
            sample_rate_hz=0.0,
        )

    with pytest.raises(ValueError, match="non-empty"):
        extract_spectral_features(
            [],
            sensor_id="s",
            window_idx=0,
            timestamp_ns=0,
            sample_rate_hz=1000.0,
        )

    with pytest.raises(ValueError, match="finite"):
        extract_spectral_features(
            [1.0, float("nan"), 2.0],
            sensor_id="s",
            window_idx=0,
            timestamp_ns=0,
            sample_rate_hz=1000.0,
        )

    with pytest.raises(ValueError, match="window_size"):
        SlidingWindowProcessor(window_size=1, hop_size=1)

    with pytest.raises(ValueError, match="hop_size"):
        SlidingWindowProcessor(window_size=16, hop_size=0)
