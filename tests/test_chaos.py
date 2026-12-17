"""Unit tests for deterministic chaos and fault injection."""

from __future__ import annotations

import numpy as np
import pytest

from edgepulse.chaos import ChaosInjector, ChaosStats
from edgepulse.models import ChaosConfig, TelemetryFrame


def _make_frames(
    count: int = 100,
    samples_per_frame: int = 16,
    sample_rate_hz: float = 1024.0,
    sensor_id: str = "motor-01",
    base_ts_ns: int = 1_700_000_000_000_000_000,
    zeros: bool = False,
) -> list[TelemetryFrame]:
    step_ns = int(1_000_000_000 * samples_per_frame / sample_rate_hz)
    frames: list[TelemetryFrame] = []
    for i in range(count):
        if zeros:
            vals = (0.0,) * samples_per_frame
        else:
            vals = tuple(float(i * samples_per_frame + j) for j in range(samples_per_frame))
        frames.append(
            TelemetryFrame(
                sensor_id=sensor_id,
                seq_no=i,
                timestamp_ns=base_ts_ns + i * step_ns,
                sample_rate_hz=sample_rate_hz,
                values=vals,
            )
        )
    return frames


def test_zero_chaos_passthrough() -> None:
    src = _make_frames(count=50)
    injector = ChaosInjector(ChaosConfig())
    assert injector.is_noop is True

    out = list(injector.apply(src))
    assert len(out) == len(src)
    for orig, emitted in zip(src, out, strict=True):
        assert emitted is orig

    assert injector.stats == ChaosStats()
    assert injector.stats.total_dropped == 0


def test_determinism_across_identical_seeds() -> None:
    src = _make_frames(count=150, samples_per_frame=32, sample_rate_hz=2048.0)
    cfg = ChaosConfig(
        seed=1337,
        packet_drop_rate=0.1,
        burst_blackout_prob=0.04,
        burst_blackout_len=4,
        max_clock_skew_ms=15.0,
        out_of_order_prob=0.2,
        stuck_sensor_prob=0.05,
        stuck_duration_frames=3,
        gaussian_noise_std=0.25,
        harmonic_freq_hz=120.0,
        harmonic_amp=1.5,
    )

    inj_a = ChaosInjector(cfg)
    inj_b = ChaosInjector(cfg)

    out_a = list(inj_a.apply(src))
    out_b = list(inj_b.apply(src))

    assert out_a == out_b
    assert inj_a.stats == inj_b.stats

    # Resetting an injector reproduces the exact same stream and stats.
    inj_a.reset()
    out_a_retry = list(inj_a.apply(src))
    assert out_a_retry == out_a
    assert inj_a.stats == inj_b.stats

    # A different seed yields a distinct stream.
    cfg_other = ChaosConfig(
        seed=9999,
        packet_drop_rate=cfg.packet_drop_rate,
        burst_blackout_prob=cfg.burst_blackout_prob,
        burst_blackout_len=cfg.burst_blackout_len,
        max_clock_skew_ms=cfg.max_clock_skew_ms,
        out_of_order_prob=cfg.out_of_order_prob,
        stuck_sensor_prob=cfg.stuck_sensor_prob,
        stuck_duration_frames=cfg.stuck_duration_frames,
        gaussian_noise_std=cfg.gaussian_noise_std,
        harmonic_freq_hz=cfg.harmonic_freq_hz,
        harmonic_amp=cfg.harmonic_amp,
    )
    out_other = list(ChaosInjector(cfg_other).apply(src))
    assert out_other != out_a


def test_packet_drop_accounting() -> None:
    src = _make_frames(count=400)
    injector = ChaosInjector(ChaosConfig(seed=7, packet_drop_rate=0.25))
    out = list(injector.apply(src))

    assert injector.stats.dropped_packets > 0
    assert injector.stats.blackout_packets == 0
    assert len(out) + injector.stats.dropped_packets == len(src)
    assert injector.stats.total_dropped == injector.stats.dropped_packets

    # 100% drop rate drops every packet.
    drop_all = ChaosInjector(ChaosConfig(seed=7, packet_drop_rate=1.0))
    assert list(drop_all.apply(src)) == []
    assert drop_all.stats.dropped_packets == len(src)


def test_burst_blackout_accounting() -> None:
    src = _make_frames(count=300)
    burst_len = 5
    injector = ChaosInjector(
        ChaosConfig(seed=21, burst_blackout_prob=0.06, burst_blackout_len=burst_len)
    )
    out = list(injector.apply(src))

    assert injector.stats.blackout_packets > 0
    assert injector.stats.dropped_packets == 0
    assert len(out) + injector.stats.blackout_packets == len(src)

    # Every dropped gap (excluding a potential end-of-stream truncation) is at least burst_len.
    kept_seqs = {f.seq_no for f in out}
    gaps: list[tuple[int, int]] = []
    i = 0
    while i < len(src):
        if i not in kept_seqs:
            start = i
            while i < len(src) and i not in kept_seqs:
                i += 1
            gaps.append((start, i - start))
        else:
            i += 1

    assert len(gaps) > 0
    for start, length in gaps:
        if start + length < len(src):
            assert length >= burst_len

    # Combined random drop + burst blackout accounting.
    combined = ChaosInjector(
        ChaosConfig(
            seed=22,
            packet_drop_rate=0.1,
            burst_blackout_prob=0.05,
            burst_blackout_len=4,
        )
    )
    out_combined = list(combined.apply(src))
    assert combined.stats.dropped_packets > 0
    assert combined.stats.blackout_packets > 0
    assert len(
        out_combined
    ) + combined.stats.dropped_packets + combined.stats.blackout_packets == len(src)
    assert combined.stats.total_dropped == (
        combined.stats.dropped_packets + combined.stats.blackout_packets
    )


def test_clock_skew_bounds() -> None:
    src = _make_frames(count=200)
    orig_timestamps = [f.timestamp_ns for f in src]
    max_skew_ms = 25.0
    max_skew_ns = int(max_skew_ms * 1_000_000)

    injector = ChaosInjector(ChaosConfig(seed=55, max_clock_skew_ms=max_skew_ms))
    out = list(injector.apply(src))

    assert len(out) == len(src)
    # Input frames remain unmutated.
    assert [f.timestamp_ns for f in src] == orig_timestamps

    deltas = [
        emitted.timestamp_ns - orig.timestamp_ns for orig, emitted in zip(src, out, strict=True)
    ]
    assert all(abs(d) <= max_skew_ns for d in deltas)
    assert any(d > 0 for d in deltas)
    assert any(d < 0 for d in deltas)


def test_out_of_order_swaps() -> None:
    # Deterministic pairwise adjacent swaps when probability is 1.0.
    small = _make_frames(count=5)
    always_swap = ChaosInjector(ChaosConfig(seed=1, out_of_order_prob=1.0))
    out_small = list(always_swap.apply(small))
    assert [f.seq_no for f in out_small] == [1, 0, 3, 2, 4]
    assert always_swap.stats.reordered_packets == 2

    # Single-frame stream cannot swap and never drops the pending frame.
    single = _make_frames(count=1)
    single_swap = ChaosInjector(ChaosConfig(seed=1, out_of_order_prob=1.0))
    out_single = list(single_swap.apply(single))
    assert [f.seq_no for f in out_single] == [0]
    assert single_swap.stats.reordered_packets == 0

    # Probabilistic adjacent swaps preserve multiset and bound displacement to +/-1.
    src = _make_frames(count=200)
    injector = ChaosInjector(ChaosConfig(seed=42, out_of_order_prob=0.35))
    out = list(injector.apply(src))

    seqs = [f.seq_no for f in out]
    assert sorted(seqs) == list(range(len(src)))
    assert all(abs(seq - idx) <= 1 for idx, seq in enumerate(seqs))

    inversions = sum(1 for i in range(1, len(seqs)) if seqs[i] < seqs[i - 1])
    assert inversions > 0
    assert injector.stats.reordered_packets == inversions


def test_stuck_at_constant_frame_freezing() -> None:
    src = _make_frames(count=120, samples_per_frame=8)
    injector = ChaosInjector(ChaosConfig(seed=11, stuck_sensor_prob=0.12, stuck_duration_frames=4))
    out = list(injector.apply(src))

    assert len(out) == len(src)
    assert injector.stats.stuck_frames > 0

    frozen_count = 0
    for idx, (orig, emitted) in enumerate(zip(src, out, strict=True)):
        if emitted.values != orig.values:
            frozen_count += 1
            # Every sample in a stuck frame is frozen to the exact same value.
            assert len(set(emitted.values)) == 1
            if idx > 0:
                # Frozen value equals the last sample emitted on the immediately preceding frame.
                assert emitted.values[0] == out[idx - 1].values[-1]

    assert frozen_count == injector.stats.stuck_frames

    # Verify per-sensor isolation: sensor A freezing does not leak into sensor B.
    interleaved: list[TelemetryFrame] = []
    for i in range(10):
        interleaved.append(
            TelemetryFrame(
                sensor_id="sensor-a",
                seq_no=i,
                timestamp_ns=1_000_000 + i * 1_000,
                sample_rate_hz=1000.0,
                values=(float(100 + i), float(100 + i + 0.5)),
            )
        )
        interleaved.append(
            TelemetryFrame(
                sensor_id="sensor-b",
                seq_no=i,
                timestamp_ns=1_000_500 + i * 1_000,
                sample_rate_hz=1000.0,
                values=(float(-500 - i), float(-500 - i - 0.5)),
            )
        )
    multi_inj = ChaosInjector(ChaosConfig(seed=3, stuck_sensor_prob=1.0, stuck_duration_frames=5))
    multi_out = list(multi_inj.apply(interleaved))
    a_vals = {v for f in multi_out if f.sensor_id == "sensor-a" for v in f.values}
    b_vals = {v for f in multi_out if f.sensor_id == "sensor-b" for v in f.values}
    assert a_vals == {100.5}
    assert b_vals == {-500.5}


def test_gaussian_noise_injection() -> None:
    src = _make_frames(count=200, samples_per_frame=64, zeros=True)
    noise_std = 0.5
    injector = ChaosInjector(ChaosConfig(seed=77, gaussian_noise_std=noise_std))
    out = list(injector.apply(src))

    assert injector.stats.noisy_frames == len(src)
    samples = np.array([v for f in out for v in f.values], dtype=np.float64)
    assert abs(float(np.mean(samples))) < 0.05
    assert float(np.std(samples)) == pytest.approx(noise_std, rel=0.1)


def test_harmonic_tone_injection_frequency_check() -> None:
    sample_rate_hz = 2048.0
    target_freq_hz = 180.0
    target_amp = 2.5
    src = _make_frames(
        count=32,
        samples_per_frame=64,
        sample_rate_hz=sample_rate_hz,
        zeros=True,
    )

    injector = ChaosInjector(
        ChaosConfig(seed=9, harmonic_freq_hz=target_freq_hz, harmonic_amp=target_amp)
    )
    out = list(injector.apply(src))

    assert injector.stats.harmonic_injected_frames == len(src)
    assert injector.stats.noisy_frames == 0

    signal = np.array([v for f in out for v in f.values], dtype=np.float64)
    n = len(signal)
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)

    peak_idx = int(np.argmax(spectrum))
    peak_freq = float(freqs[peak_idx])
    peak_amp = float(2.0 * spectrum[peak_idx] / n)

    assert peak_freq == pytest.approx(target_freq_hz, abs=1.0)
    assert peak_amp == pytest.approx(target_amp, rel=1e-3)
