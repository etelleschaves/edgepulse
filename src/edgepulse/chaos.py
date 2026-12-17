"""Deterministic chaos and fault-injection transformer for TelemetryFrame streams."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from edgepulse.models import ChaosConfig, TelemetryFrame


@dataclass(slots=True)
class ChaosStats:
    """Counters tracking faults injected into a TelemetryFrame stream."""

    dropped_packets: int = 0
    blackout_packets: int = 0
    reordered_packets: int = 0
    stuck_frames: int = 0
    noisy_frames: int = 0
    harmonic_injected_frames: int = 0

    @property
    def total_dropped(self) -> int:
        """Total frames dropped across random packet loss and burst blackouts."""
        return self.dropped_packets + self.blackout_packets


class ChaosInjector:
    """Deterministic fault-injection transformer over a stream of TelemetryFrames.

    Supports random packet drops, contiguous burst blackouts, bounded clock skew
    jitter, adjacent out-of-order frame swaps, stuck-at-constant sensor dropouts,
    additive Gaussian noise, and phase-continuous VFD-like harmonic tone injection.
    """

    def __init__(self, config: ChaosConfig | None = None) -> None:
        self.config = config if config is not None else ChaosConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self.stats = ChaosStats()
        self._blackout_remaining: int = 0
        self._stuck_remaining: dict[str, int] = {}
        self._stuck_value: dict[str, float] = {}
        self._last_sample: dict[str, float] = {}
        self._sample_offset: dict[str, int] = {}

    @property
    def is_noop(self) -> bool:
        """Return True when all chaos parameters are disabled (zero)."""
        c = self.config
        return (
            c.packet_drop_rate <= 0.0
            and (c.burst_blackout_prob <= 0.0 or c.burst_blackout_len <= 0)
            and c.max_clock_skew_ms <= 0.0
            and c.out_of_order_prob <= 0.0
            and (c.stuck_sensor_prob <= 0.0 or c.stuck_duration_frames <= 0)
            and c.gaussian_noise_std <= 0.0
            and (c.harmonic_freq_hz <= 0.0 or c.harmonic_amp == 0.0)
        )

    def reset(self) -> None:
        """Reset RNG state, statistics, and per-sensor streaming state."""
        self._rng = np.random.default_rng(self.config.seed)
        self.stats = ChaosStats()
        self._blackout_remaining = 0
        self._stuck_remaining.clear()
        self._stuck_value.clear()
        self._last_sample.clear()
        self._sample_offset.clear()

    def apply(self, frames: Iterable[TelemetryFrame]) -> Iterator[TelemetryFrame]:
        """Apply configured deterministic faults to a stream of TelemetryFrames.

        When all chaos rates are zero, yields the original frames unchanged.
        Input frames are never mutated in place.
        """
        if self.is_noop:
            yield from frames
            return

        cfg = self.config
        pending: TelemetryFrame | None = None

        for frame in frames:
            sid = frame.sensor_id
            n_samples = len(frame.values)
            sample_offset = self._sample_offset.get(sid, 0)
            self._sample_offset[sid] = sample_offset + n_samples

            # 1. Burst blackouts
            if self._blackout_remaining > 0:
                self._blackout_remaining -= 1
                self.stats.blackout_packets += 1
                continue
            if cfg.burst_blackout_prob > 0.0 and cfg.burst_blackout_len > 0:
                if self._rng.random() < cfg.burst_blackout_prob:
                    self._blackout_remaining = cfg.burst_blackout_len - 1
                    self.stats.blackout_packets += 1
                    continue

            # 2. Random packet drops
            if cfg.packet_drop_rate > 0.0 and self._rng.random() < cfg.packet_drop_rate:
                self.stats.dropped_packets += 1
                continue

            # 3. Clock skew jitter
            timestamp_ns = frame.timestamp_ns
            mutated = False
            if cfg.max_clock_skew_ms > 0.0:
                max_skew_ns = cfg.max_clock_skew_ms * 1_000_000.0
                skew_ns = int(round(float(self._rng.uniform(-max_skew_ns, max_skew_ns))))
                timestamp_ns = max(0, timestamp_ns + skew_ns)
                mutated = True

            # 4. Stuck-at-constant sensor dropout
            values = frame.values
            stuck_rem = self._stuck_remaining.get(sid, 0)
            is_stuck = False

            if stuck_rem > 0:
                self._stuck_remaining[sid] = stuck_rem - 1
                is_stuck = True
            elif cfg.stuck_sensor_prob > 0.0 and cfg.stuck_duration_frames > 0:
                if self._rng.random() < cfg.stuck_sensor_prob:
                    stuck_val = self._last_sample.get(
                        sid, float(values[-1]) if n_samples > 0 else 0.0
                    )
                    self._stuck_value[sid] = stuck_val
                    self._stuck_remaining[sid] = cfg.stuck_duration_frames - 1
                    if n_samples > 0:
                        self._last_sample[sid] = stuck_val
                    is_stuck = True

            if is_stuck:
                stuck_val = self._stuck_value[sid]
                values = (stuck_val,) * n_samples
                self.stats.stuck_frames += 1
                mutated = True
            else:
                # 5. Additive Gaussian noise & VFD-like harmonic tone injection
                want_noise = cfg.gaussian_noise_std > 0.0 and n_samples > 0
                want_harmonic = (
                    cfg.harmonic_freq_hz > 0.0
                    and cfg.harmonic_amp != 0.0
                    and n_samples > 0
                    and frame.sample_rate_hz > 0.0
                )
                if want_noise or want_harmonic:
                    arr = np.array(values, dtype=np.float64)
                    if want_noise:
                        arr += self._rng.normal(0.0, cfg.gaussian_noise_std, size=n_samples)
                        self.stats.noisy_frames += 1
                    if want_harmonic:
                        t = (sample_offset + np.arange(n_samples, dtype=np.float64)) / (
                            frame.sample_rate_hz
                        )
                        arr += cfg.harmonic_amp * np.sin(2.0 * np.pi * cfg.harmonic_freq_hz * t)
                        self.stats.harmonic_injected_frames += 1
                    values = tuple(arr.tolist())
                    mutated = True

                if n_samples > 0:
                    self._last_sample[sid] = float(values[-1])

            out_frame = (
                TelemetryFrame(
                    sensor_id=frame.sensor_id,
                    seq_no=frame.seq_no,
                    timestamp_ns=timestamp_ns,
                    sample_rate_hz=frame.sample_rate_hz,
                    values=values,
                    protocol=frame.protocol,
                    corrupted=frame.corrupted,
                )
                if mutated
                else frame
            )

            # 6. Out-of-order adjacent frame reordering
            if cfg.out_of_order_prob > 0.0:
                if pending is None:
                    pending = out_frame
                elif self._rng.random() < cfg.out_of_order_prob:
                    self.stats.reordered_packets += 1
                    yield out_frame
                    yield pending
                    pending = None
                else:
                    yield pending
                    pending = out_frame
            else:
                yield out_frame

        if pending is not None:
            yield pending
