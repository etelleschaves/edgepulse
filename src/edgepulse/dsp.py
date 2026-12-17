"""Strictly causal per-window DSP spectral feature extraction and sliding-window streaming."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from edgepulse.models import SpectralFeatures, TelemetryFrame

STUCK_SIGNAL_PTP_THRESHOLD: float = 1e-12
BAND_LOW_HZ: tuple[float, float] = (10.0, 250.0)
BAND_MID_HZ: tuple[float, float] = (250.0, 1500.0)
BAND_HIGH_HZ: tuple[float, float] = (1500.0, 6000.0)
HARMONIC_BANDWIDTH_HZ: float = 15.0


def extract_spectral_features(
    samples: np.ndarray | Sequence[float],
    *,
    sensor_id: str,
    window_idx: int,
    timestamp_ns: int,
    sample_rate_hz: float,
) -> SpectralFeatures:
    """Extract strictly causal time- and frequency-domain features from a single window.

    Notes on conventions:
    - ``stuck_signal`` is flagged when ``peak_to_peak < 1e-12``.
    - ``rms``, ``peak_to_peak``, ``crest_factor`` (``max(|x|) / rms``), ``kurtosis``,
      and ``skewness`` are computed in the time domain.
    - ``kurtosis`` uses Fisher's excess kurtosis (``scipy.stats.kurtosis(..., fisher=True)``,
      where a Gaussian distribution has kurtosis ``0.0``). Constant/stuck signals safely
      yield ``0.0`` for both ``kurtosis`` and ``skewness``.
    - Before the spectral transform, the window DC mean is removed, a Hann window
      (``np.hanning``) is applied, and the Parseval-consistent one-sided power spectral
      density ``P = |rfft(x_ac * w)|^2 / (N * sum(w^2))`` (with interior bins doubled)
      is computed so ``sum(P)`` matches the windowed AC mean-square energy.
    - ``spectral_entropy`` is the normalized Shannon entropy of ``P`` in ``[0.0, 1.0]``.
    - ``harmonic_ratio`` is the fraction of ``total_spectral_energy`` within +/-15 Hz
      of ``2 * dominant_freq_hz`` and ``3 * dominant_freq_hz``.
    """
    if sample_rate_hz <= 0.0 or not math.isfinite(sample_rate_hz):
        raise ValueError(f"sample_rate_hz must be finite and positive, got {sample_rate_hz!r}")

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("samples must be a non-empty 1D sequence")
    if not np.all(np.isfinite(x)):
        raise ValueError("samples must contain only finite values")

    n = int(x.size)
    rms = float(np.sqrt(np.mean(x * x)))
    peak_to_peak = float(np.max(x) - np.min(x))
    crest_factor = float(np.max(np.abs(x)) / rms) if rms > 0.0 else 0.0
    stuck_signal = peak_to_peak < STUCK_SIGNAL_PTP_THRESHOLD

    if stuck_signal or n < 2:
        return SpectralFeatures(
            sensor_id=sensor_id,
            window_idx=window_idx,
            timestamp_ns=timestamp_ns,
            sample_rate_hz=float(sample_rate_hz),
            rms=rms,
            peak_to_peak=peak_to_peak,
            crest_factor=crest_factor,
            kurtosis=0.0,
            skewness=0.0,
            dominant_freq_hz=0.0,
            spectral_centroid_hz=0.0,
            spectral_entropy=0.0,
            band_low_energy=0.0,
            band_mid_energy=0.0,
            band_high_energy=0.0,
            total_spectral_energy=0.0,
            harmonic_ratio=0.0,
            stuck_signal=stuck_signal,
        )

    kurt_val = float(stats.kurtosis(x, fisher=True, bias=True))
    skew_val = float(stats.skew(x, bias=True))
    kurtosis = kurt_val if math.isfinite(kurt_val) else 0.0
    skewness = skew_val if math.isfinite(skew_val) else 0.0

    # Remove DC offset prior to windowing and one-sided FFT.
    x_ac = x - float(np.mean(x))
    window = np.hanning(n)
    window_power = float(np.sum(window * window))
    if window_power <= 0.0:
        # Degenerate n == 2 where np.hanning(2) == [0.0, 0.0]; fall back to boxcar.
        window = np.ones(n, dtype=np.float64)
        window_power = float(n)

    spectrum = np.fft.rfft(x_ac * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)

    # Parseval-consistent one-sided power spectral density.
    psd = (np.abs(spectrum) ** 2) / (n * window_power)
    if n % 2 == 0:
        if psd.size > 2:
            psd[1:-1] *= 2.0
    elif psd.size > 1:
        psd[1:] *= 2.0

    total_spectral_energy = float(np.sum(psd))

    if total_spectral_energy <= 0.0 or not math.isfinite(total_spectral_energy):
        dominant_freq_hz = 0.0
        spectral_centroid_hz = 0.0
        spectral_entropy = 0.0
        band_low_energy = 0.0
        band_mid_energy = 0.0
        band_high_energy = 0.0
        total_spectral_energy = 0.0
        harmonic_ratio = 0.0
    else:
        if psd.size > 1 and float(np.max(psd[1:])) > 0.0:
            dom_idx = 1 + int(np.argmax(psd[1:]))
            dominant_freq_hz = float(freqs[dom_idx])
        else:
            dominant_freq_hz = 0.0

        spectral_centroid_hz = float(np.sum(freqs * psd) / total_spectral_energy)

        probs = psd / total_spectral_energy
        pos = probs > 0.0
        if psd.size > 1 and np.any(pos):
            raw_entropy = -float(np.sum(probs[pos] * np.log(probs[pos])))
            spectral_entropy = float(np.clip(raw_entropy / math.log(psd.size), 0.0, 1.0))
        else:
            spectral_entropy = 0.0

        low_mask = (freqs >= BAND_LOW_HZ[0]) & (freqs < BAND_LOW_HZ[1])
        mid_mask = (freqs >= BAND_MID_HZ[0]) & (freqs < BAND_MID_HZ[1])
        high_mask = (freqs >= BAND_HIGH_HZ[0]) & (freqs <= BAND_HIGH_HZ[1])

        band_low_energy = float(np.sum(psd[low_mask]))
        band_mid_energy = float(np.sum(psd[mid_mask]))
        band_high_energy = float(np.sum(psd[high_mask]))

        if dominant_freq_hz > 0.0:
            h2 = 2.0 * dominant_freq_hz
            h3 = 3.0 * dominant_freq_hz
            harmonic_mask = (
                (np.abs(freqs - h2) <= HARMONIC_BANDWIDTH_HZ)
                | (np.abs(freqs - h3) <= HARMONIC_BANDWIDTH_HZ)
            ) & (freqs > 1.5 * dominant_freq_hz)
            harmonic_energy = float(np.sum(psd[harmonic_mask]))
            harmonic_ratio = float(np.clip(harmonic_energy / total_spectral_energy, 0.0, 1.0))
        else:
            harmonic_ratio = 0.0

    return SpectralFeatures(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=timestamp_ns,
        sample_rate_hz=float(sample_rate_hz),
        rms=rms,
        peak_to_peak=peak_to_peak,
        crest_factor=crest_factor,
        kurtosis=kurtosis,
        skewness=skewness,
        dominant_freq_hz=dominant_freq_hz,
        spectral_centroid_hz=spectral_centroid_hz,
        spectral_entropy=spectral_entropy,
        band_low_energy=band_low_energy,
        band_mid_energy=band_mid_energy,
        band_high_energy=band_high_energy,
        total_spectral_energy=total_spectral_energy,
        harmonic_ratio=harmonic_ratio,
        stuck_signal=False,
    )


@dataclass(slots=True)
class _SensorBuffer:
    samples: list[float] = field(default_factory=list)
    window_idx: int = 0
    skip_remaining: int = 0


class SlidingWindowProcessor:
    """Stateful per-sensor sliding-window accumulator emitting ``SpectralFeatures``."""

    def __init__(self, window_size: int = 1024, hop_size: int = 512) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if hop_size < 1:
            raise ValueError(f"hop_size must be >= 1, got {hop_size}")
        self.window_size = window_size
        self.hop_size = hop_size
        self._buffers: dict[str, _SensorBuffer] = {}

    def push_frame(self, frame: TelemetryFrame) -> list[SpectralFeatures]:
        """Append a telemetry frame's samples and emit zero or more complete windows.

        Corrupted or empty frames are ignored and emit no windows.
        """
        if frame.corrupted or not frame.values:
            return []

        state = self._buffers.get(frame.sensor_id)
        if state is None:
            state = _SensorBuffer()
            self._buffers[frame.sensor_id] = state

        incoming = frame.values
        if state.skip_remaining > 0:
            if len(incoming) <= state.skip_remaining:
                state.skip_remaining -= len(incoming)
                return []
            incoming = incoming[state.skip_remaining :]
            state.skip_remaining = 0

        buf = state.samples
        buf.extend(incoming)

        emitted: list[SpectralFeatures] = []
        offset = 0
        buf_len = len(buf)

        while buf_len - offset >= self.window_size:
            window = buf[offset : offset + self.window_size]
            emitted.append(
                extract_spectral_features(
                    window,
                    sensor_id=frame.sensor_id,
                    window_idx=state.window_idx,
                    timestamp_ns=frame.timestamp_ns,
                    sample_rate_hz=frame.sample_rate_hz,
                )
            )
            state.window_idx += 1
            offset += self.hop_size

        if offset > 0:
            if offset <= buf_len:
                del buf[:offset]
            else:
                state.skip_remaining = offset - buf_len
                buf.clear()

        return emitted

    def pending_samples(self, sensor_id: str) -> int:
        """Return the number of buffered samples awaiting the next window for ``sensor_id``."""
        state = self._buffers.get(sensor_id)
        return len(state.samples) if state is not None else 0

    def window_count(self, sensor_id: str) -> int:
        """Return the number of windows emitted so far for ``sensor_id``."""
        state = self._buffers.get(sensor_id)
        return state.window_idx if state is not None else 0

    def reset(self, sensor_id: str | None = None) -> None:
        """Reset buffered state for a single sensor or all sensors."""
        if sensor_id is None:
            self._buffers.clear()
        else:
            self._buffers.pop(sensor_id, None)
