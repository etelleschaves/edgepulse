"""Shared data contracts across all edgepulse subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

AlertSeverity = Literal["normal", "watch", "alert"]
TransmissionDecision = Literal["drop_normal", "transmit_summary", "transmit_raw"]


@dataclass(slots=True)
class TelemetryFrame:
    """Single timestamped telemetry packet decoded from Modbus TCP, MQTT, or EdgePulse binary."""

    sensor_id: str
    seq_no: int
    timestamp_ns: int
    sample_rate_hz: float
    values: tuple[float, ...]
    protocol: str = "edgepulse"
    corrupted: bool = False


@dataclass(slots=True)
class SpectralFeatures:
    """Strictly causal time- and frequency-domain features extracted from one sliding window."""

    sensor_id: str
    window_idx: int
    timestamp_ns: int
    sample_rate_hz: float
    rms: float
    peak_to_peak: float
    crest_factor: float
    kurtosis: float
    skewness: float
    dominant_freq_hz: float
    spectral_centroid_hz: float
    spectral_entropy: float
    band_low_energy: float  # 10-250 Hz (shaft/unbalance/misalignment)
    band_mid_energy: float  # 250-1500 Hz (bearing harmonics)
    band_high_energy: float  # 1500-6000 Hz (high-freq impact/resonance)
    total_spectral_energy: float
    harmonic_ratio: float
    stuck_signal: bool = False

    def as_vector(self) -> tuple[float, ...]:
        return (
            self.rms,
            self.peak_to_peak,
            self.crest_factor,
            self.kurtosis,
            self.skewness,
            self.dominant_freq_hz,
            self.spectral_centroid_hz,
            self.spectral_entropy,
            self.band_low_energy,
            self.band_mid_energy,
            self.band_high_energy,
            self.total_spectral_energy,
            self.harmonic_ratio,
        )


SPECTRAL_FEATURE_NAMES: tuple[str, ...] = (
    "rms",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "dominant_freq_hz",
    "spectral_centroid_hz",
    "spectral_entropy",
    "band_low_energy",
    "band_mid_energy",
    "band_high_energy",
    "total_spectral_energy",
    "harmonic_ratio",
)


@dataclass(slots=True)
class DriftDecision:
    """Online conformal anomaly, drift, and edge transmission-gating decision."""

    sensor_id: str
    window_idx: int
    timestamp_ns: int
    anomaly_score: float
    threshold: float
    p_value: float
    effective_alpha: float
    severity: AlertSeverity
    drift_detected: bool
    transmission: TransmissionDecision
    reason: str = ""


@dataclass(slots=True)
class ChaosConfig:
    """Deterministic fault-injection parameters for edge resilience testing."""

    seed: int = 42
    packet_drop_rate: float = 0.0
    burst_blackout_prob: float = 0.0
    burst_blackout_len: int = 5
    max_clock_skew_ms: float = 0.0
    out_of_order_prob: float = 0.0
    stuck_sensor_prob: float = 0.0
    stuck_duration_frames: int = 4
    gaussian_noise_std: float = 0.0
    harmonic_freq_hz: float = 0.0
    harmonic_amp: float = 0.0


@dataclass(slots=True)
class PipelineStats:
    """Live runtime metrics exposed via HTTP API and terminal dashboard."""

    frames_ingested: int = 0
    frames_dropped_chaos: int = 0
    windows_processed: int = 0
    alerts_emitted: int = 0
    drifts_detected: int = 0
    bytes_raw_total: int = 0
    bytes_transmitted: int = 0
    wal_records_written: int = 0
    parquet_rows_flushed: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def bandwidth_saved_pct(self) -> float:
        if self.bytes_raw_total <= 0:
            return 0.0
        return round(100.0 * (1.0 - self.bytes_transmitted / self.bytes_raw_total), 2)
