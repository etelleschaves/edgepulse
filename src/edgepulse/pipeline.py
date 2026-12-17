"""End-to-end streaming edge-to-cloud telemetry pipeline."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from edgepulse.api import TelemetryState
from edgepulse.chaos import ChaosInjector
from edgepulse.drift import ConformalDriftGate
from edgepulse.dsp import SlidingWindowProcessor
from edgepulse.models import (
    ChaosConfig,
    DriftDecision,
    PipelineStats,
    SpectralFeatures,
    TelemetryFrame,
)
from edgepulse.protocols import decode_edgepulse_frame, encode_edgepulse_frame
from edgepulse.sink import ParquetTelemetrySink
from edgepulse.storage import BinaryWAL, RingBuffer


@dataclass
class EdgePipelineResult:
    stats: PipelineStats
    decisions: list[DriftDecision] = field(default_factory=list)
    features: list[SpectralFeatures] = field(default_factory=list)
    latest_by_sensor: dict[str, tuple[SpectralFeatures, DriftDecision]] = field(
        default_factory=dict
    )


class EdgePulsePipeline:
    """Streaming telemetry processor: Chaos -> Binary Wire -> WAL -> RingBuffer -> DSP -> Conformal Gate -> Parquet/API."""

    def __init__(
        self,
        gate: ConformalDriftGate,
        *,
        window_size: int = 1024,
        hop_size: int = 512,
        ring_capacity: int = 1024,
        wal_path: Path | None = None,
        parquet_dir: Path | None = None,
        chaos_config: ChaosConfig | None = None,
        state: TelemetryState | None = None,
    ) -> None:
        self.gate = gate
        self.processor = SlidingWindowProcessor(window_size=window_size, hop_size=hop_size)
        self.ring: RingBuffer[bytes] = RingBuffer(capacity=ring_capacity)
        self.wal = BinaryWAL(wal_path) if wal_path is not None else None
        self.sink = ParquetTelemetrySink(parquet_dir) if parquet_dir is not None else None
        self.chaos = ChaosInjector(chaos_config) if chaos_config is not None else None
        self.state = state
        self.stats = PipelineStats()
        self.latest_by_sensor: dict[str, tuple[SpectralFeatures, DriftDecision]] = {}

    def close(self) -> None:
        if self.sink is not None:
            flushed = self.sink.flush()
            self.stats.parquet_rows_flushed += flushed
            self.sink.close()
        if self.wal is not None:
            self.wal.close()

    def __enter__(self) -> EdgePulsePipeline:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def process_frame(
        self,
        frame: TelemetryFrame,
        *,
        is_healthy_label: bool | None = None,
    ) -> list[tuple[SpectralFeatures, DriftDecision]]:
        """Encode to wire format, persist to WAL, buffer, extract FFT features, gate, and sink."""
        t0 = time.perf_counter()
        raw_bytes = encode_edgepulse_frame(frame)
        self.stats.frames_ingested += 1
        self.stats.bytes_raw_total += len(raw_bytes)

        if self.wal is not None:
            self.wal.append(raw_bytes)
            self.stats.wal_records_written += 1

        self.ring.push(raw_bytes)
        wire = self.ring.pop()
        if wire is None:
            return []
        decoded = decode_edgepulse_frame(wire)

        windows = self.processor.push_frame(decoded)
        emitted: list[tuple[SpectralFeatures, DriftDecision]] = []
        for feat in windows:
            dec = self.gate.score_and_gate(feat, is_healthy_label=is_healthy_label)
            self.stats.windows_processed += 1
            if dec.severity == "alert":
                self.stats.alerts_emitted += 1
            if dec.drift_detected:
                self.stats.drifts_detected += 1

            # Edge transmission payload accounting:
            # - drop_normal: 0 bytes transmitted upstream
            # - transmit_summary: compact JSON feature summary (~160 bytes)
            # - transmit_raw: full binary window waveform (window_size * 4 + header bytes)
            if dec.transmission == "drop_normal":
                tx_bytes = 0
            elif dec.transmission == "transmit_summary":
                tx_bytes = len(
                    json.dumps(
                        {
                            "s": feat.sensor_id,
                            "w": feat.window_idx,
                            "rms": round(feat.rms, 5),
                            "kurt": round(feat.kurtosis, 4),
                            "f": round(feat.dominant_freq_hz, 2),
                            "sc": round(dec.anomaly_score, 4),
                        }
                    ).encode("utf-8")
                )
            else:
                tx_bytes = self.processor.hop_size * 4 + 32

            self.stats.bytes_transmitted += tx_bytes
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.latencies_ms.append(lat_ms)
            self.latest_by_sensor[feat.sensor_id] = (feat, dec)

            if self.sink is not None:
                flushed = self.sink.write(feat, dec)
                self.stats.parquet_rows_flushed += flushed
            if self.state is not None:
                self.state.record(
                    feat, dec, raw_bytes=len(raw_bytes), tx_bytes=tx_bytes, latency_ms=lat_ms
                )
            emitted.append((feat, dec))
        return emitted

    def run_stream(
        self,
        frames: Iterable[TelemetryFrame],
        *,
        labels: Iterable[bool | None] | None = None,
    ) -> EdgePipelineResult:
        """Process a stream of frames (with optional chaos injection and labels)."""
        decisions: list[DriftDecision] = []
        features: list[SpectralFeatures] = []

        if self.chaos is not None and not self.chaos.is_noop:
            stream = self.chaos.apply(frames)
            for frame in stream:
                for feat, dec in self.process_frame(frame):
                    features.append(feat)
                    decisions.append(dec)
            self.stats.frames_dropped_chaos = self.chaos.stats.total_dropped
        elif labels is not None:
            for frame, lbl in zip(frames, labels, strict=True):
                for feat, dec in self.process_frame(frame, is_healthy_label=lbl):
                    features.append(feat)
                    decisions.append(dec)
        else:
            for frame in frames:
                for feat, dec in self.process_frame(frame):
                    features.append(feat)
                    decisions.append(dec)

        if self.sink is not None:
            flushed = self.sink.flush()
            self.stats.parquet_rows_flushed += flushed

        return EdgePipelineResult(
            stats=self.stats,
            decisions=decisions,
            features=features,
            latest_by_sensor=dict(self.latest_by_sensor),
        )
