"""Buffered Hive-partitioned Parquet telemetry sink and DuckDB analytical queries."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from types import TracebackType
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from edgepulse.models import DriftDecision, SpectralFeatures

TELEMETRY_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sensor_id", pa.string(), nullable=False),
        pa.field("window_idx", pa.int64(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("sample_rate_hz", pa.float64(), nullable=False),
        pa.field("rms", pa.float64(), nullable=False),
        pa.field("peak_to_peak", pa.float64(), nullable=False),
        pa.field("crest_factor", pa.float64(), nullable=False),
        pa.field("kurtosis", pa.float64(), nullable=False),
        pa.field("skewness", pa.float64(), nullable=False),
        pa.field("dominant_freq_hz", pa.float64(), nullable=False),
        pa.field("spectral_centroid_hz", pa.float64(), nullable=False),
        pa.field("spectral_entropy", pa.float64(), nullable=False),
        pa.field("band_low_energy", pa.float64(), nullable=False),
        pa.field("band_mid_energy", pa.float64(), nullable=False),
        pa.field("band_high_energy", pa.float64(), nullable=False),
        pa.field("total_spectral_energy", pa.float64(), nullable=False),
        pa.field("harmonic_ratio", pa.float64(), nullable=False),
        pa.field("stuck_signal", pa.bool_(), nullable=False),
        pa.field("anomaly_score", pa.float64(), nullable=False),
        pa.field("threshold", pa.float64(), nullable=False),
        pa.field("p_value", pa.float64(), nullable=False),
        pa.field("effective_alpha", pa.float64(), nullable=False),
        pa.field("severity", pa.string(), nullable=False),
        pa.field("drift_detected", pa.bool_(), nullable=False),
        pa.field("transmission", pa.string(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
    ]
)

SEVERITY_ORDER: dict[str, int] = {
    "normal": 0,
    "watch": 1,
    "alert": 2,
}

_PART_RE = re.compile(r"^part-(\d+)\.parquet$")
_SELECT_COLUMNS_SQL = ", ".join(TELEMETRY_SCHEMA.names)


def _validate_sensor_id(sensor_id: str) -> str:
    if (
        not sensor_id
        or "/" in sensor_id
        or "\\" in sensor_id
        or "=" in sensor_id
        or ".." in sensor_id
    ):
        raise ValueError(f"Invalid sensor_id for Hive partitioning: {sensor_id!r}")
    return sensor_id


def _record_from_models(feat: SpectralFeatures, decision: DriftDecision) -> dict[str, Any]:
    if feat.sensor_id != decision.sensor_id:
        raise ValueError(
            f"Sensor ID mismatch between features ({feat.sensor_id!r}) "
            f"and decision ({decision.sensor_id!r})"
        )
    _validate_sensor_id(feat.sensor_id)
    return {
        "sensor_id": feat.sensor_id,
        "window_idx": int(feat.window_idx),
        "timestamp_ns": int(feat.timestamp_ns),
        "sample_rate_hz": float(feat.sample_rate_hz),
        "rms": float(feat.rms),
        "peak_to_peak": float(feat.peak_to_peak),
        "crest_factor": float(feat.crest_factor),
        "kurtosis": float(feat.kurtosis),
        "skewness": float(feat.skewness),
        "dominant_freq_hz": float(feat.dominant_freq_hz),
        "spectral_centroid_hz": float(feat.spectral_centroid_hz),
        "spectral_entropy": float(feat.spectral_entropy),
        "band_low_energy": float(feat.band_low_energy),
        "band_mid_energy": float(feat.band_mid_energy),
        "band_high_energy": float(feat.band_high_energy),
        "total_spectral_energy": float(feat.total_spectral_energy),
        "harmonic_ratio": float(feat.harmonic_ratio),
        "stuck_signal": bool(feat.stuck_signal),
        "anomaly_score": float(decision.anomaly_score),
        "threshold": float(decision.threshold),
        "p_value": float(decision.p_value),
        "effective_alpha": float(decision.effective_alpha),
        "severity": str(decision.severity),
        "drift_detected": bool(decision.drift_detected),
        "transmission": str(decision.transmission),
        "reason": str(decision.reason),
    }


def _parquet_glob(root_dir: Path | str) -> str | None:
    root = Path(root_dir)
    if not root.exists():
        return None
    if not any(root.rglob("*.parquet")):
        return None
    return (root.resolve() / "**" / "*.parquet").as_posix()


class ParquetTelemetrySink:
    """Buffered, Hive-partitioned Apache Arrow / Parquet telemetry writer.

    Rows are buffered in memory and flushed into sensor-partitioned Parquet files
    at ``root_dir / f"sensor={sensor_id}" / f"part-{counter:06d}.parquet"``
    whenever the buffer reaches ``flush_every`` rows or ``flush()`` / context exit
    is called.
    """

    def __init__(
        self,
        root_dir: Path | str,
        flush_every: int = 128,
        *,
        compression: str = "zstd",
    ) -> None:
        if flush_every < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")
        self.root_dir: Path = Path(root_dir)
        self.flush_every: int = flush_every
        self.compression: str = compression
        self._buffer: list[dict[str, Any]] = []
        self._counters: dict[str, int] = {}
        self.total_rows_flushed: int = 0
        self.files_written: list[Path] = []

    @property
    def buffered_count(self) -> int:
        """Number of telemetry rows currently waiting in the in-memory buffer."""
        return len(self._buffer)

    def _next_counter(self, sensor_id: str, part_dir: Path) -> int:
        if sensor_id not in self._counters:
            next_idx = 0
            if part_dir.exists():
                for entry in part_dir.iterdir():
                    match = _PART_RE.match(entry.name)
                    if match is not None:
                        next_idx = max(next_idx, int(match.group(1)) + 1)
            self._counters[sensor_id] = next_idx
        counter = self._counters[sensor_id]
        self._counters[sensor_id] = counter + 1
        return counter

    def write(self, feat: SpectralFeatures, decision: DriftDecision) -> int:
        """Buffer one telemetry record and auto-flush when ``flush_every`` is reached.

        Returns the number of rows flushed to Parquet (``0`` if still buffered).
        """
        self._buffer.append(_record_from_models(feat, decision))
        if len(self._buffer) >= self.flush_every:
            return self.flush()
        return 0

    def flush(self) -> int:
        """Flush all buffered rows into sensor-partitioned Parquet files.

        Returns the number of rows flushed.
        """
        if not self._buffer:
            return 0

        by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._buffer:
            by_sensor[row["sensor_id"]].append(row)

        flushed = 0
        for sensor_id in sorted(by_sensor):
            rows = sorted(
                by_sensor[sensor_id],
                key=lambda r: (r["timestamp_ns"], r["window_idx"]),
            )
            part_dir = self.root_dir / f"sensor={sensor_id}"
            part_dir.mkdir(parents=True, exist_ok=True)

            counter = self._next_counter(sensor_id, part_dir)
            target_path = part_dir / f"part-{counter:06d}.parquet"
            tmp_path = part_dir / f".part-{counter:06d}.parquet.tmp"

            table = pa.Table.from_pylist(rows, schema=TELEMETRY_SCHEMA)
            pq.write_table(table, tmp_path, compression=self.compression)
            os.replace(tmp_path, target_path)

            self.files_written.append(target_path)
            flushed += len(rows)

        self._buffer.clear()
        self.total_rows_flushed += flushed
        return flushed

    def close(self) -> int:
        """Flush remaining buffered rows and return the number of rows flushed."""
        return self.flush()

    def __enter__(self) -> ParquetTelemetrySink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.flush()


def query_telemetry(
    root_dir: Path | str,
    *,
    sensor_id: str | None = None,
    min_severity: str | None = None,
    start_ts_ns: int | None = None,
    end_ts_ns: int | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Query Hive-partitioned Parquet telemetry records with parameterized DuckDB SQL."""
    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if min_severity is not None and min_severity not in SEVERITY_ORDER:
        valid = ", ".join(SEVERITY_ORDER)
        raise ValueError(f"Invalid min_severity {min_severity!r}; expected one of: {valid}")
    if limit == 0:
        return []

    pattern = _parquet_glob(root_dir)
    if pattern is None:
        return []

    clauses: list[str] = []
    params: list[Any] = [pattern]

    if sensor_id is not None:
        clauses.append("sensor = ? AND sensor_id = ?")
        params.extend([sensor_id, sensor_id])

    if min_severity is not None:
        clauses.append(
            "CASE severity "
            "WHEN 'normal' THEN 0 "
            "WHEN 'watch' THEN 1 "
            "WHEN 'alert' THEN 2 "
            "ELSE -1 END >= ?"
        )
        params.append(SEVERITY_ORDER[min_severity])

    if start_ts_ns is not None:
        clauses.append("timestamp_ns >= ?")
        params.append(int(start_ts_ns))

    if end_ts_ns is not None:
        clauses.append("timestamp_ns <= ?")
        params.append(int(end_ts_ns))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        f"SELECT {_SELECT_COLUMNS_SQL} "
        "FROM read_parquet(?, hive_partitioning=true, hive_types={'sensor': 'VARCHAR'}) "
        f"{where_sql} "
        "ORDER BY timestamp_ns ASC, sensor_id ASC, window_idx ASC "
        "LIMIT ?"
    )
    params.append(int(limit))

    with duckdb.connect(database=":memory:") as con:
        cursor = con.execute(sql, params)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()

    return [dict(zip(columns, row, strict=True)) for row in rows]


def sensor_summary_sql(root_dir: Path | str) -> list[dict[str, Any]]:
    """Compute per-sensor spectral and anomaly summary aggregations using DuckDB."""
    pattern = _parquet_glob(root_dir)
    if pattern is None:
        return []

    sql = """
        SELECT
            sensor_id,
            CAST(COUNT(*) AS BIGINT) AS total_windows,
            CAST(SUM(CASE WHEN severity = 'alert' THEN 1 ELSE 0 END) AS BIGINT) AS alert_count,
            CAST(SUM(CASE WHEN severity = 'watch' THEN 1 ELSE 0 END) AS BIGINT) AS watch_count,
            CAST(SUM(CASE WHEN drift_detected THEN 1 ELSE 0 END) AS BIGINT) AS drift_count,
            AVG(anomaly_score) AS mean_anomaly_score,
            QUANTILE_CONT(anomaly_score, 0.95) AS p95_anomaly_score,
            AVG(rms) AS mean_rms,
            MEDIAN(dominant_freq_hz) AS median_dominant_freq_hz,
            MIN(timestamp_ns) AS first_ts_ns,
            MAX(timestamp_ns) AS last_ts_ns
        FROM read_parquet(?, hive_partitioning=true, hive_types={'sensor': 'VARCHAR'})
        GROUP BY sensor_id
        ORDER BY sensor_id ASC
    """

    with duckdb.connect(database=":memory:") as con:
        cursor = con.execute(sql, [pattern])
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()

    return [dict(zip(columns, row, strict=True)) for row in rows]
