"""Tests for buffered Hive-partitioned Parquet sink and DuckDB analytical queries."""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from edgepulse.models import (
    AlertSeverity,
    DriftDecision,
    SpectralFeatures,
    TransmissionDecision,
)
from edgepulse.sink import (
    TELEMETRY_SCHEMA,
    ParquetTelemetrySink,
    query_telemetry,
    sensor_summary_sql,
)


def _make_pair(
    sensor_id: str,
    window_idx: int,
    timestamp_ns: int,
    *,
    rms: float = 1.0,
    dominant_freq_hz: float = 60.0,
    anomaly_score: float = 0.5,
    severity: AlertSeverity = "normal",
    drift_detected: bool = False,
    transmission: TransmissionDecision = "drop_normal",
    reason: str = "",
) -> tuple[SpectralFeatures, DriftDecision]:
    feat = SpectralFeatures(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=timestamp_ns,
        sample_rate_hz=12000.0,
        rms=rms,
        peak_to_peak=rms * 2.8,
        crest_factor=1.414,
        kurtosis=3.0,
        skewness=0.05,
        dominant_freq_hz=dominant_freq_hz,
        spectral_centroid_hz=dominant_freq_hz * 1.5,
        spectral_entropy=2.1,
        band_low_energy=10.0,
        band_mid_energy=5.0,
        band_high_energy=1.5,
        total_spectral_energy=16.5,
        harmonic_ratio=0.35,
        stuck_signal=False,
    )
    decision = DriftDecision(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=timestamp_ns,
        anomaly_score=anomaly_score,
        threshold=2.0,
        p_value=0.02 if severity == "alert" else 0.4,
        effective_alpha=0.05,
        severity=severity,
        drift_detected=drift_detected,
        transmission=transmission,
        reason=reason,
    )
    return feat, decision


def test_buffered_write_auto_flush_and_context_manager(tmp_path: Path) -> None:
    root = tmp_path / "telemetry"
    flushed_counts: list[int] = []

    with ParquetTelemetrySink(root, flush_every=3) as sink:
        # 7 rows across 2 sensors -> auto-flush at row 3 and row 6, context exit flushes remaining 1
        records = [
            _make_pair("pump-01", 0, 1_000, rms=1.1, anomaly_score=0.4, severity="normal"),
            _make_pair("motor-02", 0, 1_100, rms=2.0, anomaly_score=1.2, severity="watch"),
            _make_pair("pump-01", 1, 2_000, rms=1.3, anomaly_score=0.6, severity="normal"),
            _make_pair("motor-02", 1, 2_100, rms=2.2, anomaly_score=2.8, severity="alert"),
            _make_pair("pump-01", 2, 3_000, rms=1.5, anomaly_score=1.9, severity="watch"),
            _make_pair("motor-02", 2, 3_100, rms=2.4, anomaly_score=0.8, severity="normal"),
            _make_pair("pump-01", 3, 4_000, rms=1.7, anomaly_score=3.1, severity="alert"),
        ]
        for feat, dec in records:
            flushed_counts.append(sink.write(feat, dec))

        assert flushed_counts == [0, 0, 3, 0, 0, 3, 0]
        assert sink.buffered_count == 1
        assert sink.total_rows_flushed == 6

    # Context exit flushed final row
    assert sink.buffered_count == 0
    assert sink.total_rows_flushed == 7

    # Verify Hive-partitioned directory structure and part naming
    pump_dir = root / "sensor=pump-01"
    motor_dir = root / "sensor=motor-02"
    assert pump_dir.is_dir()
    assert motor_dir.is_dir()

    pump_parts = sorted(p.name for p in pump_dir.glob("*.parquet"))
    motor_parts = sorted(p.name for p in motor_dir.glob("*.parquet"))
    assert pump_parts == ["part-000000.parquet", "part-000001.parquet", "part-000002.parquet"]
    assert motor_parts == ["part-000000.parquet", "part-000001.parquet"]

    # Verify explicit Arrow schema on written Parquet files
    for part in list(pump_dir.glob("*.parquet")) + list(motor_dir.glob("*.parquet")):
        schema = pq.read_schema(part)
        assert schema.names == TELEMETRY_SCHEMA.names
        assert schema.types == TELEMETRY_SCHEMA.types


def test_reopen_sink_appends_next_part_counter(tmp_path: Path) -> None:
    root = tmp_path / "telemetry"
    with ParquetTelemetrySink(root, flush_every=10) as sink1:
        sink1.write(*_make_pair("001", 0, 100))

    with ParquetTelemetrySink(root, flush_every=10) as sink2:
        sink2.write(*_make_pair("001", 1, 200))

    parts = sorted(p.name for p in (root / "sensor=001").glob("*.parquet"))
    assert parts == ["part-000000.parquet", "part-000001.parquet"]

    rows = query_telemetry(root, sensor_id="001")
    assert len(rows) == 2
    assert [r["sensor_id"] for r in rows] == ["001", "001"]
    assert [r["window_idx"] for r in rows] == [0, 1]


def test_query_telemetry_filters_and_limit(tmp_path: Path) -> None:
    root = tmp_path / "telemetry"
    with ParquetTelemetrySink(root, flush_every=4) as sink:
        # Sensor A: timestamps 1000, 2000, 3000, 4000
        sink.write(*_make_pair("bearing-a", 0, 1_000, anomaly_score=0.5, severity="normal"))
        sink.write(
            *_make_pair(
                "bearing-a",
                1,
                2_000,
                anomaly_score=1.8,
                severity="watch",
                transmission="transmit_summary",
            )
        )
        sink.write(
            *_make_pair(
                "bearing-a",
                2,
                3_000,
                anomaly_score=3.4,
                severity="alert",
                drift_detected=True,
                transmission="transmit_raw",
                reason="conformal_exceedance",
            )
        )
        sink.write(*_make_pair("bearing-a", 3, 4_000, anomaly_score=0.7, severity="normal"))

        # Sensor B: timestamps 1500, 2500, 3500
        sink.write(*_make_pair("bearing-b", 0, 1_500, anomaly_score=0.3, severity="normal"))
        sink.write(*_make_pair("bearing-b", 1, 2_500, anomaly_score=2.9, severity="alert"))
        sink.write(*_make_pair("bearing-b", 2, 3_500, anomaly_score=1.6, severity="watch"))

    # All records ordered chronologically
    all_rows = query_telemetry(root)
    assert len(all_rows) == 7
    assert [r["timestamp_ns"] for r in all_rows] == [1000, 1500, 2000, 2500, 3000, 3500, 4000]
    assert set(all_rows[0].keys()) == set(TELEMETRY_SCHEMA.names)

    # Filter by sensor_id
    a_rows = query_telemetry(root, sensor_id="bearing-a")
    assert len(a_rows) == 4
    assert all(r["sensor_id"] == "bearing-a" for r in a_rows)

    # Filter by min_severity
    watch_plus = query_telemetry(root, min_severity="watch")
    assert len(watch_plus) == 4
    assert all(r["severity"] in {"watch", "alert"} for r in watch_plus)

    alerts_only = query_telemetry(root, min_severity="alert")
    assert len(alerts_only) == 2
    assert [(r["sensor_id"], r["timestamp_ns"]) for r in alerts_only] == [
        ("bearing-b", 2_500),
        ("bearing-a", 3_000),
    ]
    assert alerts_only[1]["reason"] == "conformal_exceedance"

    # Filter by time range (inclusive)
    window_rows = query_telemetry(root, start_ts_ns=2_000, end_ts_ns=3_000)
    assert [(r["sensor_id"], r["timestamp_ns"]) for r in window_rows] == [
        ("bearing-a", 2_000),
        ("bearing-b", 2_500),
        ("bearing-a", 3_000),
    ]

    # Combined filter: sensor_id + min_severity + time range
    combined = query_telemetry(
        root,
        sensor_id="bearing-a",
        min_severity="watch",
        start_ts_ns=2_000,
        end_ts_ns=3_500,
    )
    assert [(r["window_idx"], r["severity"]) for r in combined] == [(1, "watch"), (2, "alert")]

    # Limit
    limited = query_telemetry(root, limit=3)
    assert len(limited) == 3
    assert [r["timestamp_ns"] for r in limited] == [1_000, 1_500, 2_000]
    assert query_telemetry(root, limit=0) == []

    # Parameterized SQL safely handles quotes/injection attempts
    assert query_telemetry(root, sensor_id="bearing-a' OR '1'='1") == []


def test_sensor_summary_sql_aggregations(tmp_path: Path) -> None:
    root = tmp_path / "telemetry"
    scores_a = [0.2, 0.8, 1.5, 2.4, 4.1]
    rms_a = [1.0, 1.2, 1.4, 1.6, 1.8]
    freqs_a = [50.0, 60.0, 120.0, 58.0, 62.0]
    sevs_a: list[AlertSeverity] = ["normal", "normal", "watch", "alert", "alert"]
    drifts_a = [False, False, False, True, True]

    scores_b = [0.1, 0.5, 1.1, 1.9]
    rms_b = [2.0, 2.5, 3.0, 3.5]
    freqs_b = [100.0, 110.0, 130.0, 140.0]
    sevs_b: list[AlertSeverity] = ["normal", "normal", "watch", "watch"]

    with ParquetTelemetrySink(root, flush_every=3) as sink:
        for i, (sc, r, fq, sv, dr) in enumerate(
            zip(scores_a, rms_a, freqs_a, sevs_a, drifts_a, strict=True)
        ):
            sink.write(
                *_make_pair(
                    "motor-a",
                    i,
                    10_000 + i * 1_000,
                    rms=r,
                    dominant_freq_hz=fq,
                    anomaly_score=sc,
                    severity=sv,
                    drift_detected=dr,
                )
            )
        for i, (sc, r, fq, sv) in enumerate(zip(scores_b, rms_b, freqs_b, sevs_b, strict=True)):
            sink.write(
                *_make_pair(
                    "motor-b",
                    i,
                    20_000 + i * 1_000,
                    rms=r,
                    dominant_freq_hz=fq,
                    anomaly_score=sc,
                    severity=sv,
                    drift_detected=False,
                )
            )

    summary = sensor_summary_sql(root)
    assert len(summary) == 2
    by_sensor = {row["sensor_id"]: row for row in summary}

    a = by_sensor["motor-a"]
    assert a["total_windows"] == 5
    assert a["alert_count"] == 2
    assert a["watch_count"] == 1
    assert a["drift_count"] == 2
    assert a["mean_anomaly_score"] == pytest.approx(statistics.fmean(scores_a))
    assert a["p95_anomaly_score"] == pytest.approx(float(np.percentile(scores_a, 95)))
    assert a["mean_rms"] == pytest.approx(statistics.fmean(rms_a))
    assert a["median_dominant_freq_hz"] == pytest.approx(statistics.median(freqs_a))
    assert a["first_ts_ns"] == 10_000
    assert a["last_ts_ns"] == 14_000

    b = by_sensor["motor-b"]
    assert b["total_windows"] == 4
    assert b["alert_count"] == 0
    assert b["watch_count"] == 2
    assert b["drift_count"] == 0
    assert b["mean_anomaly_score"] == pytest.approx(statistics.fmean(scores_b))
    assert b["p95_anomaly_score"] == pytest.approx(float(np.percentile(scores_b, 95)))
    assert b["mean_rms"] == pytest.approx(statistics.fmean(rms_b))
    assert b["median_dominant_freq_hz"] == pytest.approx(statistics.median(freqs_b))
    assert b["first_ts_ns"] == 20_000
    assert b["last_ts_ns"] == 23_000


def test_empty_directory_and_validation_errors(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert query_telemetry(missing) == []
    assert sensor_summary_sql(missing) == []

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert query_telemetry(empty_dir) == []
    assert sensor_summary_sql(empty_dir) == []

    with pytest.raises(ValueError, match="flush_every"):
        ParquetTelemetrySink(empty_dir, flush_every=0)

    with pytest.raises(ValueError, match="min_severity"):
        query_telemetry(empty_dir, min_severity="critical")

    with pytest.raises(ValueError, match="limit"):
        query_telemetry(empty_dir, limit=-1)

    feat, _ = _make_pair("sensor-a", 0, 100)
    _, dec_other = _make_pair("sensor-b", 0, 100)
    with ParquetTelemetrySink(empty_dir) as sink:
        with pytest.raises(ValueError, match="mismatch"):
            sink.write(feat, dec_other)

        bad_feat, bad_dec = _make_pair("../escape", 0, 100)
        with pytest.raises(ValueError, match="Invalid sensor_id"):
            sink.write(bad_feat, bad_dec)
