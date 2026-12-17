"""Tests for the Rich live-ops terminal dashboard renderer."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from edgepulse.models import (
    AlertSeverity,
    DriftDecision,
    PipelineStats,
    SpectralFeatures,
    TransmissionDecision,
)
from edgepulse.tui import render_edge_dashboard


def _make_features(
    sensor_id: str,
    *,
    window_idx: int = 10,
    timestamp_ns: int = 1_765_920_000_250_000_000,
    rms: float = 0.425,
    kurtosis: float = 3.15,
    dominant_freq_hz: float = 120.5,
) -> SpectralFeatures:
    return SpectralFeatures(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=timestamp_ns,
        sample_rate_hz=12_000.0,
        rms=rms,
        peak_to_peak=rms * 3.4,
        crest_factor=2.8,
        kurtosis=kurtosis,
        skewness=0.05,
        dominant_freq_hz=dominant_freq_hz,
        spectral_centroid_hz=dominant_freq_hz * 1.4,
        spectral_entropy=0.62,
        band_low_energy=12.0,
        band_mid_energy=5.5,
        band_high_energy=1.2,
        total_spectral_energy=18.7,
        harmonic_ratio=0.35,
    )


def _make_decision(
    sensor_id: str,
    *,
    severity: AlertSeverity,
    transmission: TransmissionDecision,
    window_idx: int = 10,
    timestamp_ns: int = 1_765_920_000_250_000_000,
    anomaly_score: float = 1.25,
    threshold: float = 2.5,
    p_value: float = 0.35,
    effective_alpha: float = 0.05,
    drift_detected: bool = False,
    reason: str = "",
) -> DriftDecision:
    return DriftDecision(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=timestamp_ns,
        anomaly_score=anomaly_score,
        threshold=threshold,
        p_value=p_value,
        effective_alpha=effective_alpha,
        severity=severity,
        drift_detected=drift_detected,
        transmission=transmission,
        reason=reason,
    )


def test_render_edge_dashboard_all_severities_and_kpis() -> None:
    stats = PipelineStats(
        frames_ingested=12_480,
        frames_dropped_chaos=17,
        windows_processed=1_024,
        alerts_emitted=7,
        drifts_detected=3,
        bytes_raw_total=1_000_000,
        bytes_transmitted=155_000,
        wal_records_written=12_463,
        parquet_rows_flushed=980,
        latencies_ms=[1.0, 2.0, 3.0, 4.0, 10.0],
    )

    latest_by_sensor = {
        "pump-01": (
            _make_features("pump-01", rms=0.412, kurtosis=2.95, dominant_freq_hz=60.0),
            _make_decision(
                "pump-01",
                severity="normal",
                transmission="drop_normal",
                anomaly_score=0.812,
                threshold=2.450,
                p_value=0.4820,
                effective_alpha=0.0500,
            ),
        ),
        "motor-02": (
            _make_features("motor-02", rms=1.284, kurtosis=4.60, dominant_freq_hz=420.5),
            _make_decision(
                "motor-02",
                severity="watch",
                transmission="transmit_summary",
                anomaly_score=2.115,
                threshold=2.450,
                p_value=0.0412,
                effective_alpha=0.0480,
                reason="Bearing harmonic energy rising",
            ),
        ),
        "spindle-03": (
            _make_features("spindle-03", rms=3.750, kurtosis=8.92, dominant_freq_hz=2_410.0),
            _make_decision(
                "spindle-03",
                severity="alert",
                transmission="transmit_raw",
                anomaly_score=5.420,
                threshold=2.450,
                p_value=0.0025,
                effective_alpha=0.0420,
                drift_detected=True,
                reason="High-frequency impact burst & conformal drift",
            ),
        ),
    }

    recent_alerts = [
        _make_decision(
            "motor-02",
            severity="watch",
            transmission="transmit_summary",
            timestamp_ns=1_765_920_000_100_000_000,
            reason="Bearing harmonic energy rising",
        ),
        _make_decision(
            "spindle-03",
            severity="alert",
            transmission="transmit_raw",
            timestamp_ns=1_765_920_005_500_000_000,
            drift_detected=True,
            reason="High-frequency impact burst & conformal drift",
        ),
    ]

    panel = render_edge_dashboard(stats, latest_by_sensor, recent_alerts)
    assert isinstance(panel, Panel)

    console = Console(record=True, width=120)
    console.print(panel)
    rendered = console.export_text()

    assert "…" not in rendered

    # Top KPI strip
    assert "Frames Ingested" in rendered
    assert "12,480" in rendered
    assert "Windows Processed" in rendered
    assert "1,024" in rendered
    assert "Alerts" in rendered
    assert "Drifts" in rendered
    assert "Edge Bandwidth Saved" in rendered
    assert "84.50%" in rendered
    assert "p50/p99 Latency (ms)" in rendered
    assert "3.00 / 9.76" in rendered
    assert "WAL Records Written" in rendered
    assert "12,463" in rendered
    assert "Parquet Rows Flushed" in rendered
    assert "980" in rendered

    # Per-sensor rows and formatting
    for token in (
        "pump-01",
        "motor-02",
        "spindle-03",
        "0.412",
        "2.95",
        "60.0",
        "0.812 / 2.450",
        "0.4820",
        "0.0500",
        "1.284",
        "4.60",
        "420.5",
        "2.115 / 2.450",
        "0.0412",
        "0.0480",
        "3.750",
        "8.92",
        "2410.0",
        "5.420 / 2.450",
        "0.0025",
        "0.0420",
        "NORMAL",
        "WATCH",
        "ALERT",
        "DROP",
        "SUMMARY",
        "RAW",
    ):
        assert token in rendered

    # Recent alerts with formatted timestamps & reasons
    assert "2025-12-16 21:20:00.100Z" in rendered
    assert "2025-12-16 21:20:05.500Z" in rendered
    assert "Bearing harmonic energy rising" in rendered
    assert "High-frequency impact burst & conformal drift" in rendered
    assert "[DRIFT]" in rendered


def test_render_edge_dashboard_limits_recent_alerts_to_last_six() -> None:
    stats = PipelineStats(frames_ingested=100, windows_processed=10, alerts_emitted=8)
    alerts = [
        _make_decision(
            f"sensor-{idx:02d}",
            severity="alert",
            transmission="transmit_raw",
            timestamp_ns=1_765_920_000_000_000_000 + idx * 1_000_000_000,
            reason=f"Alert event #{idx}",
        )
        for idx in range(1, 9)
    ]

    console = Console(record=True, width=120)
    console.print(render_edge_dashboard(stats, {}, alerts))
    rendered = console.export_text()

    assert "Alert event #1" not in rendered
    assert "Alert event #2" not in rendered
    for idx in range(3, 9):
        assert f"Alert event #{idx}" in rendered


def test_render_edge_dashboard_escapes_rich_markup_characters() -> None:
    stats = PipelineStats(frames_ingested=5, windows_processed=1, alerts_emitted=1)
    tricky_sensor = "bearing[01][/red]"
    tricky_reason = "[bold red]unclosed [markup] spike at [120Hz]"

    latest_by_sensor = {
        tricky_sensor: (
            _make_features(tricky_sensor),
            _make_decision(
                tricky_sensor,
                severity="alert",
                transmission="transmit_raw",
                anomaly_score=4.5,
                threshold=2.0,
                p_value=0.001,
                effective_alpha=0.05,
                reason=tricky_reason,
            ),
        )
    }
    alerts = [latest_by_sensor[tricky_sensor][1]]

    console = Console(record=True, width=120)
    console.print(render_edge_dashboard(stats, latest_by_sensor, alerts))
    rendered = console.export_text()

    assert tricky_sensor in rendered
    assert tricky_reason in rendered


def test_render_edge_dashboard_handles_empty_state() -> None:
    stats = PipelineStats()

    console = Console(record=True, width=120)
    console.print(render_edge_dashboard(stats, {}, []))
    rendered = console.export_text()

    assert "0.00%" in rendered
    assert "0.00 / 0.00" in rendered
    assert "No active sensors reported yet." in rendered
    assert "No recent alerts." in rendered
