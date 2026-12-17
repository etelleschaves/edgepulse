"""Pure Rich live-ops terminal dashboard renderer for EdgePulse."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from edgepulse.models import (
    AlertSeverity,
    DriftDecision,
    PipelineStats,
    SpectralFeatures,
    TransmissionDecision,
)

MAX_RECENT_ALERTS = 6


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a pre-sorted list of finite floats."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight)


def _latency_p50_p99(latencies_ms: list[float]) -> tuple[float, float]:
    """Return (p50, p99) window processing latency in milliseconds."""
    finite = sorted(float(v) for v in latencies_ms if math.isfinite(v))
    return _percentile(finite, 50.0), _percentile(finite, 99.0)


def _format_timestamp_ns(timestamp_ns: int) -> str:
    """Format an epoch nanosecond timestamp as UTC ISO-like millisecond string."""
    try:
        seconds, rem_ns = divmod(int(timestamp_ns), 1_000_000_000)
        dt = datetime.fromtimestamp(seconds, tz=UTC)
        millis = rem_ns // 1_000_000
        return f"{dt:%Y-%m-%d %H:%M:%S}.{millis:03d}Z"
    except (OverflowError, OSError, ValueError):
        return f"{timestamp_ns}ns"


def _severity_badge(severity: AlertSeverity | str) -> Text:
    """Render a styled severity badge without Rich markup parsing."""
    normalized = str(severity).lower()
    if normalized == "normal":
        return Text(" NORMAL ", style="bold black on green")
    if normalized == "watch":
        return Text(" WATCH ", style="bold black on yellow")
    if normalized == "alert":
        return Text(" ALERT ", style="bold white on red")
    return Text(f" {normalized.upper()} ", style="bold white on magenta")


def _transmission_badge(transmission: TransmissionDecision | str) -> Text:
    """Render the edge transmission gate label."""
    normalized = str(transmission).lower()
    if normalized == "drop_normal":
        return Text("DROP", style="dim")
    if normalized == "transmit_summary":
        return Text("SUMMARY", style="bold cyan")
    if normalized == "transmit_raw":
        return Text("RAW", style="bold red")
    return Text(normalized.upper(), style="dim")


def _kpi_card(label: str, value: str, value_style: str) -> Panel:
    """Build a compact KPI tile for the top metrics strip."""
    content = Text()
    content.append(label, style="dim")
    content.append("\n")
    content.append(value, style=value_style)
    return Panel(
        content,
        box=box.ROUNDED,
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_kpi_strip(stats: PipelineStats) -> Table:
    """Render the 2x4 top KPI strip."""
    p50_ms, p99_ms = _latency_p50_p99(stats.latencies_ms)
    bw_saved = stats.bandwidth_saved_pct

    grid = Table.grid(expand=True, padding=(0, 0))
    for _ in range(4):
        grid.add_column(ratio=1)

    grid.add_row(
        _kpi_card("Frames Ingested", f"{stats.frames_ingested:,}", "bold bright_white"),
        _kpi_card("Windows Processed", f"{stats.windows_processed:,}", "bold bright_white"),
        _kpi_card(
            "Alerts",
            f"{stats.alerts_emitted:,}",
            "bold red" if stats.alerts_emitted > 0 else "bold green",
        ),
        _kpi_card(
            "Drifts",
            f"{stats.drifts_detected:,}",
            "bold yellow" if stats.drifts_detected > 0 else "bold green",
        ),
    )
    grid.add_row(
        _kpi_card(
            "Edge Bandwidth Saved",
            f"{bw_saved:.2f}%",
            "bold green" if bw_saved >= 50.0 else "bold cyan",
        ),
        _kpi_card(
            "p50/p99 Latency (ms)",
            f"{p50_ms:.2f} / {p99_ms:.2f}",
            "bold yellow" if p99_ms >= 50.0 else "bold cyan",
        ),
        _kpi_card("WAL Records Written", f"{stats.wal_records_written:,}", "bold bright_white"),
        _kpi_card("Parquet Rows Flushed", f"{stats.parquet_rows_flushed:,}", "bold bright_white"),
    )
    return grid


def _render_sensor_table(
    latest_by_sensor: dict[str, tuple[SpectralFeatures, DriftDecision]],
) -> Table:
    """Render the per-sensor live spectral and conformal telemetry table."""
    table = Table(
        title="Per-Sensor Live Telemetry",
        title_style="bold cyan",
        box=box.SIMPLE_HEAVY,
        expand=True,
        pad_edge=False,
        header_style="bold cyan",
        caption="No active sensors reported yet." if not latest_by_sensor else None,
        caption_style="dim",
    )
    table.add_column("Sensor ID", justify="left", min_width=10)
    table.add_column("RMS", justify="right", no_wrap=True)
    table.add_column("Kurtosis", justify="right", no_wrap=True)
    table.add_column("Dominant\nFreq (Hz)", justify="right", no_wrap=True)
    table.add_column("Anomaly Score\n/ Threshold", justify="right", no_wrap=True)
    table.add_column("Conformal\np-value", justify="right", no_wrap=True)
    table.add_column("Effective\nalpha", justify="right", no_wrap=True)
    table.add_column("Severity", justify="center", no_wrap=True)
    table.add_column("Transmission\nGate", justify="center", no_wrap=True)

    for sensor_id in sorted(latest_by_sensor):
        features, decision = latest_by_sensor[sensor_id]
        score_style = "bold red" if decision.anomaly_score >= decision.threshold else "white"
        pval_style = "bold yellow" if decision.p_value <= decision.effective_alpha else "white"

        table.add_row(
            Text(sensor_id, style="bold white"),
            Text(f"{features.rms:.3f}"),
            Text(f"{features.kurtosis:.2f}"),
            Text(f"{features.dominant_freq_hz:.1f}"),
            Text(f"{decision.anomaly_score:.3f} / {decision.threshold:.3f}", style=score_style),
            Text(f"{decision.p_value:.4f}", style=pval_style),
            Text(f"{decision.effective_alpha:.4f}"),
            _severity_badge(decision.severity),
            _transmission_badge(decision.transmission),
        )

    return table


def _render_recent_alerts(recent_alerts: list[DriftDecision]) -> Panel:
    """Render the last 6 recent alerts with timestamp, severity, sensor, and reason."""
    tail = recent_alerts[-MAX_RECENT_ALERTS:]
    if not tail:
        body: Table | Text = Text("No recent alerts.", style="dim")
        border_style = "bright_black"
    else:
        log_table = Table.grid(expand=True, padding=(0, 1))
        log_table.add_column("Timestamp", no_wrap=True)
        log_table.add_column("Severity", no_wrap=True)
        log_table.add_column("Sensor", no_wrap=True)
        log_table.add_column("Reason", ratio=1)

        for alert in reversed(tail):
            reason_text = Text(alert.reason if alert.reason else "—", style="white")
            if alert.drift_detected:
                reason_text.append(" [DRIFT]", style="bold magenta")
            log_table.add_row(
                Text(_format_timestamp_ns(alert.timestamp_ns), style="dim"),
                _severity_badge(alert.severity),
                Text(alert.sensor_id, style="bold white"),
                reason_text,
            )

        body = log_table
        border_style = (
            "red"
            if any(a.severity == "alert" for a in tail)
            else "yellow"
            if any(a.severity == "watch" for a in tail)
            else "bright_black"
        )

    return Panel(
        body,
        title=f"Recent Alerts (Last {MAX_RECENT_ALERTS})",
        title_align="left",
        box=box.ROUNDED,
        border_style=border_style,
        padding=(0, 1),
    )


def render_edge_dashboard(
    stats: PipelineStats,
    latest_by_sensor: dict[str, tuple[SpectralFeatures, DriftDecision]],
    recent_alerts: list[DriftDecision],
) -> Panel:
    """Render the EdgePulse live-ops dashboard as a pure Rich Panel."""
    return Panel(
        Group(
            _render_kpi_strip(stats),
            _render_sensor_table(latest_by_sensor),
            _render_recent_alerts(recent_alerts),
        ),
        title=Text("EdgePulse Live-Ops Dashboard", style="bold cyan"),
        subtitle=Text(
            f"Sensors: {len(latest_by_sensor)} | Chaos Dropped: {stats.frames_dropped_chaos:,}",
            style="dim",
        ),
        border_style="cyan",
        box=box.ROUNDED,
        padding=(0, 1),
    )
