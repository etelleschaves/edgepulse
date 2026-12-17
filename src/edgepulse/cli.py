"""Command-line interface for edgepulse."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from edgepulse import __version__
from edgepulse.api import EdgePulseServer, TelemetryState
from edgepulse.benchmark import run_cwru_benchmark
from edgepulse.cwru import load_cwru_mat, waveform_to_frames
from edgepulse.drift import ConformalDriftGate
from edgepulse.dsp import SlidingWindowProcessor
from edgepulse.models import ChaosConfig
from edgepulse.pipeline import EdgePulsePipeline
from edgepulse.storage import BinaryWAL
from edgepulse.tui import render_edge_dashboard

app = typer.Typer(
    name="edgepulse",
    help="Edge-to-cloud streaming telemetry, binary codecs, CRC32 WAL, FFT diagnostics, and delayed-label conformal alerting.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def benchmark(
    cwru_dir: Path = typer.Option(
        Path("data/cwru"), "--cwru-dir", help="Directory containing CWRU .mat files."
    ),
    alpha: float = typer.Option(0.05, "--alpha", help="Target false-alarm rate alpha."),
    save_report: Path = typer.Option(
        Path("artifacts/cwru_benchmark_report.json"),
        "--save-report",
        help="JSON report output path.",
    ),
    save_svg: Path = typer.Option(
        Path("artifacts/delayed_aci_cwru.svg"), "--save-svg", help="SVG plot output path."
    ),
) -> None:
    """Run real CWRU cross-load transfer, delayed-label ACI, bandwidth, and chaos benchmarks."""
    rep = run_cwru_benchmark(
        cwru_dir,
        alpha=alpha,
        save_report_path=save_report,
        save_svg_path=save_svg,
    )
    table = Table(title="CWRU Cross-Load Shift (0-1 HP -> 2-3 HP) + Physical Faults")
    table.add_column("Policy")
    table.add_column("FAR", justify="right")
    table.add_column("Late FAR", justify="right")
    table.add_column("Fault Recall", justify="right")
    table.add_column("BW Saved", justify="right")
    for row in [rep["static_conformal"], *rep["delayed_aci_sweep"]]:
        table.add_row(
            row["policy"],
            f"{row['false_alarm_rate_pct']:.2f}%",
            f"{row['late_window_far_pct']:.2f}%",
            f"{row['fault_recall_pct']:.1f}%",
            f"{row['bandwidth_saved_pct']:.1f}%",
        )
    console.print(table)
    console.print(f"[green]Report -> {save_report}  |  Plot -> {save_svg}[/green]")


@app.command()
def replay(
    baseline_mat: Path = typer.Argument(..., help="Healthy baseline CWRU .mat file."),
    stream_mat: Path = typer.Argument(..., help="Target CWRU .mat file to replay."),
    sensor_id: str = typer.Option("motor_01", "--sensor-id", help="Sensor ID tag."),
    alpha: float = typer.Option(0.05, "--alpha", help="Target false-alarm rate."),
    delay: int = typer.Option(10, "--delay", help="Feedback label delay in windows."),
    packet_drop: float = typer.Option(0.0, "--packet-drop", help="Chaos packet drop rate."),
    wal_path: Path | None = typer.Option(None, "--wal", help="Optional BinaryWAL output path."),
    parquet_dir: Path | None = typer.Option(
        None, "--parquet", help="Optional Parquet sink directory."
    ),
) -> None:
    """Replay a real CWRU accelerometer waveform through the full edge pipeline and render TUI."""
    b_sig, b_fs = load_cwru_mat(baseline_mat)
    b_proc = SlidingWindowProcessor()
    b_feats = []
    for fr in waveform_to_frames(b_sig, sensor_id=sensor_id, sample_rate_hz=b_fs):
        b_feats.extend(b_proc.push_frame(fr))

    gate = ConformalDriftGate(alpha=alpha, feedback_delay=delay).fit_baseline(b_feats)
    s_sig, s_fs = load_cwru_mat(stream_mat)
    frames = waveform_to_frames(s_sig, sensor_id=sensor_id, sample_rate_hz=s_fs)
    chaos = ChaosConfig(packet_drop_rate=packet_drop) if packet_drop > 0.0 else None

    with EdgePulsePipeline(
        gate, wal_path=wal_path, parquet_dir=parquet_dir, chaos_config=chaos
    ) as pipe:
        res = pipe.run_stream(frames)

    alerts = [d for d in res.decisions if d.severity != "normal"]
    console.print(render_edge_dashboard(res.stats, res.latest_by_sensor, alerts))


@app.command("inspect-wal")
def inspect_wal(
    wal_path: Path = typer.Argument(..., help="Path to BinaryWAL file."),
    truncate: bool = typer.Option(False, "--truncate", help="Truncate corrupt/partial tail bytes."),
) -> None:
    """Inspect CRC32 integrity of a BinaryWAL file and optionally recover corrupt tail."""
    records, corrupt_bytes = BinaryWAL.replay(wal_path)
    removed = BinaryWAL.truncate_corrupt_tail(wal_path) if (truncate and corrupt_bytes > 0) else 0
    console.print_json(
        json.dumps(
            {
                "wal_path": str(wal_path),
                "valid_records": len(records),
                "corrupt_tail_bytes": corrupt_bytes,
                "truncated_bytes": removed,
            }
        )
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8088, "--port", help="Bind port."),
) -> None:
    """Start the lightweight HTTP + SSE EdgePulse telemetry server."""
    state = TelemetryState()
    server = EdgePulseServer(state, host=host, port=port)
    console.print(
        f"[green]Serving EdgePulse API at http://{host}:{port} (/health, /metrics, /sensors, /alerts, /stream)[/green]"
    )
    try:
        server.start_background()
        import time

        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()


@app.command()
def version() -> None:
    """Print installed edgepulse version."""
    typer.echo(f"edgepulse {__version__}")
