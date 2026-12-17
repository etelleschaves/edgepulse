"""End-to-end streaming pipeline, WAL crash-recovery, Parquet/DuckDB, and CLI integration tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from edgepulse.api import TelemetryState
from edgepulse.cli import app
from edgepulse.cwru import waveform_to_frames
from edgepulse.drift import ConformalDriftGate
from edgepulse.dsp import SlidingWindowProcessor
from edgepulse.models import ChaosConfig
from edgepulse.pipeline import EdgePulsePipeline
from edgepulse.sink import query_telemetry, sensor_summary_sql
from edgepulse.storage import BinaryWAL


def test_full_edge_to_cloud_pipeline_with_chaos_wal_and_parquet(tmp_path: Path) -> None:
    fs = 12000.0
    rng = np.random.default_rng(123)
    t_cal = np.arange(256 * 80) / fs
    healthy_sig = 0.2 * np.sin(2 * np.pi * 60.0 * t_cal) + rng.normal(0.0, 0.05, size=len(t_cal))

    proc = SlidingWindowProcessor(window_size=1024, hop_size=512)
    cal_feats = []
    for fr in waveform_to_frames(healthy_sig, sensor_id="m1", sample_rate_hz=fs):
        cal_feats.extend(proc.push_frame(fr))

    gate = ConformalDriftGate(alpha=0.05, feedback_delay=5).fit_baseline(cal_feats)

    # Stream: 20 healthy frames followed by 20 high-energy fault frames
    t_eval = np.arange(256 * 40) / fs
    eval_sig = 0.2 * np.sin(2 * np.pi * 60.0 * t_eval) + rng.normal(0.0, 0.05, size=len(t_eval))
    eval_sig[256 * 20 :] += 2.5 * np.sin(2 * np.pi * 800.0 * t_eval[256 * 20 :])
    frames = waveform_to_frames(eval_sig, sensor_id="m1", sample_rate_hz=fs)

    wal_path = tmp_path / "edge.wal"
    pq_dir = tmp_path / "pq"
    state = TelemetryState()

    with EdgePulsePipeline(
        gate,
        wal_path=wal_path,
        parquet_dir=pq_dir,
        chaos_config=ChaosConfig(seed=9, packet_drop_rate=0.05, max_clock_skew_ms=5.0),
        state=state,
    ) as pipe:
        res = pipe.run_stream(frames)

    assert res.stats.windows_processed > 5
    assert res.stats.alerts_emitted >= 1
    assert res.stats.wal_records_written == res.stats.frames_ingested
    assert res.stats.parquet_rows_flushed == res.stats.windows_processed

    # Query persisted Parquet via DuckDB
    rows = query_telemetry(pq_dir, sensor_id="m1", min_severity="alert")
    assert len(rows) >= 1
    summary = sensor_summary_sql(pq_dir)
    assert len(summary) == 1
    assert summary[0]["sensor_id"] == "m1"

    # Simulate WAL crash tail and inspect via CLI
    with wal_path.open("ab") as f:
        f.write(b"EPWL\x00\x00\x00\x20bad")
    runner = CliRunner()
    out = runner.invoke(app, ["inspect-wal", str(wal_path), "--truncate"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data["valid_records"] == res.stats.wal_records_written
    assert data["corrupt_tail_bytes"] == 11
    assert data["truncated_bytes"] == 11

    # Re-replay after truncate has zero corrupt bytes
    recs_after, corrupt_after = BinaryWAL.replay(wal_path)
    assert len(recs_after) == res.stats.wal_records_written
    assert corrupt_after == 0
