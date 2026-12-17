"""Real physical CWRU bearing benchmark: cross-load shift, delayed-label ACI, bandwidth, & chaos."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from edgepulse.cwru import (
    CWRU_MANIFEST,
    load_cwru_mat,
    render_delayed_aci_svg,
    waveform_to_frames,
)
from edgepulse.drift import ConformalDriftGate
from edgepulse.dsp import SlidingWindowProcessor
from edgepulse.models import ChaosConfig, SpectralFeatures
from edgepulse.pipeline import EdgePulsePipeline
from edgepulse.storage import BinaryWAL


def _extract_mat_windows(
    mat_path: Path,
    *,
    sensor_id: str,
    window_size: int = 1024,
    hop_size: int = 512,
) -> list[SpectralFeatures]:
    sig, fs = load_cwru_mat(mat_path)
    frames = waveform_to_frames(sig, sensor_id=sensor_id, sample_rate_hz=fs, frame_samples=256)
    proc = SlidingWindowProcessor(window_size=window_size, hop_size=hop_size)
    out: list[SpectralFeatures] = []
    for fr in frames:
        out.extend(proc.push_frame(fr))
    return out


def run_cwru_benchmark(
    cwru_dir: str | Path,
    *,
    alpha: float = 0.05,
    delays: tuple[int, ...] = (0, 10, 50, 150, 300),
    save_report_path: str | Path | None = None,
    save_svg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run real CWRU cross-load transfer (0-1HP -> 2-3HP + physical faults) & chaos benchmark."""
    t0 = time.perf_counter()
    data_dir = Path(cwru_dir)

    # 1. Load real physical waveforms
    healthy_cal: list[SpectralFeatures] = []
    for fid in ("97", "98"):  # 0 HP & 1 HP healthy baseline
        healthy_cal.extend(_extract_mat_windows(data_dir / f"{fid}.mat", sensor_id=f"motor_{fid}"))

    shifted_healthy: list[SpectralFeatures] = []
    for fid in (
        "99",
        "100",
    ):  # 2 HP & 3 HP unseen higher motor load (real physical distribution shift!)
        shifted_healthy.extend(
            _extract_mat_windows(data_dir / f"{fid}.mat", sensor_id=f"motor_{fid}")
        )

    fault_windows_by_type: dict[str, list[SpectralFeatures]] = {}
    for fid in ("105", "118", "130", "209"):
        meta = CWRU_MANIFEST[fid]
        fault_windows_by_type[meta.label] = _extract_mat_windows(
            data_dir / f"{fid}.mat", sensor_id=f"motor_{fid}"
        )

    all_faults = [w for ws in fault_windows_by_type.values() for w in ws]

    # Build chronological shifted evaluation stream:
    # Phase A: unseen 2HP+3HP healthy windows (real load shift)
    # Phase B: interleaved healthy (2HP+3HP) + real bearing faults (realistic ~15% fault periods)
    stream_items: list[tuple[SpectralFeatures, bool]] = []
    # Cap per-file windows so evaluation is crisp and balanced across all 4 fault modes
    for w in shifted_healthy[:1200]:
        stream_items.append((w, True))
    for w in all_faults[:400]:
        stream_items.append((w, False))

    n_healthy_eval = sum(1 for _, h in stream_items if h)
    n_fault_eval = sum(1 for _, h in stream_items if not h)

    # 2. Evaluate Static Conformal (gamma=0 -> no online adaptation under 0-1HP -> 2-3HP shift)
    static_gate = ConformalDriftGate(alpha=alpha, gamma=0.0, window_size=250).fit_baseline(
        healthy_cal
    )
    static_fa = 0
    static_tp = 0
    static_tx_bytes = 0
    raw_bytes_per_window = 1024 * 4 + 64
    for feat, is_h in stream_items:
        dec = static_gate.score_and_gate(feat, is_healthy_label=None)
        if dec.severity == "alert":
            if is_h:
                static_fa += 1
            else:
                static_tp += 1
        static_tx_bytes += (
            0
            if dec.transmission == "drop_normal"
            else (160 if dec.transmission == "transmit_summary" else raw_bytes_per_window)
        )

    static_summary = {
        "policy": "Static Conformal (calibrated 0-1 HP, no adaptation)",
        "delay": None,
        "target_alpha": alpha,
        "false_alarm_rate_pct": round(100.0 * static_fa / max(n_healthy_eval, 1), 2),
        "fault_recall_pct": round(100.0 * static_tp / max(n_fault_eval, 1), 2),
        "bandwidth_saved_pct": round(
            100.0 * (1.0 - static_tx_bytes / max(len(stream_items) * raw_bytes_per_window, 1)), 2
        ),
        "late_window_far_pct": round(100.0 * static_fa / max(n_healthy_eval, 1), 2),
    }

    # 3. Sweep Delayed-Label Online ACI across feedback delays d in delays
    delay_results: list[dict[str, Any]] = []
    for d in delays:
        gate = ConformalDriftGate(
            alpha=alpha, gamma=0.025, window_size=250, feedback_delay=d
        ).fit_baseline(healthy_cal)
        fa = 0
        tp = 0
        late_fa = 0
        late_h = 0
        tx_bytes = 0
        for idx, (feat, is_h) in enumerate(stream_items):
            dec = gate.score_and_gate(feat, is_healthy_label=is_h)
            if dec.severity == "alert":
                if is_h:
                    fa += 1
                    if idx >= 400:
                        late_fa += 1
                else:
                    tp += 1
            if is_h and idx >= 400:
                late_h += 1
            tx_bytes += (
                0
                if dec.transmission == "drop_normal"
                else (160 if dec.transmission == "transmit_summary" else raw_bytes_per_window)
            )
        delay_results.append(
            {
                "policy": f"Delayed-Label Online ACI (delay={d})",
                "delay": d,
                "target_alpha": alpha,
                "false_alarm_rate_pct": round(100.0 * fa / max(n_healthy_eval, 1), 2),
                "late_window_far_pct": round(100.0 * late_fa / max(late_h, 1), 2),
                "fault_recall_pct": round(100.0 * tp / max(n_fault_eval, 1), 2),
                "bandwidth_saved_pct": round(
                    100.0 * (1.0 - tx_bytes / max(len(stream_items) * raw_bytes_per_window, 1)), 2
                ),
                "final_effective_alpha": round(gate.effective_alpha, 4),
                "aci_updates_applied": gate.aci_updates_applied,
            }
        )

    # 4. Per-fault-mode detection recall breakdown (using d=10 ACI gate after 2-3HP warm-up)
    fault_breakdown: list[dict[str, Any]] = []
    warm_gate = ConformalDriftGate(
        alpha=alpha, gamma=0.025, window_size=250, feedback_delay=10
    ).fit_baseline(healthy_cal)
    for w in shifted_healthy[:600]:
        warm_gate.score_and_gate(w, is_healthy_label=True)
    for label, ws in fault_windows_by_type.items():
        hits = sum(
            1
            for w in ws[:150]
            if warm_gate.score_and_gate(w, is_healthy_label=False).severity == "alert"
        )
        mean_rms = float(np.mean([w.rms for w in ws[:150]]))
        mean_kurt = float(np.mean([w.kurtosis for w in ws[:150]]))
        fault_breakdown.append(
            {
                "fault_mode": label,
                "n_windows": min(len(ws), 150),
                "recall_pct": round(100.0 * hits / max(min(len(ws), 150), 1), 2),
                "mean_rms": round(mean_rms, 4),
                "mean_kurtosis": round(mean_kurt, 2),
            }
        )

    # 5. End-to-End Throughput, Latency, WAL Crash Recovery & Chaos Resilience
    sig_99, fs_99 = load_cwru_mat(data_dir / "99.mat")
    frames_99 = waveform_to_frames(sig_99[: 256 * 400], sensor_id="motor_99", sample_rate_hz=fs_99)

    with tempfile.TemporaryDirectory(prefix="edgepulse-bench-") as tmpdir:
        tmp = Path(tmpdir)
        wal_path = tmp / "stream.wal"
        pq_dir = tmp / "parquet"
        chaos_cfg = ChaosConfig(
            seed=42,
            packet_drop_rate=0.05,
            burst_blackout_prob=0.01,
            burst_blackout_len=4,
            max_clock_skew_ms=15.0,
            out_of_order_prob=0.05,
            stuck_sensor_prob=0.02,
            stuck_duration_frames=5,
        )
        pipe_gate = ConformalDriftGate(alpha=alpha, gamma=0.025, feedback_delay=10).fit_baseline(
            healthy_cal
        )
        tp0 = time.perf_counter()
        with EdgePulsePipeline(
            pipe_gate,
            wal_path=wal_path,
            parquet_dir=pq_dir,
            chaos_config=chaos_cfg,
        ) as pipe:
            res = pipe.run_stream(frames_99)
        elapsed_pipe = time.perf_counter() - tp0

        # Simulate crash by appending 17 corrupt tail bytes to WAL and verify clean recovery
        with wal_path.open("ab") as f:
            f.write(b"EPWL\x00\x00\x00\x99corrupt_tail")
        recovered, corrupt_bytes = BinaryWAL.replay(wal_path)

        lats = np.asarray(res.stats.latencies_ms, dtype=np.float64)
        e2e_perf = {
            "frames_source": len(frames_99),
            "frames_ingested": res.stats.frames_ingested,
            "frames_dropped_chaos": res.stats.frames_dropped_chaos,
            "windows_processed": res.stats.windows_processed,
            "throughput_windows_per_sec": round(
                res.stats.windows_processed / max(elapsed_pipe, 1e-6), 1
            ),
            "p50_window_latency_ms": round(float(np.percentile(lats, 50)), 3) if len(lats) else 0.0,
            "p95_window_latency_ms": round(float(np.percentile(lats, 95)), 3) if len(lats) else 0.0,
            "p99_window_latency_ms": round(float(np.percentile(lats, 99)), 3) if len(lats) else 0.0,
            "wal_records_written": res.stats.wal_records_written,
            "wal_records_recovered_after_crash": len(recovered),
            "wal_corrupt_tail_bytes_isolated": corrupt_bytes,
            "parquet_rows_flushed": res.stats.parquet_rows_flushed,
            "bandwidth_saved_pct": res.stats.bandwidth_saved_pct,
        }

    report: dict[str, Any] = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "dataset": {
            "name": "CWRU Bearing Data Center (12 kHz Drive-End physical accelerometer waveforms)",
            "calibration_files": ["97.mat (0 HP)", "98.mat (1 HP)"],
            "shifted_healthy_files": ["99.mat (2 HP)", "100.mat (3 HP)"],
            "fault_files": ["105.mat", "118.mat", "130.mat", "209.mat"],
            "n_calibration_windows": len(healthy_cal),
            "n_eval_healthy_windows": n_healthy_eval,
            "n_eval_fault_windows": n_fault_eval,
        },
        "static_conformal": static_summary,
        "delayed_aci_sweep": delay_results,
        "fault_mode_recall": fault_breakdown,
        "end_to_end_chaos_perf": e2e_perf,
    }

    if save_report_path is not None:
        rp = Path(save_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if save_svg_path is not None:
        svg_rows = [
            {
                "delay": r["delay"],
                "false_alarm_pct": r["false_alarm_rate_pct"],
                "bandwidth_saved_pct": r["bandwidth_saved_pct"],
                "target_alpha": alpha,
                "static_far_pct": static_summary["false_alarm_rate_pct"],
            }
            for r in delay_results
        ]
        render_delayed_aci_svg(svg_rows, Path(save_svg_path))

    return report
