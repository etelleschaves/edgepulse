"""Tests for CWRU .mat physical accelerometer loader, frame slicer, and delayed-ACI SVG renderer."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from edgepulse.cwru import (
    CWRU_MANIFEST,
    load_cwru_mat,
    render_delayed_aci_svg,
    waveform_to_frames,
)
from edgepulse.models import TelemetryFrame

REAL_CWRU_97 = Path(__file__).resolve().parents[1] / "data" / "cwru" / "97.mat"


def test_cwru_manifest_entries() -> None:
    expected_ids = {"97", "98", "99", "100", "105", "118", "130", "209"}
    assert set(CWRU_MANIFEST.keys()) == expected_ids

    for file_id in ("97", "98", "99", "100"):
        meta = CWRU_MANIFEST[file_id]
        assert meta.label == "normal"
        assert meta.is_healthy is True
        assert meta.sample_rate_hz == 12000.0
        assert meta.url.endswith(f"/{file_id}.mat")
        assert meta["label"] == "normal"
        assert meta["is_healthy"] is True

    assert [CWRU_MANIFEST[fid].load_hp for fid in ("97", "98", "99", "100")] == [0, 1, 2, 3]
    assert CWRU_MANIFEST["105"].label == "inner_race_007"
    assert CWRU_MANIFEST["118"].label == "ball_007"
    assert CWRU_MANIFEST["130"].label == "outer_race_007"
    assert CWRU_MANIFEST["209"].label == "inner_race_021"
    for fault_id in ("105", "118", "130", "209"):
        assert CWRU_MANIFEST[fault_id].is_healthy is False


def test_load_cwru_mat_with_scipy_savemat(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(loc=0.0, scale=0.25, size=(1024, 1)).astype(np.float64)
    mat_path = tmp_path / "105.mat"
    savemat(
        str(mat_path),
        {
            "X105_DE_time": raw,
            "X105_FE_time": np.zeros((1024, 1), dtype=np.float64),
            "X105RPM": np.array([[1797.0]]),
        },
    )

    signal, sample_rate_hz = load_cwru_mat(mat_path)
    assert isinstance(signal, np.ndarray)
    assert signal.ndim == 1
    assert signal.dtype == np.float64
    assert signal.shape == (1024,)
    assert sample_rate_hz == 12000.0
    np.testing.assert_allclose(signal, raw.ravel())


def test_load_cwru_mat_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cwru_mat(tmp_path / "missing.mat")

    no_de_path = tmp_path / "no_de.mat"
    savemat(str(no_de_path), {"X097_FE_time": np.ones((16, 1))})
    with pytest.raises(ValueError, match="_DE_time"):
        load_cwru_mat(no_de_path)

    empty_de_path = tmp_path / "empty_de.mat"
    savemat(str(empty_de_path), {"X097_DE_time": np.array([], dtype=np.float64)})
    with pytest.raises(ValueError, match="empty"):
        load_cwru_mat(empty_de_path)


@pytest.mark.skipif(
    not REAL_CWRU_97.is_file(),
    reason="Real CWRU 97.mat file not present in CI/environment",
)
def test_load_real_cwru_97_mat() -> None:
    signal, sample_rate_hz = load_cwru_mat(REAL_CWRU_97)
    assert signal.ndim == 1
    assert signal.dtype == np.float64
    assert signal.size > 100_000
    assert sample_rate_hz == 12000.0
    assert np.all(np.isfinite(signal))
    assert float(np.std(signal)) > 0.0


def test_waveform_to_frames_timestamp_continuity() -> None:
    sample_rate_hz = 12000.0
    frame_samples = 256
    n_full_frames = 300
    # Add 73 trailing samples to ensure incomplete tail is cleanly ignored.
    signal = np.arange(n_full_frames * frame_samples + 73, dtype=np.float64) * 0.001
    start_ts_ns = 1_700_000_000_000_000_000

    frames = waveform_to_frames(
        signal,
        sensor_id="cwru-de-97",
        sample_rate_hz=sample_rate_hz,
        frame_samples=frame_samples,
        start_ts_ns=start_ts_ns,
    )

    assert len(frames) == n_full_frames
    assert all(isinstance(f, TelemetryFrame) for f in frames)
    assert frames[0].timestamp_ns == start_ts_ns
    assert frames[0].sensor_id == "cwru-de-97"
    assert frames[0].sample_rate_hz == sample_rate_hz
    assert [f.seq_no for f in frames] == list(range(n_full_frames))
    assert all(len(f.values) == frame_samples for f in frames)
    assert all(not f.corrupted for f in frames)

    # Verify per-step continuity within +-1 ns of ideal period (256 / 12000 s).
    expected_step_ns = (frame_samples * 1_000_000_000) / sample_rate_hz
    for prev, curr in zip(frames, frames[1:], strict=False):
        delta_ns = curr.timestamp_ns - prev.timestamp_ns
        assert delta_ns > 0
        assert abs(delta_ns - expected_step_ns) <= 1.0

    # Verify zero cumulative drift at an exact integer-millisecond boundary:
    # frame 300 offset (if present) would be 300*256/12000 = 6.4s; frame 297 = 297*256/12000 = 6.336s.
    assert frames[297].timestamp_ns - start_ts_ns == 6_336_000_000

    # Verify sample payload fidelity on first and last frame.
    np.testing.assert_allclose(frames[0].values, signal[:frame_samples])
    last_start = (n_full_frames - 1) * frame_samples
    np.testing.assert_allclose(
        frames[-1].values,
        signal[last_start : last_start + frame_samples],
    )


def test_waveform_to_frames_edge_cases() -> None:
    short = np.ones(10, dtype=np.float64)
    assert waveform_to_frames(short, sensor_id="s1", frame_samples=256) == []

    with pytest.raises(ValueError, match="frame_samples"):
        waveform_to_frames(short, sensor_id="s1", frame_samples=0)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        waveform_to_frames(short, sensor_id="s1", sample_rate_hz=0.0)


def test_render_delayed_aci_svg_valid_xml_and_metrics(tmp_path: Path) -> None:
    # Intentionally unsorted by delay to verify internal sorting.
    results = [
        {
            "delay": 50,
            "false_alarm_rate": 0.068,
            "bandwidth_saved_pct": 89.4,
            "static_far": 0.245,
            "target_alpha": 0.05,
        },
        {
            "delay": 0,
            "false_alarm_rate": 0.049,
            "bandwidth_saved_pct": 93.2,
            "static_far": 0.245,
            "target_alpha": 0.05,
        },
        {
            "delay": 10,
            "false_alarm_rate": 0.054,
            "bandwidth_saved_pct": 91.8,
            "static_far": 0.245,
            "target_alpha": 0.05,
        },
        {
            "delay": 25,
            "false_alarm_rate": 0.061,
            "bandwidth_saved_pct": 90.5,
            "static_far": 0.245,
            "target_alpha": 0.05,
        },
    ]
    out_path = tmp_path / "plots" / "delayed_aci.svg"

    returned = render_delayed_aci_svg(results, out_path)
    assert returned == out_path
    assert out_path.is_file()

    svg_text = out_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert "False-Alarm Rate (%)" in svg_text
    assert "Edge Bandwidth Saved (%)" in svg_text
    for expected_tick in ("d=0", "d=10", "d=25", "d=50"):
        assert expected_tick in svg_text
    assert "93.2%" in svg_text
    assert "4.9%" in svg_text
    assert "Static Baseline FAR (%)" in svg_text

    # Confirm SVG contains polylines, bars (rects), and point markers (circles).
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert len(root.findall(".//svg:polyline", ns)) >= 2
    assert len(root.findall(".//svg:circle", ns)) >= len(results)
    assert len(root.findall(".//svg:rect", ns)) >= len(results)


def test_render_delayed_aci_svg_single_point_and_empty(tmp_path: Path) -> None:
    single = [{"delay": 5, "false_alarm_rate": 0.052, "bandwidth_saved_pct": 91.0}]
    out = render_delayed_aci_svg(single, tmp_path / "single.svg", target_alpha=0.05)
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert "d=5" in out.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="at least one"):
        render_delayed_aci_svg([], tmp_path / "empty.svg")
