"""Tests for robust spectral scoring, Page-Hinkley drift, conformal gating, and delayed ACI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgepulse.drift import ConformalDriftGate, PageHinkleyDetector, RobustSpectralScorer
from edgepulse.models import SpectralFeatures


def _make_healthy_features(
    rng: np.random.Generator,
    n: int,
    *,
    start_idx: int = 0,
    sensor_id: str = "motor-01",
    shift_scale: float = 0.0,
) -> list[SpectralFeatures]:
    """Generate synthetic exchangeable healthy (or mildly shifted) spectral windows."""
    features: list[SpectralFeatures] = []
    for i in range(n):
        idx = start_idx + i
        rms = float(1.0 + shift_scale * 0.25 + rng.normal(0.0, 0.05))
        p2p = float(3.2 + shift_scale * 0.6 + rng.normal(0.0, 0.15))
        crest = float(3.2 + shift_scale * 0.3 + rng.normal(0.0, 0.12))
        kurt = float(3.0 + shift_scale * 0.8 + rng.normal(0.0, 0.2))
        skew = float(0.0 + rng.normal(0.0, 0.1))
        dom_freq = float(60.0 + shift_scale * 2.0 + rng.normal(0.0, 0.5))
        centroid = float(220.0 + shift_scale * 45.0 + rng.normal(0.0, 8.0))
        entropy = float(0.45 + shift_scale * 0.08 + rng.normal(0.0, 0.02))
        low_e = float(10.0 + shift_scale * 1.5 + rng.normal(0.0, 0.5))
        mid_e = float(3.0 + shift_scale * 0.9 + rng.normal(0.0, 0.2))
        high_e = float(0.8 + shift_scale * 0.5 + rng.normal(0.0, 0.08))
        total_e = max(0.1, low_e + mid_e + high_e)
        harm_ratio = float(0.72 + rng.normal(0.0, 0.03))
        features.append(
            SpectralFeatures(
                sensor_id=sensor_id,
                window_idx=idx,
                timestamp_ns=1_700_000_000_000_000_000 + idx * 100_000_000,
                sample_rate_hz=12_800.0,
                rms=rms,
                peak_to_peak=p2p,
                crest_factor=crest,
                kurtosis=kurt,
                skewness=skew,
                dominant_freq_hz=dom_freq,
                spectral_centroid_hz=centroid,
                spectral_entropy=entropy,
                band_low_energy=low_e,
                band_mid_energy=mid_e,
                band_high_energy=high_e,
                total_spectral_energy=total_e,
                harmonic_ratio=harm_ratio,
                stuck_signal=False,
            )
        )
    return features


def _make_fault_features(
    rng: np.random.Generator,
    n: int,
    *,
    start_idx: int = 1000,
    sensor_id: str = "motor-01",
) -> list[SpectralFeatures]:
    """Generate bearing-fault / impact-resonance spectral anomalies."""
    return _make_healthy_features(rng, n, start_idx=start_idx, sensor_id=sensor_id, shift_scale=3.5)


def test_robust_spectral_scorer_fit_and_score() -> None:
    rng = np.random.default_rng(101)
    healthy = _make_healthy_features(rng, 120)
    faults = _make_fault_features(rng, 40)

    scorer = RobustSpectralScorer()
    with pytest.raises(RuntimeError):
        scorer.score(healthy[0])
    with pytest.raises(ValueError):
        scorer.fit([])

    scorer.fit(healthy)
    assert scorer.is_fitted

    healthy_scores = scorer.score_batch(healthy)
    fault_scores = scorer.score_batch(faults)

    assert np.all(healthy_scores >= 0.0)
    assert np.all(np.isfinite(healthy_scores))
    assert float(np.median(fault_scores)) > 5.0 * float(np.median(healthy_scores))

    # Constant feature falls back cleanly to scale_floor without NaN/Inf
    constant_windows = [
        SpectralFeatures(
            sensor_id="s1",
            window_idx=i,
            timestamp_ns=i,
            sample_rate_hz=1000.0,
            rms=1.0,
            peak_to_peak=2.0,
            crest_factor=2.0,
            kurtosis=3.0,
            skewness=0.0,
            dominant_freq_hz=60.0,
            spectral_centroid_hz=60.0,
            spectral_entropy=0.1,
            band_low_energy=1.0,
            band_mid_energy=0.0,
            band_high_energy=0.0,
            total_spectral_energy=1.0,
            harmonic_ratio=1.0,
            stuck_signal=False,
        )
        for i in range(10)
    ]
    const_scorer = RobustSpectralScorer(scale_floor=1e-6).fit(constant_windows)
    assert const_scorer.score(constant_windows[0]) == 0.0


def test_robust_spectral_scorer_flags_stuck_signal() -> None:
    rng = np.random.default_rng(102)
    healthy = _make_healthy_features(rng, 80)
    scorer = RobustSpectralScorer(stuck_penalty=1_000.0).fit(healthy)

    # Even with healthy-looking numbers, stuck_signal=True gets a high anomaly score
    normal_feat = healthy[0]
    stuck_feat = SpectralFeatures(
        sensor_id=normal_feat.sensor_id,
        window_idx=999,
        timestamp_ns=normal_feat.timestamp_ns,
        sample_rate_hz=normal_feat.sample_rate_hz,
        rms=normal_feat.rms,
        peak_to_peak=normal_feat.peak_to_peak,
        crest_factor=normal_feat.crest_factor,
        kurtosis=normal_feat.kurtosis,
        skewness=normal_feat.skewness,
        dominant_freq_hz=normal_feat.dominant_freq_hz,
        spectral_centroid_hz=normal_feat.spectral_centroid_hz,
        spectral_entropy=normal_feat.spectral_entropy,
        band_low_energy=normal_feat.band_low_energy,
        band_mid_energy=normal_feat.band_mid_energy,
        band_high_energy=normal_feat.band_high_energy,
        total_spectral_energy=normal_feat.total_spectral_energy,
        harmonic_ratio=normal_feat.harmonic_ratio,
        stuck_signal=True,
    )
    assert scorer.score(stuck_feat) >= 2_000.0
    assert scorer.score(stuck_feat) > 100.0 * scorer.score(normal_feat)


def test_page_hinkley_detects_upward_mean_shift() -> None:
    rng = np.random.default_rng(202)
    ph = PageHinkleyDetector(delta=0.05, threshold=15.0, min_instances=20)

    # Stationary baseline stream should not trigger drift
    stationary = rng.normal(loc=3.0, scale=0.4, size=100)
    stationary_flags = [ph.update(float(x)) for x in stationary]
    assert not any(stationary_flags)

    # Persistent upward mean shift should trigger drift reliably
    shifted = rng.normal(loc=5.5, scale=0.4, size=60)
    shifted_flags = [ph.update(float(x)) for x in shifted]
    assert any(shifted_flags)
    first_detect = shifted_flags.index(True)
    assert first_detect < 30
    assert ph.statistic > ph.threshold

    ph.reset()
    assert ph.n_samples == 0
    assert ph.statistic == 0.0
    assert not ph.drift_detected


def test_conformal_baseline_bounds_false_alarm_rate_near_alpha() -> None:
    rng = np.random.default_rng(303)
    alpha = 0.05
    cal_healthy = _make_healthy_features(rng, 400, start_idx=0)
    test_healthy = _make_healthy_features(rng, 1_000, start_idx=400)

    gate = ConformalDriftGate(alpha=alpha, feedback_delay=0).fit_baseline(cal_healthy)
    assert gate.is_fitted
    assert math.isfinite(gate.baseline_threshold)

    decisions = [gate.score_and_gate(feat) for feat in test_healthy]
    alerts = [d for d in decisions if d.severity == "alert"]
    false_alarm_rate = len(alerts) / len(decisions)

    # Finite-sample conformal guarantee bounds E[FAR] <= alpha (with small sampling spread)
    assert 0.01 <= false_alarm_rate <= 0.085
    assert all(0.0 < d.p_value <= 1.0 for d in decisions)
    assert all(d.effective_alpha == pytest.approx(alpha) for d in decisions)

    # Higher alpha produces a strictly tighter (lower or equal) threshold
    looser_gate = ConformalDriftGate(alpha=0.15).fit_baseline(cal_healthy)
    assert looser_gate.baseline_threshold <= gate.baseline_threshold

    # Tiny calibration set honestly abstains with +inf threshold
    tiny_gate = ConformalDriftGate(alpha=0.05).fit_baseline(cal_healthy[:5])
    assert math.isinf(tiny_gate.baseline_threshold)


def test_high_fault_recall_and_edge_transmission_gating() -> None:
    rng = np.random.default_rng(404)
    cal_healthy = _make_healthy_features(rng, 250, start_idx=0)
    test_healthy = _make_healthy_features(rng, 300, start_idx=250)
    faults = _make_fault_features(rng, 100, start_idx=600)

    gate = ConformalDriftGate(alpha=0.05).fit_baseline(cal_healthy)

    # Normal healthy traffic should overwhelmingly be dropped to save edge bandwidth
    healthy_decisions = [gate.score_and_gate(feat) for feat in test_healthy]
    drop_rate = sum(d.transmission == "drop_normal" for d in healthy_decisions) / len(
        healthy_decisions
    )
    assert drop_rate > 0.65

    # Every alert transmits raw; every normal drops; every watch transmits summary
    for d in healthy_decisions:
        if d.severity == "alert":
            assert d.transmission == "transmit_raw"
        elif d.severity == "watch":
            assert d.transmission == "transmit_summary"
        else:
            assert d.transmission == "drop_normal"

    # Fault windows should achieve near-100% recall and transmit raw waveforms
    fault_decisions = [gate.score_and_gate(feat) for feat in faults]
    recall = sum(d.severity == "alert" for d in fault_decisions) / len(fault_decisions)
    assert recall >= 0.98
    assert all(d.transmission == "transmit_raw" for d in fault_decisions if d.severity == "alert")
    assert float(np.median([d.p_value for d in fault_decisions])) <= 0.05


def test_watch_tier_on_intermediate_score_and_drift() -> None:
    rng = np.random.default_rng(505)
    cal_healthy = _make_healthy_features(rng, 250, start_idx=0)
    gate = ConformalDriftGate(
        alpha=0.05,
        watch_ratio=0.75,
        ph_delta=0.05,
        ph_threshold=10.0,
        ph_min_instances=15,
    ).fit_baseline(cal_healthy)

    # Construct a synthetic feature whose score lands strictly inside (0.75 * thresh, thresh]
    thresh = gate.current_threshold()
    target_score = 0.85 * thresh
    med = gate.scorer.medians
    scales = gate.scorer.scales
    # Perturb only feature 0 (rms) by target_score * scales[0]
    watch_feat = SpectralFeatures(
        sensor_id="motor-01",
        window_idx=300,
        timestamp_ns=1_700_000_000_000_000_000,
        sample_rate_hz=12_800.0,
        rms=float(med[0] + target_score * scales[0]),
        peak_to_peak=float(med[1]),
        crest_factor=float(med[2]),
        kurtosis=float(med[3]),
        skewness=float(med[4]),
        dominant_freq_hz=float(med[5]),
        spectral_centroid_hz=float(med[6]),
        spectral_entropy=float(med[7]),
        band_low_energy=float(med[8]),
        band_mid_energy=float(med[9]),
        band_high_energy=float(med[10]),
        total_spectral_energy=float(med[11]),
        harmonic_ratio=float(med[12]),
        stuck_signal=False,
    )
    decision = gate.score_and_gate(watch_feat)
    assert 0.75 * decision.threshold < decision.anomaly_score <= decision.threshold
    assert decision.severity == "watch"
    assert decision.transmission == "transmit_summary"

    # Now feed mildly shifted windows (below alert threshold, above baseline mean) to trip PH drift
    gate_drift = ConformalDriftGate(
        alpha=0.05,
        ph_delta=0.05,
        ph_threshold=8.0,
        ph_min_instances=15,
    ).fit_baseline(cal_healthy)
    for feat in _make_healthy_features(rng, 40, start_idx=0):
        gate_drift.score_and_gate(feat)
    mild_shift = _make_healthy_features(rng, 50, start_idx=40, shift_scale=0.65)
    shift_decisions = [gate_drift.score_and_gate(feat) for feat in mild_shift]
    assert any(d.drift_detected for d in shift_decisions)
    assert any(
        d.drift_detected and d.severity in ("watch", "alert") and d.transmission != "drop_normal"
        for d in shift_decisions
    )


def test_stuck_signal_immediate_alert_even_with_inf_threshold() -> None:
    rng = np.random.default_rng(606)
    cal_healthy = _make_healthy_features(rng, 200, start_idx=0)
    gate = ConformalDriftGate(alpha=0.05).fit_baseline(cal_healthy)

    # Exact baseline median values, but stuck_signal=True
    med = gate.scorer.medians
    stuck = SpectralFeatures(
        sensor_id="motor-01",
        window_idx=500,
        timestamp_ns=1_700_000_000_000_000_000,
        sample_rate_hz=12_800.0,
        rms=float(med[0]),
        peak_to_peak=float(med[1]),
        crest_factor=float(med[2]),
        kurtosis=float(med[3]),
        skewness=float(med[4]),
        dominant_freq_hz=float(med[5]),
        spectral_centroid_hz=float(med[6]),
        spectral_entropy=float(med[7]),
        band_low_energy=float(med[8]),
        band_mid_energy=float(med[9]),
        band_high_energy=float(med[10]),
        total_spectral_energy=float(med[11]),
        harmonic_ratio=float(med[12]),
        stuck_signal=True,
    )
    dec = gate.score_and_gate(stuck)
    assert dec.severity == "alert"
    assert dec.transmission == "transmit_raw"
    assert dec.reason == "stuck_signal"
    assert dec.anomaly_score >= 1_000.0

    # Even with +inf conformal threshold (tiny calibration set), stuck_signal alerts immediately
    tiny_gate = ConformalDriftGate(alpha=0.05).fit_baseline(cal_healthy[:5])
    assert math.isinf(tiny_gate.current_threshold())
    dec_tiny = tiny_gate.score_and_gate(stuck)
    assert dec_tiny.severity == "alert"
    assert dec_tiny.transmission == "transmit_raw"
    assert dec_tiny.reason == "stuck_signal"


def test_delayed_label_aci_zero_vs_25_delay() -> None:
    rng = np.random.default_rng(707)
    cal_healthy = _make_healthy_features(rng, 250, start_idx=0)

    # Benign operating-regime shift: machinery runs under higher nominal load,
    # so initially the unadapted threshold fires many false alarms, while QA labels
    # confirm the windows are healthy (is_healthy_label=True).
    shifted_healthy = _make_healthy_features(rng, 160, start_idx=300, shift_scale=1.35)

    gate_d0 = ConformalDriftGate(
        alpha=0.05, gamma=0.02, window_size=150, feedback_delay=0
    ).fit_baseline(cal_healthy)
    gate_d25 = ConformalDriftGate(
        alpha=0.05, gamma=0.02, window_size=150, feedback_delay=25
    ).fit_baseline(cal_healthy)

    decisions_d0 = []
    decisions_d25 = []
    for step, feat in enumerate(shifted_healthy):
        d0 = gate_d0.score_and_gate(feat, is_healthy_label=True)
        d25 = gate_d25.score_and_gate(feat, is_healthy_label=True)
        decisions_d0.append(d0)
        decisions_d25.append(d25)

        # For delay=0, feedback applies immediately after each step (queue always empty)
        assert gate_d0.pending_feedback_count == 0
        assert gate_d0.aci_updates_applied == step + 1

        # For delay=25, NO update applies during the first 25 steps (steps 0..24)
        if step < 25:
            assert gate_d25.pending_feedback_count == step + 1
            assert gate_d25.aci_updates_applied == 0
            assert d25.effective_alpha == pytest.approx(0.05)
            assert gate_d25.effective_alpha == pytest.approx(0.05)
        else:
            assert gate_d25.pending_feedback_count == 25
            assert gate_d25.aci_updates_applied == step - 24

    # Decision at step 25 still used frozen alpha=0.05 (strictly causal); step 26 sees first update
    assert decisions_d25[25].effective_alpha == pytest.approx(0.05)
    assert decisions_d25[26].effective_alpha != pytest.approx(0.05)

    # Delay=0 adapts immediately at step 1, tightening alpha_t downward to suppress false alarms
    assert decisions_d0[0].effective_alpha == pytest.approx(0.05)
    assert decisions_d0[1].effective_alpha != pytest.approx(0.05)

    # During the delay blackout (steps 1..25), delay=0 reduces false alarms earlier than delay=25
    early_alerts_d0 = sum(d.severity == "alert" for d in decisions_d0[1:26])
    early_alerts_d25 = sum(d.severity == "alert" for d in decisions_d25[1:26])
    assert early_alerts_d0 < early_alerts_d25

    # Once delayed labels arrive, delay=25 also adapts and suppresses false alarms in the second half
    late_alerts_d25 = sum(d.severity == "alert" for d in decisions_d25[80:])
    late_far_d25 = late_alerts_d25 / len(decisions_d25[80:])
    assert late_far_d25 < 0.25


def test_fault_labels_do_not_corrupt_aci_calibration() -> None:
    rng = np.random.default_rng(808)
    cal_healthy = _make_healthy_features(rng, 200, start_idx=0)
    faults = _make_fault_features(rng, 30, start_idx=200)

    gate = ConformalDriftGate(alpha=0.05, gamma=0.02, feedback_delay=0).fit_baseline(cal_healthy)
    initial_threshold = gate.current_threshold()

    # Feeding confirmed fault windows (is_healthy_label=False) must NOT update alpha_t or threshold
    for feat in faults:
        dec = gate.score_and_gate(feat, is_healthy_label=False)
        assert dec.severity == "alert"

    assert gate.aci_updates_applied == 0
    assert gate.effective_alpha == pytest.approx(0.05)
    assert gate.current_threshold() == pytest.approx(initial_threshold)
