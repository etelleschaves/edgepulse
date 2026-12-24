"""Robust spectral anomaly scoring, sequential drift detection, and delayed-label conformal gating.

Combines four complementary layers for edge-to-cloud industrial telemetry:
1. ``RobustSpectralScorer``: fits per-feature median & MAD (with variance/floor fallback)
   strictly on healthy calibration windows and computes a non-negative diagonal z-score
   L2 norm anomaly score (immediately flagging stuck sensors).
2. ``RelationalSpectralGuard``: zero-delay, load/scale-invariant comparative spectral
   invariants (normalized band-energy fractions and log high/low resonance ratio)
   calibrated conservatively on healthy windows so physical bearing impacts alert
   immediately even under severe feedback delay.
3. ``PageHinkleyDetector``: classic sequential change-point detector for persistent
   upward mean-shift drift in the anomaly-score stream.
4. ``ConformalDriftGate``: finite-sample conformal calibration (via
   ``edgepulse.invariants.finite_sample_conformal_quantile``) paired with delay-damped,
   non-ruin-clamped Adaptive Conformal Inference (ACI) and bandwidth-saving edge gating.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from edgepulse.invariants import finite_sample_conformal_quantile
from edgepulse.models import (
    SPECTRAL_FEATURE_NAMES,
    AlertSeverity,
    DriftDecision,
    SpectralFeatures,
    TransmissionDecision,
)

_MAD_TO_STD = 1.4826
RELATIONAL_SPECTRAL_NAMES: tuple[str, ...] = (
    "low_energy_frac",
    "mid_energy_frac",
    "high_energy_frac",
    "log_hi_lo_ratio",
)


def extract_relational_spectral_vector(feat: SpectralFeatures) -> np.ndarray:
    """Extract 4 load/amplitude-invariant comparative spectral band invariants.

    Because all four ratios normalize by ``total_spectral_energy`` or compare high-band
    impact resonance against low-band shaft energy, uniform motor-load amplitude scaling
    cancels out while bearing impact/resonance faults shift sharply with zero label delay.
    """
    tot = max(float(feat.total_spectral_energy), 1e-12)
    low_e = max(float(feat.band_low_energy), 0.0)
    mid_e = max(float(feat.band_mid_energy), 0.0)
    high_e = max(float(feat.band_high_energy), 0.0)
    low_frac = low_e / tot
    mid_frac = mid_e / tot
    high_frac = high_e / tot
    log_hi_lo = float(np.log((high_e + 1e-9) / (low_e + 1e-9)))
    return np.array([low_frac, mid_frac, high_frac, log_hi_lo], dtype=np.float64)


@dataclass
class RelationalSpectralGuard:
    """Zero-delay comparative spectral safety check invariant to uniform load scaling.

    Fits per-invariant median & MAD on healthy fit windows and sets a conservative
    finite-sample conformal safety threshold ``safety_margin * q(cal_scores, rel_alpha)``
    strictly on held-out healthy calibration windows.
    """

    rel_alpha: float = 0.005
    safety_margin: float = 2.5
    scale_floor: float = 1e-6
    medians: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    scales: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    threshold: float = float("inf")
    n_fit: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.rel_alpha < 1.0):
            raise ValueError("rel_alpha must lie strictly in (0, 1)")
        if self.safety_margin < 1.0:
            raise ValueError("safety_margin must be >= 1.0")
        if self.scale_floor <= 0.0:
            raise ValueError("scale_floor must be > 0")

    @property
    def is_fitted(self) -> bool:
        return self.n_fit > 0 and self.medians.size == len(RELATIONAL_SPECTRAL_NAMES)

    def fit(
        self,
        fit_features: Sequence[SpectralFeatures],
        cal_features: Sequence[SpectralFeatures],
    ) -> RelationalSpectralGuard:
        """Fit relational location/scale on ``fit_features`` and threshold on ``cal_features``."""
        valid_fit = [
            f for f in fit_features if not f.stuck_signal and f.total_spectral_energy > 1e-12
        ]
        valid_cal = [
            f for f in cal_features if not f.stuck_signal and f.total_spectral_energy > 1e-12
        ]
        if not valid_fit or not valid_cal:
            self.medians = np.array([], dtype=np.float64)
            self.scales = np.array([], dtype=np.float64)
            self.threshold = float("inf")
            self.n_fit = 0
            return self

        mat = np.asarray([extract_relational_spectral_vector(f) for f in valid_fit], dtype=np.float64)
        medians = np.median(mat, axis=0)
        mad_scale = _MAD_TO_STD * np.median(np.abs(mat - medians), axis=0)
        std_scale = np.std(mat, axis=0)
        scales = np.where(mad_scale >= self.scale_floor, mad_scale, std_scale)
        scales = np.maximum(scales, self.scale_floor)

        self.medians = medians
        self.scales = scales
        self.n_fit = int(mat.shape[0])

        cal_scores = np.asarray([self.score(f) for f in valid_cal], dtype=np.float64)
        q_rel = finite_sample_conformal_quantile(cal_scores, self.rel_alpha)
        self.threshold = float(q_rel * self.safety_margin) if np.isfinite(q_rel) else float("inf")
        return self

    def standardized_residuals(self, feat: SpectralFeatures) -> np.ndarray:
        if not self.is_fitted or feat.stuck_signal or feat.total_spectral_energy <= 1e-12:
            return np.zeros(len(RELATIONAL_SPECTRAL_NAMES), dtype=np.float64)
        vec = extract_relational_spectral_vector(feat)
        return (vec - self.medians) / self.scales

    def score(self, feat: SpectralFeatures) -> float:
        if not self.is_fitted or feat.stuck_signal or feat.total_spectral_energy <= 1e-12:
            return 0.0
        z = self.standardized_residuals(feat)
        if not np.all(np.isfinite(z)):
            return 0.0
        return float(np.linalg.norm(z, ord=2))

    def top_contributing_invariant(self, feat: SpectralFeatures) -> str:
        z = np.abs(self.standardized_residuals(feat))
        idx = int(np.argmax(z)) if z.size else 0
        if 0 <= idx < len(RELATIONAL_SPECTRAL_NAMES):
            return RELATIONAL_SPECTRAL_NAMES[idx]
        return f"rel_{idx}"

    def is_breached(self, feat: SpectralFeatures) -> bool:
        if not self.is_fitted or not np.isfinite(self.threshold):
            return False
        return self.score(feat) > self.threshold


@dataclass
class RobustSpectralScorer:
    """Fits per-feature median & MAD on healthy spectral features and scores anomalies.

    The anomaly score is the Euclidean (L2) norm of standardized feature deviations
    from the healthy baseline median, scaled by a consistent MAD estimate with a
    variance fallback for quantized features and a hard lower floor ``scale_floor``.
    Stuck-sensor windows are always elevated by at least ``stuck_penalty``.
    """

    scale_floor: float = 1e-6
    stuck_penalty: float = 1_000.0
    medians: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    scales: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    n_fit: int = 0

    def __post_init__(self) -> None:
        if self.scale_floor <= 0.0:
            raise ValueError("scale_floor must be > 0")
        if self.stuck_penalty <= 0.0:
            raise ValueError("stuck_penalty must be > 0")

    @property
    def is_fitted(self) -> bool:
        return self.n_fit > 0 and self.medians.size > 0 and self.scales.size == self.medians.size

    def fit(self, healthy_features: Sequence[SpectralFeatures]) -> RobustSpectralScorer:
        """Estimate location (median) and scale (MAD) strictly from healthy windows."""
        if not healthy_features:
            raise ValueError("Cannot fit RobustSpectralScorer on empty healthy_features.")

        matrix = np.asarray([feat.as_vector() for feat in healthy_features], dtype=np.float64)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Healthy calibration features must contain only finite values.")

        medians = np.median(matrix, axis=0)
        mad_scale = _MAD_TO_STD * np.median(np.abs(matrix - medians), axis=0)
        std_scale = np.std(matrix, axis=0)

        # Use robust MAD scale whenever non-degenerate; fall back to std for quantized
        # features (e.g., discrete FFT bin frequencies) and finally enforce scale_floor.
        scales = np.where(mad_scale >= self.scale_floor, mad_scale, std_scale)
        scales = np.maximum(scales, self.scale_floor)

        self.medians = medians
        self.scales = scales
        self.n_fit = int(matrix.shape[0])
        return self

    def standardized_residuals(self, feat: SpectralFeatures) -> np.ndarray:
        """Return signed per-feature robust z-scores for a single window."""
        if not self.is_fitted:
            raise RuntimeError("RobustSpectralScorer must be fitted before scoring.")
        vec = np.asarray(feat.as_vector(), dtype=np.float64)
        return (vec - self.medians) / self.scales

    def top_contributing_feature(self, feat: SpectralFeatures) -> str:
        """Identify the spectral feature with the largest absolute standardized deviation."""
        z = self.standardized_residuals(feat)
        abs_z = np.abs(z)
        if not np.all(np.isfinite(abs_z)):
            idx = int(np.flatnonzero(~np.isfinite(abs_z))[0])
        else:
            idx = int(np.argmax(abs_z))
        if 0 <= idx < len(SPECTRAL_FEATURE_NAMES):
            return SPECTRAL_FEATURE_NAMES[idx]
        return f"feature_{idx}"

    def score(self, feat: SpectralFeatures) -> float:
        """Compute non-negative scalar anomaly score (>= 0.0) for one feature window."""
        z = self.standardized_residuals(feat)
        if not np.all(np.isfinite(z)):
            return float(self.stuck_penalty * 2.0)

        base_score = float(np.linalg.norm(z, ord=2))
        if feat.stuck_signal:
            return float(max(base_score, self.stuck_penalty) + self.stuck_penalty)
        return base_score

    def score_batch(self, features: Sequence[SpectralFeatures]) -> np.ndarray:
        """Score a sequence of spectral feature windows into a 1D float64 array."""
        if not features:
            return np.array([], dtype=np.float64)
        return np.asarray([self.score(feat) for feat in features], dtype=np.float64)


@dataclass
class PageHinkleyDetector:
    """Classic Page-Hinkley sequential change-point detector for upward mean shifts.

    Tracks the cumulative deviation ``m_t = sum_{i=1}^t (x_i - mean_i - delta)`` and
    signals drift once ``n >= min_instances`` and ``m_t - min_{j <= t} m_j > threshold``.
    """

    delta: float = 0.05
    threshold: float = 15.0
    min_instances: int = 20
    reset_on_drift: bool = False

    n_samples: int = 0
    running_mean: float = 0.0
    cum_sum: float = 0.0
    min_cum_sum: float = 0.0
    drift_detected: bool = False

    def __post_init__(self) -> None:
        if self.delta < 0.0:
            raise ValueError("delta must be >= 0")
        if self.threshold <= 0.0:
            raise ValueError("threshold must be > 0")
        if self.min_instances < 1:
            raise ValueError("min_instances must be >= 1")

    @property
    def statistic(self) -> float:
        """Current Page-Hinkley test statistic ``m_t - M_t`` (>= 0.0)."""
        return float(max(0.0, self.cum_sum - self.min_cum_sum))

    def reset(self) -> None:
        """Reset all sequential accumulators to their initial state."""
        self.n_samples = 0
        self.running_mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.drift_detected = False

    def update(self, value: float) -> bool:
        """Ingest one scalar observation and return True if upward drift is detected."""
        x = float(value)
        if not np.isfinite(x):
            return self.drift_detected

        self.n_samples += 1
        self.running_mean += (x - self.running_mean) / self.n_samples
        self.cum_sum += x - self.running_mean - self.delta
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum

        detected = (
            self.n_samples >= self.min_instances
            and (self.cum_sum - self.min_cum_sum) > self.threshold
        )
        self.drift_detected = detected
        if detected and self.reset_on_drift:
            self.reset()
            self.drift_detected = True
        return detected


@dataclass
class ConformalDriftGate:
    """Finite-sample conformal anomaly gate with delayed-label ACI and edge transmission control.

    Combines:
    - ``RobustSpectralScorer`` fitted on healthy calibration windows
    - Finite-sample conformal quantile thresholding via ``edgepulse.invariants``
    - Delayed-label Adaptive Conformal Inference (Gibbs & Candes, 2021) where
      ground-truth maintenance/QA labels enter a FIFO queue and only update ``alpha_t``
      once ``len(queue) > feedback_delay``
    - ``PageHinkleyDetector`` for persistent upward mean-shift detection
    - Three-tier edge transmission gating (``drop_normal``, ``transmit_summary``, ``transmit_raw``)
    """

    alpha: float = 0.05
    gamma: float = 0.02
    window_size: int = 200
    feedback_delay: int = 0
    delay_damping: float = 2.0
    non_ruin_alpha_ratio: float = 0.25
    max_alpha_multiplier: float = 2.5
    enable_relational_guard: bool = True
    relational_safety_margin: float = 2.5
    watch_ratio: float = 0.75
    ph_delta: float = 0.05
    ph_threshold: float = 15.0
    ph_min_instances: int = 20
    scorer: RobustSpectralScorer = field(default_factory=RobustSpectralScorer)
    relational_guard: RelationalSpectralGuard | None = None
    drift_detector: PageHinkleyDetector | None = None

    alpha_t: float = field(init=False)
    baseline_scores: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64), init=False
    )
    baseline_threshold: float = field(default=float("inf"), init=False)
    recent_healthy_scores: deque[float] = field(default_factory=deque, init=False)
    pending_feedback: deque[tuple[float, bool, bool]] = field(default_factory=deque, init=False)
    aci_updates_applied: int = field(default=0, init=False)
    _is_fitted: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1)")
        if self.gamma < 0.0:
            raise ValueError("gamma must be >= 0")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.feedback_delay < 0:
            raise ValueError("feedback_delay must be >= 0")
        if self.delay_damping < 0.0:
            raise ValueError("delay_damping must be >= 0")
        if not (0.0 <= self.non_ruin_alpha_ratio <= 1.0):
            raise ValueError("non_ruin_alpha_ratio must lie in [0, 1]")
        if self.max_alpha_multiplier < 1.0:
            raise ValueError("max_alpha_multiplier must be >= 1.0")
        if self.relational_safety_margin < 1.0:
            raise ValueError("relational_safety_margin must be >= 1.0")
        if not (0.0 < self.watch_ratio <= 1.0):
            raise ValueError("watch_ratio must lie in (0, 1]")

        self.alpha_t = float(self.alpha)
        self.recent_healthy_scores = deque(maxlen=self.window_size)
        if self.relational_guard is None:
            self.relational_guard = RelationalSpectralGuard(
                rel_alpha=min(0.01, max(1e-4, self.alpha / 10.0)),
                safety_margin=self.relational_safety_margin,
            )
        if self.drift_detector is None:
            self.drift_detector = PageHinkleyDetector(
                delta=self.ph_delta,
                threshold=self.ph_threshold,
                min_instances=self.ph_min_instances,
            )

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def effective_alpha(self) -> float:
        return float(self.alpha_t)

    @property
    def effective_gamma(self) -> float:
        """Delay-damped ACI step size preserving positive phase margin at large feedback delays."""
        return float(self.gamma / (1.0 + self.delay_damping * self.feedback_delay * self.gamma))

    @property
    def alpha_bounds(self) -> tuple[float, float]:
        """Non-ruin ergodic bounds ``[alpha_min, alpha_max]`` for online ACI updates.

        Keeps ``alpha_t`` strictly above the finite-sample ``+inf`` blindness threshold
        ``1 / (m + 1)`` (preventing catastrophic fault-recall ruin) and bounded above
        ``alpha_max`` (preventing runaway false-alarm / bandwidth collapse).
        """
        m = max(len(self.recent_healthy_scores), len(self.baseline_scores), 1)
        finite_quantile_floor = (1.0 / (m + 1)) + 1e-4
        if self.non_ruin_alpha_ratio <= 0.0:
            alpha_min = 0.0
        else:
            alpha_min = min(self.alpha, max(self.alpha * self.non_ruin_alpha_ratio, finite_quantile_floor))
        alpha_max = min(0.5, max(self.alpha * self.max_alpha_multiplier, self.alpha + 0.05))
        return float(alpha_min), float(alpha_max)

    @property
    def pending_feedback_count(self) -> int:
        return len(self.pending_feedback)

    def _active_calibration_scores(self) -> np.ndarray:
        if self.aci_updates_applied == 0:
            return self.baseline_scores
        return np.asarray(self.recent_healthy_scores, dtype=np.float64)

    def current_threshold(self) -> float:
        """Compute current finite-sample conformal alert threshold at ``alpha_t``."""
        if not self._is_fitted:
            return float("inf")
        scores = self._active_calibration_scores()
        return finite_sample_conformal_quantile(scores, self.alpha_t)

    def conformal_p_value(self, anomaly_score: float) -> float:
        """Compute valid finite-sample conformal p-value under H0: window is healthy."""
        scores = self._active_calibration_scores()
        m = len(scores)
        if m == 0:
            return 1.0
        ge_count = int(np.sum(scores >= anomaly_score))
        return float((1 + ge_count) / (m + 1))

    def fit_baseline(self, healthy_features: list[SpectralFeatures]) -> ConformalDriftGate:
        """Fit scorer and calibrate conformal baseline strictly on healthy windows.

        When enough healthy windows are supplied, splits causally into a scorer-fit
        prefix and a strictly held-out conformal calibration suffix to preserve
        exact finite-sample exchangeability guarantees.
        """
        if not healthy_features:
            raise ValueError("healthy_features must not be empty.")

        n = len(healthy_features)
        min_cal_needed = max(1, int(np.ceil(1.0 / self.alpha)) - 1)
        min_fit_samples = 15

        if n >= min_fit_samples + max(min_cal_needed, 20):
            fit_count = max(min_fit_samples, int(round(n * 0.4)))
            fit_count = min(fit_count, n - max(min_cal_needed, 20))
            fit_slice = healthy_features[:fit_count]
            cal_slice = healthy_features[fit_count:]
        else:
            fit_slice = healthy_features
            cal_slice = healthy_features

        self.scorer.fit(fit_slice)
        if self.relational_guard is not None:
            self.relational_guard.fit(fit_slice, cal_slice)
        cal_scores = self.scorer.score_batch(cal_slice)

        self.baseline_scores = cal_scores
        self.alpha_t = float(self.alpha)
        self.baseline_threshold = finite_sample_conformal_quantile(self.baseline_scores, self.alpha)
        self.recent_healthy_scores = deque(
            (float(s) for s in self.baseline_scores[-self.window_size :]),
            maxlen=self.window_size,
        )
        self.pending_feedback.clear()
        self.aci_updates_applied = 0
        if self.drift_detector is not None:
            self.drift_detector.reset()
        self._is_fitted = True
        return self

    def _apply_delayed_feedback(
        self, anomaly_score: float, alerted: bool, is_healthy_label: bool
    ) -> None:
        self.pending_feedback.append((float(anomaly_score), bool(alerted), bool(is_healthy_label)))
        if len(self.pending_feedback) <= self.feedback_delay:
            return

        obs_score, was_alerted, obs_is_healthy = self.pending_feedback.popleft()
        if obs_is_healthy:
            err_t = 1.0 if was_alerted else 0.0
            gamma_eff = self.effective_gamma
            alpha_min, alpha_max = self.alpha_bounds
            self.alpha_t = float(
                np.clip(self.alpha_t + gamma_eff * (self.alpha - err_t), alpha_min, alpha_max)
            )
            self.recent_healthy_scores.append(obs_score)
            self.aci_updates_applied += 1

    def score_and_gate(
        self,
        feat: SpectralFeatures,
        *,
        is_healthy_label: bool | None = None,
    ) -> DriftDecision:
        """Score one causal window, evaluate drift, decide edge transmission, and update ACI."""
        if not self._is_fitted:
            raise RuntimeError("ConformalDriftGate must be fitted with fit_baseline() first.")

        anomaly_score = self.scorer.score(feat)
        effective_alpha = self.alpha_t
        threshold = self.current_threshold()
        p_value = self.conformal_p_value(anomaly_score)

        assert self.drift_detector is not None
        if feat.stuck_signal:
            drift_detected = self.drift_detector.drift_detected
        else:
            drift_detected = self.drift_detector.update(anomaly_score)

        relational_breach = bool(
            self.enable_relational_guard
            and self.relational_guard is not None
            and self.relational_guard.is_breached(feat)
        )

        severity: AlertSeverity
        transmission: TransmissionDecision
        if feat.stuck_signal:
            severity = "alert"
            transmission = "transmit_raw"
            reason = "stuck_signal"
        elif anomaly_score > threshold:
            severity = "alert"
            transmission = "transmit_raw"
            top_feat = self.scorer.top_contributing_feature(feat)
            reason = f"conformal_alert(top={top_feat})"
        elif relational_breach:
            severity = "alert"
            transmission = "transmit_raw"
            assert self.relational_guard is not None
            top_rel = self.relational_guard.top_contributing_invariant(feat)
            reason = f"relational_spectral_alert(top={top_rel})"
        elif anomaly_score > self.watch_ratio * threshold or drift_detected:
            severity = "watch"
            transmission = "transmit_summary"
            if drift_detected and anomaly_score > self.watch_ratio * threshold:
                reason = "drift_and_elevated_score"
            elif drift_detected:
                reason = "page_hinkley_drift"
            else:
                top_feat = self.scorer.top_contributing_feature(feat)
                reason = f"elevated_score(top={top_feat})"
        else:
            severity = "normal"
            transmission = "drop_normal"
            reason = "normal"

        if is_healthy_label is not None:
            self._apply_delayed_feedback(
                anomaly_score=anomaly_score,
                alerted=(severity == "alert"),
                is_healthy_label=is_healthy_label,
            )

        return DriftDecision(
            sensor_id=feat.sensor_id,
            window_idx=feat.window_idx,
            timestamp_ns=feat.timestamp_ns,
            anomaly_score=anomaly_score,
            threshold=threshold,
            p_value=p_value,
            effective_alpha=effective_alpha,
            severity=severity,
            drift_detected=drift_detected,
            transmission=transmission,
            reason=reason,
        )
