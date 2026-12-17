"""CWRU Bearing Data Center loader, frame slicer, and delayed-ACI SVG renderer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from scipy.io import loadmat

from edgepulse.models import TelemetryFrame

__all__ = [
    "CWRU_MANIFEST",
    "CWRUMetadata",
    "load_cwru_mat",
    "render_delayed_aci_svg",
    "waveform_to_frames",
]

_CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files"


@dataclass(frozen=True, slots=True)
class CWRUMetadata:
    """Metadata for a Case Western Reserve University (CWRU) bearing recording."""

    label: str
    is_healthy: bool
    load_hp: int
    url: str
    sample_rate_hz: float = 12000.0

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> tuple[str, ...]:
        return ("label", "is_healthy", "load_hp", "sample_rate_hz", "url")

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()


CWRU_MANIFEST: dict[str, CWRUMetadata] = {
    "97": CWRUMetadata(
        label="normal",
        is_healthy=True,
        load_hp=0,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/97.mat",
    ),
    "98": CWRUMetadata(
        label="normal",
        is_healthy=True,
        load_hp=1,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/98.mat",
    ),
    "99": CWRUMetadata(
        label="normal",
        is_healthy=True,
        load_hp=2,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/99.mat",
    ),
    "100": CWRUMetadata(
        label="normal",
        is_healthy=True,
        load_hp=3,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/100.mat",
    ),
    "105": CWRUMetadata(
        label="inner_race_007",
        is_healthy=False,
        load_hp=0,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/105.mat",
    ),
    "118": CWRUMetadata(
        label="ball_007",
        is_healthy=False,
        load_hp=0,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/118.mat",
    ),
    "130": CWRUMetadata(
        label="outer_race_007",
        is_healthy=False,
        load_hp=0,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/130.mat",
    ),
    "209": CWRUMetadata(
        label="inner_race_021",
        is_healthy=False,
        load_hp=0,
        sample_rate_hz=12000.0,
        url=f"{_CWRU_BASE_URL}/209.mat",
    ),
}


def load_cwru_mat(
    path: Path | str,
    *,
    default_sample_rate_hz: float = 12000.0,
) -> tuple[np.ndarray, float]:
    """Load the Drive-End accelerometer channel (`*_DE_time`) from a CWRU `.mat` file.

    Returns a contiguous 1D ``float64`` numpy array paired with ``sample_rate_hz``.
    """
    mat_path = Path(path)
    if not mat_path.is_file():
        raise FileNotFoundError(f"CWRU .mat file not found: {mat_path}")

    mat = loadmat(str(mat_path))
    data_keys = [k for k in mat if not k.startswith("__")]
    de_keys = sorted(k for k in data_keys if k.endswith("_DE_time"))
    if not de_keys:
        de_keys = sorted(k for k in data_keys if k.lower().endswith("_de_time"))
    if not de_keys:
        raise ValueError(
            f"No '*_DE_time' Drive-End accelerometer channel found in {mat_path}; "
            f"available keys: {sorted(data_keys)}"
        )

    signal = np.ascontiguousarray(mat[de_keys[0]], dtype=np.float64).reshape(-1)
    if signal.size == 0:
        raise ValueError(f"Drive-End channel '{de_keys[0]}' in {mat_path} is empty")
    if not np.all(np.isfinite(signal)):
        raise ValueError(
            f"Drive-End channel '{de_keys[0]}' in {mat_path} contains non-finite values"
        )

    meta = CWRU_MANIFEST.get(mat_path.stem)
    sample_rate_hz = meta.sample_rate_hz if meta is not None else float(default_sample_rate_hz)
    return signal, sample_rate_hz


def waveform_to_frames(
    signal: np.ndarray,
    *,
    sensor_id: str,
    sample_rate_hz: float = 12000.0,
    frame_samples: int = 256,
    start_ts_ns: int = 1_700_000_000_000_000_000,
    protocol: str = "edgepulse",
    start_seq_no: int = 0,
) -> list[TelemetryFrame]:
    """Slice a continuous 1D physical waveform into timestamped ``TelemetryFrame`` packets.

    Timestamps are anchored to ``start_ts_ns`` using exact sample offsets to avoid
    cumulative floating-point rounding drift across long recordings.
    """
    if frame_samples <= 0:
        raise ValueError(f"frame_samples must be positive, got {frame_samples}")
    if sample_rate_hz <= 0.0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    samples = np.asarray(signal, dtype=np.float64).reshape(-1)
    n_frames = samples.size // frame_samples
    if n_frames == 0:
        return []

    frames: list[TelemetryFrame] = []
    for idx in range(n_frames):
        offset = idx * frame_samples
        ts_ns = start_ts_ns + round((offset * 1_000_000_000) / sample_rate_hz)
        chunk = samples[offset : offset + frame_samples]
        frames.append(
            TelemetryFrame(
                sensor_id=sensor_id,
                seq_no=start_seq_no + idx,
                timestamp_ns=ts_ns,
                sample_rate_hz=float(sample_rate_hz),
                values=tuple(chunk.tolist()),
                protocol=protocol,
                corrupted=False,
            )
        )
    return frames


def _extract_metric(
    row: dict[str, Any],
    keys: tuple[str, ...],
    *,
    required: bool = True,
) -> tuple[str | None, float | None]:
    for key in keys:
        if key in row and row[key] is not None:
            return key, float(row[key])
    if required:
        raise KeyError(f"Result entry {row!r} missing required metric; expected one of {keys}")
    return None, None


def _to_percent(raw_key: str | None, value: float, *, rate_is_fraction: bool) -> float:
    if raw_key is not None and raw_key.endswith("_pct"):
        return value
    if rate_is_fraction and 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def render_delayed_aci_svg(
    results: list[dict[str, Any]],
    out_path: Path | str,
    *,
    title: str = "Delayed-Label ACI Under Load Shift & Bearing Faults",
    target_alpha: float | None = None,
) -> Path:
    """Render a zero-dependency dual-metric SVG for delayed-label ACI experiments.

    Plots False-Alarm Rate (%) on the left axis and Edge Bandwidth Saved (%) on the
    right axis as a function of label delay ``d`` (in windows).
    """
    if not results:
        raise ValueError("results must contain at least one experiment entry")

    parsed: list[dict[str, float | None]] = []
    for row in results:
        _, delay_val = _extract_metric(row, ("delay", "label_delay", "delay_windows", "d"))
        far_key, far_val = _extract_metric(
            row,
            (
                "false_alarm_rate",
                "far",
                "false_positive_rate",
                "fpr",
                "empirical_far",
                "false_alarm_pct",
            ),
        )
        bw_key, bw_val = _extract_metric(
            row,
            ("bandwidth_saved_pct", "edge_bandwidth_saved_pct", "bw_saved_pct", "bandwidth_saved"),
        )
        static_key, static_val = _extract_metric(
            row,
            ("static_far", "baseline_far", "static_false_alarm_rate", "static_far_pct"),
            required=False,
        )
        _, row_alpha = _extract_metric(row, ("target_alpha", "alpha"), required=False)

        assert delay_val is not None and far_val is not None and bw_val is not None
        parsed.append(
            {
                "delay": delay_val,
                "far_pct": _to_percent(far_key, far_val, rate_is_fraction=True),
                "bw_pct": _to_percent(bw_key, bw_val, rate_is_fraction=True),
                "static_far_pct": (
                    _to_percent(static_key, static_val, rate_is_fraction=True)
                    if static_val is not None
                    else None
                ),
                "alpha": row_alpha,
            }
        )

    parsed.sort(key=lambda item: float(item["delay"] or 0.0))

    if target_alpha is None:
        row_alphas = [item["alpha"] for item in parsed if item["alpha"] is not None]
        if row_alphas:
            target_alpha = float(row_alphas[0])
    target_alpha_pct = (
        target_alpha * 100.0
        if target_alpha is not None and 0.0 <= target_alpha <= 1.0
        else target_alpha
    )

    width = 880
    height = 470
    margin_left = 78
    margin_right = 84
    margin_top = 86
    margin_bottom = 86
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    n = len(parsed)
    far_values = [float(item["far_pct"] or 0.0) for item in parsed]
    bw_values = [float(item["bw_pct"] or 0.0) for item in parsed]
    static_values = [
        float(item["static_far_pct"]) for item in parsed if item["static_far_pct"] is not None
    ]

    far_candidates = list(far_values) + static_values
    if target_alpha_pct is not None:
        far_candidates.append(target_alpha_pct)
    raw_far_max = max(far_candidates) if far_candidates else 10.0
    far_max = max(10.0, float(np.ceil((raw_far_max * 1.2) / 5.0) * 5.0))
    far_max = min(100.0, far_max) if raw_far_max <= 100.0 else far_max

    bw_max = 100.0

    def x_for_index(idx: int) -> float:
        if n == 1:
            return margin_left + plot_w / 2.0
        pad = min(46.0, plot_w / (n * 2.2))
        usable = plot_w - 2.0 * pad
        return margin_left + pad + (idx / (n - 1)) * usable

    def y_for_far(pct: float) -> float:
        clamped = max(0.0, min(far_max, pct))
        return margin_top + plot_h * (1.0 - clamped / far_max)

    def y_for_bw(pct: float) -> float:
        clamped = max(0.0, min(bw_max, pct))
        return margin_top + plot_h * (1.0 - clamped / bw_max)

    bar_width = min(44.0, (plot_w / max(n, 1)) * 0.42)
    xs = [x_for_index(i) for i in range(n)]
    far_ys = [y_for_far(v) for v in far_values]
    bw_ys = [y_for_bw(v) for v in bw_values]

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">'
        ),
        f"  <title>{escape(title)}</title>",
        (
            "  <desc>Dual-metric evaluation chart showing False-Alarm Rate (%) and "
            "Edge Bandwidth Saved (%) versus label delay d under load shift and bearing faults.</desc>"
        ),
        "  <style>",
        "    .bg { fill: #ffffff; }",
        "    .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; }",
        '    .title { font: 700 18px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }',
        '    .subtitle { font: 400 12.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #475569; }',
        '    .axis-label { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
        "    .tick { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #475569; }",
        "    .value-label { font: 600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        '    .legend { font: 500 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #1e293b; }',
        "    .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "    .axis { stroke: #94a3b8; stroke-width: 1.25; }",
        "  </style>",
        f'  <rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="10" />',
        (
            f'  <rect class="card" x="{margin_left}" y="{margin_top}" '
            f'width="{plot_w}" height="{plot_h}" rx="4" />'
        ),
        f'  <text class="title" x="{margin_left}" y="34">{escape(title)}</text>',
        (
            f'  <text class="subtitle" x="{margin_left}" y="55">'
            "False-Alarm Rate (%) vs. Label Delay d (windows) &amp; Edge Bandwidth Saved (%)"
            "</text>"
        ),
    ]

    # Horizontal gridlines and dual Y-axis ticks (5 intervals).
    n_ticks = 5
    for step in range(n_ticks + 1):
        frac = step / n_ticks
        y = margin_top + plot_h * (1.0 - frac)
        far_tick = far_max * frac
        bw_tick = bw_max * frac
        if 0 < step < n_ticks:
            parts.append(
                f'  <line class="grid" x1="{margin_left}" y1="{y:.2f}" '
                f'x2="{margin_left + plot_w}" y2="{y:.2f}" />'
            )
        parts.append(
            f'  <text class="tick" x="{margin_left - 10}" y="{y + 4:.2f}" '
            f'text-anchor="end">{far_tick:.0f}%</text>'
        )
        parts.append(
            f'  <text class="tick" x="{margin_left + plot_w + 10}" y="{y + 4:.2f}" '
            f'text-anchor="start">{bw_tick:.0f}%</text>'
        )

    # Axes borders.
    bottom_y = margin_top + plot_h
    right_x = margin_left + plot_w
    parts.append(
        f'  <line class="axis" x1="{margin_left}" y1="{bottom_y}" x2="{right_x}" y2="{bottom_y}" />'
    )
    parts.append(
        f'  <line class="axis" x1="{margin_left}" y1="{margin_top}" '
        f'x2="{margin_left}" y2="{bottom_y}" />'
    )
    parts.append(
        f'  <line class="axis" x1="{right_x}" y1="{margin_top}" x2="{right_x}" y2="{bottom_y}" />'
    )

    # Bandwidth Saved (%) bars on right axis.
    for x, bw_pct, bw_y in zip(xs, bw_values, bw_ys, strict=True):
        bar_h = max(0.0, bottom_y - bw_y)
        parts.append(
            f'  <rect x="{x - bar_width / 2:.2f}" y="{bw_y:.2f}" '
            f'width="{bar_width:.2f}" height="{bar_h:.2f}" rx="3" '
            f'fill="#0d9488" fill-opacity="0.20" stroke="#0d9488" stroke-opacity="0.55" '
            f'stroke-width="1" />'
        )
        parts.append(
            f'  <text class="value-label" x="{x:.2f}" y="{max(margin_top + 13, bw_y - 6):.2f}" '
            f'text-anchor="middle" fill="#0f766e">{bw_pct:.1f}%</text>'
        )

    # Optional target alpha reference line on left axis.
    if target_alpha_pct is not None:
        alpha_y = y_for_far(target_alpha_pct)
        parts.append(
            f'  <line x1="{margin_left}" y1="{alpha_y:.2f}" x2="{right_x}" y2="{alpha_y:.2f}" '
            'stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4" />'
        )
        parts.append(
            f'  <text class="tick" x="{right_x - 6}" y="{alpha_y - 5:.2f}" '
            f'text-anchor="end">Target &#x3B1; = {target_alpha_pct:.1f}%</text>'
        )

    # Optional static-threshold baseline FAR polyline.
    static_pts = [
        (xs[i], y_for_far(float(item["static_far_pct"])))
        for i, item in enumerate(parsed)
        if item["static_far_pct"] is not None
    ]
    if len(static_pts) >= 2:
        pts_attr = " ".join(f"{px:.2f},{py:.2f}" for px, py in static_pts)
        parts.append(
            f'  <polyline fill="none" stroke="#94a3b8" stroke-width="2" '
            f'stroke-dasharray="4,4" points="{pts_attr}" />'
        )
    for px, py in static_pts:
        parts.append(
            f'  <circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="#ffffff" '
            'stroke="#64748b" stroke-width="1.5" />'
        )

    # Edge Bandwidth Saved (%) trend line.
    if n >= 2:
        bw_pts_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, bw_ys, strict=True))
        parts.append(
            f'  <polyline fill="none" stroke="#0d9488" stroke-width="2" '
            f'stroke-dasharray="5,3" points="{bw_pts_attr}" />'
        )
    for x, bw_y in zip(xs, bw_ys, strict=True):
        parts.append(
            f'  <rect x="{x - 3.5:.2f}" y="{bw_y - 3.5:.2f}" width="7" height="7" '
            'fill="#0d9488" stroke="#ffffff" stroke-width="1.2" />'
        )

    # False-Alarm Rate (%) primary polyline & circular markers.
    if n >= 2:
        far_pts_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, far_ys, strict=True))
        parts.append(
            f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.75" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{far_pts_attr}" />'
        )
    for x, far_pct, far_y in zip(xs, far_values, far_ys, strict=True):
        parts.append(
            f'  <circle cx="{x:.2f}" cy="{far_y:.2f}" r="5" fill="#dc2626" '
            'stroke="#ffffff" stroke-width="1.8" />'
        )
        label_y = far_y - 10 if far_y - 12 > margin_top + 10 else far_y + 18
        parts.append(
            f'  <text class="value-label" x="{x:.2f}" y="{label_y:.2f}" '
            f'text-anchor="middle" fill="#b91c1c">{far_pct:.1f}%</text>'
        )

    # X-axis tick labels.
    for x, item in zip(xs, parsed, strict=True):
        delay = float(item["delay"] or 0.0)
        delay_lbl = f"{int(delay)}" if delay.is_integer() else f"{delay:.1f}"
        parts.append(
            f'  <line class="axis" x1="{x:.2f}" y1="{bottom_y}" x2="{x:.2f}" y2="{bottom_y + 5}" />'
        )
        parts.append(
            f'  <text class="tick" x="{x:.2f}" y="{bottom_y + 20}" '
            f'text-anchor="middle">d={delay_lbl}</text>'
        )

    # Axis titles.
    parts.append(
        f'  <text class="axis-label" x="{margin_left + plot_w / 2:.2f}" y="{bottom_y + 44}" '
        'text-anchor="middle" fill="#334155">Label Delay d (windows)</text>'
    )
    mid_y = margin_top + plot_h / 2.0
    parts.append(
        f'  <text class="axis-label" transform="rotate(-90 24 {mid_y:.2f})" '
        f'x="24" y="{mid_y:.2f}" text-anchor="middle" fill="#b91c1c">'
        "False-Alarm Rate (%)</text>"
    )
    parts.append(
        f'  <text class="axis-label" transform="rotate(90 {width - 22} {mid_y:.2f})" '
        f'x="{width - 22}" y="{mid_y:.2f}" text-anchor="middle" fill="#0f766e">'
        "Edge Bandwidth Saved (%)</text>"
    )

    # Legend bar at bottom.
    legend_y = height - 22
    legend_x = margin_left
    parts.extend(
        [
            (
                f'  <line x1="{legend_x}" y1="{legend_y - 4}" x2="{legend_x + 22}" '
                f'y2="{legend_y - 4}" stroke="#dc2626" stroke-width="2.75" />'
            ),
            (
                f'  <circle cx="{legend_x + 11}" cy="{legend_y - 4}" r="4" '
                'fill="#dc2626" stroke="#ffffff" stroke-width="1.2" />'
            ),
            (
                f'  <text class="legend" x="{legend_x + 30}" y="{legend_y}">'
                "False-Alarm Rate (%)</text>"
            ),
            (
                f'  <rect x="{legend_x + 185}" y="{legend_y - 10}" width="18" height="11" '
                'rx="2" fill="#0d9488" fill-opacity="0.25" stroke="#0d9488" stroke-width="1.2" />'
            ),
            (
                f'  <text class="legend" x="{legend_x + 211}" y="{legend_y}">'
                "Edge Bandwidth Saved (%)</text>"
            ),
        ]
    )
    cursor_x = legend_x + 392
    if target_alpha_pct is not None:
        parts.extend(
            [
                (
                    f'  <line x1="{cursor_x}" y1="{legend_y - 4}" x2="{cursor_x + 22}" '
                    f'y2="{legend_y - 4}" stroke="#64748b" stroke-width="1.5" '
                    'stroke-dasharray="6,4" />'
                ),
                (
                    f'  <text class="legend" x="{cursor_x + 30}" y="{legend_y}">'
                    f"Target &#x3B1; ({target_alpha_pct:.1f}%)</text>"
                ),
            ]
        )
        cursor_x += 156
    if static_pts:
        parts.extend(
            [
                (
                    f'  <line x1="{cursor_x}" y1="{legend_y - 4}" x2="{cursor_x + 22}" '
                    f'y2="{legend_y - 4}" stroke="#94a3b8" stroke-width="2" '
                    'stroke-dasharray="4,4" />'
                ),
                (
                    f'  <text class="legend" x="{cursor_x + 30}" y="{legend_y}">'
                    "Static Baseline FAR (%)</text>"
                ),
            ]
        )

    parts.append("</svg>")

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return target_path
