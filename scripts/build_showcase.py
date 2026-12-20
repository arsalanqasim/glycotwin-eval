"""Build the static, self-contained GitHub Pages showcase at docs/index.html.

Design direction:
- Product: GlycoTwin Eval - public clinical ML evaluation dossier and harness.
- Character: Clinical, exacting, unhurried, skeptical.
- World: Clinical trial protocol binder and CGM calibration ledger.
- Moments: Asymmetric hero with hairline ledger; calibrated inline SVG charts
  paired with narrower structured detail ledgers across four benchmark tracks.
- Signature: Quiet monospace experiment IDs (EXP-001..EXP-047) and hairline
  calibration reference ticks across every chart.

Pure Python standard library. Reads data/verified_results.json and optionally
embeds data/synthetic_demo_output.json. Zero external CDNs.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "data" / "verified_results.json"
DEMO_PATH = ROOT / "data" / "synthetic_demo_output.json"
OUTPUT_PATH = ROOT / "docs" / "index.html"


def esc(value: Any) -> str:
    """HTML-escape any value safely."""
    return html.escape(str(value), quote=True)


def fmt_ci(ci: list[float] | None, decimals: int = 2) -> str:
    """Format a 95% confidence interval string."""
    if not ci or len(ci) != 2:
        return "Not reported"
    return f"[{ci[0]:.{decimals}f}, {ci[1]:.{decimals}f}]"


def fmt_signed(val: float, decimals: int = 2, unit: str = "") -> str:
    """Format a signed delta with a true minus sign."""
    sign = "+" if val > 0 else ("\u2212" if val < 0 else "")
    return f"{sign}{abs(val):.{decimals}f}{unit}"


def status_tag_class(tag: str) -> str:
    """Map model/status tags to restrained flat CSS classes."""
    lower = tag.lower()
    if any(k in lower for k in ("champion", "shipped", "lab best")):
        return "tag-accent"
    if any(k in lower for k in ("refuted", "rejected", "clinical")):
        return "tag-bad"
    if any(k in lower for k in ("latency", "gate", "constraint", "closed", "pipeline")):
        return "tag-warn"
    return "tag-muted"


def render_boundary_svg() -> str:
    """Render an ink-on-paper inline SVG showing FYP vs Offline Lab boundaries."""
    return """
<svg viewBox="0 0 960 328" class="svg-diagram" role="img" aria-labelledby="arch-title arch-desc">
  <title id="arch-title">GlycoTwin boundary between Deployed FYP App and Offline Research Lab</title>
  <desc id="arch-desc">Left panel shows the two-person Deployed FYP App on Azure; right panel shows the 47-experiment Offline Research Lab solely owned by Arsalan Qasim, separated by an evidence and latency gate.</desc>

  <!-- Left panel: Deployed FYP App -->
  <rect x="12" y="12" width="432" height="256" rx="8" fill="#ffffff" stroke="#d5dae1" stroke-width="1.25"/>
  <line x1="12" y1="54" x2="444" y2="54" stroke="#e5e9ee" stroke-width="1"/>
  <text x="28" y="38" font-family="Georgia, serif" font-size="15" font-weight="500" fill="#111827">Deployed FYP app</text>
  <text x="428" y="38" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="#6b7280">2-person capstone</text>

  <!-- FYP internal components -->
  <rect x="28" y="70" width="192" height="52" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="40" y="92" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="500" fill="#111827">FastAPI backend</text>
  <text x="40" y="109" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#4b5563">Meal logging and sessions</text>

  <rect x="236" y="70" width="192" height="52" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="248" y="92" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="500" fill="#111827">LightGBM forecast path</text>
  <text x="248" y="109" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#4b5563">Optional inference endpoint</text>

  <line x1="220" y1="96" x2="236" y2="96" stroke="#6b7280" stroke-width="1.25"/>
  <polyline points="231,92 236,96 231,100" fill="none" stroke="#6b7280" stroke-width="1.25"/>

  <rect x="28" y="138" width="400" height="54" rx="6" fill="#f0f7f6" stroke="#0f766e" stroke-opacity="0.35" stroke-width="1"/>
  <text x="40" y="160" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="500" fill="#0d5c56">Hybrid EN / UR / RU RAG coach</text>
  <text x="40" y="177" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#355e5a">MiniLM + BM25 + TF-IDF with pre/post-generation safety checks</text>

  <line x1="124" y1="122" x2="124" y2="138" stroke="#6b7280" stroke-width="1.25"/>
  <polyline points="120,133 124,138 128,133" fill="none" stroke="#6b7280" stroke-width="1.25"/>

  <rect x="28" y="208" width="124" height="44" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="90" y="227" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">PostgreSQL</text>
  <text x="90" y="242" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#6b7280">Relational store</text>

  <rect x="166" y="208" width="124" height="44" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="228" y="227" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Redis</text>
  <text x="228" y="242" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#6b7280">Cache and state</text>

  <rect x="304" y="208" width="124" height="44" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="366" y="227" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Docker / Azure</text>
  <text x="366" y="242" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#6b7280">Hosted capstone</text>

  <!-- Center evidence gate -->
  <line x1="480" y1="18" x2="480" y2="262" stroke="#c5ccd6" stroke-width="1.25" stroke-dasharray="4 4"/>
  <rect x="449" y="114" width="62" height="44" rx="5" fill="#f7f8fa" stroke="#b9c1cc" stroke-width="1"/>
  <text x="480" y="133" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" font-weight="500" fill="#111827">Gate</text>
  <text x="480" y="147" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="9" fill="#4b5563">Offline</text>
  <text x="480" y="102" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="9.5" fill="#6b7280">Not shipped</text>

  <!-- Right panel: Offline Research Lab -->
  <rect x="516" y="12" width="432" height="256" rx="8" fill="#ffffff" stroke="#0f766e" stroke-opacity="0.45" stroke-width="1.25"/>
  <line x1="516" y1="54" x2="948" y2="54" stroke="#dce8e6" stroke-width="1"/>
  <text x="532" y="38" font-family="Georgia, serif" font-size="15" font-weight="500" fill="#111827">Offline research lab</text>
  <text x="932" y="38" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" fill="#0f766e">47 studies · Arsalan</text>

  <rect x="532" y="70" width="192" height="62" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="544" y="90" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Track A · Meal forecasting</text>
  <text x="544" y="106" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#4b5563">CGMacros and Shanghai LOPO</text>
  <text x="544" y="121" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#0f766e">10 TSFM families benchmarked</text>

  <rect x="740" y="70" width="192" height="62" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="752" y="90" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Track A · AI-READI scale</text>
  <text x="752" y="106" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#4b5563">3,925 subjects · 708k anchors</text>
  <text x="752" y="121" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#b91c1c">Conformal audit (EXP-047)</text>

  <rect x="532" y="146" width="192" height="62" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="544" y="166" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Track C · RAG reranking</text>
  <text x="544" y="182" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#4b5563">180 Qs (EN/UR/RU) · 105 docs</text>
  <text x="544" y="197" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#a16207">~19s/query CPU holdback</text>

  <rect x="740" y="146" width="192" height="62" rx="6" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="752" y="166" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="500" fill="#111827">Track B · Dish vision</text>
  <text x="752" y="182" font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#4b5563">SMF Pool T · 1,466 images</text>
  <text x="752" y="197" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#b91c1c">License-locked · claim refuted</text>

  <rect x="532" y="219" width="400" height="33" rx="5" fill="#f7f8fa" stroke="#e2e6ec" stroke-width="1"/>
  <text x="732" y="240" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#4b5563">Failure log: 16 RAG regressions · 60-min gap cliff · depth MAPE 59–74% · T2D undercoverage</text>

  <!-- Bottom ownership strip -->
  <rect x="12" y="280" width="936" height="36" rx="6" fill="#ffffff" stroke="#e2e6ec" stroke-width="1"/>
  <text x="28" y="302" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" fill="#4b5563">
    <tspan font-weight="500" fill="#111827">Arsalan Qasim ownership:</tspan>
    <tspan dx="6">Backend services &amp; Azure deployment · ML forecasting pipelines · Multilingual retrieval &amp; safety eval · 47 offline research questions</tspan>
  </text>
</svg>
""".strip()


def render_forest_plot_svg(cohort: dict[str, Any]) -> str:
    """Render a calibrated inline SVG dot-and-whisker forest plot for LOPO Rise MAE."""
    models = cohort["models"]
    champ_mae = min(m["rise_mae"] for m in models)
    all_vals = [m["rise_mae"] for m in models]
    for m in models:
        if m.get("ci95"):
            all_vals.extend(m["ci95"])

    x_min = max(20.0, (min(all_vals) // 5) * 5)
    x_max = ((max(all_vals) + 4.9) // 5) * 5
    if x_max <= x_min + 10:
        x_max = x_min + 15

    pad_left = 224
    plot_w = 310
    pad_right = 146
    width = pad_left + plot_w + pad_right
    row_h = 34
    pad_top = 34
    pad_bottom = 38
    height = pad_top + len(models) * row_h + pad_bottom

    def sx(val: float) -> float:
        return pad_left + ((val - x_min) / (x_max - x_min)) * plot_w

    # Calibration ticks
    tick_step = 10 if (x_max - x_min) > 30 else 5
    ticks: list[float] = []
    cur = x_min
    while cur <= x_max + 0.001:
        ticks.append(cur)
        cur += tick_step

    grid_lines: list[str] = []
    for t in ticks:
        tx = sx(t)
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_top - 6}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="#eceff3" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{height - pad_bottom + 4}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 9}" stroke="#9ca3af" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{tx:.1f}" y="{height - pad_bottom + 22}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="10" fill="#6b7280">{int(t)}</text>'
        )

    champ_x = sx(champ_mae)
    rows_svg: list[str] = []
    for idx, m in enumerate(models):
        cy = pad_top + idx * row_h + row_h / 2
        tag = m["tag"]
        dot_color = "#0f766e" if tag == "Champion" else (
            "#374151" if tag == "TSFM Best" else "#6b7280"
        )
        dot_r = 5.0 if tag in ("Champion", "TSFM Best") else 3.8
        row_bg = (
            f'<rect x="6" y="{cy - 15:.1f}" width="{width - 12}" height="30" rx="4" '
            f'fill="#f3f8f7"/>'
            if tag == "Champion"
            else ""
        )
        # Alternating hairline divider
        divider = (
            f'<line x1="10" y1="{cy + row_h / 2:.1f}" x2="{width - 10}" '
            f'y2="{cy + row_h / 2:.1f}" stroke="#f1f3f5" stroke-width="1"/>'
            if idx < len(models) - 1
            else ""
        )
        name_fill = "#111827" if tag in ("Champion", "TSFM Best") else "#374151"
        name_weight = "500" if tag in ("Champion", "TSFM Best") else "400"

        whisker = ""
        if m.get("ci95"):
            lo, hi = m["ci95"]
            xl, xh = sx(lo), sx(hi)
            whisker = (
                f'<line x1="{xl:.1f}" y1="{cy:.1f}" x2="{xh:.1f}" y2="{cy:.1f}" '
                f'stroke="{dot_color}" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>'
                f'<line x1="{xl:.1f}" y1="{cy - 4:.1f}" x2="{xl:.1f}" y2="{cy + 4:.1f}" '
                f'stroke="{dot_color}" stroke-width="1.2" opacity="0.7"/>'
                f'<line x1="{xh:.1f}" y1="{cy - 4:.1f}" x2="{xh:.1f}" y2="{cy + 4:.1f}" '
                f'stroke="{dot_color}" stroke-width="1.2" opacity="0.7"/>'
            )

        mx = sx(m["rise_mae"])
        ci_txt = f' [{m["ci95"][0]:.1f}, {m["ci95"][1]:.1f}]' if m.get("ci95") else ""
        label = esc(m["name"])
        rows_svg.append(f"""
  {row_bg}
  <text x="14" y="{cy + 4:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="{name_weight}" fill="{name_fill}">{label}</text>
  {whisker}
  <circle cx="{mx:.1f}" cy="{cy:.1f}" r="{dot_r}" fill="{dot_color}" stroke="#ffffff" stroke-width="1.5"/>
  <text x="{pad_left + plot_w + 18}" y="{cy + 4:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="{name_weight}" fill="{name_fill}">{m["rise_mae"]:.2f}<tspan fill="#6b7280" font-size="9.5">{esc(ci_txt)}</tspan></text>
  {divider}""")

    return f"""
<svg viewBox="0 0 {width} {height}" class="svg-chart" role="img" aria-label="{esc(cohort['name'])} LOPO meal-rise MAE forest plot">
  <text x="14" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Model</text>
  <text x="{pad_left}" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Rise MAE (mg/dL, lower is better)</text>
  <text x="{pad_left + plot_w + 18}" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">MAE &amp; 95% CI</text>
  <line x1="10" y1="{pad_top - 6}" x2="{width - 10}" y2="{pad_top - 6}" stroke="#d5dae1" stroke-width="1"/>
  {"".join(grid_lines)}
  <line x1="{champ_x:.1f}" y1="{pad_top - 6}" x2="{champ_x:.1f}" y2="{height - pad_bottom + 4}" stroke="#0f766e" stroke-width="1.15" stroke-dasharray="3 3"/>
  <text x="{champ_x:.1f}" y="{height - pad_bottom + 34}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#0f766e">Champion {champ_mae:.2f}</text>
  {"".join(rows_svg)}
  <line x1="{pad_left}" y1="{height - pad_bottom + 4}" x2="{pad_left + plot_w}" y2="{height - pad_bottom + 4}" stroke="#9ca3af" stroke-width="1"/>
</svg>
""".strip()


def render_conformal_dumbbell_svg(disparities: list[dict[str, Any]]) -> str:
    """Render a calibrated conformal coverage dumbbell plot (65% to 100%)."""
    x_min, x_max = 65.0, 100.0
    pad_left = 132
    plot_w = 340
    pad_right = 128
    width = pad_left + plot_w + pad_right
    row_h = 62
    pad_top = 40
    pad_bottom = 42
    height = pad_top + len(disparities) * row_h + pad_bottom

    def sx(val: float) -> float:
        return pad_left + ((val - x_min) / (x_max - x_min)) * plot_w

    grid_lines: list[str] = []
    for t in (65, 70, 75, 80, 85, 90, 95, 100):
        tx = sx(float(t))
        is_target = t in (80, 90)
        stroke = "#cbd5e1" if is_target else "#eceff3"
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_top - 8}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="{stroke}" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{height - pad_bottom + 4}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 9}" stroke="#9ca3af" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{tx:.1f}" y="{height - pad_bottom + 22}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="10" fill="#6b7280">{t}%</text>'
        )

    rows_svg: list[str] = []
    for idx, d in enumerate(disparities):
        cy = pad_top + idx * row_h + row_h / 2
        target = d["target_pct"]
        t2d = d["t2d_pct"]
        healthy = d["healthy_pct"]
        tx = sx(float(target))
        x_t2d = sx(t2d)
        x_hlt = sx(healthy)
        band_lo = sx(target - 5.0)
        band_hi = sx(target + 5.0)

        rows_svg.append(f"""
  <rect x="{band_lo:.1f}" y="{cy - 18:.1f}" width="{band_hi - band_lo:.1f}" height="36" fill="#111827" fill-opacity="0.035"/>
  <line x1="{tx:.1f}" y1="{cy - 20:.1f}" x2="{tx:.1f}" y2="{cy + 20:.1f}" stroke="#111827" stroke-width="1.25" stroke-dasharray="3 2"/>
  <text x="14" y="{cy - 2:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="500" fill="#111827">{esc(d["horizon"])}</text>
  <text x="14" y="{cy + 13:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" fill="#6b7280">Target {target}% (±5 band)</text>
  <line x1="{x_t2d:.1f}" y1="{cy:.1f}" x2="{x_hlt:.1f}" y2="{cy:.1f}" stroke="#9ca3af" stroke-width="2"/>
  <circle cx="{x_t2d:.1f}" cy="{cy:.1f}" r="5.5" fill="#b91c1c" stroke="#ffffff" stroke-width="1.5"/>
  <circle cx="{x_hlt:.1f}" cy="{cy:.1f}" r="5.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>
  <text x="{x_t2d:.1f}" y="{cy - 10:.1f}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" font-weight="500" fill="#b91c1c">{t2d:.1f}%</text>
  <text x="{x_hlt:.1f}" y="{cy - 10:.1f}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" font-weight="500" fill="#0f766e">{healthy:.1f}%</text>
  <text x="{pad_left + plot_w + 18}" y="{cy - 2:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="500" fill="#b91c1c">Gap {d["gap_pts"]:.1f} pts</text>
  <text x="{pad_left + plot_w + 18}" y="{cy + 13:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" fill="#6b7280">Width {d["width_mgdl"]:.1f} mg/dL</text>""")

    return f"""
<svg viewBox="0 0 {width} {height}" class="svg-chart" role="img" aria-label="EXP-047 split-conformal coverage disparity between T2D and healthy cohorts">
  <circle cx="{pad_left}" cy="16" r="4.5" fill="#b91c1c"/>
  <text x="{pad_left + 10}" y="20" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="#374151">T2D cohort</text>
  <circle cx="{pad_left + 92}" cy="16" r="4.5" fill="#0f766e"/>
  <text x="{pad_left + 102}" y="20" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="#374151">Healthy cohort</text>
  <line x1="{pad_left + 204}" y1="16" x2="{pad_left + 220}" y2="16" stroke="#111827" stroke-width="1.25" stroke-dasharray="3 2"/>
  <text x="{pad_left + 226}" y="20" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="#374151">Nominal target</text>
  <line x1="10" y1="{pad_top - 8}" x2="{width - 10}" y2="{pad_top - 8}" stroke="#d5dae1" stroke-width="1"/>
  {"".join(grid_lines)}
  {"".join(rows_svg)}
  <line x1="{pad_left}" y1="{height - pad_bottom + 4}" x2="{pad_left + plot_w}" y2="{height - pad_bottom + 4}" stroke="#9ca3af" stroke-width="1"/>
  <text x="{pad_left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Empirical coverage (%)</text>
</svg>
""".strip()


def render_rag_recall_svg(models: list[dict[str, Any]]) -> str:
    """Render calibrated horizontal recall comparison with shipped baseline hairline."""
    x_min, x_max = 40.0, 68.0
    baseline = 54.62
    pad_left = 236
    plot_w = 264
    pad_right = 88
    width = pad_left + plot_w + pad_right
    row_h = 34
    pad_top = 34
    pad_bottom = 42
    height = pad_top + len(models) * row_h + pad_bottom

    def sx(val: float) -> float:
        return pad_left + ((val - x_min) / (x_max - x_min)) * plot_w

    grid_lines: list[str] = []
    for t in (40, 45, 50, 55, 60, 65):
        tx = sx(float(t))
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_top - 6}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="#eceff3" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{tx:.1f}" y="{height - pad_bottom + 20}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="10" fill="#6b7280">{t}%</text>'
        )

    base_x = sx(baseline)
    rows_svg: list[str] = []
    for idx, m in enumerate(models):
        cy = pad_top + idx * row_h + row_h / 2
        status = m["status"]
        color = (
            "#0f766e"
            if "lab-only" in status.lower()
            else ("#111827" if status == "Shipped" else ("#b91c1c" if status == "Rejected" else "#9ca3af"))
        )
        bx0 = sx(x_min)
        bx1 = sx(m["pooled_r5"])
        short_name = (
            m["name"]
            .replace("Nemotron-3.5-Rerank-1B", "Nemotron 1B")
            .replace("Shipped hybrid (MiniLM + BM25 + TF-IDF)", "Shipped hybrid baseline")
            .replace("Qwen3-0.6B untrained (top-20)", "Qwen3-0.6B untrained (top-20)")
            .replace("Mavkif mT5 reranker (top-20)", "Mavkif mT5 (top-20)")
        )
        rows_svg.append(f"""
  <text x="12" y="{cy + 4:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="{"500" if idx in (0, 2) else "400"}" fill="#111827">{esc(short_name)}</text>
  <rect x="{bx0:.1f}" y="{cy - 6:.1f}" width="{max(2.0, bx1 - bx0):.1f}" height="12" rx="2" fill="{color}" opacity="{"0.92" if idx in (0, 2) else "0.78"}"/>
  <text x="{pad_left + plot_w + 14}" y="{cy + 4:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="500" fill="#111827">{m["pooled_r5"]:.2f}%</text>""")

    return f"""
<svg viewBox="0 0 {width} {height}" class="svg-chart" role="img" aria-label="EXP-040 multilingual pooled Recall@5 comparison">
  <text x="12" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Retriever / reranker</text>
  <text x="{pad_left}" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Pooled Recall@5 (180 questions)</text>
  <text x="{pad_left + plot_w + 14}" y="18" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Score</text>
  <line x1="10" y1="{pad_top - 6}" x2="{width - 10}" y2="{pad_top - 6}" stroke="#d5dae1" stroke-width="1"/>
  {"".join(grid_lines)}
  {"".join(rows_svg)}
  <line x1="{base_x:.1f}" y1="{pad_top - 6}" x2="{base_x:.1f}" y2="{height - pad_bottom + 4}" stroke="#111827" stroke-width="1.15" stroke-dasharray="3 3"/>
  <text x="{base_x:.1f}" y="{height - 6}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#374151">Shipped 54.62%</text>
  <line x1="{pad_left}" y1="{height - pad_bottom + 4}" x2="{pad_left + plot_w}" y2="{height - pad_bottom + 4}" stroke="#9ca3af" stroke-width="1"/>
</svg>
""".strip()


def render_vision_svg(pool_t: dict[str, Any], c15: dict[str, Any]) -> str:
    """Render grouped Top-1 / Top-5 SVG chart including the refuted 87.5% claim line."""
    pad_left = 196
    plot_w = 276
    pad_right = 104
    width = pad_left + plot_w + pad_right
    claimed = c15["glycocare_claim_refuted"]["claimed_accuracy_pct"]

    rows: list[tuple[str, float, float, str, str]] = []
    for m in pool_t["models"]:
        rows.append((m["name"], m["top1"], m["top5"], m["tag"], "pool_t"))
    sep_idx = len(rows)
    for m in c15["models"]:
        rows.append((m["name"], m["top1"], m["top5"], m["tag"], "c15"))

    row_h = 34
    group_gap = 26
    pad_top = 48
    pad_bottom = 36
    height = pad_top + len(rows) * row_h + group_gap + pad_bottom

    def sx(val: float) -> float:
        return pad_left + (val / 100.0) * plot_w

    grid_lines: list[str] = []
    for t in (0, 25, 50, 75, 100):
        tx = sx(float(t))
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_top - 10}" x2="{tx:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="#eceff3" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{tx:.1f}" y="{height - pad_bottom + 20}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="10" fill="#6b7280">{t}%</text>'
        )

    items_svg: list[str] = []
    items_svg.append(
        f'<text x="12" y="{pad_top - 16}" font-family="system-ui, -apple-system, sans-serif" '
        f'font-size="10.5" font-weight="500" fill="#4b5563">Pool T · 1,466 images · 54 classes</text>'
    )
    for idx, (name, top1, top5, tag, grp) in enumerate(rows):
        offset = group_gap if idx >= sep_idx else 0
        cy = pad_top + idx * row_h + offset + row_h / 2
        if idx == sep_idx:
            items_svg.append(
                f'<line x1="10" y1="{cy - 28:.1f}" x2="{width - 10}" y2="{cy - 28:.1f}" '
                f'stroke="#d5dae1" stroke-width="1"/>'
            )
            items_svg.append(
                f'<text x="12" y="{cy - 14:.1f}" font-family="system-ui, -apple-system, sans-serif" '
                f'font-size="10.5" font-weight="500" fill="#4b5563">Common 15-class · n=414 (vs GlycoCare+ claim)</text>'
            )
        t1_color = "#0f766e" if tag == "Lab Best" else ("#b91c1c" if "Refuted" in tag else "#4b5563")
        t5_color = "#a7d3ce" if tag == "Lab Best" else ("#e9bcbc" if "Refuted" in tag else "#cbd5e1")
        short = (
            name.replace("Trained linear head on frozen CLIP", "CLIP frozen + linear head")
            .replace("Trained CLIP linear head", "CLIP frozen + linear head")
            .replace("GlycoCare+ (open-weights)", "GlycoCare+ (open-weights)")
        )
        items_svg.append(f"""
  <text x="12" y="{cy + 4:.1f}" font-family="system-ui, -apple-system, sans-serif" font-size="11.2" font-weight="{"500" if tag in ("Lab Best", "Claim Refuted") else "400"}" fill="#111827">{esc(short)}</text>
  <rect x="{pad_left}" y="{cy - 8:.1f}" width="{sx(top5) - pad_left:.1f}" height="6.5" rx="2" fill="{t5_color}"/>
  <rect x="{pad_left}" y="{cy + 0.5:.1f}" width="{sx(top1) - pad_left:.1f}" height="6.5" rx="2" fill="{t1_color}"/>
  <text x="{pad_left + plot_w + 12}" y="{cy + 4:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.2" fill="#111827">{top1:.1f}% <tspan fill="#6b7280">/ {top5:.1f}%</tspan></text>""")

    claim_y0 = pad_top + sep_idx * row_h + group_gap - 6
    claim_y1 = height - pad_bottom + 4
    claim_x = sx(claimed)
    items_svg.append(
        f'<line x1="{claim_x:.1f}" y1="{claim_y0:.1f}" x2="{claim_x:.1f}" y2="{claim_y1:.1f}" '
        f'stroke="#b91c1c" stroke-width="1.15" stroke-dasharray="3 2"/>'
    )
    items_svg.append(
        f'<text x="{claim_x:.1f}" y="{claim_y0 - 4:.1f}" text-anchor="middle" '
        f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.2" fill="#b91c1c">Claimed {claimed:.1f}%</text>'
    )

    return f"""
<svg viewBox="0 0 {width} {height}" class="svg-chart" role="img" aria-label="Pakistani dish vision Top-1 and Top-5 accuracy benchmark">
  <rect x="{pad_left}" y="12" width="12" height="6.5" rx="1.5" fill="#0f766e"/>
  <text x="{pad_left + 17}" y="19" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#374151">Top-1</text>
  <rect x="{pad_left + 64}" y="12" width="12" height="6.5" rx="1.5" fill="#a7d3ce"/>
  <text x="{pad_left + 81}" y="19" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#374151">Top-5</text>
  <text x="{pad_left + plot_w + 12}" y="19" font-family="system-ui, -apple-system, sans-serif" font-size="10.5" fill="#6b7280">Top-1 / Top-5</text>
  {"".join(grid_lines)}
  {"".join(items_svg)}
  <line x1="{pad_left}" y1="{height - pad_bottom + 4}" x2="{pad_left + plot_w}" y2="{height - pad_bottom + 4}" stroke="#9ca3af" stroke-width="1"/>
</svg>
""".strip()


def render_track_a_panel(data: dict[str, Any]) -> str:
    """Render Tab 1: Meal-Response Forecasting with cohort switcher and forest plot."""
    ta = data["track_a_meal_forecasting"]
    tsfm = ta["tsfm_conclusion"]
    cohorts = ta["cohorts"]
    exp_tags = " ".join(f'<span class="exp-tag">{esc(e)}</span>' for e in ta["experiments"])

    switcher_buttons = []
    cohort_views = []
    for idx, cohort in enumerate(cohorts):
        active = idx == 0
        cid = cohort["id"]
        switcher_buttons.append(
            f'<button type="button" class="seg-btn" role="tab" '
            f'data-cohort="{esc(cid)}" aria-selected="{"true" if active else "false"}" '
            f'tabindex="{"0" if active else "-1"}">'
            f'{esc(cohort["name"])} · {cohort["participants"]} subjects</button>'
        )
        champ = next((m for m in cohort["models"] if m["tag"] == "Champion"), cohort["models"][0])
        tsfm_best = next((m for m in cohort["models"] if m["tag"] == "TSFM Best"), None)
        paired_line = ""
        if tsfm_best and tsfm_best.get("paired_vs_p1"):
            pv = tsfm_best["paired_vs_p1"]
            paired_line = (
                f'<div class="ledger-row">'
                f'<span class="ledger-key">Chronos-2 FT+carb vs P1</span>'
                f'<span class="ledger-val mono">{fmt_signed(pv["delta"], 2)} mg/dL</span>'
                f'<span class="ledger-note">95% CI {fmt_ci(pv["ci95"], 2)} · {esc(pv["verdict"])}</span>'
                f'</div>'
            )
        sec_lines = []
        if champ.get("iauc120") is not None:
            sec_lines.append(
                f'<div class="ledger-row">'
                f'<span class="ledger-key">Champion iAUC120 error</span>'
                f'<span class="ledger-val mono">{champ["iauc120"]:.1f}</span>'
                f'<span class="ledger-note">95% CI {fmt_ci(champ.get("iauc120_ci95"), 1)}</span>'
                f'</div>'
            )
        if champ.get("peak_time_min") is not None:
            sec_lines.append(
                f'<div class="ledger-row">'
                f'<span class="ledger-key">Champion peak-time error</span>'
                f'<span class="ledger-val mono">{champ["peak_time_min"]:.1f} min</span>'
                f'<span class="ledger-note">95% CI {fmt_ci(champ.get("peak_time_ci95"), 1)}</span>'
                f'</div>'
            )

        cohort_views.append(f"""
        <div class="cohort-view{" active" if active else ""}" data-cohort-panel="{esc(cid)}">
          <div class="panel-meta-line">
            {cohort["participants"]} participants · {cohort["meal_windows"]:,} meal windows · {esc(cohort["carb_type"])} · {esc(cohort["cadence"])} · {esc(cohort["protocol"])}
          </div>
          <div class="chart-frame">
            {render_forest_plot_svg(cohort)}
          </div>
          <div class="inline-stats-row">
            <div class="ledger-row">
              <span class="ledger-key">Champion (P1)</span>
              <span class="ledger-val mono">{champ["rise_mae"]:.2f} mg/dL</span>
              <span class="ledger-note">95% CI {fmt_ci(champ.get("ci95"), 2)}</span>
            </div>
            {paired_line}
            {"".join(sec_lines)}
          </div>
        </div>""")

    return f"""
    <div class="tab-lead">
      <div>
        <h3>{esc(ta["title"])}</h3>
        <p>{esc(ta["metric_note"])}</p>
      </div>
      <div class="exp-tags">{exp_tags}</div>
    </div>

    <div class="split-wide-narrow">
      <div class="surface-block">
        <div class="block-toolbar">
          <div class="seg-group" role="tablist" aria-label="Forecasting cohort">
            {"".join(switcher_buttons)}
          </div>
          <span class="quiet-label">LOPO rise MAE</span>
        </div>
        {"".join(cohort_views)}
      </div>

      <aside class="detail-rail">
        <div class="rail-section">
          <div class="rail-title">Why LightGBM stayed champion</div>
          <p class="rail-copy">Ten time-series foundation model families were tested across eight experiments. Adding known-future carb covariates drove 8/8 significant gains in EXP-020 (CGMacros FT+cov {fmt_signed(tsfm["cgmacros_ft_cov_delta_vs_ft"], 2)} mg/dL vs FT alone), yet a tuned LightGBM model with 12 personal 48-hour statistics still beat every TSFM on Shanghai T2D and tied Chronos-2 on CGMacros with far lower compute cost.</p>
          <div class="exp-tags" style="margin-top:12px">
            {" ".join(f'<span class="exp-tag">{esc(e)}</span>' for e in tsfm["experiment_ids"])}
          </div>
        </div>
        <div class="rail-section">
          <div class="rail-title">Metric separation rule</div>
          <p class="rail-copy">Post-meal rise MAE (this tab) measures peak excursion after logged meals. AI-READI ambient MAE (next tab) measures unlogged continuous forecasting. They use different targets and protocols and are never pooled.</p>
        </div>
        <div class="rail-section">
          <div class="rail-title">Deployment status</div>
          <p class="rail-copy">The FYP backend ships an optional LightGBM forecasting path. Fine-tuned TSFMs remain offline research artifacts.</p>
        </div>
      </aside>
    </div>
    """


def render_aireadi_panel(data: dict[str, Any]) -> str:
    """Render Tab 2: AI-READI Scale Replication & Conformal Fairness."""
    ar = data["track_a_aireadi"]
    cohort = ar["cohort"]
    cf = ar["exp047_conformal_fairness"]
    hr = cf["horizon_rule"]
    exp_tags = " ".join(f'<span class="exp-tag">{esc(e)}</span>' for e in ar["experiments"])

    sg_rows = "".join(
        f"""
        <tr>
          <td>{esc(sg["name"])}</td>
          <td class="num mono">{sg["subjects"]:,}</td>
          <td class="num mono">{sg["anchors"]:,}</td>
        </tr>"""
        for sg in cohort["subgroups"]
    )

    p_rows = "".join(
        f"""
        <tr>
          <td>{esc(r["horizon"])}</td>
          <td>{esc(r["cohort"])}</td>
          <td class="num mono">{r["persistence_mae"]:.2f}</td>
          <td class="num mono">{r["a0_mae"]:.2f}</td>
          <td class="num mono emph">{r["a1_mae"]:.2f}</td>
          <td class="num mono delta-accent">{fmt_signed(r["delta"], 3)}</td>
          <td class="num mono muted">{esc(fmt_ci(r["ci95"], 3))}</td>
        </tr>"""
        for r in ar["exp046_personalization"]["rows"]
    )

    return f"""
    <div class="tab-lead">
      <div>
        <h3>{esc(ar["title"])}</h3>
        <p>{esc(ar["metric_note"])}</p>
      </div>
      <div class="exp-tags">{exp_tags}</div>
    </div>

    <div class="split-wide-narrow">
      <div class="surface-block">
        <div class="block-head">
          <div>
            <div class="block-title">Pooled split-conformal coverage hides T2D undercoverage</div>
            <div class="block-sub">{esc(cf["pooled_coverage_note"])}</div>
          </div>
          <span class="tag tag-bad">{esc(cf["cells_outside_5pts"])} outside ±5 pts</span>
        </div>
        <div class="chart-frame">
          {render_conformal_dumbbell_svg(cf["disparities"])}
        </div>
      </div>

      <aside class="detail-rail">
        <div class="rail-section">
          <div class="rail-title">AI-READI cohort · ≈${cohort["azure_vm_cost_usd"]:.2f} Azure VM</div>
          <table class="mini-table">
            <thead>
              <tr>
                <th>Subgroup</th>
                <th class="num">Subjects</th>
                <th class="num">Anchors</th>
              </tr>
            </thead>
            <tbody>
              {sg_rows}
              <tr class="total-row">
                <td>Total</td>
                <td class="num mono">{cohort["total_subjects"]:,}</td>
                <td class="num mono">{cohort["total_anchors"]:,}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="rail-section">
          <div class="rail-title">Horizon rule (EXP-047)</div>
          <p class="rail-copy">GBDT outperformed Ridge at every horizon including {esc(hr["horizon"])}: <span class="mono">{hr["gbdt_mae"]:.2f}</span> vs <span class="mono">{hr["ridge_mae"]:.2f}</span> mg/dL (Δ <span class="mono">{fmt_signed(hr["delta"], 3)}</span>, 95% CI <span class="mono">{esc(fmt_ci(hr["ci95"], 3))}</span>).</p>
        </div>
        <div class="rail-section">
          <div class="rail-title">Decision</div>
          <p class="rail-copy">{esc(cf["takeaway"])}</p>
        </div>
      </aside>
    </div>

    <div class="surface-block" style="margin-top:20px">
      <div class="block-head">
        <div>
          <div class="block-title">Ambient personalization across all cohorts (EXP-046)</div>
          <div class="block-sub">{esc(ar["exp046_personalization"]["summary"])}</div>
        </div>
        <span class="tag tag-accent">{esc(ar["exp046_personalization"]["significant_cells"])} significant</span>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Horizon</th>
              <th>Cohort</th>
              <th class="num">Persistence</th>
              <th class="num">A0 (global)</th>
              <th class="num">A1 (+48h stats)</th>
              <th class="num">Δ (A1 − A0)</th>
              <th class="num">95% CI</th>
            </tr>
          </thead>
          <tbody>
            {p_rows}
          </tbody>
        </table>
      </div>
    </div>
    """


def render_rag_panel(data: dict[str, Any]) -> str:
    """Render Tab 3: Multilingual RAG Reranking & Latency."""
    rag = data["track_c_multilingual_rag"]
    bm = rag["benchmark"]
    exp_tags = " ".join(f'<span class="exp-tag">{esc(e)}</span>' for e in rag["experiments"])

    model_rows = []
    for m in rag["models"]:
        d_txt = "—" if m["delta_pts"] == 0 else fmt_signed(m["delta_pts"], 1, " pts")
        d_cls = "delta-accent" if m["delta_pts"] > 0 else ("delta-bad" if m["delta_pts"] < 0 else "muted")
        ci_note = f' {fmt_ci(m["delta_ci95"], 1)}' if m.get("delta_ci95") else ""
        en_txt = f'{m["en_r5"]:.2f}%' if m.get("en_r5") is not None else "—"
        ur_txt = f'{m["ur_r5"]:.2f}%' if m.get("ur_r5") is not None else "—"
        ru_txt = f'{m["ru_r5"]:.2f}%' if m.get("ru_r5") is not None else "—"
        model_rows.append(f"""
        <tr>
          <td>
            <div class="cell-primary">{esc(m["name"])}</div>
            <div class="cell-sub">{esc(m["cpu_latency_label"])}</div>
          </td>
          <td class="num mono emph">{m["pooled_r5"]:.2f}%</td>
          <td class="num mono">{en_txt}</td>
          <td class="num mono">{ur_txt}</td>
          <td class="num mono">{ru_txt}</td>
          <td class="num mono {d_cls}">{esc(d_txt)}<div class="cell-sub">{esc(ci_note)}</div></td>
          <td><span class="tag {status_tag_class(m["status"])}">{esc(m["status"])}</span></td>
        </tr>""")

    wtl_rows = []
    for row in rag["win_tie_loss_top20_vs_shipped"]:
        n = row["n"]
        w_pct = (row["improved"] / n) * 100.0
        t_pct = (row["same"] / n) * 100.0
        l_pct = (row["worse"] / n) * 100.0
        wtl_rows.append(f"""
        <div class="wtl-item">
          <div class="wtl-meta">
            <span class="wtl-lang">{esc(row["label"])}</span>
            <span class="mono muted">n={n}</span>
          </div>
          <div class="wtl-track" aria-label="{esc(row['label'])}: {row['improved']} improved, {row['same']} unchanged, {row['worse']} regressed">
            <span class="wtl-win" style="width:{w_pct:.2f}%"></span>
            <span class="wtl-tie" style="width:{t_pct:.2f}%"></span>
            <span class="wtl-loss" style="width:{l_pct:.2f}%"></span>
          </div>
          <div class="wtl-nums mono">
            <span class="accent-text">+{row["improved"]}</span>
            <span class="muted">{row["same"]}</span>
            <span class="bad-text">−{row["worse"]}</span>
          </div>
        </div>""")

    caveats_li = "".join(f"<li>{esc(c)}</li>" for c in rag["caveats"])
    return f"""
    <div class="tab-lead">
      <div>
        <h3>{esc(rag["title"])}</h3>
        <p>{bm["questions_total"]} questions ({bm["questions_per_lang"]["EN"]} EN · {bm["questions_per_lang"]["UR"]} UR · {bm["questions_per_lang"]["RU"]}) over a {bm["corpus_entries"]}-entry corpus ({esc(bm["grades"])}).</p>
      </div>
      <div class="exp-tags">{exp_tags}</div>
    </div>

    <div class="split-wide-narrow">
      <div class="surface-block">
        <div class="block-head">
          <div>
            <div class="block-title">Pooled Recall@5 against the shipped hybrid baseline</div>
            <div class="block-sub">Nemotron-3.5-Rerank-1B top-20 reached nDCG@5 74.79% vs 67.75% shipped (exact-answer R@5 80.12% vs 71.69%).</div>
          </div>
        </div>
        <div class="chart-frame">
          {render_rag_recall_svg(rag["models"])}
        </div>
        <div class="table-scroll" style="margin-top:20px">
          <table class="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Pooled</th>
                <th class="num">EN</th>
                <th class="num">UR</th>
                <th class="num">RU</th>
                <th class="num">Δ vs shipped</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {"".join(model_rows)}
            </tbody>
          </table>
        </div>
      </div>

      <aside class="detail-rail">
        <div class="rail-section">
          <div class="rail-title">Top-20 vs shipped win / tie / loss</div>
          <div class="wtl-legend">
            <span><i class="swatch swatch-accent"></i>Improved</span>
            <span><i class="swatch swatch-tie"></i>Same</span>
            <span><i class="swatch swatch-bad"></i>Regressed</span>
          </div>
          <div class="wtl-stack">
            {"".join(wtl_rows)}
          </div>
        </div>
        <div class="rail-section">
          <div class="rail-title">Why it stays offline</div>
          <p class="rail-copy">CPU reranker throughput measured <span class="mono">1.046 s/pair × 18.13</span> average pairs (<span class="mono">~19s/query</span>; <span class="mono">~10s/query</span> at top-10). Even with +5.8 pts pooled Recall@5, it regressed 16 queries and exceeded interactive chat budgets.</p>
        </div>
        <div class="rail-section">
          <div class="rail-title">Caveats</div>
          <ul class="clean-list">{caveats_li}</ul>
        </div>
      </aside>
    </div>
    """


def render_vision_panel(data: dict[str, Any]) -> str:
    """Render Tab 4: Dish Vision & License Governance."""
    vis = data["track_b_dish_vision"]
    pool_t = vis["pool_t"]
    c15 = vis["common_15_class"]
    ref = c15["glycocare_claim_refuted"]
    exp_tags = " ".join(f'<span class="exp-tag">{esc(e)}</span>' for e in vis["experiments"])
    caveats_li = "".join(f"<li>{esc(c)}</li>" for c in vis["caveats"])

    return f"""
    <div class="tab-lead">
      <div>
        <h3>{esc(vis["title"])}</h3>
        <p>Frozen CLIP linear probe evaluated against zero-shot baselines and an open-weights model claiming 87.5% accuracy.</p>
      </div>
      <div class="exp-tags">{exp_tags}</div>
    </div>

    <div class="split-wide-narrow">
      <div class="surface-block">
        <div class="block-head">
          <div>
            <div class="block-title">Top-1 and Top-5 accuracy across SMF splits</div>
            <div class="block-sub">Paired top-5 gain vs ViT-B/32 zero-shot on Pool T: +{pool_t["paired_top5_gain_vs_vitb32"]["delta_pts"]:.1f} pts {fmt_ci(pool_t["paired_top5_gain_vs_vitb32"]["ci95"], 1)}.</div>
          </div>
          <span class="tag tag-warn">Lab-only weights</span>
        </div>
        <div class="chart-frame">
          {render_vision_svg(pool_t, c15)}
        </div>
      </div>

      <aside class="detail-rail">
        <div class="rail-section">
          <div class="rail-title">Open-weights claim check</div>
          <div class="ledger-row">
            <span class="ledger-key">GlycoCare+ claimed accuracy</span>
            <span class="ledger-val mono">{ref["claimed_accuracy_pct"]:.1f}%</span>
          </div>
          <div class="ledger-row">
            <span class="ledger-key">Observed on common 15-class (n={c15["images"]})</span>
            <span class="ledger-val mono bad-text">{ref["observed_15_class_top1_pct"]:.1f}%</span>
          </div>
          <div class="ledger-row">
            <span class="ledger-key">Observed on SMF ({ref["smf_2699_images"]:,} images)</span>
            <span class="ledger-val mono bad-text">{ref["observed_smf_2699_top1_pct"]:.1f}%</span>
          </div>
          <p class="rail-copy" style="margin-top:8px">The published 87.5% accuracy did not hold on held-out SMF images. The trained CLIP linear head reached 73.2% top-1 on the same 15-class subset.</p>
        </div>
        <div class="rail-section">
          <div class="rail-title">License and data limits</div>
          <ul class="clean-list">{caveats_li}</ul>
        </div>
      </aside>
    </div>
    """


def render_failure_ledger(data: dict[str, Any]) -> str:
    """Render failure analyses as a crisp numbered postmortem ledger."""
    rows = []
    for idx, f in enumerate(data["failure_analyses"], start=1):
        rows.append(f"""
        <article class="postmortem-row">
          <div class="pm-index mono">{idx:02d}</div>
          <div class="pm-meta">
            <span class="exp-tag">{esc(f["exp"])}</span>
            <span class="pm-severity">{esc(f["severity"])}</span>
          </div>
          <div class="pm-body">
            <h3>{esc(f["title"])}</h3>
            <p>{esc(f["summary"])}</p>
            <div class="pm-decision"><span>Decision:</span> {esc(f["decision"])}</div>
          </div>
          <div class="pm-metric mono">{esc(f["metric"])}</div>
        </article>""")
    return "".join(rows)


def render_demo_section(demo_path: Path) -> str:
    """Render the reproducible synthetic demo section with summary strip + collapsible JSON."""
    if demo_path.exists():
        raw_text = demo_path.read_text(encoding="utf-8")
        demo = json.loads(raw_text)
        cm = demo["cohort_metadata"]
        lopo = demo["lopo_benchmark"]["models"]
        c80 = demo["conformal_fairness"]["results"]["alpha_0.20"]
        ndcg = demo["multilingual_retrieval"]["ndcg_at_5"]["pooled"]
        summary_html = f"""
        <div class="demo-ledger">
          <div class="demo-cell">
            <div class="demo-label">Synthetic LOPO MAE ({cm["n_participants"]} subjects, {cm["total_meal_windows"]} windows)</div>
            <div class="demo-fig mono">{lopo["global_gbdt"]["mean_mae_mg_dl"]:.2f} → {lopo["personalized_gbdt"]["mean_mae_mg_dl"]:.2f} mg/dL</div>
            <div class="demo-sub">Global GBDT to personalized GBDT (seed {demo["seed"]})</div>
          </div>
          <div class="demo-cell">
            <div class="demo-label">Synthetic T2D coverage at 80% target (20 test subjects)</div>
            <div class="demo-fig mono">{c80["pooled"]["cohorts"]["t2d"]["coverage"] * 100:.1f}% → {c80["per_cohort"]["cohorts"]["t2d"]["coverage"] * 100:.1f}%</div>
            <div class="demo-sub">Pooled to per-cohort calibration (max |dev| {c80["pooled"]["max_abs_deviation"]:.3f} → {c80["per_cohort"]["max_abs_deviation"]:.3f})</div>
          </div>
          <div class="demo-cell">
            <div class="demo-label">Synthetic retrieval nDCG@5 ({demo["multilingual_retrieval"]["n_queries"]} queries)</div>
            <div class="demo-fig mono">{ndcg["baseline_mean"]:.3f} → {ndcg["candidate_mean"]:.3f}</div>
            <div class="demo-sub">Δ {fmt_signed(ndcg["mean_delta"], 3)} (95% CI {fmt_ci(ndcg["ci_95"], 3)})</div>
          </div>
        </div>
        <details class="json-details">
          <summary>Inspect embedded synthetic_demo_output.json ({len(raw_text):,} bytes, {demo["runtime_seconds"]:.1f}s runtime)</summary>
          <pre class="json-pre"><code>{esc(raw_text)}</code></pre>
        </details>"""
    else:
        summary_html = """
        <div class="surface-block">
          <p class="rail-copy">Run <code>python scripts/run_synthetic_demo.py --output data/synthetic_demo_output.json</code> and then <code>python scripts/build_showcase.py</code> to embed a fresh synthetic output report directly on this page.</p>
        </div>"""

    return f"""
    <section class="section" id="synthetic-demo">
      <div class="section-head">
        <h2>Reproducible synthetic harness</h2>
        <p>The LOPO demo uses a training-mean baseline. A separate synthetic sample uses 120 training, 60 calibration and 60 test participants, with one first post-prefix meal per calibration or test subject. <a href="https://github.com/arsalanqasim/glycotwin-eval/blob/main/docs/EXPERIMENTS.md">Explore all 47 research questions</a>.</p>
      </div>
      <div class="cli-strip">
        <code id="demo-cmd">python scripts/run_synthetic_demo.py --output data/synthetic_demo_output.json</code>
        <button type="button" class="btn-copy" id="copy-btn" aria-live="polite">Copy command</button>
      </div>
      {summary_html}
    </section>
    """


def build_css() -> str:
    """Return refined, flat, clinical stylesheet following unslop and emil-design-eng."""
    return """
:root {
  --bg: #f7f8fa;
  --surface: #ffffff;
  --surface-subtle: #f1f3f5;
  --ink: #111827;
  --ink-2: #4b5563;
  --ink-3: #6b7280;
  --line: rgba(17, 24, 39, 0.09);
  --line-strong: rgba(17, 24, 39, 0.16);
  --accent: #0f766e;
  --accent-hover: #0d625b;
  --accent-soft: rgba(15, 118, 110, 0.08);
  --good: #15803d;
  --bad: #b91c1c;
  --bad-soft: rgba(185, 28, 28, 0.07);
  --warn: #a16207;
  --warn-soft: rgba(161, 98, 7, 0.08);
  --shadow-subtle: 0 1px 2px rgba(17, 24, 39, 0.04);
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --dur-fast: 140ms;
  --dur-base: 180ms;
  --font-serif: Georgia, "Iowan Old Style", "Times New Roman", serif;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.58;
  -webkit-font-smoothing: antialiased;
}

.skip-link {
  position: absolute;
  left: -9999px;
  top: 8px;
  background: var(--ink);
  color: #ffffff;
  padding: 8px 16px;
  border-radius: 6px;
  font-size: 14px;
  z-index: 50;
}
.skip-link:focus { left: 16px; }

:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

a {
  color: var(--accent);
  text-decoration: none;
  transition: color var(--dur-fast) var(--ease-out);
}
@media (hover: hover) and (pointer: fine) {
  a:hover { color: var(--accent-hover); text-decoration: underline; }
}

.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.accent-text { color: var(--accent); }
.bad-text { color: var(--bad); }
.muted { color: var(--ink-3); }
.emph { font-weight: 500; color: var(--ink); }

.container {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0 24px;
}

h1, h2, h3 {
  margin: 0;
  font-weight: 500;
  color: var(--ink);
}
h1 {
  font-family: var(--font-serif);
  font-size: clamp(2rem, 3.6vw, 2.75rem);
  line-height: 1.12;
  letter-spacing: -0.02em;
}
h2 {
  font-family: var(--font-serif);
  font-size: 1.6rem;
  line-height: 1.2;
  letter-spacing: -0.015em;
}
h3 {
  font-family: var(--font-sans);
  font-size: 1.05rem;
  line-height: 1.35;
}

/* Header / Asymmetric Hero */
.hero {
  background: var(--surface);
  border-bottom: 1px solid var(--line);
  padding: 48px 0 40px;
}
.hero-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(280px, 1fr);
  gap: 48px;
  align-items: start;
}
.hero-meta {
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--ink-3);
  margin-bottom: 12px;
}
.hero-meta .sep { margin: 0 8px; color: var(--line-strong); }
.hero-sub {
  margin: 16px 0 24px;
  max-width: 580px;
  font-size: 16px;
  line-height: 1.6;
  color: var(--ink-2);
}
.hero-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
}
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 40px;
  padding: 0 16px;
  border-radius: 6px;
  font-size: 14px;
  font-weight: 500;
  border: 1px solid transparent;
  cursor: pointer;
  transition: transform var(--dur-fast) var(--ease-out),
              background-color var(--dur-fast) var(--ease-out),
              border-color var(--dur-fast) var(--ease-out),
              color var(--dur-fast) var(--ease-out);
}
.btn:active { transform: scale(0.97); }
.btn-primary {
  background: var(--accent);
  color: #ffffff;
}
.btn-secondary {
  background: var(--surface);
  color: var(--ink);
  border-color: var(--line-strong);
}
@media (hover: hover) and (pointer: fine) {
  .btn-primary:hover { background: var(--accent-hover); color: #ffffff; text-decoration: none; }
  .btn-secondary:hover { background: var(--surface-subtle); text-decoration: none; }
}
.jump-links {
  display: flex;
  gap: 16px;
  margin-top: 16px;
  font-size: 13px;
  color: var(--ink-3);
}
.jump-links a { color: var(--ink-2); }

/* Hero right-hand hairline ledger */
.hero-ledger {
  border-top: 1px solid var(--line-strong);
  padding-top: 8px;
}
.hero-ledger-title {
  font-size: 12px;
  color: var(--ink-3);
  margin-bottom: 8px;
}
.hero-ledger-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 16px;
  padding: 12px 0;
  border-bottom: 1px solid var(--line);
}
.hero-ledger-row:last-child { border-bottom: none; }
.hl-label {
  font-size: 13px;
  color: var(--ink-2);
}
.hl-sub {
  display: block;
  font-size: 12px;
  color: var(--ink-3);
}
.hl-val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 16px;
  font-weight: 500;
  color: var(--ink);
  white-space: nowrap;
}

/* Sections */
.section {
  padding: 56px 0 8px;
}
.section-head {
  margin-bottom: 24px;
  max-width: 720px;
}
.section-head p {
  margin: 8px 0 0;
  color: var(--ink-2);
  font-size: 15px;
}

/* Surface containers (nested radius: 12px outer, 24px pad -> 6px inner) */
.surface-block {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 24px;
  box-shadow: var(--shadow-subtle);
}
.diagram-scroll {
  overflow-x: auto;
  padding: 20px;
}
.svg-diagram {
  width: 100%;
  min-width: 680px;
  height: auto;
  display: block;
}
.svg-chart {
  width: 100%;
  height: auto;
  display: block;
}
.chart-frame {
  overflow-x: auto;
  padding: 12px;
  border-radius: 6px;
  background: var(--bg);
  border: 1px solid var(--line);
}

/* Boundary scope ledger */
.scope-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
  gap: 24px;
  margin-top: 20px;
  padding-top: 20px;
  border-top: 1px solid var(--line);
}
.scope-col h3 { font-size: 15px; }
.scope-sub {
  font-size: 13px;
  color: var(--accent);
  margin: 4px 0 12px;
}
.clean-list {
  margin: 0;
  padding-left: 18px;
  font-size: 14px;
  color: var(--ink-2);
}
.clean-list li { margin-bottom: 6px; }
.clean-list li:last-child { margin-bottom: 0; }

/* Tabs with sliding transform indicator */
.tabs-wrap {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  border-bottom: 1px solid var(--line-strong);
  margin-bottom: 24px;
}
.tab-btn {
  position: relative;
  appearance: none;
  background: transparent;
  border: none;
  padding: 12px 16px;
  font-family: var(--font-sans);
  font-size: 14px;
  font-weight: 500;
  color: var(--ink-2);
  cursor: pointer;
  border-radius: 6px 6px 0 0;
  transition: color var(--dur-fast) var(--ease-out),
              transform var(--dur-fast) var(--ease-out),
              background-color var(--dur-fast) var(--ease-out);
}
.tab-btn:active { transform: scale(0.97); }
.tab-btn[aria-selected="true"] { color: var(--ink); }
@media (hover: hover) and (pointer: fine) {
  .tab-btn:hover { color: var(--ink); background: rgba(17, 24, 39, 0.03); }
}
.tab-indicator {
  position: absolute;
  bottom: -1px;
  left: 0;
  height: 2px;
  width: 100px;
  background: var(--accent);
  transform-origin: left center;
  transition: transform var(--dur-base) var(--ease-out);
  pointer-events: none;
}

.tab-panel {
  display: none;
  opacity: 0;
}
.tab-panel.active {
  display: block;
  opacity: 1;
  animation: panelFade 160ms var(--ease-out) both;
}
@keyframes panelFade {
  from { opacity: 0; }
  to { opacity: 1; }
}

.tab-lead {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 16px;
  margin-bottom: 20px;
}
.tab-lead h3 {
  font-family: var(--font-serif);
  font-size: 1.3rem;
}
.tab-lead p {
  margin: 4px 0 0;
  font-size: 14px;
  color: var(--ink-2);
  max-width: 720px;
}

/* Asymmetric wide chart + narrow rail */
.split-wide-narrow {
  display: grid;
  grid-template-columns: minmax(0, 1.62fr) minmax(270px, 1fr);
  gap: 24px;
  align-items: start;
}
.detail-rail {
  border-top: 1px solid var(--line-strong);
}
.rail-section {
  padding: 16px 0;
  border-bottom: 1px solid var(--line);
}
.rail-section:last-child { border-bottom: none; }
.rail-title {
  font-size: 13px;
  font-weight: 500;
  color: var(--ink);
  margin-bottom: 8px;
}
.rail-copy {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.58;
  color: var(--ink-2);
}

/* Block toolbar & cohort segmented control */
.block-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 16px;
}
.seg-group {
  display: inline-flex;
  background: var(--surface-subtle);
  padding: 4px;
  border-radius: 6px;
  border: 1px solid var(--line);
}
.seg-btn {
  appearance: none;
  background: transparent;
  border: none;
  padding: 6px 12px;
  border-radius: 4px;
  font-family: var(--font-sans);
  font-size: 13px;
  font-weight: 500;
  color: var(--ink-2);
  cursor: pointer;
  transition: background-color var(--dur-fast) var(--ease-out),
              color var(--dur-fast) var(--ease-out),
              transform var(--dur-fast) var(--ease-out);
}
.seg-btn:active { transform: scale(0.97); }
.seg-btn[aria-selected="true"] {
  background: var(--surface);
  color: var(--ink);
  box-shadow: var(--shadow-subtle);
}
.quiet-label {
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--ink-3);
}
.cohort-view { display: none; }
.cohort-view.active {
  display: block;
  animation: panelFade 150ms var(--ease-out) both;
}
.panel-meta-line {
  font-size: 13px;
  color: var(--ink-3);
  margin-bottom: 12px;
}
.inline-stats-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 16px;
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid var(--line);
}
.ledger-row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin-bottom: 8px;
}
.ledger-row:last-child { margin-bottom: 0; }
.ledger-key { font-size: 12px; color: var(--ink-3); }
.ledger-val { font-size: 14px; font-weight: 500; color: var(--ink); }
.ledger-note { font-size: 12px; color: var(--ink-3); }

/* Flat mono tags */
.exp-tags { display: flex; flex-wrap: wrap; gap: 6px; }
.exp-tag {
  display: inline-block;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11px;
  font-weight: 500;
  color: var(--ink-2);
  background: var(--surface-subtle);
  border: 1px solid var(--line);
  padding: 2px 6px;
  border-radius: 4px;
}
.tag {
  display: inline-block;
  font-size: 12px;
  font-weight: 500;
  padding: 2px 8px;
  border-radius: 4px;
  white-space: nowrap;
}
.tag-accent { background: var(--accent-soft); color: var(--accent); }
.tag-bad { background: var(--bad-soft); color: var(--bad); }
.tag-warn { background: var(--warn-soft); color: var(--warn); }
.tag-muted { background: var(--surface-subtle); color: var(--ink-2); }

.block-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 16px;
}
.block-title { font-size: 15px; font-weight: 500; color: var(--ink); }
.block-sub { font-size: 13px; color: var(--ink-2); margin-top: 2px; }

/* Hairline Tables */
.table-scroll { overflow-x: auto; }
.data-table, .mini-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.data-table th, .mini-table th {
  text-align: left;
  font-weight: 500;
  font-size: 12px;
  color: var(--ink-3);
  padding: 8px 10px;
  border-bottom: 1px solid var(--line-strong);
  white-space: nowrap;
}
.data-table td, .mini-table td {
  padding: 10px;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
.data-table tr:last-child td, .mini-table tr:last-child td { border-bottom: none; }
.mini-table .total-row td {
  border-top: 1px solid var(--line-strong);
  font-weight: 500;
  color: var(--ink);
}
.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.delta-accent { color: var(--accent); font-weight: 500; }
.delta-bad { color: var(--bad); font-weight: 500; }
.cell-primary { font-weight: 500; color: var(--ink); }
.cell-sub { font-size: 12px; color: var(--ink-3); margin-top: 2px; }

/* Win / Tie / Loss ledger */
.wtl-legend {
  display: flex;
  gap: 12px;
  font-size: 12px;
  color: var(--ink-3);
  margin-bottom: 12px;
}
.swatch {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: middle;
}
.swatch-accent { background: var(--accent); }
.swatch-tie { background: #d1d5db; }
.swatch-bad { background: var(--bad); }
.wtl-stack { display: flex; flex-direction: column; gap: 12px; }
.wtl-item {
  display: grid;
  grid-template-columns: 88px 1fr 78px;
  gap: 10px;
  align-items: center;
}
.wtl-meta { display: flex; flex-direction: column; font-size: 12.5px; line-height: 1.25; }
.wtl-lang { font-weight: 500; color: var(--ink); }
.wtl-track {
  display: flex;
  height: 10px;
  border-radius: 3px;
  overflow: hidden;
  background: var(--surface-subtle);
}
.wtl-win { background: var(--accent); }
.wtl-tie { background: #d1d5db; }
.wtl-loss { background: var(--bad); }
.wtl-nums {
  display: flex;
  justify-content: flex-end;
  gap: 6px;
  font-size: 12px;
  white-space: nowrap;
}

/* Numbered Failure Postmortem Ledger */
.postmortem-ledger {
  border-top: 1px solid var(--line-strong);
  background: var(--surface);
  border-radius: 12px;
  border: 1px solid var(--line);
  padding: 0 24px;
  box-shadow: var(--shadow-subtle);
}
.postmortem-row {
  display: grid;
  grid-template-columns: 36px 128px minmax(0, 1fr) 172px;
  gap: 20px;
  align-items: start;
  padding: 20px 0;
  border-bottom: 1px solid var(--line);
}
.postmortem-row:last-child { border-bottom: none; }
.pm-index {
  font-size: 12px;
  color: var(--ink-3);
  padding-top: 3px;
}
.pm-meta {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
}
.pm-severity {
  font-size: 12px;
  color: var(--ink-3);
}
.pm-body h3 {
  font-size: 15px;
  margin-bottom: 4px;
}
.pm-body p {
  margin: 0 0 8px;
  font-size: 13.5px;
  color: var(--ink-2);
}
.pm-decision {
  font-size: 13px;
  color: var(--ink);
}
.pm-decision span {
  font-weight: 500;
  color: var(--ink-3);
}
.pm-metric {
  text-align: right;
  font-size: 13px;
  font-weight: 500;
  color: var(--bad);
  padding-top: 2px;
}

/* Reproducible Synthetic Demo */
.cli-strip {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 8px;
  padding: 12px 16px;
  margin-bottom: 16px;
}
.cli-strip code {
  font-family: var(--font-mono);
  font-size: 13.5px;
  color: var(--ink);
}
.btn-copy {
  appearance: none;
  background: var(--surface-subtle);
  color: var(--ink);
  border: 1px solid var(--line-strong);
  border-radius: 6px;
  height: 32px;
  padding: 0 12px;
  font-family: var(--font-sans);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  transition: transform var(--dur-fast) var(--ease-out),
              background-color var(--dur-fast) var(--ease-out),
              border-color var(--dur-fast) var(--ease-out),
              color var(--dur-fast) var(--ease-out);
}
.btn-copy:active { transform: scale(0.97); }
.btn-copy.copied {
  background: var(--accent-soft);
  border-color: rgba(15, 118, 110, 0.35);
  color: var(--accent);
}
@media (hover: hover) and (pointer: fine) {
  .btn-copy:hover { background: var(--line); }
}

.demo-ledger {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 20px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 20px 24px;
  margin-bottom: 16px;
  box-shadow: var(--shadow-subtle);
}
.demo-cell {
  border-right: 1px solid var(--line);
  padding-right: 16px;
}
.demo-cell:last-child { border-right: none; padding-right: 0; }
.demo-label { font-size: 12px; color: var(--ink-3); margin-bottom: 6px; }
.demo-fig { font-size: 18px; font-weight: 500; color: var(--ink); }
.demo-sub { font-size: 12px; color: var(--ink-2); margin-top: 4px; }

.json-details {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 0;
}
.json-details summary {
  padding: 12px 16px;
  font-size: 13px;
  font-weight: 500;
  color: var(--ink-2);
  cursor: pointer;
}
.json-pre {
  margin: 0;
  padding: 16px;
  border-top: 1px solid var(--line);
  background: var(--bg);
  font-family: var(--font-mono);
  font-size: 12px;
  line-height: 1.5;
  color: var(--ink);
  overflow-x: auto;
  max-height: 360px;
  border-radius: 0 0 8px 8px;
}

/* Footer */
.site-footer {
  margin-top: 64px;
  background: var(--surface);
  border-top: 1px solid var(--line);
  padding: 28px 0 40px;
  font-size: 13px;
  color: var(--ink-2);
}
.footer-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
  gap: 24px;
}
.site-footer strong { font-weight: 500; color: var(--ink); }

/* Responsive */
@media (max-width: 920px) {
  .hero-grid,
  .split-wide-narrow,
  .scope-grid,
  .footer-grid {
    grid-template-columns: 1fr;
    gap: 24px;
  }
  .demo-ledger { grid-template-columns: 1fr; }
  .demo-cell { border-right: none; border-bottom: 1px solid var(--line); padding: 0 0 16px; }
  .demo-cell:last-child { border-bottom: none; padding-bottom: 0; }
  .postmortem-row {
    grid-template-columns: 32px minmax(0, 1fr);
    gap: 8px 16px;
  }
  .pm-meta { grid-column: 2; flex-direction: row; align-items: center; }
  .pm-body { grid-column: 2; }
  .pm-metric { grid-column: 2; text-align: left; }
}
@media (max-width: 560px) {
  .container { padding: 0 16px; }
  .hero { padding: 32px 0 28px; }
  .section { padding: 40px 0 4px; }
  .surface-block { padding: 16px; }
  .postmortem-ledger { padding: 0 16px; }
  .tab-btn { padding: 10px 12px; font-size: 13px; }
}

@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
""".strip()


def build_js() -> str:
    """Return minimal vanilla JS for sliding tab indicator, keyboard nav, cohort switch, copy."""
    return """
(function () {
  var tabsWrap = document.querySelector('.tabs-wrap');
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tabs-wrap [role="tab"]'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('[role="tabpanel"]'));
  var indicator = document.querySelector('.tab-indicator');

  function moveIndicator(tab) {
    if (!indicator || !tabsWrap || !tab) return;
    var wrapRect = tabsWrap.getBoundingClientRect();
    var rect = tab.getBoundingClientRect();
    var x = rect.left - wrapRect.left;
    var scale = rect.width / 100;
    indicator.style.transform = 'translateX(' + x.toFixed(1) + 'px) scaleX(' + scale.toFixed(4) + ')';
  }

  function activateTab(tab, shouldFocus) {
    var targetId = tab.getAttribute('aria-controls');
    tabs.forEach(function (t) {
      var active = t === tab;
      t.setAttribute('aria-selected', active ? 'true' : 'false');
      t.tabIndex = active ? 0 : -1;
    });
    panels.forEach(function (p) {
      if (p.id === targetId) {
        p.classList.add('active');
      } else {
        p.classList.remove('active');
      }
    });
    moveIndicator(tab);
    if (shouldFocus) tab.focus();
  }

  tabs.forEach(function (tab, idx) {
    tab.addEventListener('click', function () { activateTab(tab, false); });
    tab.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        activateTab(tabs[(idx + 1) % tabs.length], true);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        activateTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
      } else if (e.key === 'Home') {
        e.preventDefault();
        activateTab(tabs[0], true);
      } else if (e.key === 'End') {
        e.preventDefault();
        activateTab(tabs[tabs.length - 1], true);
      }
    });
  });

  var initial = tabs.find(function (t) { return t.getAttribute('aria-selected') === 'true'; }) || tabs[0];
  moveIndicator(initial);
  window.addEventListener('resize', function () {
    var current = tabs.find(function (t) { return t.getAttribute('aria-selected') === 'true'; }) || tabs[0];
    moveIndicator(current);
  });

  /* Cohort switcher inside Tab 1 */
  var segButtons = Array.prototype.slice.call(document.querySelectorAll('.seg-btn'));
  var cohortPanels = Array.prototype.slice.call(document.querySelectorAll('[data-cohort-panel]'));
  function activateCohort(btn) {
    var id = btn.getAttribute('data-cohort');
    segButtons.forEach(function (b) {
      var active = b === btn;
      b.setAttribute('aria-selected', active ? 'true' : 'false');
      b.tabIndex = active ? 0 : -1;
    });
    cohortPanels.forEach(function (p) {
      if (p.getAttribute('data-cohort-panel') === id) {
        p.classList.add('active');
      } else {
        p.classList.remove('active');
      }
    });
  }
  segButtons.forEach(function (btn, idx) {
    btn.addEventListener('click', function () { activateCohort(btn); });
    btn.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        var next = segButtons[(idx + 1) % segButtons.length];
        activateCohort(next);
        next.focus();
      }
    });
  });

  /* Copy command button */
  var copyBtn = document.getElementById('copy-btn');
  var cmdEl = document.getElementById('demo-cmd');
  var resetTimer = null;
  if (copyBtn && cmdEl) {
    copyBtn.addEventListener('click', function () {
      var text = cmdEl.textContent || '';
      var done = function () {
        copyBtn.textContent = 'Copied';
        copyBtn.classList.add('copied');
        if (resetTimer) clearTimeout(resetTimer);
        resetTimer = setTimeout(function () {
          copyBtn.textContent = 'Copy command';
          copyBtn.classList.remove('copied');
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, done);
      } else {
        done();
      }
    });
  }
})();
""".strip()


def build_html(data: dict[str, Any], demo_path: Path) -> str:
    """Assemble the complete static HTML document."""
    proj = data["project"]
    pb = data["project_boundary"]
    fyp = pb["deployed_fyp_app"]
    lab = pb["offline_research_lab"]

    fyp_li = "".join(f"<li>{esc(item)}</li>" for item in fyp["components"])
    lab_li = "".join(f"<li>{esc(item)}</li>" for item in lab["components"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GlycoTwin Eval — Verified ML Evaluation Dossier</title>
  <meta name="description" content="Verified aggregate benchmark results for GlycoTwin across glucose forecasting, conformal fairness, multilingual RAG reranking, and dish vision.">
  <style>
{build_css()}
  </style>
</head>
<body>
  <a class="skip-link" href="#main">Skip to content</a>

  <header class="hero">
    <div class="container hero-grid">
      <div>
        <div class="hero-meta">
          <span>Arsalan Qasim</span><span class="sep">/</span><span>COMSATS University Islamabad</span><span class="sep">/</span><span>No patient data</span>
        </div>
        <h1>GlycoTwin Eval</h1>
        <p class="hero-sub">Selected findings from 47 research questions across post-meal glucose forecasting, conformal fairness, multilingual retrieval, and dish vision. Kept strictly separate from the deployed two-person FYP capstone.</p>
        <div class="hero-actions">
          <a class="btn btn-primary" href="#benchmarks">Jump to benchmarks</a>
          <a class="btn btn-secondary" href="{esc(proj["repo_url"])}" rel="noopener">GitHub repository</a>
        </div>
        <div class="jump-links">
          <a href="#boundary">Ownership boundary</a>
          <a href="#failures">Failure log</a>
          <a href="#synthetic-demo">Synthetic demo</a>
        </div>
      </div>

      <aside class="hero-ledger" aria-label="At-a-glance benchmark summary">
        <div class="hero-ledger-title">At a glance (offline research lab)</div>
        <div class="hero-ledger-row">
          <div>
            <span class="hl-label">Controlled experiments</span>
            <span class="hl-sub">Solely owned by Arsalan Qasim</span>
          </div>
          <span class="hl-val">47</span>
        </div>
        <div class="hero-ledger-row">
          <div>
            <span class="hl-label">LightGBM P1 rise MAE</span>
            <span class="hl-sub">CGMacros / Shanghai T2D (LOPO)</span>
          </div>
          <span class="hl-val">30.17 / 30.92</span>
        </div>
        <div class="hero-ledger-row">
          <div>
            <span class="hl-label">AI-READI subjects audited</span>
            <span class="hl-sub">708,058 anchors · conformal check</span>
          </div>
          <span class="hl-val">3,925</span>
        </div>
        <div class="hero-ledger-row">
          <div>
            <span class="hl-label">Nemotron top-20 R@5 delta</span>
            <span class="hl-sub">60.39% vs 54.62% shipped (~19s CPU)</span>
          </div>
          <span class="hl-val">+5.8 pts</span>
        </div>
      </aside>
    </div>
  </header>

  <main class="container" id="main">
    <section class="section" id="boundary">
      <div class="section-head">
        <h2>Project boundary and ownership</h2>
        <p>What shipped in the hosted Azure capstone is documented separately from offline research experiments that stayed behind an evaluation or latency gate.</p>
      </div>
      <div class="surface-block">
        <div class="diagram-scroll" style="padding:0">
          {render_boundary_svg()}
        </div>
        <div class="scope-grid">
          <div class="scope-col">
            <h3>{esc(fyp["label"])}</h3>
            <div class="scope-sub">{esc(fyp["scope"])}</div>
            <ul class="clean-list">{fyp_li}</ul>
          </div>
          <div class="scope-col">
            <h3>{esc(lab["label"])} ({lab["experiment_count"]} experiments)</h3>
            <div class="scope-sub">{esc(lab["scope"])}</div>
            <ul class="clean-list">{lab_li}</ul>
          </div>
        </div>
      </div>
    </section>

    <section class="section" id="benchmarks">
      <div class="section-head">
        <h2>Benchmark explorer</h2>
        <p>Select a track to inspect verified aggregate metrics, 95% confidence intervals, subgroup gaps, and the reason each candidate shipped or stayed offline.</p>
      </div>

      <div class="tabs-wrap" role="tablist" aria-label="Benchmark tracks">
        <button type="button" class="tab-btn" role="tab" id="tab-a" aria-controls="panel-a" aria-selected="true" tabindex="0">Meal-response forecasting</button>
        <button type="button" class="tab-btn" role="tab" id="tab-scale" aria-controls="panel-scale" aria-selected="false" tabindex="-1">AI-READI scale &amp; conformal</button>
        <button type="button" class="tab-btn" role="tab" id="tab-rag" aria-controls="panel-rag" aria-selected="false" tabindex="-1">Multilingual RAG &amp; latency</button>
        <button type="button" class="tab-btn" role="tab" id="tab-vision" aria-controls="panel-vision" aria-selected="false" tabindex="-1">Dish vision &amp; governance</button>
        <span class="tab-indicator" aria-hidden="true"></span>
      </div>

      <div class="tab-panel active" role="tabpanel" id="panel-a" aria-labelledby="tab-a">
        {render_track_a_panel(data)}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-scale" aria-labelledby="tab-scale">
        {render_aireadi_panel(data)}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-rag" aria-labelledby="tab-rag">
        {render_rag_panel(data)}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-vision" aria-labelledby="tab-vision">
        {render_vision_panel(data)}
      </div>
    </section>

    <section class="section" id="failures">
      <div class="section-head">
        <h2>Failure log and decisions</h2>
        <p>Five results that blocked deployment, narrowed scope, or closed an entire track on evidence.</p>
      </div>
      <div class="postmortem-ledger">
        {render_failure_ledger(data)}
      </div>
    </section>

    {render_demo_section(demo_path)}
  </main>

  <footer class="site-footer">
    <div class="container footer-grid">
      <div>
        <strong>Privacy and license note.</strong> {esc(proj["privacy_statement"])}
      </div>
      <div>
        <strong>{esc(proj["author"])}</strong> · {esc(proj["institution"])}<br>
        <a href="{esc(proj["repo_url"])}" rel="noopener">github.com/arsalanqasim/glycotwin-eval</a>
      </div>
    </div>
  </footer>

  <script>
{build_js()}
  </script>
</body>
</html>
"""


def main() -> None:
    """Load verified metrics JSON and write docs/index.html."""
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    rendered = build_html(data, DEMO_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(rendered, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH} ({len(rendered):,} bytes)")


if __name__ == "__main__":
    main()
