# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic 2-panel SVG summary for federated-clinical-audit."""

from __future__ import annotations

from typing import Any


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_summary_svg(summary: dict[str, Any]) -> str:
    """Render 2-panel SVG: Non-IID hospital AUROC/ECE and DP-SGD clipping violations."""
    w, h = 1040, 390
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Federated clinical AI cohort collapse and DP-SGD clipping precision audit">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        "    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "    .sub { font-size: 11px; fill: #475569; }",
        "    .ptitle { font-size: 13px; font-weight: 700; fill: #0f172a; }",
        "    .lbl { font-size: 10.5px; fill: #1e293b; }",
        "    .val { font-size: 10px; font-weight: 600; fill: #0f172a; }",
        "  </style>",
        f'  <rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        '  <text x="24" y="30" class="title">'
        "Federated Clinical AI Cohort Collapse and DP-SGD Precision Violations</text>",
        '  <text x="24" y="48" class="sub">'
        "Live NVIDIA RTX PRO 6000 Blackwell sm_120 measurements: 5-hospital non-IID risk "
        "models and 16,384-sample DP-SGD L2-sensitivity clipping</text>",
    ]

    # Panel A: Per-hospital AUROC (Sample-weighted FedAvg vs Equal-site FedAvg vs FedProx)
    px0, py0, pw, ph = 24, 68, 490, 298
    lines.append(
        f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{px0 + 14}" y="{py0 + 24}" class="ptitle">'
        "A. Per-Hospital AUROC (3 Urban n=2,200 + 2 Specialty n=180)</text>"
    )
    fed = summary["blackwell_federated_hospitals"]
    sites = ["urban_1", "urban_2", "urban_3", "specialty_1", "specialty_2"]
    bx = px0 + 106
    bw_max = 310.0
    chance_x = bx + 0.5 * bw_max
    lines.append(
        f'  <line x1="{chance_x:.1f}" y1="{py0 + 42}" x2="{chance_x:.1f}" y2="{py0 + 266}" '
        f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    for i, site in enumerate(sites):
        y = py0 + 48 + i * 43
        a_sw = float(fed["fedavg_sample_weighted"]["per_site"][site]["auroc"])
        a_eq = float(fed["fedavg_equal_site"]["per_site"][site]["auroc"])
        lines.append(f'  <text x="{px0 + 14}" y="{y + 16}" class="lbl">{_esc(site)}</text>')
        w_sw = a_sw * bw_max
        w_eq = a_eq * bw_max
        c_sw = "#dc2626" if a_sw < 0.55 else "#d97706"
        lines.append(
            f'  <rect x="{bx}" y="{y + 1}" width="{w_sw:.1f}" height="12" fill="{c_sw}" rx="2"/>'
        )
        lines.append(
            f'  <text x="{bx + w_sw + 5:.1f}" y="{y + 11}" class="val">'
            f"SW-FedAvg {a_sw:.3f}</text>"
        )
        lines.append(
            f'  <rect x="{bx}" y="{y + 16}" width="{w_eq:.1f}" height="12" '
            f'fill="#0d9488" rx="2"/>'
        )
        lines.append(
            f'  <text x="{bx + w_eq + 5:.1f}" y="{y + 26}" class="val">'
            f"Equal-Site {a_eq:.3f}</text>"
        )
    lines.append(
        f'  <text x="{px0 + 14}" y="{py0 + 284}" class="sub">'
        "Sample-weighted FedAvg drops specialty_2 to 0.436; equal-site lifts worst site +25.2 pts"
        "</text>"
    )

    # Panel B: DP-SGD Clipping L2-Sensitivity Violation Rate (16,384 gradients, C=1.0)
    qx0, qw = 532, 484
    lines.append(
        f'  <rect x="{qx0}" y="{py0}" width="{qw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{qx0 + 14}" y="{py0 + 24}" class="ptitle">'
        "B. DP-SGD Gradients Exceeding Clip Bound C=1.0 (16,384 Samples)</text>"
    )
    dp = summary["blackwell_dpsgd_clipping"]
    precs = ["fp64", "fp32", "fp16", "bf16"]
    dx = qx0 + 82
    dw_max = 260.0
    for i, prec in enumerate(precs):
        y = py0 + 56 + i * 52
        rec = dp[prec]
        frac = float(rec["sensitivity_bound_violation_frac"])
        max_n = float(rec["max_true_clipped_norm"])
        rel = float(rec["batch_mean_rel_l2_err"])
        bar_w = max(3.0, (frac / 0.35) * dw_max)
        fill = "#dc2626" if frac > 0.0 else "#0d9488"
        lines.append(f'  <text x="{qx0 + 16}" y="{y + 15}" class="lbl">{_esc(prec)}</text>')
        lines.append(
            f'  <rect x="{dx}" y="{y + 2}" width="{bar_w:.1f}" height="20" fill="{fill}" rx="3"/>'
        )
        tag = f"{frac * 100:.2f}% viol | max ||g||={max_n:.4f} | err={rel:.1e}"
        lines.append(
            f'  <text x="{dx + bar_w + 6:.1f}" y="{y + 16}" class="val">{_esc(tag)}</text>'
        )
    lines.append(
        f'  <text x="{qx0 + 14}" y="{py0 + 284}" class="sub">'
        "bf16 upward rounding violates ||g_clip||_2 &lt;= C on 30.04% of patient gradients (+0.65%)"
        "</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"
