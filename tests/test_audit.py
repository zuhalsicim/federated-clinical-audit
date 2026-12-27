# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for DP-SGD L2-sensitivity violations and deterministic SVG output."""

from __future__ import annotations

import json
from pathlib import Path

from federated_clinical_audit.dpsgd_audit import run_dpsgd_clip_precision_audit
from federated_clinical_audit.plotting import render_summary_svg

ROOT = Path(__file__).resolve().parents[1]


def test_dpsgd_bf16_violates_clip_bound_and_fp32_safe_margin_prevents_it() -> None:
    rows = {r.precision: r for r in run_dpsgd_clip_precision_audit(n_samples=1024, dim=128, seed=9)}
    assert rows["fp64"].violation_count == 0
    assert rows["fp32_safe_margin"].violation_count == 0
    assert rows["fp32_safe_margin"].max_true_norm <= 1.0
    assert rows["fp16"].violation_frac > 0.20
    assert rows["bf16"].violation_frac > 0.20
    assert rows["bf16"].max_true_norm > 1.003


def test_saved_summary_and_svg_are_deterministic() -> None:
    summary_path = ROOT / "results" / "audit_summary.json"
    svg_path = ROOT / "docs" / "federated_clinical_summary.svg"
    assert summary_path.exists()
    assert svg_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert svg_path.read_text(encoding="utf-8") == render_summary_svg(summary)
