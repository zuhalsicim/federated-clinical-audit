# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Run deterministic CPU DP-SGD clipping audit, combine Blackwell JSON, and render SVG."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from federated_clinical_audit.dpsgd_audit import run_dpsgd_clip_precision_audit
from federated_clinical_audit.plotting import render_summary_svg

ROOT = Path(__file__).resolve().parents[1]
BW_JSON = ROOT / "results" / "blackwell_sm120_fed_clinical_and_dpsgd.json"
OUT_JSON = ROOT / "results" / "audit_summary.json"
OUT_SVG = ROOT / "docs" / "federated_clinical_summary.svg"


def main() -> None:
    cpu_dp = run_dpsgd_clip_precision_audit(n_samples=2048, dim=256, clip_c=1.0, seed=2026)
    bw = json.loads(BW_JSON.read_text(encoding="utf-8"))

    summary = {
        "cpu_dpsgd_clipping": [dataclasses.asdict(r) for r in cpu_dp],
        "blackwell_federated_hospitals": bw["federated_clinical_hospitals"],
        "blackwell_dpsgd_clipping": bw["dpsgd_clipping_precision_audit"],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(render_summary_svg(summary), encoding="utf-8")

    print("=== CPU DP-SGD Per-Sample Clipping Audit (2,048 samples, d=256, C=1.0) ===")
    for r in cpu_dp:
        print(
            f"  {r.precision:18s} | viol={r.violation_frac * 100:6.2f}% "
            f"| max_norm={r.max_true_norm:.6f} | rel_err={r.batch_mean_rel_l2_err:.2e}"
        )


if __name__ == "__main__":
    main()
