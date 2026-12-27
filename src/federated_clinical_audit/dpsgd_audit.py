# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Exact CPU audit of DP-SGD L2-sensitivity clipping violations across IEEE-754 precisions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DpSgdClipRow:
    precision: str
    samples: int
    dim: int
    clip_c: float
    violation_count: int
    violation_frac: float
    max_true_norm: float
    sensitivity_inflation_x: float
    batch_mean_rel_l2_err: float


def round_bf16(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact IEEE-754 round-to-nearest-even bfloat16 rounding in NumPy."""
    f32 = np.asarray(arr, dtype=np.float32)
    u = f32.view(np.uint32).copy()
    finite = np.isfinite(f32)
    u_fin = u[finite]
    lsb = (u_fin >> np.uint32(16)) & np.uint32(1)
    u[finite] = (u_fin + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(u.view(np.float32), dtype=np.float64)


def _cast(arr: NDArray[np.float64], prec: str) -> NDArray[np.float64]:
    if prec == "fp64":
        return arr.astype(np.float64, copy=False)
    if prec == "fp32":
        return arr.astype(np.float32).astype(np.float64)
    if prec == "fp16":
        return arr.astype(np.float16).astype(np.float64)
    if prec == "bf16":
        return round_bf16(arr)
    raise ValueError(f"Unsupported precision: {prec}")


def run_dpsgd_clip_precision_audit(
    n_samples: int = 2048,
    dim: int = 256,
    clip_c: float = 1.0,
    seed: int = 2026,
) -> list[DpSgdClipRow]:
    """Audit per-sample DP-SGD L2 clipping sensitivity violations and conservative fp32 fix."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n_samples, dim))
    scales = np.exp(rng.uniform(-2.5, 4.0, size=(n_samples, 1)))
    g64 = base * (scales / math.sqrt(dim))

    norm64 = np.linalg.norm(g64, axis=-1, keepdims=True)
    coef64 = np.minimum(1.0, clip_c / (norm64 + 1e-12))
    mean64 = np.mean(g64 * coef64, axis=0)
    mean64_norm = float(np.linalg.norm(mean64))

    rows: list[DpSgdClipRow] = []
    for prec in ("fp64", "fp32", "fp32_safe_margin", "fp16", "bf16"):
        if prec == "fp32_safe_margin":
            g = _cast(g64, "fp32")
            sq32 = _cast(np.sum(_cast(g * g, "fp32"), axis=-1, keepdims=True), "fp32")
            norm = _cast(np.sqrt(sq32), "fp32")
            # Downward-conservative margin guarantees ||g_clip||_2 <= C strictly
            scale = _cast(np.minimum(1.0, (clip_c * (1.0 - 1e-5)) / (norm + 1e-12)), "fp32")
            g_clip = _cast(g * scale, "fp32")
        else:
            g = _cast(g64, prec)
            sq = _cast(np.sum(_cast(g * g, prec), axis=-1, keepdims=True), prec)
            norm = _cast(np.sqrt(sq), prec)
            eps = 1e-12 if prec == "fp64" else 1e-6
            denom = _cast(norm + eps, prec)
            ratio = _cast(np.full_like(norm, clip_c) / denom, prec)
            scale = _cast(np.minimum(1.0, ratio), prec)
            g_clip = _cast(g * scale, prec)

        true_norms = np.linalg.norm(g_clip, axis=-1)
        finite = np.isfinite(true_norms)
        viol = finite & (true_norms > clip_c + 1e-6)
        v_cnt = int(np.sum(viol))
        max_n = float(np.max(true_norms[finite])) if bool(finite.any()) else float("nan")
        rel_err = float(np.linalg.norm(np.mean(g_clip, axis=0) - mean64) / max(mean64_norm, 1e-30))
        rows.append(
            DpSgdClipRow(
                precision=prec,
                samples=n_samples,
                dim=dim,
                clip_c=clip_c,
                violation_count=v_cnt,
                violation_frac=v_cnt / float(n_samples),
                max_true_norm=max_n,
                sensitivity_inflation_x=max_n / clip_c,
                batch_mean_rel_l2_err=rel_err,
            )
        )
    return rows
