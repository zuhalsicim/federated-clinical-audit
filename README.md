# federated-clinical-audit

<p>
  <a href="https://github.com/zuhalsicim/federated-clinical-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/federated-clinical-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/zuhalsicim/federated-clinical-audit"><img src="https://codecov.io/gh/zuhalsicim/federated-clinical-audit/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/federated-clinical-audit"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Empirical audit of two silent failure modes in secure federated clinical machine learning on CPU and `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`): minority-hospital collapse under sample-weighted `FedAvg` and `L2`-sensitivity bound violations under reduced-precision (`fp16` / `bf16`) per-sample DP-SGD gradient clipping.

Interactive explorer: [Blackwell sm_120 Precision Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) · Raw GPU dataset: [ZuhalSicim/blackwell-sciml-precision-bench](https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench)

![Federated clinical AI cohort collapse and DP-SGD clipping precision audit](docs/federated_clinical_summary.svg)

## 1. Multi-Hospital Non-IID Risk Model (`Blackwell sm_120`)

Five simulated hospital cohorts (`3` large urban hospitals with `n = 2,200` training patients each and `2` small specialty hospitals with `n = 180` each and shifted covariates/prevalence) trained over `35` federated rounds (`PyTorch 2.13.0+cu130`, raw artifact [results/blackwell_sm120_fed_clinical_and_dpsgd.json](results/blackwell_sm120_fed_clinical_and_dpsgd.json)):

| Aggregation Strategy | Global AUROC | Urban AUROC Range | Worst-Site AUROC | Worst-Site ECE | Worst-Site Sens (`0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sample-weighted `FedAvg` | `0.6474` | `0.802 - 0.829` | **`0.4364`** (`specialty_2`) | **`0.2693`** | **`0.0541`** |
| Equal-site `FedAvg` | `0.7256` | `0.689 - 0.724` | **`0.6886`** (`+25.2` pts) | `0.2033` | **`0.1413`** |
| Equal-site `FedProx` (`mu = 0.25`) | `0.7221` | `0.686 - 0.722` | `0.6861` (`+25.0` pts) | **`0.1891`** (`-30%`) | `0.1196` |

Because the three urban hospitals supply `94.8%` of training samples, sample-weighted `FedAvg` fits urban cohorts well (`0.802 - 0.829` AUROC) while driving `specialty_2` below random chance (`0.4364` AUROC, `5.4%` sensitivity, `0.2693` ECE). Switching to equal-site aggregation and `FedProx` raises worst-site AUROC by `+25.2` points and reduces worst-site ECE by `30%`.

## 2. DP-SGD Per-Sample `L2`-Sensitivity Clipping Audit (`16,384` Gradients, `d = 1,024`, `C = 1.0`)

In differentially private SGD, Gaussian-mechanism privacy accounting assumes every clipped per-sample gradient strictly satisfies `||g_clip||_2 <= C`. Computing per-sample norms and scaling factors in native `fp16` or `bf16` rounds scaling multipliers upward on roughly 30% of samples:

| Clipping Precision (`Blackwell sm_120`) | Gradients Violating `||g_clip||_2 > C` | Max True `fp64` Clipped Norm | Sensitivity Inflation | Batch Mean Rel `L2` Err |
| :--- | :---: | :---: | :---: | ---: |
| `fp64` | `0.00%` | `1.000000` | `1.000000x` | `2.31e-16` |
| `fp32` | **`0.00%`** | **`1.000000`** | **`1.000000x`** | `3.09e-7` |
| `fp16` | **`29.72%`** (`4,870 / 16,384`) | `1.000882` | `1.000882x` | `4.09e-4` |
| `bf16` | **`30.04%`** (`4,922 / 16,384`) | **`1.006493`** | **`1.006493x` (`+0.65%`)** | `3.42e-3` (`11,048x`) |

Computing per-sample norms and clipping in `fp32` (with an optional conservative downward margin `C * (1 - 1e-5)` verified in `src/federated_clinical_audit/dpsgd_audit.py`) eliminates all sensitivity violations.

## Running Locally

```bash
pip install -e ".[dev]"
python scripts/run_audit.py
ruff check .
mypy --strict src
pytest -v
```

## Scope and Limits

The hospital benchmark uses synthetic tabular clinical risk distributions rather than protected patient records, and the DP-SGD check isolates the per-sample `L2` clipping primitive rather than full Opacus/Renyi privacy accounting over multi-epoch training.
