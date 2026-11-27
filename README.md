# When Standardisation Hides the Signal

Code and result files for the paper *"When Standardisation Hides the Signal: Heavy-Tailed Flow Features, Label Conflicts, and the Numeric-Transform Effect in MLP Intrusion Detection on ToN IoT"* (ACIT 2026).

The paper studies how z-score standardisation interacts with the heavy-tailed volume fields of the ToN_IoT network dataset. With z-scoring alone, most training values of fields such as `src_bytes` or `src_ip_bytes` collapse into a narrow band around zero, so an MLP trained with SGD receives almost no usable signal from them. A signed-log transform, `sign(x)·log1p(|x|)` applied before z-scoring, restores that signal. Its effect on macro-F1 depends on whether exact duplicates and label conflicts are removed.

## Contents

| Path | Description |
|---|---|
| `code/rerun_v3_3_cell.py` | Data pipeline and MLP training script (code version v3.3-slog). Loads ToN_IoT, audits duplicate groups on the full data, builds the per-class chronological 60/20/20 split, encodes features and trains the MLP grid. |
| `code/acit_reviewer_runs.py` | Additional analyses for the camera-ready version. Re-uses the pipeline above unchanged and compares `none` (z-score only) with `slog` (signed log, then z-score). |
| `notebooks/acit_camera_ready_runs.ipynb` | Kaggle notebook that writes both scripts, finds the attached ToN_IoT folder and runs the analyses. |
| `results/camera_ready/` | Output of the notebook on Kaggle: per-model records, tables, LaTeX macros, CSV files and figures. |

## Protocol (summary)

- **Data:** ToN_IoT network files (`Network_dataset_*.csv`). The dataset is not redistributed here; obtain it from its original publisher.
- **Split:** per-class chronological 60/20/20. Sampling caps are applied to the training partition only.
- **Arms:** `standard` (all rows) and `group_dedup`. Duplicate groups (identical values in every modelled feature) are audited on the full data before sampling. In `group_dedup` each group is kept as one row, and the whole group falls in one partition.
- **Tasks:** binary (normal vs attack) and multiclass.
- **Numeric features:** `none` = z-score with training statistics; `slog` = `sign(x)·log1p(|x|)`, then z-score. Categorical features: top-15 one-hot plus `<other>`.
- **Model:** MLP L4N50 (4 hidden layers of 50 units, ReLU, softmax), SGD, batch 256, early stopping on validation macro-F1. The learning rate is chosen per seed from {0.01, 0.05, 0.1} on validation macro-F1. The test set is used only after selection.

## Camera-ready analyses

`acit_reviewer_runs.py` is organised in parts, selected with `ACIT_PARTS`:

| Part | What it computes | Output |
|---|---|---|
| `core` | Test macro-F1, benign FPR / attack FNR, calibration (ECE with 15 bins, multi-class Brier score, NLL) and the compression measure (share of training values with \|z\| < 0.05), per seed and cell | `records.jsonl`, `tables_ton.md`, `macros_ton.tex`, `fig_reliability.pdf` |
| `dist` | Distribution of the z-scored numeric fields on training rows, `none` vs `slog` | `distributions.csv`, `fig_distributions.pdf` |
| `shap` | Field-level Shapley values (permutation sampling, interventional background of training rows), standard arm, both tasks | `shap_stdbin.csv`, `shap_stdmul.csv`, `fig_shap.pdf` |
| `neardup` | Near-duplicate conflict audit on the full data and benign recall by stratum (not used in the camera-ready run) | |
| `tabdl` | Tabular deep-learning baselines with `none` vs `slog` inputs; requires PyTorch (not used in the camera-ready run) | |

The run in `results/camera_ready/` used `ACIT_PARTS=core,dist,shap`, `ACIT_SEEDS=3` and `ACIT_SHAP_SEEDS=1` (400 explained test rows, 32 permutations per row, 100 background rows).

## How to run

**On Kaggle.** Create a notebook from `notebooks/acit_camera_ready_runs.ipynb`, attach the ToN_IoT network dataset with *Add Input*, use a CPU session and run all cells. The run takes about 1 to 1.5 hours. The last cell packs the output folder as `acit_ton.zip`.

**From the command line.** Keep both scripts in the same folder:

```bash
pip install -r requirements.txt
cd code
P3_DATASET=ToN_IoT P3_ROOT=/path/to/ton_iot \
ACIT_OUT=../results/my_run ACIT_PARTS=core,dist,shap ACIT_SEEDS=3 ACIT_SHAP_SEEDS=1 \
python acit_reviewer_runs.py
```

Effect sizes for any per-run table, with no training. The CSV needs the columns `cell,condition,seed,macro_f1`, and the reference condition is `none`:

```bash
python acit_reviewer_runs.py effect-sizes runs.csv
```

This gives the mean paired difference with its 95% CI, Cohen's d_z, the matched-pairs rank-biserial correlation and the Holm-adjusted Wilcoxon p-value. Further options (`ACIT_CONDS`, `ACIT_ARCH`, `ACIT_SHAP_N`, `ACIT_SHAP_M`, `ACIT_SHAP_BG`, `ACIT_DELTAS`, `ACIT_TABDL_*`) are listed at the top of `acit_reviewer_runs.py`. Pipeline options (`P3_*`) are listed at the top of `rerun_v3_3_cell.py`.

## Results of the camera-ready run (3 seeds, mean ± sd)

| Arm / task | Numeric transform | Macro-F1 | ECE | Brier | NLL | Compression |
|---|---|---|---|---|---|---|
| standard / binary | none | 0.901 ± 0.007 | 0.052 | 0.046 | 0.102 | 0.875 |
| standard / binary | slog | 0.771 ± 0.012 | 0.017 | 0.053 | 0.181 | 0.356 |
| standard / multiclass | none | 0.443 ± 0.005 | 0.090 | 0.478 | 1.179 | 0.875 |
| standard / multiclass | slog | 0.691 ± 0.025 | 0.139 | 0.322 | 0.853 | 0.356 |
| group_dedup / binary | none | 0.752 ± 0.019 | 0.081 | 0.090 | 0.177 | 0.810 |
| group_dedup / binary | slog | 0.931 ± 0.012 | 0.005 | 0.019 | 0.040 | 0.370 |
| group_dedup / multiclass | none | 0.330 ± 0.014 | 0.157 | 0.389 | 0.769 | 0.810 |
| group_dedup / multiclass | slog | 0.686 ± 0.009 | 0.006 | 0.055 | 0.164 | 0.372 |

Share of the total Shapley mass carried by the seven volume fields (`src_bytes`, `dst_bytes`, `src_pkts`, `dst_pkts`, `src_ip_bytes`, `dst_ip_bytes`, `duration`), standard arm:

| Task | none | slog |
|---|---|---|
| binary | 6.9% | 47.9% |
| multiclass | 3.9% | 65.2% |

These runs use 3 seeds and a single architecture. The main results in the paper come from the full experiment grid; the numbers here are the additional camera-ready analyses.

## Citation

The citation will be added when the proceedings are published.

## License

MIT. See `LICENSE`.
