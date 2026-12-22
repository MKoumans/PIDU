# Reproducing the paper

You can reproduce the paper results in two ways:

1. **Quick reproduction (recommended):** download the released datasets, trained runs, and baseline results from Hugging Face, then recompute all metrics, tables, and figures.
2. **Full re-execution:** regenerate the datasets, retrain all 48 networks (3 models × 8 seeds × 2 use cases), and re-run the TRF baselines from scratch.

Run all commands below from the repository root (or `/app` inside the Docker container; see [installation.md](installation.md)).

## Quick reproduction

```bash
# 1. Download released datasets, runs, TRF results, and checkpoints
python -m pidu.hub download

# 2. Rebuild per-use-case tables, loss curves, and parameter tracking
bash paper/figures.sh 1
bash paper/figures.sh 2

# 3. Recompute summary metrics (Table S4) and plot Fig. 2
python scripts/collect_figure_summary.py
python scripts/figure_summary.py
```

Steps 1–3 can also be run in one command with `bash paper/run.sh`.

> By default, `python -m pidu.hub download` fetches only the files needed to recompute the paper metrics and figures. Pass `--all` to also download auxiliary files (raw SrTiO₃ spectra, validation exports, all-seed checkpoints, training logs, and ablation sweeps).

### Supplementary figures (optional)

- **Fig. S9 (TRF initialisation spread):**
  ```bash
  PIDU_USECASE=1 python research/lma/visualise_p_init.py --seed 0 --output outputs/case1/figures/p_init_deviation.png
  PIDU_USECASE=2 python research/lma/visualise_p_init.py --seed 0 --dataset usecase2/case2_experimental --output outputs/case2/figures/p_init_deviation.png
  python scripts/figure_p_init.py
  ```
- **Figs. S7 & S8 (unfolds and CNN-size sweeps):**
  ```bash
  python -m pidu.hub download --what sweeps --usecase 1
  python -m research.analysis.fig_unfolds
  python -m research.analysis.fig_cnn_size
  ```

### Where outputs are written

| Paper item | Output path |
| --- | --- |
| Fig. 2 & Table S4 (MAPE, precision/recall, timings) | `outputs/fig-summary/figure-summary.{pdf,png}`, `outputs/fig-summary/figure_summary_data.csv` |
| Fig. 3a (Case 1 loss curves) | `outputs/case1/figures/usecase1_loss_comparison.{pdf,png}` |
| Fig. 5a/b (Case 2 loss curves) | `outputs/case2/figures/usecase2_loss_comparison.{pdf,png}` |
| Fig. S9 (TRF initialisations) | `outputs/fig-s9/fig_s9_p_init.{pdf,png}` |
| Fig. S7 (unfolds sweep) | `outputs/fig-s7/fig_s7_unfolds.{pdf,png}` |
| Fig. S8 (CNN-size sweep) | `outputs/fig-s8/case1/fig_s8_cnn_size.{pdf,png}` |
| Fig. S11 (SrTiO₃ soft-mode tracking) | `outputs/case2/figures/usecase2_parameter_tracking.png` |
| Supporting figure data (spectra, distributions, per-seed losses) | `outputs/case<N>/figures/usecase<N>_*.xlsx` |

## Metrics and timings

- **Accuracy metrics** (`research/analysis/metrics.py`): MAPE, precision, and recall are recomputed from the test predictions against the ground truth (1024 simulated spectra in Case 1; 75 measured SrTiO₃ spectra vs. the expert fit in Case 2). Predicted oscillators are matched to reference oscillators within `|w0_pred - w0_GT| <= 0.2 * w0_GT`; unmatched oscillators are reflected in precision and recall. Network results report mean ± std across 8 seeds.
- **Inference timings**: By default, `collect_figure_summary.py` reads the paper's reference timings in [`paper/timings/`](../paper/timings/README.md) (measured on one Snellius node: NVIDIA A100 for networks, Intel Xeon Platinum 8360Y for TRF). To benchmark on your own hardware instead, run `bash paper/timings.sh` (TRF takes several hours) or pass `--timings runs` to `collect_figure_summary.py`.

## Full re-execution from scratch

```bash
bash paper/run.sh --mode execute --gpus 0,1,2,3
```

You can also run each stage individually (for use case `N` ∈ `{1, 2}`):

| Stage | Command |
| --- | --- |
| Generate datasets | `bash paper/data.sh N` |
| Train models (8 seeds each) | `bash paper/train.sh N --gpus 0,1` |
| Run TRF baselines | `bash paper/lma.sh N` |
| Build tables & figures | `bash paper/figures.sh N --execute` |

Useful flags: `--usecase 1` or `2` restricts `paper/run.sh` to a single use case; `--gpus` accepts comma-separated GPU IDs (repeat an ID like `0,0,1,1` to run two jobs per GPU) or `cpu`. Note that GPU training is not bit-reproducible, so retrained models match the paper statistically rather than identically.

## Evaluating released checkpoints locally

To run inference with the released seed-0 checkpoints on your own machine (CPU or GPU) and generate fit animations:

```bash
python -m pidu.hub download --what models data --usecase 1
bash paper/evaluate.sh 1 --device cpu
python scripts/fit_evolution_dataset.py --usecase 1 --n-samples 4 --device cpu
```

## Released artifacts

| Artifact (`--what`) | Source | Local path |
| --- | --- | --- |
| `data` | [`MKoumans/pidu-data`](https://huggingface.co/datasets/MKoumans/pidu-data) | `data/datasets/`, `data/labels/` |
| `experimental` | `MKoumans/pidu-data` | `data/experimental_data/STO/` |
| `lma`, `runs`, `loss`, `history`, `logs` | `MKoumans/pidu-data` | `outputs/case<N>/` |
| `checkpoints`, `sweeps` | `MKoumans/pidu-data` | `models/usecase<N>/`, `outputs/case1/` |
| `models` (released seed-0 checkpoints) | [`MKoumans/pidu-optical-parameter-extraction`](https://huggingface.co/MKoumans/pidu-optical-parameter-extraction) | `models/usecase<N>/main/<MODEL>-seed0.pt` |
| Reference timings & Fig. 2 summary CSV | This repository | `paper/timings/`, `scripts/figure_summary_data.csv` |
