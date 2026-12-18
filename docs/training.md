# Training

Train a model with a use-case config:

```bash
python -m pidu.train --config configs/case1.yaml --model PIDU --seed 1000
```

Settings are resolved in order: package defaults (`src/pidu/configs/defaults.yaml`) → `--config` YAML (`configs/case1.yaml`, `configs/case2.yaml`) → CLI flags.

## Common options

| Flag | Default (configs) | Description |
| --- | --- | --- |
| `--config` | — | Path to a YAML config (e.g. `configs/case1.yaml`) |
| `--model` | `PIDU` | Architecture: `PIDU`, `DU` (no physics), or `CNN` |
| `--usecase` | `PIDU_USECASE` | Use case (`1` or `2`) |
| `--epochs` | 100 (200) | Number of training epochs |
| `--device` | `cuda:0` if available | PyTorch device (`cuda:0`, `cpu`, …) |
| `--unfolds` | 3 | Number of unfolding stages (`PIDU`, `DU`) |
| `--seed` | 199 | Random seed |
| `--sm` | off | Headless mode (skip intermediate plots) |
| `--evaluate` | off | Skip training and evaluate an existing checkpoint |
| `--trail-id`, `--model-id`, `--output-name` | — | Identifiers used to name checkpoints and output folders |

Additional hyperparameters (learning rate, batch size, optimiser, scheduler, noise, mixed precision, etc.) can be set in the YAML config — see `configs/case1.yaml`, `configs/case2.yaml`, and `src/pidu/configs/defaults.yaml`.

## Outputs

A training run saves its checkpoint and evaluation outputs under `models/` and `outputs/`:

| Path | Contents |
| --- | --- |
| `models/usecase<N>/main/<MODEL>-seed<i>.pt` | Final checkpoint (and `-best.pt` for best validation loss) |
| `outputs/case<N>/runs/<name>_<trail>.txt` | Per-batch training loss log |
| `outputs/case<N>/loss/<name>_<trail>/` | Epoch loss curves and matrices |
| `outputs/case<N>/outputs/<name>_<trail>/test_{val,test,exp}/` | Predictions, residuals, and plots |

Checkpoints are grouped by experiment folder (`main/`, `ablation-noise/`, `sweep-unfolds/`, `sweep-cnn-size/`, or `trail<TT>/` for custom runs) via [`src/pidu/checkpoints.py`](../src/pidu/checkpoints.py). Load them with `pidu.model.networks.io.load_checkpoint`.

## Least-squares (TRF) baseline

Run SciPy's trust-region reflective least-squares baseline across all initialisation schemes:

```bash
PIDU_USECASE=1 python research/lma/run_all_schemes.py --dataset usecase1/case1_test_n2_10_nwsn
```

This evaluates three initialisations — `baseline` (all free parameters set to 1), `noisy` (reference ± 5%), and `random` (uniform within the simulation bounds) — and writes fitted parameters, residuals, and per-sample timings to `outputs/case<N>/outputs/loss_lma_<scheme>/`. Use `--samples N` to run on a subset.
