# PIDU

**Physics-infused Deep Unfolding for Initialisation-free Model Parameter Extraction from Optical Spectra**

[Milan Koumans](https://www.tue.nl/en/research/researchers/milan-koumans)¹, [Tristan S.W. Stevens](https://www.tue.nl/en/research/researchers/tristan-stevens)¹, [Ruud J.G. van Sloun](https://www.tue.nl/en/research/researchers/ruud-van-sloun)¹ and [J.L.M. Van Mechelen](https://www.tue.nl/en/research/researchers/dook-van-mechelen)¹

¹ Signal Processing, Eindhoven University of Technology, Eindhoven, The Netherlands

[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c.svg)](https://pytorch.org)
[![Project page](https://img.shields.io/badge/project-page-0b7285.svg)](https://mkoumans.github.io/PIDU/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-pidu--optical--parameter--extraction-ffd21e.svg)](https://huggingface.co/MKoumans/pidu-optical-parameter-extraction)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-pidu--data-ffd21e.svg)](https://huggingface.co/datasets/MKoumans/pidu-data)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **PIDU**, a learned optimisation framework for fast, initialisation-free extraction of Drude-Lorentz parameters from optical spectra.

---

## Overview

Fitting physical models to optical spectra is a non-linear inverse problem that usually requires iterative solvers, careful initialisation, and domain expertise. **PIDU** unrolls iterative fitting into a fixed number of learned stages and embeds a differentiable transfer-matrix forward model at every step.

- **No per-sample initialisation:** starts directly from the measured spectrum.
- **Physics in the loop:** each stage simulates the spectrum of its current parameter estimate and feeds the physics residual back into the network.
- **Variable oscillator count:** detects and regresses resonances per spectral cell, so the number of oscillators does not need to be known in advance.

On simulated spectra, PIDU matches the accuracy of least-squares fitting (TRF) initialised near the ground truth. On 75 experimental terahertz spectra of SrTiO₃ (4–300 K), it achieves lower deviation from an expert reference fit than near-truth-initialised least squares while running **10× to 10,000× faster**.

![MAPE against inference time per spectrum for TRF, CNN, DU and PIDU](docs/static/img/summary.png)

*Paper Fig. 2 — Mean absolute percentage error vs. inference time per spectrum on (a) simulated data and (b) experimental SrTiO₃ spectra. Filled markers: batch size 1; open markers: batch size 256.*

## Installation

The fastest way to get started is with [Docker](https://docs.docker.com/get-docker/):

```bash
git clone https://github.com/MKoumans/PIDU.git && cd PIDU
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml exec app bash
```

All commands below assume you are running inside the container (at `/app`) or in a local Python environment. See [docs/installation.md](docs/installation.md) for CPU-only Docker and local `uv`/`pip` setup.

## Quick start

Run a quick inference demo with a released checkpoint (or train a small model automatically if none is downloaded):

```bash
python -m pidu.hub download --what models --usecase 1   # optional: download released checkpoints
python examples/quickstart.py                           # saves outputs/examples/quickstart.png
```

To train a model from scratch:

```bash
python -m pidu.train --config configs/case1.yaml --model PIDU
```

See [docs/training.md](docs/training.md) for configuration options and the least-squares baseline.

## Reproducing the paper

Download the released datasets and runs from Hugging Face and regenerate the paper tables and figures:

```bash
python -m pidu.hub download                # download released data, runs & models
bash paper/figures.sh 1                    # use case 1 (simulated) tables and figures
bash paper/figures.sh 2                    # use case 2 (SrTiO3) tables, figures & tracking
python scripts/collect_figure_summary.py   # recompute summary metrics (Table S4)
python scripts/figure_summary.py           # plot Fig. 2 -> outputs/fig-summary/
```

To re-run everything from scratch (data generation, training, and TRF baselines), use `bash paper/run.sh --mode execute --gpus 0,1,2,3`. Full details are in [docs/reproduce.md](docs/reproduce.md).

## Documentation

| Guide | Topics |
| --- | --- |
| [Installation](docs/installation.md) | Docker, `uv`, `pip` |
| [Data](docs/data.md) | Use cases, downloading & generating datasets, SrTiO₃ spectra |
| [Training](docs/training.md) | Training options, outputs, TRF baseline |
| [Reproduce](docs/reproduce.md) | Reproducing paper results, metrics, timings, released artifacts |
| [Development](docs/development.md) | Project layout, environment variables, tests |

## Project structure

```text
src/pidu/    Core library (TMM forward model, unfolding models, trainer, Hub CLI)
configs/     YAML configs per use case
examples/    Minimal quickstart script
paper/       End-to-end paper reproduction scripts and reference timings
research/    Analysis, plotting, and TRF baseline runners
scripts/     Summary figures and fit animations
docs/        Documentation and project website
tests/       Test suite
```

## Citation

If you use this code, models, or data, please cite the paper — see [CITATION.cff](CITATION.cff).

## Acknowledgements & License

Built with [PyTorch](https://pytorch.org), [NumPy](https://numpy.org), [SciPy](https://scipy.org), and [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub). The transfer-matrix core is adapted from [sbyrnes321/tmm](https://github.com/sbyrnes321/tmm).

Released under the [MIT License](LICENSE). Contact: Milan Koumans ([m.koumans@tue.nl](mailto:m.koumans@tue.nl)).
