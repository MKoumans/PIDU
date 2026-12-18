# Installation

Requires **Python 3.13** and **PyTorch ≥ 2.8**. A CUDA GPU is needed for paper-scale training; the quickstart, tests, and evaluation also run on CPU.

## Docker (recommended)

```bash
git clone https://github.com/MKoumans/PIDU.git && cd PIDU
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml exec app bash
```

The container mounts the repository at `/app` with all dependencies pre-installed, so you can run commands directly with `python` (e.g. `python -m pidu.hub`, `python -m pidu.train`).

> **CPU-only machines:** `docker/docker-compose.yml` requests an NVIDIA GPU by default. Remove the `deploy` block from that file to run on CPU, or install locally below.

## Local installation

### With `uv`

```bash
uv sync
uv run python -m pidu.train --help
```

PyTorch defaults to CUDA 12.6 wheels on Linux and Windows; edit `[[tool.uv.index]]` in `pyproject.toml` for another CUDA version or CPU-only wheels.

### With `pip`

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu
pip install -e .
```

Always run commands from the repository root so `configs/` and `research/` resolve cleanly.

