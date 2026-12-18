# Development

## Layout

- `src/pidu/` — core library and package configs (`src/pidu/configs/`).
- `research/` — analysis, plotting, and TRF baseline scripts (run from the repo root, e.g. `python -m research.analysis`).
- `paper/` — paper reproduction shell scripts and reference timings.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `PIDU_USECASE` | `2` | Default use case loaded by `pidu.data.simulation` |
| `PIDU_ROOT` | repository root | Base directory for `data/`, `models/`, and `outputs/` |
| `PIDU_CASE_DIR` | `outputs/case<N>` | Override output directory for a single use case |

## Tests

```bash
python -m pytest
python -m pytest -m "not slow"   # skip dataset-simulation tests
```

## Checkpoints

Checkpoints are pickled PyTorch modules (`torch.save(model)`). Use `pidu.model.networks.io.load_checkpoint` to load them (it also remaps legacy pre-`src/pidu` module paths). Only load checkpoints from trusted sources.
