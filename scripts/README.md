# Scripts

| Script | Purpose |
| --- | --- |
| `benchmark_timings.py` | Benchmark CNN, DU, and PIDU forward-pass times (Fig. 2) |
| `collect_figure_summary.py` | Recompute MAPE, precision/recall, and timings into `figure_summary_data.csv` |
| `figure_summary.py` | Plot paper Fig. 2 |
| `figure_p_init.py` | Plot TRF initialisation spread (Fig. S9) |
| `fit_evolution.py`, `fit_evolution_dataset.py` | Animate fits across unfolding stages |

See [docs/reproduce.md](../docs/reproduce.md) for the reproduction workflow.

## Rebuilding project page assets

The fit animations and interactive explorer on the project page (`docs/index.html`) are generated from the released PIDU checkpoints by [`docs/tools/build_site_assets.py`](../docs/tools/build_site_assets.py):

```bash
python docs/tools/build_site_assets.py --usecase 1
python docs/tools/build_site_assets.py --usecase 2
```

Use `--only explorer` or `--only fits` to rebuild one set, or `--checkpoint PATH` to use a different model.
