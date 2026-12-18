# Reference timings (Fig. 2 and Table S4)

All methods were timed sequentially on a single Snellius GPU node via [`paper/timings.sh`](../timings.sh):

- **CPU (TRF baseline):** Intel Xeon Platinum 8360Y @ 2.40 GHz (single process, one spectrum at a time).
- **GPU (CNN, DU, PIDU):** NVIDIA A100-SXM4-40GB, PyTorch 2.12.1 (CUDA 12.6).

Benchmarked spectra: first 128 test spectra of `case1_test_n2_10_nwsn` (use case 1) and all 75 measured spectra of `case2_experimental` (use case 2).

| File | Contents |
| --- | --- |
| `trf_case<N>_<scheme>.csv` | Per-spectrum wall-clock time (`sample_idx`, `total_time_ms`) for TRF under `baseline` (unit), `noisy` (±5%), and `random` initialisations |
| `nn_case<N>.csv` | Network forward-pass time per spectrum at batch sizes 1–256 (mean, std, median, min, max over 20 runs after 3 warm-ups, excluding host-to-GPU transfer) |

`scripts/collect_figure_summary.py` reads these files to populate the timing columns of `scripts/figure_summary_data.csv` (use `--timings-only` to refresh only timings).
