"""Fig. S9: TRF initialisations noisy ±5/10/20 %, and for Case 2 also a mean-value start (p_init = mean of the
reference values of that parameter over the experimental set, i.e. |p_true - p_true_avg|): initial-parameter deviation
|p_init - p_true| / |p_true| per spectrum (in %, mean over its active free parameters), (a) use case 1 and (b) use
case 2. The random initialisation is not shown.

Reads the per-sample CSV (noisy5/noisy10/noisy20_rel_dev_pct, from --noise-levels 0.10 0.20 0.40) and the pairs CSV
(for the mean-value start) of research/lma/visualise_p_init.py, one each per use case:

    python scripts/figure_p_init.py [--case1 CSV] [--case2 CSV] [--pairs1 CSV] [--pairs2 CSV] [--output-dir DIR]

Writes fig_s9_p_init.{png,pdf}, fig_s9_p_init_mean_dev.csv (per-spectrum mean-value deviation) and the binned counts
per panel and scheme (bin centre in %, count, cumulative sum, cumulative percent) as fig_s9_p_init_hist.csv.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = {c: ROOT / 'outputs' / f'case{c}' / 'figures' / 'p_init_deviation_data.csv' for c in (1, 2)}
DEFAULT_PAIRS = {c: ROOT / 'outputs' / f'case{c}' / 'figures' / 'p_init_deviation_pairs.csv' for c in (1, 2)}
DEFAULT_OUT = ROOT / 'outputs' / 'fig-s9'

# column, label, colour, bin width (%)
SCHEMES = [
    ('noisy5_rel_dev_pct', 'Noisy ±5%', '#DEEBF7', 0.25),
    ('noisy10_rel_dev_pct', 'Noisy ±10%', '#9DC3E6', 0.25),
    ('noisy20_rel_dev_pct', 'Noisy ±20%', '#5B9BD5', 0.5),
]
MEAN = ('mean_rel_dev_pct', 'Mean value', '#F4A261', 2.0)  # Case 2 only: p_init = set mean of p_true per parameter
MEAN_CASES = (2,)
PANELS = {1: dict(title='Case 1', tag='(a)', xlim=(0.0, 15.0), xstep=5.0),
          2: dict(title='Case 2', tag='(b)', xlim=(0.0, 60.0), xstep=10.0)}
PAIR_SCHEMES = {'noisy20': SCHEMES[2], 'noisy10': SCHEMES[1], 'noisy5': SCHEMES[0]}  # drawing order


def load_deviations(path: Path) -> dict:
  """Per-scheme deviations in %, NaN rows (no active free parameter) dropped."""
  df = pd.read_csv(path)
  missing = [c for c, *_ in SCHEMES if c not in df]
  if missing:
    raise SystemExit(f'{path} lacks {missing}: rerun research/lma/visualise_p_init.py --noise-levels 0.10 0.20 0.40')
  return {col: df[col].dropna().to_numpy() for col, *_ in SCHEMES}


def add_mean_scheme(pairs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
  """Pairs of the mean-value start (p_init = mean of p_true per parameter over the set) and its per-spectrum
  deviation in % (mean over the active free parameters of each spectrum, as for the other schemes)."""
  ref = pairs[pairs['scheme'] == 'noisy5'][['sample_idx', 'param_idx', 'p_true']].copy()
  ref['p_init'] = ref.groupby('param_idx')['p_true'].transform('mean')
  ref['scheme'] = 'mean'
  dev = (100 * (ref['p_init'] - ref['p_true']).abs() / ref['p_true'].abs()).groupby(ref['sample_idx']).mean()
  return ref, dev.to_numpy()


def histogram(x: np.ndarray, width: float) -> pd.DataFrame:
  edges = np.arange(np.floor(x.min() / width) * width, x.max() + width, width)
  counts, edges = np.histogram(x, bins=edges)
  cum = np.cumsum(counts)
  return pd.DataFrame({'bin_center': edges[:-1] + width / 2, 'count': counts,
                       'cumulative_sum': cum, 'cumulative_percent': 100.0 * cum / cum[-1]})


def col_present(devs: dict, col: str) -> bool:
  return col in devs


def plot_p_init(data: dict, pairs: dict, output_dir: Path) -> None:
  fig, axes2 = plt.subplots(1, 2, figsize=(7.0, 2.9), tight_layout=True, squeeze=False)
  tables = []
  for ax, (case, devs) in zip(axes2[0], data.items()):
    panel = PANELS[case]
    for col, label, colour, width in ([MEAN] if col_present(devs, MEAN[0]) else []) + SCHEMES:  # mean behind
      x = devs[col]
      h = histogram(x, width)
      ax.bar(h.bin_center, h['count'], width=width, color=colour, edgecolor='black', linewidth=0.3, label=label)
      # normal distribution curve scaled to counts, as Origin's histogram overlay
      xs = np.linspace(*panel['xlim'], 400)
      ax.plot(xs, norm.pdf(xs, x.mean(), x.std()) * x.size * width, color=colour, lw=1.0)
      tables.append(h.assign(case=case, scheme=label))
    ax.set(xlim=panel['xlim'], ylim=(0, None), title=panel['title'],
           xlabel=r'$|p_{\mathrm{init}} - p_{\mathrm{true}}|\, /\, |p_{\mathrm{true}}|$ (%)', ylabel='Count')
    ax.set_xticks(np.arange(panel['xlim'][0], panel['xlim'][1] + 1e-9, panel['xstep']))
    ax.text(0.97, 0.95, panel['tag'], transform=ax.transAxes, ha='right', va='top')
    ax.legend(loc='upper right', bbox_to_anchor=(0.9, 1.0), frameon=False, fontsize=7)

  output_dir.mkdir(parents=True, exist_ok=True)
  for ext in ('png', 'pdf'):
    fig.savefig(output_dir / f'fig_s9_p_init.{ext}', dpi=300)
  plt.close(fig)
  cols = ['case', 'scheme', 'bin_center', 'count', 'cumulative_sum', 'cumulative_percent']
  pd.concat(tables)[cols].to_csv(output_dir / 'fig_s9_p_init_hist.csv', index=False, float_format='%.6g')


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--case1', type=Path, default=DEFAULT_CSV[1])
  p.add_argument('--case2', type=Path, default=DEFAULT_CSV[2])
  p.add_argument('--pairs1', type=Path, default=DEFAULT_PAIRS[1])
  p.add_argument('--pairs2', type=Path, default=DEFAULT_PAIRS[2])
  p.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
  args = p.parse_args()
  data = {1: load_deviations(args.case1), 2: load_deviations(args.case2)}
  pairs = {1: pd.read_csv(args.pairs1), 2: pd.read_csv(args.pairs2)}
  for case in MEAN_CASES:
    mean_pairs, mean_dev = add_mean_scheme(pairs[case])
    pairs[case] = pd.concat([pairs[case], mean_pairs], ignore_index=True)
    data[case][MEAN[0]] = mean_dev
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'sample_idx': np.arange(len(mean_dev)), MEAN[0]: mean_dev}).to_csv(
      args.output_dir / 'fig_s9_p_init_mean_dev.csv', index=False, float_format='%.6f')
  pairs = {c: df[df['scheme'] != 'random'] for c, df in pairs.items()}
  for case, devs in data.items():
    for col, label, *_ in SCHEMES + ([MEAN] if MEAN[0] in devs else []):
      x = devs[col]
      print(f'case {case} {label:11s} n={x.size:4d} mean={x.mean():.2f}% median={np.median(x):.2f}%')
  plot_p_init(data, pairs, args.output_dir)
  print(f'Saved -> {args.output_dir}')


if __name__ == '__main__':
  main()
