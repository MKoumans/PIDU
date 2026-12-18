"""Initial guesses of TRF against a plain mean-value initialisation: the relative distance |p_init - p_ref| / |p_ref|
of every active free parameter for

  * Mean        p_init = mean of that parameter's reference values over the evaluated set (one value for all spectra),
  * Noisy ±a %  p_init = p_ref * (1 + U(-a, a))  (the TRF noisy starts),
  * Random      p_init drawn within the training bounds (the TRF random start),

for Case 1 (test set; eps_inf and the grid oscillators w0, wp, gamma pooled) and Case 2 (experimental set; soft
mode TO1). Reads `<case dir>/figures/p_init_deviation_pairs.csv` of research/lma/visualise_p_init.py.

The mean is taken over the evaluated set itself (an optimistic, set-level prior: it uses the reference values of
all spectra, not of the spectrum being fitted).

Writes outputs/fig-init-spread/init_spread.{csv,xlsx,png,pdf}.

    python -m research.analysis.init_spread
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT

SCHEMES = [('mean', 'Mean'), ('noisy5', '±5%'), ('noisy10', '±10%'), ('noisy20', '±20%'), ('random', 'Random')]
COLORS = {'Mean': '#F4A261', '±5%': '#DEEBF7', '±10%': '#9DC3E6', '±20%': '#5B9BD5', 'Random': '#1F4E79'}
LABELS = {'eps_inf': r'$\epsilon_\infty$', 'w0': r'$\omega_0$', 'wp': r'$\omega_p$', 'g': r'$\gamma$'}
PANELS = [(1, 'system', 'eps_inf'), (1, 'grid', 'w0'), (1, 'grid', 'wp'), (1, 'grid', 'g'),
          (2, 'before', 'w0'), (2, 'before', 'wp'), (2, 'before', 'g')]


def param_of(j: int) -> tuple[str, str]:
  if j < 11:
    return ('system' if j == 2 else 'before'), {2: 'eps_inf', 5: 'w0', 6: 'wp', 7: 'g'}.get(j, f'sys{j}')
  return 'grid', ('w0', 'wp', 'g')[(j - 11) % 3]


def collect(case: int) -> pd.DataFrame:
  pairs = pd.read_csv(ROOT / 'outputs' / f'case{case}' / 'figures' / 'p_init_deviation_pairs.csv')
  ref = pairs[pairs['scheme'] == 'noisy5'][['sample_idx', 'param_idx', 'p_true']]
  mean = ref.groupby('param_idx')['p_true'].transform('mean')  # set-level mean per parameter (slot)
  frames = [ref.assign(scheme='mean', p_init=mean.to_numpy())]
  frames += [pairs[pairs['scheme'] == s][['sample_idx', 'param_idx', 'p_true', 'p_init']].assign(scheme=s)
             for s, _ in SCHEMES[1:]]
  df = pd.concat(frames, ignore_index=True)
  kinds = [param_of(int(j)) for j in df['param_idx']]
  df['oscillator'] = [k for k, _ in kinds]
  df['parameter'] = [p for _, p in kinds]
  df['rel_dev_pct'] = 100 * (df['p_init'] - df['p_true']).abs() / df['p_true'].abs()
  df['case'] = case
  df['scheme'] = df['scheme'].map(dict(SCHEMES))
  return df


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'fig-init-spread')
  ap.add_argument('--ymin', type=float, default=1e-1)
  a = ap.parse_args()

  df = pd.concat([collect(1), collect(2)], ignore_index=True)
  labels = [l for _, l in SCHEMES]
  fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), squeeze=False)
  for ax in axes.flat:
    ax.axis('off')
  slots = {1: list(axes[0]), 2: list(axes[1])}
  for case, kind, param in PANELS:
    d = df[(df['case'] == case) & (df['oscillator'] == kind) & (df['parameter'] == param)]
    if d.empty:
      continue
    ax = slots[case].pop(0)
    ax.axis('on')
    data = [np.clip(d.loc[d['scheme'] == l, 'rel_dev_pct'].to_numpy(), a.ymin / 10, None) for l in labels]
    bp = ax.boxplot(data, showmeans=True, patch_artist=True, flierprops=dict(markersize=2), medianprops=dict(color='k'))
    for box, l in zip(bp['boxes'], labels):
      box.set_facecolor(COLORS[l])
    ax.set_yscale('log')
    ax.set_ylim(bottom=a.ymin)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_title(f'Case {case}: ' + LABELS[param] + (' (TO1)' if kind == 'before' else ''))
  for row in axes:
    row[0].set_ylabel(r'$|p_{\mathrm{init}} - p_{\mathrm{ref}}| / |p_{\mathrm{ref}}|$ (%)')
  fig.tight_layout()

  a.output_dir.mkdir(parents=True, exist_ok=True)
  stem = a.output_dir / 'init_spread'
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200)
  df.to_csv(f'{stem}.csv', index=False)
  med = df.groupby(['case', 'oscillator', 'parameter', 'scheme'], sort=False)['rel_dev_pct'].median().unstack('scheme')[labels]
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    med.round(3).to_excel(xl, sheet_name='medians')
    for case, kind, param in PANELS:
      d = df[(df['case'] == case) & (df['oscillator'] == kind) & (df['parameter'] == param)]
      if d.empty:
        continue
      pd.concat({l: d.loc[d['scheme'] == l, 'rel_dev_pct'].reset_index(drop=True) for l in labels}, axis=1) \
        .to_excel(xl, sheet_name=f'case{case} {kind} {param}'[:31], index=False)
  print(med.round(2).to_string())
  print(f'Wrote {stem}.{{csv,xlsx,png,pdf}}')


if __name__ == '__main__':
  main()
