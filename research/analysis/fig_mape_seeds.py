"""MAPE per training seed of CNN, DU and PIDU, (a) Case 1 (simulated test set) and (b) Case 2 (experimental set),
with horizontal lines for TRF (noisy ±5/10/20 %); TRF (random) is off the scale and marked at the top edge with its
value, TRF (unit) is left out.

Uses the reported checkpoints (pidu.hub.RELEASED_CHECKPOINT: best-validation in both cases) of trail 1
and the metric of Fig. 2 (research/analysis/metrics.py, scripts/collect_figure_summary.py).

Writes outputs/fig-mape-seeds/fig_mape_seeds.{png,pdf,xlsx} (xlsx: sheets mape (per seed), trf).

    python -m research.analysis.fig_mape_seeds [--seeds 0 ... 7]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.hub import RELEASED_CHECKPOINT, TRAIL
from pidu.paths import ROOT
from research.analysis import metrics as fm

sys.path.insert(0, str(ROOT / 'scripts'))
import collect_figure_summary as cfs  # noqa: E402  (run folders, eval splits and datasets of Fig. 2)

COLORS = {'CNN': '#3BA39C', 'DU': '#E5B13A', 'PIDU': '#4C7BC0'}
TRF_RUNS = (('random', 'TRF (random)', ':'), ('noisy20', 'TRF (noisy ±20%)', (0, (5, 1))),
            ('noisy10', 'TRF (noisy ±10%)', '--'), ('noisy', 'TRF (noisy ±5%)', '-.'))
PANELS = {1: ('(a)', 'Case 1: numerical', 'MAPE (%), test set'), 2: ('(b)', 'Case 2: experimental', 'MAPE (%), experimental data')}


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  ap.add_argument('--tol', type=float, default=0.2, help='relative w0 tolerance for a matched oscillator')
  ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'fig-mape-seeds')
  a = ap.parse_args()

  fig, axes = plt.subplots(2, 1, figsize=(5, 7))
  mape_rows, trf_rows = [], []
  rng = np.random.default_rng(0)
  for ax, case in zip(axes, (1, 2)):
    cfs.RUNS[case] = (TRAIL, RELEASED_CHECKPOINT[case])
    root = cfs.TRF_RUNS[case]
    top = 0.0
    for k, (model, color) in enumerate(COLORS.items()):
      v = []
      for s in a.seeds:
        r = fm.network_result(cfs.run_dir(root, model, s, case) / cfs.NET_SPLIT[case], cfs.NET_DATASET[case], a.tol,
                              cfs.NET_SYSTEMS[case])
        v.append(np.nanmean(r.mape_per_spectrum))
        mape_rows.append(dict(case=case, model=model, checkpoint=RELEASED_CHECKPOINT[case], seed=s, mape=v[-1],
                              precision=r.tp / r.n_pred, recall=r.tp / r.n_gt))
      ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, color=color, edgecolor='k', lw=0.5, zorder=3, s=30)
      top = max(top, max(v))
    lines = []
    for folder, label, ls in TRF_RUNS:
      split = next(iter(sorted((root / f'loss_lma_{folder}').glob('test_*/gt.xlsx'))), None)
      if split is None:
        raise SystemExit(f'case {case}: missing TRF run loss_lma_{folder}; download it with: python -m pidu.hub download --what lma')
      m = np.asarray(fm.trf_result(split.parent, a.tol).mape_per_spectrum)
      mu = np.nanmean(m)
      trf_rows.append(dict(case=case, method=label, mape_mean=mu, mape_std=np.nanstd(m), mape_median=np.nanmedian(m),
                           n_spectra=len(m)))
      lines.append((mu, label, ls))
    # y range: the networks and the noisy TRF lines; a TRF line above it (TRF (random)) is marked at the top edge
    top = 1.15 * max(top, *(mu for mu, label, _ in lines if 'random' not in label))
    for mu, label, ls in lines:
      if mu <= top:
        ax.axhline(mu, color='grey', ls=ls, lw=1)
        ax.text(0.5, mu, label, fontsize=7, va='bottom', ha='center', color='dimgrey')  # gap between CNN and DU
      else:
        ax.annotate(f'{label}: {mu:.1f}% ↑', (0.5, top), xytext=(0, -3), textcoords='offset points',
                    fontsize=7, va='top', ha='center', color='dimgrey')
    tag, title, ylabel = PANELS[case]
    ax.set_xticks(range(len(COLORS)), list(COLORS))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, top)
    ax.set_ylabel(ylabel)
    ax.set_title(f'{tag} {title}', fontsize=10, loc='left')
    ax.grid(axis='y', alpha=0.3)
  fig.tight_layout()

  a.output_dir.mkdir(parents=True, exist_ok=True)
  stem = a.output_dir / 'fig_mape_seeds'
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200)
  mape, trf = pd.DataFrame(mape_rows), pd.DataFrame(trf_rows)
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    mape.to_excel(xl, sheet_name='mape', index=False)
    trf.to_excel(xl, sheet_name='trf', index=False)
  print(mape.groupby(['case', 'model'])[['mape', 'precision', 'recall']].agg(['mean', 'std']).round(3).to_string())
  print(trf.round(2).to_string(index=False))
  print(f'Wrote {stem}.{{png,pdf,xlsx}}')


if __name__ == '__main__':
  main()
