"""TRF: relative error of the initial guess against the error after the fit, per initialisation scheme
(noisy ±5/10/20 %, random), for Case 1 (test set, reference = ground truth) and Case 2 (experimental set,
reference = manual fit).

Initial values: `<case dir>/figures/p_init_deviation_pairs.csv` of research/lma/visualise_p_init.py (same seed as
the TRF runs, so the draws are the ones TRF started from). Final values: `loss_lma_<scheme>/test_*/output.xlsx`,
whose columns match gt.xlsx and the parameter index of the pairs file (11 system parameters, then oscillator slots).
Only active free parameters (|ref| > 1e-3) enter; the oscillator stored with the system parameters (columns 5-7,
Case 2: soft mode TO1) is kept apart from the grid oscillators.

Writes outputs/fig-trf-init/trf_init_vs_final.{csv,xlsx,png,pdf}: the long table (case, scheme, stage, oscillator,
parameter, spectrum, rel_err_pct) and log box plots, initial (light) next to final (dark) per scheme.

    python -m research.analysis.trf_init_vs_final
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT

SCHEMES = [('noisy5', 'noisy', 'Noisy ±5%'), ('noisy10', 'noisy10', 'Noisy ±10%'),
           ('noisy20', 'noisy20', 'Noisy ±20%'), ('random', 'random', 'Random')]  # pairs scheme, TRF run, label
NAMES = {2: 'eps_inf', 5: 'w0', 6: 'wp', 7: 'g'}
LABELS = {'eps_inf': r'$\epsilon_\infty$', 'w0': r'$\omega_0$', 'wp': r'$\omega_p$', 'g': r'$\gamma$'}
COLORS = {'initial': '#C6DBEF', 'final': '#2171B5'}


def param_of(j: int) -> tuple[str, str]:
  """(oscillator kind, parameter) of column j: 11 system parameters, then (w0, wp, g) slots."""
  if j < 11:
    return ('system' if j == 2 else 'before'), NAMES.get(j, f'sys{j}')
  return 'grid', ('w0', 'wp', 'g')[(j - 11) % 3]


def collect(case: int) -> pd.DataFrame:
  cdir = ROOT / 'outputs' / f'case{case}'
  pairs = pd.read_csv(cdir / 'figures' / 'p_init_deviation_pairs.csv')
  rows = []
  for scheme, run, label in SCHEMES:
    split = next(iter(sorted((cdir / 'outputs' / f'loss_lma_{run}').glob('test_*/output.xlsx'))), None)
    if split is None:
      raise SystemExit(f'case {case}: missing TRF run loss_lma_{run}; download it with: python -m pidu.hub download --what lma')
    out = pd.read_excel(split, index_col=0).to_numpy(float)
    q = pairs[pairs['scheme'] == scheme]
    i, j = q['sample_idx'].to_numpy(), q['param_idx'].to_numpy()
    ref = q['p_true'].to_numpy()
    init = 100 * np.abs(q['p_init'].to_numpy() - ref) / np.abs(ref)
    final = 100 * np.abs(out[i, j] - ref) / np.abs(ref)
    kinds = [param_of(int(k)) for k in j]
    for stage, err in (('initial', init), ('final', final)):
      rows.append(pd.DataFrame({'case': case, 'scheme': label, 'stage': stage, 'oscillator': [k for k, _ in kinds],
                                'parameter': [p for _, p in kinds], 'spectrum': i, 'rel_err_pct': err}))
  return pd.concat(rows, ignore_index=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'fig-trf-init')
  ap.add_argument('--ymin', type=float, default=1e-1, help='lower y limit (%%)')
  a = ap.parse_args()

  df = pd.concat([collect(1), collect(2)], ignore_index=True)
  df = df[df['parameter'].isin(LABELS)]
  # panels: Case 1 eps_inf + grid oscillators; Case 2 soft mode TO1 (stored as 'before')
  panels = [(1, 'system', 'eps_inf'), (1, 'grid', 'w0'), (1, 'grid', 'wp'), (1, 'grid', 'g'),
            (2, 'before', 'w0'), (2, 'before', 'wp'), (2, 'before', 'g')]
  panels = [p for p in panels if ((df['case'] == p[0]) & (df['oscillator'] == p[1]) & (df['parameter'] == p[2])).any()]
  labels = [lab for _, _, lab in SCHEMES]

  fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), squeeze=False)
  for ax in axes.flat:
    ax.axis('off')
  slots = {1: list(axes[0]), 2: list(axes[1])}
  for case, kind, param in panels:
    ax = slots[case].pop(0)
    ax.axis('on')
    d = df[(df['case'] == case) & (df['oscillator'] == kind) & (df['parameter'] == param)]
    for k, lab in enumerate(labels):
      for off, stage in ((-0.18, 'initial'), (0.18, 'final')):
        v = d.loc[(d['scheme'] == lab) & (d['stage'] == stage), 'rel_err_pct'].to_numpy()
        if not v.size:
          continue
        bp = ax.boxplot([np.clip(v, a.ymin / 10, None)], positions=[k + off], widths=0.32, showmeans=True,
                        patch_artist=True, flierprops=dict(markersize=2), medianprops=dict(color='k'))
        bp['boxes'][0].set_facecolor(COLORS[stage])
    ax.set_yscale('log')
    ax.set_ylim(bottom=a.ymin)
    ax.set_xticks(range(len(labels)), [l.replace('Noisy ', '') for l in labels], fontsize=8)
    ax.set_title(f'Case {case}: ' + LABELS[param] + (' (TO1)' if kind == 'before' and case == 2 else ''))
  for row in axes:
    row[0].set_ylabel(r'$|p - p_{\mathrm{ref}}| / |p_{\mathrm{ref}}|$ (%)')
  handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[s], ec='k') for s in COLORS]
  fig.legend(handles, ['initial guess', 'after TRF'], loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=False)
  fig.tight_layout()

  a.output_dir.mkdir(parents=True, exist_ok=True)
  stem = a.output_dir / 'trf_init_vs_final'
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200)
  df.to_csv(f'{stem}.csv', index=False)
  med = df.groupby(['case', 'oscillator', 'parameter', 'scheme', 'stage'], sort=False)['rel_err_pct'].median().unstack('stage')
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    med.round(4).to_excel(xl, sheet_name='medians')
    for case, kind, param in panels:
      d = df[(df['case'] == case) & (df['oscillator'] == kind) & (df['parameter'] == param)]
      cols = {f'{lab} {stage}': d.loc[(d['scheme'] == lab) & (d['stage'] == stage), 'rel_err_pct'].reset_index(drop=True)
              for lab in labels for stage in ('initial', 'final')}
      pd.concat(cols, axis=1).to_excel(xl, sheet_name=f'case{case} {kind} {param}'[:31], index=False)
  print(med.round(2).to_string())
  print(f'Wrote {stem}.{{csv,xlsx,png,pdf}}')


if __name__ == '__main__':
  main()
