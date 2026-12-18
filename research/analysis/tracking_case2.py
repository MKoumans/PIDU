"""Case 2 parameter tracking (Fig. S11): soft mode TO1 (w0, wp, gamma) over the 75 measured spectra for the manual
fit, TRF (noisy ±5 %) and the networks (mean ± std over seeds, plus every seed in the xlsx).

TO1 is stored with the system parameters (columns w0_before, wp_before, g_before of sheet system1). The spectra are
ordered by temperature; the temperatures themselves are not in the repository, so the x-axis is the spectrum index.

Writes `<case dir>/figures/usecase2_tracking_TO1_t<trail>_<checkpoint>.{png,pdf,xlsx}` (xlsx: one sheet per parameter).

    PIDU_USECASE=2 python -m research.analysis.tracking_case2 --trail 1 --checkpoint best [--seeds 0 ... 7]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT, case_dir
from research.analysis.metrics import load_gt

EXP_DATASET = ROOT / 'data/datasets/usecase2/case2_experimental.npz'
PARAMS = {'w0': ('w0_before', 5, r'$\omega_0$ (cm$^{-1}$)'), 'wp': ('wp_before', 6, r'$\omega_p$ (cm$^{-1}$)'),
          'g': ('g_before', 7, r'$\gamma$ (cm$^{-1}$)')}
TRF = {'TRF (noisy ±5%)': 'loss_lma_noisy'}
STYLE = {'Manual fit': dict(color='#6AA84F', marker='o'), 'TRF (noisy ±5%)': dict(color='#2E8B8B', marker='^'),
         'CNN': dict(color='#3BA39C', marker='s'), 'DU': dict(color='#E5B13A', marker='o'), 'PIDU': dict(color='#4C7BC0', marker='D')}


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--trail', type=int, default=1)
  ap.add_argument('--checkpoint', choices=['last', 'best'], default='last')
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  ap.add_argument('--models', nargs='+', default=['DU', 'PIDU'], help='networks to track (CNN DU PIDU)')
  a = ap.parse_args()

  cdir = case_dir(2)
  ref = load_gt(EXP_DATASET, 'system1')[0]
  n = len(ref)
  series = {p: {'spectrum': np.arange(n), 'Manual fit': ref[:, col]} for p, (_, col, _) in PARAMS.items()}

  for label, folder in TRF.items():
    f = next(iter(sorted((cdir / 'outputs' / folder).glob('test_*/last_unfold.xlsx'))), None)
    if f is None:
      raise SystemExit(f'Missing TRF run {cdir / "outputs" / folder}; download it with: python -m pidu.hub download --what lma --usecase 2')
    d = pd.read_excel(f, sheet_name='system1', index_col=0)
    for p, (name, _, _) in PARAMS.items():
      series[p][label] = d[name].to_numpy()[:n]

  for model in a.models:
    per_seed = {p: [] for p in PARAMS}
    for s in a.seeds:
      run = f'loss_{model}_{s}_best_{a.trail:03d}' if a.checkpoint == 'best' else f'loss_{model}_{s}_{a.trail:03d}'
      f = cdir / 'outputs' / run / 'test_exp' / 'last_unfold.xlsx'
      if not f.exists():
        raise SystemExit(f'Missing network run {f}; download it with: python -m pidu.hub download --what runs --usecase 2')
      d = pd.read_excel(f, sheet_name='system1', index_col=0)
      for p, (name, _, _) in PARAMS.items():
        per_seed[p].append(d[name].to_numpy()[:n])
        series[p][f'{model} seed {s}'] = per_seed[p][-1]
    for p in PARAMS:
      y = np.array(per_seed[p])
      series[p][f'{model} mean'], series[p][f'{model} std'] = y.mean(0), y.std(0)

  stem = cdir / 'figures' / f'usecase2_tracking_TO1_t{a.trail:02d}_{a.checkpoint}'
  stem.parent.mkdir(parents=True, exist_ok=True)
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    for p in PARAMS:
      pd.DataFrame(series[p]).to_excel(xl, sheet_name=p, index=False)

  fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
  for ax, (p, (_, _, ylabel)) in zip(axes, PARAMS.items()):
    x = series[p]['spectrum']
    for label in ['Manual fit', *TRF]:
      ax.plot(x, series[p][label], ms=3, lw=1, label=label, **STYLE[label])
    for model in a.models:
      m, sd = series[p][f'{model} mean'], series[p][f'{model} std']
      ax.plot(x, m, ms=3, lw=1, label=f'{model} (mean)', **STYLE[model])
      ax.fill_between(x, m - sd, m + sd, color=STYLE[model]['color'], alpha=0.2)
    lo, hi = np.nanpercentile(np.concatenate([series[p]['Manual fit'], *(series[p][f'{m} mean'] for m in a.models)]), [0, 100])
    pad = 0.3 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel('Spectrum (ordered by temperature)')
    ax.set_ylabel(ylabel)
  axes[0].legend(fontsize=7)
  for ax, tag in zip(axes, 'abc'):
    ax.text(0.03, 0.95, f'({tag})', transform=ax.transAxes, va='top')
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200)

  rows = []
  for p in PARAMS:
    for label in [*TRF, *(f'{m} mean' for m in a.models)]:
      e = np.abs(series[p][label] - series[p]['Manual fit']) / np.abs(series[p]['Manual fit'])
      rows.append(dict(parameter=p, method=label, median_rel_dev_pct=100 * np.nanmedian(e)))
  print(pd.DataFrame(rows).pivot(index='method', columns='parameter', values='median_rel_dev_pct').round(2).to_string())
  print(f'Wrote {stem}.{{png,pdf,xlsx}}')


if __name__ == '__main__':
  main()
