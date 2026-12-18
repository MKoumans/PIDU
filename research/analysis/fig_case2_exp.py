"""Case 2 figure: (a) train and experimental loss of CNN, DU and PIDU; (b) experimental MAPE per seed with TRF references.

(a) mean ± std over seeds of the per-epoch train and experimental loss (`<case dir>/runs/loss_<M>_<seed>_<trail>.txt`).
(b) MAPE on the experimental set of every seed (mean ± std in the xlsx/printout), from `<case dir>/outputs/loss_<M>_<seed>[_best]_<trail>/test_exp`
    (--checkpoint best: the best-validation checkpoint, last: the final model), with
    horizontal lines for TRF (random) and TRF (noisy ±5/10/20 %) from `loss_lma_{random,noisy,noisy10,noisy20}`.

Writes `<case dir>/figures/usecase2_exp_comparison_t<trail>_<checkpoint>.{png,pdf,xlsx}` (xlsx: sheets loss, mape, trf).

    PIDU_USECASE=2 python -m research.analysis.fig_case2_exp [--trail 1] [--checkpoint best] [--seeds 0 ... 7]
    PIDU_USECASE=2 python -m research.analysis.fig_case2_exp --trail 1 --panel-b checkpoint   # (b): best vs last
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT, case_dir
from research.analysis import metrics as fm
from research.analysis.noise_ablation import load_log

COLORS = {'CNN': '#3BA39C', 'DU': '#E5B13A', 'PIDU': '#4C7BC0'}
TRF_RUNS = (('random', 'TRF (random)', ':'), ('noisy20', 'TRF (noisy ±20%)', (0, (5, 1))),
            ('noisy10', 'TRF (noisy ±10%)', '--'), ('noisy', 'TRF (noisy ±5%)', '-.'))
EXP_DATASET = ROOT / 'data/datasets/usecase2/case2_experimental.npz'
SYSTEMS = ('system1', 'system2')


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--trail', type=int, default=1)
  ap.add_argument('--checkpoint', choices=['last', 'best'], default='last')
  ap.add_argument('--panel-b', choices=['model', 'checkpoint'], default='model', dest='panel_b',
                  help="(b) x-axis: the models (of --checkpoint), or best-validation vs final checkpoint")
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  ap.add_argument('--tol', type=float, default=0.2, help='relative w0 tolerance for a matched oscillator')
  a = ap.parse_args()

  cdir = case_dir(2)
  out = cdir / 'figures'
  out.mkdir(parents=True, exist_ok=True)
  tag = f'{a.trail:03d}'
  run = (lambda m, s: f'loss_{m}_{s}_best_{tag}') if a.checkpoint == 'best' else (lambda m, s: f'loss_{m}_{s}_{tag}')

  fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})
  loss_cols, mape_rows = {}, []

  # (a) train and experimental loss, mean ± std over seeds
  for model, color in COLORS.items():
    logs = [load_log(cdir / 'runs' / f'loss_{model}_{s}_{tag}.txt') for s in a.seeds]
    for split, marker, face in (('train', 'o', color), ('exp', 's', 'white')):
      y = np.array([l[split] for l in logs])
      mu, sd = y.mean(0), y.std(0)
      x = np.arange(len(mu))
      loss_cols.setdefault('epoch', x)
      loss_cols[f'{model} {split} mean'], loss_cols[f'{model} {split} std'] = mu, sd
      label = f'{model} ({"train" if split == "train" else "experimental"})'
      ax_a.plot(x, mu, color=color, marker=marker, markevery=10, mfc=face, ms=5, label=label)
      ax_a.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15)
  ax_a.set_yscale('log')
  ax_a.set_ylim(1e1, 1e6)
  ax_a.set_xlabel('Epoch')
  ax_a.set_ylabel('Loss')
  ax_a.legend(fontsize=8, ncol=2, loc='lower left')
  ax_a.text(0.97, 0.95, '(a)', transform=ax_a.transAxes, ha='right', va='top', fontsize=12)

  # (b) experimental MAPE per seed: grouped by model (--panel-b model, of --checkpoint) or by checkpoint
  # (--panel-b checkpoint: best-validation and final model side by side, the two of one seed joined by a line)
  def exp_mape(folder):
    r = fm.network_result(cdir / 'outputs' / folder / 'test_exp', EXP_DATASET, a.tol, SYSTEMS)
    return np.nanmean(r.mape_per_spectrum), r.tp / r.n_pred, r.tp / r.n_gt

  folders = {'best': lambda m, s: f'loss_{m}_{s}_best_{tag}', 'last': lambda m, s: f'loss_{m}_{s}_{tag}'}
  rng = np.random.default_rng(0)
  if a.panel_b == 'model':
    for k, (model, color) in enumerate(COLORS.items()):
      v = []
      for s in a.seeds:
        mape, prec, rec = exp_mape(run(model, s))
        v.append(mape)
        mape_rows.append(dict(model=model, checkpoint=a.checkpoint, seed=s, mape=mape, precision=prec, recall=rec))
      ax_b.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, color=color, edgecolor='k', lw=0.5, zorder=3, s=30)
    xticks, xlim = (range(len(COLORS)), list(COLORS)), (-0.5, 2.5)
  else:
    groups = ('best', 'last')
    for k, (model, color) in enumerate(COLORS.items()):
      offset = (k - 1) * 0.25
      for s in a.seeds:
        ys = []
        for g, ckpt in enumerate(groups):
          mape, prec, rec = exp_mape(folders[ckpt](model, s))
          ys.append(mape)
          mape_rows.append(dict(model=model, checkpoint=ckpt, seed=s, mape=mape, precision=prec, recall=rec))
        xs = [g + offset + rng.uniform(-0.04, 0.04) for g in range(len(groups))]
        ax_b.plot(xs, ys, color=color, lw=0.6, alpha=0.6, zorder=2)
        ax_b.scatter(xs, ys, color=color, edgecolor='k', lw=0.5, zorder=3, s=30, label=model if s == a.seeds[0] else None)
    ax_b.legend(fontsize=8, loc='lower center', ncol=3, frameon=False)
    xticks, xlim = (range(len(groups)), ['Best (val)', 'Last (epoch)']), (-0.5, 1.5)

  trf_rows = []
  for folder, label, ls in TRF_RUNS:
    split = next(iter(sorted((cdir / 'outputs' / f'loss_lma_{folder}').glob('test_*/gt.xlsx'))), None)
    if split is None:
      raise SystemExit(f'Missing TRF run loss_lma_{folder} (no test_*/gt.xlsx); download it with: python -m pidu.hub download --what lma')
    m = np.asarray(fm.trf_result(split.parent, a.tol).mape_per_spectrum)
    trf_rows.append(dict(method=label, mape_mean=np.nanmean(m), mape_std=np.nanstd(m), n_spectra=len(m)))
    ax_b.axhline(np.nanmean(m), color='grey', ls=ls, lw=1)
    ax_b.text(xlim[1] - 0.05, np.nanmean(m), label, fontsize=7, va='bottom', ha='right', color='dimgrey')
  ax_b.set_xticks(*xticks)
  ax_b.set_xlim(*xlim)
  ax_b.set_ylim(0, None)
  ax_b.set_ylabel('MAPE (%), experimental data')
  ax_b.grid(axis='y', alpha=0.3)
  ax_b.text(0.03, 0.95, '(b)', transform=ax_b.transAxes, va='top', fontsize=12)
  fig.tight_layout()

  stem = out / (f'usecase2_exp_comparison_t{a.trail:02d}_' + (a.checkpoint if a.panel_b == 'model' else 'best_vs_last'))
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200)
  mape = pd.DataFrame(mape_rows)
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    pd.DataFrame(loss_cols).to_excel(xl, sheet_name='loss', index=False)
    mape.to_excel(xl, sheet_name='mape', index=False)
    pd.DataFrame(trf_rows).to_excel(xl, sheet_name='trf', index=False)
  print(mape.groupby(['model', 'checkpoint'])[['mape', 'precision', 'recall']].agg(['mean', 'std']).round(3).to_string())
  print(pd.DataFrame(trf_rows).round(2).to_string(index=False))
  print(f'Wrote {stem}.{{png,pdf,xlsx}}')


if __name__ == '__main__':
  main()
