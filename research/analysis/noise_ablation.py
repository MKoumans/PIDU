"""Noise-profile ablation of PIDU (use case 2): v1 no noise, v2 white noise only, v3 full noise profile.

Reads the loss logs `<case dir>/runs/loss_PIDU_<seed>_<trail>.txt` and the experimental-set exports
`<case dir>/outputs/loss_PIDU_<seed>_<trail>/test_exp`, and writes to `<case dir>/figures/`:
  usecase2_noise_ablation_origin.xlsx  one sheet per split (train, val, test, exp): epoch, every seed, mean/std/median/min/max
  usecase2_noise_ablation_summary.csv  final losses (mean of the last 10 epochs) and experimental MAPE, mean ± std over seeds
  usecase2_noise_ablation.png          L_num (val) and L_exp, mean ± std over seeds

Each variant is scored on its own val/test set (v1 clean, v2 white noise, v3 full profile); only L_exp is on a common set.

    PIDU_USECASE=2 python -m research.analysis.noise_ablation [--trails 3 2 4] [--seeds 0 1 ... 7]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT, case_dir
from research.analysis import metrics as fm
from research.analysis.loss_comparison import write_origin

VARIANTS = ('v1 no noise', 'v2 white noise', 'v3 full profile')
SPLITS = ('train', 'val', 'test', 'exp')
EXP_DATASET = ROOT / 'data/datasets/usecase2/case2_experimental.npz'


def load_log(path: Path) -> dict[str, np.ndarray]:
  """Per-epoch mean loss of each split from a run log (CSV after the 'dataset,' header line)."""
  with open(path) as f:
    skip = next(i for i, line in enumerate(f) if line.startswith('dataset,'))
  df = pd.read_csv(path, skiprows=skip)
  return {s: df[df['dataset'] == s].groupby('epoch')['loss'].mean().to_numpy() for s in SPLITS if (df['dataset'] == s).any()}


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--trails', type=int, nargs=3, default=[3, 2, 4],
                  help='trail ids of v1, v2, v3 (all full precision; trail 4 = the full-precision runs of the full noise model)')
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  ap.add_argument('--tol', type=float, default=0.2, help='relative w0 tolerance for a matched oscillator')
  a = ap.parse_args()

  cdir = case_dir(2)
  out = cdir / 'figures'
  out.mkdir(parents=True, exist_ok=True)

  data, used, rows = {}, {}, []
  for name, trail in zip(VARIANTS, a.trails):
    logs = [load_log(cdir / 'runs' / f'loss_PIDU_{s}_{trail:03d}.txt') for s in a.seeds]
    n = min(len(l['train']) for l in logs)
    data[name] = {s: np.array([l[s][:n] for l in logs]) for s in SPLITS if all(s in l for l in logs)}
    used[name] = a.seeds

    res = [fm.network_result(cdir / 'outputs' / f'loss_PIDU_{s}_{trail:03d}' / 'test_exp', EXP_DATASET, a.tol,
                             ('system1', 'system2')) for s in a.seeds]
    mape = np.array([np.nanmean(r.mape_per_spectrum) for r in res])
    prec = np.array([r.tp / r.n_pred for r in res])
    rec = np.array([r.tp / r.n_gt for r in res])
    row = dict(variant=name, trail=trail, n_seeds=len(a.seeds), epochs=n)
    for s, y in data[name].items():
      last = y[:, -10:].mean(axis=1)
      row[f'{s}_final_mean'], row[f'{s}_final_std'] = last.mean(), last.std()
    row.update(exp_mape_mean=mape.mean(), exp_mape_std=mape.std(), exp_precision_mean=prec.mean(),
               exp_precision_std=prec.std(), exp_recall_mean=rec.mean(), exp_recall_std=rec.std())
    rows.append(row)

  write_origin(data, used, out / 'usecase2_noise_ablation_origin.xlsx')
  summary = pd.DataFrame(rows)
  summary.to_csv(out / 'usecase2_noise_ablation_summary.csv', index=False)

  fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
  for (name, d), color in zip(data.items(), ('C0', 'C1', 'C2')):
    for ax, (split, title) in zip(axes, (('val', r'$\mathcal{L}_{num}$ (validation)'), ('exp', r'$\mathcal{L}_{exp}$ (experimental)'))):
      m, sd = d[split].mean(0), d[split].std(0)
      x = np.arange(len(m))
      ax.plot(x, m, color=color, label=name)
      ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.2)
      ax.set_title(title)
  for ax in axes:
    ax.set_yscale('log')
    ax.set_ylim(1e1, 1e6)
    ax.set_xlabel('epoch')
  axes[0].set_ylabel('loss')
  axes[0].legend()
  fig.tight_layout()
  fig.savefig(out / 'usecase2_noise_ablation.png', dpi=200)

  print(summary.to_string(index=False))
  print(f'Wrote {out}/usecase2_noise_ablation_{{origin.xlsx,summary.csv}} and usecase2_noise_ablation.png')


if __name__ == '__main__':
  main()
