"""Error distributions of the estimated parameters (Fig. S10 / S11): |pred - ref| of eps_inf, w0, wp and gamma for
TRF (unit, random, noisy ±5/10/20 %), CNN, DU and PIDU, on the Case 1 test set or the Case 2 experimental set.

Pairing as in research/analysis/metrics.py: TRF oscillators by slot (already matched to the reference), network
oscillators by rank (k-th prediction <-> k-th reference oscillator); every pair in which both are present is kept,
with a column `tp` (|w0_pred - w0_ref| <= tol * w0_ref). eps_inf is left out for Case 2, where it is fixed to the
reference fit. Network errors are pooled over the seeds.

The oscillator stored with the system parameters (columns w0/wp/g_before; in Case 2 the soft mode TO1) is
included as oscillator 'TO1' (Case 2) or 'before' (Case 1); grid oscillators as 'grid'.

Writes `<case dir>/figures/usecase<N>_error_distributions.{csv,xlsx,png,pdf}`: the long table (method, seed,
spectrum, oscillator, parameter, abs_err, rel_err_pct, tp), one xlsx sheet per parameter with one column per method (for
Origin box plots), and a draft figure (log box plots).

    PIDU_USECASE=1 python -m research.analysis.error_distributions --usecase 1
    PIDU_USECASE=2 python -m research.analysis.error_distributions --usecase 2 --trail 1 --checkpoint best
    ... --methods 'TRF (noisy ±5%)' CNN DU PIDU    # subset, written as usecase<N>_error_distributions_selection.*
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT, case_dir
from research.analysis.metrics import N_SYS, OSC_CAP, load_gt

DATASET = {1: ROOT / 'data/datasets/usecase1/case1_test_n2_10_nwsn.npz',
           2: ROOT / 'data/datasets/usecase2/case2_experimental.npz'}
SPLIT = {1: 'test_test', 2: 'test_exp'}
EPS_INF = 2  # column of eps_inf among the 11 system parameters
BEFORE = slice(5, 8)  # (w0, wp, g) of the oscillator stored with the system parameters (Case 2: soft mode TO1)
TRF = [('baseline', 'TRF (unit)'), ('random', 'TRF (random)'), ('noisy20', 'TRF (noisy ±20%)'),
       ('noisy10', 'TRF (noisy ±10%)'), ('noisy', 'TRF (noisy ±5%)')]
NETS = ('CNN', 'DU', 'PIDU')
OSC = ('w0', 'wp', 'g')
LABELS = {'eps_inf': r'$\epsilon_\infty$', 'w0': r'$\omega_0$', 'wp': r'$\omega_p$', 'g': r'$\gamma$'}


def _rows(method, seed, sys_pred, osc_pred, sys_ref, osc_ref, tol, with_eps):
  """Long-table rows of one method/seed: eps_inf (optional) and the (w0, wp, g) of every present pair."""
  rows = []
  for i in range(len(sys_ref)):
    if with_eps and sys_ref[i, EPS_INF] != 0 and np.isfinite(sys_pred[i, EPS_INF]):
      e = abs(sys_pred[i, EPS_INF] - sys_ref[i, EPS_INF])
      rows.append((method, seed, i, 'system', 'eps_inf', e, 100 * e / abs(sys_ref[i, EPS_INF]), True))
    pairs = []
    if sys_ref[i, BEFORE.start] > 0 and np.isfinite(sys_pred[i, BEFORE]).all():  # oscillator among the system parameters
      pairs.append(('TO1' if with_eps is False else 'before', sys_pred[i, BEFORE], sys_ref[i, BEFORE]))
    p, g = osc_pred[i], osc_ref[i]
    pairs += [('grid', p[j], g[j]) for j in range(min(len(p), len(g)))]
    for kind, pj, gj in pairs:
      tp = bool(abs(pj[0] - gj[0]) <= tol * abs(gj[0]))
      for c, name in enumerate(OSC):
        e = abs(pj[c] - gj[c])
        rows.append((method, seed, i, kind, name, e, 100 * e / abs(gj[c]), tp))
  return rows


def trf_rows(split_dir: Path, method: str, tol: float, with_eps: bool):
  gt = pd.read_excel(split_dir / 'gt.xlsx', index_col=0).to_numpy(float)
  out = pd.read_excel(split_dir / 'output.xlsx', index_col=0).to_numpy(float)
  osc_pred, osc_ref = [], []
  for i in range(len(gt)):
    g = gt[i, N_SYS:].reshape(-1, 3)
    p = out[i, N_SYS:].reshape(-1, 3)
    both = (g[:, 0] > 0) & (np.abs(p) > 0).any(axis=1) & np.isfinite(p).all(axis=1)
    osc_pred.append(p[both]); osc_ref.append(g[both])
  return _rows(method, 0, out[:, :N_SYS], osc_pred, gt[:, :N_SYS], osc_ref, tol, with_eps)


def net_rows(split_dir: Path, method: str, seed: int, dataset: Path, tol: float, with_eps: bool):
  sys_ref, osc_ref = load_gt(dataset, 'system1')
  lu = pd.read_excel(split_dir / 'last_unfold.xlsx', sheet_name='system1', index_col=0).to_numpy(float)
  osc_pred = []
  for i in range(len(lu)):
    p = lu[i, N_SYS:].reshape(-1, 3)
    osc_pred.append(p[~np.isnan(p).any(axis=1)])
  return _rows(method, seed, lu[:, :N_SYS], osc_pred, sys_ref, [o[:OSC_CAP] for o in osc_ref], tol, with_eps)


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--usecase', type=int, choices=[1, 2], required=True)
  ap.add_argument('--trail', type=int, default=1)
  ap.add_argument('--checkpoint', choices=['last', 'best'], default='last')
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  ap.add_argument('--tol', type=float, default=0.2)
  ap.add_argument('--methods', nargs='+', default=None,
                  help="methods to include, e.g. 'TRF (noisy ±5%%)' CNN DU PIDU (default: all)")
  a = ap.parse_args()

  cdir = case_dir(a.usecase)
  with_eps = a.usecase == 1
  rows = []
  wanted = lambda label: a.methods is None or label in a.methods
  for folder, label in TRF:
    if not wanted(label):
      continue
    run = cdir / 'outputs' / f'loss_lma_{folder}'
    split = next(iter(sorted(run.glob('test_*/gt.xlsx'))), None)
    if split is None:
      raise SystemExit(f'Missing TRF run {run} (no test_*/gt.xlsx); download it with: python -m pidu.hub download --what lma')
    rows += trf_rows(split.parent, label, a.tol, with_eps)
  for model in NETS:
    if not wanted(model):
      continue
    for s in a.seeds:
      name = f'loss_{model}_{s}_best_{a.trail:03d}' if a.checkpoint == 'best' else f'loss_{model}_{s}_{a.trail:03d}'
      split = cdir / 'outputs' / name / SPLIT[a.usecase]
      if not (split / 'last_unfold.xlsx').exists():
        raise SystemExit(f'Missing network run {split}/last_unfold.xlsx; download it with: python -m pidu.hub download --what runs')
      rows += net_rows(split, model, s, DATASET[a.usecase], a.tol, with_eps)

  df = pd.DataFrame(rows, columns=['method', 'seed', 'spectrum', 'oscillator', 'parameter', 'abs_err', 'rel_err_pct', 'tp'])
  out = cdir / 'figures'
  out.mkdir(parents=True, exist_ok=True)
  stem = out / (f'usecase{a.usecase}_error_distributions' + ('' if a.methods is None else '_selection'))
  df.to_csv(f'{stem}.csv', index=False)
  params = [p for p in ('eps_inf', *OSC) if p in set(df['parameter'])]
  methods = list(dict.fromkeys(df['method']))
  with pd.ExcelWriter(f'{stem}.xlsx') as xl:
    for p in params:
      d = df[df['parameter'] == p]
      pd.concat({m: d.loc[d['method'] == m, 'abs_err'].reset_index(drop=True) for m in methods}, axis=1) \
        .to_excel(xl, sheet_name=f'{p} abs', index=False)
    summary = df.groupby(['oscillator', 'parameter', 'method'], sort=False)['abs_err'].describe(percentiles=[0.25, 0.5, 0.75])
    summary.to_excel(xl, sheet_name='summary')

  # one panel per (oscillator kind, parameter); eps_inf in the first row
  kinds = list(dict.fromkeys(df.loc[df['parameter'] != 'eps_inf', 'oscillator']))
  panels = ([('system', 'eps_inf')] if 'eps_inf' in params else []) + [(k, p) for k in kinds for p in OSC]
  ncol = 4 if 'eps_inf' in params else 3
  nrow = int(np.ceil(len(panels) / ncol))
  fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 3.0 * nrow), squeeze=False)
  for ax, (kind, p) in zip(axes.flat, panels):
    d = df[(df['parameter'] == p) & (df['oscillator'] == kind)]
    data = [np.clip(d.loc[d['method'] == m, 'abs_err'].to_numpy(), 1e-6, None) for m in methods]
    ax.boxplot(data, showmeans=True, flierprops=dict(markersize=2))
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 1e2)
    ax.set_xticks(range(1, len(methods) + 1), [str(i + 1) for i in range(len(methods))])
    ax.set_title(LABELS[p] + ('' if kind in ('system', 'grid') and len(kinds) == 1 else f' ({kind})'))
  for ax in axes.flat[len(panels):]:
    ax.axis('off')
  for row in axes:
    row[0].set_ylabel('|pred - ref|')
  fig.text(0.5, -0.01, '   '.join(f'({i + 1}) {m}' for i, m in enumerate(methods)), ha='center', fontsize=7)
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
  print(df.groupby(['oscillator', 'parameter', 'method'], sort=False)['rel_err_pct'].median().unstack([0, 1]).round(2).to_string())
  print(f'Wrote {stem}.{{csv,xlsx,png,pdf}}')


if __name__ == '__main__':
  main()
