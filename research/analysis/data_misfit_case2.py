"""Case 2 data misfit: how well each method's parameters reproduce the measured spectra.

Re-simulates the fitted parameters of every method with the same forward model, channel masks and
system-specific fixed parameters as the TRF baseline (pidu.baselines.lma), and compares with the
measured (experimental) spectra. Reported per channel (system1, system2_0, system2_1, ...):

  mse    mean squared residual over the masked wavenumbers
  cost   0.5 * sum of squared residuals over all channels (the quantity TRF minimises)

No measurement uncertainty is available, so this is an unweighted sum of squares (chi^2 with sigma = 1).

Methods: the expert reference (gt), TRF runs (`loss_lma_<scheme>`), and the networks
(`loss_<M>_<seed>[_best]_<trail>/test_exp`).

    PIDU_USECASE=2 python -m research.analysis.data_misfit_case2 [--trail 1] [--checkpoint last] [--seeds 0 ... 7]

Writes `<case dir>/figures/usecase2_data_misfit_t<trail>_<checkpoint>.xlsx` (sheets: per_sample, summary).
"""

import argparse
import functools

import numpy as np
import pandas as pd
import torch

from pidu.paths import case_dir

# The experimental dataset was pickled with CUDA tensors: map them to the CPU so this runs on a login node.
torch.load = functools.partial(torch.load, map_location='cpu')

from pidu.baselines.lma import TmMethodWrapper, _build_tmm, _compute_system_overrides  # noqa: E402
from pidu.data.preprocess import channel_mask, channel_order, select_noised, wn_mask  # noqa: E402
from pidu.data.simulation import load_sim_ds  # noqa: E402
from pidu.data.utils import pt2np  # noqa: E402
from pidu.model.utils import create_masks_p  # noqa: E402

EXP_DATASET = 'usecase2/case2_experimental'  # relative to DATASETS_DIR
TRF_RUNS = ('random', 'noisy', 'noisy10', 'noisy20')
MODELS = ('CNN', 'DU', 'PIDU')
N_SYS = 11


def _param_vector(row: pd.Series) -> np.ndarray:
  """System parameters + oscillator triplets; NaN (absent / failed) -> 0, which a zero-strength oscillator ignores."""
  v = row.to_numpy(float)
  return np.nan_to_num(v, nan=0.0)


def _load_params(path, sheet='system1'):
  return pd.read_excel(path, sheet_name=sheet, index_col=0)


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--trail', type=int, default=1)
  ap.add_argument('--checkpoint', choices=['last', 'best'], default='last')
  ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
  a = ap.parse_args()

  cdir = case_dir(2)
  tag = f'{a.trail:03d}'
  suffix = '_best' if a.checkpoint == 'best' else ''

  ds = load_sim_ds(EXP_DATASET, y_return_mode='noised', device='cpu')
  model = TmMethodWrapper(_build_tmm(ds, 'numpy'), backend='numpy')

  # Parameter tables per method, indexed by sample index.
  methods = {}
  gt_path = cdir / 'outputs' / f'loss_lma_{TRF_RUNS[0]}' / 'test_case2_experimental' / 'gt.xlsx'
  for scheme in TRF_RUNS:
    p = cdir / 'outputs' / f'loss_lma_{scheme}' / 'test_case2_experimental' / 'output.xlsx'
    if p.exists():
      methods[f'TRF ({scheme})'] = _load_params(p)
  for m in MODELS:
    for s in a.seeds:
      p = cdir / 'outputs' / f'loss_{m}_{s}{suffix}_{tag}' / 'test_exp' / 'last_unfold.xlsx'
      if p.exists():
        methods[f'{m}/{s}'] = _load_params(p)

  rows = []
  for idx in range(len(ds)):
    wn, x_sys, x_osc, y, sample_idx = ds[idx]
    y = select_noised(y, ds.y_return_mode)
    (x_sys_init, x_sys_tr), (x_osc_init, x_osc_tr) = x_sys, x_osc
    p_true = torch.cat([x_sys_tr['system1'], x_osc_tr['system1'][..., -3:].flatten(1)], dim=1)
    mask = create_masks_p(2, n_layers=1, n_sys_pars=x_sys_init, n_osc_pars=x_osc_init, dv='cpu')
    model.set_overrides(_compute_system_overrides(model.system_names, x_sys_tr, mask))

    wn_np = {k: np.asarray(pt2np(v), dtype=float).reshape(-1) for k, v in wn.items()}
    masks = {k: pt2np(wn_mask(torch.as_tensor(v), k)).astype(bool) for k, v in wn_np.items()}
    keys = channel_order(model.system_names, y)
    y_meas = {k: np.asarray(pt2np(y[k]), dtype=float).reshape(-1) for k in keys}

    def misfit(params):
      sim = model.channels(wn_np, params.reshape(1, -1))
      out, ssr = {}, 0.0
      for k in keys:
        m = channel_mask(masks, k)
        r = np.asarray(pt2np(sim[k]), dtype=float).reshape(-1)[m] - y_meas[k][m]
        out[f'mse {k}'] = float(np.mean(r ** 2))
        ssr += float(np.sum(r ** 2))
      out['cost'] = 0.5 * ssr
      return out

    rows.append({'method': 'Expert', 'sample': int(sample_idx), **misfit(pt2np(p_true).ravel())})
    for name, table in methods.items():
      key = f'sample_{int(sample_idx):03d}'
      if key not in table.index:
        continue
      rows.append({'method': name, 'sample': int(sample_idx), **misfit(_param_vector(table.loc[key]))})

  per_sample = pd.DataFrame(rows)
  per_sample['group'] = per_sample['method'].str.split('/').str[0]
  cols = [c for c in per_sample.columns if c.startswith('mse') or c == 'cost']
  # Networks: mean over samples per seed, then mean ± std over seeds; others: mean over samples.
  by_run = per_sample.groupby(['group', 'method'])[cols].mean()
  summary = by_run.groupby('group').agg(['mean', 'std'])
  median = per_sample.groupby('group')['cost'].median().rename(('cost', 'median (all samples)'))
  summary = summary.join(median)

  out = cdir / 'figures' / f'usecase2_data_misfit_t{tag}_{a.checkpoint}.xlsx'
  out.parent.mkdir(parents=True, exist_ok=True)
  with pd.ExcelWriter(out) as w:
    per_sample.to_excel(w, sheet_name='per_sample', index=False)
    summary.to_excel(w, sheet_name='summary')

  pd.set_option('display.width', 200)
  pd.set_option('display.float_format', '{:.4g}'.format)
  print(summary)
  print(f'\nWritten {out}')


if __name__ == '__main__':
  main()
