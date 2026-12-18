"""Animate how TRF and PIDU fit one spectrum, step by step."""
from __future__ import annotations

import argparse, os, re, sys, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence


def _preparse_usecase() -> int:
  p = argparse.ArgumentParser(add_help=False)
  p.add_argument('--usecase', type=int, default=int(os.environ.get('PIDU_USECASE', 2)))
  return p.parse_known_args()[0].usecase


os.environ['PIDU_USECASE'] = str(_preparse_usecase())
warnings.filterwarnings('ignore', category=RuntimeWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from PIL import Image
from torch.utils.data import DataLoader, Subset

from pidu.baselines.lma import LevenbergMarquardt, TmMethodWrapper, _build_tmm, _compute_system_overrides, _random_init_training
from pidu.config import usecase
from pidu.data.simulation import SimulationDatasetBatch, load_sim_ds, p_gen_usecase1, p_gen_usecase2
from pidu.data.utils import pt2np
from pidu.hub import dataset_file, released_checkpoint
from pidu.model.networks.io import load_checkpoint
from pidu.model.utils import create_masks_p
from pidu.paths import case_dir

TRF_SCHEMES = ('noisy', 'random', 'baseline', 'pidu')
DEFAULT_METHODS = ['TRF(noisy)', 'PIDU']
COLORS = {'TRF(noisy)': '#2a78d6', 'PIDU': '#eb6834', 'TRF(random)': '#1baf7a',
          'TRF(baseline)': '#4a3aa7', 'TRF(pidu)': '#e87ba4'}
INK, INK_MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
CHANNEL_LABELS = {'system1': 'reflectance', 'system2_0': 'Re t', 'system2_1': 'Im t'}
SIMULATED_TEST = {1: 'usecase1/case1_test_n2_10_nwsn', 2: 'usecase2/case2_test_n2_10_wsn'}
DEFAULT_DATASET = {1: SIMULATED_TEST[1], 2: 'usecase2/case2_experimental'}
DEFAULT_PARAMS = {1: ['w0_1', 'wp_1', 'g_1'], 2: ['w0_before', 'wp_before', 'g_before']}
NOISE_FACTOR = 0.2


@dataclass
class Sample:
  index: int
  wn: Dict[str, np.ndarray]
  y: Dict[str, np.ndarray]
  p_true: np.ndarray
  names: List[str]


@dataclass
class Trajectory:
  method: str
  p: np.ndarray
  y: Dict[str, np.ndarray]

  @property
  def n_steps(self) -> int:
    return self.p.shape[0]


def _system_of(channel: str, wn: Dict) -> str:
  return channel if channel in wn else channel.rsplit('_', 1)[0]


def resolve_dataset(name: Optional[str] = None) -> str:
  """Return `name` or the use-case default (falling back to the simulated test set if experimental is absent)."""
  if name is None:
    name = DEFAULT_DATASET[usecase]
    if not dataset_file(name, download_missing=False).exists() and name != SIMULATED_TEST[usecase]:
      print(f'[fit_evolution] {name} missing locally; using {SIMULATED_TEST[usecase]} instead.')
      name = SIMULATED_TEST[usecase]
  if not dataset_file(name).exists():
    raise SystemExit(f'Dataset {name} not found in {dataset_file(name, download_missing=False).parent}')
  return name


def load_dataset(name: str, device: str) -> SimulationDatasetBatch:
  return load_sim_ds(name, y_return_mode='noised', device=device)


def get_sample(dataset: SimulationDatasetBatch, index: int) -> Sample:
  wn, x_sys, x_osc, y, _ = dataset[index]
  p_true = pt2np(torch.cat([x_sys[1]['system1'], x_osc[1]['system1'][..., -3:].flatten(1)], dim=1)).ravel().astype(np.float64)
  names = list(dataset.col_names_sys['system1'])
  osc = p_true[len(names):].reshape(-1, 3)
  present = np.flatnonzero(np.any(osc != 0, axis=1))
  for s in range(osc.shape[0]):
    tag = f'_{np.searchsorted(present, s) + 1}' if s in present else f'_slot{s}'
    names += [a + tag for a in ('w0', 'wp', 'g')]
  return Sample(index, {ch: pt2np(wn[_system_of(ch, wn)]).ravel() for ch in y},
                {ch: pt2np(v).ravel() for ch, v in y.items()}, p_true, names)


def param_index(sample: Sample, name: str) -> int:
  if name in sample.names:
    return sample.names.index(name)
  valid = [n for n in sample.names if not re.search(r'_slot\d+$', n)]
  raise ValueError(f'Unknown parameter {name!r} for sample {sample.index}; choose from {valid} or <w0|wp|g>_slot<i>')


def load_pidu(checkpoint: Optional[Path], device: str):
  model = load_checkpoint(checkpoint or released_checkpoint(usecase, 'PIDU'), map_location=device)
  model.eval()
  return model


def run_pidu(model, dataset: SimulationDatasetBatch, indices: Sequence[int]) -> List[Trajectory]:
  """Run PIDU on `indices` and record parameters and simulated spectra at each unfold."""
  wn, x_sys, x_osc, y, _ = next(iter(DataLoader(Subset(dataset, list(indices)), batch_size=len(indices))))
  params, spectra = [], []
  mask, forward_system = model._mask, model._forward_system

  def record_mask(*args, **kwargs):
    out = mask(*args, **kwargs)
    params.append(torch.cat([out[1]['system1'][:, 0], out[2]['system1'][:, 0, ..., -3:].flatten(1)], dim=1))
    return out

  def record_forward(*args, **kwargs):
    out = forward_system(*args, **kwargs)
    spectra.append({ch: v[:, 0] for ch, v in out.items()})
    return out

  model._mask, model._forward_system = record_mask, record_forward
  try:
    with torch.no_grad():
      model(wn=wn, y=y, x_sys=x_sys, x_osc=x_osc)
  finally:
    del model._mask, model._forward_system

  p = pt2np(torch.stack(params, dim=1)).astype(np.float64)
  ys = {ch: pt2np(torch.stack([s[ch] for s in spectra], dim=1)).astype(np.float64) for ch in spectra[0]}
  return [Trajectory('PIDU', p[b], {ch: v[b] for ch, v in ys.items()}) for b in range(len(indices))]


def trf_problem(dataset: SimulationDatasetBatch, index: int):
  wn, (x_sys_init, x_sys_tr), (x_osc_init, x_osc_tr), y, _ = dataset[index]
  p_true = torch.cat([x_sys_tr['system1'], x_osc_tr['system1'][..., -3:].flatten(1)], dim=1)
  mask = create_masks_p(usecase, n_layers=1, n_sys_pars=x_sys_init, n_osc_pars=x_osc_init, dv=dataset.device)['system1']
  model = TmMethodWrapper(f=_build_tmm(dataset, 'numpy'), backend='numpy')
  model.set_overrides(_compute_system_overrides(model.system_names, x_sys_tr, {'system1': mask}))
  return model, wn, y, p_true, mask


def trf_init(scheme: str, p_true: torch.Tensor, mask: torch.Tensor, dataset: SimulationDatasetBatch,
             pidu_init: Optional[np.ndarray] = None) -> torch.Tensor:
  free = mask == 0
  if scheme == 'random':
    return _random_init_training(p_true, mask, {1: p_gen_usecase1, 2: p_gen_usecase2}[usecase], dataset.dtype, dataset.device)
  if scheme == 'noisy':
    return torch.where(free, p_true * (1.0 + (torch.rand_like(p_true) - 0.5) * NOISE_FACTOR), p_true)
  if scheme == 'baseline':
    return torch.where(free, torch.ones_like(p_true), p_true)
  if scheme == 'pidu':
    if pidu_init is None:
      raise ValueError("init 'pidu' needs PIDU's initial estimate")
    return torch.where(free, torch.as_tensor(pidu_init, dtype=p_true.dtype, device=p_true.device)[None], p_true)
  raise ValueError(f'Unknown init scheme {scheme!r}')


def run_trf(dataset: SimulationDatasetBatch, index: int, init: str = 'random', p_init: Optional[np.ndarray] = None,
            max_iter: int = 200, relative_bounds: Optional[bool] = None) -> Trajectory:
  model, wn, y, p_true, mask = trf_problem(dataset, index)
  initial = (torch.as_tensor(np.asarray(p_init).reshape(1, -1), dtype=p_true.dtype, device=p_true.device)
             if p_init is not None else trf_init(init, p_true, mask, dataset))
  lma = LevenbergMarquardt(wn=wn, model=model, method='trf', max_nfev=max_iter, dtype=dataset.dtype,
                           backend='numpy', all_osc=False,
                           bound_free_relative_50=(init != 'baseline' if relative_bounds is None else relative_bounds),
                           record_iterates=True)
  _, history = lma.fit(y, pt2np(initial), pt2np(p_true), pt2np(mask).astype(bool))
  p = history['iterates'].astype(np.float64)
  per_step = [model.channels(lma.wn, row[None]) for row in p]
  ys = {ch: np.stack([np.asarray(s[ch], dtype=np.float64).ravel() for s in per_step]) for ch in per_step[0]}
  return Trajectory(f'TRF({init})', p, ys)


def parse_methods(specs: Sequence[str]) -> List[str]:
  labels = []
  for part in (p.strip() for spec in specs for p in re.split(r'[|,]', spec) if p.strip()):
    if part.upper() == 'PIDU':
      label = 'PIDU'
    elif m := re.fullmatch(r'TRF(?:\((\w+)\))?', part, flags=re.IGNORECASE):
      scheme = (m.group(1) or 'noisy').lower()
      if scheme not in TRF_SCHEMES:
        raise ValueError(f'Unknown TRF scheme {scheme!r}; choose from {TRF_SCHEMES}')
      label = f'TRF({scheme})'
    else:
      raise ValueError(f'Unknown method {part!r}; use PIDU or TRF(<{"|".join(TRF_SCHEMES)}>)')
    if label not in labels:
      labels.append(label)
  return labels


def trf_scheme(method: str) -> str:
  return re.fullmatch(r'TRF\((\w+)\)', method).group(1)


def fit_evolution(method: str, dataset: SimulationDatasetBatch, index: int, p_init: Optional[np.ndarray] = None,
                  pidu_model=None, max_iter: int = 200) -> Trajectory:
  return run_methods(dataset, [index], [method], pidu_model=pidu_model, max_iter=max_iter, p_init=p_init)[0][method]


def run_methods(dataset: SimulationDatasetBatch, indices: Sequence[int], methods: Sequence[str], pidu_model=None,
                max_iter: int = 200, p_init: Optional[np.ndarray] = None, verbose: bool = False) -> List[Dict[str, Trajectory]]:
  methods = parse_methods(methods)
  needs_pidu = any(m in ('PIDU', 'TRF(pidu)') for m in methods)
  if needs_pidu and pidu_model is None:
    raise ValueError(f'{methods} needs a PIDU model')
  pidu = run_pidu(pidu_model, dataset, indices) if needs_pidu else [None] * len(indices)
  out = []
  for index, pidu_traj in zip(indices, pidu):
    trajs = {}
    for m in methods:
      if m == 'PIDU':
        trajs[m] = pidu_traj
      else:
        scheme, start = trf_scheme(m), p_init
        if start is None and scheme == 'pidu':
          _, _, _, p_true, mask = trf_problem(dataset, index)
          start = pt2np(trf_init('pidu', p_true, mask, dataset, pidu_traj.p[0])).ravel()
        trajs[m] = run_trf(dataset, index, init=scheme, p_init=start, max_iter=max_iter)
    if verbose:
      print(f'sample {index}: ' + ' | '.join(f'{m} {t.n_steps - 1} steps' for m, t in trajs.items()))
    out.append(trajs)
  return out


def method_slug(method: str) -> str:
  return re.sub(r'\W+', '_', method).strip('_')


def frame_steps(n_steps: int, max_frames: int = 20) -> np.ndarray:
  if n_steps <= max_frames:
    return np.arange(n_steps)
  for num in range(max_frames, 10 * n_steps):
    steps = np.unique(np.round(np.geomspace(1, n_steps, num)).astype(int) - 1)
    if steps.size >= max_frames:
      return steps
  return np.arange(n_steps)


def frame_durations(n_frames: int, frame_ms: int, hold_ms: int) -> List[int]:
  return [frame_ms] * (n_frames - 1) + [max(frame_ms, hold_ms)]


def _style(ax):
  ax.grid(True, color=GRID, lw=0.6)
  ax.set_axisbelow(True)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  for s in ('left', 'bottom'):
    ax.spines[s].set_color(INK_MUTED)
  ax.tick_params(colors=INK_MUTED, labelsize=8)


def _limits(anchor: np.ndarray, values: Sequence[np.ndarray], pad: float = 0.06, q: float = 0.02):
  bounds = [b for b in np.asarray(anchor, dtype=float).ravel() if np.isfinite(b)]
  for x in values:
    v = np.asarray(x, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size:
      bounds += list(np.quantile(v, [q, 1 - q]))
  lo, hi = (min(bounds), max(bounds)) if bounds else (0.0, 1.0)
  span = hi - lo if hi > lo else max(abs(lo), 1.0) * 0.1
  return lo - pad * span, hi + pad * span


class SpectrumPanel:
  def __init__(self, ax, sample: Sample, traj: Trajectory, channel: str, ylim):
    self.traj, self.channel = traj, channel
    wn = sample.wn[channel]
    _style(ax)
    ax.plot(wn, sample.y[channel], color=INK, lw=1.0, label='measured')
    (self.line,) = ax.plot(wn, traj.y[channel][0], color=COLORS[traj.method], lw=1.6, label=f'{traj.method} estimate')
    ax.set_xlim(wn.min(), wn.max()), ax.set_ylim(*ylim)

  def update(self, step: int):
    s = min(step, self.traj.n_steps - 1)
    self.line.set_ydata(self.traj.y[self.channel][s])
    return s


class ParamPanel:
  def __init__(self, ax, traj: Trajectory, idx: int, true: float, ylim):
    self.ax, self.traj, self.idx = ax, traj, idx
    _style(ax)
    ax.axhline(true, color=INK_MUTED, lw=1.0, ls='--', label='reference')
    (self.line,) = ax.plot([], [], color=COLORS[traj.method], lw=1.6)
    (self.dot,) = ax.plot([], [], 'o', color=COLORS[traj.method], ms=5, mec='white', mew=1.0)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

  def update(self, step: int):
    s = min(step, self.traj.n_steps - 1)
    v = self.traj.p[: s + 1, self.idx]
    self.line.set_data(np.arange(s + 1), v), self.dot.set_data([s], [v[-1]])
    self.ax.set_xlim(0, max(s, 1))
    return s


def render_gif(fig, update: Callable[[int], None], steps: Sequence[int], durations: Sequence[int], path: Path, dpi: int):
  fig.set_dpi(dpi)
  frames = []
  for step in steps:
    update(int(step))
    fig.canvas.draw()
    rgb = Image.frombuffer('RGBA', fig.canvas.get_width_height(physical=True), fig.canvas.buffer_rgba()).convert('RGB')
    frames.append(rgb.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
  path.parent.mkdir(parents=True, exist_ok=True)
  frames[0].save(path, save_all=True, append_images=frames[1:], duration=list(durations), loop=0, optimize=True)


def _step_title(traj: Trajectory, step: int) -> str:
  last = traj.n_steps - 1
  return f'{traj.method}  ·  step {min(step, last)}/{last}' + ('  (done)' if step >= last else '')


def make_fit_gif(sample: Sample, trajectories: Dict[str, Trajectory], params: Sequence[str], path: Path,
                 channel: str = 'system1', frame_ms: int = 250, hold_ms: int = 2000, max_frames: int = 20,
                 gif: bool = True, data: bool = True, dpi: int = 100, title: str = '') -> Dict[str, Path]:
  methods, idxs = list(trajectories), [param_index(sample, n) for n in params]
  steps = frame_steps(max(t.n_steps for t in trajectories.values()), max_frames)
  durations = frame_durations(len(steps), frame_ms, hold_ms)
  written: Dict[str, Path] = {}
  if gif:
    fig, axes = plt.subplots(1 + len(idxs), len(methods), figsize=(4.6 * len(methods), 2.0 + 1.7 * len(idxs)),
                             squeeze=False, sharey='row', gridspec_kw={'height_ratios': [1.6] + [1] * len(idxs)})
    ylim_y = _limits(sample.y[channel], [t.y[channel] for t in trajectories.values()])
    panels = []
    for c, m in enumerate(methods):
      panels.append(SpectrumPanel(axes[0, c], sample, trajectories[m], channel, ylim_y))
      for r, (name, i) in enumerate(zip(params, idxs), start=1):
        ylim = _limits(sample.p_true[i:i + 1], [t.p[:, i] for t in trajectories.values()])
        panels.append(ParamPanel(axes[r, c], trajectories[m], i, sample.p_true[i], ylim))
        if c == 0:
          axes[r, c].set_ylabel(name, color=INK, fontsize=9)
        if r == len(idxs):
          axes[r, c].set_xlabel('update step', color=INK, fontsize=9)
      axes[0, c].set_xlabel('wavenumber (cm$^{-1}$)', color=INK, fontsize=9)
      axes[0, c].legend(loc='best', fontsize=7, frameon=False)
    axes[0, 0].set_ylabel(CHANNEL_LABELS.get(channel, channel), color=INK, fontsize=9)
    axes[1, 0].legend(loc='best', fontsize=7, frameon=False)
    fig.suptitle(title, color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    def update(step: int):
      for p in panels:
        p.update(step)
      for c, m in enumerate(methods):
        axes[0, c].set_title(_step_title(trajectories[m], step), color=INK, fontsize=10, loc='left')

    written['gif'] = path.with_suffix('.gif')
    render_gif(fig, update, steps, durations, written['gif'], dpi)
    plt.close(fig)
  if data:
    written |= export_data(path, [sample], [trajectories], steps, durations, params=params)
  return written


def export_data(path: Path, samples: Sequence[Sample], trajectories: Sequence[Dict[str, Trajectory]],
                steps: Sequence[int], durations: Sequence[int], params: Optional[Sequence[str]] = None) -> Dict[str, Path]:
  path.parent.mkdir(parents=True, exist_ok=True)
  written = {}
  frames = pd.DataFrame({'frame': np.arange(len(steps)), 'step': steps, 'duration_ms': durations})
  for m in trajectories[0]:
    frames[f'step_{method_slug(m)}'] = np.minimum(steps, max(t[m].n_steps for t in trajectories) - 1)
  written['frames'] = path.with_name(path.stem + '_frames.csv')
  frames.to_csv(written['frames'], index=False)
  if params:
    rows = [{'sample_idx': sample.index, 'method': m, 'step': s, 'parameter': name,
             'value': t.p[s, param_index(sample, name)], 'true': sample.p_true[param_index(sample, name)]}
            for sample, trajs in zip(samples, trajectories) for name in params
            for m, t in trajs.items() for s in range(t.n_steps)]
    written['params'] = path.with_name(path.stem + '_params.csv')
    pd.DataFrame(rows).to_csv(written['params'], index=False)
  arrays = {'frame_steps': np.asarray(steps), 'frame_durations_ms': np.asarray(durations)}
  for sample, trajs in zip(samples, trajectories):
    pre = f's{sample.index}_'
    arrays |= {pre + 'p_true': sample.p_true, pre + 'param_names': np.asarray(sample.names)}
    for ch in sample.y:
      arrays |= {pre + f'wn_{ch}': sample.wn[ch], pre + f'y_measured_{ch}': sample.y[ch]}
    for m, t in trajs.items():
      arrays[pre + f'{method_slug(m)}_p'] = t.p
      for ch, v in t.y.items():
        arrays[pre + f'{method_slug(m)}_y_{ch}'] = v
  written['npz'] = path.with_suffix('.npz')
  np.savez_compressed(written['npz'], **arrays)
  return written


def add_common_args(parser: argparse.ArgumentParser):
  parser.add_argument('--usecase', type=int, default=usecase)
  parser.add_argument('--dataset', default=None)
  parser.add_argument('--methods', nargs='+', default=DEFAULT_METHODS)
  parser.add_argument('--channel', default='system1')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def output_dir() -> Path:
  return case_dir(usecase) / 'figures' / 'fit_evolution'


def load_for_methods(args, methods: Sequence[str]):
  ds_name = resolve_dataset(args.dataset)
  return ds_name, load_dataset(ds_name, args.device), (load_pidu(None, args.device) if {'PIDU', 'TRF(pidu)'} & set(methods) else None)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  add_common_args(parser)
  parser.add_argument('--index', type=int, default=0)
  parser.add_argument('--params', nargs='+', default=None)
  args = parser.parse_args()
  torch.manual_seed(args.seed), np.random.seed(args.seed)
  methods = parse_methods(args.methods)
  ds_name, dataset, model = load_for_methods(args, methods)
  sample = get_sample(dataset, args.index)
  params = args.params or DEFAULT_PARAMS[usecase]
  for name in params:
    param_index(sample, name)
  trajectories = run_methods(dataset, [args.index], methods, pidu_model=model, verbose=True)[0]
  stem = f"fit_evolution_{ds_name.split('/')[-1]}_{args.index:03d}_{'_'.join(map(method_slug, methods))}"
  written = make_fit_gif(sample, trajectories, params, output_dir() / stem, channel=args.channel,
                         title=f'{ds_name}  ·  sample {args.index}')
  for kind, p in written.items():
    print(f'Saved {kind:6s} {p}')


if __name__ == '__main__':
  sys.exit(main())
