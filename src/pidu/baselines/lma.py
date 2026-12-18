from __future__ import annotations

import argparse
import logging
import os
import time
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r".*physics.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r".*utils.*")
warnings.filterwarnings("ignore", message="overflow encountered", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import torch
from scipy.optimize import least_squares
from tqdm.auto import tqdm

from pidu.baselines.lma_utils import (
    as_tensor,
    export_outputs,
    param_names,
    postprocess_oscillators,
    save_run_summary,
    save_timing,
    to_np_dtype,
)
from pidu.config import usecase
from pidu.data.physics import TmMethod, TmMethodPyTorch
from pidu.data.preprocess import channel_mask, channel_order, select_noised, wn_mask
from pidu.data.simulation import (
    SimulationDatasetBatch,
    load_sim_ds,
    p_gen_usecase1,
    p_gen_usecase2,
)
from pidu.data.utils import np2pt, pt2np
from pidu.model.utils import create_masks_p
from pidu.paths import case_outputs_dir

_export_outputs = export_outputs
_save_timing = save_timing
_save_run_summary = save_run_summary

log = logging.getLogger(__name__)

Tensor = Union[torch.Tensor, np.ndarray]
TmmBackend = Union[Dict[str, Union[TmMethodPyTorch, TmMethod]], TmMethodPyTorch, TmMethod]

N_SYS_PARAMS = 11
RELATIVE_BOUNDS = {'noisy': (0.5, 1.5), 'random': (0.1, 10.0)}
_P_GEN_BY_USECASE = {1: p_gen_usecase1, 2: p_gen_usecase2}


class TmMethodWrapper:
    def __init__(self, f: TmmBackend, backend: str = "numpy") -> None:
        self.backend = backend.lower()
        self.tmm = f if isinstance(f, dict) else {"system1": f}
        self.system_names = sorted(self.tmm.keys())
        self.overrides: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def set_overrides(self, overrides: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        self.overrides = overrides

    def _system_params(self, name: str, params: Tensor) -> Tensor:
        if name not in self.overrides:
            return params
        idx, vals = self.overrides[name]
        if self.backend == "torch":
            p = params.clone()
            p[..., torch.as_tensor(idx, device=p.device)] = torch.as_tensor(
                vals, dtype=p.dtype, device=p.device
            )
            return p
        p = np.array(params, copy=True)
        p[..., idx] = vals
        return p

    def __call__(self, wn: Dict[str, Any], params: Tensor) -> Tensor:
        pieces = list(self.channels(wn, params).values())
        if self.backend == "torch":
            return torch.cat([as_tensor(o).reshape(-1) for o in pieces])
        return np.concatenate([np.asarray(pt2np(o)).reshape(-1) for o in pieces])

    def channels(self, wn: Dict[str, Any], params: Tensor) -> Dict[str, Any]:
        params = self._prep_params(params)
        wn_ = self._prep_wn(wn)
        out: Dict[str, Any] = {}
        for name in self.system_names:
            pieces = self._flatten(self.tmm[name](self._system_params(name, params), wn_[name]))
            if len(pieces) == 1:
                out[name] = pieces[0]
            else:
                out.update({f"{name}_{i}": piece for i, piece in enumerate(pieces)})
        return out

    def _prep_params(self, p: Tensor) -> Tensor:
        if self.backend == "torch":
            t = p if isinstance(p, torch.Tensor) else torch.as_tensor(p)
            if t.ndim == 1:
                return t.unsqueeze(0).unsqueeze(0)
            if t.ndim == 2:
                return t.unsqueeze(1)
            return t
        arr = np.asarray(p)
        if arr.ndim == 1:
            return arr[np.newaxis, np.newaxis]
        if arr.ndim == 2:
            return arr[:, np.newaxis]
        return arr

    def _prep_wn(self, wn: Dict[str, Any]) -> Dict[str, Any]:
        if self.backend == "torch":
            return wn
        return {k: np.asarray(pt2np(v)) for k, v in wn.items()}

    @staticmethod
    def _flatten(result: Any) -> List[Any]:
        if isinstance(result, (list, tuple)):
            out: List[Any] = []
            for r in result:
                out.extend(TmMethodWrapper._flatten(r))
            return out
        return [result]


class LevenbergMarquardt:
    def __init__(
        self,
        wn: Dict[str, Any],
        model: TmMethodWrapper,
        *,
        method: str = "trf",
        max_nfev: int = 100,
        tolerance: float = 1e-8,
        dtype: Union[torch.dtype, np.dtype, type] = torch.float64,
        backend: str = "numpy",
        device: Union[str, torch.device] = "cpu",
        all_osc: bool = True,
        diff_step: Optional[float] = None,
        bound_free_relative_50: bool = False,
        rel_bounds: Tuple[float, float] = (0.5, 1.5),
        record_iterates: bool = False,
    ) -> None:
        self.backend = backend.lower()
        self.is_numpy = self.backend == "numpy"
        self.device = device
        self.model = model
        self.method = method
        self.max_nfev = max_nfev
        self.tolerance = tolerance
        self.all_osc = all_osc
        self.diff_step = diff_step
        self.bound_free_relative_50 = bound_free_relative_50
        self.rel_bounds = rel_bounds
        self.record_iterates = record_iterates

        self.np_dtype = to_np_dtype(dtype)
        self.torch_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float64
        self.wn = self._prep_wn(wn)
        self._wn_mask_np = self._build_wn_masks(self.wn)
        self._reset_state()

    def _prep_wn(self, wn: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in wn.items():
            arr = np.asarray(pt2np(v), dtype=self.np_dtype)
            out[k] = arr if self.is_numpy else torch.as_tensor(arr, dtype=self.torch_dtype, device=self.device)
        return out

    def _to_np(self, x: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return pt2np(x).astype(self.np_dtype)
        return np.asarray(x, dtype=self.np_dtype)

    def _build_wn_masks(self, wn: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return {
            key: pt2np(wn_mask(torch.as_tensor(np.asarray(pt2np(value)).reshape(-1)), key)).astype(bool)
            for key, value in wn.items()
        }

    def _diff_step_val(self) -> Optional[float]:
        if self.diff_step is not None:
            return self.diff_step
        return 1e-3 if self.np_dtype == np.float32 else None

    def _reset_state(self) -> None:
        self._mask_bool: Optional[np.ndarray] = None
        self._free_idx: Optional[np.ndarray] = None
        self._p_true_flat: Optional[np.ndarray] = None
        self._full_work: Optional[np.ndarray] = None
        self._y_mask_flat: Optional[np.ndarray] = None
        self._param_shape: Optional[tuple] = None
        self._init_shape: Optional[tuple] = None

    def _prepare_target(self, y_data: Union[Dict[str, Tensor], Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(y_data, dict):
            y_np = self._to_np(y_data).reshape(-1)
            return y_np, np.ones(y_np.size, dtype=bool)

        y_chunks, y_masks = [], []
        for key in channel_order(self.model.system_names, y_data):
            y_k = self._to_np(y_data[key]).reshape(-1)
            m_k = channel_mask(self._wn_mask_np, key)
            if m_k.size != y_k.size:
                raise ValueError(f"wn mask of {key!r} has {m_k.size} points, the spectrum {y_k.size}")
            y_chunks.append(y_k[m_k])
            y_masks.append(m_k)
        return np.concatenate(y_chunks), np.concatenate(y_masks).astype(bool, copy=False)

    def _build_active_mask(self, mask: Tensor, p_true_np: np.ndarray) -> np.ndarray:
        active = self._to_np(mask).astype(bool).ravel()
        if self.all_osc or active.size <= N_SYS_PARAMS:
            return active

        osc = p_true_np.ravel()[N_SYS_PARAMS:]
        eps = np.finfo(self.np_dtype).eps * 10.0
        if osc.size % 3 == 0:
            osc_present = np.any(np.abs(osc.reshape(-1, 3)) > eps, axis=1)
            active[N_SYS_PARAMS:] |= ~np.repeat(osc_present, 3)
        else:
            active[N_SYS_PARAMS:] |= ~(np.abs(osc) > eps)
        return active

    def _build_bounds(self, free0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lb = np.full(free0.size, -np.inf, dtype=self.np_dtype)
        ub = np.full(free0.size, np.inf, dtype=self.np_dtype)
        for j, fi in enumerate(self._free_idx):
            if fi >= N_SYS_PARAMS and (fi - N_SYS_PARAMS) % 3 != 0:
                lb[j] = 0.0

        if not self.bound_free_relative_50:
            return free0, lb, ub

        lb_floor = lb.copy()
        lo, hi = self.rel_bounds
        rel_lb = np.minimum(free0 * lo, free0 * hi)
        rel_ub = np.maximum(free0 * lo, free0 * hi)
        lb = np.maximum(lb_floor, rel_lb)
        ub = np.minimum(ub, rel_ub)

        degenerate = ub <= lb
        if np.any(degenerate):
            eps = np.maximum(np.abs(free0[degenerate]), 1.0) * 1e-3
            lb[degenerate] = np.maximum(lb_floor[degenerate], lb[degenerate] - eps)
            ub[degenerate] = ub[degenerate] + eps
        return np.clip(free0, lb, ub), lb, ub

    def _residual(self, free: np.ndarray, y_target: np.ndarray) -> np.ndarray:
        self._full_work[self._free_idx] = free
        params = self._full_work.reshape(self._param_shape)
        if self.is_numpy:
            y_pred = np.asarray(self.model(self.wn, params)).reshape(-1)
        else:
            p_t = np2pt(params, dtype=self.torch_dtype, device=self.device).reshape(1, -1)
            y_pred = pt2np(self.model(self.wn, p_t)).reshape(-1)

        y_eval = y_pred if self._y_mask_flat is None else y_pred[self._y_mask_flat]
        return y_eval - y_target

    def fit(
        self,
        y_data: Union[Dict[str, Tensor], Tensor],
        initial_params: Tensor,
        p_true: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        self._reset_state()
        self._init_shape = tuple(initial_params.shape) if hasattr(initial_params, "shape") else (-1,)

        p_true_np = self._to_np(p_true)
        init_np = self._to_np(initial_params)
        y_np, self._y_mask_flat = self._prepare_target(y_data)

        self._mask_bool = self._build_active_mask(mask, p_true_np)
        self._free_idx = np.flatnonzero(~self._mask_bool)
        self._p_true_flat = p_true_np.ravel().astype(self.np_dtype)
        self._full_work = self._p_true_flat.copy()
        self._param_shape = p_true_np.shape

        free0 = init_np.ravel()[self._free_idx].astype(self.np_dtype, copy=False)
        if free0.size == 0:
            raise ValueError("No free parameters — check your mask.")

        free0, lb, ub = self._build_bounds(free0)

        iterates: List[np.ndarray] = []

        def record(free: np.ndarray) -> None:
            full = self._p_true_flat.copy()
            full[self._free_idx] = free
            iterates.append(full)

        callback = None
        if self.record_iterates:
            record(free0)
            callback = record

        bounds = (-np.inf, np.inf) if self.method == "lm" else (lb, ub)

        t0 = time.perf_counter()
        result = least_squares(
            self._residual,
            free0,
            args=(y_np,),
            method=self.method,
            ftol=self.tolerance,
            xtol=self.tolerance,
            gtol=self.tolerance,
            max_nfev=self.max_nfev,
            diff_step=self._diff_step_val(),
            bounds=bounds,
            x_scale="jac",
            verbose=0,
            jac="3-point",
            callback=callback,
        )
        elapsed = time.perf_counter() - t0
        log.debug("LMA: %s | nfev=%d | cost=%.4e | %.2fs", result.message, result.nfev, result.cost, elapsed)

        full_opt = self._p_true_flat.copy()
        full_opt[~self._mask_bool] = result.x
        opt_arr = full_opt.reshape(self._param_shape)

        if self.is_numpy:
            optimized: Tensor = opt_arr.reshape(self._init_shape)
        else:
            optimized = np2pt(opt_arr, dtype=self.torch_dtype, device=self.device).view(*self._init_shape)

        history: Dict[str, Any] = {
            "success": result.success,
            "status": result.status,
            "message": result.message,
            "nfev": result.nfev,
            "njev": result.njev,
            "cost": result.cost,
            "optimality": result.optimality,
            "fitting_time": elapsed,
            "x": full_opt,
        }
        if self.record_iterates:
            history["iterates"] = np.stack(iterates)

        return optimized, history


def _build_tmm(dataset: SimulationDatasetBatch, backend: str) -> TmmBackend:
    sys_dicts = getattr(dataset, "system_dicts", None)
    if not isinstance(sys_dicts, dict) or not sys_dicts:
        return dataset.tmm

    out: Dict[str, Union[TmMethodPyTorch, TmMethod]] = {}
    for name, cfg in sys_dicts.items():
        rmode = cfg.get("return_mode", "dict") if isinstance(cfg, dict) else "dict"
        if backend == "numpy":
            ndt = np.float32 if getattr(dataset, "dtype", None) == torch.float32 else np.float64
            dtc = np.complex64 if ndt == np.float32 else np.complex128
            out[name] = TmMethod(dtype=ndt, dtc=dtc, return_mode=rmode, return_mode_osc="forward")
        else:
            dt = getattr(dataset, "dtype", torch.float32)
            dtc = torch.complex64 if dt == torch.float32 else torch.complex128
            out[name] = TmMethodPyTorch(
                device=getattr(dataset, "device", "cpu"),
                dtype=dt,
                dtc=dtc,
                return_mode=rmode,
                return_mode_osc="forward",
            )
    return out


def _dataset_param_ranges(
    dataset: SimulationDatasetBatch,
    system: str = "system1",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not hasattr(dataset, "data_x_sys_tr") or system not in dataset.data_x_sys_tr:
        return None
    try:
        sys_np = pt2np(dataset.data_x_sys_tr[system])
        cols = sys_np.reshape(sys_np.shape[0], -1)
        if hasattr(dataset, "data_x_osc_tr") and system in dataset.data_x_osc_tr:
            osc_raw = dataset.data_x_osc_tr[system]
            if osc_raw is not None:
                osc_np = pt2np(osc_raw)
                if osc_np.size > 1:
                    osc_cols = osc_np[..., -3:].reshape(osc_np.shape[0], -1)
                    cols = np.concatenate([cols, osc_cols], axis=1)
        return np.min(cols, 0), np.max(cols, 0)
    except Exception:
        log.exception("Could not compute dataset parameter ranges")
        return None


def _training_param_ranges(
    p_gen: Dict[str, Any],
    p_true_row: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    def rng(entry: Any) -> Tuple[float, float]:
        entry = entry[0] if isinstance(entry, dict) else entry
        lo_hi = entry[0]
        return float(lo_hi[0]), float(lo_hi[1])

    truth = np.asarray(p_true_row, dtype=np.float64).ravel()
    lo, hi = truth.copy(), truth.copy()

    sys_ranges = [
        rng(p_gen["th0"]),
        rng(p_gen["d"]),
        rng(p_gen["e_inf"]),
        rng(p_gen["drude_p"]),
        rng(p_gen["drude_g"]),
    ]
    sys_ranges += [tuple(map(float, a[0])) for a in p_gen["oscs_start"]]
    sys_ranges += [tuple(map(float, a[0])) for a in p_gen["oscs_end"]]
    for i, (low, high) in enumerate(sys_ranges[:min(N_SYS_PARAMS, truth.size)]):
        lo[i], hi[i] = low, high

    w0_r, wp_r, g_r = p_gen["w0"][0], p_gen["wp"][0], p_gen["g"][0]
    for s in range(N_SYS_PARAMS, truth.size - 2, 3):
        w0 = truth[s]
        j = next((idx for idx, (low, high) in enumerate(w0_r) if low <= w0 <= high), None)
        if j is None:
            continue
        lo[s:s + 3] = w0_r[j][0], wp_r[j][0], g_r[j][0]
        hi[s:s + 3] = w0_r[j][1], wp_r[j][1], g_r[j][1]
    return lo, hi


def _random_init_training(
    p_true: torch.Tensor,
    mask: torch.Tensor,
    p_gen: Dict[str, Any],
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> torch.Tensor:
    initial = p_true.clone()
    lo_np, hi_np = _training_param_ranges(p_gen, pt2np(p_true[0]))
    lo = torch.as_tensor(lo_np, dtype=dtype, device=device)
    hi = torch.as_tensor(hi_np, dtype=dtype, device=device)
    rand = lo + (hi - lo) * torch.rand(p_true.shape[0], p_true.shape[1], dtype=dtype, device=device)
    free = mask[0] == 0
    initial[:, free] = rand[:, free]
    return initial


def _random_init(
    p_true: torch.Tensor,
    mask: torch.Tensor,
    ds_ranges: Optional[Tuple[np.ndarray, np.ndarray]],
    relative_span: float,
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> torch.Tensor:
    initial = p_true.clone()
    n_p = p_true.shape[1]
    truth = p_true.reshape(-1)
    span = torch.maximum(truth.abs() * relative_span, torch.full_like(truth, 1e-3))

    if ds_ranges is not None and len(ds_ranges[0]) >= n_p:
        lo = torch.as_tensor(ds_ranges[0][:n_p], dtype=dtype, device=device)
        hi = torch.as_tensor(ds_ranges[1][:n_p], dtype=dtype, device=device)
        wide = (hi - lo) <= 1e-12
        lo = torch.where(wide, truth - span, lo)
        hi = torch.where(wide, truth + span, hi)
    else:
        lo, hi = truth - span, truth + span

    rand = lo + (hi - lo) * torch.rand(p_true.shape[0], n_p, dtype=dtype, device=device)
    free = mask[0] == 0
    initial[:, free] = rand[:, free]
    return initial


def _compute_system_overrides(
    system_names: List[str],
    x_sys_tr: Dict[str, Any],
    mask: Dict[str, Any],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    overrides: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ref_sys = pt2np(x_sys_tr["system1"]).ravel()
    fixed_sys = pt2np(mask["system1"]).ravel()[:ref_sys.size].astype(bool)
    for name in system_names:
        if name == "system1" or name not in x_sys_tr:
            continue
        sys_k = pt2np(x_sys_tr[name]).ravel()
        diff_idx = np.flatnonzero(fixed_sys & ~np.isclose(sys_k, ref_sys))
        if diff_idx.size:
            overrides[name] = (diff_idx, sys_k[diff_idx])
    return overrides


def _build_initial_params(
    scheme: str,
    p_true: Dict[str, torch.Tensor],
    mask: Dict[str, torch.Tensor],
    *,
    noise_factor: float,
    random_range: str,
    p_gen: Optional[Dict[str, Any]],
    ds_ranges: Optional[Tuple[np.ndarray, np.ndarray]],
    random_init_relative_span: float,
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> Dict[str, torch.Tensor]:
    if scheme == "noisy":
        return {
            k: torch.where(
                mask[k] == 0,
                p_true[k] * (1.0 + (torch.rand_like(p_true[k]) - 0.5) * noise_factor),
                p_true[k].clone(),
            )
            for k in p_true
        }
    if scheme == "random":
        if random_range == "training":
            return {
                "system1": _random_init_training(p_true["system1"], mask["system1"], p_gen, dtype, device)
            }
        return {
            "system1": _random_init(
                p_true["system1"],
                mask["system1"],
                ds_ranges,
                random_init_relative_span,
                dtype,
                device,
            )
        }
    return {
        k: torch.where(mask[k] == 0, torch.ones_like(p_true[k]), p_true[k].clone())
        for k in p_true
    }


def _prepare_last_sample(
    sample_idx: Any,
    p_true_flat: np.ndarray,
    p_initial_flat: np.ndarray,
    p_opt: np.ndarray,
    p_opt_raw: np.ndarray,
    y_fit: Union[Dict[str, Tensor], Tensor],
    wn: Dict[str, Any],
    model: TmMethodWrapper,
    lma: LevenbergMarquardt,
    backend: str,
    dtype: torch.dtype,
    device: Union[str, torch.device],
    history: Dict[str, Any],
    pp: Dict[str, Any],
) -> Dict[str, Any]:
    p_fin: Tensor = (
        np2pt(p_opt.reshape(1, -1), dtype=dtype, device=device)
        if backend != "numpy"
        else p_opt.reshape(1, -1)
    )
    y_opt_pred = pt2np(model(wn, p_fin)).ravel()

    if isinstance(y_fit, dict):
        y_keys = channel_order(model.system_names, y_fit)
        y_true_np = np.concatenate([pt2np(y_fit[k]).ravel() for k in y_keys])
    else:
        y_true_np = (y_fit if isinstance(y_fit, np.ndarray) else pt2np(y_fit)).ravel()

    if lma._y_mask_flat is not None:
        y_opt_pred = y_opt_pred[lma._y_mask_flat]
        y_true_np = y_true_np[lma._y_mask_flat]

    return {
        "idx": sample_idx,
        "p_true": p_true_flat,
        "p_initial": p_initial_flat,
        "p_optimized": p_opt,
        "p_optimized_raw": p_opt_raw,
        "y_true": y_true_np,
        "y_optimized": y_opt_pred,
        "cost": history["cost"],
        "iterations": history["nfev"],
        "success": history["success"],
        "status": history["status"],
        "message": history["message"],
        "postprocess": pp,
    }


def _save_last_sample(last_sample: Dict[str, Any], export_dir: str) -> None:
    saveable = {k: v for k, v in last_sample.items() if not isinstance(v, dict)}
    np.savez(os.path.join(export_dir, "last_sample.npz"), **saveable)
    try:
        fig = Figure(figsize=(12, 7), layout="tight")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 1)
        x = np.arange(len(last_sample["y_true"]))
        res = last_sample["y_true"] - last_sample["y_optimized"]
        axes[0].plot(x, last_sample["y_true"], "k-", lw=1.5, label="True")
        axes[0].plot(x, last_sample["y_optimized"], "r--", lw=1.5, alpha=0.8, label="Optimized")
        axes[0].set(ylabel="Signal", title=f"Sample {last_sample['idx']} | cost={last_sample['cost']:.4e}")
        axes[0].legend()
        axes[1].plot(x, res, "g-", lw=1)
        axes[1].axhline(0, c="k", ls="--", alpha=0.5)
        axes[1].set(xlabel="Index", ylabel="Residual", title=f"RMSE={np.sqrt(np.mean(res**2)):.4e}")
        fig.savefig(os.path.join(export_dir, "last_sample_fit.png"), dpi=150)
    except Exception:
        log.warning("Could not save last-sample plot.")


def benchmark_lma(
    dataset: SimulationDatasetBatch,
    num_samples: Optional[int] = None,
    max_iterations: int = 100,
    initialization_scheme: str = "baseline",
    noise_factor: float = 0.2,
    all_osc: bool = True,
    backend: str = "numpy",
    post_process_oscillators: bool = True,
    random_init_relative_span: float = 0.25,
    diff_step: Optional[float] = None,
    suppress_non_osc: bool = False,
    bound_free_relative_50: bool = False,
    random_seed: Optional[int] = None,
    random_range: str = "training",
    run_label: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(dataset, SimulationDatasetBatch):
        raise TypeError("dataset must be a SimulationDatasetBatch")

    scheme = initialization_scheme.lower()
    if scheme not in {"baseline", "noisy", "random"}:
        raise ValueError(f"initialization_scheme must be baseline/noisy/random, got {scheme!r}")

    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

    n = len(dataset) if (num_samples is None or num_samples == -1) else min(num_samples, len(dataset))
    log.info("LMA benchmark | n=%d | scheme=%s | backend=%s | max_nfev=%d", n, scheme, backend, max_iterations)

    if random_range not in {"training", "dataset"}:
        raise ValueError(f"random_range must be training/dataset, got {random_range!r}")
    p_gen = _P_GEN_BY_USECASE.get(int(usecase))
    if scheme == "random" and random_range == "training" and p_gen is None:
        raise ValueError(f"No training bounds defined for usecase {usecase}")

    backend_tmm = _build_tmm(dataset, backend)
    ds_ranges = _dataset_param_ranges(dataset, "system1")
    label = run_label or scheme
    run_name = f"loss_lma_{label}" if n == len(dataset) else f"loss_lma_{label}_n{n}"
    export_dir = str(case_outputs_dir(usecase) / run_name)

    times, costs, iters, successes = [], [], [], []
    statuses, messages = [], []
    abs_errs, rel_errs, abs_errs_raw, rel_errs_raw = [], [], [], []
    output_rows, res_rows, res_pct_rows, gt_rows = [], [], [], []
    out_indices, pp_rows, sample_timings = [], [], []
    last_sample: Optional[Dict[str, Any]] = None

    model = TmMethodWrapper(f=backend_tmm, backend=backend)
    use_rel_bounds = bound_free_relative_50 and scheme != "baseline"
    rel_bounds = RELATIVE_BOUNDS.get(scheme, (0.5, 1.5))

    for idx in tqdm(range(n), desc=f"LMA samples ({scheme})", leave=False):
        wn, x_sys, x_osc, y, sample_idx = dataset[idx]
        y = select_noised(y, dataset.y_return_mode)
        (x_sys_init, x_sys_tr), (x_osc_init, x_osc_tr) = x_sys, x_osc

        p_true = {"system1": torch.cat([x_sys_tr["system1"], x_osc_tr["system1"][..., -3:].flatten(1)], dim=1)}
        mask = create_masks_p(
            usecase,
            n_layers=1,
            n_sys_pars=x_sys_init,
            n_osc_pars=x_osc_init,
            dv=dataset.device,
        )
        model.set_overrides(_compute_system_overrides(model.system_names, x_sys_tr, mask))

        initial = _build_initial_params(
            scheme,
            p_true,
            mask,
            noise_factor=noise_factor,
            random_range=random_range,
            p_gen=p_gen,
            ds_ranges=ds_ranges,
            random_init_relative_span=random_init_relative_span,
            dtype=dataset.dtype,
            device=dataset.device,
        )

        if backend == "numpy":
            y_fit = y
            init_fit = {k: pt2np(v) for k, v in initial.items()}
            p_tr_fit = {k: pt2np(v) for k, v in p_true.items()}
            mask_fit = {k: pt2np(v).astype(bool) for k, v in mask.items()}
        else:
            y_fit, init_fit, p_tr_fit, mask_fit = y, initial, p_true, mask

        lma = LevenbergMarquardt(
            wn=wn,
            model=model,
            method="trf",
            max_nfev=max_iterations,
            dtype=dataset.dtype,
            backend=backend,
            device=dataset.device,
            all_osc=all_osc,
            diff_step=diff_step,
            bound_free_relative_50=use_rel_bounds,
            rel_bounds=rel_bounds,
        )

        t0 = time.perf_counter()
        try:
            final, history = lma.fit(y_fit, init_fit["system1"], p_tr_fit["system1"], mask_fit["system1"])
        except Exception as exc:
            log.warning("Sample %d/%d failed: %s", idx + 1, n, exc)
            p_tr_flat = pt2np(p_tr_fit["system1"]).ravel()
            nan_row = np.full(p_tr_flat.shape[0], np.nan)
            times.append(np.nan)
            costs.append(np.nan)
            iters.append(0)
            successes.append(False)
            statuses.append(None)
            messages.append(str(exc))
            sample_timings.append({"sample_idx": sample_idx, "total_time": np.nan})
            abs_errs_raw.append(nan_row)
            rel_errs_raw.append(nan_row)
            abs_errs.append(nan_row)
            rel_errs.append(nan_row)
            output_rows.append(nan_row)
            res_rows.append(nan_row)
            res_pct_rows.append(nan_row)
            gt_rows.append(p_tr_flat)
            out_indices.append(int(sample_idx))
            pp_rows.append({
                "sample_idx": int(sample_idx),
                "changed": False,
                "n_triplets": 0,
                "assignment": [],
                "mae_before": np.nan,
                "mae_after": np.nan,
            })
            continue
        elapsed = time.perf_counter() - t0

        times.append(elapsed)
        costs.append(history["cost"])
        iters.append(history["nfev"])
        successes.append(history["success"])
        statuses.append(history["status"])
        messages.append(history["message"])
        sample_timings.append({"sample_idx": sample_idx, "total_time": elapsed})

        p_true_flat = pt2np(p_true["system1"]).ravel()
        p_opt_raw = pt2np(final).ravel()
        pp = postprocess_oscillators(
            p_opt_raw,
            p_true_flat,
            enabled=post_process_oscillators,
            suppress_non_osc=suppress_non_osc,
        )
        p_opt = pp["params"]

        denom = np.abs(p_true_flat) + 1e-10
        abs_raw = np.abs(p_opt_raw - p_true_flat)
        rel_raw = abs_raw / denom
        abs_e = np.abs(p_opt - p_true_flat)
        rel_e = abs_e / denom

        abs_errs_raw.append(abs_raw)
        rel_errs_raw.append(rel_raw)
        abs_errs.append(abs_e)
        rel_errs.append(rel_e)
        output_rows.append(p_opt)
        res_rows.append(abs_e)
        res_pct_rows.append(rel_e)
        gt_rows.append(p_true_flat)
        out_indices.append(int(sample_idx))
        pp_rows.append({
            "sample_idx": int(sample_idx),
            "changed": pp["changed"],
            "n_triplets": pp["n_triplets"],
            "assignment": pp["assignment"].tolist(),
            "mae_before": pp["mae_before"],
            "mae_after": pp["mae_after"],
        })

        log.debug("Sample %d/%d | cost=%.4e | nfev=%d | %.2fs", idx + 1, n, history["cost"], history["nfev"], elapsed)

        if idx == n - 1:
            last_sample = _prepare_last_sample(
                sample_idx=sample_idx,
                p_true_flat=p_true_flat,
                p_initial_flat=pt2np(initial["system1"]).ravel(),
                p_opt=p_opt,
                p_opt_raw=p_opt_raw,
                y_fit=y_fit,
                wn=wn,
                model=model,
                lma=lma,
                backend=backend,
                dtype=dataset.dtype,
                device=dataset.device,
                history=history,
                pp=pp,
            )

    t = np.array(times, dtype=np.float64)
    ae, re = np.array(abs_errs), np.array(rel_errs)
    ae_raw, re_raw = np.array(abs_errs_raw), np.array(rel_errs_raw)
    t_mean = float(np.nanmean(t)) if t.size else float("nan")
    t_std = float(np.nanstd(t)) if t.size else float("nan")

    results: Dict[str, Any] = {
        "num_samples": n,
        "max_iterations": max_iterations,
        "initialization_scheme": scheme,
        "run_label": label,
        "random_range": random_range,
        "random_seed": random_seed,
        "system_overrides": {k: {"idx": v[0].tolist(), "values": v[1].tolist()} for k, v in model.overrides.items()},
        "bound_free_relative_50": bool(use_rel_bounds),
        "rel_bounds": list(rel_bounds) if use_rel_bounds else None,
        "noise_factor": noise_factor,
        "backend": backend,
        "wall_time_mean": t_mean,
        "wall_time_std": t_std,
        "wall_time_median": float(np.nanmedian(t)) if t.size else float("nan"),
        "wall_time_min": float(np.nanmin(t)) if t.size else float("nan"),
        "wall_time_max": float(np.nanmax(t)) if t.size else float("nan"),
        "time_per_sample_ms": t_mean * 1e3,
        "throughput": float(1.0 / t_mean) if t_mean > 0 else float("nan"),
        "cost_mean": float(np.nanmean(costs)) if costs else float("nan"),
        "cost_std": float(np.nanstd(costs)) if costs else float("nan"),
        "iterations_mean": float(np.nanmean(iters)) if iters else float("nan"),
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "abs_error_mean": np.nanmean(ae, 0) if ae.size else None,
        "abs_error_std": np.nanstd(ae, 0) if ae.size else None,
        "rel_error_mean": np.nanmean(re, 0) if re.size else None,
        "rel_error_std": np.nanstd(re, 0) if re.size else None,
        "abs_error_mean_raw": np.nanmean(ae_raw, 0) if ae_raw.size else None,
        "rel_error_mean_raw": np.nanmean(re_raw, 0) if re_raw.size else None,
        "postprocess_changed_frac": float(np.mean([r["changed"] for r in pp_rows])) if pp_rows else 0.0,
        "postprocess_details": pp_rows,
        "sample_timings": sample_timings,
        "nfev_mean": float(np.nanmean(iters)) if iters else float("nan"),
        "nfev_median": float(np.nanmedian(iters)) if iters else float("nan"),
        "nfev": list(iters),
        "statuses": list(statuses),
        "messages": list(messages),
        "stop_reason_counts": dict(Counter(messages)),
    }
    if last_sample:
        results["last_sample"] = last_sample

    log.info(
        "Results | time=%.1f±%.1f ms | cost=%.4e | iter=%.1f | success=%.0f%%",
        results["time_per_sample_ms"],
        results["wall_time_std"] * 1e3,
        results["cost_mean"],
        results["iterations_mean"],
        results["success_rate"] * 100,
    )

    os.makedirs(export_dir, exist_ok=True)
    if last_sample:
        _save_last_sample(last_sample, export_dir)

    if output_rows:
        _export_outputs(
            np.array(output_rows),
            np.array(res_rows),
            np.array(res_pct_rows),
            out_indices,
            export_dir,
            f"test_{dataset.settype}",
            gt=np.array(gt_rows) if gt_rows else None,
        )
    _save_timing(sample_timings, export_dir)
    _save_run_summary(results, successes, export_dir)
    return results


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Levenberg-Marquardt spectral fitting benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", default=f"usecase{usecase}/case{usecase}_test_n2_10")
    p.add_argument("--scheme", default="noisy", choices=["baseline", "noisy", "random"])
    p.add_argument("--samples", default=100, type=int)
    p.add_argument("--max-iter", default=100, type=int, dest="max_iter")
    p.add_argument("--noise", default=0.20, type=float)
    p.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    p.add_argument("--all-osc", action="store_true", dest="all_osc")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], dest="log_level")
    p.add_argument("--suppress-fp", action="store_true", dest="suppress_fp")
    p.add_argument("--bound-free-50", action="store_true", dest="bound_free_50")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--random-range", default="training", choices=["training", "dataset"], dest="random_range")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    log.info("Device: %s, usecase: %s", torch.device("cuda" if torch.cuda.is_available() else "cpu"), usecase)
    dataset = load_sim_ds(args.dataset, y_return_mode="noised")
    results = benchmark_lma(
        dataset=dataset,
        num_samples=args.samples,
        max_iterations=args.max_iter,
        initialization_scheme=args.scheme,
        noise_factor=args.noise,
        backend=args.backend,
        all_osc=args.all_osc,
        suppress_non_osc=args.suppress_fp,
        bound_free_relative_50=args.bound_free_50,
        random_seed=args.seed,
        random_range=args.random_range,
    )
    log.info("Done | mean time/sample: %.2f ms", results["time_per_sample_ms"])
