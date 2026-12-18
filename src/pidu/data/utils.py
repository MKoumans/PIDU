from typing import Callable, Dict, Tuple

import numpy as np
from numpy.typing import NDArray
from pandas import read_excel
from scipy.interpolate import CubicSpline
import torch
from torch import Tensor
import torch.fft

NUMPY_EPSILON = np.finfo(np.float64).eps


def create_wn(
    wn_spacing: str,
    wn_ran: Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if wn_spacing == 'linear':
        return torch.linspace(*wn_ran, dtype=dtype, device=device)
    return torch.logspace(
        start=torch.log10(wn_ran[0]),
        end=torch.log10(wn_ran[1]),
        steps=wn_ran[2],
        base=10,
        dtype=dtype,
        device=device,
    )


def pt2np(pt: Tensor) -> NDArray:
    if isinstance(pt, Tensor):
        return pt.cpu().detach().numpy()
    return pt


def np2pt(np_arr: NDArray, dtype: torch.dtype, device: torch.device) -> Tensor:
    if not isinstance(np_arr, Tensor):
        return torch.tensor(np_arr, dtype=dtype, device=device)
    return np_arr


def get_matches(labels: Tensor, **kwargs):
    sample = kwargs.get('sample', None)
    dt_to = kwargs.get('dt_to', 'torch')
    if sample is not None:
        labels = labels[sample, ...]
    idx_true = torch.nonzero(labels[..., 0])
    return pt2np(idx_true) if dt_to == 'numpy' else idx_true


def digitize_data(x: Tensor, y: Tensor, bins: Tensor) -> Tuple[Tensor, Tensor]:
    if y.ndim == 1:
        y = y[None, :]
    if x.ndim > 1:
        x = x[0]

    bin_indices = torch.bucketize(x, bins, right=False)
    bin_means = []
    bin_stds = []
    zero = torch.tensor(0.0, dtype=y.dtype, device=y.device)

    for bin_idx in range(len(bins)):
        mask = bin_indices == bin_idx
        if mask.any():
            bin_values = y[:, mask]
            bin_means.append(bin_values.mean(dim=1).mean())
            bin_stds.append(bin_values.std())
        else:
            bin_means.append(zero)
            bin_stds.append(zero)

    return torch.stack(bin_means), torch.stack(bin_stds)


def compute_spline(x, x_p, means, stds, n: int = 1):
    f_p = torch.normal(means[None, :].repeat(n, 1), stds[None, :].repeat(n, 1))
    spline = CubicSpline(pt2np(x_p), pt2np(f_p), bc_type='natural', axis=1)
    rp = np2pt(spline(pt2np(x)), dtype=x.dtype, device=x.device)
    return rp, f_p


def filter_data(x, x_min: float, x_max: float):
    return (x >= x_min) & (x <= x_max)


def _sample_binned_spline(x: Tensor, y: Tensor, wn: Tensor, bins: Tensor, n_samples: int) -> Tensor:
    means, stds = digitize_data(x, y, bins)
    random_points, _ = compute_spline(wn, bins, means, stds, n_samples)
    return random_points


def generate_noise_profile_uc2(
    ds_path: str,
    wn,
    bins,
    n_samples: int = 1,
    dtype=torch.float32,
    device=torch.device("cpu"),
) -> Tuple[Dict[str, Tensor], Tensor]:
    data = read_excel(ds_path, sheet_name=None, index_col=0)

    data_x_real = np2pt(data['real_x'].to_numpy(), dtype=dtype, device=device)
    data_x_imag = np2pt(data['imag_x'].to_numpy(), dtype=dtype, device=device)
    data_real_diff = np2pt(data['real_diff'].to_numpy(), dtype=dtype, device=device)
    data_imag_diff = np2pt(data['imag_diff'].to_numpy(), dtype=dtype, device=device)

    mask = filter_data(data_x_real[0], bins[0], bins[-1])
    wn_mask = filter_data(wn, bins[0], bins[-1])

    random_points_r = _sample_binned_spline(data_x_real[:, mask], data_real_diff[:, mask], wn, bins, n_samples)
    random_points_i = _sample_binned_spline(data_x_imag[:, mask], data_imag_diff[:, mask], wn, bins, n_samples)

    return {'system2_0': random_points_r, 'system2_1': random_points_i}, wn_mask


def generate_noise_profile_uc2_sys1(
    ds_path: str,
    wn,
    dtype=torch.float32,
    device=torch.device("cpu"),
) -> Tensor:
    data = read_excel(ds_path, sheet_name=None, index_col=0)
    x_vals = pt2np(np2pt(data['refl_x'].to_numpy(), dtype=dtype, device=device)[0])
    diff_mean = pt2np(np2pt(data['refl_diff'].to_numpy(), dtype=dtype, device=device).mean(0))

    wn_mask = filter_data(wn, float(x_vals.min()), float(x_vals.max()))

    keep = [0]
    for i in range(1, len(x_vals)):
        if x_vals[i] > x_vals[keep[-1]]:
            keep.append(i)

    diff_mean_interpolated = CubicSpline(x_vals[keep], diff_mean[keep], bc_type='natural')(pt2np(wn))
    return torch.where(
        wn_mask,
        np2pt(diff_mean_interpolated, dtype=wn.dtype, device=wn.device),
        torch.zeros_like(wn),
    )


def _pt_td_transform(signal: Tensor) -> Tensor:
    return torch.flip(torch.fft.fftshift(torch.fft.irfft(signal)), [1])


def signal_forward_dict(M, t_pow):
    r = M[..., 1, 0] / M[..., 0, 0]
    t = 1 / M[..., 0, 0]
    return {
        'r_fd': r,
        't_fd': t,
        'T': torch.abs(t) ** 2 * t_pow,
        'R': torch.abs(r) ** 2,
        't_td': _pt_td_transform(t),
        'r_td': _pt_td_transform(r),
    }


def signal_forward_all(M, t_pow):
    r = M[..., 1, 0] / M[..., 0, 0]
    t = 1 / M[..., 0, 0]
    t_scaled = t * t_pow
    return (
        (_pt_td_transform(t), _pt_td_transform(r)),
        (torch.abs(t) ** 2 * t_pow, torch.abs(r) ** 2),
        (t_scaled.real, t_scaled.imag),
    )


def signal_forward_r(M):
    r = M[..., 1, 0] / M[..., 0, 0]
    return _pt_td_transform(r), torch.abs(r) ** 2


def signal_forward_t(M, t_pow):
    t = 1 / M[..., 0, 0]
    return _pt_td_transform(t), torch.abs(t) ** 2 * t_pow


def forward_fd_R(*args):
    return torch.abs(args[0][..., 1, 0] / args[0][..., 0, 0]) ** 2


def forward_fd_T(*args):
    return torch.abs(1 / args[0][..., 0, 0]) ** 2 * args[1]


def forward_fd_r_real(*args):
    return (args[0][..., 1, 0] / args[0][..., 0, 0]).real


def forward_fd_r_imag(*args):
    return (args[0][..., 1, 0] / args[0][..., 0, 0]).imag


def forward_fd_r(*args):
    r = args[0][..., 1, 0] / args[0][..., 0, 0]
    return r.real, r.imag


def forward_fd_t_real(*args):
    return (1 / args[0][..., 0, 0] * args[1]).real


def forward_fd_t_imag(*args):
    return (1 / args[0][..., 0, 0] * args[1]).imag


def forward_fd_t(*args):
    t = 1 / args[0][..., 0, 0] * args[1]
    return t.real, t.imag


def forward_td_r(*args):
    return _pt_td_transform(args[0][..., 1, 0] / args[0][..., 0, 0])


def forward_td_t(*args):
    return (_pt_td_transform(1 / args[0][..., 0, 0]),)


forward_func = {
    'dict': signal_forward_dict,
    'all': signal_forward_all,
    'fd_R': forward_fd_R,
    'fd_r': forward_fd_r,
    'fd_T': forward_fd_T,
    'fd_t': forward_fd_t,
    'fd_r_real': forward_fd_r_real,
    'fd_r_imag': forward_fd_r_imag,
    'fd_t_real': forward_fd_t_real,
    'fd_t_imag': forward_fd_t_imag,
    'td_r': forward_td_r,
    'td_t': forward_td_t,
    'R': signal_forward_r,
    'T': signal_forward_t,
}


def _np_td_transform(signal: np.ndarray) -> np.ndarray:
    irfft_signal = np.fft.irfft(signal, axis=-1)
    shifted = np.fft.fftshift(irfft_signal, axes=-1)
    return np.flip(shifted, axis=1)


def _np_signal_forward_dict(M: np.ndarray, t_pow: np.ndarray) -> Dict[str, np.ndarray]:
    r = M[..., 1, 0] / M[..., 0, 0]
    t = 1 / M[..., 0, 0]
    return {
        'r_fd': r,
        't_fd': t,
        'T': np.abs(t) ** 2 * t_pow,
        'R': np.abs(r) ** 2,
        't_td': _np_td_transform(t),
        'r_td': _np_td_transform(r),
    }


def _np_signal_forward_all(M: np.ndarray, t_pow: np.ndarray):
    r = M[..., 1, 0] / M[..., 0, 0]
    t = 1 / M[..., 0, 0]
    t_scaled = t * t_pow
    return (
        (_np_td_transform(t), _np_td_transform(r)),
        (np.abs(t) ** 2 * t_pow, np.abs(r) ** 2),
        (t_scaled.real, t_scaled.imag),
    )


def _np_signal_forward_r(M: np.ndarray, _: np.ndarray):
    r = M[..., 1, 0] / M[..., 0, 0]
    return _np_td_transform(r), np.abs(r) ** 2


def _np_signal_forward_t(M: np.ndarray, t_pow: np.ndarray):
    t = 1 / M[..., 0, 0]
    return _np_td_transform(t), np.abs(t) ** 2 * t_pow


def _np_forward_fd_R(M: np.ndarray, _: np.ndarray):
    return np.abs(M[..., 1, 0] / M[..., 0, 0]) ** 2


def _np_forward_fd_T(M: np.ndarray, t_pow: np.ndarray):
    return np.abs(1 / M[..., 0, 0]) ** 2 * t_pow


def _np_forward_fd_r(M: np.ndarray, _: np.ndarray):
    r = M[..., 1, 0] / M[..., 0, 0]
    return r.real, r.imag


def _np_forward_fd_t(M: np.ndarray, t_pow: np.ndarray):
    t = (1 / M[..., 0, 0]) * t_pow
    return t.real, t.imag


def _np_forward_fd_component(M: np.ndarray, t_pow: np.ndarray, component: str, part: str):
    value = M[..., 1, 0] / M[..., 0, 0] if component == 'r' else (1 / M[..., 0, 0]) * t_pow
    return getattr(value, part)


def _np_forward_td_r(M: np.ndarray, _: np.ndarray):
    return _np_td_transform(M[..., 1, 0] / M[..., 0, 0])


def _np_forward_td_t(M: np.ndarray, _: np.ndarray):
    return (_np_td_transform(1 / M[..., 0, 0]),)


forward_func_numpy: Dict[str, Callable] = {
    'dict': _np_signal_forward_dict,
    'all': _np_signal_forward_all,
    'fd_R': _np_forward_fd_R,
    'fd_r': _np_forward_fd_r,
    'fd_T': _np_forward_fd_T,
    'fd_t': _np_forward_fd_t,
    'fd_r_real': lambda M, t_pow: _np_forward_fd_component(M, t_pow, 'r', 'real'),
    'fd_r_imag': lambda M, t_pow: _np_forward_fd_component(M, t_pow, 'r', 'imag'),
    'fd_t_real': lambda M, t_pow: _np_forward_fd_component(M, t_pow, 't', 'real'),
    'fd_t_imag': lambda M, t_pow: _np_forward_fd_component(M, t_pow, 't', 'imag'),
    'td_r': _np_forward_td_r,
    'td_t': _np_forward_td_t,
    'R': _np_signal_forward_r,
    'T': _np_signal_forward_t,
}
