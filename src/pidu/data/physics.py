import os
from subprocess import check_output as sp_check_output
from time import gmtime, perf_counter, strftime
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
import torch

from pidu.data.optical_parameters import OpticalParameters
from pidu.data.utils import (
    NUMPY_EPSILON,
    forward_func,
    forward_func_numpy,
)
from pidu.paths import OUTPUTS_DIR

EPSILON = torch.finfo(torch.float64).eps

_TORCH_TO_NUMPY_DTYPE = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
}

dict_add_dims = {
    'nxlxa': lambda x: x,
    'lxa': lambda x: x[None, ...],
    'nxa': lambda x: x[:, None, ...],
    'a': lambda x: x[None, None, ...],
}

dict_dim_sizes = {
    'nxlxa': lambda x: [x[0], x[1], x[2]],
    'lxa': lambda x: [1, x[0], x[1]],
    'nxa': lambda x: [x[0], 1, x[1]],
    'a': lambda x: [1, 1, x[0]],
}


def remap_params(input_mode: str, params: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
    return dict_add_dims[input_mode](params), dict_dim_sizes[input_mode](params.shape)


def _log_timing(
    device_label: str,
    dims: List[int],
    total_s: float,
    timings: List[float],
    verbose: bool = False,
) -> None:
    git_hash = sp_check_output(['git', 'rev-parse', '--short', 'HEAD']).decode('ascii').strip()
    date = strftime("%Y%m%d-%H_%M", gmtime())
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    row = '\t'.join(str(x) for x in [date, git_hash, device_label, *dims, total_s, *timings])
    with open(OUTPUTS_DIR / 'physics_timings.csv', 'a') as f:
        f.write(f"{row}\n")
    if verbose:
        print(f"Save to timings.csv: {row}")


class TmMethod:
    def __init__(self, **kwargs) -> None:
        self.dtype = self._resolve_dtype(kwargs.pop('dtype', np.float64), np.float64)
        self.dtc = self._resolve_dtype(kwargs.pop('dtc', np.complex128), np.complex128)
        self.device = 'cpu'
        self.time_c = kwargs.pop('time_c', False)
        self.return_mode = kwargs.pop('return_mode', 'dict')
        osc_model_name = kwargs.pop('osc_model', 'drude_lorentz')
        return_mode_osc = kwargs.pop('return_mode_osc', 'forward')
        self.osc_model = OscillatorModelNumpy(osc_model_name, return_mode_osc, dtype=self.dtc)
        self.forward_func = forward_func_numpy

    def __call__(self, params: Any, wn: Any, **kwargs):
        t_call_s = perf_counter()
        wn_np = self._to_numpy(wn, self.dtype)
        params_np = self._to_numpy(params, self.dtype)
        res, dims, timings = self.forward(params_np, wn_np, **kwargs)
        t_call_e = perf_counter()
        if self.time_c:
            _log_timing('cpu', dims, t_call_e - t_call_s, timings, verbose=False)
        return res

    def forward(self, params: np.ndarray, wn: np.ndarray, **kwargs):
        input_mode = kwargs.pop('input_mode', 'nxlxa')
        assert len(input_mode) == 1 + 2 * (params.ndim - 1), (
            f"Input mode is not compatible with the input dimensions "
            f"{len(input_mode)}-{1 + 2 * (params.ndim - 1)}."
        )

        wn = np.where(wn == 0, wn + NUMPY_EPSILON, wn)
        freq = 1 / wn
        params, (num_samples, num_layers, _) = remap_params(input_mode, params)
        th_0_layers = params[..., 0]
        thickness = params[..., 1]
        opt_params = params[..., 2:]

        n = kwargs.pop('n', None)
        t_n_s = perf_counter()
        if n is None:
            resp_osc = self.osc_model(wn, opt_params, input_mode)
            n, _ = resp_osc if self.osc_model.return_mode == 'forward' else resp_osc[0]
        else:
            n = self._to_numpy(n, self.dtc)
        t_n_e = perf_counter()

        num_wn = wn.shape[-1]
        n_basic = np.ones((num_samples, num_layers + 2, num_wn), dtype=self.dtc)
        d_basic = np.ones((num_samples, num_layers + 2), dtype=self.dtype) * 1e12
        d_basic[:, 1:-1] = thickness
        n_basic[:, 1:-1] = n
        th_zeros = np.zeros((num_samples, 1), dtype=self.dtype)
        th_0 = np.concatenate((th_zeros, th_0_layers, th_zeros), axis=1)

        t_rt_s = perf_counter()
        res = self.coh_tmm('s', n_basic, d_basic, th_0, freq)
        t_rt_e = perf_counter()
        return res, [num_samples, num_layers, num_wn], [t_n_e - t_n_s, t_rt_e - t_rt_s]

    def coh_tmm(
        self,
        pol: str,
        n_list: np.ndarray,
        d_list: np.ndarray,
        th_0: np.ndarray,
        wn: np.ndarray,
    ):
        num_samples, num_layers, num_wn = n_list.shape
        num_calc_layers = num_layers - 2
        M_list = np.zeros((num_samples, num_layers, num_wn, 2, 2), dtype=self.dtc)
        A_tensor = np.zeros((num_samples, num_calc_layers, num_wn, 2, 2), dtype=self.dtc)
        B_tensor = np.ones((num_samples, num_calc_layers, num_wn, 2, 2), dtype=self.dtc)

        th_list = self._list_snell(n_list, th_0)
        kz_list = 2 * np.pi * n_list * np.cos(th_list) / wn
        delta = kz_list * d_list[..., None]
        delta_to_check = delta[:, 1:-1].copy()
        mask = delta_to_check.imag > 35
        delta_to_check[mask] = delta_to_check[mask].real + 35j
        delta[:, 1:-1] = delta_to_check

        t_list = self._interface_t(pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:])
        r_list = self._interface_r(pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:])

        A_tensor[..., 0, 0] = np.exp(-1j * delta[:, 1:-1])
        A_tensor[..., 1, 1] = np.exp(1j * delta[:, 1:-1])
        B_tensor[..., 0, 1] = r_list[:, 1:]
        B_tensor[..., 1, 0] = r_list[:, 1:]

        t_inv_0 = 1 / (t_list[:, 0] + NUMPY_EPSILON)
        t_inv_1 = 1 / (t_list[:, 1:] + NUMPY_EPSILON)
        M_list[:, 1:-1] = t_inv_1[..., None, None] * np.matmul(A_tensor, B_tensor)

        Mtilde = np.tile(np.eye(2, dtype=self.dtc), (num_samples, num_wn, 1, 1))
        for i in range(1, num_layers - 1):
            Mtilde = np.matmul(Mtilde, M_list[:, i])

        arr = np.ones_like(Mtilde)
        arr[..., 0, 1] = r_list[:, 0]
        arr[..., 1, 0] = r_list[:, 0]
        M = np.matmul(arr * t_inv_0[..., None, None], Mtilde)

        t_pow = self._transmitted_power_factor(pol, n_list[:, 0], n_list[:, -1], th_0[:, 0], th_list[:, -1])
        res = self.forward_func[self.return_mode](M, t_pow)
        if self.return_mode == 'dict':
            res['n'] = n_list
        return res

    @staticmethod
    def _resolve_dtype(value, default):
        if isinstance(value, torch.dtype):
            return _TORCH_TO_NUMPY_DTYPE.get(value, default)
        return value

    def _to_numpy(self, value: Any, dtype):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy().astype(dtype)
        return np.asarray(value, dtype=dtype)

    def _list_snell(self, n_list: np.ndarray, th_0: np.ndarray):
        sin_th_0 = np.sin(th_0)[..., None]
        n0 = n_list[:, 0, :][:, None, :]
        return np.arcsin(n0 * sin_th_0 / (n_list + NUMPY_EPSILON))

    @staticmethod
    def _transmitted_power_factor(pol: str, n_i, n_f, th_i, th_f):
        cos_tf = np.cos(th_f)
        cos_ti = np.cos(th_i)[:, None]
        if pol == 's':
            return np.real(n_f * cos_tf) / (np.real(n_i * cos_ti) + NUMPY_EPSILON)
        if pol == 'p':
            return np.real(n_f * np.conj(cos_tf)) / (np.real(n_i * np.conj(cos_ti)) + NUMPY_EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")

    @staticmethod
    def _interface_r(polarization, n_i, n_f, th_i, th_f):
        cos_th_i = np.cos(th_i)
        cos_th_f = np.cos(th_f)
        if polarization == 's':
            return (n_i * cos_th_i - n_f * cos_th_f) / (n_i * cos_th_i + n_f * cos_th_f + NUMPY_EPSILON)
        if polarization == 'p':
            return (n_f * cos_th_i - n_i * cos_th_f) / (n_f * cos_th_i + n_i * cos_th_f + NUMPY_EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")

    @staticmethod
    def _interface_t(polarization, n_i, n_f, th_i, th_f):
        cos_th_i = np.cos(th_i)
        cos_th_f = np.cos(th_f)
        if polarization == 's':
            return 2 * n_i * cos_th_i / (n_i * cos_th_i + n_f * cos_th_f + NUMPY_EPSILON)
        if polarization == 'p':
            return 2 * n_i * cos_th_i / (n_f * cos_th_i + n_i * cos_th_f + NUMPY_EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")


class OscillatorModel:
    def __init__(self, model: str = 'drude_lorentz', return_mode: str = 'forward', **kwargs) -> None:
        self.return_mode = return_mode
        self.osc_model: Callable
        self.epsilon: torch.Tensor = kwargs.pop('epsilon', EPSILON)
        self.add_correcting_term = True

        self.wn1: torch.Tensor
        self.wn2: torch.Tensor

        self.mapping_dict = {
            'drude_lorentz': self.drude_lorentz,
            'drude_lorentz_dp': self.drude_lorentz_dp,
        }
        self.assign_model(model, **kwargs)

    def __call__(
        self,
        wn: torch.Tensor | NDArray,
        params: torch.Tensor | NDArray,
        input_mode: str,
    ) -> torch.Tensor:
        params, _ = remap_params(input_mode, params)

        wn = torch.where(wn == 0, wn + EPSILON, wn)
        assert wn.sum() > 0, "Wavenumber cannot be zero."

        if isinstance(wn, np.ndarray):
            wn = torch.tensor(wn, dtype=torch.float32, device='cpu')
        if isinstance(params, np.ndarray):
            params = torch.tensor(params, dtype=torch.float32, device='cpu')

        self.wn = wn
        if self.wn.ndim == 1:
            self.wn1 = wn[None, None, None, ...]
            self.wn2 = (wn ** 2)[None, None, None, ...]
        else:
            self.wn1 = wn[:, None, None, :]
            self.wn2 = (wn ** 2)[:, None, None, :]

        (n, e), oscs_p = self.osc_model(params)

        if self.return_mode == 'forward':
            return (n, e)
        if self.return_mode == 'backward':
            return self.osc_model_dp(params, n, oscs_p)
        if self.return_mode == 'both':
            dn_dp = self.osc_model_dp(params, n, oscs_p)
            return (n, e), dn_dp
        raise ValueError(f"Return mode {self.return_mode} not supported.")

    def assign_model(self, model: str) -> None:
        if model not in self.mapping_dict:
            raise ValueError(f"Model {model} not supported.")
        self.osc_model = self.mapping_dict[model]
        self.osc_model_dp = self.mapping_dict[f"{model}_dp"]

    def _drude_term(self, wp: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return ((wp ** 2)[..., None]) / (-self.wn2[0, ...] - 1j * g[..., None] * self.wn1[0, ...] + EPSILON)

    def drude_lorentz(self, params: torch.Tensor):
        e_inf = params[..., 0][..., None]
        drude_p, drude_g = params[..., 1], params[..., 2]
        oscs = params[..., 3:]
        n_oscs = oscs.shape[-1] // 3
        n_layers = oscs.shape[-2]
        n_samples = oscs.shape[-3]
        correcting_term = torch.zeros_like(e_inf)

        oscs = oscs.view(n_samples, n_layers, n_oscs, 3)
        mask_0 = (oscs == 0).any(dim=-1)[..., None]
        oscs = oscs * (~mask_0)

        oscs_1 = (oscs[..., 0] ** 2)[..., None]
        oscs_2 = (oscs[..., 1] ** 2)[..., None]
        oscs_3 = (oscs[..., 2])[..., None]

        denom = oscs_1 - self.wn2 - 1j * oscs_3 * self.wn1 + EPSILON
        oscs_sum = torch.sum(oscs_2 / denom, 2)
        drude_term = self._drude_term(drude_p, drude_g)
        if self.add_correcting_term:
            correcting_term = self._drude_term(torch.ones_like(drude_p), torch.ones_like(drude_g))

        e = e_inf + oscs_sum + drude_term + correcting_term
        return (torch.sqrt(e), e), (oscs_1, oscs_2, oscs_3)

    def drude_lorentz_dp(
        self,
        params: torch.Tensor,
        n: torch.Tensor,
        osc_p: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        n_samples, n_layers, n_oscs, n_wn = n.shape[0], n.shape[1], params.shape[-1] // 3, n.shape[-1]

        de_dp = torch.ones((n_samples, n_layers, 1 + n_oscs * 3, n_wn), dtype=n.dtype, device=n.device)
        dn_de = 1 / (2 * n)

        oscs_1, oscs_2, oscs_3 = osc_p
        den = oscs_1 - self.wn2 - 1j * oscs_3 * self.wn1

        de_dp0 = -2 * torch.sqrt(oscs_1) * oscs_2 / (den ** 2)
        de_dp1 = 2 * torch.sqrt(oscs_2) / den
        de_dp2 = 1j * self.wn1 * oscs_2 / (den ** 2)

        de_dp[:, :, 1:, :] = torch.stack((de_dp0, de_dp1, de_dp2), dim=2).view(
            n_samples, n_layers, n_oscs * 3, n_wn
        )
        return dn_de[..., None] * torch.transpose(de_dp, 2, 3)


class OscillatorModelNumpy:
    def __init__(self, model: str = 'drude_lorentz', return_mode: str = 'forward', **kwargs) -> None:
        if return_mode != 'forward':
            raise NotImplementedError("OscillatorModelNumpy currently supports return_mode_osc='forward' only.")
        self.return_mode = return_mode
        self.dtype = kwargs.pop('dtype', np.complex128)
        self.epsilon = NUMPY_EPSILON
        self.add_correcting_term = True
        self.mapping_dict = {'drude_lorentz': self.drude_lorentz}
        self.assign_model(model)

    def assign_model(self, model: str) -> None:
        if model not in self.mapping_dict:
            raise ValueError(f"Model {model} not supported.")
        self.osc_model = self.mapping_dict[model]

    def __call__(self, wn: np.ndarray, params: np.ndarray, input_mode: str):
        params, _ = remap_params(input_mode, params)
        params = np.asarray(params, dtype=self.dtype)
        wn = np.asarray(wn, dtype=self.dtype)
        wn = np.where(wn == 0, wn + self.epsilon, wn)
        if wn.ndim == 1:
            self.wn1 = wn[None, None, None, :]
            self.wn2 = (wn ** 2)[None, None, None, :]
        else:
            self.wn1 = wn[:, None, None, :]
            self.wn2 = (wn ** 2)[:, None, None, :]
        return self.osc_model(params)

    def _drude_term(self, wp: np.ndarray, g: np.ndarray) -> np.ndarray:
        denom = -self.wn2[0, ...] - 1j * g[..., None] * self.wn1[0, ...] + self.epsilon
        return ((wp ** 2)[..., None]) / denom

    def drude_lorentz(self, params: np.ndarray):
        e_inf = params[..., 0][..., None]
        drude_p = params[..., 1]
        drude_g = params[..., 2]
        oscs = params[..., 3:]
        n_wn = self.wn1.shape[-1]

        if oscs.shape[-1] == 0:
            osc_term = np.zeros(drude_p[..., None].shape[:-1] + (n_wn,), dtype=self.dtype)
        else:
            n_oscs = oscs.shape[-1] // 3
            oscs = oscs.reshape(params.shape[0], params.shape[1], n_oscs, 3)
            mask = np.any(oscs == 0, axis=-1, keepdims=True)
            oscs = np.where(mask, 0.0, oscs)
            oscs_1 = (oscs[..., 0] ** 2)[..., None]
            oscs_2 = (oscs[..., 1] ** 2)[..., None]
            oscs_3 = (oscs[..., 2])[..., None]
            denom = oscs_1 - self.wn2 - 1j * oscs_3 * self.wn1 + self.epsilon
            osc_term = np.sum(oscs_2 / denom, axis=2)

        drude_term = self._drude_term(drude_p, drude_g)
        correction = (
            self._drude_term(np.ones_like(drude_p), np.ones_like(drude_g))
            if self.add_correcting_term
            else np.zeros_like(drude_term)
        )

        e = e_inf + osc_term + drude_term + correction
        return np.sqrt(e).astype(self.dtype), e.astype(self.dtype)


class TmMethodPyTorch:
    def __init__(self, **kwargs) -> None:
        self.dtype = kwargs.pop('dtype', torch.float32)
        self.dtc = kwargs.pop('dtc', torch.complex64)
        self.device = kwargs.pop('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.time_c = kwargs.pop('time_c', False)

        osc_model_name = kwargs.pop('osc_model', 'drude_lorentz')
        return_mode_osc = kwargs.pop('return_mode_osc', 'forward')
        self.osc_model = OscillatorModel(osc_model_name, return_mode_osc)

        self.return_mode = kwargs.pop('return_mode', 'dict')
        self.forward_func = forward_func

    def __call__(
        self,
        params: NDArray | torch.Tensor | OpticalParameters,
        wn: Any,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Dict[str, torch.Tensor]:
        t_call_s = perf_counter()

        if not isinstance(wn, torch.Tensor):
            wn = torch.tensor(wn, dtype=self.dtype, device=self.device)
        if isinstance(params, np.ndarray):
            params = torch.tensor(params, dtype=self.dtype, device=self.device)

        res, dims, timings = self.forward(params, wn, **kwargs)
        t_call_e = perf_counter()

        if self.time_c:
            device_label = torch.cuda.get_device_name() if self.device == 'cuda' else 'cpu'
            _log_timing(device_label, dims, t_call_e - t_call_s, timings, verbose=True)

        return res

    @staticmethod
    def _transmitted_power_factor(pol: str, n_i, n_f, th_i, th_f):
        cos_tf = torch.cos(th_f)
        cos_ti = torch.cos(th_i)[:, None]
        if pol == 's':
            return (n_f * cos_tf).real / ((n_i * cos_ti).real + EPSILON)
        if pol == 'p':
            return (n_f * torch.conj(cos_tf)).real / ((n_i * torch.conj(cos_ti)).real + EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")

    def _list_snell(self, n_list: torch.Tensor, th_0: torch.Tensor):
        sin_th_0 = torch.sin(th_0).unsqueeze(2)
        return torch.arcsin(n_list[:, 0, :].unsqueeze(1) * sin_th_0 / (n_list + EPSILON))

    def _interface_r(self, polarization, n_i, n_f, th_i, th_f):
        th_i_cos = torch.cos(th_i)
        th_f_cos = torch.cos(th_f)
        if polarization == 's':
            return (n_i * th_i_cos - n_f * th_f_cos) / (n_i * th_i_cos + n_f * th_f_cos + EPSILON)
        if polarization == 'p':
            return (n_f * th_i_cos - n_i * th_f_cos) / (n_f * th_i_cos + n_i * th_f_cos + EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")

    def _interface_t(self, polarization, n_i, n_f, th_i, th_f):
        th_i_cos = torch.cos(th_i)
        th_f_cos = torch.cos(th_f)
        if polarization == 's':
            return 2 * n_i * th_i_cos / (n_i * th_i_cos + n_f * th_f_cos + EPSILON)
        if polarization == 'p':
            return 2 * n_i * th_i_cos / (n_f * th_i_cos + n_i * th_f_cos + EPSILON)
        raise ValueError("Polarization must be 's' or 'p'")

    def coh_tmm(
        self,
        pol: str,
        n_list: torch.Tensor,
        d_list: torch.Tensor,
        th_0: torch.Tensor,
        wn: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Dict[str, torch.Tensor]:
        num_samples, num_layers, num_wn = n_list.shape[-3], n_list.shape[-2], n_list.shape[-1]
        num_calc_layers = num_layers - 2

        M_list = torch.zeros((num_samples, num_layers, num_wn, 2, 2), dtype=self.dtc, device=self.device)
        A_tensor = torch.zeros((num_samples, num_calc_layers, num_wn, 2, 2), dtype=self.dtc, device=self.device)
        B_tensor = torch.ones((num_samples, num_calc_layers, num_wn, 2, 2), dtype=self.dtc, device=self.device)

        th_list = self._list_snell(n_list, th_0)
        kz_list = 2 * torch.pi * n_list * torch.cos(th_list) / wn
        delta = kz_list * d_list.unsqueeze(2)

        delta_to_check = delta[:, 1:num_layers - 1]
        mask = delta_to_check.imag > 35
        delta_to_check[mask] = delta_to_check[mask].real + 35j
        delta[:, 1:num_layers - 1] = delta_to_check

        t_list = self._interface_t(pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:])
        r_list = self._interface_r(pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:])

        A_tensor[..., 0, 0] = torch.exp(-1j * delta[:, 1:num_layers - 1])
        A_tensor[..., 1, 1] = torch.exp(1j * delta[:, 1:num_layers - 1])
        B_tensor[..., 0, 1] = r_list[:, 1:]
        B_tensor[..., 1, 0] = r_list[:, 1:]

        t_values_inv_0 = 1 / (t_list[:, 0] + EPSILON)
        t_values_inv_1 = 1 / (t_list[:, 1:] + EPSILON)

        M_list[:, 1:num_layers - 1] = (
            t_values_inv_1.view(num_samples, num_calc_layers, num_wn, 1, 1)
            * torch.matmul(A_tensor, B_tensor)
        )

        Mtilde = torch.eye(2, dtype=self.dtc, device=self.device).repeat(num_samples, num_wn, 1, 1)
        for i in range(1, num_layers - 1):
            Mtilde = torch.matmul(Mtilde, M_list[:, i, ...])

        arr = torch.ones((num_samples, num_wn, 2, 2), dtype=self.dtc, device=self.device)
        arr[..., 0, 1] = r_list[:, 0]
        arr[..., 1, 0] = r_list[:, 0]
        M = torch.matmul(arr * t_values_inv_0[..., None, None], Mtilde)

        t_pow = self._transmitted_power_factor(pol, n_list[:, 0], n_list[:, -1], th_0[:, 0], th_list[:, -1])
        res = self.forward_func[self.return_mode](M, t_pow)
        if self.return_mode == 'dict':
            res['n'] = n_list
        return res

    def forward(self, params: torch.Tensor | OpticalParameters, wn: torch.Tensor, **kwargs):
        input_mode = kwargs.pop('input_mode', 'nxlxa')
        assert len(input_mode) == 1 + 2 * (params.ndim - 1), (
            f"Input mode is not compatible with the input dimensions "
            f"{len(input_mode)}-{1 + 2 * (params.ndim - 1)}."
        )

        if isinstance(params, torch.Tensor):
            params, (num_samples, num_layers, _) = remap_params(input_mode, params)
        else:
            params = params[None]
            num_samples, num_layers, _ = params.shape

        num_wn = wn.shape[-1]
        th_0_pad = torch.zeros((num_samples, 1), dtype=self.dtype, device=self.device)
        th_0 = torch.cat((th_0_pad, params[..., 0], th_0_pad), dim=1)
        thickness = params[..., 1]
        opt_params = params[..., 2:]

        wn = torch.where(wn == 0, wn + EPSILON, wn)
        assert wn.sum() > 0, "Wavenumber cannot be zero."
        freq = 1 / wn

        n = kwargs.pop('n', None)
        t_n_s = perf_counter()
        if n is None:
            resp_osc = self.osc_model(wn, opt_params, input_mode)
            n, _ = resp_osc[0] if self.osc_model.return_mode == 'both' else resp_osc
        elif not isinstance(n, torch.Tensor):
            n = torch.tensor(n, dtype=self.dtc, device=self.device)
        t_n_e = perf_counter()

        t_rt_s = perf_counter()
        n_basic = torch.ones(num_samples, num_layers + 2, num_wn, dtype=self.dtc, device=self.device)
        d_basic = torch.ones(num_samples, num_layers + 2, dtype=self.dtype, device=self.device) * 1e12
        d_basic[:, 1:-1] = thickness
        n_basic[:, 1:-1] = n

        res = self.coh_tmm('s', n_basic, d_basic, th_0, freq)
        t_rt_e = perf_counter()

        return res, [num_samples, num_layers, num_wn], [t_n_e - t_n_s, t_rt_e - t_rt_s]


class NoTmm:
    _EXPORT_MODE_IS_TUPLE = {
        'fd_R': 0,
        'fd_r': 1,
        'fd_T': 0,
        'fd_t': 1,
        'fd_r_real': 0,
        'fd_r_imag': 0,
        'fd_t_real': 0,
        'fd_t_imag': 0,
        'td_r': 0,
        'td_t': 0,
        'R': 1,
        'T': 1,
    }

    def __init__(self, dt, dv, export_mode: str) -> None:
        self.return_tuple = self._EXPORT_MODE_IS_TUPLE.get(export_mode, 1)
        self.dtype = dt
        self.device = dv

    def __call__(
        self,
        p: torch.Tensor,
        wn: torch.Tensor,
        *args,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if self.return_tuple:
            return (
                torch.zeros(p.shape[0], wn.shape[-1], dtype=self.dtype, device=self.device),
                torch.zeros(p.shape[0], wn.shape[-1], dtype=self.dtype, device=self.device),
            )
        return torch.zeros(p.shape[0], wn.shape[-1], dtype=self.dtype, device=self.device)
