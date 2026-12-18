import argparse
import io
import os
import sys
import time
from os.path import join as path_join
from typing import Any, Dict, List, Tuple

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from pidu.config import noise_file_suffix, usecase
from pidu.data.optical_parameters import OpticalParameters
from pidu.data.physics import TmMethodPyTorch
from pidu.data.utils import (
    create_wn,
    generate_noise_profile_uc2,
    generate_noise_profile_uc2_sys1,
    get_matches,
    np2pt,
    pt2np,
)
from pidu.paths import DATASETS_DIR, EXPERIMENTAL_DIR, LABELS_DIR, OUTPUTS_DIR, ROOT


def measured_file(*parts) -> str:
    path = EXPERIMENTAL_DIR.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the SrTiO3 measurements (spectra, expert fits and the residuals used "
            "as structured noise): pidu-hub download --what experimental --usecase 2"
        )
    return str(path)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
random_seed = 199
np.random.seed(random_seed)

n_system_parameters = 5 + 2 * 3


def _build_system_params(
    *,
    model: str,
    prop_dir: str,
    wn_ran: Tuple[int, int, int],
    thickness_cm: float,
    return_mode: str,
    pred_osc: bool,
    region_width: List[int] | None = None,
    anchors: List[float] | None = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        'model': model,
        'domain': 'fd',
        'prop_dir': prop_dir,
        'wn_spacing': 'linear',
        'wn_ran': wn_ran,
    }
    if region_width is not None:
        params['region_width'] = region_width
    if anchors is not None:
        params['anchors'] = anchors
    params.update({
        'thickness': thickness_cm,
        'return_mode': return_mode,
        'p_init': torch.zeros(n_system_parameters, dtype=dtype, device=device),
        'signal_th': 0.8,
        'pred_sys': True,
        'pred_osc': pred_osc,
    })
    return params


system_params_case1 = _build_system_params(
    model='SSD',
    prop_dir='t',
    wn_ran=(1, 2000 + 1, 2048),
    region_width=[250],
    anchors=[250 * (5 / 4)],
    thickness_cm=0.005,
    return_mode='fd_T',
    pred_osc=True,
)

p_gen_usecase1: Dict[str, Any] = {
    'case': 'main',
    'n_samples': 2**12,
    'n_layers': 1,
    'num_sys_params': n_system_parameters,
    'sampling': 'uniform',
    'wgn_factor': 0.000,
    'y_return_mode': 'both',
    'th0': [(0, 0)],
    'd': [(0.005, 0.005)],
    'e_inf': [(1, 8)],
    'drude_p': [(0, 0)],
    'drude_g': [(0, 0)],
    'oscs_start': [((0, 0),), ((0, 0),), ((0, 0),)],
    'oscs_end': [((0, 0),), ((0, 0),), ((0, 0),)],
    'w0': [[(100, 425), (575, 925), (1075, 1425), (1575, 1925)]],
    'wp': [[(50, 125), (50, 125), (50, 125), (50, 125)]],
    'g': [[(50, 125), (50, 125), (50, 125), (50, 125)]],
    'forced_scale': {'system1': [[-1, -1, -1, -1]]},
    'oscs_chance': 0.75,
}

thickness2 = 0.00275
p_gen_usecase2: Dict[str, Any] = {
    'case': 'main',
    'n_layers': 1,
    'num_sys_params': n_system_parameters,
    'sampling': 'uniform',
    'wgn_factor': 0.005,
    'y_return_mode': 'both',
    'th0': [(0, 0)],
    'd': {0: [(0.006061516148, 0.006061516148)], 1: [(thickness2, thickness2)]},
    'e_inf': [(5, 6)],
    'drude_p': [(0, 0)],
    'drude_g': [(0, 0)],
    'oscs_start': [((10, 100),), ((1400, 1700),), ((4, 20),)],
    'oscs_end': [((0, 0),), ((0, 0),), ((0, 0),)],
    'w0': [[(125, 200), (400, 600)]],
    'wp': [[(50, 400), (500, 700)]],
    'g': [[(0.5, 3.5), (10, 30)]],
    'forced_scale': {'system1': [[1, 0]]},
    'oscs_chance': 0.95,
}

system_params_case2_1 = _build_system_params(
    model='SSD',
    prop_dir='r',
    wn_ran=(1, 1024 + 1, 2048),
    region_width=[256, 16],
    anchors=[256 * (5 / 4), 16 * (5 / 4)],
    thickness_cm=0.006061516148,
    return_mode='fd_R',
    pred_osc=True,
)
system_params_case2_2 = _build_system_params(
    model='CNN',
    prop_dir='t',
    wn_ran=(1, 1 + 90, 512),
    thickness_cm=thickness2,
    return_mode='fd_t',
    pred_osc=False,
)


def _init_single_system_params(sys_dict: Dict[str, Any], device: str) -> None:
    sys_dict['wn'] = create_wn(sys_dict['wn_spacing'], sys_dict['wn_ran'], device, dtype)
    sys_dict['p_init'][:3] = torch.tensor([0, sys_dict['thickness'], 0], dtype=dtype, device=device)
    if 'region_width' in sys_dict:
        wn_span = sys_dict['wn_ran'][1] - sys_dict['wn_ran'][0]
        sys_dict['n_regions_per_scale'] = [int(wn_span / w) for w in sys_dict['region_width']]


def init_systems_params(sys1, sys2: None = None, device: str = 'cpu') -> Dict[str, Any]:
    _init_single_system_params(sys1, device)
    if sys2 is not None:
        _init_single_system_params(sys2, device)
    return {'system1': sys1, 'system2': sys2}


class ParametersSetGenerator:
    _DEFAULT_SYS_PARS_NAMES = [
        'th0', 'd', 'e_inf', 'drude_p', 'drude_g',
        'w0_before', 'wp_before', 'g_before',
        'w0_after', 'wp_after', 'g_after',
    ]

    def __init__(
        self,
        case: str = 'main',
        mode: str = 'torch',
        device: str = 'cpu',
        dtype: Any = torch.float64,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.data_mode = mode
        self.parameters: Dict[str, OpticalParameters] = {}
        self.parameters_ranges: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self.case = case
        self.last_case = ''
        self.cases = {'main': self._case_main}
        self.data_directory = str(DATASETS_DIR)

    def __call__(
        self,
        p_gen: Dict[str, Any],
        case: str = 'main',
        set_name: str = 'all',
        **kwds,
    ) -> Dict[str, OpticalParameters] | OpticalParameters | None:
        n_samples = kwds.get('n_samples', None)
        if n_samples is not None:
            p_gen['n_samples'] = n_samples
        return self.create(p_gen, case, set_name, **kwds)

    def __str__(self):
        return f"ParametersSetGenerator(case={self.case})"

    @staticmethod
    def _sample_oscillator_triplet(
        w0_range: NDArray[np.float64],
        wp_range: NDArray[np.float64],
        g_range: NDArray[np.float64],
        n_samples: int,
        oscs_chance: float,
    ) -> NDArray[np.float64]:
        w0 = np.random.uniform(w0_range[0], w0_range[1], (n_samples,))
        wp = np.random.uniform(wp_range[0], wp_range[1], (n_samples,))
        g = np.random.uniform(g_range[0], g_range[1], (n_samples,))
        active = np.random.choice([0, 1], n_samples, p=[1 - oscs_chance, oscs_chance])
        return np.stack([w0, wp, g], axis=-1) * active[:, None]

    def _case_main(self, p_gen, **kwargs) -> OpticalParameters:
        n_samples = p_gen.get('n_samples', 64)
        n_layers = p_gen.get('n_layers', 1)
        oscs_chance = p_gen.get('oscs_chance', 1)
        self.sys_pars_names = list(self._DEFAULT_SYS_PARS_NAMES)

        (
            th0_r, d_r, e_inf_r, drude_p_r, drude_g_r,
            w0_b, wp_b, g_b, w0_a, wp_a, g_a,
            w0_r, wp_r, g_r,
        ) = self._get_optical_params(p_gen, n_layers)

        th0_r = np.array(th0_r)
        max_oscs = max(len(x) for x in w0_r)
        data = np.zeros((n_samples, n_layers, self.n_sys_pars + 3 * max_oscs))
        data[:, :, 0] = np.random.uniform(th0_r[0, 0], th0_r[0, 1], (n_samples, n_layers))

        scalar_ranges = (d_r, e_inf_r, drude_p_r, drude_g_r)
        for i_layer in range(n_layers):
            for col_idx, param_range in enumerate(scalar_ranges, start=1):
                data[:, i_layer, col_idx] = np.random.uniform(
                    param_range[i_layer, 0], param_range[i_layer, 1], (n_samples,)
                )

            data[:, i_layer, 5:8] = self._sample_oscillator_triplet(
                w0_b[i_layer], wp_b[i_layer], g_b[i_layer], n_samples, oscs_chance
            )
            data[:, i_layer, 8:11] = self._sample_oscillator_triplet(
                w0_a[i_layer], wp_a[i_layer], g_a[i_layer], n_samples, oscs_chance
            )

            for i_oscs in range(len(w0_r[i_layer])):
                start = self.n_sys_pars + 3 * i_oscs
                data[:, i_layer, start:start + 3] = self._sample_oscillator_triplet(
                    w0_r[i_layer][i_oscs],
                    wp_r[i_layer][i_oscs],
                    g_r[i_layer][i_oscs],
                    n_samples,
                    oscs_chance,
                )

        return OpticalParameters(
            th0=data[..., 0],
            d=data[..., 1],
            eps_inf=data[..., 2],
            drude_p=data[..., 3],
            drude_g=data[..., 4],
            w0_before=data[..., 5],
            wp_before=data[..., 6],
            g_before=data[..., 7],
            w0_after=data[..., 8],
            wp_after=data[..., 9],
            g_after=data[..., 10],
            opt_params=data[..., self.n_sys_pars:],
            dtype=self.dtype,
            device=self.device,
        )

    def _get_optical_params(
        self,
        user_values: Dict[str, List[Tuple[float]]],
        n_layers: int,
    ) -> Tuple[NDArray[np.float64], ...]:
        params = []
        for name in self.sys_pars_names:
            val = user_values.get(name)
            if val is None:
                raise ValueError(f"Missing required parameter '{name}' in user_values.")
            if isinstance(val, (list, tuple)) and len(val) == n_layers:
                params.append(np.array(val))
            else:
                params.append(np.array([val] * n_layers))

        for osc_key in ('w0', 'wp', 'g'):
            params.append(np.array(user_values.get(osc_key, [])))
        return tuple(params)

    def _get_min_max(self, params: OpticalParameters) -> Dict[str, Tuple[float, float]]:
        if not isinstance(params, OpticalParameters):
            raise TypeError(f"Type {type(params)} not supported. Expected OpticalParameters.")

        data = params[None]
        minmax = np.zeros((self.n_sys_pars, 2))
        minmax_osc = np.zeros((3, 2))
        minmax_osc[:, 0] = 1e10

        for i in range(self.n_sys_pars):
            minmax[i, 0] = max(0, torch.min(data[..., i]).item())
            minmax[i, 1] = torch.max(data[..., i]).item()

        n_oscs = (data.shape[-1] - self.n_sys_pars) // 3
        for i in range(n_oscs):
            base = self.n_sys_pars + 3 * i
            for offset in range(3):
                active_vals = data[data[..., base + offset] > 0][:, base + offset]
                minmax_osc[offset, 0] = min(minmax_osc[offset, 0], torch.min(active_vals).item())
                minmax_osc[offset, 1] = max(minmax_osc[offset, 1], torch.max(active_vals).item())

        dict_result = {self.sys_pars_names[i]: (minmax[i, 0], minmax[i, 1]) for i in range(self.n_sys_pars)}
        dict_result.update({
            'w0': (minmax_osc[0, 0], minmax_osc[0, 1]),
            'wp': (minmax_osc[1, 0], minmax_osc[1, 1]),
            'g': (minmax_osc[2, 0], minmax_osc[2, 1]),
        })
        return dict_result

    def _rewrite_p_case(self, p_gen) -> Dict[str, Any]:
        p_gen = p_gen.copy()
        for src_key, suffix in (('oscs_start', 'before'), ('oscs_end', 'after')):
            if src_key in p_gen:
                oscs = p_gen[src_key]
                p_gen[f'w0_{suffix}'] = oscs[0]
                p_gen[f'wp_{suffix}'] = oscs[1]
                p_gen[f'g_{suffix}'] = oscs[2]
        return p_gen

    def _extract_min_max_short(self, params):
        to_return = {}
        for key, value in params.items():
            min_, max_ = np.inf, 0
            for layer_entry in value:
                items = layer_entry if isinstance(layer_entry, list) else [layer_entry]
                for low, high in items:
                    min_ = min(min_, low)
                    max_ = max(max_, high)
            to_return[key] = (min_, max_)
        return to_return

    def create(
        self,
        p_gen: Dict[str, Any],
        case: str = 'main',
        set_name: str = 'all',
        **kwargs,
    ) -> Dict[str, OpticalParameters] | OpticalParameters | None:
        return_data = kwargs.get('return_data', False)
        self.last_case = case
        self.n_sys_pars = p_gen['num_sys_params']

        set_names = ['train', 'val', 'test'] if set_name == 'all' else [set_name]
        p_gen = self._rewrite_p_case(p_gen)

        for current_set in set_names:
            optical_params = self.cases[case](p_gen)
            self.parameters[current_set] = optical_params

            min_max = self._get_min_max(optical_params)
            ranges = self._extract_min_max_short({key: value for key, value in p_gen.items() if key in min_max})
            self.parameters_ranges[current_set] = {
                'resolution': 50,
                'n_layers': range((optical_params.shape[2] - 2) // 3),
                **ranges,
            }

        if return_data:
            return self.parameters

    def get_parameters(self, set_name: str = 'all', **kwargs):
        return self.parameters if set_name == 'all' else self.parameters[set_name]

    def set_parameters(self, change: Dict[str, OpticalParameters], set_name: str = 'all', **kwargs):
        for key in self.parameters.keys():
            for param_key, param_value in change.items():
                self.parameters[key].set_parameter(param_key, param_value)

    def get_ranges(self, set_name: str = 'all', **kwargs) -> Dict[str, Tuple[float, float] | int | range]:
        return self.parameters_ranges if set_name == 'all' else self.parameters_ranges[set_name]

    def copy(
        self,
        p_generator: 'ParametersSetGenerator',
        params_updates: Dict[str, OpticalParameters] | None = None,
    ) -> None:
        self.parameters = {k: v.copy() for k, v in p_generator.parameters.items()}
        self.parameters_ranges = p_generator.parameters_ranges.copy()
        self.last_case = p_generator.last_case
        self.sys_pars_names = p_generator.sys_pars_names.copy()
        if params_updates is not None:
            self.set_parameters(params_updates)

    def print_parameters(self):
        print(f"Parameter generator: {','.join(list(self.parameters.keys()))}")
        for key, param_set in self.parameters.items():
            if not isinstance(param_set, OpticalParameters):
                continue
            print(f" - ({key}) {param_set.shape}")
            data_p = param_set.get_np()

            print("  - System parameters:")
            for i in range(min(data_p.shape[-1], self.n_sys_pars)):
                print(f"   - {self.sys_pars_names[i]}: {data_p[..., i].min():.2f} - {data_p[..., i].max():.2f}")

            print("  - Oscillator parameters:")
            for i in range((data_p.shape[-1] - self.n_sys_pars) // 3):
                base = self.n_sys_pars + 3 * i
                print(
                    f"   - Oscillator {i}: "
                    f"w0: {data_p[..., base].min():.2f} - {data_p[..., base].max():.2f}, "
                    f"wp: {data_p[..., base + 1].min():.2f} - {data_p[..., base + 1].max():.2f}, "
                    f"g: {data_p[..., base + 2].min():.2f} - {data_p[..., base + 2].max():.2f}"
                )


class LabelGenerator:
    def __init__(
        self,
        name: str = '',
        device: str = 'cpu',
        dtype: Any = torch.float32,
        verbose: bool = False,
    ) -> None:
        self.name = name
        self.device = device
        self.dtype = dtype
        self.verbose = verbose
        self.tmm = TmMethodPyTorch(device=self.device, dtype=self.dtype, return_mode='all')
        self.wn: torch.Tensor
        self.threshold_value: float
        self.export_dir = str(LABELS_DIR)

    def __str__(self) -> str:
        return f"LabelGenerator({self.name},{self.device},{self.dtype})"

    def __call__(self, *args, **kwds):
        return self.create(*args, **kwds)

    def create_params(self, param_ranges: Dict, resolution: int):
        wp = np.linspace(param_ranges['wp'][0], param_ranges['wp'][1], resolution)
        g = np.linspace(param_ranges['g'][0], param_ranges['g'][1], resolution)
        w0 = np.linspace(param_ranges['w0'][0], param_ranges['w0'][1], resolution)
        return np.stack(np.meshgrid(w0, wp, g), -1).reshape(-1, 3)

    def create_mapping(
        self,
        opt_params: torch.Tensor | np.ndarray,
        prop_dir: str,
        thickness: float = 0.005,
        **kwargs,
    ) -> Dict[str, pd.DataFrame]:
        self.threshold_value = threshold_value = kwargs.get('threshold_value', 0.25)
        batch_size = kwargs.get('batch_size', 128)
        wn = self.wn
        stepsize = wn[1] - wn[0]

        n_sets = opt_params.shape[0]
        self.col_names = col_names = {
            'th0': 0,
            'd': 1,
            'e_inf': 2,
            'drude_p': 3,
            'drude_g': 4,
            'w0': 5,
            'wp': 6,
            'g': 7,
            'middle': 8,
            'width': 9,
            'height': 10,
        }
        th0, d, eps_inf, drude_p, drude_g = 0, thickness, 1, 0, 0

        n_cols = len(col_names)
        mapping_domain = {
            'fd_t': torch.zeros((n_sets, n_cols), dtype=self.dtype, device=self.device),
            'fd_r': torch.zeros((n_sets, n_cols), dtype=self.dtype, device=self.device),
        }
        opt_params_pt = torch.tensor(opt_params, dtype=self.dtype, device=self.device)
        sys_params_pt = torch.tensor(
            [th0, d, eps_inf, drude_p, drude_g], dtype=self.dtype, device=self.device
        ).repeat(n_sets, 1)
        p: torch.Tensor = torch.concat((sys_params_pt, opt_params_pt), axis=1).unsqueeze(1)

        wn_lo = min(wn) + 1
        wn_hi = max(wn) - 1

        for batch_idx in range(0, n_sets, batch_size):
            if self.verbose:
                print(f"[{self}] - Mapping: {batch_idx}/{n_sets}")
            end_idx = batch_idx + batch_size
            p_batch = p[batch_idx:end_idx]
            if prop_dir == 'r':
                p_batch[..., 1] = 1e30

            (_, _), (fd_t, fd_r), (_, _) = self.tmm(p_batch, wn)

            min_, arg_min = torch.min(fd_t, dim=1, keepdim=True)
            max_, _ = torch.max(fd_r, dim=1, keepdim=True)
            slope_r = torch.gradient(fd_r, dim=1)[0]
            curvature_r = torch.gradient(slope_r, dim=1)[0]
            _, arg_max_slope_r = torch.max(slope_r, dim=1, keepdim=True)
            _, arg_curvature_peaks = torch.max(curvature_r, dim=1, keepdim=True)
            th_val_signal_t = min_ + (1 - min_) * threshold_value

            middle_t = torch.clamp(self.wn[arg_min.squeeze()], wn_lo, wn_hi)
            middle_r = torch.clamp(self.wn[arg_max_slope_r.squeeze()], wn_lo, wn_hi)
            width_t = torch.abs(torch.argmin(torch.abs(fd_t - th_val_signal_t), 1) * stepsize + wn[0] - middle_t) * 2
            width_r = torch.abs(self.wn[arg_max_slope_r.squeeze()] - self.wn[arg_curvature_peaks.squeeze()]) * 2
            height_t = 1 - min_.squeeze()
            height_r = max_.squeeze()

            assert height_t.isnan().sum() == 0, "Nan values in mapping table."

            batch_opt = opt_params_pt[batch_idx:end_idx]
            for domain_key, middle, width, height in (
                ('fd_t', middle_t, width_t, height_t),
                ('fd_r', middle_r, width_r, height_r),
            ):
                table = mapping_domain[domain_key]
                table[batch_idx:end_idx, col_names['th0']] = th0
                table[batch_idx:end_idx, col_names['d']] = d
                table[batch_idx:end_idx, col_names['e_inf']] = eps_inf
                table[batch_idx:end_idx, col_names['w0']] = batch_opt[:, 0]
                table[batch_idx:end_idx, col_names['wp']] = batch_opt[:, 1]
                table[batch_idx:end_idx, col_names['g']] = batch_opt[:, 2]
                table[batch_idx:end_idx, col_names['middle']] = middle
                table[batch_idx:end_idx, col_names['width']] = width
                table[batch_idx:end_idx, col_names['height']] = height

        columns = list(col_names.keys())
        table_mapping = {
            domain_key: pd.DataFrame(pt2np(mapping_domain[domain_key]), columns=columns)
            for domain_key in ('fd_t', 'fd_r')
        }
        assert table_mapping['fd_t'].isna().sum().sum() == 0, "Nan values in mapping table."
        assert table_mapping['fd_r'].isna().sum().sum() == 0, "Nan values in mapping table."

        return table_mapping

    def create(
        self,
        param_ranges: Dict[str, Tuple[int]] | None,
        system_params: Dict[str, float | str],
        filename: str | None = None,
        export: bool = False,
        **kwargs,
    ):
        if self.verbose:
            print(f"[{self}] Generate mapping")
        self.wn = system_params.get('wn')
        self.resolution = kwargs.get('resolution', int(1e3 ** (1 / 3)))

        str_w0 = f"w0[{param_ranges['w0'][0]:.1f}_{param_ranges['w0'][1]:.1f}]"
        str_wp = f"wp[{param_ranges['wp'][0]:.1f}_{param_ranges['wp'][1]:.1f}]"
        str_g = f"g[{param_ranges['g'][0]:.1f}_{param_ranges['g'][1]:.1f}]"
        filename = filename or f'{self.name}_{str_w0}_{str_wp}_{str_g}.xlsx'

        opt_params = self.create_params(param_ranges, self.resolution)
        tables = self.create_mapping(
            opt_params,
            system_params['prop_dir'],
            thickness=system_params.get('thickness', 0.005),
            **kwargs,
        )

        if export:
            self.save(tables, filename)

        self.mapping = tables
        return filename

    def load(self, filename: str):
        full_path = path_join(self.export_dir, filename)
        if not os.path.exists(full_path):
            if self.verbose:
                print(f"File {full_path} does not exist.")
            return
        self.mapping = pd.read_excel(full_path, sheet_name=None)

    def save(self, mapping: Dict[str, pd.DataFrame], filename: str):
        full_path = path_join(self.export_dir, filename)
        os.makedirs(self.export_dir, exist_ok=True)
        with pd.ExcelWriter(full_path) as writer:
            for key, df in mapping.items():
                df.to_excel(writer, sheet_name=key)


class _NpzDict(dict):
    @property
    def files(self):
        return list(self)


def _load_npz(full_path: str):
    data = np.load(full_path, allow_pickle=True)
    if torch.cuda.is_available():
        return data

    import torch.storage as torch_storage

    load_from_bytes = torch_storage._load_from_bytes
    torch_storage._load_from_bytes = lambda b: torch.load(
        io.BytesIO(b), weights_only=False, map_location='cpu'
    )
    try:
        return _NpzDict({key: data[key] for key in data.files})
    finally:
        torch_storage._load_from_bytes = load_from_bytes


class LMIDataset(Dataset):
    _DICT_FIELDS = (
        'data_x_sys_init', 'data_x_osc_init', 'data_x_osc_tr', 'data_x_sys_tr',
        'data_y', 'data_y_noised', 'data_tr',
        'wn', 'stepsize', 'anchors', 'region_widths',
        'n_regions_per_scale', 'n_scales',
    )

    _LOAD_FIELD_SPECS = (
        ('data_x_sys_init_', 'data_x_sys_init', 'tensor'),
        ('data_x_osc_init_', 'data_x_osc_init', 'tensor'),
        ('data_x_osc_tr_', 'data_x_osc_tr', 'tensor'),
        ('data_x_sys_tr_', 'data_x_sys_tr', 'tensor'),
        ('data_y_noised_', 'data_y_noised', 'tensor'),
        ('data_y_', 'data_y', 'tensor'),
        ('data_tr_', 'data_tr', 'tensor'),
        ('wn_', 'wn', 'tensor'),
        ('stepsize_', 'stepsize', 'scalar'),
        ('anchors_', 'anchors', 'tensor'),
        ('region_widths_', 'region_widths', 'raw'),
        ('n_regions_per_scale_', 'n_regions_per_scale', 'raw'),
        ('n_scales_', 'n_scales', 'raw'),
    )

    def __init__(
        self,
        settype: str,
        device: str | torch.device = torch.device('cpu'),
        dtype: str | torch.dtype = torch.float32,
    ):
        self.dtype = dtype
        self.device = device
        self.relu = nn.ReLU()

        self.settype = settype
        self.n = 0
        self.return_mode = 'data'
        self.col_names_sys = {}
        self.y_return_mode = 'both'

        self.data_tr: Dict[str, torch.Tensor] = {}
        self.data_x_sys_init: Dict[str, torch.Tensor] = {}
        self.data_x_sys_tr: Dict[str, torch.Tensor] = {}
        self.data_x_osc_init: Dict[str, torch.Tensor] = {}
        self.data_x_osc_tr: Dict[str, torch.Tensor] = {}
        self.data_y: Dict[str, torch.Tensor] = {}
        self.data_y_noised: Dict[str, torch.Tensor] = {}
        self.wn: Dict[str, torch.Tensor] = {}

        self.params_msd = {'columns_target': ['has_obj', 'w0', 'wp', 'g']}

        self.project_directory = str(ROOT)
        self.data_directory = str(DATASETS_DIR)
        self.labels_directory = str(LABELS_DIR)

    def __len__(self):
        self.n = self.data_y[next(iter(self.data_y))].shape[0] if self.data_y else 0
        return self.n

    def __getitem__(self, idx):
        to_return_wn = dict(self.wn)
        to_return_x_sys_init = {k: v[idx] for k, v in self.data_x_sys_init.items()}
        to_return_x_sys_tr = {k: v[idx] for k, v in self.data_x_sys_tr.items()}
        to_return_x_osc_init = {k: v[idx] for k, v in self.data_x_osc_init.items()}
        to_return_x_osc_tr = {k: v[idx] for k, v in self.data_x_osc_tr.items()}

        if self.y_return_mode == 'both':
            to_return_y = {
                k: torch.stack((self.data_y[k][idx], self.data_y_noised.get(k, self.data_y[k])[idx]), dim=-1)
                for k in self.data_y
            }
        elif self.y_return_mode == 'noised':
            to_return_y = {k: self.data_y_noised.get(k, self.data_y[k])[idx] for k in self.data_y}
        elif self.y_return_mode == 'normal':
            to_return_y = {k: v[idx] for k, v in self.data_y.items()}
        else:
            raise ValueError(f"Unsupported y_return_mode: {self.y_return_mode}")

        return (
            to_return_wn,
            (to_return_x_sys_init, to_return_x_sys_tr),
            (to_return_x_osc_init, to_return_x_osc_tr),
            to_return_y,
            idx,
        )

    def __str__(self) -> str:
        return f"CustomDataset(settype={self.settype}, n={self.n})"

    def _iou_shape(self, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        left = torch.max(-w1 / 2, -w2 / 2)
        right = torch.min(w1 / 2, w2 / 2)
        intersection = self.relu(right - left)
        union = w1 + w2 - intersection
        return intersection / union

    def assign_oscs_mapping(self, label_classes: Dict[str, Any], **kwargs):
        self.oscs_mapping = {}
        forced_scale = kwargs.get('forced_scale') or {}

        for systemname, label_class in label_classes.items():
            if isinstance(label_class, str):
                label_gen = LabelGenerator(self.device, self.settype)
                label_gen.load(label_class)
                mapping_system = label_gen.mapping
            elif isinstance(label_class, LabelGenerator):
                mapping_system = dict(label_class.mapping)
            else:
                raise TypeError(f"Label class {label_class} not supported. Only (LabelGenerator|str).")

            self.oscs_mapping[systemname] = mapping_system
            if forced_scale.get(systemname) is None and self.system_dicts[systemname]['model'] == 'SSD':
                forced_scale[systemname] = -1 * np.ones((self.n_layers, self.n_scales[systemname]), dtype=int)

        self.forced_scale = forced_scale

    def _bounding_box_to_label_v2(
        self,
        bbox: torch.Tensor,
        region_sizes: torch.Tensor,
        anchors: torch.Tensor,
        params: torch.Tensor,
        sample_id: int,
        layer_id: int,
        osc_id: int | None,
        systemname: str,
        targets: torch.Tensor,
        wn: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool]:
        middle, width = bbox
        iou_anchors = self._iou_shape(width, anchors)

        if osc_id is not None and self.forced_scale[systemname][layer_id][osc_id] >= 0:
            forced_idx = self.forced_scale[systemname][layer_id][osc_id]
            iou_anchors[forced_idx] = torch.max(iou_anchors) + 0.1

        sorted_anchors = torch.flipud(torch.argsort(iou_anchors))
        idx_closest = torch.argmin(torch.abs(wn - middle))

        for scale in sorted_anchors:
            n_regs_of_scale = int(torch.ceil((wn[-1] - wn[0]) / region_sizes[scale]))
            window_length = len(wn) / n_regs_of_scale
            region = int(idx_closest / window_length)
            if not targets[sample_id, layer_id, scale, region, 0]:
                targets[sample_id, layer_id, scale, region, 0] = 1
                targets[sample_id, layer_id, scale, region, 1:] = params
                return targets, True

        return targets, False

    def _build_osc_labels(
        self,
        systemname: str,
        p_osc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_samples, n_layers, n_params = p_osc.shape
        n_scales = self.n_scales[systemname]
        domain = self.system_dicts[systemname]['domain']
        prop_dir = self.system_dicts[systemname]['prop_dir']
        n_oscs_max = n_params // 3
        df_map_p2mwh = self.oscs_mapping[systemname][f"{domain}_{prop_dir}"]
        col_names = ['sample_id', 'scale_id', 'w0', 'wp', 'g', 'middle', 'width', 'height']
        wn = self.wn[systemname]
        n_regions_per_scale = self.n_regions_per_scale[systemname]
        targets = torch.zeros(
            (n_samples, n_layers, n_scales, int(max(n_regions_per_scale)), len(self.params_msd['columns_target'])),
            dtype=self.dtype,
            device=self.device,
        )

        data_df = np.zeros((n_samples * n_layers * n_oscs_max, len(col_names)))
        data_df[:, 0] = np.repeat(np.arange(n_samples), n_oscs_max * n_layers)
        data_df[:, 1] = np.tile(np.arange(n_oscs_max), n_samples * n_layers)
        data_df[:, 2:5] = pt2np(p_osc).reshape(-1, 3)

        coords = df_map_p2mwh.loc[:, ['w0', 'wp', 'g']].to_numpy()
        middle_mapping = LinearNDInterpolator(coords, df_map_p2mwh.loc[:, 'middle'].to_numpy())
        width_mapping = LinearNDInterpolator(coords, df_map_p2mwh.loc[:, 'width'].to_numpy())
        height_mapping = LinearNDInterpolator(coords, df_map_p2mwh.loc[:, 'height'].to_numpy())

        idx_nonzero = data_df[:, 2:5].sum(axis=1) != 0
        params_nonzero = data_df[idx_nonzero, 2:5]
        data_df[idx_nonzero, 5] = middle_mapping(params_nonzero)
        data_df[idx_nonzero, 6] = width_mapping(params_nonzero)
        data_df[idx_nonzero, 7] = height_mapping(params_nonzero)

        df = pd.DataFrame(data_df, columns=col_names)
        if np.any(df.isna()):
            raise ValueError(
                f"NaN values in mapping dataframe ({systemname}). Please check the ranges of the mappings."
            )

        for i, row in df.iterrows():
            sample_id = i // (n_oscs_max * n_layers)
            layer_id = ((i - sample_id * (n_oscs_max * n_layers)) // n_oscs_max) % n_layers
            scale_id = int(row['scale_id'])
            assert row['sample_id'] == sample_id, (
                f"Sample ID {row['sample_id']} does not match index {sample_id}."
            )

            bbox_oscs = torch.tensor([row['middle'], row['width']], dtype=self.dtype, device=self.device)
            params_oscs = torch.tensor([row['w0'], row['wp'], row['g']], dtype=self.dtype, device=self.device)
            if bbox_oscs.sum() == 0:
                continue

            targets, passed = self._bounding_box_to_label_v2(
                bbox_oscs,
                self.region_widths[systemname],
                self.anchors[systemname],
                params_oscs,
                sample_id,
                layer_id,
                scale_id,
                systemname,
                targets,
                wn,
            )
            if not passed:
                print(f"Anchor not found ({sample_id}/{layer_id}/{scale_id}, {bbox_oscs}).")

        p_osc_init = torch.zeros_like(targets, dtype=self.dtype, device=self.device)
        return p_osc_init, targets

    def init_tmm(self, system_params: Dict[str, Any]) -> None:
        self.system_dicts = system_params
        self.tmm = {}
        self.wn = {}
        self.stepsize = {}
        self.anchors: Dict[str, torch.Tensor] = {}
        self.region_widths: Dict[str, torch.Tensor] = {}
        self.n_regions_per_scale: Dict[str, torch.Tensor] = {}
        self.n_scales: Dict[str, int] = {}

        for system_name, params in system_params.items():
            wn_ = params.get('wn', None)
            self.wn[system_name] = np2pt(wn_, self.dtype, self.device)
            self.stepsize[system_name] = wn_[1] - wn_[0]
            wn_diff = wn_[-1] - wn_[0]

            if params.get('model') == 'SSD':
                anchors = np2pt(params.get('anchors'), self.dtype, self.device)
                rw = params.get('region_width')
                self.anchors[system_name] = anchors
                self.region_widths[system_name] = rw
                self.n_regions_per_scale[system_name] = [int(np.ceil(wn_diff.item() / w)) for w in rw]
                self.n_scales[system_name] = len(rw)
                assert len(anchors) == len(rw), (
                    f"Number of anchors ({len(anchors)}) should be equal to the number of "
                    f"region widths ({len(self.region_widths[system_name])})."
                )

            self.tmm[system_name] = TmMethodPyTorch(
                device=self.device, dtype=self.dtype, return_mode=params['return_mode']
            )

    def info(self):
        if self.wn is None:
            print("Initialize wn first.")
            return
        print("Information about dataset.")
        print(f" - Total number of samples: {self.n}.")
        print(f" - Systems: {list(self.system_dicts.keys())}.")

    def get_system_shapes(self) -> Dict[str, Dict[str, Tuple[int]]]:
        return {
            'sys': {k: v.shape for k, v in self.data_x_sys_tr.items()},
            'osc': {k: v.shape for k, v in self.data_x_osc_tr.items()},
            'y': {k: list(v.shape) for k, v in self.data_y.items()},
        }

    def save_dataset(self, filename: str):
        os.makedirs(self.data_directory, exist_ok=True)
        os.makedirs(os.path.dirname(f"{self.data_directory}/{filename}"), exist_ok=True)

        def convert_dict(data: Dict[str, Any], prefix: str) -> Dict[str, Any]:
            converted = {}
            for key, value in data.items():
                if isinstance(value, (torch.Tensor, int, float, np.ndarray, list)):
                    converted[f'{prefix}_{key}'] = pt2np(value)
                elif isinstance(value, tuple):
                    for i, item in enumerate(value):
                        converted[f'{prefix}_{key}__{i}'] = pt2np(item)
            return converted

        save_dict: Dict[str, Any] = {
            'dtype': self.dtype,
            'device': str(self.device),
            'n': self.n,
            'n_layers': self.n_layers,
            'col_names_sys': self.col_names_sys,
            'wgn_factor': self.wgn_factor,
            'y_return_mode': self.y_return_mode,
            'return_mode': self.return_mode,
            'params_msd': self.params_msd,
            'system_dicts': self.system_dicts,
        }
        for field_name in self._DICT_FIELDS:
            save_dict.update(convert_dict(getattr(self, field_name), field_name))

        np.savez(f"{self.data_directory}/{filename}.npz", **save_dict)
        print(f"Dataset saved to {self.data_directory}/{filename}.npz")

    def load_dataset(self, filename: str, data_dir: str | None = None):
        target_dir = data_dir if data_dir is not None else self.data_directory
        full_path = f"{target_dir}/{filename}.npz"
        data = _load_npz(full_path)

        self.dtype = data['dtype'].item()
        self.n = data['n'].item()
        self.n_layers = data['n_layers'].item()
        self.col_names_sys = data['col_names_sys'].item()
        self.wgn_factor = data['wgn_factor'].item()
        self.y_return_mode = data['y_return_mode'].item()
        self.return_mode = data['return_mode'].item()
        self.params_msd = data['params_msd'].item()
        self.system_dicts = data['system_dicts'].item()

        for field_name in self._DICT_FIELDS:
            setattr(self, field_name, {})

        for key in data.files:
            for prefix, attr_name, kind in self._LOAD_FIELD_SPECS:
                if not key.startswith(prefix):
                    continue
                system_name = key[len(prefix):]
                target_dict = getattr(self, attr_name)
                if kind == 'tensor':
                    target_dict[system_name] = np2pt(data[key], self.dtype, self.device)
                elif kind == 'scalar':
                    target_dict[system_name] = data[key].item()
                else:
                    target_dict[system_name] = data[key]
                break

        self.tmm = {
            system_name: TmMethodPyTorch(
                device=self.device,
                dtype=self.dtype,
                dtc=torch.complex64,
                return_mode=system_params.get('return_mode', 'data'),
            )
            for system_name, system_params in self.system_dicts.items()
        }

    def purge_ds(self, systems: List[str]):
        dicts_to_purge = (
            self.data_y,
            self.data_x_osc_init,
            self.data_x_osc_tr,
            self.data_x_sys_init,
            self.data_x_sys_tr,
            self.wn,
        )
        for key in list(self.wn.keys()):
            if key not in systems:
                for store in dicts_to_purge:
                    store.pop(key, None)

    @staticmethod
    def _print_nested_info(mapping: Dict[str, Any], depth: int = 0) -> None:
        indent = ' ' * (1 + 2 * depth)
        for key, value in mapping.items():
            if isinstance(value, dict) and depth < 2:
                print(f"{indent}- {key}:")
                LMIDataset._print_nested_info(value, depth + 1)
            elif depth == 2 and isinstance(value, torch.Tensor):
                print(f"{indent}- {key}: {value.shape}")
            else:
                print(f"{indent}- {key}: {value}")

    def get_info_for_model(self, print_info: bool = False) -> Dict[str, Any]:
        model_info = {
            'n_samples': self.n,
            'n_layers': self.n_layers,
            'n_scales': self.n_scales,
            'n_regions_per_scale': self.n_regions_per_scale,
            'n_regions_per_scale_max': {k: max(v) for k, v in self.n_regions_per_scale.items()},
            'n_attribs_label': len(self.params_msd['columns_target']),
            'n_system_parameters': n_system_parameters,
            'anchors': self.anchors,
            'region_width': self.region_widths,
            'system_dicts': self.system_dicts,
            'system_function': self.tmm,
            'x_len': {k: len(v) for k, v in self.wn.items()},
            'wn_shape': {k: v.shape for k, v in self.wn.items()},
            'data_y_shape': {k: v.shape for k, v in self.data_y.items()},
            'data_tr_shape': {k: v.shape for k, v in self.data_tr.items()},
        }
        if print_info:
            print("Model Information:")
            self._print_nested_info(model_info)
        return model_info

    def _print_sample_info(
        self,
        idx: int,
        matches: Dict[str, Any],
        x_osc_tr: Dict[str, torch.Tensor],
        bounding_boxes: bool,
    ) -> None:
        print(f"Information of sample {idx:03d}:")
        for system, data_tr in self.data_tr.items():
            print(f" - System {system}:")
            print(f"  - Model: {self.system_dicts[system].get('model', 'unknown')}")
            p = data_tr[idx]
            print(f"  - Layers {p.shape[0]}:")
            for i_layer in range(p.shape[0]):
                print(f"   - th0: {p[i_layer, 0]:.1f}, d: {p[i_layer, 1]:.3f}, ε: {p[i_layer, 2]:.3f}")
                p_layer = p[i_layer, n_system_parameters:]
                for n_oscs in range(len(p_layer) // 3):
                    base = n_oscs * 3
                    print(
                        f"   - Oscillator: ω0: {p_layer[base]:05.1f}, "
                        f"ωp: {p_layer[base + 1]:05.2f}, δ: {p_layer[base + 2]:05.2f}"
                    )

                if self.system_dicts[system].get('model') == 'SSD' and bounding_boxes:
                    print(f"  - Bounding boxes {system}:")
                    for match_ in matches[system]:
                        print(f"  - Region {match_[0]}:")
                        bbox_ = pt2np(x_osc_tr[system][match_[0], match_[1], match_[2]])
                        self._print_cell_info(bbox_, n_spaces=2)

    def _plot_ssd_overlays(
        self,
        ax: plt.Axes,
        system_name: str,
        scale_idx: int,
        matches: Dict[str, Any],
        x_osc_tr: Dict[str, torch.Tensor],
        plot_anchors: bool,
        bounding_boxes: bool,
    ) -> None:
        region_width = self.region_widths[system_name][scale_idx]
        n_regions = self.n_regions_per_scale[system_name][scale_idx]
        region_centers = [i * region_width + region_width / 2 for i in range(n_regions)]

        for center in region_centers:
            left = center - region_width / 2
            right = center + region_width / 2
            ax.axvspan(left, right, color='gray', alpha=0.00)
            ax.axvline(x=left, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=right, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=center, color='gray', linestyle='-', alpha=0.5)
            if plot_anchors:
                half_anchor = self.anchors[system_name][scale_idx].item() / 2
                ax.axvspan(
                    center - half_anchor,
                    center + half_anchor,
                    ymin=0.25,
                    ymax=0.75,
                    color='gray',
                    linestyle='--',
                    alpha=0.5,
                )

        if bounding_boxes:
            for match_ in matches[system_name]:
                if match_[1] != scale_idx:
                    continue
                bbox = x_osc_tr[system_name][match_[0], match_[1], match_[2]]
                _, offset_m, bbox_w, _ = pt2np(bbox[:4])
                bbox_left, bbox_right = offset_m - bbox_w / 2, offset_m + bbox_w / 2
                ax.vlines(x=offset_m, ymin=0, ymax=1, color='red', linewidth=2, linestyles='-')
                ax.vlines(x=[bbox_left, bbox_right], ymin=0, ymax=1, color='red', linewidth=2, linestyles='--')

    def _plot_sample_info(
        self,
        idx: int,
        y: Dict[str, torch.Tensor],
        matches: Dict[str, Any],
        x_osc_tr: Dict[str, torch.Tensor],
        plot_regions: bool,
        plot_anchors: bool,
        bounding_boxes: bool,
        save_plots: bool,
        show_plots: bool,
    ) -> None:
        n_systems = len(self.system_dicts)
        n_y = len(self.data_y)
        n_cols_max = int(max(self.n_scales.values())) if self.n_scales else 1

        plt.ioff()
        fig = plt.figure(layout="constrained", dpi=300, figsize=(12 * n_cols_max, 8 * n_systems))
        gs = GridSpec(n_y, n_cols_max, figure=fig)
        row_count = 0

        for system_name in self.system_dicts.keys():
            wn = self.wn[system_name]
            n_scales_cur = self.n_scales.get(system_name, 1)
            is_ssd = self.system_dicts[system_name].get('model') == 'SSD'

            for y_name in [k for k in self.data_y.keys() if system_name in k]:
                axes = (
                    [fig.add_subplot(gs[row_count, s]) for s in range(n_scales_cur)]
                    if n_scales_cur > 1
                    else [fig.add_subplot(gs[row_count, :])]
                )

                y_ = y[y_name]
                for scale_idx, ax_scale in enumerate(axes):
                    title = (
                        f"System: {system_name} | Scale {scale_idx + 1}/{n_scales_cur} | Sample {idx:03d}"
                        if n_scales_cur > 1
                        else f"System: {system_name} | Sample {idx:03d}"
                    )
                    ax_scale.set_title(title)

                    if self.y_return_mode == 'both':
                        ax_scale.plot(pt2np(wn), pt2np(y_[..., 0]), color='blue', linestyle='-', marker='o')
                        ax_scale.plot(pt2np(wn), pt2np(y_[..., 1]), color='orange', linestyle='-', marker='o')
                    else:
                        ax_scale.plot(pt2np(wn), pt2np(y_), color='blue', linestyle='-', marker='o')

                    if is_ssd and plot_regions:
                        self._plot_ssd_overlays(
                            ax_scale, system_name, scale_idx, matches, x_osc_tr, plot_anchors, bounding_boxes
                        )

                    ax_scale.set(xlim=(pt2np(wn[0]), pt2np(wn[-1])))
                    ax_scale.grid(True)

                row_count += 1

        if save_plots:
            out_dir = f"{OUTPUTS_DIR}/sample_info/{self.settype}"
            os.makedirs(out_dir, exist_ok=True)
            out_path = f"{out_dir}/s_{idx:03d}.png"
            print(f" - Save plot: {out_path}")
            plt.savefig(out_path)

        if show_plots:
            plt.ion()
            plt.show()

        plt.close()

    def sample_info(self, idxs: int | List[int], print_info: bool = False, plot_info: bool = False, **kwargs):
        show_plots = kwargs.get("show_plots", True)
        save_plots = kwargs.get("save_plots", False)
        plot_anchors = kwargs.get("plot_anchors", True)
        plot_regions = kwargs.get("plot_regions", True)
        bounding_boxes = kwargs.get("bounding_boxes", True)

        if isinstance(idxs, int):
            idxs = [idxs]
        idxs = [i for i in idxs if i < len(self)]

        for idx in idxs:
            _, _, x_osc, y, idx = self[idx]
            _, x_osc_tr = x_osc
            matches = {key: get_matches(val) for key, val in x_osc_tr.items()}

            if print_info:
                self._print_sample_info(idx, matches, x_osc_tr, bounding_boxes)
            if plot_info:
                self._plot_sample_info(
                    idx, y, matches, x_osc_tr,
                    plot_regions, plot_anchors, bounding_boxes, save_plots, show_plots,
                )

    def _print_cell_info(self, bbox, n_spaces: int = 0):
        indent = ' ' * n_spaces
        print(f"{indent}Bbox:")
        print(f"{indent} - has_obj: {bbox[0]:.2f}")
        print(f"{indent} - offset_center: {bbox[1]:.2f}")
        print(f"{indent} - width: {bbox[2]:.2f}")
        print(f"{indent} - iou_score: {bbox[3]:.2f}")


class SimulationDatasetBatch(LMIDataset):
    def __init__(self, settype: str, device: str, main_domain: str = 'fd') -> None:
        super().__init__(settype=settype, device=device)

    def assign_parameters(
        self,
        parameter_class: Dict[str, ParametersSetGenerator],
        system_dicts: Dict[str, Any],
        **kwargs,
    ):
        for systemname, systemclass in parameter_class.items():
            param_set = systemclass.parameters[self.settype]
            data_tr = param_set.data
            data_tr_sys = param_set.data_sys
            self.col_names_sys[systemname] = list(param_set.key_positions.keys())
            p_init = system_dicts[systemname]['p_init']
            n_samples, n_layers, _ = data_tr.shape

            self.data_tr[systemname] = data_tr
            self.data_x_sys_init[systemname] = p_init[None, None, :].repeat(n_samples, n_layers, 1)
            self.data_x_sys_tr[systemname] = data_tr_sys

            assert self.data_x_sys_init[systemname].ndim == 3, "Data should have 3 dimensions [nxlxa]."
            assert self.data_x_sys_init[systemname].shape == self.data_x_sys_tr[systemname].shape, (
                f"Data should be equal for init and training. "
                f"{self.data_x_sys_init[systemname].shape} != {self.data_x_sys_tr[systemname].shape}"
            )

    def _structured_noise_uc2_sys1(self, signal: torch.Tensor, wn: torch.Tensor) -> torch.Tensor:
        noise_path = measured_file('STO', f'difference_refl{noise_file_suffix}.xlsx')
        noise_profile = generate_noise_profile_uc2_sys1(noise_path, wn, self.dtype, self.device)
        rand_scaling_factor = torch.rand(signal.shape[0], dtype=self.dtype, device=self.device)
        return noise_profile * rand_scaling_factor[:, None]

    def _structured_noise_uc2_sys2(
        self, signal: torch.Tensor, model_name: str, wn: torch.Tensor
    ) -> torch.Tensor:
        noise_points = torch.arange(wn[0], wn[-1], 1, dtype=self.dtype, device=self.device)
        n_samples = signal.shape[0]
        noise_path = measured_file('STO', f'difference_data2{noise_file_suffix}.xlsx')
        noise_profile, wn_mask = generate_noise_profile_uc2(
            noise_path, wn, noise_points, n_samples, self.dtype, self.device
        )
        noise_power = torch.mean(noise_profile[model_name][:, wn_mask] ** 2, axis=1)
        signal_power = torch.mean(signal[:, wn_mask] ** 2, axis=1)
        scale = torch.sqrt(signal_power / noise_power)[:, None]
        rand_scale = torch.rand(n_samples, dtype=self.dtype, device=self.device)[:, None]
        return noise_profile[model_name] * scale * rand_scale

    def _apply_structured_noise(
        self,
        signal: torch.Tensor,
        model_name: str,
        system_name: str,
        wn: torch.Tensor,
    ) -> torch.Tensor | None:
        if usecase == 2:
            if system_name == 'system2':
                return self._structured_noise_uc2_sys2(signal, model_name, wn)
            if system_name == 'system1':
                return self._structured_noise_uc2_sys1(signal, wn)
        return None

    def _add_noise(self, signal: torch.Tensor, model_name: str, **kwargs) -> torch.Tensor:
        time_start = time.time()
        wgn_factor = kwargs.get('wgn_factor', 0.01)
        wn = kwargs.get('wn', None)

        system_name = next(key for key in self.system_dicts if key in model_name)
        struct_noise = self.structured_noise.get(system_name, False)

        if wgn_factor == 0 and not struct_noise:
            return signal

        y_noise = signal
        if wgn_factor > 0:
            mean_ = torch.mean(torch.abs(signal), axis=1, keepdim=True)
            std = (mean_ * wgn_factor).expand(signal.shape[0], signal.shape[-1])
            y_noise = y_noise + torch.normal(0, std=std)

        if struct_noise and wn is not None:
            structured = self._apply_structured_noise(signal, model_name, system_name, wn)
            if structured is not None:
                y_noise = y_noise + structured

        print(f"[{model_name}] Noise added ({time.time() - time_start:.2f} s).")
        return y_noise

    def generate_spectra(self, p_model: torch.Tensor, sys_func, **kwargs) -> torch.Tensor:
        params_current_signal = p_model.to(self.device)
        batch_size = 128
        out = None

        for i in range(0, self.n_samples, batch_size):
            res = sys_func(params_current_signal[i:i + batch_size], input_mode='nxlxa', **kwargs)
            if out is None:
                out = res
            elif isinstance(out, tuple):
                out = tuple(torch.cat((o_, r_), dim=0) for o_, r_ in zip(out, res))
            else:
                out = torch.cat((out, res), dim=0)

        return out

    def generate_labels(self, systemname: str, p: torch.Tensor):
        return self._build_osc_labels(systemname, p[:, :, n_system_parameters:])

    def init_generation(
        self,
        p_gen_dict: dict[str, dict[str, Any]] | dict[str, Any],
        systems: Dict[str, Any],
    ):
        if isinstance(p_gen_dict, dict) and isinstance(next(iter(p_gen_dict.values())), dict):
            p_gen_dict = next(iter(p_gen_dict.values()))

        self.n_samples = p_gen_dict.get("n_samples")
        self.n_layers = p_gen_dict.get("n_layers")
        self.wgn_factor = p_gen_dict.get("wgn_factor", 0.0)
        self.y_return_mode = p_gen_dict.get("y_return_mode", "normal")

        self.init_tmm(systems['system_dicts'])
        self.assign_parameters(
            parameter_class=systems['parameter_classes'],
            system_dicts=systems['system_dicts'],
        )
        self.assign_oscs_mapping(
            systems['label_classes'],
            forced_scale=p_gen_dict.get("forced_scale", {}),
        )
        self.structured_noise = dict(systems.get("structured_noise", {}))

    def generate_dataset(self, **kwargs) -> None:
        print_info = kwargs.get("print_info", False)
        n_per_system = []

        for systemname, systemvalues in self.system_dicts.items():
            if print_info:
                print(f"Generating data for system {systemname}")
            wn_ = systemvalues['wn']
            tmm_ = self.tmm[systemname]
            p = self.data_tr[systemname]
            y = self.generate_spectra(p, tmm_, wn=wn_)
            n_per_system.append(p.shape[0])

            y_entries = (
                [(f"{systemname}_{count}", item) for count, item in enumerate(y)]
                if isinstance(y, tuple)
                else [(systemname, y)]
            )
            for y_key, item in y_entries:
                self.data_y[y_key] = item
                self.data_y_noised[y_key] = self._add_noise(item, y_key, wn=wn_, wgn_factor=self.wgn_factor)

            if systemvalues['model'] == 'SSD':
                p_osc_init, p_osc_true = self.generate_labels(systemname, p)
                self.data_x_osc_init[systemname] = p_osc_init
                self.data_x_osc_tr[systemname] = p_osc_true

        if len(n_per_system) > 1:
            assert len(set(n_per_system)) == 1, (
                f"Number of samples per system do not match: {n_per_system}."
            )

        self.n = n_per_system[0]

    def get_device_dtype(self) -> Tuple[str, torch.dtype]:
        return self.device, self.dtype


def load_sim_ds(setname: str, **kwargs) -> SimulationDatasetBatch:
    dataset = SimulationDatasetBatch(setname.split('/')[-1], kwargs.get('device', device), 'fd')
    dataset.load_dataset(setname)
    for key, value in kwargs.items():
        setattr(dataset, key, value)
    return dataset


_USECASE_P_GEN = {
    1: p_gen_usecase1,
    2: p_gen_usecase2,
}

_USECASE_SYS_PARS = {
    1: (system_params_case1, None),
    2: (system_params_case2_1, system_params_case2_2),
}


def init_usecase(usecase: int, device: str = 'cpu') -> Tuple[Dict[str, Any], Dict[str, Any]]:
    p_gen_params = _USECASE_P_GEN[usecase].copy()
    sys_pair = tuple(s.copy() if s is not None else None for s in _USECASE_SYS_PARS[usecase])

    for system in sys_pair:
        if system is not None:
            system['p_init'] = system['p_init'].detach().to(device).clone()

    sys_pars = init_systems_params(*sys_pair, device=device)
    sys_pars = {k: v for k, v in sys_pars.items() if v is not None}
    return p_gen_params, sys_pars


def create_dataset(
    usecase: int,
    setname: str,
    n_samples: int | None = None,
    system_params: Dict[str, Any] | None = None,
    p_gen_params: Dict[str, Any] | None = None,
    **kwargs,
) -> SimulationDatasetBatch:
    system_params = system_params or {}
    p_gen_params = p_gen_params or {}
    n_systems = len({k: v for k, v in system_params.items() if v is not None})
    system_params_list = list(system_params.values())
    verbose = kwargs.get('verbose', True)
    export = kwargs.get('export', True)
    target_device = kwargs.get('device', globals()['device'])

    p_gen_sys: List[ParametersSetGenerator] = []
    for i in range(n_systems):
        p_gen_sys.append(ParametersSetGenerator('main', 'torch', target_device, dtype=torch.float32))
        p_gen_current_system = p_gen_params.copy()
        if n_samples is not None:
            p_gen_current_system['n_samples'] = n_samples
        if isinstance(p_gen_current_system['d'], dict):
            p_gen_current_system['d'] = p_gen_params['d'][i]
        p_gen_sys[i](p_gen_current_system, set_name=setname, export=export)

        if i > 0 and p_gen_sys[i].parameters[setname].n_layers == 1:
            p_gen_sys[i].copy(p_gen_sys[0])
            p_gen_sys[i].parameters[setname].set_parameter(
                'd', np.full((n_samples, 1), p_gen_current_system['d'][0][0])
            )

    l_gen: List[LabelGenerator] = []
    for i in range(n_systems):
        l_gen_ = LabelGenerator(f'mapping_system{i + 1}', device=target_device, dtype=torch.float32)
        l_gen_(
            p_gen_sys[i].get_ranges(setname),
            system_params=system_params_list[i],
            export=export,
            resolution=15,
        )
        l_gen.append(l_gen_)

    structured_noise = kwargs.get('structured_noise', [False for _ in range(n_systems)])
    systems = {
        'system_dicts': {f'system{i + 1}': system_params_list[i] for i in range(n_systems)},
        'parameter_classes': {f'system{i + 1}': p_gen_sys[i] for i in range(n_systems)},
        'label_classes': {f'system{i + 1}': l_gen[i] for i in range(n_systems)},
        'structured_noise': {f'system{i + 1}': structured_noise[i] for i in range(n_systems)},
    }

    ds = SimulationDatasetBatch(setname, target_device, 'fd')
    ds.init_generation(p_gen_dict=p_gen_current_system, systems=systems)
    ds.generate_dataset(print_info=verbose)
    ds.save_dataset(f"usecase{usecase}/{setname}")

    if verbose:
        ds.info()
        ds.sample_info(
            idxs=range(16),
            print_info=True,
            plot_info=True,
            save_plots=True,
            show_plots=False,
        )

    ds.get_info_for_model(print_info=verbose)
    return ds


p_gen_params, sys_pars = init_usecase(usecase=usecase, device=device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Generate datasets for the simulation.')
    parser.add_argument('--n_train', type=int, default=12)
    parser.add_argument('--n_val', type=int, default=10)
    parser.add_argument('--n_test', type=int, default=10)
    return parser.parse_args()


def _create_splits(
    split_powers: Tuple[Tuple[str, int], ...],
    noise_tag: str,
    structured_noise: List[bool],
) -> None:
    for split_name, power in split_powers:
        create_dataset(
            usecase=usecase,
            setname=f"case{usecase}_{split_name}_n2_{power}_{noise_tag}",
            n_samples=2**power,
            system_params=sys_pars,
            p_gen_params=p_gen_params,
            verbose=True,
            export=True,
            structured_noise=structured_noise,
        )


if __name__ == "__main__":
    args = parse_args()
    split_powers = (('train', args.n_train), ('val', args.n_val), ('test', args.n_test))
    base_structured_noise = {1: [False], 2: [False, False], 3: [False, False]}[usecase]

    if noise_file_suffix:
        if usecase != 2:
            sys.exit(f"PIDU_NOISE_CALIB applies to use case 2 only (got use case {usecase}).")
        _create_splits(split_powers, f'wsn{noise_file_suffix}', [True, True])
        sys.exit(0)

    _create_splits(split_powers, 'nwsn', base_structured_noise)
    if usecase == 2:
        _create_splits(split_powers, 'wsn', [True, True])
