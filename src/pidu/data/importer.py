import logging
import os
from os.path import join as path_join
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import torch

from pidu.config import usecase
from pidu.data.simulation import LMIDataset, load_sim_ds, measured_file, pt2np
from pidu.paths import EXPERIMENTAL_DIR, PACKAGE_CONFIGS_DIR, load_yaml_config

log = logging.getLogger(__name__)


class DataImporter(LMIDataset):
    def __init__(
        self,
        settype: str,
        trained_ds: str,
        device: str | torch.device = torch.device('cuda'),
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(settype, device, dtype)
        self.oscs_mapping = None
        self._init_trained_ds(trained_ds)
        self.system_columns = [
            'theta', 'thickness', 'eps_inf', 'wp_drude', 'g_drude',
            'w0_before', 'wp_before', 'g_before', 'w0_after', 'wp_after', 'g_after',
        ]

    def _init_trained_ds(self, trained_ds_name: str):
        log.info(f"Loading trained dataset '{trained_ds_name}' as template.")
        trained_ds = load_sim_ds(trained_ds_name)

        self.wn = trained_ds.wn
        self.data_x_sys_init = {
            k: v[0].unsqueeze(0) if v is not None else None
            for k, v in trained_ds.data_x_sys_init.items()
        }
        self.data_x_osc_init = {
            k: v[0].unsqueeze(0) if v is not None else None
            for k, v in trained_ds.data_x_osc_init.items()
        }

        self.system_dicts = trained_ds.system_dicts
        self.n_layers = trained_ds.n_layers
        self.wgn_factor = trained_ds.wgn_factor
        self.return_mode = trained_ds.return_mode
        self.params_msd = trained_ds.params_msd
        self.col_names_sys = trained_ds.col_names_sys

        self.stepsize = trained_ds.stepsize
        self.anchors = trained_ds.anchors
        self.region_widths = trained_ds.region_widths
        self.n_regions_per_scale = trained_ds.n_regions_per_scale
        self.n_scales = trained_ds.n_scales

        self.n = {k: v.shape[0] for k, v in self.data_x_sys_init.items()}

    def __getitem__(self, idx) -> Tuple[Dict, Tuple[Dict, Dict], Tuple[Dict, Dict], Dict, int]:
        return (
            dict(self.wn),
            (
                {k: v[idx] for k, v in self.data_x_sys_init.items()},
                {k: v[idx] for k, v in self.data_x_sys_tr.items()},
            ),
            (
                {k: v[idx] for k, v in self.data_x_osc_init.items()},
                {k: v[idx] for k, v in self.data_x_osc_tr.items()},
            ),
            {k: v[idx] for k, v in self.data_y.items()},
            idx,
        )

    def _check_monotonicity(self, data: np.ndarray) -> np.ndarray:
        keep = np.ones(data.shape[0], dtype=bool)
        last_x = data[0, 0]
        for i in range(1, data.shape[0]):
            if data[i, 0] <= last_x:
                keep[i] = False
            else:
                last_x = data[i, 0]
        return data[keep]

    def _interpolate(self, data: np.ndarray, system: str) -> np.ndarray:
        matching_wn = [v for k, v in self.wn.items() if system.startswith(k)]
        if not matching_wn:
            raise KeyError(
                f"No wavenumber grid found for system '{system}'. Available: {list(self.wn.keys())}."
            )
        data = self._check_monotonicity(data)
        return CubicSpline(data[:, 0], data[:, 1])(pt2np(matching_wn[0]))

    def _add_data(self, system_name: str, signal: np.ndarray, i_signal: int, to_clamp: bool = False):
        signal_ = self._interpolate(signal, system=system_name)
        if to_clamp:
            signal_ = np.clip(signal_, 0.0, 1.0)

        if system_name not in self.data_y:
            self.data_y[system_name] = np.zeros((self.n_files_to_load, signal_.shape[0]))

        if i_signal >= self.data_y[system_name].shape[0]:
            raise IndexError(
                f"File index {i_signal} out of range for system '{system_name}' "
                f"(allocated for {self.data_y[system_name].shape[0]} files)."
            )

        self.data_y[system_name][i_signal, :] = signal_

    def _get_filenames(
        self,
        path: str,
        file_ext: str = '.dat',
        filter_substrings: List[str] | None = None,
    ) -> List[str]:
        excluded = filter_substrings or []
        filenames = [
            path_join(path, item)
            for item in os.listdir(path)
            if item.endswith(file_ext) and not any(s in item for s in excluded)
        ]
        try:
            return sorted(filenames, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        except ValueError as e:
            raise ValueError(
                f"Could not sort files in '{path}' by trailing number: {e}. Files: {filenames}"
            ) from e

    def _drop_unused_template_systems(self, system_names: Set[str]) -> None:
        for key in list(self.data_x_sys_init.keys()):
            if key in system_names:
                continue
            del self.data_x_sys_init[key]
            self.data_x_osc_init.pop(key, None)

    def _load_signal_files(
        self,
        systems: Dict[str, Dict[str, Any]],
        base_path: str,
    ) -> Set[str]:
        files_in_base_path = os.listdir(base_path)
        system_names = set(systems.keys())

        for system_name in system_names:
            system_dirs = [p for p in files_in_base_path if p.startswith(system_name)]
            if not system_dirs:
                log.warning(f"No subdirectories starting with '{system_name}' found in '{base_path}'.")

            for item in system_dirs:
                path_ = path_join(base_path, item)
                ds_name = item.split('_')[-1]
                subsystem = item[:item.index(f"_{ds_name}")]

                filenames = self._get_filenames(path_, filter_substrings=['no_var'])
                self.n_files_to_load = len(filenames)
                log.info(f"Loading {self.n_files_to_load} file(s) for subsystem '{subsystem}' from '{item}'.")

                for index, dat_filepath in enumerate(filenames):
                    signal = np.loadtxt(dat_filepath, skiprows=0)
                    self._add_data(subsystem, signal, index, to_clamp=systems[system_name]['to_clamp'])

        if not self.data_y:
            raise RuntimeError(
                f"No measurement data loaded from '{base_path}' for systems {sorted(system_names)}."
            )

        self.data_y = {
            k: torch.tensor(v, device=self.device, dtype=self.dtype)
            for k, v in self.data_y.items()
        }
        loaded_system_names = {key.split('_')[0] for key in self.data_y.keys()}
        self.system_dicts = {k: v for k, v in self.system_dicts.items() if k in loaded_system_names}
        return loaded_system_names

    def _load_fitted_params(
        self,
        dir_path: str,
        fitted_params: Dict[str, str],
        loaded_system_names: Set[str],
    ) -> None:
        for system, fitted_params_file in fitted_params.items():
            if system not in loaded_system_names:
                raise ValueError(
                    f"System '{system}' in fitted_params not found in loaded systems {sorted(loaded_system_names)}."
                )

            full_path = path_join(dir_path, fitted_params_file)
            log.info(f"Reading fitted parameters for '{system}' from '{full_path}'.")
            df = pd.read_excel(full_path, engine='openpyxl', sheet_name=None)

            for count_layer, (layer_name, layer_df) in enumerate(df.items()):
                non_sys_columns = [
                    col for col in layer_df.columns if col not in self.system_columns + ['Sample']
                ]
                if layer_df.shape[0] != self.n_files_to_load:
                    raise ValueError(
                        f"Number of fitted parameters ({layer_df.shape[0]}) in sheet '{layer_name}' "
                        f"of '{fitted_params_file}' does not match number of loaded files ({self.n_files_to_load})."
                    )

                sys_layer = torch.tensor(
                    layer_df[self.system_columns].values[:, None, :],
                    device=self.device,
                    dtype=self.dtype,
                )
                if count_layer == 0:
                    self.data_x_sys_init[system] = self.data_x_sys_init[system].repeat(self.n_files_to_load, 1, 1)
                    self.data_x_sys_tr[system] = sys_layer
                else:
                    self.data_x_sys_tr[system] = torch.cat((self.data_x_sys_tr[system], sys_layer), dim=1)

                if not self.system_dicts[system]['pred_osc']:
                    continue

                raw_osc_layer = torch.tensor(
                    layer_df[non_sys_columns].values[:, None, :],
                    device=self.device,
                    dtype=self.dtype,
                )
                if raw_osc_layer.shape[-1] % 3 != 0:
                    raise ValueError(
                        f"Oscillator parameter columns for system '{system}', layer '{layer_name}' "
                        f"must be divisible by 3. Found {raw_osc_layer.shape[-1]} columns: {non_sys_columns}."
                    )

                if count_layer == 0:
                    self.data_x_osc_init[system] = self.data_x_osc_init[system].repeat(
                        self.n_files_to_load, 1, 1, 1, 1
                    )
                    self.data_x_osc_tr[system] = raw_osc_layer
                else:
                    self.data_x_osc_tr[system] = torch.cat((self.data_x_osc_tr[system], raw_osc_layer), dim=1)

    def _build_true_params(self) -> None:
        self.data_tr = {}
        for key, sys_tr in self.data_x_sys_tr.items():
            if sys_tr is not None and key in self.data_x_osc_tr:
                self.data_tr[key] = torch.concat((sys_tr, self.data_x_osc_tr[key]), dim=-1)
            else:
                self.data_tr[key] = sys_tr

    def _generate_all_labels(self, pred_osc_systems: List[str]) -> None:
        for name in pred_osc_systems:
            p_osc = self.data_x_osc_tr.get(name)
            if p_osc is None:
                log.warning(f"System '{name}' has pred_osc=True but no oscillator parameters were loaded.")
                continue
            if p_osc.ndim != 3:
                raise ValueError(
                    f"Expected raw oscillator tensor [n_samples, n_layers, n_params] for '{name}', got {tuple(p_osc.shape)}."
                )
            if not torch.isfinite(p_osc).all():
                raise ValueError(f"Raw oscillator tensor contains non-finite values for system '{name}'.")

            p_osc_init, p_osc_true = self._build_osc_labels(name, p_osc[..., :6])
            self.data_x_osc_init[name] = p_osc_init
            self.data_x_osc_tr[name] = p_osc_true

    def load_measurements(
        self,
        systems: Dict[str, Dict[str, Any]],
        dir_path: str,
        fitted_params: Dict[str, str] | None = None,
        mappings: Dict[str, str] | None = None,
        **kwargs,
    ):
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"Measurement directory '{os.path.abspath(dir_path)}' does not exist.")

        system_names = set(systems.keys())
        self._drop_unused_template_systems(system_names)
        loaded_system_names = self._load_signal_files(systems, dir_path)

        if fitted_params is not None:
            self._load_fitted_params(dir_path, fitted_params, loaded_system_names)

        self.n = {k: v.shape[0] for k, v in self.data_x_sys_tr.items()}
        pred_osc_systems = [
            name for name, cfg in self.system_dicts.items() if cfg.get('pred_osc', False)
        ]

        if mappings is not None:
            self.assign_oscs_mapping(mappings, forced_scale=kwargs.get('forced_scale', None))
        elif pred_osc_systems:
            raise ValueError(
                f"Oscillator mapping is required when 'pred_osc=True'. Missing mappings for: {pred_osc_systems}."
            )

        max_params = kwargs.get('max_opt_params', None)
        if max_params:
            for name, p_osc in self.data_x_osc_tr.items():
                if p_osc is not None:
                    self.data_x_osc_tr[name] = p_osc[..., :max_params * 3]

        self._build_true_params()
        self._generate_all_labels(pred_osc_systems)

    def get_statistics_p(self):
        for system in self.data_x_sys_tr.keys():
            log.info(f"Statistics for system '{system}':")
            min_sys = self.data_x_sys_tr[system].min(dim=0).values
            max_sys = self.data_x_sys_tr[system].max(dim=0).values
            for il in range(self.n_layers):
                for ic, column in enumerate(self.system_columns):
                    log.info(f"  layer {il + 1} {column}: min={min_sys[il][ic]}, max={max_sys[il][ic]}")


USECASE_CONFIGS = {
    name: {**cfg, 'dir_path': str(EXPERIMENTAL_DIR / cfg['dir_subdir'])}
    for name, cfg in load_yaml_config(PACKAGE_CONFIGS_DIR / 'importer.yaml').items()
}


def load_exp_ds(current_usecase: str, device: str = 'cuda') -> DataImporter:
    config = USECASE_CONFIGS.get(current_usecase)
    if config is None:
        raise ValueError(
            f"No experimental dataset configuration for '{current_usecase}'. "
            f"Available: {sorted(USECASE_CONFIGS.keys())}."
        )
    measured_file(config['dir_path'])

    if device == 'cuda' and not torch.cuda.is_available():
        log.warning("CUDA requested but not available; pass device='cpu' if running without a GPU.")

    data_importer = DataImporter(
        settype=f'experimental_{current_usecase}',
        trained_ds=config['trained_ds'],
        device=device,
        dtype=torch.float32,
    )
    data_importer.load_measurements(
        systems=config['systems'],
        dir_path=config['dir_path'],
        fitted_params=config['fitted_params'],
        mappings=config['mappings'],
        **config['load_kwargs'],
    )
    data_importer.y_return_mode = 'noised'
    data_importer.save_dataset(config['save_as'])
    return data_importer


if __name__ == '__main__':
    debug = '--debug' in sys.argv or os.environ.get('DEBUG')
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format='%(asctime)s %(levelname)-8s %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    data_importer = load_exp_ds(f'usecase{usecase}')
    data_importer.sample_info(
        idxs=[0, 9, 19, 29, 39, 49, 59, 69],
        print_info=True,
        plot_info=True,
        save_plots=True,
        show_plots=False,
        bounding_boxes=True,
    )
    data_importer.get_statistics_p()
    data_importer.get_info_for_model(print_info=1)
