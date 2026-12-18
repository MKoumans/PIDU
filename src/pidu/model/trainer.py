from collections import defaultdict
import os
import time
from typing import Any, Callable, Dict, List, Tuple

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, StepLR
from torch.utils.data import DataLoader

from pidu.data.preprocess import select_noised
from pidu.data.simulation import SimulationDatasetBatch
from pidu.data.utils import pt2np
from pidu.model.initializer import NetworkInitializer
from pidu.model.networks.framework import MultiModelFramework
from pidu.model.networks.io import load_pt_model, save_pt_model
from pidu.model.optimisation import BaseOptimiser, LossFunction, NashMTL, PCGrad
from pidu.model.utils import plot_intermediate_y, plot_unfold_fits, print_memory_usage
from pidu.paths import ROOT

PROJECT_DIR = str(ROOT)

torch.set_printoptions(precision=2, sci_mode=False)

_AMP_DTYPE_MAP: Dict[str, torch.dtype] = {
    'float16': torch.float16,
    'fp16': torch.float16,
    'bfloat16': torch.bfloat16,
    'bf16': torch.bfloat16,
}

_OSC_MAX_EXPORT = 5
_OSC_CONF_THRESHOLD = 0.75


class History:
    def __init__(self):
        self.loss: Dict[str, NDArray] = {}
        self.gradients = defaultdict()
        self.gradient_norms = defaultdict()
        self.gradient_lines = defaultdict()
        self.batch_sizes: Dict[str, int] = {}
        self.initialised = False

    def _resolve_loss_run_id(self, run_folder: str, save_trail_id: int | None) -> int:
        if save_trail_id is not None:
            return save_trail_id
        existing = [
            name for name in os.listdir(run_folder) if name.startswith(f'{self.save_intermediate_name}')
        ]
        if not existing:
            return 0
        return max(int(name.split('_')[-1].split('.')[0]) for name in existing) + 1

    def init_history(
        self,
        run_folder: str,
        epochs: int,
        loaders: Dict[str, DataLoader],
        n_systems: int,
        n_unfolds: int,
        save_intermediate: bool = False,
        save_intermediate_name: str = 'loss',
        save_trail_id: int | None = None,
        info: Dict | None = None,
    ):
        self.dataset_names = list(loaders.keys())
        self.system_names = list(loaders[self.dataset_names[0]].dataset.system_dicts.keys())
        self.n_epochs = epochs
        self.n_systems = n_systems
        self.n_unfolds = n_unfolds
        self.ds_n_batches = {key: len(value) for key, value in loaders.items()}
        self.batch_sizes.update({key: min(value.batch_size, value.dataset.n) for key, value in loaders.items()})
        self.loss = {key: np.zeros((epochs, n_systems, self.ds_n_batches[key], 2)) for key in loaders.keys()}
        self.loss_matrix = {key: np.zeros((epochs, 1, (1 + self.n_systems) * 4)) for key in loaders.keys()}
        self.save_intermediate = save_intermediate
        self.run_folder = run_folder
        self.initialised = True
        self.save_intermediate_name = save_intermediate_name

        if not self.save_intermediate:
            return None

        os.makedirs(run_folder, exist_ok=True)
        self.current_loss_run = self._resolve_loss_run_id(run_folder, save_trail_id)
        self.save_intermediate_folder_name = f"{self.save_intermediate_name}_{self.current_loss_run:03d}"
        log_path = f"{run_folder}/{self.save_intermediate_folder_name}.txt"
        print(f"Saving intermediate results to {log_path}")
        with open(log_path, 'w') as f:
            f.write(self.header_run_info(info))
            f.write("dataset,system,batch,epoch,loss,time\n")

        return self.save_intermediate_folder_name

    def init_p_preds(self, loaders: Dict[str, DataLoader], **kwargs) -> None:
        self.wn_mask = kwargs.get('wn_mask', None)

        loader_names = list(loaders.keys())
        self.testset_names = loader_names
        first_ds = loaders[loader_names[0]].dataset
        self.system_names_tests = list(first_ds.system_dicts.keys())
        self.system_parameter_names = first_ds.col_names_sys
        self.batch_sizes.update({key: min(value.batch_size, value.dataset.n) for key, value in loaders.items()})

        shapes = {name: loaders[name].dataset.get_system_shapes() for name in loader_names}
        self.p_sys_pred_shape = {name: shapes[name]['sys'] for name in loader_names}
        self.p_osc_pred_shape = {name: shapes[name]['osc'] for name in loader_names}
        self.y_pred_shape = {name: shapes[name]['y'] for name in loader_names}

        self.y_pred: Dict[str, Dict[str, NDArray]] = {}
        self.p_sys_pred: Dict[str, Dict[str, NDArray]] = {}
        self.p_osc_pred: Dict[str, Dict[str, NDArray]] = {}

        y_system_keys = list(first_ds.data_y.keys())
        n_slots = self.n_unfolds + 2
        for loader_name in loader_names:
            self.y_pred[loader_name] = {
                sys_name: np.zeros([n_slots] + self.y_pred_shape[loader_name][sys_name])
                for sys_name in y_system_keys
            }
            self.p_sys_pred[loader_name] = {
                sys_name: np.zeros([n_slots] + list(self.p_sys_pred_shape[loader_name][sys_name]))
                for sys_name in self.system_names_tests
            }
            self.p_osc_pred[loader_name] = {
                sys_name: np.zeros([n_slots] + list(self.p_osc_pred_shape[loader_name][sys_name]))
                for sys_name in self.system_names_tests
                if self.p_osc_pred_shape[loader_name].get(sys_name) is not None
            }

    def batch_update(
        self,
        loss: float,
        loss_matrix: NDArray | dict | None,
        info: Dict[str, float | int],
    ) -> None:
        system = info['system']
        dataset = info['dataset']
        batch = info['batch']
        epoch = info['epoch']
        elapsed = info['time']

        self.loss[dataset][epoch, system, batch, 0] = loss
        self.loss[dataset][epoch, system, batch, 1] = epoch
        if loss_matrix is not None and len(loss_matrix) != 0:
            self.loss_matrix[dataset][epoch, 0] = next(iter(loss_matrix.values()))[-1].flatten()

        if self.save_intermediate:
            log_path = f"{self.run_folder}/{self.save_intermediate_name}_{self.current_loss_run:03d}.txt"
            with open(log_path, 'a') as f:
                f.write(f"{dataset},{system},{batch},{epoch},{loss},{elapsed}\n")

    def test_update(self, return_dict: Dict, info: Dict[str, float | int]) -> None:
        dataset = info['dataset']
        batch = info['batch']
        batch_size = self.batch_sizes[dataset]
        batch_slice = slice(batch_size * batch, batch_size * (batch + 1))

        for sys_name, sys_p in return_dict['p_sys'].items():
            self.p_sys_pred[dataset][sys_name][0, batch_slice] = pt2np(return_dict['p_sys_true'][sys_name])
            self.p_sys_pred[dataset][sys_name][1, batch_slice] = pt2np(return_dict['p_sys_init'][sys_name])
            self.p_sys_pred[dataset][sys_name][2:, batch_slice] = pt2np(sys_p)

        for sys_name, osc_p in return_dict['p_osc'].items():
            if osc_p is None or osc_p[-1] is None:
                continue
            self.p_osc_pred[dataset][sys_name][0, batch_slice] = pt2np(return_dict['p_osc_true'][sys_name])
            self.p_osc_pred[dataset][sys_name][1, batch_slice] = pt2np(return_dict['p_osc_init'][sys_name])
            self.p_osc_pred[dataset][sys_name][2:, batch_slice] = pt2np(osc_p)

        for sys_name, sys_y in return_dict['y'].items():
            self.y_pred[dataset][sys_name][:, batch_slice] = pt2np(sys_y)

    def gradient_update(
        self,
        epoch: int,
        i_batch: int,
        optim_name: str,
        gradients: torch.Tensor,
        norm: torch.Tensor,
        lines: List[int],
    ) -> None:
        if optim_name not in self.gradients:
            n_items = gradients.shape[0]
            n_batches = self.ds_n_batches['train']
            self.gradients[optim_name] = np.zeros((self.n_epochs, n_batches, n_items), dtype=np.float32)
            self.gradient_norms[optim_name] = np.zeros((self.n_epochs, n_batches), dtype=np.float32)
            self.gradient_lines[optim_name] = lines

        self.gradients[optim_name][epoch, i_batch, :] = gradients
        self.gradient_norms[optim_name][epoch, i_batch] = norm
        assert self.gradient_lines[optim_name] == lines, "Lines should be equal"

    def _plot_loss_curves(self, output_dir: str, yscale: str, save_fig: bool, show_fig: bool) -> None:
        first_loss = next(iter(self.loss.values()))
        n_epochs, n_systems = first_loss.shape[0], first_loss.shape[1]
        cmap = plt.get_cmap('tab10')
        colors = {key: cmap(count) for count, key in enumerate(self.loss.keys())}

        fig, axes = plt.subplots(nrows=n_systems, ncols=1, figsize=(12, 6 * n_systems), dpi=300)
        if isinstance(axes, plt.Axes):
            axes = [axes]

        for i_system in range(n_systems):
            data_system = []
            for ds_name, ds_value in self.loss.items():
                loss_system = ds_value[:, i_system, :, 0].flatten()
                x = np.linspace(0, n_epochs, len(loss_system))
                axes[i_system].plot(x, loss_system, label=ds_name, color=colors[ds_name])
                data_system.append(loss_system)

            axes[i_system].set(xlabel='Epoch', ylabel='Loss', title='Losses', yscale=yscale, ylim=(1e1, 1e6))
            axes[i_system].legend()
            axes[i_system].grid(True, which='both', linewidth=0.5)

            try:
                xlsx_path = os.path.join(output_dir, f'loss_{self.system_names[i_system]}.xlsx')
                with pd.ExcelWriter(xlsx_path) as writer:
                    for i, ds_name in enumerate(self.loss.keys()):
                        pd.DataFrame(data_system[i], columns=[f'Loss_{ds_name}']).to_excel(
                            writer, sheet_name=ds_name, index=False
                        )
            except Exception:
                print(" - Could not save loss to xlsx")

            if save_fig:
                fig.savefig(os.path.join(output_dir, 'loss.png'))
            if show_fig:
                plt.show()

        plt.close(fig)

    def _plot_loss_matrix(self, output_dir: str, yscale: str, save_fig: bool, show_fig: bool) -> None:
        os.makedirs(output_dir, exist_ok=True)
        loss_shapes = next(iter(self.loss_matrix.values())).shape
        n_epochs, n_systems, n_components = loss_shapes[0], loss_shapes[1], loss_shapes[-1]
        cmap = plt.get_cmap('tab10')
        colors = [cmap(count) for count in range(n_components)]

        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 6 * n_systems), dpi=300)
        data_system = []
        for ds_value in self.loss_matrix.values():
            loss = ds_value[:, 0]
            x = np.linspace(0, n_epochs, len(loss))
            for i_component in range(n_components):
                ax.plot(x, loss[:, i_component], color=colors[i_component])
            data_system.append(loss)

        ax.set(xlabel='Epoch', ylabel='Loss matrix', title='Losses', yscale=yscale, ylim=(1e1, 1e6))
        ax.grid(True, which='both', linewidth=0.5)

        try:
            with pd.ExcelWriter(os.path.join(output_dir, 'loss_matrix.xlsx')) as writer:
                for i, ds_name in enumerate(self.loss.keys()):
                    pd.DataFrame(data_system[i]).to_excel(writer, sheet_name=ds_name, index=False)
        except Exception:
            print(" - Could not save loss to xlsx")

        if save_fig:
            fig.savefig(os.path.join(output_dir, 'loss_matrix.png'))
        if show_fig:
            plt.show()
        plt.close(fig)

    def _plot_gradients(self, output_dir: str, save_fig: bool, show_fig: bool) -> None:
        x = np.arange(self.n_epochs)
        xticks = np.arange(0, self.n_epochs, 10)

        for optim_name, grad in self.gradients.items():
            grad_mean_abs = np.abs(grad.mean(axis=1).T) + 1e-10
            fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
            sns.heatmap(
                grad_mean_abs,
                ax=ax,
                norm=LogNorm(vmin=grad_mean_abs.min(), vmax=grad_mean_abs.max()),
                cmap='viridis',
                cbar=True,
                cbar_kws={'label': 'Log |Gradient|'},
            )
            for line in self.gradient_lines[optim_name]:
                ax.axhline(y=line, color='tab:red', linestyle='--', alpha=0.5, linewidth=2)

            ax.set(title=f"Gradient Heatmap - {optim_name}", xlabel='Epoch', ylabel='Parameter')

            norm = self.gradient_norms[optim_name].mean(axis=1)
            norm_std = self.gradient_norms[optim_name].std(axis=1)

            ax2 = ax.twiny()
            ax2.set(
                title=f"Gradient Norm - {optim_name}",
                xlabel='Epoch',
                ylabel='Norm',
                ylim=((norm.min() - norm_std.max()) * 1.05, (norm.max() + norm_std.max()) * 1.05),
            )
            ax2.spines['right'].set_color('tab:blue')
            ax2.spines['right'].set_linewidth(2)
            ax2.spines['left'].set_visible(False)

            ax2.plot(x, norm, color='tab:blue')
            ax2.fill_between(x, norm - norm_std, norm + norm_std, color='tab:blue', alpha=0.5)
            ax.set_xticks(xticks)
            ax2.set_xticks(xticks)

            if save_fig:
                fig.savefig(os.path.join(output_dir, f'gradients_{optim_name}.png'))
            if show_fig:
                plt.show()
            plt.close(fig)

    def info(self, print_info: bool = True, plot_info: bool = True, **kwargs) -> None:
        if not plot_info:
            return

        plt_loss = kwargs.get('plt_loss', False)
        plt_grads = kwargs.get('plt_grads', False)
        save_fig = kwargs.get('save_fig', False)
        show_fig = kwargs.get('show_fig', True)
        yscale = kwargs.get('yscale', 'linear')

        output_dir = f"{'/'.join(self.run_folder.split('/')[:-1])}/loss/{self.save_intermediate_folder_name}/"
        os.makedirs(output_dir, exist_ok=True)

        if plt_loss:
            self._plot_loss_curves(output_dir, yscale, save_fig, show_fig)

        has_loss_matrix = self.loss_matrix is not None and next(iter(self.loss_matrix.values())).sum() != 0
        if plt_loss and has_loss_matrix:
            self._plot_loss_matrix(output_dir, yscale, save_fig, show_fig)

        if plt_grads:
            self._plot_gradients(output_dir, save_fig, show_fig)

    def header_run_info(self, info: Dict[str, Dict[str, str | int]]) -> str:
        header = "Run information:\n"
        for key, value in info.items():
            header += f"-{key}:\n"
            for sub_key, sub_value in value.items():
                header += f" -{key}_{sub_key}: {sub_value}\n"
        return header + "\n"

    @staticmethod
    def _filter_mask_unfold(
        sample: NDArray,
        i_unfold: int,
        osc_max: int = _OSC_MAX_EXPORT,
        i_sample: int | None = None,
    ) -> NDArray:
        if i_sample is None:
            mask_unfold = sample[i_unfold, :, :, ..., 0] > _OSC_CONF_THRESHOLD
        else:
            mask_unfold = sample[i_unfold, i_sample, :, ..., 0] > _OSC_CONF_THRESHOLD

        if not mask_unfold.any():
            return np.full((sample.shape[1], 3 * osc_max), -1) if i_sample is None else np.full((3 * osc_max,), -1)

        if i_sample is None:
            res = np.where(mask_unfold[..., None], sample[i_unfold], -1)[..., 1:]
            res_ = np.zeros((res.shape[0], 3 * osc_max))
            for i in range(res.shape[0]):
                rows = res[i].reshape(-1, res[i].shape[-1])
                res_[i] = rows[np.argsort(rows[:, 0])[::-1]][:osc_max].reshape(-1)
            return res_

        res = np.where(mask_unfold[..., None], sample[i_unfold, i_sample], -1)[..., 1:]
        rows = res.reshape(-1, res.shape[-1])
        return rows[np.argsort(rows[:, 0])[::-1]][:osc_max].reshape(-1)

    @staticmethod
    def _filter_osc_regions(
        sample_data: NDArray,
        i_unfold: int,
        osc_max: int = _OSC_MAX_EXPORT,
    ) -> NDArray:
        mask_unfold = sample_data[i_unfold, ..., 0] > _OSC_CONF_THRESHOLD
        if mask_unfold.any():
            return sample_data[i_unfold, mask_unfold, 1:][:osc_max]
        return np.zeros((0, sample_data.shape[-1] - 1))

    def _resolve_export_dir(self, output_dir: str | None, output_name: str | None) -> str:
        if output_dir is None:
            resolved = os.path.join(PROJECT_DIR, 'outputs', 'tests', time.strftime("result_%Y%m%d-%H%M"))
        else:
            resolved = f"{'/'.join(self.run_folder.split('/')[:-1])}/outputs"
        return f"{resolved}/{output_name}" if output_name is not None else resolved

    def _collect_export_tables(
        self,
        max_to_plot: Dict[str, int],
        osc_col_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, Dict[str, NDArray]]], Dict[str, List[str]]]:
        results: Dict[str, Dict[str, Dict[str, NDArray]]] = {}
        col_names_sys = self.system_parameter_names
        n_layers = 1

        for ds_name, ds_results in self.p_sys_pred.items():
            results[ds_name] = {}
            for sys_name, sys_p in ds_results.items():
                n_layers = sys_p.shape[-2]
                results[ds_name][sys_name] = {
                    f"{i_sample:03d}": sys_p[:, i_sample].reshape(sys_p.shape[0], -1)
                    for i_sample in range(max_to_plot[ds_name])
                }
            if n_layers > 1:
                col_names_sys = {
                    k: [
                        f"{i_layer}_{item}"
                        for i_layer in range(2)
                        for item in self.system_parameter_names['system1']
                    ]
                    for k in self.system_parameter_names.keys()
                }

        for ds_name, ds_results in self.p_osc_pred.items():
            for sys_name, osc_p in ds_results.items():
                if osc_p.size == 1:
                    continue
                osc_p_act = np.full((max_to_plot[ds_name], 2 + self.n_unfolds, len(osc_col_names)), np.nan)
                for i_sample in range(max_to_plot[ds_name]):
                    for i_unfold in range(2 + self.n_unfolds):
                        filtered = self._filter_mask_unfold(
                            osc_p, i_unfold, osc_max=_OSC_MAX_EXPORT, i_sample=i_sample
                        )
                        if filtered.shape[0] > 0:
                            osc_p_act[i_sample, i_unfold, :len(filtered)] = filtered
                    sample_key = f"{i_sample:03d}"
                    results[ds_name][sys_name][sample_key] = np.concatenate(
                        [results[ds_name][sys_name][sample_key], osc_p_act[i_sample]], axis=1
                    )

        first_osc_systems = next(iter(self.p_osc_pred.values()), {})
        combined_col_names = {
            key: col_names_sys[key] + (osc_col_names if key in first_osc_systems else [])
            for key in col_names_sys.keys()
        }
        return results, combined_col_names

    @staticmethod
    def _export_per_system_tables(
        output_dir: str,
        results: Dict[str, Dict[str, Dict[str, NDArray]]],
        col_names_sys: Dict[str, List[str]],
    ) -> None:
        for ds_name, ds_results in results.items():
            os.makedirs(os.path.join(output_dir, ds_name), exist_ok=True)
            for sys_name, sys_results in ds_results.items():
                try:
                    xlsx_path = os.path.join(output_dir, ds_name, f"{sys_name}.xlsx")
                    with pd.ExcelWriter(xlsx_path) as writer:
                        for sample_name, sample_data in sys_results.items():
                            try:
                                df = pd.DataFrame(sample_data, columns=col_names_sys[sys_name])
                            except ValueError as e:
                                print(f" - Warning: Failed to create DataFrame for {ds_name}/{sys_name}/{sample_name}: {e}")
                                df = pd.DataFrame(sample_data)
                            df.to_excel(writer, sheet_name=sample_name, index=True)
                except Exception as e:
                    print(f" - Error exporting {ds_name}/{sys_name}: {e}")

    def _compute_osc_residuals(
        self,
        osc_p: NDArray,
        n_samples: int,
        n_osc_cols: int,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        last_list, res_list, pct_list = [], [], []
        for i_sample in range(n_samples):
            sample = osc_p[:, i_sample, 0, :]
            true_osc = self._filter_osc_regions(sample, 0, osc_max=_OSC_MAX_EXPORT)
            last_osc = self._filter_osc_regions(sample, -1, osc_max=_OSC_MAX_EXPORT)

            osc_last = np.full(n_osc_cols, np.nan)
            osc_res = np.full(n_osc_cols, np.nan)
            osc_pct = np.full(n_osc_cols, np.nan)
            osc_last[:last_osc.size] = last_osc.flatten()

            if true_osc.shape[0] > 0 and last_osc.shape[0] > 0:
                min_regions = min(true_osc.shape[0], last_osc.shape[0])
                diff = np.abs(true_osc[:min_regions] - last_osc[:min_regions])
                res_vals = diff.flatten()
                pct_vals = (diff / (np.abs(true_osc[:min_regions]) + 1e-8)).flatten()
                osc_res[:len(res_vals)] = res_vals
                osc_pct[:len(pct_vals)] = pct_vals

            last_list.append(osc_last)
            res_list.append(osc_res)
            pct_list.append(osc_pct)

        return np.array(last_list), np.array(res_list), np.array(pct_list)

    @staticmethod
    def _write_multi_sheet_excel(
        file_path: str,
        data_by_system: Dict[str, NDArray],
        col_names_sys: Dict[str, List[str]],
        ds_name: str,
        label: str,
    ) -> None:
        try:
            with pd.ExcelWriter(file_path) as writer:
                for sys_name, table in data_by_system.items():
                    row_index = [f"sample_{i:03d}" for i in range(table.shape[0])]
                    try:
                        df = pd.DataFrame(table, columns=col_names_sys[sys_name], index=row_index)
                    except ValueError as e:
                        print(f" - Warning: Failed to create {label} DataFrame for {ds_name}/{sys_name}: {e}")
                        df = pd.DataFrame(table, index=row_index)
                    df.to_excel(writer, sheet_name=sys_name, index=True)
            print(f" - Saved {label}: {file_path}")
        except Exception as e:
            print(f" - Error exporting {label} for {ds_name}: {e}")

    def _export_residual_distributions(
        self,
        output_dir: str,
        col_names_sys: Dict[str, List[str]],
        n_osc_cols: int,
    ) -> str:
        print(" - Exporting residual distributions...")
        last_sys_name = ""

        for ds_name, ds_sys_preds in self.p_sys_pred.items():
            last_unfold_data: Dict[str, NDArray] = {}
            residual_data: Dict[str, NDArray] = {}
            residual_data_pct: Dict[str, NDArray] = {}

            for sys_name, sys_p in ds_sys_preds.items():
                last_sys_name = sys_name
                n_samples = sys_p.shape[1]
                true_vals = sys_p[0, ...].reshape(n_samples, -1)
                sys_last = sys_p[-1, ...].reshape(n_samples, -1)
                sys_res = np.abs(true_vals - sys_last)
                sys_pct = sys_res / (np.abs(true_vals) + 1e-8)

                if sys_name in self.p_osc_pred.get(ds_name, {}):
                    osc_p = self.p_osc_pred[ds_name][sys_name]
                    if osc_p.size > 1:
                        osc_last, osc_res, osc_pct = self._compute_osc_residuals(osc_p, n_samples, n_osc_cols)
                        last_unfold_data[sys_name] = np.concatenate([sys_last, osc_last], axis=1)
                        residual_data[sys_name] = np.concatenate([sys_res, osc_res], axis=1)
                        residual_data_pct[sys_name] = np.concatenate([sys_pct, osc_pct], axis=1)
                    else:
                        last_unfold_data[sys_name] = sys_last
                        residual_data[sys_name] = sys_res
                        residual_data_pct[sys_name] = sys_pct
                else:
                    residual_data[sys_name] = sys_res
                    residual_data_pct[sys_name] = sys_pct

            self._write_multi_sheet_excel(
                os.path.join(output_dir, ds_name, "last_unfold.xlsx"),
                last_unfold_data,
                col_names_sys,
                ds_name,
                "last unfold data",
            )
            self._write_multi_sheet_excel(
                os.path.join(output_dir, ds_name, "res_dis.xlsx"),
                residual_data,
                col_names_sys,
                ds_name,
                "residual distribution",
            )
            self._write_multi_sheet_excel(
                os.path.join(output_dir, ds_name, "res_dis_percentage.xlsx"),
                residual_data_pct,
                col_names_sys,
                ds_name,
                "residual distribution",
            )

        return last_sys_name

    def _export_unfold_fit_plots(
        self,
        output_dir: str,
        output_name: str | None,
        max_to_plot: Dict[str, int],
        last_sys_name: str,
    ) -> None:
        print(" - Plotting unfolded fits and saving data...")
        data: Dict[str, NDArray] = {}
        for ds_name, ds_results in self.y_pred.items():
            output_path_ds = output_dir
            if 'exp' in ds_name.lower():
                max_to_plot[ds_name] = next(iter(ds_results.values())).shape[1]
                output_path_ds = os.path.join(output_dir, 'png_unfolds_exp')
                os.makedirs(output_path_ds, exist_ok=True)
            for i_sample in range(max_to_plot[ds_name]):
                plot_path = os.path.join(output_path_ds, f"{ds_name}_{last_sys_name}_{i_sample:02d}.png")
                data.update(plot_unfold_fits(ds_results, i_sample, plot_path))

        ypreds_path = os.path.join(output_dir, f"{output_name}_ypreds.xlsx")
        with pd.ExcelWriter(ypreds_path) as writer:
            for data_name, table_data in data.items():
                try:
                    pd.DataFrame(table_data).to_excel(writer, sheet_name=data_name, index=False)
                except ValueError as e:
                    print(f" - Warning: Failed to create DataFrame for {data_name}: {e}")

    def export_test_result(self, output_dir: str | None = None, output_name: str | None = None) -> None:
        resolved_dir = self._resolve_export_dir(output_dir, output_name)
        max_to_plot = {
            ds_name: min(16, next(iter(ds_y.values())).shape[1])
            for ds_name, ds_y in self.y_pred.items()
        }

        os.makedirs(resolved_dir, exist_ok=True)
        print(f" - export path: {resolved_dir}")
        print(f" - Max samples to save and plot: {max_to_plot}.")

        osc_col_names = [f"{param}_{i:02d}" for i in range(_OSC_MAX_EXPORT) for param in ['w0', 'wp', 'g']]
        results, col_names_sys = self._collect_export_tables(max_to_plot, osc_col_names)
        self._export_per_system_tables(resolved_dir, results, col_names_sys)
        last_sys_name = self._export_residual_distributions(resolved_dir, col_names_sys, len(osc_col_names))
        self._export_unfold_fit_plots(resolved_dir, output_name, max_to_plot, last_sys_name)


class Trainer(nn.Module):
    def __init__(
        self,
        model: nn.Module | MultiModelFramework | str,
        training_system: Dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        training_system = training_system or {}
        self.model = self._create_model(model, training_system.get('init_mode', None))

        base_model = self.base_model
        self.active_models = base_model.active_models
        self.active_systems = base_model.active_systems
        self.dtype, self.device = dt, dv = base_model.dt, base_model.dv

        self.verbose = training_system.get('verbose', 1)
        self.plot_intermediate = kwargs.get('plot_intermediate', False)

        self.loaders: Dict[str, DataLoader] = {}
        self.datasets: Dict[str, SimulationDatasetBatch] = {}
        self.datasets_return_mode: Dict[str, str] = {}

        self.history = History()
        self.track_gradient = training_system.get('track_gradient', False)
        self.clip_grad_norm = training_system.get('clip_grad_norm', 1.0)
        self.run_folder = training_system.get('run_folder', 'outputs/')
        self.wgn_factor = training_system.get('wgn_factor', 0.0)
        self.batch_size = training_system.get('batch_size', 128)
        self.shuffle = training_system.get('shuffle', True)

        self._init_optimiser(training_system)
        self._init_scheduler(training_system)
        self._init_mixed_precision(training_system)

        n_regions_per_scale_per_system = {
            systemname: systeminfo['n_regions_per_scale']
            for systemname, systeminfo in base_model.systems_info.items()
            if 'n_regions_per_scale' in systeminfo
        }
        self.loss_fn = LossFunction(
            self.active_systems,
            dt,
            dv,
            n_regions_per_scale_per_system=n_regions_per_scale_per_system,
            loss_matrix=kwargs.get('loss_matrix', False),
            loss_alpha=training_system.get('loss_alpha', 0.1),
        )
        self.epoch = 0

    @property
    def base_model(self) -> MultiModelFramework:
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _print(self, string: str, indent: int = 0, level: int = 0) -> None:
        if self.verbose >= level:
            print(f"{' ' * indent}{string}")

    def _init_mixed_precision(self, training_system: Dict[str, Any]) -> None:
        self.use_mixed_precision = bool(training_system.get('mixed_precision', False))
        amp_dtype_name = str(training_system.get('amp_dtype', 'bfloat16')).lower()
        self.amp_dtype = _AMP_DTYPE_MAP.get(amp_dtype_name, torch.float16)

        self.amp_device_type = (
            self.device.type
            if isinstance(self.device, torch.device)
            else str(self.device).split(':')[0]
        )
        self.amp_enabled = self.use_mixed_precision and self.amp_device_type in {'cuda', 'cpu'}

        if self.amp_enabled and self.amp_device_type == 'cpu' and self.amp_dtype == torch.float16:
            self.amp_dtype = torch.bfloat16

        use_scaler = self.amp_enabled and self.amp_device_type == 'cuda' and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(device='cuda', enabled=use_scaler)
        self._print(
            f"Mixed precision enabled: {self.amp_enabled} "
            f"(device={self.amp_device_type}, dtype={self.amp_dtype}, scaler={self.scaler.is_enabled()})",
            level=1,
        )

    def _create_model(
        self,
        model: nn.Module | MultiModelFramework | str,
        init_mode: str | None,
    ) -> MultiModelFramework:
        if isinstance(model, str):
            return load_pt_model(model)
        if init_mode is None:
            return model
        return NetworkInitializer(model).initialize(
            mode=init_mode,
            activation_bb='tanh',
            activation_dh='tanh',
            scale=1.0,
            distribution='normal',
        )

    @staticmethod
    def _get_model_n_layers(base_model: MultiModelFramework) -> int:
        if hasattr(base_model, 'dataset_info') and 'n_layers' in base_model.dataset_info:
            return base_model.dataset_info['n_layers']
        if hasattr(base_model, 'n_layers'):
            return base_model.n_layers
        return next(iter(base_model.systems_info.values())).get('n_layers', 1)

    def _build_base_optimiser(
        self,
        optimiser_type: str,
        params,
        training_system: Dict[str, Any],
    ) -> torch.optim.Optimizer:
        builders: Dict[str, Callable[[], torch.optim.Optimizer]] = {
            'adam': lambda: torch.optim.Adam(
                params,
                lr=self.lr_base,
                betas=training_system.get('betas', (0.9, 0.999)),
                eps=training_system.get('eps', 1e-4),
                weight_decay=training_system.get('weight_decay', 0),
            ),
            'adamw': lambda: torch.optim.AdamW(
                params,
                lr=self.lr_base,
                betas=training_system.get('betas', (0.9, 0.999)),
                eps=training_system.get('eps', 1e-4),
                weight_decay=training_system.get('weight_decay', 1e-2),
            ),
            'radam': lambda: torch.optim.RAdam(
                params,
                lr=self.lr_base,
                betas=training_system.get('betas', (0.9, 0.999)),
                eps=training_system.get('eps', 1e-4),
                weight_decay=training_system.get('weight_decay', 1e-4),
                decoupled_weight_decay=True,
            ),
            'sgd': lambda: torch.optim.SGD(
                params,
                lr=self.lr_base,
                momentum=training_system.get('momentum', 0.9),
                weight_decay=training_system.get('weight_decay', 1e-4),
                nesterov=training_system.get('nesterov', True),
            ),
        }
        builder = builders.get(optimiser_type)
        if builder is None:
            raise ValueError(f"optimiser {optimiser_type} not supported")
        return builder()

    def _wrap_optimiser(
        self,
        optimiser_algo: str,
        base_optim: torch.optim.Optimizer,
        n_layers: int,
        n_unfolds: int,
    ) -> Dict[str, Any]:
        base_model = self.base_model
        if optimiser_algo == 'pcgrad':
            return {'pcgrad': PCGrad(base_optim, base_model.dt, base_model.dv, 'sum', self.optimisation_mode)}
        if optimiser_algo == 'nash':
            n_tasks_by_mode = {
                'system': n_layers * 2 * n_unfolds * 4,
                'unfold': n_unfolds,
                'complete': 1,
                'scale': 1,
                'optics-type': 1,
                'none': 1,
                'scale-optics-type': 12,
            }
            return {
                'nash': NashMTL(
                    base_optim,
                    n_tasks=n_tasks_by_mode[self.optimisation_mode],
                    device=base_model.dv,
                    update_weights_every=10,
                    optim_niter=5,
                )
            }
        return {'base': BaseOptimiser(base_optim, base_model.dt, base_model.dv, 'sum', self.optimisation_mode)}

    def _init_optimiser(self, training_system: Dict[str, Any]) -> None:
        base_model = self.base_model
        n_layers = self._get_model_n_layers(base_model)
        self.optimisation_mode = training_system.get('optimisation_mode', 'complete')
        optimiser_type = training_system.get('optimiser', 'adam').lower()
        self.lr_base = training_system.get('lr', 1e-3)
        optimiser_algo = training_system.get('optimiser_algo', 'base').lower()

        base_optim = self._build_base_optimiser(optimiser_type, self.model.parameters(), training_system)
        self.weight_optimiser = self._wrap_optimiser(optimiser_algo, base_optim, n_layers, base_model.n_unfolds)

    def _build_scheduler(
        self,
        optimiser: torch.optim.Optimizer,
        scheduler_type: str,
        training_system: Dict[str, Any],
    ):
        if scheduler_type == 'StepLR':
            return StepLR(
                optimiser,
                step_size=training_system.get('scheduler_step_size1', 10),
                gamma=training_system.get('scheduler_gamma1', 0.1),
            )
        if scheduler_type == 'CosineAnnealingWR':
            return CosineAnnealingWarmRestarts(
                optimiser,
                T_0=training_system.get('T_0', 20),
                T_mult=training_system.get('T_mult', 1),
                eta_min=training_system.get('eta_min', 1e-3),
            )
        return None

    def _init_scheduler(self, training_system: Dict[str, Any]) -> None:
        scheduler_type = training_system.get('scheduler_type', 'none')
        schedulers = {}
        for key, value in self.weight_optimiser.items():
            scheduler = self._build_scheduler(value.optimiser, scheduler_type, training_system)
            if scheduler is not None:
                schedulers[key] = scheduler
        self.scheduler = schedulers

    def _build_info_header(self) -> Dict[str, Any]:
        return {
            'data': {},
            'model': self.model.get_info(),
            'training': {
                'optimisation_mode': self.optimisation_mode,
                'batch_size': self.batch_size,
            },
        }

    def _init_history(self, epochs: int, info_header: Dict[str, Any], **kwargs) -> None:
        self.save_intermediate_name = self.history.init_history(
            run_folder=self.run_folder,
            epochs=epochs,
            loaders=self.loaders,
            n_systems=len(self.active_systems),
            n_unfolds=self.base_model.n_unfolds,
            save_intermediate=kwargs.get('history_save_intermediate', False),
            save_intermediate_name=kwargs.get('outputname_history', 'loss'),
            save_trail_id=kwargs.get('save_trail_id', None),
            info=info_header,
        )

    def _init_save_intermediate(self, n_samples_to_save: int = 1) -> None:
        if n_samples_to_save == 0:
            self.save_intermediate_y = None
            return

        self.save_intermediate_y: Dict[str, Dict[str, NDArray]] = defaultdict(dict)
        for ds_name, item in self.datasets.items():
            _, _, _, y, _ = item[0]
            for system_key, system_y in y.items():
                self.save_intermediate_y[ds_name][system_key] = np.zeros(
                    (self.base_model.n_unfolds + 2, n_samples_to_save, len(system_y))
                )

    def load_dataset(self, to_import: Dict[str, SimulationDatasetBatch | DataLoader], **kwargs) -> None:
        batch_size = kwargs.get('batch_size', self.batch_size)
        shuffle = kwargs.get('shuffle', self.shuffle)
        shuffle_test = kwargs.get('shuffle_test', False)

        for key, value in to_import.items():
            if isinstance(value, SimulationDatasetBatch):
                value.purge_ds(self.base_model.active_systems)
                loader = DataLoader(
                    value,
                    batch_size=batch_size,
                    shuffle=shuffle_test if key in ('exp', 'test') else shuffle,
                )
                self.datasets[key] = value
                self.datasets_return_mode[key] = value.y_return_mode
            elif isinstance(value, DataLoader):
                loader = value
            else:
                raise ValueError(f"Value of type {type(value)} is not supported.")
            self.loaders[key] = loader

    def train(self, epochs: int, **kwargs) -> History:
        save_epoch = kwargs.get('save_epoch', [-1])
        save_idx = kwargs.get('save_idx', [])
        save_model = kwargs.get('save_model', None)
        save_inter = {str(epoch): save_idx for epoch in save_epoch}
        self.plot_intermediate = kwargs.get('plot_intermediate', False)
        self.plot_dir = kwargs.get('plot_dir', f"{PROJECT_DIR}/outputs/intermediate")
        self._init_save_intermediate(len(save_idx))

        on_best_val = kwargs.get('on_best_val', None)
        self.best_val = (None, np.inf)

        self._lr_update(0)
        self._init_history(epochs, self._build_info_header(), **kwargs)
        self.loss_fn.n_epochs = epochs
        self.loss_fn.init_epochs(epochs, n_unfolds=self.model.n_unfolds)

        for epoch in range(epochs):
            self.epoch = epoch
            print(f"Epoch {self.epoch + 1}/{epochs}:")
            idx_to_save = save_inter.get(str(epoch), [-1])

            for loader_name, loader in self.loaders.items():
                if loader is None:
                    continue

                losses_loader, details = self.loader_update(loader, mode=loader_name, idx_to_save=idx_to_save)
                mean_loss = float(losses_loader.mean())
                self._print(f" - {loader_name}: {mean_loss:.4f} (t={details['time_elapsed']:.1f}s)", indent=2)
                self._print(f" - Memory Usage: {print_memory_usage(verbose=0)}", indent=2, level=2)

                if loader_name == 'val' and mean_loss < self.best_val[1]:
                    self.best_val = (epoch, mean_loss)
                    if on_best_val is not None:
                        on_best_val(epoch, self.best_val[1])

            self._lr_update(epoch)

        if save_model is not None:
            save_pt_model(self.model, save_model)

        return self.history

    def init_evaluation(self, epochs: int, **kwargs) -> None:
        self.plot_intermediate = False
        self._init_save_intermediate(0)
        self._init_history(epochs, self._build_info_header(), **kwargs)
        self.loss_fn.n_epochs = epochs
        self.loss_fn.init_epochs(epochs, n_unfolds=self.model.n_unfolds)
        self.epoch = epochs - 1

    def loader_update(
        self,
        loader,
        mode: str = 'train',
        update_history: bool = True,
        **kwargs,
    ):
        idx_to_save = kwargs.get('idx_to_save', [-1])
        return_y = kwargs.get('return_y', False)
        return_p = kwargs.get('return_p', False)
        losses = np.zeros(len(loader), dtype=np.float32)
        test_mode = 'test' in mode

        time_start = time.time()
        optimise = mode == 'train'
        self.model.train() if optimise else self.model.eval()
        return_dict_batch: Dict[str, Any] = {}

        with torch.set_grad_enabled(optimise):
            for i_batch, response_loader in enumerate(loader):
                batchtime_start = time.time()
                loss, return_dict_batch = self.batch_update(
                    response_loader,
                    optimise,
                    return_y=return_y,
                    return_p=return_p,
                    idx_to_save=idx_to_save,
                    ds_name=mode,
                    i_batch=i_batch,
                )
                batchtime_end = time.time()

                if update_history:
                    self.history.batch_update(
                        loss,
                        return_dict_batch['loss_matrix'],
                        {
                            'dataset': mode,
                            'system': 0,
                            'epoch': self.epoch,
                            'batch': i_batch,
                            'time': batchtime_end - batchtime_start,
                        },
                    )

                if test_mode:
                    self.history.test_update(
                        return_dict_batch,
                        {'dataset': mode, 'system': 0, 'batch': i_batch},
                    )

                losses[i_batch] = loss
                self._print(f"Batch {i_batch + 1}/{len(loader)}: Loss = {loss:.4f}", indent=2, level=2)

        time_elapsed = time.time() - time_start

        should_plot = (
            self.plot_intermediate
            and idx_to_save not in ([-1], [])
            and self.model.use_physics
            and mode in ('val', 'exp')
        )
        if not should_plot:
            return losses, {'time_elapsed': time_elapsed, 'y': return_dict_batch.get('y', None)}

        plot_intermediate_y(
            self.save_intermediate_y[mode],
            idx_to_save,
            {'ds': mode, 'epoch': self.epoch},
            {
                'plt_res': True,
                'plot_dir': self.plot_dir,
                'wn_mask': getattr(self.base_model, 'wn_mask', None),
            },
        )
        return losses, {'time_elapsed': time_elapsed, 'y': None}

    @staticmethod
    def _add_wgn(x: Tuple[torch.Tensor, ...] | torch.Tensor, wgn_factor: float):
        if isinstance(x, tuple):
            return tuple(Trainer._add_wgn(xi, wgn_factor) for xi in x)
        return x + wgn_factor * torch.randn_like(x)

    @staticmethod
    def _extract_loss_value(loss) -> float:
        if isinstance(loss, torch.Tensor):
            return loss.item() if loss.ndim == 0 else loss.sum().item()
        return sum(item.item() for item in loss)

    def _backward_and_step(self, loss, i_batch: int) -> None:
        base_model = self.base_model
        scaler_enabled = self.scaler.is_enabled()
        scaler_arg = self.scaler if scaler_enabled else None
        skip_optimisers = set()

        for name, optim in self.weight_optimiser.items():
            optim_params = optim.optimiser.param_groups[0]['params']
            optim.backward(loss, shared_parameters=self.model.parameters(), scaler=scaler_arg)

            if scaler_enabled:
                self.scaler.unscale_(optim.optimiser)

            has_non_finite_grad = any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in optim_params
            )
            if has_non_finite_grad:
                skip_optimisers.add(name)
                norm_of_optim = torch.tensor(float('nan'), device=self.device)
                self._print(f"Optimise {name}: non-finite gradients detected; skipping step.", indent=3, level=1)
            else:
                norm_of_optim = torch.nn.utils.clip_grad_norm_(optim_params, max_norm=self.clip_grad_norm)
                if not torch.isfinite(norm_of_optim):
                    skip_optimisers.add(name)
                    self._print(f"Optimise {name}: non-finite gradient norm detected; skipping step.", indent=3, level=1)

            if self.track_gradient:
                grads, lines = base_model.get_gradient()
                self.history.gradient_update(self.epoch, i_batch, name, grads, norm_of_optim, lines)

            if torch.isfinite(norm_of_optim):
                self._print(f"Optimise {name}: Norm = {norm_of_optim:.2f} (before clipping)", indent=3, level=2)

        for name, optim in self.weight_optimiser.items():
            if name in skip_optimisers:
                optim.zero_grad(set_to_none=True)
                continue
            if scaler_enabled:
                self.scaler.step(optim.optimiser)
            else:
                optim.step()
            optim.zero_grad(set_to_none=True)

        if scaler_enabled:
            self.scaler.update()

    def _build_batch_return_dict(
        self,
        return_y: bool,
        return_p: bool,
        wn: Dict[str, torch.Tensor],
        y_noised: Dict[str, torch.Tensor],
        x_sys,
        x_osc,
        x_sys_true,
        x_osc_true,
        response_model_np: Dict[str, Any],
        loss_matrix,
    ) -> defaultdict:
        return_dict = defaultdict(dict)
        if return_y:
            y_pred = response_model_np['y']
            return_dict['y'] = {
                sys_name: torch.cat(
                    [
                        self.base_model._select_dict_from_subset(wn, sys_name)[None, None, :].repeat(
                            1, y_noised[sys_name].shape[0], 1
                        ),
                        torch.as_tensor(y_noised[sys_name]).unsqueeze(0),
                        torch.as_tensor(y_pred[sys_name]),
                    ],
                    dim=0,
                )
                for sys_name in y_noised.keys()
            }
        if return_p:
            return_dict['p_sys'] = response_model_np['p_sys']
            return_dict['p_osc'] = response_model_np['p_osc']
            return_dict['p_sys_init'] = {k: pt2np(v) for k, v in x_sys[0].items()}
            return_dict['p_osc_init'] = {k: pt2np(v) for k, v in x_osc[0].items()}
            return_dict['p_sys_true'] = {k: pt2np(v) for k, v in x_sys_true.items()}
            return_dict['p_osc_true'] = (
                {k: pt2np(v) for k, v in x_osc_true.items()} if x_osc_true is not None else None
            )
        if loss_matrix is not None:
            return_dict['loss_matrix'] = pt2np(loss_matrix)
        return return_dict

    def batch_update(self, response_loader: Tuple[torch.Tensor], optimise: bool = True, **kwargs):
        ds_name = kwargs.get('ds_name', '')
        i_batch = kwargs.get('i_batch', 0)
        return_y = kwargs.get('return_y', False)
        return_p = kwargs.get('return_p', False)
        idx_to_save = kwargs.get('idx_to_save', [-1])

        wn, x_sys, x_osc, y, idx = response_loader
        wn = {k: v[0] for k, v in wn.items()}
        x_sys_true = x_sys[1]
        x_osc_true = x_osc[1]
        y = select_noised(y, self.datasets_return_mode[ds_name])

        y_noised = {k: self._add_wgn(v, self.wgn_factor) for k, v in y.items()} if self.wgn_factor > 0 else y
        with torch.amp.autocast(
            device_type=self.amp_device_type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            response_model = self.model(wn, y=y_noised, x_sys=x_sys, x_osc=x_osc)

        loss, loss_matrix, _ = self.loss_fn.forward(
            self.epoch,
            response_model['p_sys'],
            response_model['p_osc'],
            x_sys_true,
            x_osc_true,
            reduce=self.optimisation_mode,
        )
        loss_value = self._extract_loss_value(loss)

        if optimise:
            self._backward_and_step(loss, i_batch)

        del loss
        response_model_np = {k: pt2np(v) for k, v in response_model.items()}

        mask_to_save = torch.isin(idx, torch.tensor(idx_to_save, device=idx.device))
        if mask_to_save.any():
            self._save_intermediate(
                ds_name,
                idx,
                mask_to_save,
                idx_to_save,
                response_model_np,
                {k: pt2np(v) for k, v in wn.items()},
                {k: pt2np(v) for k, v in y.items()},
            )

        return_dict = self._build_batch_return_dict(
            return_y,
            return_p,
            wn,
            y_noised,
            x_sys,
            x_osc,
            x_sys_true,
            x_osc_true,
            response_model_np,
            loss_matrix,
        )
        return loss_value, return_dict

    def test(self, loaders: List[str | DataLoader], **kwargs) -> None:
        to_export = kwargs.get('to_export', False)
        resolved_loaders: Dict[str, DataLoader] = {}

        for loader in loaders:
            if isinstance(loader, str) and loader in self.loaders:
                test_key = f"test_{loader}"
                resolved_loaders[test_key] = self.loaders[loader]
                self.datasets_return_mode[test_key] = self.datasets_return_mode[loader]
            elif isinstance(loader, DataLoader):
                resolved_loaders[f"test_{loader}"] = loader

        self.history.init_p_preds(
            resolved_loaders,
            wn_mask=getattr(self.base_model, 'wn_mask', None),
        )

        print("Testing:")
        for loader_name, loader in resolved_loaders.items():
            if loader is None:
                continue
            losses_eval, details = self.loader_update(
                loader,
                mode=loader_name,
                update_history=False,
                return_p=True,
                return_y=True,
            )
            self._print(f" - {loader_name}: {losses_eval.mean():.4f} (t={details['time_elapsed']:.1f}s)", indent=1)

        if to_export:
            self.history.export_test_result(self.run_folder, self.save_intermediate_name)

    def _lr_update(self, epoch: int):
        last_lr = new_lr = None
        for name, scheduler in self.scheduler.items():
            if epoch == 0:
                return self.weight_optimiser[name].optimiser.param_groups[0]['lr']
            last_lr = self.weight_optimiser[name].optimiser.param_groups[0]['lr']
            scheduler.step()
            new_lr = self.weight_optimiser[name].optimiser.param_groups[0]['lr']
        return (last_lr, new_lr)

    def _save_intermediate(
        self,
        ds_name,
        batch_idx,
        mask_to_save,
        idx_to_save,
        response_model,
        wn,
        y_true,
    ) -> None:
        _select = self.base_model._select_dict_from_subset
        matched = torch.isin(torch.tensor(idx_to_save), batch_idx[mask_to_save])
        for system_name, system_y in response_model['y'].items():
            self.save_intermediate_y[ds_name][system_name][0, matched] = _select(wn, system_name)
            self.save_intermediate_y[ds_name][system_name][1, matched] = pt2np(y_true[system_name][mask_to_save])
            self.save_intermediate_y[ds_name][system_name][2:, matched] = pt2np(system_y[:, mask_to_save, :])
