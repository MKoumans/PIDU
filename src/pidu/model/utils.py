from os import makedirs, path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import torch

from pidu.data.utils import pt2np
from pidu.paths import MODELS_DIR

_SYS_MASK_TRAINABLE_COLS: Dict[int, tuple[int | slice, ...]] = {
    1: (2,),
    2: (slice(-6, -3),),
    3: (2, slice(-6, None)),
}

_P_MASK_FREE_COLS: Dict[int, tuple[int | slice, ...]] = {
    1: (2,),
    2: (slice(-6, -3),),
}


def create_masks_sys(
    usecase: int,
    n_layers: int,
    n_sys_pars: int,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    dt = kwargs.get('dt', torch.float32)
    dv = kwargs.get('dv', 'cpu')

    if usecase not in _SYS_MASK_TRAINABLE_COLS:
        raise ValueError(f"Unsupported usecase: {usecase}")

    mask_sys = torch.zeros((n_layers, n_sys_pars), dtype=dt, device=dv)
    one = torch.tensor(1, dtype=dt, device=dv)
    for col in _SYS_MASK_TRAINABLE_COLS[usecase]:
        mask_sys[:, col] = one

    return {'system1': mask_sys, 'system2': mask_sys}


def create_masks_osc(
    n_layers: int,
    n_scales: Dict[str, int],
    n_regions_max: Dict[str, int],
    n_attribs_label: int,
    std_val: Dict[str, int],
    **kwargs,
) -> Dict[str, torch.Tensor]:
    dt = kwargs.get('dt', torch.float32)
    dv = kwargs.get('dv', 'cpu')

    return {
        system_name: torch.full(
            (n_layers, n_scales[system_name], system_n_reg, n_attribs_label),
            std_val.get(system_name, 1),
            dtype=dt,
            device=dv,
        )
        for system_name, system_n_reg in n_regions_max.items()
    }


def create_masks_p(
    usecase: int,
    n_layers: int,
    n_sys_pars: dict,
    n_osc_pars: dict,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    dt = kwargs.get('dt', torch.int16)
    dv = kwargs.get('dv', 'cpu')
    zero = torch.tensor(0, dtype=dt, device=dv)

    mask_sys = torch.ones_like(n_sys_pars['system1'], dtype=dt, device=dv)
    for col in _P_MASK_FREE_COLS.get(usecase, ()):
        mask_sys[:, col] = zero

    mask_osc = torch.zeros_like(n_osc_pars['system1'][..., -3:], dtype=dt, device=dv).flatten(1)
    combined = torch.cat([mask_sys, mask_osc], dim=1)
    return {'system1': combined, 'system2': combined.clone()}


def plot_intermediate_y(
    y: torch.Tensor | Dict[str, torch.Tensor],
    idx: List[int],
    info: Dict[str, str],
    plot_kwgs: Dict[str, Any],
) -> None:
    ds_name = info['ds']
    epoch = info['epoch']
    wn_mask = plot_kwgs.get('wn_mask', None)
    plt_res = plot_kwgs.get('plt_res', False)

    save_path = plot_kwgs.get('plot_dir', f'outputs/intermediate/{ds_name}/y')
    makedirs(save_path, exist_ok=True)

    if isinstance(y, torch.Tensor):
        y = {'system': y}

    y_keys = list(y.keys())
    n_unfolds = y[y_keys[0]].shape[0] - 2
    n_systems = len(y_keys)
    colors = ['tab:green', 'tab:blue', 'tab:red']
    system_label = path.commonprefix(y_keys).rstrip('_') if n_systems > 1 else y_keys[0]

    for i_sample, dataset_idx in enumerate(idx):
        plt.ioff()
        fig, axes = plt.subplots(
            n_unfolds,
            n_systems,
            figsize=(max(10, 3 * n_systems), max(3, 2 * n_unfolds)),
            dpi=300,
            sharex='col',
            squeeze=False,
        )
        plt.subplots_adjust(wspace=0.2, hspace=0)

        for i_system, system_name in enumerate(y_keys):
            y_np = pt2np(y[system_name])
            if wn_mask is not None:
                wn_mask_subsystem = next(
                    (v for k, v in wn_mask.items() if system_name.startswith(k)), None
                )
                if wn_mask_subsystem is not None:
                    y_np[1:] = np.where(pt2np(wn_mask_subsystem), y_np[1:], np.zeros_like(y_np)[1:])

            x_ = y_np[0, i_sample, :]
            y_true = y_np[1, i_sample, :]

            for i_unfold in range(n_unfolds):
                ax = axes[i_unfold][i_system]
                ax.set(xlim=(x_.min(), x_.max()))
                ax.grid(which='major', color='black', linestyle='-', linewidth=0.5)

                if i_unfold < n_unfolds - 2:
                    ax.label_outer()
                else:
                    ax.set_xlabel('Wavenumbers (cm^-1)')
                    ax.tick_params(axis='x', labelrotation=45, labelsize=8)

                y_pred = y_np[2 + i_unfold, i_sample, :]
                ax.plot(x_, y_true, color=colors[0], label='True')
                ax.plot(x_, y_pred, color=colors[1], label='Predicted')
                if plt_res:
                    abs_res = np.abs(y_pred - y_true)
                    ax.plot(x_, abs_res, linestyle='dashed', color=colors[2], label=f'Residuals{abs_res.sum():.1e}')

        plt.savefig(f'{save_path}/{system_label}_{epoch}_{dataset_idx}.png')
        plt.close(fig)
        plt.ion()


def print_memory_usage(verbose: int = 0) -> str | None:
    if verbose < 1:
        return None

    lines = []
    for device_id in range(torch.cuda.device_count()):
        device = torch.device(f'cuda:{device_id}')
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        cached = torch.cuda.memory_reserved(device) / (1024 ** 3)
        lines.append(f"[GPU {device_id}] Allocated: {allocated:.2f} GB, Cached: {cached:.2f} GB\n")
    return "".join(lines)


def plot_unfold_fits(
    ds_sys: Dict[str, NDArray],
    i_sample: int,
    export_path: str,
) -> dict[str, NDArray]:
    was_interactive = plt.isinteractive()
    if was_interactive:
        plt.ioff()

    n_unfolds = next(iter(ds_sys.values())).shape[0] - 2
    fig, axes = plt.subplots(
        n_unfolds,
        len(ds_sys),
        figsize=(10, 5),
        dpi=300,
        sharex=False,
        sharey=False,
        squeeze=False,
    )

    data: dict[str, NDArray] = {}
    for sys_count, (sys_name, sys_y) in enumerate(ds_sys.items()):
        y_min = min(sys_y[2:, i_sample, :].min(), sys_y[1, i_sample, :].min())
        y_max = max(sys_y[2:, i_sample, :].max(), sys_y[1, i_sample, :].max())

        data_system = np.zeros((2 + n_unfolds, sys_y.shape[-1]))
        wn = sys_y[0, i_sample, :]
        y_true = sys_y[1, i_sample, :]
        data_system[0, :] = wn
        data_system[1, :] = y_true

        for i_unfold in range(n_unfolds):
            ax = axes[i_unfold, sys_count]
            y_pred = sys_y[i_unfold + 2, i_sample, :]
            data_system[i_unfold + 2, :] = y_pred

            ax.plot(wn, y_true, color='tab:blue', label='True')
            ax.plot(wn, y_pred, color='tab:orange', linestyle='--', label=f'Unfold {i_unfold}')
            ax.set(ylim=(y_min * 1.1, y_max * 1.1), xlim=(wn.min(), wn.max()))
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            if i_unfold < n_unfolds - 1:
                ax.set_xticks([])

        data[f"{sys_name}_{i_sample:03d}"] = data_system
        if sys_count + 1 == sys_y.shape[1]:
            break

    plt.subplots_adjust(hspace=0, left=0.07, right=0.97, top=0.97, bottom=0.07)
    fig.tight_layout(pad=0.0)
    fig.savefig(export_path)
    plt.close(fig)

    if was_interactive:
        plt.ion()

    return data


def save_model_by_trail(
    model: torch.nn.Module,
    usecase: int,
    model_type: str,
    trail: int,
    model_id: int | None = None,
    suffix: str = '',
) -> str:
    from pidu.checkpoints import checkpoint_path, next_model_id

    if model_id is None:
        model_id = next_model_id(usecase, model_type, trail, models_dir=MODELS_DIR)
    save_path = checkpoint_path(usecase, model_type, trail, model_id, best=suffix == '-best', models_dir=MODELS_DIR)
    makedirs(save_path.parent, exist_ok=True)
    torch.save(model, save_path)
    return str(save_path)
