from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from pidu.data.preprocess import apply_mask, channel_mask, system_masks
from pidu.model.networks.activations import ParameterActivations
from pidu.model.networks.common import select_dict_from_subset


class CNNBasic(nn.Module):
    def __init__(
        self,
        system_info: Dict[str, Dict[str, Any]],
        model_info: Dict[str, Dict[str, Any]],
        *args,
        **kwargs,
    ):
        super().__init__()
        self.dt = kwargs.get('dtype', torch.float32)
        self.dv = kwargs.get('device', torch.device('cpu'))
        self.verbose = kwargs.get('verbose', 0)

        self.systems_info = {k: v for k, v in system_info['systems'].items() if v is not None}
        self.model_info = model_info
        self.active_systems = list(self.systems_info.keys())
        self.active_models = model_info['active_models']
        self.n_layers = system_info['dataset_info']['n_layers']
        self.n_sys_params = system_info['dataset_info']['n_system_parameters']
        self.dataset_info = system_info['dataset_info']
        self.p_gen_params = system_info.get('p_gen', {})
        self.n_unfolds = 1
        self.use_physics = False

        self.mask_sys = model_info.get('mask_x_sys', {})
        self.mask_osc = model_info.get('mask_x_osc', {})
        self.wn_mask = system_masks(self.systems_info, model_info.get('create_wn_mask', False))
        self.cnn_size = float(model_info.get('cnn_size', 1.0))
        if self.cnn_size <= 0:
            raise ValueError(f"cnn_size must be positive, got {self.cnn_size}")

        conv_channels = (self._scale_width(32), self._scale_width(64), self._scale_width(128))
        fc_widths = (self._scale_width(512), self._scale_width(256))
        cnn_out_size = conv_channels[-1] * 8

        self.param_activations = self._create_activations()

        self.cnn_per_system = nn.ModuleDict()
        self.fc_per_system = nn.ModuleDict()
        for systemname in self.active_systems:
            self.cnn_per_system[systemname] = self._build_conv_encoder(conv_channels)
            self.fc_per_system[systemname] = self._build_fc_encoder(cnn_out_size, fc_widths)

        self.sys_output_heads, self.osc_output_heads = self._build_output_heads(fc_widths[1])

        self.architecture_dims = {
            'conv_channels': conv_channels,
            'fc_widths': fc_widths,
            'cnn_out_size': cnn_out_size,
        }
        self._print(f"CNNBasic size={self.cnn_size:.3f} -> conv={conv_channels}, fc={fc_widths}")
        self._print(f"CNNBasic initialized with {self._count_parameters()}k parameters")

    def __setstate__(self, state: Dict[str, Any]) -> None:
        super().__setstate__(state)
        if 'wn_mask' not in self.__dict__:
            self.wn_mask = system_masks(self.systems_info, self.model_info.get('create_wn_mask', False))

    def _scale_width(self, base_width: int) -> int:
        return max(1, int(round(base_width * self.cnn_size)))

    def _build_conv_encoder(self, conv_channels: Tuple[int, int, int]) -> nn.Sequential:
        c0, c1, c2 = conv_channels
        return nn.Sequential(
            nn.Conv1d(2, c0, kernel_size=7, stride=2, padding=3, dtype=self.dt, device=self.dv),
            nn.ReLU(),
            nn.BatchNorm1d(c0, dtype=self.dt, device=self.dv),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c0, c1, kernel_size=5, stride=2, padding=2, dtype=self.dt, device=self.dv),
            nn.ReLU(),
            nn.BatchNorm1d(c1, dtype=self.dt, device=self.dv),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c1, c2, kernel_size=3, stride=1, padding=1, dtype=self.dt, device=self.dv),
            nn.ReLU(),
            nn.BatchNorm1d(c2, dtype=self.dt, device=self.dv),
            nn.AdaptiveAvgPool1d(8),
        )

    def _build_fc_encoder(self, cnn_out_size: int, fc_widths: Tuple[int, int]) -> nn.Sequential:
        w0, w1 = fc_widths
        return nn.Sequential(
            nn.Linear(cnn_out_size, w0, dtype=self.dt, device=self.dv),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(w0, w1, dtype=self.dt, device=self.dv),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

    def _build_output_heads(self, fc_out_dim: int) -> Tuple[nn.ModuleDict, nn.ModuleDict]:
        sys_heads = nn.ModuleDict()
        for systemname in self.active_systems:
            mask_shape = self.mask_sys.get(systemname)
            n_sys_out = mask_shape.shape[-1] if mask_shape is not None else self.n_sys_params
            sys_heads[systemname] = nn.Linear(
                fc_out_dim, self.n_layers * n_sys_out, dtype=self.dt, device=self.dv
            )

        osc_heads = nn.ModuleDict()
        for systemname in self.active_systems:
            mask_shape = self.mask_osc.get(systemname)
            if mask_shape is not None:
                osc_heads[systemname] = nn.Linear(
                    fc_out_dim, int(np.prod(mask_shape.shape)), dtype=self.dt, device=self.dv
                )

        return sys_heads, osc_heads

    def _create_activations(self) -> ParameterActivations:
        first_system = self.systems_info[self.active_systems[0]] if self.active_systems else {}
        wn = first_system.get('wn')
        region_width = first_system.get('region_width', [256])
        if not isinstance(region_width, list):
            region_width = [region_width]

        return ParameterActivations(
            n_layers=self.n_layers,
            wn=wn,
            region_width=region_width,
            p_gen_params=self.p_gen_params,
            dt=self.dt,
            dv=self.dv,
            build_system=True,
            build_oscillator=True,
            factor=1,
        )

    def _print(self, string: str, indent: int = 0, level: int = 1) -> None:
        if self.verbose >= level:
            print(f"{' ' * indent}{string}")

    def _count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad) // 1000

    def _select_dict_from_subset(self, dict_: dict, model_name: str) -> Dict[str, Any]:
        return select_dict_from_subset(dict_, model_name)

    def _resolve_system_name(self, modelname: str) -> str:
        return next(k for k in self.active_systems if modelname.startswith(k))

    def _activate_oscillator_params(self, z_osc: torch.Tensor, systemname: str) -> torch.Tensor:
        pa = self.param_activations
        n_regions_per_scale = self.systems_info[systemname]['n_regions_per_scale']
        p_osc = torch.zeros_like(z_osc, dtype=self.dt, device=self.dv)

        for idx_layer in range(len(pa.act_w0)):
            for idx_scale in range(len(pa.act_w0[idx_layer])):
                n_regions = (
                    n_regions_per_scale[idx_scale]
                    if idx_scale < len(n_regions_per_scale)
                    else z_osc.shape[-2]
                )
                z_slice = z_osc[:, idx_layer, idx_scale, :n_regions]
                p_osc[:, idx_layer, idx_scale, :n_regions, 0] = pa.sigmoid(pa.act_os(z_slice[..., 0]))
                p_osc[:, idx_layer, idx_scale, :n_regions, 1] = pa.act_w0[idx_layer][idx_scale](z_slice[..., 1])
                p_osc[:, idx_layer, idx_scale, :n_regions, 2] = pa.act_wp[idx_layer][idx_scale](z_slice[..., 2])
                p_osc[:, idx_layer, idx_scale, :n_regions, 3] = pa.act_g[idx_layer][idx_scale](z_slice[..., 3])

        return p_osc

    def _activate_to_p(
        self,
        z_sys: torch.Tensor | None = None,
        z_osc: torch.Tensor | None = None,
        systemname: str | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        pa = self.param_activations
        p_sys = pa.to_system_params(z_sys) if z_sys is not None else None
        p_osc = self._activate_oscillator_params(z_osc, systemname) if (z_osc is not None and pa.act_w0) else None
        return p_sys, p_osc

    def summary(self) -> None:
        print("Model Summary for CNNBasic:")
        print(f" - Size factor: {self.cnn_size}")
        print(f" - Conv channels: {self.architecture_dims['conv_channels']}")
        print(f" - FC widths: {self.architecture_dims['fc_widths']}")
        print(f" - Total trainable parameters: {self._count_parameters()}k")

    def get_info(self) -> Dict[str, Any]:
        return {
            'name': 'CNN',
            'type': 'CNNBasic',
            'cnn_size': self.cnn_size,
            'architecture_dims': self.architecture_dims,
        }

    def _init_forward_storage(
        self,
        z_sys_init: Dict[str, torch.Tensor],
        p_sys_true: Dict[str, torch.Tensor],
        z_osc_init: Dict[str, torch.Tensor],
        p_osc_true: Dict[str, torch.Tensor],
        y: Dict[str, torch.Tensor],
    ):
        dt, dv = self.dt, self.dv
        z_hat_sys, z_hat_osc, p_hat_sys, p_hat_osc, y_hat, to_pred = {}, {}, {}, {}, {}, {}

        for modelname in self.active_models:
            systemname = self._resolve_system_name(modelname)
            to_pred[modelname] = {}

            mask_sys = self.mask_sys.get(systemname)
            if mask_sys is not None:
                z_hat_sys[modelname] = torch.where(
                    mask_sys.bool(),
                    z_sys_init[systemname],
                    torch.zeros_like(z_sys_init[systemname], dtype=dt, device=dv),
                )
                p_hat_sys[systemname] = torch.zeros_like(p_sys_true[systemname], dtype=dt, device=dv)
                to_pred[modelname]['sys'] = True
            else:
                to_pred[modelname]['sys'] = False
                z_hat_sys[modelname] = [None] * self.n_unfolds
                p_hat_sys[systemname] = [None] * self.n_unfolds

            mask_osc = self.mask_osc.get(systemname)
            if mask_osc is not None:
                z_hat_osc[modelname] = torch.where(
                    mask_osc.bool(),
                    z_osc_init[systemname],
                    torch.zeros_like(z_osc_init[systemname], dtype=dt, device=dv),
                )
                p_hat_osc[systemname] = torch.zeros_like(p_osc_true[systemname], dtype=dt, device=dv)
                to_pred[modelname]['osc'] = True
            else:
                to_pred[modelname]['osc'] = False
                z_hat_osc[modelname] = [None] * self.n_unfolds
                p_hat_osc[systemname] = [None] * self.n_unfolds

            y_hat[modelname] = torch.zeros_like(y[modelname], dtype=dt, device=dv)

        return z_hat_sys, z_hat_osc, p_hat_sys, p_hat_osc, y_hat, to_pred

    def _prepare_input(self, y_input: torch.Tensor, modelname: str) -> torch.Tensor:
        if y_input.ndim == 2:
            y_input = y_input.unsqueeze(1).repeat(1, 2, 1)
        return apply_mask(y_input, channel_mask(self.wn_mask, modelname))

    def _predict_system_head(
        self,
        fc_out: torch.Tensor,
        systemname: str,
        p_sys_true: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_sys_pred = self.sys_output_heads[systemname](fc_out).reshape(fc_out.shape[0], self.n_layers, -1)
        p_sys_pred, _ = self._activate_to_p(z_sys=z_sys_pred, z_osc=None, systemname=systemname)
        mask_sys = self.mask_sys.get(systemname)
        if mask_sys is not None and p_sys_pred is not None:
            p_sys_out = torch.where(mask_sys.bool(), p_sys_pred, p_sys_true[systemname])
        else:
            p_sys_out = p_sys_pred if p_sys_pred is not None else z_sys_pred
        return z_sys_pred, p_sys_out

    def _predict_oscillator_head(
        self,
        fc_out: torch.Tensor,
        systemname: str,
        z_osc_init: Dict[str, torch.Tensor],
        p_osc_true: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_osc_pred = self.osc_output_heads[systemname](fc_out)
        if systemname in z_osc_init:
            z_osc_pred = z_osc_pred.reshape(z_osc_pred.shape[0], *z_osc_init[systemname].shape[1:])

        _, p_osc_pred = self._activate_to_p(z_sys=None, z_osc=z_osc_pred, systemname=systemname)
        mask_osc = self.mask_osc.get(systemname)
        if mask_osc is not None and p_osc_pred is not None:
            p_osc_out = torch.where(mask_osc.bool(), p_osc_pred, p_osc_true[systemname])
        else:
            p_osc_out = p_osc_pred if p_osc_pred is not None else z_osc_pred
        return z_osc_pred, p_osc_out

    def forward(
        self,
        wn: Dict[str, torch.Tensor],
        y: Dict[str, torch.Tensor],
        x_sys: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        x_osc: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        z_sys_init, p_sys_true = x_sys
        z_osc_init, p_osc_true = x_osc

        z_hat_sys, z_hat_osc, p_hat_sys, p_hat_osc, y_hat, to_pred = self._init_forward_storage(
            z_sys_init, p_sys_true, z_osc_init, p_osc_true, y,
        )

        for modelname in self.active_models:
            systemname = self._resolve_system_name(modelname)
            y_input = self._prepare_input(y[modelname], modelname)

            features = self.cnn_per_system[systemname](y_input)
            fc_out = self.fc_per_system[systemname](features.flatten(1))

            if systemname in self.sys_output_heads and to_pred[modelname]['sys']:
                z_hat_sys[modelname], p_hat_sys[systemname] = self._predict_system_head(
                    fc_out, systemname, p_sys_true,
                )

            if systemname in self.osc_output_heads and to_pred[modelname]['osc']:
                z_hat_osc[modelname], p_hat_osc[systemname] = self._predict_oscillator_head(
                    fc_out, systemname, z_osc_init, p_osc_true,
                )

            y_hat[modelname] = y_input[:, 0, :]

        return {
            'y': {k: v[None, ...] for k, v in y_hat.items()},
            'z_sys': z_hat_sys,
            'z_osc': z_hat_osc,
            'p_sys': {k: v[None, ...] for k, v in p_hat_sys.items()},
            'p_osc': {k: v[None, ...] for k, v in p_hat_osc.items() if not (isinstance(v, list) and v == [None])},
        }
