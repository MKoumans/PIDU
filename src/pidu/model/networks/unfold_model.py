from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from pidu.model.networks.activations import ParameterActivations
from pidu.model.networks.heads import HeadCnnModel, HeadSSDModel


class BaseModel(nn.Module):
    def __init__(
        self,
        systemname: str,
        unfold: int,
        system_info: Dict[str, int | torch.Tensor],
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device('cpu'),
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.dt = dtype
        self.dv = device
        self.name = systemname
        self.modeltype = system_info['model']
        self.unfold = unfold
        self.system_info = system_info
        self.conf_threshold = system_info.get('conf_threshold', 0.75)
        self.p_init = system_info.get('p_init', None)

        self.pred_sys = system_info.get('pred_sys', False)
        self.pred_osc = system_info.get('pred_osc', False)
        self.n_layers = system_info.get('n_layers', 1)

        self.backbone: nn.Module | None = None
        self.detection_head: nn.Module
        self.param_activations: ParameterActivations | None = None
        self.use_diff_y = True

    def __str__(self) -> str:
        n_trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"{self.modeltype}({self.name}-{self.unfold}-{n_trainable_params})"

    def init_act_fns(
        self,
        p_gen_params: Dict[str, Any],
        dt: torch.dtype = None,
        dv: torch.device = None,
        **kwargs,
    ) -> None:
        self.param_activations = ParameterActivations(
            n_layers=p_gen_params.get('n_layers'),
            wn=self.system_info.get('wn'),
            region_width=self.system_info.get('region_width'),
            p_gen_params=p_gen_params,
            dt=dt,
            dv=dv,
            build_system=self.pred_sys,
            build_oscillator=self.pred_osc,
            factor=4,
        )

    def _create_head_info(
        self,
        model_info: Dict[str, Any],
        system_info: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        shape_info = {
            'in_features': 3,
            'n_sys_pars': model_info['n_system_parameters'],
            'n_layers': system_info['n_layers'],
            'x_len': model_info['x_len'],
            'mask_osc': model_info['mask_x_osc'],
            'region_width': system_info.get('region_width'),
            'anchor_width': system_info.get('anchors'),
            'x_range': system_info['wn_ran'],
        }
        sys_info = {'dtype': self.dt, 'device': self.dv}
        return shape_info, sys_info

    def _activate_oscillator_params(self, z_osc: torch.Tensor) -> torch.Tensor:
        pa = self.param_activations
        n_regions_per_scale = self.system_info['n_regions_per_scale']
        n_layers = z_osc.shape[1]
        p_update = torch.zeros_like(z_osc, dtype=self.dt, device=self.dv)

        for idx_layer in range(n_layers):
            for idx_scale, n_regions in enumerate(n_regions_per_scale):
                z_slice = z_osc[..., idx_scale, :n_regions, :]
                p_update[..., idx_scale, :n_regions, 0] = pa.sigmoid(pa.act_os(z_slice[..., 0]))
                p_update[..., idx_scale, :n_regions, 1] = pa.act_w0[idx_layer][idx_scale](z_slice[..., 1])
                p_update[..., idx_scale, :n_regions, 2] = pa.act_wp[idx_layer][idx_scale](z_slice[..., 2])
                p_update[..., idx_scale, :n_regions, 3] = pa.act_g[idx_layer][idx_scale](z_slice[..., 3])

        return p_update

    def activate_to_p(
        self,
        z_sys: torch.Tensor | None = None,
        z_osc: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        pa = self.param_activations
        p_sys = pa.to_system_params(z_sys) if (z_sys is not None and self.pred_sys) else None
        p_osc = self._activate_oscillator_params(z_osc) if (z_osc is not None and self.pred_osc) else None
        return p_sys, p_osc

    def forward(
        self,
        y: torch.Tensor,
        z_hat_sys: torch.Tensor | None = None,
        z_hat_osc: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor | None]:
        to_return: Dict[str, torch.Tensor | None] = {'sys': None, 'osc': None}

        if self.use_diff_y:
            y_diff = (y[:, 0] - y[:, 1])[:, None, :]
            y = torch.concat((y, y_diff), dim=1)

        feature_map = self.backbone(y) if self.backbone else y
        z_update = self.detection_head(feature_map, z_sys=z_hat_sys, z_osc=z_hat_osc)

        if 'sys' in z_update:
            to_return['sys'] = z_hat_sys + z_update['sys']
        if 'osc' in z_update:
            to_return['osc'] = z_hat_osc + z_update['osc']

        return to_return

    def assert_device(self, device: torch.device) -> None:
        expected_device = torch.device(device)
        expected_idx = expected_device.index or 0
        for param in self.parameters():
            param_device = param.device
            same_type = param_device.type == expected_device.type
            same_cuda_idx = param_device.type != 'cuda' or (param_device.index or 0) == expected_idx
            if not (same_type and same_cuda_idx):
                raise ValueError(
                    f"Model parameter on device {param_device}, expected {expected_device}\n"
                    f"Model: {self}, Param: {param}"
                )


class CNNModel(BaseModel):
    def __init__(
        self,
        systemname: str,
        unfold: int,
        system_info: Dict[str, int | torch.Tensor],
        model_info: Dict[str, int | torch.Tensor],
        *args,
        **kwargs,
    ):
        super().__init__(systemname, unfold, system_info, *args, **kwargs)
        shape_info, sys_info = self._create_head_info(model_info, system_info)
        self.detection_head = HeadCnnModel(shape_info, sys_info)


class SSDModel(BaseModel):
    def __init__(
        self,
        systemname: str,
        unfold: int,
        system_info: Dict[str, int | torch.Tensor],
        model_info: Dict[str, int | torch.Tensor],
        msd: Any = None,
        *args,
        **kwargs,
    ):
        super().__init__(systemname, unfold, system_info, *args, **kwargs)
        self.msd = msd
        shape_info, sys_info = self._create_head_info(model_info, system_info)
        osc_mask = next(v for k, v in shape_info['mask_osc'].items() if self.name.startswith(k))
        shape_info['osc_shape'] = osc_mask.shape
        self.detection_head = HeadSSDModel(shape_info, sys_info)
