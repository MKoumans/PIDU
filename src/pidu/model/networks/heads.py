from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from torch.nn.functional import pad

from pidu.model.networks.blocks import ScalableTanhOutput, act_str_to_fn


def _count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _forward_conv_stack(
    x: torch.Tensor,
    cnn_layers: nn.ModuleList,
    norm_layers: nn.ModuleList,
    act_layers: nn.ModuleList,
) -> torch.Tensor:
    for i, conv in enumerate(cnn_layers):
        x = conv(x)
        if i < len(norm_layers):
            x = norm_layers[i](x)
        x = act_layers[i](x)
    return x


def _forward_fc_tail(
    x_conv: torch.Tensor,
    z_in: torch.Tensor,
    flatten: nn.Module,
    fc_layers: nn.ModuleList,
    act_layers: nn.ModuleList,
    act_offset: int,
    n_layers: int,
) -> torch.Tensor:
    x = torch.concat([flatten(x_conv), z_in.flatten(1)], axis=1)
    x = act_layers[act_offset](fc_layers[0](x))
    x = act_layers[act_offset + 1](fc_layers[1](x))
    x = fc_layers[2](x)
    return x.reshape(x_conv.shape[0], n_layers, -1)


class HeadCnnModel(nn.Module):
    def __init__(self, shape_info: Dict[str, int], sys_info: Dict[str, int], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_features_in = shape_info['in_features']
        self.n_sys_pars = shape_info['n_sys_pars']
        self.n_layers = n_layers = shape_info['n_layers']
        self.dt = sys_info['dtype']
        self.dv = sys_info['device']

        strides = [4, 2, 2]
        kernels = [7, 7, 5]
        paddings = [3, 3, 2]
        sys_dim = self.n_sys_pars * n_layers
        n_neurons_fc1 = shape_info['x_len'] // 2 ** (sum(strides) // 2) + sys_dim

        cnn_specs = [
            ('cnn1', self.n_features_in, self.n_features_in * 2, kernels[0], strides[0], paddings[0]),
            ('cnn2', self.n_features_in * 2, self.n_features_in * 4, kernels[1], strides[1], paddings[1]),
            ('cnn3', self.n_features_in * 4, self.n_features_in * 4, kernels[2], strides[2], paddings[2]),
        ]
        self.cnn = nn.ModuleDict({
            name: nn.Conv1d(
                in_channels=c_in,
                out_channels=c_out,
                kernel_size=k,
                stride=s,
                padding=p,
                bias=False,
                padding_mode='replicate',
                dtype=self.dt,
                device=self.dv,
            )
            for name, c_in, c_out, k, s, p in cnn_specs
        })

        self.fc = nn.ModuleDict({
            'fc1': nn.Linear(n_neurons_fc1, sys_dim, dtype=self.dt, device=self.dv),
            'fc2': nn.Linear(sys_dim, sys_dim, dtype=self.dt, device=self.dv),
            'fc3': nn.Linear(sys_dim, sys_dim, dtype=self.dt, device=self.dv),
        })

        self.norm = nn.ModuleDict({
            'instance1': nn.InstanceNorm1d(self.n_features_in * 2, dtype=self.dt, device=self.dv),
            'instance2': nn.InstanceNorm1d(self.n_features_in * 4, dtype=self.dt, device=self.dv),
        })

        self.dropout = nn.Dropout(0.1)

        self.act = nn.ModuleDict({
            'act1': act_str_to_fn('tanh'),
            'act2': act_str_to_fn('tanh'),
            'act3': act_str_to_fn('tanh'),
            'fc_act1': ScalableTanhOutput(sys_dim, self.dt, self.dv),
            'fc_act2': ScalableTanhOutput(sys_dim, self.dt, self.dv),
        })

        self.flatten = nn.Conv1d(
            in_channels=self.n_features_in * 4,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            dtype=self.dt,
            device=self.dv,
        )

        self.n_params = _count_trainable_params(self)

    def forward(
        self,
        x_in: torch.Tensor,
        z_sys: torch.Tensor | None,
        z_osc: torch.Tensor | None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        x_l1 = self.act['act1'](self.norm['instance1'](self.cnn['cnn1'](x_in)))
        x_l2 = self.act['act2'](self.norm['instance2'](self.cnn['cnn2'](x_l1)))
        x_l3 = self.act['act3'](self.cnn['cnn3'](x_l2))

        x_flat = self.flatten(x_l3).flatten(1)
        x_fc_in = torch.concat((x_flat, z_sys.flatten(1)), axis=1)
        x_fc1 = self.dropout(self.act['fc_act1'](self.fc['fc1'](x_fc_in)))
        x_fc2 = self.dropout(self.act['fc_act2'](self.fc['fc2'](x_fc1)))
        x_out = self.fc['fc3'](x_fc2)

        return {'sys': x_out[:, None, :]}


class HeadSSDModel(nn.Module):
    def __init__(self, shape_info: Dict[str, int], sys_info: Dict[str, int], *args, **kwargs):
        super().__init__(*args, **kwargs)
        len_x = shape_info['x_len']
        x_range = shape_info['x_range']
        factor = (x_range[1] - x_range[0]) / x_range[2]

        self.models = nn.ModuleDict()
        self.n_params_scales: Dict[str, int] = {}
        self.strides = []
        self.kernel_sizes = []
        self.n_regions = []

        for i_scale, region_width in enumerate(shape_info['region_width']):
            stride = int(region_width / factor)
            kernel_size = int(shape_info['anchor_width'][i_scale] / factor)
            n_regions = len_x // stride

            scale_shape = {
                **shape_info,
                'stride': stride,
                'kernel_size': kernel_size,
                'n_regions': n_regions,
            }
            scale_key = f"scale_{i_scale}"
            scale_model = HeadSSDScaleSmall(i_scale, scale_shape, sys_info)
            self.models[scale_key] = scale_model
            self.n_params_scales[scale_key] = _count_trainable_params(scale_model)
            self.strides.append(stride)
            self.kernel_sizes.append(kernel_size)
            self.n_regions.append(n_regions)

        self.n_params = sum(self.n_params_scales.values())

    def forward(
        self,
        x_in: torch.Tensor,
        z_sys: torch.Tensor,
        z_osc: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x_sys_out = torch.zeros_like(z_sys)
        x_osc_out = torch.zeros_like(z_osc)

        for i_scale, model in enumerate(self.models.values()):
            x_oscs, x_sys = model(x_in, z_sys, z_osc[:, :, i_scale, :model.n_regions])
            x_sys_out += x_sys
            x_osc_out[:, :, i_scale, :model.n_regions] = x_oscs

        return {'osc': x_osc_out, 'sys': x_sys_out}


class HeadSSDScaleSmall(nn.Module):
    def __init__(self, i_scale: int, shape_info: Dict[str, int], sys_info: Dict[str, int], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.i_scale = i_scale
        self.n_features_in = shape_info['in_features']
        self.x_len = shape_info['x_len']
        self.n_sys_pars = shape_info['n_sys_pars']
        self.n_layers = shape_info['n_layers']
        self.n_regions = shape_info['n_regions']
        self.dt = sys_info['dtype']
        self.dv = sys_info['device']
        self.kernel_size = shape_info['kernel_size']
        self.stride = shape_info['stride']
        self.tanh = nn.Tanh()

        self.downsample = nn.Upsample(size=64, mode='linear', align_corners=True)
        self.cell_network = HeadSSDScaleSmallCell(
            ((self.n_features_in, 64, self.n_layers), self.n_layers * 4),
            'stanh',
            dt=self.dt,
            dv=self.dv,
        )
        self.sys_network = HeadSSDScaleSmallSysNetwork(
            ((self.n_features_in, self.x_len, self.n_layers), self.n_layers * self.n_sys_pars),
            'stanh',
            dt=self.dt,
            dv=self.dv,
        )

    def _build_region_latent(
        self,
        z_sys: torch.Tensor,
        z_osc_scale: torch.Tensor,
        i_region: int,
    ) -> torch.Tensor:
        region_pos = self.tanh(torch.full((z_sys.size(0), 1), i_region, dtype=self.dt, device=self.dv))
        return torch.concat(
            [z_sys.flatten(1), z_osc_scale[..., i_region, :].flatten(1), region_pos],
            axis=1,
        )

    def forward(
        self,
        x_in: torch.Tensor,
        z_sys: torch.Tensor,
        z_osc_scale: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_half = (self.kernel_size - self.stride) // 2
        x_in_scale_padded = pad(x_in, (pad_half, pad_half), mode='constant')

        layer_info = {'n_layers': self.n_layers}
        output_osc = torch.zeros_like(z_osc_scale, dtype=self.dt, device=self.dv)
        output_sys = self.sys_network(x_in, z_sys, data_info=layer_info)

        for i_region in range(self.n_regions):
            left_boundary = i_region * self.stride
            right_boundary = left_boundary + self.kernel_size
            x_scale_region_ds = self.downsample(x_in_scale_padded[..., left_boundary:right_boundary])
            z_region = self._build_region_latent(z_sys, z_osc_scale, i_region)
            output_osc[..., i_region, :] = self.cell_network(x_scale_region_ds, z_region, data_info=layer_info)

        return output_osc, output_sys


class HeadSSDScaleSmallCell(nn.Module):
    def __init__(
        self,
        input_sizes: tuple[tuple[int, int, int], int],
        act_fun_str: str,
        dt: torch.dtype,
        dv: torch.device,
    ):
        super().__init__()
        self.dt = dt
        self.dv = dv
        (n_channels_in, x_len, n_layers), output_size = input_sizes

        self.cnn_layers = nn.ModuleList([
            nn.Conv1d(n_channels_in, 16, kernel_size=3, stride=2, padding=1, padding_mode='replicate', dtype=self.dt, device=self.dv),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
            nn.Conv1d(32, 4, kernel_size=7, stride=2, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
        ])

        self.norm_layers = nn.ModuleList([
            nn.InstanceNorm1d(16, dtype=self.dt, device=self.dv),
            nn.InstanceNorm1d(32, dtype=self.dt, device=self.dv),
            nn.InstanceNorm1d(4, dtype=self.dt, device=self.dv),
        ])

        fc_in_features = (x_len // 8) * 4 + 15 * n_layers + 1
        self.fc_layers = nn.ModuleList([
            nn.Linear(in_features=fc_in_features, out_features=64, dtype=self.dt, device=self.dv),
            nn.Linear(in_features=64, out_features=32, dtype=self.dt, device=self.dv),
            nn.Linear(in_features=32, out_features=output_size, dtype=self.dt, device=self.dv),
        ])

        self.act_layers = nn.ModuleList([
            act_str_to_fn(act_fun_str, device=self.dv, dtype=self.dt) for _ in range(5)
        ])

        self.flatten = nn.Flatten()

    def forward(
        self,
        x_in: torch.Tensor,
        z_in: torch.Tensor,
        data_info: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        n_layers = data_info.get('n_layers', 1) if data_info is not None else 1
        x_conv = _forward_conv_stack(x_in, self.cnn_layers, self.norm_layers, self.act_layers)
        return _forward_fc_tail(x_conv, z_in, self.flatten, self.fc_layers, self.act_layers, act_offset=3, n_layers=n_layers)


class HeadSSDScaleSmallSysNetwork(nn.Module):
    def __init__(
        self,
        input_sizes: tuple[tuple[int, int], int],
        act_fun_str: str,
        dt: torch.dtype,
        dv: torch.device,
    ):
        super().__init__()
        self.dt = dt
        self.dv = dv
        n_channels_in = input_sizes[0][0]
        x_len = input_sizes[0][1]
        output_size = input_sizes[1]

        self.cnn_layers = nn.ModuleList([
            nn.Conv1d(n_channels_in, 16, kernel_size=7, stride=4, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
            nn.Conv1d(16, 16, kernel_size=7, stride=4, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
            nn.Conv1d(16, 32, kernel_size=7, stride=4, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
            nn.Conv1d(32, 4, kernel_size=7, stride=4, padding=3, padding_mode='replicate', dtype=self.dt, device=self.dv),
        ])

        self.norm_layers = nn.ModuleList([
            nn.InstanceNorm1d(16, dtype=self.dt, device=self.dv),
            nn.InstanceNorm1d(16, dtype=self.dt, device=self.dv),
            nn.InstanceNorm1d(32, dtype=self.dt, device=self.dv),
        ])

        fc_in_features = x_len // 256 * 4 + output_size
        self.fc_layers = nn.ModuleList([
            nn.Linear(in_features=fc_in_features, out_features=64, dtype=self.dt, device=self.dv),
            nn.Linear(in_features=64, out_features=32, dtype=self.dt, device=self.dv),
            nn.Linear(in_features=32, out_features=output_size, dtype=self.dt, device=self.dv),
        ])

        self.act_layers = nn.ModuleList([
            act_str_to_fn(act_fun_str, device=self.dv, dtype=self.dt) for _ in range(6)
        ])

        self.flatten = nn.Flatten()

    def forward(
        self,
        x_in: torch.Tensor,
        z_in: torch.Tensor,
        data_info: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        n_layers = data_info.get('n_layers', 1) if data_info is not None else 1
        x_conv = _forward_conv_stack(x_in, self.cnn_layers, self.norm_layers, self.act_layers)
        return _forward_fc_tail(x_conv, z_in, self.flatten, self.fc_layers, self.act_layers, act_offset=4, n_layers=n_layers)
