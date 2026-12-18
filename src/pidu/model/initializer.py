from enum import Enum
import math
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from pidu.model.networks.framework import MultiModelFramework

_CONV_LAYERS = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_WEIGHT_LAYERS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)
_TRUNCATED_NORMAL_STD_CORRECTION = 0.87962566103423978

_ACTIVATION_GAINS = {
    'relu': 'relu',
    'lrelu': 'leaky_relu',
    'gelu': 'relu',
    'swish': 'relu',
    'tanh': 'tanh',
    'sigmoid': 'sigmoid',
    'selu': 'selu',
    'elu': 'elu',
    'linear': 'linear',
}

_CUSTOM_GAINS = {
    'gelu': 1.7,
    'swish': 1.8,
    'mish': 1.75,
}


class InitMode(Enum):
    KAIMING = "kaiming"
    XAVIER = "xavier"
    ORTHOGONAL = "orthogonal"
    LSUV = "lsuv"
    NORMAL = "normal"
    TRUNCATED_NORMAL = "truncated_normal"
    DELTA_ORTHOGONAL = "delta_orthogonal"
    SPARSE = "sparse"
    FIXUP = "fixup"
    SPECTRAL = "spectral"
    VARIANCE_SCALING = "variance_scaling"
    MIDAS = "midas"


class NetworkInitializer:
    def __init__(self, model: MultiModelFramework, verbose: bool = False):
        self.model = model
        self.verbose = verbose

    def initialize(
        self,
        mode: Union[str, InitMode],
        activation_bb: Optional[str] = None,
        activation_dh: Optional[str] = None,
        scale: float = 1.0,
        distribution: str = 'normal',
        layer_specific: bool = True,
        **kwargs,
    ) -> nn.Module:
        if isinstance(mode, str):
            try:
                mode = InitMode(mode.lower())
            except ValueError as err:
                raise ValueError(f"Unsupported initialization mode: {mode}") from err

        dispatch: Dict[InitMode, Callable[[], None]] = {
            InitMode.KAIMING: lambda: self._init_kaiming(activation_bb, distribution, **kwargs),
            InitMode.XAVIER: lambda: self._init_xavier(activation_bb, distribution),
            InitMode.ORTHOGONAL: lambda: self._init_orthogonal(scale),
            InitMode.LSUV: lambda: self._init_lsuv(**kwargs),
            InitMode.NORMAL: lambda: self._init_normal(scale),
            InitMode.TRUNCATED_NORMAL: lambda: self._init_truncated_normal(scale, **kwargs),
            InitMode.DELTA_ORTHOGONAL: lambda: self._init_delta_orthogonal(**kwargs),
            InitMode.SPARSE: lambda: self._init_sparse(**kwargs),
            InitMode.FIXUP: lambda: self._init_fixup(**kwargs),
            InitMode.SPECTRAL: lambda: self._init_spectral(**kwargs),
            InitMode.VARIANCE_SCALING: lambda: self._init_variance_scaling(**kwargs),
            InitMode.MIDAS: lambda: self._init_midas(activation_bb, **kwargs),
        }

        init_fn = dispatch.get(mode)
        if init_fn is None:
            raise ValueError(f"Unsupported initialization mode: {mode}")
        init_fn()

        self._init_biases_and_norms()
        return self.model

    def _weight_modules(self):
        return (m for m in self.model.modules() if isinstance(m, _WEIGHT_LAYERS))

    def _init_kaiming(
        self,
        activation: Optional[str],
        distribution: str,
        mode: str = 'fan_out',
        **kwargs,
    ) -> None:
        nonlinearity = _ACTIVATION_GAINS.get(activation, 'relu')
        init_fn = nn.init.kaiming_normal_ if distribution == 'normal' else nn.init.kaiming_uniform_
        for m in self._weight_modules():
            init_fn(m.weight, mode=mode, nonlinearity=nonlinearity)

    def _init_xavier(self, activation: Optional[str], distribution: str) -> None:
        gain = _CUSTOM_GAINS.get(
            activation,
            nn.init.calculate_gain(_ACTIVATION_GAINS.get(activation, 'linear')),
        )
        init_fn = nn.init.xavier_normal_ if distribution == 'normal' else nn.init.xavier_uniform_
        for m in self._weight_modules():
            init_fn(m.weight, gain=gain)

    def _init_orthogonal(self, scale: float) -> None:
        for m in self._weight_modules():
            nn.init.orthogonal_(m.weight, gain=scale)

    def _forward_with_sample(self, sample):
        if isinstance(sample, dict):
            return self.model(**sample)
        if isinstance(sample, (tuple, list)):
            return self.model(*sample)
        return self.model(sample)

    def _resolve_lsuv_sample_input(self, batch_size: int, kwargs: dict):
        sample_input = kwargs.get('sample_input')
        if sample_input is not None:
            return sample_input

        input_shape = kwargs.get('input_shape') or getattr(self.model, 'input_shape', None)
        if input_shape is None:
            raise ValueError("Input shape must be provided for LSUV initialization")

        first_param = next(self.model.parameters())
        return torch.randn(batch_size, *input_shape, dtype=first_param.dtype, device=first_param.device)

    def _init_lsuv(
        self,
        tol: float = 0.1,
        max_iter: int = 20,
        batch_size: int = 8,
        **kwargs,
    ) -> None:
        self._init_orthogonal(1.0)
        sample_input = self._resolve_lsuv_sample_input(batch_size, kwargs)

        layers: list[tuple[str, nn.Module]] = []
        hooks = []
        layer_outputs: Dict[nn.Module, torch.Tensor] = {}

        def hook_fn(module, _input, output):
            if isinstance(output, torch.Tensor):
                layer_outputs[module] = output

        for name, module in self.model.named_modules():
            if isinstance(module, _WEIGHT_LAYERS):
                hooks.append(module.register_forward_hook(hook_fn))
                layers.append((name, module))

        try:
            with torch.no_grad():
                self._forward_with_sample(sample_input)

            for layer in (m for _, m in layers if m in layer_outputs):
                for _ in range(max_iter):
                    with torch.no_grad():
                        self._forward_with_sample(sample_input)
                        output = layer_outputs[layer]
                        var = torch.var(output.view(output.size(0), -1), dim=1).mean().item()
                        if abs(var - 1.0) < tol:
                            break
                        layer.weight.data /= math.sqrt(var)
        finally:
            for hook in hooks:
                hook.remove()

    def _init_normal(self, scale: float) -> None:
        for m in self._weight_modules():
            nn.init.normal_(m.weight, mean=0.0, std=scale)

    @staticmethod
    def _fill_truncated_normal_(
        tensor: torch.Tensor,
        mean: float = 0.0,
        std: float = 1.0,
        a: float = -2.0,
        b: float = 2.0,
    ) -> torch.Tensor:
        tmp = tensor.new_empty(tensor.shape + (4,)).normal_()
        valid = (tmp < b) & (tmp > a)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)
        return tensor

    def _init_truncated_normal(
        self,
        scale: float,
        mean: float = 0.0,
        std: float = 1.0,
        a: float = -2.0,
        b: float = 2.0,
        **kwargs,
    ) -> None:
        for m in self._weight_modules():
            self._fill_truncated_normal_(m.weight, mean=mean, std=std * scale, a=a, b=b)

    def _init_delta_orthogonal(self, gain: float = 1.0, **kwargs) -> None:
        for m in self._weight_modules():
            if isinstance(m, _CONV_LAYERS):
                nn.init.zeros_(m.weight)
                mid_indices = tuple(k // 2 for k in m.kernel_size)
                orthogonal_tensor = torch.randn(m.out_channels, m.in_channels)
                nn.init.orthogonal_(orthogonal_tensor, gain=gain)
                m.weight.data[(slice(None), slice(None), *mid_indices)] = orthogonal_tensor
            else:
                nn.init.orthogonal_(m.weight, gain=gain)

    def _init_sparse(self, sparsity: float = 0.1, std: float = 0.01, **kwargs) -> None:
        for m in self._weight_modules():
            mask = torch.zeros_like(m.weight).bernoulli_(p=sparsity)
            m.weight.data = mask * torch.randn_like(m.weight) * std

    def _init_fixup(self, depth: Optional[int] = None, **kwargs) -> None:
        depth = depth or self._estimate_network_depth() or 12
        layer_scale = depth ** (-0.5)

        for m in self.model.modules():
            conv_layers = [
                mod
                for mod_name, mod in m.named_modules()
                if isinstance(mod, _CONV_LAYERS) and 'conv' in mod_name.lower()
            ]
            if len(conv_layers) <= 1:
                continue

            last_idx = len(conv_layers) - 1
            for i, layer in enumerate(conv_layers):
                if i == 0:
                    nn.init.normal_(layer.weight, mean=0, std=1.0)
                elif i == last_idx:
                    nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                else:
                    nn.init.normal_(layer.weight, mean=0, std=layer_scale)

    def _estimate_network_depth(self) -> Optional[int]:
        depth = sum(1 for _ in self._weight_modules())
        return depth if depth > 0 else None

    def _init_spectral(self, n_power_iterations: int = 1, eps: float = 1e-12, **kwargs) -> None:
        for m in self._weight_modules():
            nn.utils.spectral_norm(m, name='weight', n_power_iterations=n_power_iterations, eps=eps, dim=0)

    def _init_variance_scaling(
        self,
        scale: float = 1.0,
        mode: str = 'fan_in',
        distribution: str = 'truncated_normal',
        **kwargs,
    ) -> None:
        for m in self._weight_modules():
            fan_in, fan_out = self.compute_fans(m)
            fan = {'fan_in': float(fan_in), 'fan_out': float(fan_out)}.get(mode, (fan_in + fan_out) / 2.0)
            scale_factor = scale / max(1.0, fan)

            if distribution == 'truncated_normal':
                std = math.sqrt(scale_factor) / _TRUNCATED_NORMAL_STD_CORRECTION
                self._fill_truncated_normal_(m.weight, mean=0.0, std=std, a=-2.0, b=2.0)
            elif distribution == 'normal':
                nn.init.normal_(m.weight, mean=0.0, std=math.sqrt(scale_factor))
            else:
                limit = math.sqrt(3.0 * scale_factor)
                nn.init.uniform_(m.weight, -limit, limit)

    def _init_midas(self, activation: Optional[str], scale: float = 1.0, **kwargs) -> None:
        self._init_xavier(activation, 'normal')
        depth = self._estimate_network_depth() or 10
        depth_scale = 1.0 / math.sqrt(depth)

        for m in self._weight_modules():
            fan_in, fan_out = self.compute_fans(m)
            final_scale = scale * depth_scale * math.sqrt(2.0 / (fan_in + fan_out))
            nn.init.normal_(m.weight, mean=0.0, std=final_scale)

    def _init_biases_and_norms(self) -> None:
        for m in self.model.modules():
            if isinstance(m, _WEIGHT_LAYERS):
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def compute_fans(layer: nn.Module) -> Tuple[int, int]:
        if isinstance(layer, nn.Linear):
            return layer.in_features, layer.out_features
        if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
            receptive_field_size = np.prod(layer.kernel_size)
            return (
                layer.in_channels * receptive_field_size,
                layer.out_channels * receptive_field_size,
            )
        return 0, 0
