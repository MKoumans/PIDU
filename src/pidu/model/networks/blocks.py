import torch
import torch.nn as nn

_ACTIVATIONS = {
    'relu': nn.ReLU,
    'leakyrelu': nn.LeakyReLU,
    'tanh': nn.Tanh,
    'tanhshrink': nn.Tanhshrink,
    'sigmoid': nn.Sigmoid,
    'swish': nn.SiLU,
    'mish': nn.Mish,
}


def act_str_to_fn(act_str: str, **kwargs) -> nn.Module:
    if act_str == 'stanh':
        return ScalableTanh(**kwargs)
    act_cls = _ACTIVATIONS.get(act_str)
    if act_cls is None:
        raise ValueError(f'Activation function {act_str} not supported.')
    return act_cls()


class ScalableTanh(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32, device: torch.device = 'cpu'):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(0.5, dtype=dtype, device=device))
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (1 + self.beta * x) * self.tanh(x)


class ScalableTanhOutput(nn.Module):
    def __init__(self, out_size: int, dtype: torch.dtype = torch.float32, device: torch.device = 'cpu'):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(out_size, dtype=dtype, device=device))
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (1 + self.beta * x) * self.tanh(x)
