from typing import List

import torch
import torch.nn as nn


class Activation(nn.Module):
    def __init__(self, x_min: torch.Tensor = -1, x_max: torch.Tensor = 1, factor: float = 8):
        super().__init__()
        self.offset = 2
        self.mean = ((x_min + x_max) / 2) - self.offset
        self.slope = (x_max - x_min) / factor
        self.relu = nn.ReLU()

    def __repr__(self) -> str:
        return f"Activation(mean={self.mean},slope={self.slope})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.mean + self.slope * x + self.offset)


class ActivationOScore(nn.Module):
    def __init__(self, slope: float = 1.0):
        super().__init__()
        self.slope = slope

    def __repr__(self) -> str:
        return f"ActivationOScore(slope={self.slope})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.slope


class ActivationW0(nn.Module):
    def __init__(
        self,
        wn: torch.Tensor,
        regions_width: List[int],
        idx_scale: int = 0,
        dt: torch.dtype = torch.float32,
        dv: torch.device = torch.device('cpu'),
    ):
        super().__init__()
        self.tanh = nn.Tanh()

        wn_range = wn.max() - wn.min()
        n_regions = [int(torch.ceil(wn_range / rw)) for rw in regions_width]
        region_w = regions_width[idx_scale]

        offsets = (
            torch.linspace(wn.min(), wn.max() - region_w, n_regions[idx_scale], dtype=dt, device=dv)
            + 0.5 * region_w
        )
        slopes = torch.tensor([region_w / 2], dtype=dt, device=dv)

        self.offsets = offsets[None, None, :]
        self.slopes = slopes[None, None, :]

    def __repr__(self) -> str:
        return f"ActivationW0(slope={float(self.slopes)})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.offsets + self.slopes * self.tanh(x)


class ActivationEinf(nn.Module):
    def __init__(self, slope: float = 5):
        super().__init__()
        self.slope = slope
        self.softplus = nn.Softplus(beta=1)

    def __repr__(self) -> str:
        return f"ActivationEinf(slope={self.slope})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softplus(x) * self.slope


class ActivationD(nn.Module):
    def __init__(self, slope: float = 1e-4):
        super().__init__()
        self.slope = slope
        self.exp = nn.Softplus(beta=1)

    def __repr__(self) -> str:
        return f"ActivationD(slope={self.slope})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.slope * self.exp(x)


class _ScaledReLUActivation(nn.Module):
    def __init__(self, slope: float):
        super().__init__()
        self.slope = slope
        self.relu = nn.ReLU()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(slope={self.slope})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x * self.slope)


class ActivationdG(_ScaledReLUActivation):
    def __init__(self, slope: float = 50):
        super().__init__(slope=slope)


class ActivationdWp(_ScaledReLUActivation):
    def __init__(self, slope: float = 75):
        super().__init__(slope=slope)


class ActivationW0B(nn.Module):
    def __init__(
        self,
        w0_max: torch.Tensor,
        dt: torch.dtype = torch.float32,
        dv: torch.device = torch.device('cpu'),
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.relu = nn.ReLU()
        self.w0_max = w0_max.to(dtype=dt, device=dv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x) * 25

    def __repr__(self) -> str:
        return f"ActivationW0B(w0_max={self.w0_max})"


class ActivationW0A(nn.Module):
    def __init__(
        self,
        w0_min: torch.Tensor,
        dt: torch.dtype = torch.float32,
        dv: torch.device = torch.device('cpu'),
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.relu = nn.ReLU()
        self.w0_min = w0_min.to(dtype=dt, device=dv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w0_min / 4 * self.relu(x)

    def __repr__(self) -> str:
        return f"ActivationW0A(w0_min={self.w0_min})"
