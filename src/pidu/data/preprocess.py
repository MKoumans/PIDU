from math import inf
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from pidu.config import usecase

Ranges = Dict[str, Tuple[float, float]]

WN_RANGES_BY_USECASE: Dict[int, Ranges] = {
    1: {'system1': (-inf, inf)},
    2: {'system1': (30.0, inf), 'system2': (2.5, 65.0)},
    3: {'system1': (30.0, inf), 'system2': (2.5, 65.0)},
}
WN_RANGES: Ranges = WN_RANGES_BY_USECASE[usecase]


def system_of(channel: str, ranges: Optional[Ranges] = None) -> str:
    for system in (WN_RANGES if ranges is None else ranges):
        if channel == system or channel.startswith(f'{system}_'):
            return system
    raise KeyError(f'No wavenumber range defined for channel {channel!r}')


def wn_mask(wn: torch.Tensor, system: str, ranges: Optional[Ranges] = None) -> torch.Tensor:
    ranges = WN_RANGES if ranges is None else ranges
    low, high = ranges[system_of(system, ranges)]
    return torch.logical_and(low <= wn, wn <= high)


def system_masks(
    systems_info: Dict[str, Dict[str, Any]],
    enabled: bool = True,
) -> Dict[str, torch.Tensor]:
    masks = {}
    for system, info in systems_info.items():
        mask = wn_mask(info['wn'], system)
        masks[system] = (mask if enabled else torch.ones_like(mask))[None, None, :]
    return masks


def apply_mask(y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.bool(), y, torch.zeros_like(y))


def channel_mask(masks: Dict[str, Any], channel: str) -> Any:
    system = system_of(channel)
    if system not in masks:
        raise KeyError(f'No wavenumber mask for channel {channel!r} (system {system!r})')
    return masks[system]


def channel_order(system_names: Iterable[str], channels: Iterable[str]) -> List[str]:
    channels = list(channels)
    order = []
    for system in system_names:
        own = [c for c in channels if system_of(c) == system]
        order += sorted(own, key=lambda c: (c != system, c))
    missing = set(channels) - set(order)
    if missing:
        raise KeyError(f'Channels without a system in {list(system_names)}: {sorted(missing)}')
    return order


def select_noised(y: Dict[str, torch.Tensor], return_mode: str) -> Dict[str, torch.Tensor]:
    if return_mode == 'both':
        return {k: v[..., 1] for k, v in y.items()}
    return y
