from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from pidu.model.networks.param_activations import (
    Activation,
    ActivationD,
    ActivationEinf,
    ActivationOScore,
    ActivationW0,
    ActivationW0A,
    ActivationW0B,
    ActivationdG,
    ActivationdWp,
)


def _activation_from_bounds(bounds: Sequence[Any], factor: float) -> Activation:
    return Activation(bounds[0], bounds[1], factor=factor)


class ParameterActivations(nn.Module):
    def __init__(
        self,
        n_layers: int,
        wn: Optional[torch.Tensor],
        region_width: Optional[List[int]],
        p_gen_params: Optional[Dict[str, Any]],
        dt: torch.dtype,
        dv: torch.device,
        build_system: bool = True,
        build_oscillator: bool = True,
        factor: float = 4,
    ):
        super().__init__()
        self.dt = dt
        self.dv = dv

        self.sigmoid: nn.Module | None = None
        self.act_os: nn.Module | None = None
        self.act_e_inf: nn.ModuleList | None = None
        self.act_d: nn.ModuleList | None = None
        self.act_wp_d: nn.ModuleList | None = None
        self.act_g_d: nn.ModuleList | None = None
        self.act_w0b: nn.ModuleList | None = None
        self.act_wpb: nn.ModuleList | None = None
        self.act_gb: nn.ModuleList | None = None
        self.act_w0a: nn.ModuleList | None = None
        self.act_wpa: nn.ModuleList | None = None
        self.act_ga: nn.ModuleList | None = None
        self.act_w0: nn.ModuleList | None = None
        self.act_wp: nn.ModuleList | None = None
        self.act_g: nn.ModuleList | None = None

        if build_system:
            self._build_system(n_layers, wn, p_gen_params, factor)
        if build_oscillator:
            self._build_oscillator(n_layers, wn, region_width, p_gen_params, factor)

    def _build_system(
        self,
        n_layers: int,
        wn: Optional[torch.Tensor],
        p_gen_params: Optional[Dict[str, Any]],
        factor: float,
    ) -> None:
        dt, dv = self.dt, self.dv
        self.sigmoid = nn.Sigmoid()
        self.act_os = ActivationOScore()

        has_boundary_freq = wn is not None
        has_boundary_osc = (
            bool(p_gen_params)
            and 'oscs_start' in p_gen_params
            and 'oscs_end' in p_gen_params
        )

        act_e_inf, act_d, act_wp_d, act_g_d = [], [], [], []
        act_w0b, act_wpb, act_gb = [], [], []
        act_w0a, act_wpa, act_ga = [], [], []

        for i_layer in range(n_layers):
            act_e_inf.append(ActivationEinf())
            act_d.append(ActivationD())
            act_wp_d.append(ActivationdG())
            act_g_d.append(ActivationdWp())

            if has_boundary_freq:
                act_w0b.append(ActivationW0B(wn[0], dt, dv))
                act_w0a.append(ActivationW0A(wn[-1], dt, dv))

            if has_boundary_osc:
                act_wpb.append(_activation_from_bounds(p_gen_params['oscs_start'][1][i_layer], factor))
                act_gb.append(_activation_from_bounds(p_gen_params['oscs_start'][2][i_layer], factor))
                act_wpa.append(_activation_from_bounds(p_gen_params['oscs_end'][1][i_layer], factor))
                act_ga.append(_activation_from_bounds(p_gen_params['oscs_end'][2][i_layer], factor))

        self.act_e_inf = nn.ModuleList(act_e_inf)
        self.act_d = nn.ModuleList(act_d)
        self.act_wp_d = nn.ModuleList(act_wp_d)
        self.act_g_d = nn.ModuleList(act_g_d)
        self.act_w0b = nn.ModuleList(act_w0b) if act_w0b else None
        self.act_w0a = nn.ModuleList(act_w0a) if act_w0a else None
        self.act_wpb = nn.ModuleList(act_wpb) if act_wpb else None
        self.act_gb = nn.ModuleList(act_gb) if act_gb else None
        self.act_wpa = nn.ModuleList(act_wpa) if act_wpa else None
        self.act_ga = nn.ModuleList(act_ga) if act_ga else None

    def _build_oscillator(
        self,
        n_layers: int,
        wn: Optional[torch.Tensor],
        region_width: Optional[List[int]],
        p_gen_params: Optional[Dict[str, Any]],
        factor: float,
    ) -> None:
        dt, dv = self.dt, self.dv
        has_ranges = bool(p_gen_params) and 'wp' in p_gen_params and 'g' in p_gen_params

        act_w0, act_wp, act_g = [], [], []
        if has_ranges and wn is not None:
            n_scales = len(region_width)
            for i_layer in range(n_layers):
                ranges_wp = p_gen_params['wp'][i_layer]
                ranges_g = p_gen_params['g'][i_layer]
                wp_min, wp_max = min(r[0] for r in ranges_wp), max(r[1] for r in ranges_wp)
                g_min, g_max = min(r[0] for r in ranges_g), max(r[1] for r in ranges_g)

                act_w0.append(nn.ModuleList([ActivationW0(wn, region_width, i, dt, dv) for i in range(n_scales)]))
                act_wp.append(nn.ModuleList([Activation(wp_min, wp_max, factor=factor) for _ in range(n_scales)]))
                act_g.append(nn.ModuleList([Activation(g_min, g_max, factor=2) for _ in range(n_scales)]))

        self.act_w0 = nn.ModuleList(act_w0)
        self.act_wp = nn.ModuleList(act_wp)
        self.act_g = nn.ModuleList(act_g)

    @staticmethod
    def _apply_optional(
        act_list: Optional[nn.ModuleList],
        i_layer: int,
        value: torch.Tensor,
    ) -> torch.Tensor:
        return act_list[i_layer](value) if act_list else value

    def to_system_params(self, z_sys: torch.Tensor) -> torch.Tensor:
        n_layers = z_sys.shape[1]
        p_sys = torch.zeros_like(z_sys, dtype=self.dt, device=self.dv)

        for i_layer in range(n_layers):
            z_layer = z_sys[:, i_layer, :]
            p_sys[:, i_layer, :] = torch.stack([
                z_layer[:, 0],
                self.act_d[i_layer](z_layer[:, 1]),
                self.act_e_inf[i_layer](z_layer[:, 2]),
                self.act_wp_d[i_layer](z_layer[:, 3]),
                self.act_g_d[i_layer](z_layer[:, 4]),
                self._apply_optional(self.act_w0b, i_layer, z_layer[:, 5]),
                self._apply_optional(self.act_wpb, i_layer, z_layer[:, 6]),
                self._apply_optional(self.act_gb, i_layer, z_layer[:, 7]),
                self._apply_optional(self.act_w0a, i_layer, z_layer[:, 8]),
                self._apply_optional(self.act_wpa, i_layer, z_layer[:, 9]),
                self._apply_optional(self.act_ga, i_layer, z_layer[:, 10]),
            ], dim=-1)

        return p_sys
