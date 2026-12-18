from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn

from pidu.data.physics import NoTmm
from pidu.data.preprocess import apply_mask, channel_mask, system_masks
from pidu.data.utils import pt2np
from pidu.model.networks.common import select_dict_from_subset
from pidu.model.networks.unfold_model import BaseModel, CNNModel, SSDModel


def _count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _split_head_param_counts(detection_head: nn.Module | None) -> Tuple[int | None, int | None]:
    if detection_head is None:
        return None, None

    if hasattr(detection_head, 'sys_network') and hasattr(detection_head, 'cell_network'):
        return (
            _count_trainable_params(detection_head.sys_network),
            _count_trainable_params(detection_head.cell_network),
        )

    if not hasattr(detection_head, 'models'):
        return None, None

    total_sys_params = 0
    total_osc_params = 0
    has_split_scale = False
    for scale_model in detection_head.models.values():
        if hasattr(scale_model, 'sys_network') and hasattr(scale_model, 'cell_network'):
            has_split_scale = True
            total_sys_params += _count_trainable_params(scale_model.sys_network)
            total_osc_params += _count_trainable_params(scale_model.cell_network)

    if not has_split_scale:
        return None, None
    return total_sys_params, total_osc_params


class MultiModelFramework(nn.Module):
    def __init__(
        self,
        n_unfolds: int,
        system_info: Dict[str, Dict[str, Any]],
        model_info: Dict[str, Dict[str, Any]],
        *args,
        **kwargs,
    ):
        super().__init__()
        self.n_unfolds = n_unfolds
        self.dt = kwargs.get('dtype', torch.float32)
        self.dv = kwargs.get('device', torch.device('cpu'))
        self.verbose = kwargs.get('verbose', 0)

        self.p_gen = system_info.get('p_gen', None)
        self.systems_info = {k: v for k, v in system_info['systems'].items() if v is not None}
        self.model_info = model_info
        self.use_physics = model_info.get('physics', True)

        self.active_systems = list(self.systems_info.keys())
        self.active_models = model_info['active_models']

        self._init_systems(self.use_physics, system_info.get('dataset_info', None))
        self._init_models(model_info)
        self._init_masks(
            model_info.get('mask_x_sys', {}),
            model_info.get('mask_x_osc', {}),
            model_info.get('create_wn_mask', False),
        )

    def __str__(self) -> str:
        return f"MMF[{len(self.active_models)}]"

    def _print(self, string: str, indent: int = 0, level: int = 1) -> None:
        if self.verbose >= level:
            print(f"{' ' * indent}{string}")

    def _select_dict_from_subset(self, dict_: dict, model_name: str) -> Dict[str, Any]:
        return select_dict_from_subset(dict_, model_name)

    def _resolve_system_name(self, modelname: str) -> str:
        return next(k for k in self.active_systems if modelname.startswith(k))

    def _init_systems(self, use_physics: bool, dataset_info: Dict[str, Any]) -> None:
        self.dataset_info = dataset_info
        self.system_function = dataset_info['system_function']

        if not use_physics:
            for k, v in self.systems_info.items():
                self.system_function[k] = NoTmm(self.dt, self.dv, export_mode=v['return_mode'])

        n_outs = len(dataset_info['data_y_shape'])
        self.n_sys_params = nsp = dataset_info['n_system_parameters']
        self.n_osc_params = nop = 16
        self.n_layers = nl = dataset_info['n_layers']

        self.sys_W = nn.Linear(n_outs * nsp * nl, nsp * nl, bias=False, dtype=self.dt, device=self.dv)
        self.osc_W = nn.Linear(n_outs * nop * nl, nop * nl, bias=False, dtype=self.dt, device=self.dv)

    def _init_models(self, model_info: Dict[str, Dict[str, Any]]) -> None:
        dat_info = self.dataset_info
        n_samples, n_layers = dat_info['n_samples'], dat_info['n_layers']

        msd = {
            'n_scales': dat_info.get('n_scales', None),
            'n_regions_per_scale': dat_info.get('n_regions_per_scale', None),
            'n_regions_per_scale_max': dat_info.get('n_regions_per_scale_max', None),
            'n_attribs_label': dat_info.get('n_attribs_label', None),
        }
        msd['label_shapes'] = (
            n_samples,
            n_layers,
            msd['n_scales'],
            msd['n_regions_per_scale_max'],
            msd['n_attribs_label'],
        )

        models = nn.ModuleDict()
        for modelname in self.active_models:
            systeminfo = self._select_dict_from_subset(self.systems_info, modelname)
            model_type = systeminfo.get('model', None)

            model_info.update({
                'n_system_parameters': dat_info['n_system_parameters'],
                'x_len': self._select_dict_from_subset(dat_info['x_len'], modelname),
            })
            systeminfo.update({'n_layers': self.n_layers})

            models[modelname] = nn.ModuleList([
                self._create_model(model_type, modelname, i_unfold, systeminfo, model_info, msd=msd)
                for i_unfold in range(self.n_unfolds)
            ])

        self.system_models: nn.ModuleDict = models
        self.conf_threshold = model_info.get('conf_threshold', 0.75)

        for modelname in self.active_models:
            for model in self.system_models[modelname]:
                model.assert_device(self.dv)

    def _init_masks(
        self,
        mask_sys: Dict[str, torch.Tensor],
        mask_osc: Dict[str, torch.Tensor],
        create_wn_mask: bool = False,
    ) -> None:
        self.mask_sys = mask_sys
        self.mask_osc = mask_osc
        self.wn_mask = system_masks(self.systems_info, create_wn_mask)

    def _init_branch_storage(
        self,
        mask: torch.Tensor | None,
        z_init_dict: Dict[str, torch.Tensor],
        p_true_dict: Dict[str, torch.Tensor],
        systemname: str,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | list]:
        if mask is None:
            return None, [None] * self.n_unfolds

        z_init = z_init_dict[systemname]
        z_masked = torch.where(
            mask.bool(),
            z_init,
            torch.zeros_like(z_init, dtype=self.dt, device=self.dv),
        )
        p_storage = torch.zeros([self.n_unfolds, *p_true_dict[systemname].shape], dtype=self.dt, device=self.dv)
        return z_masked, p_storage

    def _init_forward(
        self,
        x_sys: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        x_osc: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        y: Dict[str, torch.Tensor],
    ):
        z_sys_init, p_sys_true = x_sys
        z_osc_init, p_osc_true = x_osc

        z_hat_sys, z_hat_osc = {}, {}
        p_hat_sys, p_hat_osc, y_hat = {}, {}, {}

        for modelname in self.active_models:
            systemname = self._resolve_system_name(modelname)

            z_sys_val, p_hat_sys[systemname] = self._init_branch_storage(
                self.mask_sys.get(systemname, None), z_sys_init, p_sys_true, systemname,
            )
            if z_sys_val is not None:
                z_hat_sys[modelname] = z_sys_val

            z_osc_val, p_hat_osc[systemname] = self._init_branch_storage(
                self.mask_osc.get(systemname, None), z_osc_init, p_osc_true, systemname,
            )
            if z_osc_val is not None:
                z_hat_osc[modelname] = z_osc_val

            y_hat[modelname] = torch.zeros([self.n_unfolds, *y[modelname].shape], dtype=self.dt, device=self.dv)

        return (z_hat_sys, z_hat_osc), (p_hat_sys, p_hat_osc, y_hat), (p_sys_true, p_osc_true)

    def _create_model(
        self,
        model_type: str,
        systemname: str,
        i_unfold: int,
        systeminfo: Dict[str, Any],
        model_info: Dict[str, Any],
        **kwargs,
    ) -> BaseModel:
        common_arguments = {
            'systemname': systemname,
            'unfold': i_unfold,
            'system_info': systeminfo,
            'model_info': model_info,
            'dtype': self.dt,
            'device': self.dv,
        }
        if model_type == 'CNN':
            model: BaseModel = CNNModel(**common_arguments)
        elif model_type == 'SSD':
            model = SSDModel(**common_arguments, msd=kwargs.get('msd'))
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        model.init_act_fns(p_gen_params=self.p_gen, dt=self.dt, dv=self.dv)
        return model

    def _combine_branch(
        self,
        branch: Dict[str, torch.Tensor],
        combiner: nn.Linear,
        flatten_end_dim: int,
        target_shape_fn: Callable[[torch.Tensor], tuple],
    ) -> Dict[str, torch.Tensor | None]:
        active_preds = [v for k, v in branch.items() if k in self.active_models and v is not None]
        if not active_preds:
            combined = None
        elif len(active_preds) == 1:
            combined = active_preds[0]
        else:
            stacked = torch.stack(active_preds, dim=1)
            combined = combiner(stacked.flatten(1, flatten_end_dim)).reshape(target_shape_fn(active_preds[0]))
        return {name: combined for name in self.active_systems}

    def _combine(
        self,
        sys: Dict[str, torch.Tensor],
        osc: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        to_return_sys = self._combine_branch(
            sys, self.sys_W, flatten_end_dim=3, target_shape_fn=lambda _: (-1, self.n_layers, self.n_sys_params),
        )
        to_return_osc = self._combine_branch(
            osc, self.osc_W, flatten_end_dim=5, target_shape_fn=lambda sample: sample.shape,
        )
        return to_return_sys, to_return_osc

    def _activate(
        self,
        i_unfold: int,
        z_sys: Dict[str, torch.Tensor],
        z_osc: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        p_sys, p_osc = {}, {}
        for systemname in self.active_systems:
            model: BaseModel = next(v for k, v in self.system_models.items() if k.startswith(systemname))[i_unfold]
            p_sys[systemname], p_osc[systemname] = model.activate_to_p(z_sys[systemname], z_osc[systemname])
        return p_sys, p_osc

    def _mask_oscillator(
        self,
        hat_osc: Dict[str, torch.Tensor],
        osc_true: Dict[str, torch.Tensor],
        systemname: str,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        if not (hat_osc and systemname in osc_true):
            return None, None

        n_samples, n_layers = hat_osc[systemname].shape[:2]
        masked_osc = torch.where(self.mask_osc[systemname].bool(), hat_osc[systemname], osc_true[systemname])
        keep_mask = (masked_osc[..., 0] > self.conf_threshold)[..., None]
        p_osc_shaped = masked_osc[..., -3:]
        p_osc_optics = torch.where(keep_mask, p_osc_shaped, torch.zeros_like(p_osc_shaped))
        return masked_osc, p_osc_optics.reshape(n_samples, n_layers, -1)

    def _mask(
        self,
        true: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        hat_sys: Dict[str, torch.Tensor],
        hat_osc: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor | None]]:
        sys_true, osc_true = true
        sys, osc, out = {}, {}, {}

        for systemname in self.active_systems:
            sys[systemname] = torch.where(self.mask_sys[systemname].bool(), hat_sys[systemname], sys_true[systemname])
            osc[systemname], osc_opt = self._mask_oscillator(hat_osc, osc_true, systemname)
            out[systemname] = (
                torch.concat((sys[systemname], osc_opt), dim=-1)
                if osc[systemname] is not None
                else sys[systemname]
            )

        return out, sys, osc

    def _combine_activate_mask(
        self,
        i_unfold: int,
        z_sys_hat: Dict[str, torch.Tensor],
        z_osc_hat: Dict[str, torch.Tensor],
        p_true: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
    ):
        z_sys_hat, z_osc_hat = self._combine(z_sys_hat, z_osc_hat)
        activated = self._activate(i_unfold, z_sys_hat, z_osc_hat)
        p, p_sys, p_osc = self._mask(p_true, *activated)
        return z_sys_hat, z_osc_hat, p, p_sys, p_osc

    def _forward_system(self, p: Dict[str, torch.Tensor], wn: Dict[str, torch.Tensor], *args, **kwargs) -> Dict[str, torch.Tensor]:
        y = {}
        for system_name in self.active_systems:
            wn_system = wn[system_name]
            if wn_system.ndim > 1:
                wn_system = wn_system[0]

            y_ = self.system_function[system_name](p[system_name], wn_system, *args, **kwargs)
            if isinstance(y_, tuple):
                for i, channel in enumerate(y_):
                    y[f"{system_name}_{i}"] = channel[:, None, :]
            else:
                y[system_name] = y_[:, None, :]

        assert all(k in self.active_models for k in y.keys()), (
            f"Not all models have a y: {y.keys()} vs {self.active_models}."
        )
        return y

    def _run_unfold_step(
        self,
        i_unfold: int,
        wn: Dict[str, torch.Tensor],
        y: Dict[str, torch.Tensor],
        y_hat_unfold: Dict[str, torch.Tensor],
        z_sys_hat: Dict[str, torch.Tensor],
        z_osc_hat: Dict[str, torch.Tensor],
        p_true: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        p_hat_sys: Dict[str, Any],
        p_hat_osc: Dict[str, Any],
        y_hat: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        for modelname, model in self.system_models.items():
            y_model = torch.concat((y_hat_unfold[modelname], y[modelname][:, None, :]), dim=1)
            y_model = apply_mask(y_model, channel_mask(self.wn_mask, modelname))

            z_sys_hat_model = self._select_dict_from_subset(z_sys_hat, modelname)
            z_osc_hat_model = self._select_dict_from_subset(z_osc_hat, modelname)
            output_model = model[i_unfold](y_model, z_sys_hat_model, z_osc_hat_model)

            y_hat[modelname][i_unfold] = y_model[:, 0]
            z_sys_hat[modelname] = output_model['sys']
            z_osc_hat[modelname] = output_model['osc']
            self._print(f"Output y: {y_model[:, 0].shape}", 4)

        z_sys_hat, z_osc_hat, p, p_sys, p_osc = self._combine_activate_mask(
            i_unfold, z_sys_hat, z_osc_hat, p_true,
        )

        with torch.no_grad():
            y_hat_unfold = self._forward_system(p, wn)
            for key, y_ in y_hat_unfold.items():
                y_hat[key][i_unfold] = y_[:, 0]

        for systemname in self.active_systems:
            p_hat_sys[systemname][i_unfold] = p_sys[systemname]
            p_hat_osc[systemname][i_unfold] = p_osc[systemname]

        return z_sys_hat, z_osc_hat, y_hat_unfold

    def forward(
        self,
        wn: Dict[str, torch.Tensor],
        y: Dict[str, torch.Tensor],
        x_sys: Dict[str, torch.Tensor],
        x_osc: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        (z_hat_sys, z_hat_osc), (p_hat_sys, p_hat_osc, y_hat), p_true = self._init_forward(x_sys, x_osc, y)
        z_sys_hat, z_osc_hat, p, _, _ = self._combine_activate_mask(0, z_hat_sys, z_hat_osc, p_true)

        with torch.no_grad():
            y_hat_unfold = self._forward_system(p, wn)

        self._print(f"{self} Forward function:")
        for i_unfold in range(self.n_unfolds):
            self._print(f"Unfold {i_unfold}:", 2)
            z_sys_hat, z_osc_hat, y_hat_unfold = self._run_unfold_step(
                i_unfold, wn, y, y_hat_unfold, z_sys_hat, z_osc_hat,
                p_true, p_hat_sys, p_hat_osc, y_hat,
            )

        return {
            'y': y_hat,
            'z_sys': z_sys_hat,
            'z_osc': z_osc_hat,
            'p_sys': p_hat_sys,
            'p_osc': p_hat_osc,
        }

    def summary(self) -> None:
        info = self.get_info()
        print("MultiModelFramework Summary:")
        print(f" - Number of unfolds: {info['n_unfolds']}")
        print(f" - Active systems: {info['active_systems']}")
        print(f" - Active models: {info['active_models']}")
        print("\n - ModelFramework:")
        for modelname, model_info in info['model_framework'].items():
            print(f"  - Model: {modelname}")
            for unfold_data in model_info['unfolds']:
                print(f"   - Unfold {unfold_data['unfold']}: {unfold_data['model']}")
                print(f"    - Backbone: {unfold_data['backbone_parameters']}")
                if 'detectionhead_sys_parameters' in unfold_data and 'detectionhead_osc_parameters' in unfold_data:
                    print(f"    - Detectionhead (sys): {unfold_data['detectionhead_sys_parameters']}")
                    print(f"    - Detectionhead (osc): {unfold_data['detectionhead_osc_parameters']}")
                else:
                    print(f"    - Detectionhead: {unfold_data['detectionhead_parameters']}")
        print(f"Total number of trainable parameters: {info['total_number_of_model_parameters_k']}k")

    @staticmethod
    def _describe_unfold_model(i_unfold: int, model: BaseModel) -> Dict[str, Any]:
        backbone = getattr(model, 'backbone', None)
        detection_head = getattr(model, 'detection_head', None)
        n_params_head_sys, n_params_head_osc = _split_head_param_counts(detection_head)

        unfold_data: Dict[str, Any] = {
            'unfold': i_unfold,
            'model': str(model),
            'trainable_parameters': _count_trainable_params(model),
            'backbone_parameters': backbone.n_params if backbone else 0,
            'detectionhead_parameters': detection_head.n_params if detection_head else 0,
        }
        if n_params_head_sys is not None and n_params_head_osc is not None:
            unfold_data['detectionhead_sys_parameters'] = n_params_head_sys
            unfold_data['detectionhead_osc_parameters'] = n_params_head_osc
        return unfold_data

    def get_info(self) -> Dict[str, Any]:
        model_framework_info: Dict[str, Any] = {}
        total_number_of_model_params = 0

        for modelname, models in self.system_models.items():
            unfold_info = [self._describe_unfold_model(i_unfold, model) for i_unfold, model in enumerate(models)]
            total_number_of_model_params += sum(u['trainable_parameters'] for u in unfold_info)
            model_framework_info[modelname] = {'unfolds': unfold_info}

        return {
            'n_unfolds': self.n_unfolds,
            'active_systems': self.active_systems,
            'active_models': self.active_models,
            'trainable_parameters': _count_trainable_params(self),
            'model_framework': model_framework_info,
            'total_number_of_model_parameters': total_number_of_model_params,
            'total_number_of_model_parameters_k': total_number_of_model_params / 1000,
        }

    def get_unfold_parameters(self, i_unfold: int) -> list:
        return [
            p
            for models_system in self.system_models.values()
            for p in models_system[i_unfold].parameters()
            if p.requires_grad
        ]

    def get_gradient(self, i_unfold: int | None = None) -> Tuple[Any, list]:
        i_unfolds = list(range(self.n_unfolds)) if i_unfold is None else [i_unfold]
        idx_new_system = [0]
        params_ = []
        for models_system in self.system_models.values():
            for unfold_idx in i_unfolds:
                params_ += list(models_system[unfold_idx].parameters())
                idx_new_system.append(sum(p.numel() for p in params_))

        param_grads = [p.grad.flatten() for p in params_ if p.requires_grad and p.grad is not None]
        if param_grads:
            param_grads = pt2np(torch.cat(param_grads))
        return param_grads, idx_new_system
