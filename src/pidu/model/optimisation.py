from typing import Callable, Dict, List, Tuple, Union

import cvxpy as cp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pidu.data.utils import pt2np


class BaseOptimiser:
    def __init__(
        self,
        optimiser: torch.optim.Optimizer,
        dt,
        device,
        reduction: str = 'mean',
        optimisation_mode: str = 'complete',
    ):
        self._optim = optimiser
        self._reduction = reduction
        self.dt = dt
        self.dv = device
        self.optimisation_mode = optimisation_mode

    @property
    def optimiser(self) -> torch.optim.Optimizer:
        return self._optim

    def zero_grad(self, **kwargs):
        return self._optim.zero_grad(**kwargs)

    def step(self):
        return self._optim.step()

    def backward(
        self,
        objectives: torch.Tensor,
        model: nn.Module = None,
        scaler=None,
        **kwargs,
    ):
        if self._reduction == 'mean':
            total = objectives.mean()
        elif self._reduction == 'sum':
            total = objectives.sum()
        else:
            raise ValueError(f"Unknown reduction: {self._reduction}")

        if scaler is not None:
            return scaler.scale(total).backward()
        return total.backward()


class PCGrad(BaseOptimiser):
    def __init__(
        self,
        optimiser: torch.optim.Optimizer,
        dt,
        device,
        reduction: str = 'mean',
        optimisation_mode: str = 'complete',
    ):
        super().__init__(optimiser, dt, device, reduction, optimisation_mode)
        params = [p for group in self._optim.param_groups for p in group['params']]
        self._params = params
        self._sizes = [p.numel() for p in params]
        self._offsets = torch.as_tensor(
            [0] + list(torch.cumsum(torch.tensor(self._sizes), dim=0)[:-1])
        )
        self._total_numel = sum(self._sizes)

    def _collect_task_grads(
        self,
        losses,
        loss_scale: float,
        use_scaler: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grads_flat = []
        has_mask = []

        for objective in losses:
            if use_scaler:
                objective = objective * loss_scale
            task_grads = torch.autograd.grad(
                objective,
                self._params,
                retain_graph=True,
                allow_unused=True,
            )
            buf = torch.zeros(self._total_numel, dtype=self.dt, device=self.dv)
            mask = torch.zeros_like(buf, dtype=self.dt, device=self.dv)
            for tensor_grad, offset, size in zip(task_grads, self._offsets, self._sizes):
                if tensor_grad is not None:
                    buf[offset:offset + size] = tensor_grad.reshape(-1)
                    mask[offset:offset + size] = 1
            grads_flat.append(buf)
            has_mask.append(mask)

        return torch.stack(grads_flat), torch.stack(has_mask)

    def _reduce_shared_grads(self, proj_grads: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        if self._reduction == 'mean':
            return proj_grads[:, shared].mean(0)
        if self._reduction == 'sum':
            return proj_grads[:, shared].sum(0)
        raise ValueError(f"Unknown reduction {self._reduction}")

    def backward(
        self,
        objectives: Dict[str, torch.Tensor] | torch.Tensor,
        model: nn.Module = None,
        scaler=None,
        **kwargs,
    ):
        losses = list(objectives.values()) if isinstance(objectives, dict) else objectives
        use_scaler = scaler is not None
        loss_scale = float(scaler.get_scale()) if use_scaler else 1.0

        grads_flat, has_mask = self._collect_task_grads(losses, loss_scale, use_scaler)
        shared = has_mask.bool().all(dim=0)
        proj_grads = self._project_conflicting(grads_flat)
        merged = self._reduce_shared_grads(proj_grads, shared)

        merged_full = torch.zeros(self._total_numel, dtype=self.dt, device=self.dv)
        merged_full[shared] = merged
        merged_full[~shared] = proj_grads[:, ~shared].sum(0)
        if use_scaler:
            merged_full = merged_full / loss_scale
        self._assign_back(merged_full)

    def _project_conflicting(self, grads_flat: torch.Tensor) -> torch.Tensor:
        n_tasks = grads_flat.size(0)
        out = grads_flat.clone()
        for i in range(n_tasks):
            order = torch.randperm(n_tasks, device=grads_flat.device)
            for j in order:
                if i == j:
                    continue
                gi = out[i]
                gj = grads_flat[j]
                dot = torch.dot(gi, gj)
                if dot < 0:
                    denom = gj.norm().pow(2).clamp_min(1e-12)
                    out[i] = gi - dot * gj / denom
        return out

    def _assign_back(self, flat: torch.Tensor) -> None:
        idx = 0
        for p, size in zip(self._params, self._sizes):
            p.grad = flat[idx:idx + size].view(p.shape).to(p.dtype)
            idx += size


class NashMTL:
    def __init__(
        self,
        optimiser: torch.optim.Optimizer,
        n_tasks: int,
        device: torch.device,
        update_weights_every: int = 1,
        optim_niter: int = 20,
    ):
        self._optim = optimiser
        self.n_tasks = n_tasks
        self.device = device
        self.optim_niter = optim_niter
        self.update_weights_every = update_weights_every

        self.prvs_alpha_param = None
        self.normalization_factor = np.ones((1,))
        self.init_gtg = np.eye(self.n_tasks)
        self.i_step = 0
        self.prvs_alpha = np.ones(self.n_tasks, dtype=np.float32)

    @property
    def optimiser(self) -> torch.optim.Optimizer:
        return self._optim

    def zero_grad(self, **kwargs):
        return self._optim.zero_grad(**kwargs)

    def step(self):
        return self._optim.step()

    def _stop_criteria(self, gtg, alpha_t) -> bool:
        return (
            (self.alpha_param.value is None)
            or (np.linalg.norm(gtg @ alpha_t - 1 / (alpha_t + 1e-10)) < 1e-3)
            or (np.linalg.norm(self.alpha_param.value - self.prvs_alpha_param.value) < 1e-6)
        )

    def solve_optimization(self, gtg: np.ndarray):
        self.G_param.value = gtg
        self.normalization_factor_param.value = self.normalization_factor

        alpha_t = self.prvs_alpha
        for _ in range(self.optim_niter):
            self.alpha_param.value = alpha_t
            self.prvs_alpha_param.value = alpha_t

            try:
                self.prob.solve(solver=cp.ECOS, warm_start=True, max_iters=100)
            except Exception:
                self.alpha_param.value = self.prvs_alpha_param.value

            if self._stop_criteria(gtg, alpha_t):
                break

            alpha_t = self.alpha_param.value

        if alpha_t is not None:
            self.prvs_alpha = alpha_t

        return self.prvs_alpha

    def _calc_phi_alpha_linearization(self):
        G_prvs_alpha = self.G_param @ self.prvs_alpha_param
        prvs_phi_tag = 1 / self.prvs_alpha_param + (1 / G_prvs_alpha) @ self.G_param
        return prvs_phi_tag @ (self.alpha_param - self.prvs_alpha_param)

    def _init_optim_problem(self) -> None:
        self.alpha_param = cp.Variable(shape=(self.n_tasks,), nonneg=True)
        self.prvs_alpha_param = cp.Parameter(shape=(self.n_tasks,), value=self.prvs_alpha)
        self.G_param = cp.Parameter(shape=(self.n_tasks, self.n_tasks), value=self.init_gtg)
        self.normalization_factor_param = cp.Parameter(shape=(1,), value=np.array([1.0]))

        self.phi_alpha = self._calc_phi_alpha_linearization()

        G_alpha = self.G_param @ self.alpha_param
        constraints = [
            -cp.log(self.alpha_param[i] * self.normalization_factor_param) - cp.log(G_alpha[i]) <= 0
            for i in range(self.n_tasks)
        ]
        obj = cp.Minimize(cp.sum(G_alpha) + self.phi_alpha / self.normalization_factor_param)
        self.prob = cp.Problem(obj, constraints)

    def _compute_task_gradients(
        self,
        losses,
        shared_parameters: List[torch.nn.parameter.Parameter],
    ) -> torch.Tensor:
        grads = []
        for loss in losses:
            task_grads = torch.autograd.grad(
                loss,
                shared_parameters,
                retain_graph=True,
                allow_unused=True,
            )
            filled = [
                torch.zeros_like(p, dtype=p.dtype, device=p.device).view(-1)
                if gg is None
                else gg.view(-1)
                for gg, p in zip(task_grads, shared_parameters)
            ]
            grads.append(torch.cat(filled).detach())
        return torch.stack(grads)

    def get_weighted_loss(self, losses, shared_parameters, **kwargs):
        shared_parameters = list(shared_parameters)
        actual_n_tasks = len(losses)
        if actual_n_tasks != self.n_tasks:
            self.n_tasks = actual_n_tasks
            self.prvs_alpha = np.ones(self.n_tasks, dtype=np.float32)
            self.init_gtg = np.eye(self.n_tasks)
            self.i_step = 0

        if self.i_step == 0:
            self._init_optim_problem()

        should_update = (self.i_step % self.update_weights_every) == 0
        self.i_step += 1

        if should_update:
            G = self._compute_task_gradients(losses, shared_parameters)
            GTG = torch.mm(G, G.t())
            self.normalization_factor = torch.norm(GTG).detach().cpu().numpy().reshape((1,))
            GTG = GTG / self.normalization_factor.item()
            alpha = torch.from_numpy(self.solve_optimization(GTG.cpu().detach().numpy()))
        else:
            alpha = self.prvs_alpha

        weighted_loss = sum(losses[i] * alpha[i] for i in range(len(alpha)))
        return weighted_loss, {"weights": alpha}

    def backward(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        scaler=None,
        **kwargs,
    ) -> Tuple[Union[torch.Tensor, None], Union[Dict, None]]:
        loss, extra_outputs = self.get_weighted_loss(losses=losses, shared_parameters=shared_parameters, **kwargs)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        return loss, extra_outputs


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2, alpha: float | None = None, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        targets = targets.float()
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * bce_loss
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


class LossFunction(nn.Module):
    def __init__(
        self,
        active_systems: str,
        dtype=torch.float32,
        device=torch.device('cpu'),
        **kwargs,
    ):
        super().__init__()
        self.active_systems = active_systems
        self.dtype = dtype
        self.device = device

        self.focal_loss = FocalLoss(gamma=2, alpha=0.9, reduction='sum')
        self.system_loss_scaling = torch.tensor([0, 0, 1e1, 0, 0], dtype=dtype, device=device)
        self.osc_loss_scaling = torch.tensor([1e0, 1e0, 1e0], dtype=dtype, device=device)
        self.scaling_sys = torch.concat(
            [self.system_loss_scaling, self.osc_loss_scaling, self.osc_loss_scaling]
        )
        self.n_regions_per_scale_per_system = kwargs.get('n_regions_per_scale_per_system', {})
        self.return_residuals = kwargs.get('residuals', False)
        self.return_loss_matrix = kwargs.get('loss_matrix', False)
        self.loss_alpha = kwargs.get('loss_alpha', 0.1)

    def _init_loss_tensor(
        self,
        sys_pred: Dict[str, torch.Tensor],
        n_scales_max: Dict[str, int],
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        max_scales = max(n_scales_max.values())
        n_unfolds = next(iter(sys_pred.values())).shape[0]
        loss_system = {
            key: torch.zeros((value.shape[0], max_scales, 4), dtype=self.dtype, device=self.device)
            for key, value in sys_pred.items()
        }
        return loss_system, n_unfolds

    def init_epochs(self, epochs: int, n_unfolds: int) -> None:
        x_axis = torch.arange(epochs, dtype=self.dtype, device=self.device)
        unfold_weights = [
            (1 / n_unfolds) * ((1 / 2) ** (x_axis / (15 * (i + 1))))
            for i in range(n_unfolds - 1)
        ]
        final_weight = torch.ones_like(x_axis, dtype=self.dtype, device=self.device) - sum(unfold_weights)
        self.unfold_scaling = torch.stack(unfold_weights + [final_weight], axis=1)

    def _loss_fn(self, x: torch.Tensor, y: torch.Tensor, sum_):
        mse_loss = ((x - y) ** 2).mean(sum_)
        log_loss = 1e3 * ((torch.log(1 + x) - torch.log(1 + y)) ** 2).mean(sum_)
        return self.loss_alpha * mse_loss + (1 - self.loss_alpha) * log_loss

    def loss_system(
        self,
        p_sys_pred: torch.Tensor,
        p_sys_true: torch.Tensor,
        scale: torch.Tensor | None = None,
    ):
        loss = self._loss_fn(p_sys_pred, p_sys_true, (0, 1))
        if scale is not None:
            loss = loss * scale
        if self.return_residuals:
            return loss, pt2np((p_sys_pred - p_sys_true).abs())
        return loss, None

    def loss_params_osc(
        self,
        p_osc_pred: torch.Tensor,
        p_osc_true: torch.Tensor,
        scale=None,
    ):
        if p_osc_pred.shape[0] == 0:
            zero = torch.tensor(0.0, dtype=self.dtype, device=self.device)
            return (zero, np.array([])) if self.return_residuals else (zero, None)

        loss = self._loss_fn(p_osc_pred, p_osc_true, (0))
        if scale is not None:
            loss = loss * scale
        if self.return_residuals:
            return loss, pt2np(p_osc_pred - p_osc_true)
        return loss, None

    def loss_has_osc(
        self,
        p_osc_pred: torch.Tensor,
        p_osc_true: torch.Tensor,
        scale=None,
    ) -> torch.Tensor:
        pred_obj_inv = torch.log((p_osc_pred + 1e-8) / (1 - p_osc_pred + 1e-8))
        bce = self.focal_loss(pred_obj_inv, p_osc_true)
        return bce * scale if scale is not None else bce

    def _reduce_complete(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([v.sum() for v in loss.values()]).sum()

    def _reduce_unfold(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([torch.sum(v, axis=(1, 2)) for v in loss.values()]).sum(0)

    def _reduce_scale(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        n_scales_max = max(len(v.sum((0, 2))) for v in loss.values())
        reduced = []
        for value in loss.values():
            buf = torch.zeros((n_scales_max,), dtype=self.dtype, device=self.device)
            buf[:value.shape[1]] = value.sum((0, 2))
            reduced.append(buf)
        return torch.stack(reduced).sum(0)

    def _reduce_system(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([v.sum() for v in loss.values()])

    def _reduce_none(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        flattened = torch.stack(list(loss.values())).flatten()
        return flattened[flattened != 0]

    def _reduce_optics_type(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([v.sum((0, 1)) for v in loss.values()]).sum(0)

    def _reduce_scale_optics_type(self, loss: Dict[str, torch.Tensor]) -> torch.Tensor:
        n_scales_max = max(v.shape[1] for v in loss.values())
        reduced = []
        for value in loss.values():
            buf = torch.zeros((n_scales_max, value.shape[2]), dtype=self.dtype, device=self.device)
            buf[:value.shape[1]] = value.sum(0)
            reduced.append(buf)
        return torch.stack(reduced).sum(0).flatten()

    def reduce(self, loss: Dict[str, torch.Tensor], reduce: str = 'complete') -> torch.Tensor:
        reducers: Dict[str, Callable[[Dict[str, torch.Tensor]], torch.Tensor]] = {
            'complete': self._reduce_complete,
            'unfold': self._reduce_unfold,
            'scale': self._reduce_scale,
            'system': self._reduce_system,
            'none': self._reduce_none,
            'optics-type': self._reduce_optics_type,
            'scale-optics-type': self._reduce_scale_optics_type,
        }
        reducer = reducers.get(reduce)
        if reducer is None:
            raise ValueError(f"Unknown average mode: {reduce}.")
        return reducer(loss)

    def forward_unfold(
        self,
        systemname: str,
        shape_unfold,
        sys_pred,
        sys_true,
        osc_pred,
        osc_true,
    ):
        losses = torch.zeros(shape_unfold, device=self.device, dtype=self.dtype)
        losses_sys, res_system = self.loss_system(sys_pred, sys_true, self.scaling_sys)
        losses[0, 3] = losses_sys[:5].sum()
        losses[0, 0:3] = losses_sys[5:].reshape(2, -1).sum(0)

        if osc_pred is None:
            return losses, {'sys': res_system}

        res_oscillators_scales = []
        for i_scale in range(losses.shape[0] - 1):
            cutoff = self.n_regions_per_scale_per_system[systemname][i_scale]
            scale_pred = osc_pred[:, :, i_scale, :cutoff, :]
            scale_true = osc_true[:, :, i_scale, :cutoff, :]
            has_obj = scale_true[..., 0] == 1

            losses[i_scale + 1, 0:3], res_oscillators = self.loss_params_osc(
                scale_pred[..., -3:][has_obj],
                scale_true[..., -3:][has_obj],
            )
            losses[i_scale + 1, 3] = self.loss_has_osc(scale_pred[..., 0], scale_true[..., 0], 1e2)
            res_oscillators_scales.append(res_oscillators)

        return losses, {'sys': res_system, 'osc': res_oscillators_scales}

    def forward(
        self,
        epoch: int,
        p_sys_pred: Dict[str, torch.Tensor],
        p_osc_pred: Dict[str, torch.Tensor],
        p_sys_true: Dict[str, torch.Tensor],
        p_osc_true: Dict[str, torch.Tensor],
        reduce: str = 'complete',
    ):
        assert p_sys_pred.keys() == p_sys_true.keys(), "'system names' for system parameters do not match"

        system_losses: Dict[str, torch.Tensor] = {}
        system_residuals: Dict[str, list] = {}

        if not hasattr(self, 'unfold_scaling'):
            self.unfold_scaling = torch.zeros((epoch + 1, 3), dtype=self.dtype, device=self.device)
            self.unfold_scaling[:, -1] = 1.0

        n_scales_max = {k: 1 for k in p_sys_pred.keys()}
        for system_key, system_value in p_osc_pred.items():
            if not isinstance(system_value, list):
                n_scales_max[system_key] = 1 + system_value.shape[-3]

        loss_system, n_unfolds = self._init_loss_tensor(p_sys_pred, n_scales_max)

        for key in p_sys_pred.keys():
            sys_pred = p_sys_pred[key]
            osc_pred = p_osc_pred[key] if key in p_osc_true else None
            sys_true = p_sys_true[key]
            osc_true = p_osc_true[key] if key in p_osc_true else None

            res_system = []
            for i_unfold in range(n_unfolds):
                loss, res = self.forward_unfold(
                    key,
                    loss_system[key].shape[1:],
                    sys_pred[i_unfold],
                    sys_true,
                    osc_pred[i_unfold] if osc_pred is not None else None,
                    osc_true,
                )
                loss_system[key][i_unfold] = loss
                res_system.append(res)

            system_losses[key] = loss_system[key] * self.unfold_scaling[epoch][:, None, None]
            system_residuals[key] = res_system

        reduced_loss = self.reduce(system_losses, reduce=reduce)
        complete_loss = {k: pt2np(v) for k, v in system_losses.items()} if self.return_loss_matrix else None
        residuals_out = system_residuals if self.return_residuals else None
        return reduced_loss, complete_loss, residuals_out
