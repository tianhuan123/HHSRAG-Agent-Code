# Core/Hyperbolic/optimizers/radam.py
from __future__ import annotations

from typing import Optional

import torch
from torch.optim import Optimizer

from Core.Hyperbolic.manifolds.base import ManifoldParameter


class OptimMixin:
    @torch.no_grad()
    def stabilize_group(self, group):
        for p in group["params"]:
            state = self.state[p]
            if isinstance(p, ManifoldParameter):
                manifold = p.manifold
                c = p.c
                p.copy_(manifold.proj(p, c))
                if "exp_avg" in state:
                    state["exp_avg"].copy_(manifold.proj_tan(state["exp_avg"], p, c))


class RiemannianAdam(Optimizer, OptimMixin):
    """
    Mixed optimizer:
    - ManifoldParameter -> Riemannian Adam
    - ordinary Parameter -> fallback to Euclidean Adam
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        stabilize: Optional[int] = 10,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta[0]: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta[1]: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(params, defaults)
        self._stabilize = stabilize

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            amsgrad = group["amsgrad"]

            for point in group["params"]:
                if point.grad is None:
                    continue

                grad = point.grad
                if grad.is_sparse:
                    raise RuntimeError("RiemannianAdam does not support sparse gradients")

                state = self.state[point]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(point)
                    state["exp_avg_sq"] = torch.zeros_like(point)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(point)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]

                # -------------------------
                # Case 1: manifold parameter
                # -------------------------
                if isinstance(point, ManifoldParameter):
                    manifold = point.manifold
                    c = point.c

                    grad_r = manifold.egrad2rgrad(point, grad, c)

                    if weight_decay != 0:
                        grad_r = grad_r.add(point, alpha=weight_decay)

                    exp_avg.mul_(beta1).add_(grad_r, alpha=1 - beta1)

                    # 用流形 inner 替代欧氏平方
                    grad_sq = manifold.inner(point, c, grad_r, keepdim=True)
                    if grad_sq.shape != exp_avg_sq.shape:
                        grad_sq = grad_sq.expand_as(exp_avg_sq)

                    exp_avg_sq.mul_(beta2).add_(grad_sq, alpha=1 - beta2)

                    if amsgrad:
                        max_exp_avg_sq = state["max_exp_avg_sq"]
                        torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                        denom = max_exp_avg_sq.sqrt().add_(eps)
                    else:
                        denom = exp_avg_sq.sqrt().add_(eps)

                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    step_size = lr * (bias_correction2 ** 0.5) / bias_correction1

                    direction = exp_avg / denom
                    direction = manifold.proj_tan(direction, point, c)

                    new_point = manifold.proj(manifold.expmap(-step_size * direction, point, c), c)
                    new_exp_avg = manifold.ptransp(point, new_point, exp_avg, c)

                    point.copy_(new_point)
                    exp_avg.copy_(new_exp_avg)

                # -------------------------
                # Case 2: ordinary euclidean parameter
                # -------------------------
                else:
                    grad_e = grad
                    if weight_decay != 0:
                        grad_e = grad_e.add(point, alpha=weight_decay)

                    exp_avg.mul_(beta1).add_(grad_e, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_e, grad_e, value=1 - beta2)

                    if amsgrad:
                        max_exp_avg_sq = state["max_exp_avg_sq"]
                        torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                        denom = max_exp_avg_sq.sqrt().add_(eps)
                    else:
                        denom = exp_avg_sq.sqrt().add_(eps)

                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    step_size = lr * (bias_correction2 ** 0.5) / bias_correction1

                    point.addcdiv_(exp_avg, denom, value=-step_size)

            if self._stabilize is not None:
                first_p = group["params"][0] if len(group["params"]) > 0 else None
                if first_p is not None:
                    first_state = self.state[first_p]
                    if "step" in first_state and first_state["step"] % self._stabilize == 0:
                        self.stabilize_group(group)

        return loss