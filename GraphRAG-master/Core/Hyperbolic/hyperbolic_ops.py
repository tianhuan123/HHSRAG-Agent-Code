# Core/Hyperbolic/hyperbolic_ops.py
from __future__ import annotations

import torch

from Core.Hyperbolic.manifolds.poincare import PoincareBall
from Core.Hyperbolic.math_utils import artanh, arcosh, arsinh, tanh, cosh, sinh

EPS = 1e-8
_DEFAULT_MANIFOLD = PoincareBall()


def proj(x: torch.Tensor, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    # eps 参数保留，仅为兼容旧接口；实际由 manifold 内部控制
    return _DEFAULT_MANIFOLD.proj(x, c)


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return _DEFAULT_MANIFOLD.mobius_add(x, y, c)


def expmap0(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return _DEFAULT_MANIFOLD.expmap0(v, c)


def logmap0(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return _DEFAULT_MANIFOLD.logmap0(x, c)


def poincare_dist(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return _DEFAULT_MANIFOLD.sqdist(x, y, c).sqrt()


__all__ = [
    "EPS",
    "artanh",
    "arcosh",
    "arsinh",
    "tanh",
    "cosh",
    "sinh",
    "proj",
    "mobius_add",
    "expmap0",
    "logmap0",
    "poincare_dist",
]