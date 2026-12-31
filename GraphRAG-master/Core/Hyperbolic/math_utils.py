# Core/Hyperbolic/math_utils.py
from __future__ import annotations

import torch
from torch.autograd import Function


def cosh(x: torch.Tensor, clamp: float = 15.0) -> torch.Tensor:
    return x.clamp(-clamp, clamp).cosh()


def sinh(x: torch.Tensor, clamp: float = 15.0) -> torch.Tensor:
    return x.clamp(-clamp, clamp).sinh()


def tanh(x: torch.Tensor, clamp: float = 15.0) -> torch.Tensor:
    return x.clamp(-clamp, clamp).tanh()


class Artanh(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=-1.0 + 1e-15, max=1.0 - 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        out = (torch.log1p(z) - torch.log1p(-z)) * 0.5
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output / (1.0 - x.pow(2)).clamp_min(1e-15)


def artanh(x: torch.Tensor) -> torch.Tensor:
    return Artanh.apply(x)


class Arsinh(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        z = x.double()
        out = torch.log(z + torch.sqrt(1.0 + z.pow(2)))
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output / torch.sqrt(1.0 + x.pow(2)).clamp_min(1e-15)


def arsinh(x: torch.Tensor) -> torch.Tensor:
    return Arsinh.apply(x)


class Arcosh(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp_min(1.0 + 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        out = torch.log(z + torch.sqrt(z.pow(2) - 1.0))
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        denom = torch.sqrt((x - 1.0).clamp_min(1e-15)) * torch.sqrt((x + 1.0).clamp_min(1e-15))
        return grad_output / denom.clamp_min(1e-15)


def arcosh(x: torch.Tensor) -> torch.Tensor:
    return Arcosh.apply(x)