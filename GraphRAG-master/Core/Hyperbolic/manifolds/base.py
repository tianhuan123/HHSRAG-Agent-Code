# Core/Hyperbolic/manifolds/base.py
from __future__ import annotations

from torch.nn import Parameter


class Manifold:
    """
    Abstract class to define operations on a manifold.
    """

    def __init__(self):
        super().__init__()
        self.eps = 1e-8
        self.name = "BaseManifold"

    def sqdist(self, p1, p2, c):
        raise NotImplementedError

    def egrad2rgrad(self, p, dp, c):
        raise NotImplementedError

    def proj(self, p, c):
        raise NotImplementedError

    def proj_tan(self, u, p, c):
        raise NotImplementedError

    def proj_tan0(self, u, c):
        raise NotImplementedError

    def expmap(self, u, p, c):
        raise NotImplementedError

    def logmap(self, p1, p2, c):
        raise NotImplementedError

    def expmap0(self, u, c):
        raise NotImplementedError

    def logmap0(self, p, c):
        raise NotImplementedError

    def mobius_add(self, x, y, c, dim=-1):
        raise NotImplementedError

    def mobius_matvec(self, m, x, c):
        raise NotImplementedError

    def init_weights(self, w, c, irange=1e-5):
        raise NotImplementedError

    def inner(self, p, c, u, v=None, keepdim=False):
        raise NotImplementedError

    def ptransp(self, x, y, u, c):
        raise NotImplementedError

    def ptransp0(self, x, u, c):
        raise NotImplementedError


class ManifoldParameter(Parameter):
    """
    Subclass of torch.nn.Parameter for Riemannian optimization.
    """

    def __new__(cls, data, requires_grad=True, manifold=None, c=1.0):
        return Parameter.__new__(cls, data, requires_grad)

    def __init__(self, data, requires_grad=True, manifold=None, c=1.0):
        self.manifold = manifold
        self.c = c

    def __repr__(self):
        manifold_name = getattr(self.manifold, "name", "UnknownManifold")
        return f"{manifold_name} Parameter containing:\n{super(Parameter, self).__repr__()}"