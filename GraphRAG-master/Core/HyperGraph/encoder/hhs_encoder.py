# Core/HyperGraph/encoders/hhs_encoder.py
from __future__ import annotations

from typing import Sequence, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Core.Hyperbolic.manifolds.poincare import PoincareBall
from Core.HyperGraph.hhgnn import HHGNNLayer


class HHSEncoderV2(nn.Module):
    """
    Route A version of HHS encoder.

    特点：
      - unified manifold
      - optional layer-wise curvature
      - explicit encode() entry
      - hierarchy-aware loss helpers:
          none / radial / pairwise / pairwise_crossview
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        curvatures: Sequence[float],
        dropout: float = 0.1,
        manifold=None,
    ):
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must not be empty")
        if len(curvatures) != len(hidden_dims):
            raise ValueError("len(curvatures) must equal len(hidden_dims)")

        self.manifold = manifold if manifold is not None else PoincareBall()
        self.hidden_dims = list(hidden_dims)
        self.curvatures = list(curvatures)
        self.dropout = dropout

        dims = [in_dim] + list(hidden_dims)
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            self.layers.append(
                HHGNNLayer(
                    in_dim=dims[i],
                    out_dim=dims[i + 1],
                    c=self.curvatures[i],
                    dropout=dropout,
                    manifold=self.manifold,
                )
            )

    # =========================================================
    # encode
    # =========================================================

    def encode(
        self,
        x_euc: torch.Tensor,
        incidence_index: torch.Tensor,
        num_hyperedges: int,
    ) -> torch.Tensor:
        """
        x_euc: Euclidean input features [N, D]
        """
        c0 = self.curvatures[0]
        x_tan = self.manifold.proj_tan0(x_euc, c=c0)
        x = self.manifold.expmap0(x_tan, c=c0)
        x = self.manifold.proj(x, c=c0)

        for layer in self.layers:
            x = layer(x, incidence_index, num_hyperedges)
        return x

    def forward(
        self,
        x_euc: torch.Tensor,
        incidence_index: torch.Tensor,
        num_hyperedges: int,
    ) -> torch.Tensor:
        return self.encode(x_euc, incidence_index, num_hyperedges)

    # =========================================================
    # hierarchy helpers
    # =========================================================

    def get_output_curvature(self) -> float:
        return float(self.curvatures[-1])

    def get_radius(self, z: torch.Tensor) -> torch.Tensor:
        z = self.manifold.proj(z, c=self.curvatures[-1])
        return torch.norm(z, dim=-1)

    @staticmethod
    def normalize_depth_to_target_radius(
        depth: torch.Tensor,
        r_max: float = 0.95,
    ) -> torch.Tensor:
        depth = depth.float()
        if depth.numel() == 0:
            return torch.zeros_like(depth)

        dmax = depth.max()
        if dmax < 1e-12:
            return torch.zeros_like(depth)

        return (depth / dmax.clamp_min(1e-12)) * r_max

    @staticmethod
    def pairwise_order_loss(
        r: torch.Tensor,
        depth: torch.Tensor,
        margin: float = 0.05,
    ) -> torch.Tensor:
        """
        若 depth_i > depth_j，则希望 r_i >= r_j + margin
        """
        depth = depth.float()

        if depth.numel() <= 1:
            return torch.zeros((), device=r.device, dtype=r.dtype)

        depth_i = depth.unsqueeze(1)
        depth_j = depth.unsqueeze(0)

        # 仅保留严格层级关系的 pair
        mask = depth_i > depth_j  # [N, N]

        if not torch.any(mask):
            return torch.zeros((), device=r.device, dtype=r.dtype)

        r_i = r.unsqueeze(1)
        r_j = r.unsqueeze(0)

        violation = margin - (r_i - r_j)
        loss_mat = F.relu(violation)

        return loss_mat[mask].mean()

    def crossview_radius_consistency(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:
        r1 = self.get_radius(z1)
        r2 = self.get_radius(z2)
        return F.mse_loss(r1, r2)

    # =========================================================
    # hierarchy loss
    # =========================================================

    def compute_hierarchy_loss(
        self,
        z: torch.Tensor,
        depth: torch.Tensor,
        r_max: float = 0.95,
        loss_type: str = "radial",
        margin: float = 0.05,
        z_view2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        支持：
          - none
          - radial
          - pairwise
          - pairwise_crossview
        """
        loss_type = str(loss_type or "radial").lower()

        if loss_type == "none":
            return torch.zeros((), device=z.device, dtype=z.dtype)

        z = self.manifold.proj(z, c=self.curvatures[-1])
        r = self.get_radius(z)
        depth = depth.float()

        if loss_type == "radial":
            target = self.normalize_depth_to_target_radius(depth, r_max=r_max)
            return torch.mean((r - target) ** 2)

        if loss_type == "pairwise":
            return self.pairwise_order_loss(r, depth, margin=margin)

        if loss_type == "pairwise_crossview":
            base = self.pairwise_order_loss(r, depth, margin=margin)
            if z_view2 is None:
                return base
            cons = self.crossview_radius_consistency(z, z_view2)
            return base + cons

        raise ValueError(f"Unknown hierarchy loss_type: {loss_type}")