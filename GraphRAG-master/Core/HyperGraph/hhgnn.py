# Core/HyperGraph/hhgnn.py
from __future__ import annotations

import torch
import torch.nn as nn

from Core.Hyperbolic.manifolds.poincare import PoincareBall


class HHGNNLayer(nn.Module):
    """
    简化版双曲超图卷积：
    - x_hyp in manifold
    - logmap0 -> tangent
    - node -> hyperedge -> node message passing
    - linear transform in tangent
    - expmap0 -> back to manifold
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        c: float = 1.0,
        dropout: float = 0.0,
        manifold=None,
    ):
        super().__init__()
        self.c = c
        self.manifold = manifold if manifold is not None else PoincareBall()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_hyp: torch.Tensor,
        incidence_index: torch.Tensor,
        num_hyperedges: int,
    ) -> torch.Tensor:
        """
        x_hyp: [N, D] manifold points
        incidence_index: [2, M] or [M, 2]
        """
        if incidence_index.dim() != 2:
            raise ValueError("incidence_index must be 2D")

        if incidence_index.size(0) == 2:
            node_idx = incidence_index[0]
            he_idx = incidence_index[1]
        elif incidence_index.size(1) == 2:
            node_idx = incidence_index[:, 0]
            he_idx = incidence_index[:, 1]
        else:
            raise ValueError("incidence_index shape must be [2, M] or [M, 2]")

        x_hyp = self.manifold.proj(x_hyp, c=self.c)
        x_euc = self.manifold.logmap0(x_hyp, c=self.c)
        x_euc = self.dropout(x_euc)

        # node -> hyperedge mean
        he_feat = torch.zeros((num_hyperedges, x_euc.size(-1)), device=x_euc.device, dtype=x_euc.dtype)
        he_deg = torch.zeros((num_hyperedges, 1), device=x_euc.device, dtype=x_euc.dtype)

        he_feat.index_add_(0, he_idx, x_euc[node_idx])
        he_deg.index_add_(0, he_idx, torch.ones((he_idx.size(0), 1), device=x_euc.device, dtype=x_euc.dtype))
        he_feat = he_feat / he_deg.clamp_min(1.0)

        # hyperedge -> node mean
        out = torch.zeros_like(x_euc)
        nd_deg = torch.zeros((x_euc.size(0), 1), device=x_euc.device, dtype=x_euc.dtype)

        out.index_add_(0, node_idx, he_feat[he_idx])
        nd_deg.index_add_(0, node_idx, torch.ones((node_idx.size(0), 1), device=x_euc.device, dtype=x_euc.dtype))
        out = out / nd_deg.clamp_min(1.0)

        out = self.lin(out)
        out_hyp = self.manifold.expmap0(out, c=self.c)
        return self.manifold.proj(out_hyp, c=self.c)


class HHGNN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        layers: int = 2,
        c: float = 1.0,
        dropout: float = 0.1,
        manifold=None,
    ):
        super().__init__()
        self.c = c
        self.manifold = manifold if manifold is not None else PoincareBall()
        self.layers = nn.ModuleList()

        d_in = dim
        for _ in range(layers - 1):
            self.layers.append(
                HHGNNLayer(d_in, hidden, c=c, dropout=dropout, manifold=self.manifold)
            )
            d_in = hidden

        self.layers.append(
            HHGNNLayer(d_in, hidden, c=c, dropout=dropout, manifold=self.manifold)
        )

    def forward(
        self,
        x0_hyp: torch.Tensor,
        incidence_index: torch.Tensor,
        num_hyperedges: int,
    ) -> torch.Tensor:
        x = self.manifold.proj(x0_hyp, c=self.c)
        for layer in self.layers:
            x = layer(x, incidence_index, num_hyperedges)
        return x