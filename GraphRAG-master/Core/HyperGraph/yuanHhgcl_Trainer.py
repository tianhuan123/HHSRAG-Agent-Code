# Core/HyperGraph/hhgcl_trainer.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Dict, Any, List

import torch
import torch.nn.functional as F

from Core.HyperGraph.encoder.hhs_encoder import HHSEncoderV2
from Core.HyperGraph.hhgnn import HHGNN
from Core.Hyperbolic.manifolds.euclidean import Euclidean
from Core.Hyperbolic.manifolds.hyperboloid import Hyperboloid
from Core.Hyperbolic.manifolds.poincare import PoincareBall
from Core.Hyperbolic.optimizers.radam import RiemannianAdam


@dataclass
class HHGCLConfig:
    c: float = 1.0
    temperature: float = 0.2
    lr: float = 1e-3
    epochs: int = 50

    lambda_hier: float = 1.0
    r_max: float = 0.95

    # ===== Route A: hierarchy loss =====
    hierarchy_loss_type: str = "radial"   # none / radial / pairwise / pairwise_crossview
    hierarchy_margin: float = 0.05

    manifold_name: str = "poincare"          # poincare / hyperboloid / euclidean
    encoder_type: str = "baseline_hhgnn"     # baseline_hhgnn / hhs_encoder_v2
    optimizer_type: str = "adam"             # adam / riemannian_adam
    hierarchy_loss_impl: str = "trainer"   # trainer / encoder

    hidden_dims: Sequence[int] = (128, 128)
    use_layerwise_curvature: bool = False
    layer_curvatures: Sequence[float] = ()

    # ===== logging =====
    log_hierarchy_stats: bool = True


class HHGCLTrainer:
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        layers: int,
        cfg: HHGCLConfig,
        device: str = "cpu",
    ):
        self.cfg = cfg
        self.device = torch.device(device)

        self.manifold = self._build_manifold(cfg.manifold_name)
        self.encoder = self._build_encoder(
            in_dim=in_dim,
            hidden=hidden,
            layers=layers,
            cfg=cfg,
        ).to(self.device)

        self.opt = self._build_optimizer(self.encoder.parameters(), cfg)
        self.train_history: List[Dict[str, Any]] = []

    def _build_manifold(self, name: str):
        name = (name or "poincare").lower()
        if name == "poincare":
            return PoincareBall()
        if name == "hyperboloid":
            return Hyperboloid()
        if name == "euclidean":
            return Euclidean()
        raise ValueError(f"Unknown manifold_name: {name}")

    def _build_encoder(
        self,
        in_dim: int,
        hidden: int,
        layers: int,
        cfg: HHGCLConfig,
    ):
        if cfg.encoder_type == "baseline_hhgnn":
            return HHGNN(
                dim=in_dim,
                hidden=hidden,
                layers=layers,
                c=cfg.c,
                manifold=self.manifold,
            )

        if cfg.encoder_type == "hhs_encoder_v2":
            if cfg.use_layerwise_curvature:
                if cfg.layer_curvatures:
                    curvatures = list(cfg.layer_curvatures)
                else:
                    curvatures = [cfg.c] * len(cfg.hidden_dims)
            else:
                curvatures = [cfg.c] * len(cfg.hidden_dims)

            return HHSEncoderV2(
                in_dim=in_dim,
                hidden_dims=list(cfg.hidden_dims),
                curvatures=curvatures,
                manifold=self.manifold,
            )

        raise ValueError(f"Unknown encoder_type: {cfg.encoder_type}")

    def _build_optimizer(self, params, cfg: HHGCLConfig):
        if cfg.optimizer_type == "adam":
            return torch.optim.Adam(params, lr=cfg.lr)
        if cfg.optimizer_type == "riemannian_adam":
            return RiemannianAdam(params, lr=cfg.lr)
        raise ValueError(f"Unknown optimizer_type: {cfg.optimizer_type}")

    def _encode(self, x0_hyp: torch.Tensor, incidence: torch.Tensor, num_he: int) -> torch.Tensor:
        if self.cfg.encoder_type == "baseline_hhgnn":
            return self.encoder(x0_hyp, incidence, num_he)

        # 对于 HHSEncoderV2，输入期望欧氏特征
        x0_euc = self.manifold.logmap0(x0_hyp, c=self.cfg.c)
        return self.encoder.encode(x0_euc, incidence, num_he)

    def _info_nce(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # 保持当前稳定策略：先回切空间，再做 cosine InfoNCE
        a_e = F.normalize(self.manifold.logmap0(a, c=self.cfg.c), dim=-1)
        b_e = F.normalize(self.manifold.logmap0(b, c=self.cfg.c), dim=-1)

        logits = (a_e @ b_e.T) / self.cfg.temperature
        labels = torch.arange(a.size(0), device=a.device)
        return F.cross_entropy(logits, labels)

    # =========================================================
    # Route A: hierarchy loss helpers (fallback only)
    # =========================================================

    def _get_radius(self, z: torch.Tensor) -> torch.Tensor:
        z = self.manifold.proj(z, c=self.cfg.c)
        return torch.norm(z, dim=-1)

    def _normalize_depth_to_target_radius(self, depth: torch.Tensor) -> torch.Tensor:
        depth = depth.float()
        if depth.numel() == 0:
            return torch.zeros_like(depth)

        dmax = depth.max()
        if dmax < 1e-12:
            return torch.zeros_like(depth)

        return (depth / dmax.clamp_min(1e-12)) * self.cfg.r_max

    def _pairwise_order_loss(self, r: torch.Tensor, depth: torch.Tensor, margin: float) -> torch.Tensor:
        """
        fallback:
        若 depth_i > depth_j，则希望 r_i >= r_j + margin
        """
        depth = depth.float()

        if depth.numel() <= 1:
            return torch.zeros((), device=r.device, dtype=r.dtype)

        depth_i = depth.unsqueeze(1)
        depth_j = depth.unsqueeze(0)

        # 只保留有严格层级关系的 pair
        mask = depth_i > depth_j  # [N, N]

        if not torch.any(mask):
            return torch.zeros((), device=r.device, dtype=r.dtype)

        r_i = r.unsqueeze(1)
        r_j = r.unsqueeze(0)

        violation = margin - (r_i - r_j)
        loss_mat = F.relu(violation)

        return loss_mat[mask].mean()

    def _crossview_radius_consistency(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        r1 = self._get_radius(z1)
        r2 = self._get_radius(z2)
        return F.mse_loss(r1, r2)

    def _radial_hier_loss_fallback(self, z: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        r = self._get_radius(z)
        target = self._normalize_depth_to_target_radius(depth)
        return F.mse_loss(r, target)

    def _hier_loss_fallback(
        self,
        z: torch.Tensor,
        depth: torch.Tensor,
        z_view2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss_type = str(getattr(self.cfg, "hierarchy_loss_type", "radial")).lower()
        margin = float(getattr(self.cfg, "hierarchy_margin", 0.05))

        if loss_type == "none":
            return torch.zeros((), device=z.device, dtype=z.dtype)

        if loss_type == "radial":
            return self._radial_hier_loss_fallback(z, depth)

        r = self._get_radius(z)

        if loss_type == "pairwise":
            return self._pairwise_order_loss(r, depth, margin)

        if loss_type == "pairwise_crossview":
            base = self._pairwise_order_loss(r, depth, margin)
            if z_view2 is None:
                return base
            cons = self._crossview_radius_consistency(z, z_view2)
            return base + cons

        raise ValueError(f"Unknown hierarchy_loss_type: {loss_type}")

    def _hier_loss(
            self,
            z: torch.Tensor,
            depth: torch.Tensor,
            z_view2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss_type = str(getattr(self.cfg, "hierarchy_loss_type", "radial")).lower()
        margin = float(getattr(self.cfg, "hierarchy_margin", 0.05))
        loss_impl = str(getattr(self.cfg, "hierarchy_loss_impl", "trainer")).lower()


        if loss_type == "none":
            return torch.zeros((), device=z.device, dtype=z.dtype)

        # =====================================================
        # Route A switch: hierarchy loss implementation
        # =====================================================

        # ---- 1) encoder implementation ----
        if loss_impl == "encoder":
            if hasattr(self.encoder, "compute_hierarchy_loss"):
                try:
                    return self.encoder.compute_hierarchy_loss(
                        z,
                        depth,
                        r_max=self.cfg.r_max,
                        loss_type=loss_type,
                        margin=margin,
                        z_view2=z_view2,
                    )
                except TypeError:
                    # 兼容旧版 encoder
                    try:
                        return self.encoder.compute_hierarchy_loss(
                            z,
                            depth,
                            r_max=self.cfg.r_max,
                        )
                    except TypeError:
                        return self.encoder.compute_hierarchy_loss(z, depth)

            # encoder 不支持时自动回退
            print("[HHGCLTrainer] encoder.compute_hierarchy_loss missing, fallback to trainer impl")
            return self._hier_loss_fallback(z, depth, z_view2=z_view2)

        # ---- 2) trainer implementation ----
        if loss_impl == "trainer":
            return self._hier_loss_fallback(z, depth, z_view2=z_view2)

        raise ValueError(f"Unknown hierarchy_loss_impl: {loss_impl}")

    def _collect_hierarchy_stats(self, z: torch.Tensor, depth: torch.Tensor) -> Dict[str, float]:
        r = self._get_radius(z).detach()
        d = depth.detach().float()

        if r.numel() == 0:
            return {
                "radius_mean": 0.0,
                "radius_std": 0.0,
                "depth_mean": 0.0,
                "depth_std": 0.0,
            }

        return {
            "radius_mean": float(r.mean().item()),
            "radius_std": float(r.std(unbiased=False).item()),
            "depth_mean": float(d.mean().item()) if d.numel() > 0 else 0.0,
            "depth_std": float(d.std(unbiased=False).item()) if d.numel() > 0 else 0.0,
        }

    # =========================================================
    # Training
    # =========================================================

    def fit(
        self,
        x0_hyp: torch.Tensor,
        micro_inc: torch.Tensor,
        macro_inc: torch.Tensor,
        num_micro_he: int,
        num_macro_he: int,
        node_depth: torch.Tensor,
    ) -> torch.Tensor:
        self.encoder.train()

        x0_hyp = x0_hyp.to(self.device)
        micro_inc = micro_inc.to(self.device)
        macro_inc = macro_inc.to(self.device)
        node_depth = node_depth.to(self.device)

        self.train_history = []

        for epoch in range(self.cfg.epochs):
            z_micro = self._encode(x0_hyp, micro_inc, num_micro_he)
            z_macro = self._encode(x0_hyp, macro_inc, num_macro_he)

            loss_cl = self._info_nce(z_micro, z_macro)

            loss_type = str(getattr(self.cfg, "hierarchy_loss_type", "radial")).lower()
            if loss_type == "pairwise_crossview":
                loss_hier_micro = self._hier_loss(z_micro, node_depth, z_view2=z_macro)
                loss_hier_macro = self._hier_loss(z_macro, node_depth, z_view2=z_micro)
            else:
                loss_hier_micro = self._hier_loss(z_micro, node_depth)
                loss_hier_macro = self._hier_loss(z_macro, node_depth)

            loss_hier = loss_hier_micro + loss_hier_macro
            loss = loss_cl + self.cfg.lambda_hier * loss_hier

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            if self.cfg.log_hierarchy_stats:
                stats_micro = self._collect_hierarchy_stats(z_micro, node_depth)
                stats_macro = self._collect_hierarchy_stats(z_macro, node_depth)
            else:
                stats_micro = {}
                stats_macro = {}

            self.train_history.append(
                {
                    "epoch": int(epoch + 1),
                    "loss": float(loss.detach().item()),
                    "loss_cl": float(loss_cl.detach().item()),
                    "loss_hier": float(loss_hier.detach().item()),
                    "loss_hier_micro": float(loss_hier_micro.detach().item()),
                    "loss_hier_macro": float(loss_hier_macro.detach().item()),
                    "hierarchy_loss_type": loss_type,
                    "micro_stats": stats_micro,
                    "macro_stats": stats_macro,
                }
            )

        self.encoder.eval()
        with torch.no_grad():
            z_final = self._encode(x0_hyp, micro_inc, num_micro_he)

        return z_final

    def get_train_history(self) -> List[Dict[str, Any]]:
        return self.train_history