from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Dict, Any, List, Tuple, Optional

import torch
import torch.nn.functional as F

from Core.Common.Logger import logger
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

    # ===== contrastive loss =====
    contrastive_mode: str = "sampled"    # full / sampled
    contrastive_sample_size: int = 2048
    contrastive_num_negatives: int = 255
    contrastive_bidirectional: bool = True

    # ===== Route A: hierarchy loss =====
    hierarchy_loss_type: str = "radial"   # none / radial / pairwise / pairwise_crossview
    hierarchy_margin: float = 0.05

    manifold_name: str = "poincare"          # poincare / hyperboloid / euclidean
    encoder_type: str = "baseline_hhgnn"     # baseline_hhgnn / hhs_encoder_v2
    optimizer_type: str = "adam"             # adam / riemannian_adam
    hierarchy_loss_impl: str = "trainer"     # trainer / encoder

    hidden_dims: Sequence[int] = (128, 128)
    use_layerwise_curvature: bool = False
    layer_curvatures: Sequence[float] = ()

    # ===== sampled pairwise hierarchy loss =====
    pair_sample_size: int = 4096
    pair_adjacent_ratio: float = 0.5
    pair_hard_ratio: float = 0.2
    pair_depth_bins: int = 16
    pair_cross_min_bin_gap: int = 2
    pair_hard_candidate_multiplier: int = 4
    pair_parent_ratio: float = 0.0
    pair_theme_ratio: float = 0.0
    pair_theme_min_bin_gap: int = 1
    pair_theme_max_pairs_per_group: int = 8

    # ===== structure-aware hard mining =====
    hard_mining_mode: str = "mixed"   # mixed / structure_aware
    hard_parent_ratio: float = 0.5
    hard_theme_ratio: float = 0.0
    hard_cross_ratio: float = 0.5
    hard_parent_candidate_multiplier: int = 4
    hard_theme_candidate_multiplier: int = 4
    hard_cross_candidate_multiplier: int = 4
    hard_enable_parent_fallback: bool = True
    hard_enable_theme_fallback: bool = True

    # ===== logging =====
    log_hierarchy_stats: bool = True
    log_sanity_every: int = 10
    sanity_num_buckets: int = 8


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

    def _info_nce_full(self, a_e: torch.Tensor, b_e: torch.Tensor) -> torch.Tensor:
        logits = (a_e @ b_e.T) / self.cfg.temperature
        labels = torch.arange(a_e.size(0), device=a_e.device)
        return F.cross_entropy(logits, labels)

    def _sample_negative_indices(self, n: int, anchors: torch.Tensor, num_negatives: int) -> torch.Tensor:
        device = anchors.device
        if n <= 1 or num_negatives <= 0:
            return torch.empty((anchors.numel(), 0), dtype=torch.long, device=device)

        neg = torch.randint(0, n - 1, (anchors.numel(), num_negatives), device=device)
        anchor_expanded = anchors.unsqueeze(1)
        neg = neg + (neg >= anchor_expanded).long()
        return neg

    def _info_nce_sampled_oneway(self, a_e: torch.Tensor, b_e: torch.Tensor) -> torch.Tensor:
        n = int(a_e.size(0))
        if n <= 1:
            return a_e.new_tensor(0.0)

        sample_size = max(int(getattr(self.cfg, 'contrastive_sample_size', 2048) or 2048), 1)
        num_negatives = max(int(getattr(self.cfg, 'contrastive_num_negatives', 255) or 255), 1)

        if sample_size >= n:
            return self._info_nce_full(a_e, b_e)

        anchors = torch.randperm(n, device=a_e.device)[:sample_size]
        pos = (a_e[anchors] * b_e[anchors]).sum(dim=-1, keepdim=True)

        neg_idx = self._sample_negative_indices(n, anchors, min(num_negatives, max(n - 1, 1)))
        neg = (a_e[anchors].unsqueeze(1) * b_e[neg_idx]).sum(dim=-1)

        logits = torch.cat([pos, neg], dim=1) / self.cfg.temperature
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

    def _info_nce(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # 回切空间后做 contrastive；大图默认走 sampled，避免 N×N logits 直接爆显存。
        a_e = F.normalize(self.manifold.logmap0(a, c=self.cfg.c), dim=-1)
        b_e = F.normalize(self.manifold.logmap0(b, c=self.cfg.c), dim=-1)

        mode = str(getattr(self.cfg, 'contrastive_mode', 'sampled') or 'sampled').lower()
        if mode == 'full':
            return self._info_nce_full(a_e, b_e)

        loss_ab = self._info_nce_sampled_oneway(a_e, b_e)
        if bool(getattr(self.cfg, 'contrastive_bidirectional', True)):
            loss_ba = self._info_nce_sampled_oneway(b_e, a_e)
            return 0.5 * (loss_ab + loss_ba)
        return loss_ab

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

    def _bucketize_depth(self, depth: torch.Tensor) -> torch.Tensor:
        depth = depth.float()
        if depth.numel() == 0:
            return torch.zeros_like(depth, dtype=torch.long)

        dmin = depth.min()
        dmax = depth.max()
        if float((dmax - dmin).abs().item()) < 1e-12:
            return torch.zeros_like(depth, dtype=torch.long)

        num_bins = max(int(getattr(self.cfg, "pair_depth_bins", 16)), 2)
        depth_norm = (depth - dmin) / (dmax - dmin).clamp_min(1e-12)
        bucket = torch.floor(depth_norm * num_bins).long()
        return bucket.clamp_(0, num_bins - 1)

    def _build_bucket_index(self, bucket_ids: torch.Tensor) -> Dict[int, torch.Tensor]:
        bucket_to_indices: Dict[int, torch.Tensor] = {}
        if bucket_ids.numel() == 0:
            return bucket_to_indices

        max_bid = int(bucket_ids.max().item())
        for bid in range(max_bid + 1):
            idx = torch.nonzero(bucket_ids == bid, as_tuple=False).view(-1)
            if idx.numel() > 0:
                bucket_to_indices[bid] = idx
        return bucket_to_indices

    def _sample_bucket_relation_pairs(
        self,
        bucket_to_indices: Dict[int, torch.Tensor],
        relations: List[Tuple[int, int]],
        num_pairs: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_pairs <= 0 or not relations:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        rel_ids = torch.randint(0, len(relations), (num_pairs,), device=device)
        i_list: List[torch.Tensor] = []
        j_list: List[torch.Tensor] = []

        for rel_id in rel_ids.tolist():
            hi_bid, lo_bid = relations[rel_id]
            hi_idx = bucket_to_indices.get(hi_bid)
            lo_idx = bucket_to_indices.get(lo_bid)
            if hi_idx is None or lo_idx is None or hi_idx.numel() == 0 or lo_idx.numel() == 0:
                continue

            i_pick = hi_idx[torch.randint(0, hi_idx.numel(), (1,), device=device)]
            j_pick = lo_idx[torch.randint(0, lo_idx.numel(), (1,), device=device)]
            i_list.append(i_pick)
            j_list.append(j_pick)

        if not i_list:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        return torch.cat(i_list, dim=0), torch.cat(j_list, dim=0)

    def _sample_adjacent_pairs(
        self,
        bucket_ids: torch.Tensor,
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = bucket_ids.device
        bucket_to_indices = self._build_bucket_index(bucket_ids)
        if len(bucket_to_indices) <= 1:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        relations: List[Tuple[int, int]] = []
        valid_bids = sorted(bucket_to_indices.keys())
        for bid in valid_bids:
            if (bid - 1) in bucket_to_indices:
                relations.append((bid, bid - 1))

        return self._sample_bucket_relation_pairs(bucket_to_indices, relations, num_pairs, device)

    def _sample_cross_pairs(
        self,
        bucket_ids: torch.Tensor,
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = bucket_ids.device
        bucket_to_indices = self._build_bucket_index(bucket_ids)
        if len(bucket_to_indices) <= 1:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        min_gap = max(int(getattr(self.cfg, "pair_cross_min_bin_gap", 2)), 1)
        valid_bids = sorted(bucket_to_indices.keys())
        relations: List[Tuple[int, int]] = []

        for hi_bid in valid_bids:
            for lo_bid in valid_bids:
                if hi_bid <= lo_bid:
                    continue
                if (hi_bid - lo_bid) >= min_gap:
                    relations.append((hi_bid, lo_bid))

        if not relations:
            for hi_bid in valid_bids:
                for lo_bid in valid_bids:
                    if hi_bid > lo_bid:
                        relations.append((hi_bid, lo_bid))

        return self._sample_bucket_relation_pairs(bucket_to_indices, relations, num_pairs, device)

    def _sanitize_parent_pairs(
        self,
        parent_pairs: Optional[torch.Tensor],
        depth: torch.Tensor,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if parent_pairs is None:
            return None

        if not isinstance(parent_pairs, torch.Tensor):
            parent_pairs = torch.as_tensor(parent_pairs, dtype=torch.long, device=device)
        else:
            parent_pairs = parent_pairs.to(device=device, dtype=torch.long)

        if parent_pairs.numel() == 0:
            return None

        if parent_pairs.dim() != 2 or parent_pairs.size(-1) != 2:
            parent_pairs = parent_pairs.view(-1, 2)

        n = int(depth.numel())
        valid = (parent_pairs[:, 0] >= 0) & (parent_pairs[:, 0] < n) & (parent_pairs[:, 1] >= 0) & (parent_pairs[:, 1] < n)
        valid &= (parent_pairs[:, 0] != parent_pairs[:, 1])
        parent_pairs = parent_pairs[valid]
        if parent_pairs.numel() == 0:
            return None

        d0 = depth[parent_pairs[:, 0]]
        d1 = depth[parent_pairs[:, 1]]
        hi = torch.where(d0 >= d1, parent_pairs[:, 0], parent_pairs[:, 1])
        lo = torch.where(d0 >= d1, parent_pairs[:, 1], parent_pairs[:, 0])
        valid = depth[hi] > depth[lo]
        if not torch.any(valid):
            return None

        pairs = torch.stack([hi[valid], lo[valid]], dim=1)
        return torch.unique(pairs, dim=0)

    def _sample_parent_pairs(
        self,
        parent_pairs: Optional[torch.Tensor],
        depth: torch.Tensor,
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = depth.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0:
            return empty, empty

        pairs = self._sanitize_parent_pairs(parent_pairs, depth, device)
        if pairs is None or pairs.numel() == 0:
            return empty, empty

        if pairs.size(0) >= num_pairs:
            pick = torch.randperm(pairs.size(0), device=device)[:num_pairs]
        else:
            pick = torch.randint(0, pairs.size(0), (num_pairs,), device=device)
        sampled = pairs[pick]
        return sampled[:, 0], sampled[:, 1]

    def _sample_theme_pairs(
        self,
        depth: torch.Tensor,
        bucket_ids: torch.Tensor,
        theme_group_ids: Optional[List[List[int]]],
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = depth.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0 or not theme_group_ids:
            return empty, empty

        min_gap = max(int(getattr(self.cfg, "pair_theme_min_bin_gap", 1)), 0)
        max_pairs_per_group = max(int(getattr(self.cfg, "pair_theme_max_pairs_per_group", 8)), 1)
        candidates: List[torch.Tensor] = []
        n = int(depth.numel())

        for group in theme_group_ids:
            if not group or len(group) < 2:
                continue
            idx = torch.as_tensor(list(group), dtype=torch.long, device=device)
            valid = (idx >= 0) & (idx < n)
            idx = idx[valid]
            if idx.numel() < 2:
                continue
            idx = torch.unique(idx)
            if idx.numel() < 2:
                continue

            d = depth[idx]
            b = bucket_ids[idx]
            rel = (d[:, None] > d[None, :])
            if min_gap > 0:
                rel = rel & ((b[:, None] - b[None, :]) >= min_gap)
            rel = rel & (~torch.eye(idx.numel(), dtype=torch.bool, device=device))
            pair_pos = torch.nonzero(rel, as_tuple=False)
            if pair_pos.numel() == 0:
                continue

            if pair_pos.size(0) > max_pairs_per_group:
                choose = torch.randperm(pair_pos.size(0), device=device)[:max_pairs_per_group]
                pair_pos = pair_pos[choose]

            hi = idx[pair_pos[:, 0]]
            lo = idx[pair_pos[:, 1]]
            candidates.append(torch.stack([hi, lo], dim=1))

        if not candidates:
            return empty, empty

        cand_pairs = torch.cat(candidates, dim=0)
        cand_pairs = torch.unique(cand_pairs, dim=0)
        if cand_pairs.size(0) >= num_pairs:
            choose = torch.randperm(cand_pairs.size(0), device=device)[:num_pairs]
        else:
            choose = torch.randint(0, cand_pairs.size(0), (num_pairs,), device=device)
        sampled = cand_pairs[choose]
        return sampled[:, 0], sampled[:, 1]

    def _select_hardest_from_candidates(
        self,
        r: torch.Tensor,
        cand_i: torch.Tensor,
        cand_j: torch.Tensor,
        margin: float,
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0 or cand_i.numel() == 0 or cand_j.numel() == 0:
            return empty, empty

        k = min(num_pairs, cand_i.numel(), cand_j.numel())
        if k <= 0:
            return empty, empty

        violations = margin - (r[cand_i] - r[cand_j])
        top_idx = torch.topk(violations, k=k, largest=True).indices
        return cand_i[top_idx], cand_j[top_idx]

    def _sample_cross_hard_pairs(
        self,
        r: torch.Tensor,
        bucket_ids: torch.Tensor,
        margin: float,
        num_pairs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0:
            return empty, empty

        mult = max(int(getattr(self.cfg, "hard_cross_candidate_multiplier", 4)), 1)
        candidate_num = max(num_pairs * mult, num_pairs)
        cand_i, cand_j = self._sample_cross_pairs(bucket_ids, candidate_num)
        return self._select_hardest_from_candidates(r, cand_i, cand_j, margin, num_pairs)

    def _sample_parent_hard_pairs(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        margin: float,
        num_pairs: int,
        parent_pairs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0:
            return empty, empty

        mult = max(int(getattr(self.cfg, "hard_parent_candidate_multiplier", 4)), 1)
        candidate_num = max(num_pairs * mult, num_pairs)
        cand_i, cand_j = self._sample_parent_pairs(parent_pairs, depth, candidate_num)
        return self._select_hardest_from_candidates(r, cand_i, cand_j, margin, num_pairs)

    def _sample_theme_hard_pairs(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        bucket_ids: torch.Tensor,
        margin: float,
        num_pairs: int,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0:
            return empty, empty

        mult = max(int(getattr(self.cfg, "hard_theme_candidate_multiplier", 4)), 1)
        candidate_num = max(num_pairs * mult, num_pairs)
        cand_i, cand_j = self._sample_theme_pairs(depth, bucket_ids, theme_group_ids, candidate_num)
        return self._select_hardest_from_candidates(r, cand_i, cand_j, margin, num_pairs)

    def _sample_hard_pairs_mixed(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        bucket_ids: torch.Tensor,
        margin: float,
        num_pairs: int,
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        if num_pairs <= 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        mult = max(int(getattr(self.cfg, "pair_hard_candidate_multiplier", 4)), 1)
        candidate_num = max(num_pairs * mult, num_pairs)

        source_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        source_pairs.append(self._sample_adjacent_pairs(bucket_ids, max(candidate_num // 3, 1)))
        source_pairs.append(self._sample_cross_pairs(bucket_ids, max(candidate_num // 3, 1)))

        cand_parent_i, cand_parent_j = self._sample_parent_pairs(parent_pairs, depth, max(candidate_num // 6, 1))
        if cand_parent_i.numel() > 0:
            source_pairs.append((cand_parent_i, cand_parent_j))

        cand_theme_i, cand_theme_j = self._sample_theme_pairs(depth, bucket_ids, theme_group_ids, max(candidate_num // 6, 1))
        if cand_theme_i.numel() > 0:
            source_pairs.append((cand_theme_i, cand_theme_j))

        nonempty_sources = [p for p in source_pairs if p[0].numel() > 0]
        if not nonempty_sources:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        cand_i = torch.cat([p[0] for p in nonempty_sources], dim=0)
        cand_j = torch.cat([p[1] for p in nonempty_sources], dim=0)
        return self._select_hardest_from_candidates(r, cand_i, cand_j, margin, num_pairs)

    def _sample_hard_pairs_structure_aware(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        bucket_ids: torch.Tensor,
        margin: float,
        num_pairs: int,
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = r.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        if num_pairs <= 0:
            return empty, empty

        parent_ratio = max(float(getattr(self.cfg, "hard_parent_ratio", 0.5)), 0.0)
        theme_ratio = max(float(getattr(self.cfg, "hard_theme_ratio", 0.0)), 0.0)
        cross_ratio = max(float(getattr(self.cfg, "hard_cross_ratio", 0.5)), 0.0)
        ratio_sum = parent_ratio + theme_ratio + cross_ratio
        if ratio_sum <= 0.0:
            parent_ratio, theme_ratio, cross_ratio = 0.5, 0.0, 0.5
            ratio_sum = 1.0
        parent_ratio /= ratio_sum
        theme_ratio /= ratio_sum
        cross_ratio /= ratio_sum

        target_parent = int(num_pairs * parent_ratio)
        target_theme = int(num_pairs * theme_ratio)
        target_cross = max(num_pairs - target_parent - target_theme, 0)

        parent_i, parent_j = self._sample_parent_hard_pairs(
            r, depth, margin, target_parent, parent_pairs=parent_pairs
        )
        deficit_parent = max(target_parent - int(parent_i.numel()), 0)

        theme_i, theme_j = self._sample_theme_hard_pairs(
            r, depth, bucket_ids, margin, target_theme, theme_group_ids=theme_group_ids
        )
        deficit_theme = max(target_theme - int(theme_i.numel()), 0)

        if bool(getattr(self.cfg, "hard_enable_parent_fallback", True)):
            target_cross += deficit_parent
        if bool(getattr(self.cfg, "hard_enable_theme_fallback", True)):
            target_cross += deficit_theme

        cross_i, cross_j = self._sample_cross_hard_pairs(
            r, bucket_ids, margin, target_cross
        )

        hard_i = torch.cat([x for x in [parent_i, theme_i, cross_i] if x.numel() > 0], dim=0) if (parent_i.numel() > 0 or theme_i.numel() > 0 or cross_i.numel() > 0) else empty
        hard_j = torch.cat([x for x in [parent_j, theme_j, cross_j] if x.numel() > 0], dim=0) if (parent_j.numel() > 0 or theme_j.numel() > 0 or cross_j.numel() > 0) else empty

        self._last_hard_sampling_breakdown = {
            'hard_parent': int(parent_i.numel()),
            'hard_theme': int(theme_i.numel()),
            'hard_cross': int(cross_i.numel()),
        }
        return hard_i, hard_j

    def _sample_hard_pairs(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        bucket_ids: torch.Tensor,
        margin: float,
        num_pairs: int,
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = str(getattr(self.cfg, "hard_mining_mode", "mixed") or "mixed").lower()
        self._last_hard_sampling_breakdown = {
            'hard_parent': 0,
            'hard_theme': 0,
            'hard_cross': 0,
        }
        if mode == "structure_aware":
            return self._sample_hard_pairs_structure_aware(
                r,
                depth,
                bucket_ids,
                margin,
                num_pairs,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )
        return self._sample_hard_pairs_mixed(
            r,
            depth,
            bucket_ids,
            margin,
            num_pairs,
            parent_pairs=parent_pairs,
            theme_group_ids=theme_group_ids,
        )

    def _sample_mixed_pair_indices(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        margin: float,
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if depth.numel() <= 1:
            empty = torch.empty(0, dtype=torch.long, device=depth.device)
            return empty, empty

        total_pairs = max(int(getattr(self.cfg, "pair_sample_size", 4096)), 1)
        bucket_ids = self._bucketize_depth(depth)

        adj_ratio = float(getattr(self.cfg, "pair_adjacent_ratio", 0.5))
        hard_ratio = float(getattr(self.cfg, "pair_hard_ratio", 0.2))
        parent_ratio = float(getattr(self.cfg, "pair_parent_ratio", 0.0))
        theme_ratio = float(getattr(self.cfg, "pair_theme_ratio", 0.0))

        adj_ratio = min(max(adj_ratio, 0.0), 1.0)
        hard_ratio = min(max(hard_ratio, 0.0), 1.0)
        parent_ratio = min(max(parent_ratio, 0.0), 1.0)
        theme_ratio = min(max(theme_ratio, 0.0), 1.0)

        ratios = [adj_ratio, hard_ratio, parent_ratio, theme_ratio]
        ratio_sum = sum(ratios)
        if ratio_sum > 1.0:
            adj_ratio, hard_ratio, parent_ratio, theme_ratio = [x / ratio_sum for x in ratios]

        num_adj = int(total_pairs * adj_ratio)
        num_hard = int(total_pairs * hard_ratio)
        num_parent = int(total_pairs * parent_ratio)
        num_theme = int(total_pairs * theme_ratio)
        num_cross = max(total_pairs - num_adj - num_hard - num_parent - num_theme, 0)

        adj_i, adj_j = self._sample_adjacent_pairs(bucket_ids, num_adj)
        cross_i, cross_j = self._sample_cross_pairs(bucket_ids, num_cross)
        parent_i, parent_j = self._sample_parent_pairs(parent_pairs, depth, num_parent)
        theme_i, theme_j = self._sample_theme_pairs(depth, bucket_ids, theme_group_ids, num_theme)
        hard_i, hard_j = self._sample_hard_pairs(
            r,
            depth,
            bucket_ids,
            margin,
            num_hard,
            parent_pairs=parent_pairs,
            theme_group_ids=theme_group_ids,
        )

        pair_i = torch.cat([x for x in [adj_i, cross_i, parent_i, theme_i, hard_i] if x.numel() > 0], dim=0)
        pair_j = torch.cat([x for x in [adj_j, cross_j, parent_j, theme_j, hard_j] if x.numel() > 0], dim=0)

        hard_breakdown = dict(getattr(self, '_last_hard_sampling_breakdown', {}) or {})
        self._last_pair_sampling_stats = {
            'total_pairs_target': int(total_pairs),
            'adjacent': int(adj_i.numel()),
            'cross': int(cross_i.numel()),
            'parent': int(parent_i.numel()),
            'theme': int(theme_i.numel()),
            'hard': int(hard_i.numel()),
            'hard_parent': int(hard_breakdown.get('hard_parent', 0)),
            'hard_theme': int(hard_breakdown.get('hard_theme', 0)),
            'hard_cross': int(hard_breakdown.get('hard_cross', 0)),
            'hard_mode': str(getattr(self.cfg, 'hard_mining_mode', 'mixed') or 'mixed').lower(),
            'total_sampled': int(pair_i.numel()),
        }

        if pair_i.numel() == 0:
            # 极端情况下回退到随机排序对，但仍保持 O(K) 采样，不构造 N×N
            n = depth.numel()
            k = min(total_pairs, max(n * 2, 1))
            idx_a = torch.randint(0, n, (k,), device=depth.device)
            idx_b = torch.randint(0, n, (k,), device=depth.device)
            valid = depth[idx_a] > depth[idx_b]
            if torch.any(valid):
                return idx_a[valid], idx_b[valid]
            empty = torch.empty(0, dtype=torch.long, device=depth.device)
            return empty, empty

        return pair_i, pair_j

    def _pairwise_order_loss(
        self,
        r: torch.Tensor,
        depth: torch.Tensor,
        margin: float,
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        """
        sampled fallback:
        若 depth_i > depth_j，则希望 r_i >= r_j + margin

        这里不再构造 [N, N] 全量 pair 矩阵，而是进行混合采样：
            1) 相邻层 pairs
            2) 跨层 pairs
            3) hard pairs（从候选池中选 violation 最大的）
        """
        depth = depth.float()

        if depth.numel() <= 1:
            return torch.zeros((), device=r.device, dtype=r.dtype)

        pair_i, pair_j = self._sample_mixed_pair_indices(
            r,
            depth,
            margin,
            parent_pairs=parent_pairs,
            theme_group_ids=theme_group_ids,
        )
        if pair_i.numel() == 0:
            return torch.zeros((), device=r.device, dtype=r.dtype)

        violation = margin - (r[pair_i] - r[pair_j])
        return F.relu(violation).mean()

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
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        loss_type = str(getattr(self.cfg, "hierarchy_loss_type", "radial")).lower()
        margin = float(getattr(self.cfg, "hierarchy_margin", 0.05))

        if loss_type == "none":
            return torch.zeros((), device=z.device, dtype=z.dtype)

        if loss_type == "radial":
            return self._radial_hier_loss_fallback(z, depth)

        r = self._get_radius(z)

        if loss_type == "pairwise":
            return self._pairwise_order_loss(
                r,
                depth,
                margin,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )

        if loss_type == "pairwise_crossview":
            base = self._pairwise_order_loss(
                r,
                depth,
                margin,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )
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
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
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
                        parent_pairs=parent_pairs,
                        theme_group_ids=theme_group_ids,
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
            return self._hier_loss_fallback(
                z,
                depth,
                z_view2=z_view2,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )

        # ---- 2) trainer implementation ----
        if loss_impl == "trainer":
            return self._hier_loss_fallback(
                z,
                depth,
                z_view2=z_view2,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )

        raise ValueError(f"Unknown hierarchy_loss_impl: {loss_impl}")

    def _pearson_corr(self, x: torch.Tensor, y: torch.Tensor) -> float:
        if x.numel() < 2 or y.numel() < 2:
            return 0.0
        x = x.float()
        y = y.float()
        x = x - x.mean()
        y = y - y.mean()
        denom = x.norm() * y.norm()
        if float(denom.item()) < 1e-12:
            return 0.0
        return float((x * y).sum().item() / denom.item())

    def _monotonic_ratio(self, values: List[float]) -> float:
        if len(values) <= 1:
            return 1.0
        good = 0
        total = 0
        for a, b in zip(values[:-1], values[1:]):
            total += 1
            if b >= a:
                good += 1
        return float(good / max(total, 1))

    def _build_sanity_bucket_rows(self, z: torch.Tensor, depth: torch.Tensor) -> List[Dict[str, float]]:
        r = self._get_radius(z).detach()
        bucket_ids = self._bucketize_depth(depth.detach())
        rows: List[Dict[str, float]] = []
        if r.numel() == 0 or bucket_ids.numel() == 0:
            return rows

        max_bid = int(bucket_ids.max().item()) if bucket_ids.numel() > 0 else -1
        for bid in range(max_bid + 1):
            idx = torch.where(bucket_ids == bid)[0]
            if idx.numel() == 0:
                continue
            d = depth[idx].detach().float()
            rr = r[idx].detach().float()
            rows.append({
                'bucket': int(bid),
                'size': int(idx.numel()),
                'depth_min': float(d.min().item()),
                'depth_max': float(d.max().item()),
                'depth_mean': float(d.mean().item()),
                'radius_mean': float(rr.mean().item()),
                'radius_std': float(rr.std(unbiased=False).item()) if rr.numel() > 1 else 0.0,
            })
        return rows

    def _summarize_sanity_rows(self, rows: List[Dict[str, float]]) -> Tuple[float, float]:
        if not rows:
            return 0.0, 1.0
        depth_means = torch.tensor([row['depth_mean'] for row in rows], dtype=torch.float32)
        radius_means = torch.tensor([row['radius_mean'] for row in rows], dtype=torch.float32)
        corr = self._pearson_corr(depth_means, radius_means)
        mono = self._monotonic_ratio([row['radius_mean'] for row in rows])
        return corr, mono

    def _maybe_log_hierarchy_sanity(
        self,
        epoch: int,
        z_micro: torch.Tensor,
        z_macro: torch.Tensor,
        depth: torch.Tensor,
    ) -> Dict[str, Any]:
        log_every = max(int(getattr(self.cfg, 'log_sanity_every', 10)), 1)
        if epoch % log_every != 0:
            return {}

        micro_rows = self._build_sanity_bucket_rows(z_micro, depth)
        macro_rows = self._build_sanity_bucket_rows(z_macro, depth)
        micro_corr, micro_mono = self._summarize_sanity_rows(micro_rows)
        macro_corr, macro_mono = self._summarize_sanity_rows(macro_rows)

        # logger.info(
        #     f"[HHGCLTrainer][SANITY] epoch={epoch} "
        #     f"micro_corr={micro_corr:.4f} micro_mono={micro_mono:.4f} "
        #     f"macro_corr={macro_corr:.4f} macro_mono={macro_mono:.4f}"
        # )

        # for prefix, rows in (("micro", micro_rows), ("macro", macro_rows)):
        #     for row in rows:
        #         logger.info(
        #             f"[HHGCLTrainer][SANITY] {prefix}[b{row['bucket']}] size={row['size']} "
        #             f"depth=({row['depth_min']:.4f},{row['depth_max']:.4f}) "
        #             f"dmean={row['depth_mean']:.4f} "
        #             f"rmean={row['radius_mean']:.4f} rstd={row['radius_std']:.4f}"
        #         )

        return {
            'micro_corr': float(micro_corr),
            'micro_mono': float(micro_mono),
            'macro_corr': float(macro_corr),
            'macro_mono': float(macro_mono),
            'micro_rows': micro_rows,
            'macro_rows': macro_rows,
        }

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
        parent_pairs: Optional[torch.Tensor] = None,
        theme_group_ids: Optional[List[List[int]]] = None,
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
                loss_hier_micro = self._hier_loss(
                    z_micro,
                    node_depth,
                    z_view2=z_macro,
                    parent_pairs=parent_pairs,
                    theme_group_ids=theme_group_ids,
                )
                loss_hier_macro = self._hier_loss(
                    z_macro,
                    node_depth,
                    z_view2=z_micro,
                    parent_pairs=parent_pairs,
                    theme_group_ids=theme_group_ids,
                )
            else:
                loss_hier_micro = self._hier_loss(
                    z_micro,
                    node_depth,
                    parent_pairs=parent_pairs,
                    theme_group_ids=theme_group_ids,
                )
                loss_hier_macro = self._hier_loss(
                    z_macro,
                    node_depth,
                    parent_pairs=parent_pairs,
                    theme_group_ids=theme_group_ids,
                )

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

            sanity_stats = self._maybe_log_hierarchy_sanity(epoch + 1, z_micro, z_macro, node_depth)
            pair_sampling_stats = dict(getattr(self, '_last_pair_sampling_stats', {}) or {})
            # if pair_sampling_stats and ((epoch + 1) % max(int(getattr(self.cfg, 'log_sanity_every', 10)), 1) == 0):
            #     logger.info(
            #         '[HHGCLTrainer][PAIR-SAMPLER] '
            #         f"epoch={epoch + 1} target={pair_sampling_stats.get('total_pairs_target', 0)} "
            #         f"sampled={pair_sampling_stats.get('total_sampled', 0)} "
            #         f"adj={pair_sampling_stats.get('adjacent', 0)} "
            #         f"cross={pair_sampling_stats.get('cross', 0)} "
            #         f"parent={pair_sampling_stats.get('parent', 0)} "
            #         f"theme={pair_sampling_stats.get('theme', 0)} "
            #         f"hard={pair_sampling_stats.get('hard', 0)} "
            #         f"hard_mode={pair_sampling_stats.get('hard_mode', 'mixed')} "
            #         f"hard_parent={pair_sampling_stats.get('hard_parent', 0)} "
            #         f"hard_theme={pair_sampling_stats.get('hard_theme', 0)} "
            #         f"hard_cross={pair_sampling_stats.get('hard_cross', 0)}"
            #     )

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
                    "sanity": sanity_stats,
                    "pair_sampling_stats": pair_sampling_stats,
                }
            )

        self.encoder.eval()
        with torch.no_grad():
            z_final = self._encode(x0_hyp, micro_inc, num_micro_he)

        return z_final

    def get_train_history(self) -> List[Dict[str, Any]]:
        return self.train_history
