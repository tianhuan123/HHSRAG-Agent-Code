# Core/HyperGraph/hypergraph_builder.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Set, Optional
from collections import defaultdict
import hashlib
import math

import numpy as np
import torch

from Core.Common.Logger import logger

try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


@dataclass
class HyperGraphData:
    # 节点（实体）
    node_ids: List[str]
    node_text: Dict[str, str]
    node_depth: Dict[str, float]

    # incidence: [N_nonzero, 2]，每行是 (node_i, hyperedge_i)
    micro_incidence: torch.LongTensor
    macro_incidence: torch.LongTensor

    num_micro_he: int
    num_macro_he: int

    # 额外保留，便于 debug / 分析
    micro_hyperedges: List[List[str]] = field(default_factory=list)
    macro_hyperedges: List[List[str]] = field(default_factory=list)

    macro_metadata: List[Dict[str, Any]] = field(default_factory=list)
    depth_metadata: Dict[str, Any] = field(default_factory=dict)

    # ===== Route B retrieval metadata =====
    chunk_to_micro_he_ids: Dict[str, List[str]] = field(default_factory=dict)
    micro_he_to_chunks: Dict[str, List[str]] = field(default_factory=dict)

    entity_to_micro_he_ids: Dict[str, List[str]] = field(default_factory=dict)

    theme_hyperedges: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    theme_to_chunks: Dict[str, List[str]] = field(default_factory=dict)
    chunk_to_theme_ids: Dict[str, List[str]] = field(default_factory=dict)

    chunk_to_entities: Dict[str, List[str]] = field(default_factory=dict)


class HyperGraphBuilder:
    """
    路线 A 版 HyperGraphBuilder

    支持：
      - micro: 每个 chunk 一个超边（实体共现）
      - macro:
          hash     -> 原始 hash bucket
          tree     -> TreeGraphHhs.export_parent_to_chunks()
          semantic -> chunk embedding 聚类（若可用）
          hybrid   -> tree parent + optional semantic split
      - node_depth:
          zero / tree / df / hybrid
    """

    def __init__(
        self,
        entity_to_chunk_keys: Dict[str, Set[str]],
        chunk_entities: Dict[str, List[str]],
        cfg=None,
        graph_instance: Optional[object] = None,
        chunk_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.entity_to_chunk_keys = entity_to_chunk_keys or {}
        self.chunk_entities = chunk_entities or {}
        self.cfg = cfg
        self.g = graph_instance
        self.chunk_embeddings = chunk_embeddings or {}

        # 路线 A 配置
        self.macro_type = str(getattr(self.cfg, "hhs_macro_type", "hash")).lower()
        self.node_depth_type = str(getattr(self.cfg, "hhs_node_depth_type", "zero")).lower()

        self.macro_cluster_k = int(getattr(self.cfg, "hhs_macro_cluster_k", 16))
        self.macro_min_chunks = int(getattr(self.cfg, "hhs_macro_min_chunks", 2))

        self.depth_alpha = float(getattr(self.cfg, "hhs_depth_alpha", 0.5))
        self.depth_beta = float(getattr(self.cfg, "hhs_depth_beta", 0.5))

    # =========================================================
    # 主入口
    # =========================================================

    async def build_micro_macro_hypergraph(self) -> HyperGraphData:
        logger.info(
            f"[RouteB][HyperGraphBuilder] start "
            f"macro_type={self.macro_type} "
            f"node_depth_type={self.node_depth_type} "
            f"num_chunks={len(self.chunk_entities)} "
            f"num_entities={len(self.entity_to_chunk_keys)}"
        )

        logger.info(
            f"[RouteB][HyperGraphBuilder] tree signals "
            f"parent_count={len(self._safe_export_parent_to_chunks(self.g))} "
            f"layer_count={len(self._safe_export_chunk_to_layer(self.g))}"
        )
        # -------- 1) node set（实体）--------
        entity_set: Set[str] = set()
        for ents in self.chunk_entities.values():
            for e in ents:
                es = str(e).strip()
                if es:
                    entity_set.add(es)

        for e in self.entity_to_chunk_keys.keys():
            es = str(e).strip()
            if es:
                entity_set.add(es)

        node_ids = sorted(entity_set)
        node2i = {n: i for i, n in enumerate(node_ids)}

        # -------- 2) micro hyperedges：每个 chunk 一个超边 --------
        (
            micro_hyperedges,
            chunk_to_micro_he_ids,
            micro_he_to_chunks,
            entity_to_micro_he_ids,
        ) = self._build_micro_hyperedges_with_metadata()
        logger.info(
            f"[RouteB][HyperGraphBuilder] micro metadata "
            f"num_micro_he={len(micro_hyperedges)} "
            f"chunk_to_micro_he_ids={len(chunk_to_micro_he_ids)} "
            f"micro_he_to_chunks={len(micro_he_to_chunks)} "
            f"entity_to_micro_he_ids={len(entity_to_micro_he_ids)}"
        )

        logger.info(
            f"[RouteB][HyperGraphBuilder] micro samples "
            f"chunk_to_micro={list(chunk_to_micro_he_ids.items())[:3]} "
            f"micro_to_chunks={list(micro_he_to_chunks.items())[:3]} "
            f"entity_to_micro={list(entity_to_micro_he_ids.items())[:3]}"
        )
        micro_inc, num_micro_he = self._hyperedges_to_incidence(node2i, micro_hyperedges)
        logger.info(
            f"[RouteB][HyperGraphBuilder] micro built "
            f"num_micro_he={num_micro_he} "
            f"sample_micro_sizes={[len(x) for x in micro_hyperedges[:5]]}"
        )

        # -------- 3) macro hyperedges --------
        macro_hyperedges, macro_metadata = self.build_macro_hyperedges(
            macro_type=self.macro_type,
            chunk_entities=self.chunk_entities,
            entity_to_chunk_keys=self.entity_to_chunk_keys,
            tree_helper=self.g,
            chunk_embeddings=self.chunk_embeddings,
        )
        macro_inc, num_macro_he = self._hyperedges_to_incidence(node2i, macro_hyperedges)
        logger.info(
            f"[RouteB][HyperGraphBuilder] macro built "
            f"num_macro_he={num_macro_he} "
            f"sample_macro_sizes={[len(x) for x in macro_hyperedges[:5]]}"
        )
        logger.info(
            f"[RouteB][HyperGraphBuilder] macro metadata sample="
            f"{macro_metadata[:3]}"
        )

        # -------- 3.5) Route B: theme metadata --------
        theme_hyperedges, theme_to_chunks, chunk_to_theme_ids = self._build_theme_metadata_from_macro(
            macro_hyperedges,
            macro_metadata,
        )
        logger.info(
            f"[RouteB][HyperGraphBuilder] theme metadata "
            f"num_macro_he={len(macro_hyperedges)} "
            f"num_theme_hyperedges={len(theme_hyperedges)} "
            f"theme_to_chunks={len(theme_to_chunks)} "
            f"chunk_to_theme_ids={len(chunk_to_theme_ids)}"
        )

        logger.info(
            f"[RouteB][HyperGraphBuilder] theme samples "
            f"theme_ids={list(theme_hyperedges.keys())[:5]} "
            f"theme_to_chunks={list(theme_to_chunks.items())[:3]} "
            f"chunk_to_theme={list(chunk_to_theme_ids.items())[:3]}"
        )

        # -------- 4) node_text / node_depth --------
        node_text = {n: n for n in node_ids}

        entity_df = self._compute_entity_df(self.entity_to_chunk_keys)
        total_chunks = max(len(self.chunk_entities), 1)

        node_depth, depth_metadata = self.build_node_depth(
            node_depth_type=self.node_depth_type,
            entity_to_chunk_keys=self.entity_to_chunk_keys,
            entity_df=entity_df,
            total_chunks=total_chunks,
            tree_helper=self.g,
            alpha=self.depth_alpha,
            beta=self.depth_beta,
        )

        for n in node_ids:
            node_depth.setdefault(n, 0.0)
        logger.info(
            f"[RouteB][HyperGraphBuilder] depth ready "
            f"depth_metadata={depth_metadata}"
        )
        logger.info(
            f"[RouteB][HyperGraphBuilder] depth_stats={self.summarize_depth_stats(node_depth)}"
        )

        logger.info(
            f"[RouteB][HyperGraphBuilder][SUMMARY] "
            f"num_nodes={len(node_ids)} "
            f"num_micro_he={num_micro_he} "
            f"num_macro_he={num_macro_he}"
        )

        logger.info(
            f"[RouteB][HyperGraphBuilder][SUMMARY] "
            f"chunk_to_micro_he_ids={len(chunk_to_micro_he_ids) if 'chunk_to_micro_he_ids' in locals() else 'N/A'} "
            f"micro_he_to_chunks={len(micro_he_to_chunks) if 'micro_he_to_chunks' in locals() else 'N/A'} "
            f"entity_to_micro_he_ids={len(entity_to_micro_he_ids) if 'entity_to_micro_he_ids' in locals() else 'N/A'} "
            f"theme_hyperedges={len(theme_hyperedges) if 'theme_hyperedges' in locals() else 'N/A'} "
            f"theme_to_chunks={len(theme_to_chunks) if 'theme_to_chunks' in locals() else 'N/A'} "
            f"chunk_to_theme_ids={len(chunk_to_theme_ids) if 'chunk_to_theme_ids' in locals() else 'N/A'} "
            f"chunk_to_entities={len(self.chunk_entities)}"
        )

        return HyperGraphData(
            node_ids=node_ids,
            node_text=node_text,
            node_depth=node_depth,
            micro_incidence=micro_inc,
            macro_incidence=macro_inc,
            num_micro_he=num_micro_he,
            num_macro_he=num_macro_he,
            micro_hyperedges=micro_hyperedges,
            macro_hyperedges=macro_hyperedges,
            macro_metadata=macro_metadata,
            depth_metadata=depth_metadata,

            # ===== Route B =====
            chunk_to_micro_he_ids=chunk_to_micro_he_ids,
            micro_he_to_chunks=micro_he_to_chunks,
            entity_to_micro_he_ids=entity_to_micro_he_ids,
            theme_hyperedges=theme_hyperedges,
            theme_to_chunks=theme_to_chunks,
            chunk_to_theme_ids=chunk_to_theme_ids,
            chunk_to_entities={str(k): [str(x) for x in v] for k, v in self.chunk_entities.items()},
        )


    # =========================================================
    # micro hypergraph
    # =========================================================

    def _build_micro_hyperedges(self) -> List[List[str]]:
        hyperedges: List[List[str]] = []
        for _, ents in self.chunk_entities.items():
            uniq = self._uniq_clean_entities(ents)
            if len(uniq) >= 2:
                hyperedges.append(uniq)
        return hyperedges

    # =========================================================
    # macro hypergraph
    # =========================================================

    def build_macro_hyperedges(
        self,
        *,
        macro_type: str,
        chunk_entities: Dict[str, List[str]],
        entity_to_chunk_keys: Dict[str, Set[str]],
        tree_helper: Optional[object] = None,
        chunk_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        macro_type = (macro_type or "hash").lower()

        if macro_type == "hash":
            return self._build_macro_hash(chunk_entities)

        if macro_type == "tree":
            return self._build_macro_tree(chunk_entities, tree_helper)

        if macro_type == "semantic":
            return self._build_macro_semantic(chunk_entities, chunk_embeddings)

        if macro_type == "hybrid":
            return self._build_macro_hybrid(chunk_entities, tree_helper, chunk_embeddings)

        raise ValueError(f"[HyperGraphBuilder] unknown macro_type={macro_type}")

    @staticmethod
    def _stable_bucket(chunk_key: str, n_buckets: int) -> int:
        h = hashlib.md5(chunk_key.encode("utf-8")).hexdigest()
        return int(h[:8], 16) % max(1, n_buckets)

    def _build_macro_hash(
        self,
        chunk_entities: Dict[str, List[str]],
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        n_chunks = max(1, len(chunk_entities))
        n_buckets = int(getattr(self.cfg, "hhs_macro_buckets", 0) or int(n_chunks ** 0.5))
        n_buckets = max(2, min(n_buckets, n_chunks))

        bucket_entities: Dict[int, Set[str]] = {b: set() for b in range(n_buckets)}
        bucket_chunks: Dict[int, List[str]] = defaultdict(list)

        for ck, ents in chunk_entities.items():
            b = self._stable_bucket(str(ck), n_buckets)
            bucket_chunks[b].append(str(ck))
            for e in ents:
                es = str(e).strip()
                if es:
                    bucket_entities[b].add(es)

        macro_hyperedges: List[List[str]] = []
        macro_metadata: List[Dict[str, Any]] = []

        for b in range(n_buckets):
            ents = sorted(bucket_entities[b])
            if len(ents) < 2:
                continue

            macro_hyperedges.append(ents)
            macro_metadata.append(
                {
                    "macro_type": "hash",
                    "bucket_id": b,
                    "chunk_keys": bucket_chunks.get(b, []),
                    "num_chunks": len(bucket_chunks.get(b, [])),
                    "num_entities": len(ents),
                }
            )

        return macro_hyperedges, macro_metadata

    def _build_macro_tree(
        self,
        chunk_entities: Dict[str, List[str]],
        tree_helper: Optional[object],
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        parent_to_chunks = self._safe_export_parent_to_chunks(tree_helper)

        # 若 tree 信号为空，回退到 hash
        if not parent_to_chunks:
            return self._build_macro_hash(chunk_entities)

        macro_hyperedges: List[List[str]] = []
        macro_metadata: List[Dict[str, Any]] = []

        for parent_id, chunk_keys in parent_to_chunks.items():
            if len(chunk_keys) < self.macro_min_chunks:
                continue

            ent_set = set()
            valid_chunks = []

            for ck in chunk_keys:
                ck = str(ck)
                if ck not in chunk_entities:
                    continue
                valid_chunks.append(ck)
                ent_set.update(self._uniq_clean_entities(chunk_entities.get(ck, [])))

            ents = sorted(ent_set)
            if len(ents) < 2:
                continue

            macro_hyperedges.append(ents)
            macro_metadata.append(
                {
                    "macro_type": "tree",
                    "parent_id": int(parent_id),
                    "chunk_keys": valid_chunks,
                    "num_chunks": len(valid_chunks),
                    "num_entities": len(ents),
                }
            )

        if not macro_hyperedges:
            return self._build_macro_hash(chunk_entities)

        return macro_hyperedges, macro_metadata

    def _build_macro_semantic(
        self,
        chunk_entities: Dict[str, List[str]],
        chunk_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        chunk_embeddings = chunk_embeddings or {}

        if (not SKLEARN_AVAILABLE) or (not chunk_embeddings):
            return self._build_macro_hash(chunk_entities)

        chunk_keys = [ck for ck in chunk_entities.keys() if ck in chunk_embeddings]
        if len(chunk_keys) < 2:
            return self._build_macro_hash(chunk_entities)

        X = []
        kept_chunk_keys = []
        for ck in chunk_keys:
            vec = np.asarray(chunk_embeddings[ck], dtype=np.float32)
            if vec.ndim != 1:
                continue
            X.append(vec)
            kept_chunk_keys.append(ck)

        if len(X) < 2:
            return self._build_macro_hash(chunk_entities)

        X = np.stack(X, axis=0)
        n_clusters = max(1, min(self.macro_cluster_k, len(kept_chunk_keys)))

        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            labels = kmeans.fit_predict(X)
        except Exception:
            return self._build_macro_hash(chunk_entities)

        cluster_to_ents: Dict[int, Set[str]] = defaultdict(set)
        cluster_to_chunks: Dict[int, List[str]] = defaultdict(list)

        for ck, cid in zip(kept_chunk_keys, labels):
            cid = int(cid)
            cluster_to_chunks[cid].append(ck)
            cluster_to_ents[cid].update(self._uniq_clean_entities(chunk_entities.get(ck, [])))

        macro_hyperedges: List[List[str]] = []
        macro_metadata: List[Dict[str, Any]] = []

        for cid, ent_set in cluster_to_ents.items():
            ents = sorted(ent_set)
            if len(ents) < 2:
                continue

            macro_hyperedges.append(ents)
            macro_metadata.append(
                {
                    "macro_type": "semantic",
                    "cluster_id": cid,
                    "chunk_keys": cluster_to_chunks.get(cid, []),
                    "num_chunks": len(cluster_to_chunks.get(cid, [])),
                    "num_entities": len(ents),
                }
            )

        if not macro_hyperedges:
            return self._build_macro_hash(chunk_entities)

        return macro_hyperedges, macro_metadata

    def _build_macro_hybrid(
        self,
        chunk_entities: Dict[str, List[str]],
        tree_helper: Optional[object],
        chunk_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        parent_to_chunks = self._safe_export_parent_to_chunks(tree_helper)

        if not parent_to_chunks:
            return self._build_macro_semantic(chunk_entities, chunk_embeddings)

        chunk_embeddings = chunk_embeddings or {}
        macro_hyperedges: List[List[str]] = []
        macro_metadata: List[Dict[str, Any]] = []

        for parent_id, raw_chunk_keys in parent_to_chunks.items():
            chunk_keys = [str(ck) for ck in raw_chunk_keys if str(ck) in chunk_entities]
            if len(chunk_keys) < self.macro_min_chunks:
                continue

            # 小 parent 直接 merge
            if (len(chunk_keys) <= 4) or (not SKLEARN_AVAILABLE):
                ent_set = set()
                for ck in chunk_keys:
                    ent_set.update(self._uniq_clean_entities(chunk_entities.get(ck, [])))

                ents = sorted(ent_set)
                if len(ents) >= 2:
                    macro_hyperedges.append(ents)
                    macro_metadata.append(
                        {
                            "macro_type": "hybrid_parent_merge",
                            "parent_id": int(parent_id),
                            "chunk_keys": chunk_keys,
                            "num_chunks": len(chunk_keys),
                            "num_entities": len(ents),
                        }
                    )
                continue

            # 大 parent 且有 embedding，则 parent 内再聚一次
            sub_chunk_keys = [ck for ck in chunk_keys if ck in chunk_embeddings]
            if len(sub_chunk_keys) < 2:
                ent_set = set()
                for ck in chunk_keys:
                    ent_set.update(self._uniq_clean_entities(chunk_entities.get(ck, [])))
                ents = sorted(ent_set)
                if len(ents) >= 2:
                    macro_hyperedges.append(ents)
                    macro_metadata.append(
                        {
                            "macro_type": "hybrid_parent_merge_fallback",
                            "parent_id": int(parent_id),
                            "chunk_keys": chunk_keys,
                            "num_chunks": len(chunk_keys),
                            "num_entities": len(ents),
                        }
                    )
                continue

            X = []
            kept = []
            for ck in sub_chunk_keys:
                vec = np.asarray(chunk_embeddings[ck], dtype=np.float32)
                if vec.ndim != 1:
                    continue
                X.append(vec)
                kept.append(ck)

            if len(X) < 2:
                continue

            X = np.stack(X, axis=0)
            local_k = max(1, min(2, len(kept)))

            try:
                kmeans = KMeans(n_clusters=local_k, random_state=42)
                labels = kmeans.fit_predict(X)
            except Exception:
                labels = np.zeros((len(kept),), dtype=np.int64)

            local_cluster_to_chunks: Dict[int, List[str]] = defaultdict(list)
            local_cluster_to_ents: Dict[int, Set[str]] = defaultdict(set)

            for ck, cid in zip(kept, labels):
                cid = int(cid)
                local_cluster_to_chunks[cid].append(ck)
                local_cluster_to_ents[cid].update(self._uniq_clean_entities(chunk_entities.get(ck, [])))

            for cid, ent_set in local_cluster_to_ents.items():
                ents = sorted(ent_set)
                if len(ents) < 2:
                    continue

                cks = local_cluster_to_chunks.get(cid, [])
                macro_hyperedges.append(ents)
                macro_metadata.append(
                    {
                        "macro_type": "hybrid_parent_semantic",
                        "parent_id": int(parent_id),
                        "local_cluster_id": cid,
                        "chunk_keys": cks,
                        "num_chunks": len(cks),
                        "num_entities": len(ents),
                    }
                )

        if not macro_hyperedges:
            return self._build_macro_tree(chunk_entities, tree_helper)

        return macro_hyperedges, macro_metadata

    # =========================================================
    # node depth
    # =========================================================

    def build_node_depth(
        self,
        *,
        node_depth_type: str,
        entity_to_chunk_keys: Dict[str, Set[str]],
        entity_df: Dict[str, int],
        total_chunks: int,
        tree_helper: Optional[object] = None,
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        node_depth_type = (node_depth_type or "zero").lower()

        if node_depth_type == "zero":
            return self._build_depth_zero(entity_to_chunk_keys)

        if node_depth_type == "tree":
            return self._build_depth_tree(entity_to_chunk_keys, tree_helper)

        if node_depth_type == "df":
            return self._build_depth_df(entity_df, total_chunks)

        if node_depth_type == "hybrid":
            tree_depth, tree_meta = self._build_depth_tree(entity_to_chunk_keys, tree_helper)
            df_depth, df_meta = self._build_depth_df(entity_df, total_chunks)
            depth, hybrid_meta = self._build_depth_hybrid(
                tree_depth=tree_depth,
                df_depth=df_depth,
                alpha=alpha,
                beta=beta,
            )
            meta = {
                "depth_type": "hybrid",
                "tree_meta": tree_meta,
                "df_meta": df_meta,
                **hybrid_meta,
            }
            return depth, meta

        raise ValueError(f"[HyperGraphBuilder] unknown node_depth_type={node_depth_type}")

    def _build_depth_zero(
        self,
        entity_to_chunk_keys: Dict[str, Set[str]],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        depth = {str(e): 0.0 for e in entity_to_chunk_keys.keys()}
        meta = self.summarize_depth_stats(depth)
        meta["depth_type"] = "zero"
        return depth, meta

    def _build_depth_tree(
            self,
            entity_to_chunk_keys: Dict[str, Set[str]],
            tree_helper: Optional[object],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        # 优先读取新的 chunk depth；若没有，再回退到旧的 chunk layer
        chunk_to_depth = self._safe_export_chunk_to_depth(tree_helper)

        used_source = "depth"
        if not chunk_to_depth:
            chunk_to_layer = self._safe_export_chunk_to_layer(tree_helper)
            if not chunk_to_layer:
                return self._build_depth_zero(entity_to_chunk_keys)

            # 回退：把 layer 当作 depth 使用
            chunk_to_depth = {str(k): float(v) for k, v in chunk_to_layer.items()}
            used_source = "layer_fallback"

        raw_depth: Dict[str, float] = {}
        for eid, chunk_keys in entity_to_chunk_keys.items():
            vals = []
            for ck in chunk_keys:
                ck = str(ck)
                if ck in chunk_to_depth:
                    vals.append(float(chunk_to_depth[ck]))

            raw_depth[str(eid)] = float(sum(vals) / len(vals)) if vals else 0.0

        depth = self._normalize_dict(raw_depth)
        meta = self.summarize_depth_stats(depth)
        meta["depth_type"] = "tree"
        meta["tree_depth_source"] = used_source
        meta["max_tree_depth"] = float(max(chunk_to_depth.values())) if chunk_to_depth else 0.0
        meta["min_tree_depth"] = float(min(chunk_to_depth.values())) if chunk_to_depth else 0.0
        meta["num_tree_chunks"] = int(len(chunk_to_depth))
        return depth, meta

    def _build_depth_df(
        self,
        entity_df: Dict[str, int],
        total_chunks: int,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        raw_depth: Dict[str, float] = {}
        total_chunks = max(total_chunks, 1)

        for eid, df in entity_df.items():
            p = max(float(df) / total_chunks, 1e-8)
            raw_depth[str(eid)] = -math.log(p)

        depth = self._normalize_dict(raw_depth)
        meta = self.summarize_depth_stats(depth)
        meta["depth_type"] = "df"
        meta["total_chunks"] = total_chunks
        return depth, meta

    def _build_depth_hybrid(
        self,
        tree_depth: Dict[str, float],
        df_depth: Dict[str, float],
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        all_keys = sorted(set(tree_depth.keys()) | set(df_depth.keys()))
        raw_depth: Dict[str, float] = {}

        for eid in all_keys:
            td = float(tree_depth.get(eid, 0.0))
            dd = float(df_depth.get(eid, 0.0))
            raw_depth[eid] = alpha * td + beta * dd

        depth = self._normalize_dict(raw_depth)
        meta = self.summarize_depth_stats(depth)
        meta["depth_type"] = "hybrid"
        meta["alpha"] = alpha
        meta["beta"] = beta
        return depth, meta

    # =========================================================
    # incidence
    # =========================================================

    def _hyperedges_to_incidence(
        self,
        node2i: Dict[str, int],
        hyperedges: List[List[str]],
    ) -> Tuple[torch.LongTensor, int]:
        edges: List[Tuple[int, int]] = []
        he_id = 0

        for edge in hyperedges:
            uniq = []
            seen = set()
            for e in edge:
                es = str(e).strip()
                if es in node2i and es not in seen:
                    seen.add(es)
                    uniq.append(es)

            if len(uniq) < 2:
                continue

            for es in uniq:
                edges.append((node2i[es], he_id))
            he_id += 1

        inc = torch.tensor(edges, dtype=torch.long) if edges else torch.zeros((0, 2), dtype=torch.long)
        return inc, he_id

    # =========================================================
    # utils
    # =========================================================

    def _compute_entity_df(self, entity_to_chunk_keys: Dict[str, Set[str]]) -> Dict[str, int]:
        entity_df: Dict[str, int] = {}
        for eid, cks in entity_to_chunk_keys.items():
            uniq_chunks = set(str(x) for x in cks if str(x).strip())
            entity_df[str(eid)] = len(uniq_chunks)
        return entity_df

    def _uniq_clean_entities(self, ents: List[Any]) -> List[str]:
        seen = set()
        out = []
        for e in ents or []:
            es = str(e).strip()
            if not es:
                continue
            if es in seen:
                continue
            seen.add(es)
            out.append(es)
        return sorted(out)

    def _normalize_dict(self, x: Dict[str, float]) -> Dict[str, float]:
        if not x:
            return {}
        vals = list(x.values())
        vmin = min(vals)
        vmax = max(vals)
        if abs(vmax - vmin) < 1e-8:
            return {k: 0.0 for k in x.keys()}
        return {k: float((v - vmin) / (vmax - vmin + 1e-8)) for k, v in x.items()}

    def summarize_depth_stats(self, node_depth: Dict[str, float]) -> Dict[str, Any]:
        if not node_depth:
            return {
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "num_nodes": 0,
                "num_nonzero": 0,
                "nonzero_ratio": 0.0,
            }

        vals = np.asarray(list(node_depth.values()), dtype=np.float32)
        num_nodes = int(vals.shape[0])
        num_nonzero = int(np.sum(vals > 1e-8))

        return {
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "num_nodes": num_nodes,
            "num_nonzero": num_nonzero,
            "nonzero_ratio": float(num_nonzero / max(num_nodes, 1)),
        }

    # =========================================================
    # tree helper 兼容层
    # =========================================================

    def _safe_export_parent_to_chunks(self, tree_helper: Optional[object]) -> Dict[Any, List[str]]:
        if tree_helper is None:
            return {}

        fn = getattr(tree_helper, "export_parent_to_chunks", None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, dict):
                    return out
            except Exception:
                pass

        out = getattr(tree_helper, "_parent_to_chunks", None)
        if isinstance(out, dict):
            return out

        return {}

    def _safe_export_chunk_to_layer(self, tree_helper: Optional[object]) -> Dict[str, int]:
        if tree_helper is None:
            return {}

        fn = getattr(tree_helper, "export_chunk_to_layer", None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, dict):
                    return out
            except Exception:
                pass

        out = getattr(tree_helper, "_chunk_to_layer", None)
        if isinstance(out, dict):
            return out

        return {}

    def _safe_export_chunk_to_depth(self, tree_helper: Optional[object]) -> Dict[str, float]:
        if tree_helper is None:
            return {}

        fn = getattr(tree_helper, "export_chunk_to_depth", None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, dict):
                    return {str(k): float(v) for k, v in out.items()}
            except Exception:
                pass

        out = getattr(tree_helper, "_chunk_to_depth", None)
        if isinstance(out, dict):
            try:
                return {str(k): float(v) for k, v in out.items()}
            except Exception:
                pass

        return {}

    # =========================================================
    #Route B helper
    # =========================================================
    def _build_micro_hyperedges_with_metadata(
            self,
    ) -> Tuple[
        List[List[str]],
        Dict[str, List[str]],  # chunk_to_micro_he_ids
        Dict[str, List[str]],  # micro_he_to_chunks
        Dict[str, List[str]],  # entity_to_micro_he_ids
    ]:
        hyperedges: List[List[str]] = []
        chunk_to_micro_he_ids: Dict[str, List[str]] = defaultdict(list)
        micro_he_to_chunks: Dict[str, List[str]] = defaultdict(list)
        entity_to_micro_he_ids: Dict[str, List[str]] = defaultdict(list)

        he_idx = 0
        for ck, ents in self.chunk_entities.items():
            uniq = self._uniq_clean_entities(ents)
            if len(uniq) < 2:
                continue

            he_id = f"micro_{he_idx}"
            he_idx += 1

            hyperedges.append(uniq)
            chunk_to_micro_he_ids[str(ck)].append(he_id)
            micro_he_to_chunks[he_id].append(str(ck))

            for e in uniq:
                entity_to_micro_he_ids[str(e)].append(he_id)

        return (
            hyperedges,
            dict(chunk_to_micro_he_ids),
            dict(micro_he_to_chunks),
            dict(entity_to_micro_he_ids),
        )

    def _build_theme_metadata_from_macro(
            self,
            macro_hyperedges: List[List[str]],
            macro_metadata: List[Dict[str, Any]],
    ) -> Tuple[
        Dict[str, Dict[str, Any]],  # theme_hyperedges
        Dict[str, List[str]],  # theme_to_chunks
        Dict[str, List[str]],  # chunk_to_theme_ids
    ]:
        theme_hyperedges: Dict[str, Dict[str, Any]] = {}
        theme_to_chunks: Dict[str, List[str]] = {}
        chunk_to_theme_ids: Dict[str, List[str]] = defaultdict(list)

        for i, ents in enumerate(macro_hyperedges):
            meta = macro_metadata[i] if i < len(macro_metadata) else {}

            theme_id = str(meta.get("theme_id", f"theme_{i}"))
            chunk_keys = [str(x) for x in meta.get("chunk_keys", [])]
            theme_text = str(meta.get("theme_text", "") or "")
            macro_type = str(meta.get("macro_type", self.macro_type))

            if not theme_text:
                # 第一版：没有真正 summary 就退化成实体拼接
                theme_text = " ; ".join(list(ents)[:10])

            theme_hyperedges[theme_id] = {
                "theme_id": theme_id,
                "theme_text": theme_text,
                "entities": [str(x) for x in ents],
                "chunk_keys": chunk_keys,
                "macro_type": macro_type,
            }
            theme_to_chunks[theme_id] = chunk_keys

            for ck in chunk_keys:
                chunk_to_theme_ids[str(ck)].append(theme_id)

        return theme_hyperedges, theme_to_chunks, dict(chunk_to_theme_ids)
