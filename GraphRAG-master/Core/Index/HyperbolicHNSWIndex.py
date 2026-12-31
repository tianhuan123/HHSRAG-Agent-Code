# Core/Index/HyperbolicHNSWIndex.py
from __future__ import annotations

import asyncio
import os
from typing import Dict, List, Tuple, Optional, Union

import faiss
import numpy as np
import torch

from Core.Common.Logger import logger
from Core.Hyperbolic.hyperbolic_ops import logmap0, expmap0, proj
from Core.Index.Schema import HyperbolicHNSWIndexConfig


class HyperbolicHNSWIndex:
    """
    Dynamic-HNSW 工程可跑版（对齐 FaissIndex 接口）：
    - __init__(config) 形态与 FaissIndex(config) 一致
    - async retrieval / retrieval_nodes / retrieval_nodes_with_score_matrix
    - 内部仍是：hyperbolic -> logmap0 -> faiss.IndexHNSWFlat(欧氏)
    """

    def __init__(self, config: HyperbolicHNSWIndexConfig):
        self.config = config
        self.embedding_model = config.embed_model
        self.persist_path: str = config.persist_path

        self.dim: int = int(config.dim)
        self.c: float = float(getattr(config, "c", 1.0))
        self.M: int = int(getattr(config, "M", 32))
        self.ef_search: int = int(getattr(config, "ef_search", 64))

        # faiss index
        self.index = faiss.IndexHNSWFlat(self.dim, self.M)
        self.index.hnsw.efSearch = self.ef_search

        # id mapping + hyperbolic embedding store
        self.id_map: List[str] = []
        self.hyp_store: Dict[str, np.ndarray] = {}
        self.entry_id: Optional[str] = None

        # 可选：尝试加载
        try:
            self._try_load()
        except Exception as e:
            logger.warning(f"[HyperbolicHNSWIndex] load skipped: {e}")

    # -------------------------
    # persistence (optional)
    # -------------------------

    def _index_file(self) -> str:
        return os.path.join(self.persist_path, "hyperbolic_hnsw.faiss")

    def _meta_file(self) -> str:
        return os.path.join(self.persist_path, "hyperbolic_hnsw_meta.npz")

    def _try_load(self) -> bool:
        if not self.persist_path:
            return False
        idx_path = self._index_file()
        meta_path = self._meta_file()
        if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
            return False

        self.index = faiss.read_index(idx_path)
        meta = np.load(meta_path, allow_pickle=True)
        self.id_map = meta["id_map"].tolist()
        self.entry_id = meta["entry_id"].item() if "entry_id" in meta else None

        if "hyp_keys" in meta and "hyp_vals" in meta:
            keys = meta["hyp_keys"].tolist()
            vals = meta["hyp_vals"]
            self.hyp_store = {k: vals[i] for i, k in enumerate(keys)}
        return True

    def save(self) -> None:
        if not self.persist_path:
            return
        os.makedirs(self.persist_path, exist_ok=True)
        faiss.write_index(self.index, self._index_file())

        hyp_keys = np.array(list(self.hyp_store.keys()), dtype=object)
        hyp_vals = (
            np.stack([self.hyp_store[k] for k in hyp_keys], axis=0).astype(np.float32)
            if len(hyp_keys)
            else np.zeros((0, self.dim), dtype=np.float32)
        )

        np.savez(
            self._meta_file(),
            id_map=np.array(self.id_map, dtype=object),
            entry_id=np.array(self.entry_id if self.entry_id is not None else "", dtype=object),
            hyp_keys=hyp_keys,
            hyp_vals=hyp_vals,
        )

    # -------------------------
    # embeddings
    # -------------------------

    def _embed_text(self, text: str) -> np.ndarray:
        """
        对齐 FaissIndex：embedding_model._get_text_embedding(text)
        返回 numpy [dim]
        """
        emb = self.embedding_model._get_text_embedding(text)
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb.shape[0] != self.dim:
            # 维度不匹配就直接报错，避免 silent bug
            raise ValueError(f"Query embedding dim mismatch: expect {self.dim}, got {emb.shape[0]}")
        return emb

    def _euclidean_to_hyperbolic(self, euc: np.ndarray) -> np.ndarray:
        """
        Euclidean embedding -> Poincaré ball via expmap0
        """
        with torch.no_grad():
            v = torch.tensor(euc, dtype=torch.float32)
            x = expmap0(v, c=self.c).cpu().numpy()
        return x.astype(np.float32)

    def _hyperbolic_to_euclidean(self, hyp: np.ndarray) -> np.ndarray:
        """
        Poincaré ball -> tangent space via logmap0
        """
        with torch.no_grad():
            t = torch.tensor(hyp, dtype=torch.float32)
            t = proj(t, c=self.c)
            e = logmap0(t, c=self.c).cpu().numpy()
        return e.astype(np.float32)

    # -------------------------
    # index mutation
    # -------------------------

    def add(self, node_id: str, z_hyp: Union[np.ndarray, List[float]]) -> None:
        """
        单点增量加入索引：
        - node_id：通常用 entity_name
        - z_hyp：Poincaré ball 向量 [dim]
        """
        if z_hyp is None or str(node_id) in self.hyp_store:
            return
        node_id=str(node_id)
        z_hyp = np.asarray(z_hyp, dtype=np.float32).reshape(-1)
        if z_hyp.shape[0] != self.dim:
            raise ValueError(f"z_hyp dim mismatch: expect {self.dim}, got {z_hyp.shape[0]}")

        self.hyp_store[node_id] = z_hyp
        z_e = self._hyperbolic_to_euclidean(z_hyp).reshape(1, -1)
        self.index.add(z_e)
        self.id_map.append(node_id)

        # entry heuristic: smallest norm
        if self.entry_id is None:
            self.entry_id = node_id
        else:
            if np.linalg.norm(self.hyp_store[node_id]) < np.linalg.norm(self.hyp_store[self.entry_id]):
                self.entry_id = node_id

    def add_batch(self, node_ids: List[str], z_hyp_mat: np.ndarray) -> None:
        if not node_ids:
            return
        z_hyp_mat = np.asarray(z_hyp_mat, dtype=np.float32)
        if z_hyp_mat.ndim != 2 or z_hyp_mat.shape[1] != self.dim:
            raise ValueError(f"z_hyp_mat shape mismatch: expect [N,{self.dim}], got {z_hyp_mat.shape}")

        if len(node_ids)!=len(z_hyp_mat):raise ValueError('node/vector count mismatch')
        fresh=[];seen=set(self.hyp_store)
        for i,nid in enumerate(node_ids):
            nid=str(nid)
            if nid not in seen:
                fresh.append((nid,z_hyp_mat[i]));seen.add(nid)
        if not fresh:return
        node_ids=[nid for nid,_ in fresh]
        z_hyp_mat=np.stack([z for _,z in fresh])
        for i, nid in enumerate(node_ids):
            self.hyp_store[nid] = z_hyp_mat[i]

        z_e = np.stack([self._hyperbolic_to_euclidean(z_hyp_mat[i]) for i in range(z_hyp_mat.shape[0])], axis=0)
        self.index.add(z_e.astype(np.float32))
        self.id_map.extend(node_ids)

        # update entry
        if self.entry_id is None:
            self.entry_id = node_ids[int(np.argmin(np.linalg.norm(z_hyp_mat, axis=1)))]
        else:
            cur = np.linalg.norm(self.hyp_store[self.entry_id])
            mins = np.linalg.norm(z_hyp_mat, axis=1)
            j = int(np.argmin(mins))
            if mins[j] < cur:
                self.entry_id = node_ids[j]

    # -------------------------
    # search core
    # -------------------------

    def search(self, q_hyp: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        返回 [(node_id, dist)]，dist 为切空间欧氏距离（越小越相似）
        """
        if self.index.ntotal == 0:
            return []
        q_hyp = np.asarray(q_hyp, dtype=np.float32).reshape(-1)
        if q_hyp.shape[0] != self.dim:
            raise ValueError(f"q_hyp dim mismatch: expect {self.dim}, got {q_hyp.shape[0]}")

        q_e = self._hyperbolic_to_euclidean(q_hyp).reshape(1, -1)
        D, I = self.index.search(q_e, int(top_k))

        out: List[Tuple[str, float]] = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            out.append((self.id_map[int(idx)], float(dist)))
        return out

    def _dist_to_score(self, dist: float) -> float:
        """
        FaissIndex 的分数一般“越大越相似”；
        我们把欧氏距离 dist 映射到 (0,1]：score = 1/(1+dist)
        """
        return 1.0 / (1.0 + max(dist, 0.0))

    # -------------------------
    # FaissIndex-compatible async APIs
    # -------------------------

    async def retrieval(self, query: str, top_k: Optional[int]):
        """
        对齐 FaissIndex.retrieval：
        - 输入 query(str)
        - 输出：这里不返回 llama_index 的 NodeWithScore，而返回内部的 (id, dist) 列表
          （因为 HyperbolicHNSWIndex 不走 llama_index VectorStoreIndex）
        """
        if top_k is None:
            top_k = 10
        euc_q = await asyncio.to_thread(self._embed_text, query)
        q_hyp = await asyncio.to_thread(self._euclidean_to_hyperbolic, euc_q)
        return await asyncio.to_thread(self.search, q_hyp, int(top_k))

    async def retrieval_nodes(self, query, top_k, graph, need_score: bool = False, tree_node: bool = False):
        """
        对齐 FaissIndex.retrieval_nodes：
        - need_score=False -> List[dict(node)]
        - need_score=True  -> (List[dict(node)], List[float(score)])
        - tree_node=True   -> 尝试 graph.get_tree_node，否则回退 graph.get_node
        """
        pairs = await self.retrieval(query, top_k)  # [(node_id, dist)]
        node_ids = [nid for nid, _ in pairs]
        scores = [self._dist_to_score(d) for _, d in pairs]

        async def fetch_node(nid: str) -> dict:
            # 优先 tree node
            if tree_node and hasattr(graph, "get_tree_node"):
                try:
                    nd = await graph.get_tree_node(nid)
                    if nd is not None:
                        return nd
                except Exception:
                    pass
            # 普通节点
            if hasattr(graph, "get_node"):
                try:
                    nd = await graph.get_node(nid)
                    if nd is not None:
                        return nd
                except Exception:
                    pass
            # fallback：最小字段保证 BaseRetriever 可用
            return {"entity_name": nid}

        node_datas = await asyncio.gather(*[fetch_node(nid) for nid in node_ids])

        # 保证 entity_name 存在（BaseRetriever 要用它去 get_node_index）
        for i, nd in enumerate(node_datas):
            if isinstance(nd, dict) and "entity_name" not in nd:
                # 常见情况：图节点以 id/name 存储
                nd["entity_name"] = node_ids[i]

        if need_score:
            return node_datas, scores
        return node_datas

    async def retrieval_edges(self, query, top_k, graph, need_score: bool = False):
        """
        FaissIndex 有 retrieval_edges，但 HHS 版本默认不支持边向量检索。
        你后续如果要做“关系描述向量化 + 双曲索引”，我再给你加。
        """
        raise NotImplementedError("HyperbolicHNSWIndex.retrieval_edges is not implemented.")

    async def retrieval_nodes_with_score_matrix(self, query_list, top_k, graph):
        """
        对齐 FaissIndex.retrieval_nodes_with_score_matrix：
        - query_list: str 或 list[str]
        - 返回 all_entity_weights: shape (graph.node_num,)
        """
        if isinstance(query_list, str):
            query_list = [query_list]

        # 与 FaissIndex 一致：并发检索，每个 query 返回 (nodes, scores)
        results = await asyncio.gather(
            *[self.retrieval_nodes(q, top_k, graph, need_score=True) for q in query_list]
        )

        reset_prob_matrix = np.zeros((len(query_list), graph.node_num), dtype=np.float32)
        entity_indices: List[int] = []
        score_values: List[float] = []

        async def collect(res):
            nodes, scores = res
            for entity, score in zip(nodes, scores):
                # FaissIndex 依赖 entity["entity_name"]
                name = entity.get("entity_name", None) if isinstance(entity, dict) else None
                if not name:
                    continue
                idx = await graph.get_node_index(name)
                entity_indices.append(idx)
                score_values.append(float(score))

        await asyncio.gather(*[collect(r) for r in results])

        if len(entity_indices) == 0:
            # 没召回到实体：返回均匀或全零都行；FaissIndex 会归一化 sum，空会 NaN
            # 这里返回全零更安全
            return np.zeros((graph.node_num,), dtype=np.float32)

        reset_prob_matrix[np.arange(len(query_list)).reshape(-1, 1), entity_indices] = score_values
        all_entity_weights = reset_prob_matrix.max(axis=0)  # (graph.node_num,)
        s = float(all_entity_weights.sum())
        if s > 0:
            all_entity_weights /= s
        return all_entity_weights

    async def build_index(self, nodes_data, node_metadata, force: bool = False):
        """
        对齐 FaissIndex.build_index(nodes_data, node_metadata, force)
        nodes_data: List[dict], must contain:
          - entity_name / id
          - embedding (hyperbolic vector in Poincare ball)
        """
        if force:
            self.index = faiss.IndexHNSWFlat(self.dim, self.M)
            self.index.hnsw.efSearch = self.ef_search
            self.id_map = []
            self.hyp_store = {}
            self.entry_id = None

        if not nodes_data:
            self.save()
            return

        node_ids = []
        hyp_vecs = []

        for nd in nodes_data:
            if nd is None:
                continue
            nid = nd.get("entity_name") or nd.get("id") or nd.get("name")
            emb = nd.get("embedding")
            if not nid or emb is None:
                continue
            if str(nid) in self.hyp_store or str(nid) in node_ids:continue
            node_ids.append(str(nid))
            hyp_vecs.append(np.asarray(emb, dtype=np.float32).reshape(-1))

        if not node_ids:
            self.save()
            return

        hyp_mat = np.stack(hyp_vecs, axis=0).astype(np.float32)
        await asyncio.to_thread(self.add_batch, node_ids, hyp_mat)
        self.save()