# Core/Graph/TreeGraphHhs.py
import asyncio
import random
from collections import defaultdict, deque
from typing import List, Set, Any, Dict

import numpy as np

from Core.Common.Logger import logger
from Core.Graph.BaseGraph import BaseGraph
# 双曲工具（你工程已有）
from Core.Hyperbolic.hyperbolic_ops import expmap0, proj
from Core.Index import get_rag_embedding
from Core.Prompt.RaptorPrompt import SUMMARIZE
from Core.Schema.TreeSchema import TreeNode
from Core.Storage.TreeGraphStorage import TreeGraphStorage

# -------------------------
# 一个“工程可跑”的轻量 HHGCL 训练器（可选）
# - 默认仅把欧氏 embedding expmap0 到双曲空间即可
# - 若 config.graph.hhs_auto_train=True 则跑几轮简单对比/聚合优化（仍然很轻量）
# -------------------------
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


class TreeGraphHhs(BaseGraph):
    """
    TreeGraphHhs：用于 HHS-RAG 的图类

    设计目标：
    - 仍然是 RAPTOR 风格的层次树（叶子对应 chunk，父节点是摘要聚类）
    - 额外构造层次超图（hyperedges）
    - 生成/训练双曲节点表示（hyperbolic embeddings），供 HyperbolicHNSWIndex 建索引
    - 保证 ChunkRetriever 依赖的 Node 对象字段可用：.text / .index / .chunk_key

    路线 A 新增：
    - chunk_to_layer
    - chunk_to_parent
    - parent_to_chunks
    - node_to_layer
    - parent_to_children

    供 HyperGraphBuilder 做：
    - tree-aware macro hypergraph
    - tree depth / hybrid depth
    """

    async def _extract_entity_relationship(self, *args, **kwargs):
        """
        TreeGraphHhs 路线不依赖 BaseGraph 的实体-关系抽取能力（主要用于 graph_graph）。
        为满足 BaseGraph 抽象接口，这里提供一个 no-op 实现：
        返回空实体/空关系，避免实例化失败。
        """
        return [], []

    max_workers: int = 16
    leaf_workers: int = 32

    def __init__(self, config, llm=None, encoder=None, device=None):
        super().__init__(config, llm, encoder)

        # 保存整个 config
        self.full_config = config
        self.config = config.graph

        # torch device
        self._device = device
        if self._device is None:
            if TORCH_AVAILABLE and torch.cuda.is_available():
                self._device = "cuda"
            else:
                self._device = "cpu"

        # storage
        self._graph: TreeGraphStorage = TreeGraphStorage()

        # embedding model
        if not hasattr(config, "embedding"):
            raise ValueError("配置中缺少 embedding 节点，请检查 YAML")
        self.embedding_model = get_rag_embedding(config.embedding.api_type, config)

        # seeds
        random.seed(getattr(self.config, "random_seed", 224))

        # HHS 相关参数
        self.hhs_c = float(getattr(self.config, "hhs_c", 1.0))
        self.hhs_auto_train = bool(getattr(self.config, "hhs_auto_train", False))
        self.hhs_hidden = int(getattr(self.config, "hhs_hidden", 128))
        self.hhs_layers = int(getattr(self.config, "hhs_layers", 2))
        self.hhgcl_epochs = int(getattr(self.config, "hhgcl_epochs", 0))
        self.hhgcl_temperature = float(getattr(self.config, "hhgcl_temperature", 0.2))
        self.hhgcl_lambda_hier = float(getattr(self.config, "hhgcl_lambda_hier", 1.0))

        # 输出缓存
        self.index_to_chunk_key: Dict[int, str] = {}
        self.hhs_hyp_map: Dict[int, np.ndarray] = {}   # node_index -> hyp_vec
        self._hhs_training_complete: bool = False

        # -------------------------
        # 路线 A：树结构缓存
        # -------------------------
        self._chunk_to_layer: Dict[str, int] = {}
        self._chunk_to_parent: Dict[str, int] = {}
        self._node_to_chunk_key: Dict[int, str] = {}
        self._parent_to_chunks: Dict[int, List[str]] = defaultdict(list)
        self._child_to_parent: Dict[int, int] = {}
        self._node_to_layer: Dict[int, int] = {}
        self._parent_to_children: Dict[int, List[int]] = defaultdict(list)
        self._chunk_to_ancestor_layers: Dict[str, Set[int]] = defaultdict(set)

    # =========================================================
    # 路线 A：缓存重置
    # =========================================================

    def _reset_routeA_tree_cache(self):
        self._node_to_chunk_key = {}
        self._chunk_to_layer = {}
        self._chunk_to_parent = {}
        self._parent_to_chunks = defaultdict(list)
        self._child_to_parent = {}
        self._node_to_layer = {}
        self._parent_to_children = defaultdict(list)
        self._chunk_to_ancestor_layers = defaultdict(set)

    # -------------------- 文本嵌入 --------------------

    def _embed_text(self, text: str):
        return self.embedding_model._get_text_embedding(text)

    # -------------------- 节点创建（与 TreeGraphMvcl 对齐） --------------------

    async def _create_node_without_embedding(
            self,
            layer: int,
            text: str,
            children_indices: Set[int] = None,
            chunk_key: str = None
    ):
        node_id = self._graph.get_node_num()
        if children_indices is None:
            children_indices = set()

        node_data = {
            "id": node_id,  # 新增
            "index": node_id,  # 新增
            "layer": layer,
            "text": text,
            "children": children_indices,
            "embedding": None,
            "chunk_key": chunk_key
        }

        self._graph.upsert_node(node_id, node_data)
        return self._graph.nodes[node_id]

    async def _batch_embed_and_assign(self, layer: int):
        """
        给某一层节点批量生成欧氏 embedding，写回 node.embedding / node.index 等字段
        """
        current_layer = self._graph.get_layer(layer)
        if not current_layer:
            return

        texts = [node.text for node in current_layer]
        embeddings = await asyncio.to_thread(self.embedding_model._get_text_embeddings, texts)

        # 计算这层在全局 nodes 数组中的起始 index
        start_id = self._graph.get_node_num() - len(current_layer)

        # 给 storage 内 nodes 设置 id/index/embedding
        for i in range(start_id, len(self._graph.nodes)):
            self._graph.nodes[i].id = i
            self._graph.nodes[i].embedding = embeddings[i - start_id]

        # 给 layer 节点设置 embeddings/index
        cur = start_id
        for node, emb in zip(current_layer, embeddings):
            node.embeddings = emb
            node.index = cur
            cur += 1

        # 路线 A：记录 node -> layer
        for node in current_layer:
            try:
                node_idx = int(getattr(node, "index", node.id))
                node_layer = int(getattr(node, "layer", layer))
                self._node_to_layer[node_idx] = node_layer
            except Exception:
                pass

    # -------------------- 树构建（RAPTOR） --------------------

    async def _build_graph(self, chunks: List[Any]):
        """
        chunks: List[(chunk_key, TextChunk)] 形式（你 TreeGraphMvcl 就是这样用的）
        """
        self._reset_routeA_tree_cache()

        if not self.config.force and await self._graph.load_tree_graph_from_leaves():
            logger.info(f"[TreeGraphHhs] Loaded {len(self._graph.leaf_nodes)} leaf embeddings")

            # 如果直接从存储载入，路线A缓存不一定能自动恢复；
            # 第一版继续往下构树，并在新建 parent 时重新填缓存
            await self._build_tree_from_leaves()
            await self._build_hhs_artifacts()
            return

        self._graph.clear()
        self._graph.add_layer()

        leaf_nodes = []
        for chunk_key, chunk_obj in chunks:
            node = await self._create_node_without_embedding(
                layer=0,
                text=chunk_obj.content,
                chunk_key=chunk_key
            )
            leaf_nodes.append(node)

            try:
                node_idx = int(getattr(node, "id", getattr(node, "index", -1)))
                if node_idx >= 0:
                    self._node_to_chunk_key[node_idx] = str(chunk_key)
            except Exception:
                pass

        await self._batch_embed_and_assign(self._graph.num_layers - 1)

        # 路线 A：记录 leaf chunk -> layer / node
        for node in leaf_nodes:
            try:
                ck = str(getattr(node, "chunk_key", "") or "").strip()
                idx = int(getattr(node, "index", node.id))
                if ck:
                    self._chunk_to_layer[ck] = 0
                    self._chunk_to_ancestor_layers[ck].add(0)
                self._node_to_layer[idx] = 0
            except Exception:
                pass

        await self._graph.write_tree_leaves()
        logger.info(f"[TreeGraphHhs] Created {len(leaf_nodes)} leaf nodes")

        await self._build_tree_from_leaves()
        await self._build_hhs_artifacts()

    async def _build_tree_from_leaves(self):
        """
        复刻 TreeGraphMvcl 的“聚类生成父节点 + 写 parent->child edges”策略
        """
        for layer in range(self.config.num_layers):
            current_nodes = self._graph.get_layer(layer)
            if len(current_nodes) <= getattr(self.config, "reduction_dimension", 5) + 1:
                logger.info(f"[TreeGraphHhs] Layer {layer} too small, stop building")
                break

            self._graph.add_layer()
            clusters = await self._clustering(current_nodes)

            tasks = [self._extract_cluster_parent(layer + 1, cluster) for cluster in clusters]
            await asyncio.gather(*tasks)

            await self._batch_embed_and_assign(self._graph.num_layers - 1)

    async def _extract_cluster_parent(self, layer: int, cluster: List[TreeNode]):
        if not cluster:
            return None

        summarization_length = getattr(self.config, "summarization_length", 150)
        try:
            summarized_text = await self._summarize_from_cluster(cluster, summarization_length)
        except Exception as e:
            logger.warning(f"[TreeGraphHhs] summarization failed: {e}")
            summarized_text = " ".join([node.text for node in cluster])

        children_indices = {getattr(n, "index", n.id) for n in cluster}
        # 关键：在创建 parent 前，先锁定它的 node_id
        parent_idx = self._graph.get_node_num()
        parent = await self._create_node_without_embedding(
            layer=layer,
            text=summarized_text,
            children_indices=children_indices,
            chunk_key=None
        )

        leaf_chunk_keys = self._collect_leaf_chunk_keys_from_cluster(cluster)

        child_indices_clean: List[int] = []
        for child in cluster:
            try:
                child_idx = int(getattr(child, "index", child.id))
                child_indices_clean.append(child_idx)
            except Exception:
                continue

        if parent_idx is not None:
            self._node_to_layer[parent_idx] = int(layer)
            self._parent_to_children[parent_idx] = list(child_indices_clean)

            for child_idx in child_indices_clean:
                self._child_to_parent[child_idx] = parent_idx

            leaf_chunk_keys = self._collect_leaf_chunk_keys_from_cluster(cluster)
            if leaf_chunk_keys:
                uniq_chunk_keys = sorted(set(leaf_chunk_keys))
                self._parent_to_chunks[parent_idx] = uniq_chunk_keys

                for ck in uniq_chunk_keys:
                    self._chunk_to_parent[ck] = parent_idx
                    self._chunk_to_layer[ck] = max(int(layer), self._chunk_to_layer.get(ck, 0))
                    self._chunk_to_ancestor_layers[ck].add(int(layer))

        # 写入 tree edges（parent -> child）
        try:
            parent_index_for_edge = getattr(parent, "index", None)
            if parent_index_for_edge is None:
                parent_index_for_edge = getattr(parent, "id", None)

            for child_idx in parent.children or []:
                self._graph.add_edge(parent_index_for_edge, child_idx, bidirectional=False)
        except Exception as e:
            logger.warning(f"[TreeGraphHhs] add tree edge failed: {e}")

        return parent

    async def _summarize_from_cluster(self, node_list: List[TreeNode], summarization_length=150):
        node_texts = "\n\n".join([" ".join(getattr(n, "text", "").splitlines()) for n in node_list])
        content = SUMMARIZE.format(context=node_texts)
        content += (f"\nReturn only the final summary, approximately {summarization_length} words. "
                    "Do not include reasoning, analysis, preambles, or <think> tags.")

        if hasattr(self.llm, "aask"):
            return await self.llm.aask(content, max_tokens=max(1024, int(summarization_length) * 4))
        return node_texts[:summarization_length]

    async def _clustering(self, nodes: List[TreeNode]) -> List[List[TreeNode]]:
        embeddings = np.array([node.embedding for node in nodes])
        from sklearn.cluster import KMeans
        n_clusters = max(1, embeddings.shape[0] // self.config.size_of_clusters)
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.config.random_seed)
        labels = kmeans.fit_predict(embeddings)
        grouped = {i: [] for i in range(n_clusters)}
        for node, lbl in zip(nodes, labels):
            grouped[lbl].append(node)
        return list(grouped.values())

    # =========================================================
    # 路线 A：树缓存辅助函数
    # =========================================================

    def _collect_leaf_chunk_keys_from_cluster(self, cluster: List[TreeNode]) -> List[str]:
        """
        从 cluster 中收集其最终覆盖的 leaf chunk keys。
        优先使用 self._node_to_chunk_key，避免依赖 TreeNode 是否保留 chunk_key 属性。
        """
        out: List[str] = []

        for node in cluster:
            node_idx = getattr(node, "id", None)
            if node_idx is None:
                node_idx = getattr(node, "index", None)
            if node_idx is None:
                continue

            node_idx = int(node_idx)

            # 1) 如果这是 leaf，直接从 node_id -> chunk_key 映射拿
            ck = self._node_to_chunk_key.get(node_idx, "")
            if ck:
                out.append(ck)
                continue

            # 2) 如果这是低层 parent，递归/查表拿它覆盖的 leaf chunks
            if node_idx in self._parent_to_chunks:
                out.extend(self._parent_to_chunks.get(node_idx, []))
                continue

        # 去重保序
        seen = set()
        uniq = []
        for ck in out:
            if ck and ck not in seen:
                seen.add(ck)
                uniq.append(ck)

        return uniq

    def _collect_descendant_leaf_chunks(self, parent_idx: int) -> List[str]:
        """
        更通用的递归/广搜版本。
        第一版不是必须，但后面做复杂 hybrid macro 时会有用。
        """
        if parent_idx in self._parent_to_chunks:
            return list(self._parent_to_chunks[parent_idx])

        out: List[str] = []
        q = deque([parent_idx])
        visited = set()

        while q:
            nid = q.popleft()
            if nid in visited:
                continue
            visited.add(nid)

            children = self._parent_to_children.get(nid, [])
            for child_idx in children:
                node = None
                try:
                    node = self._graph.nodes[int(child_idx)]
                except Exception:
                    node = None

                if node is None:
                    continue

                ck = str(getattr(node, "chunk_key", "") or "").strip()
                if ck:
                    out.append(ck)
                else:
                    q.append(int(child_idx))

        seen = set()
        uniq = []
        for ck in out:
            if ck and ck not in seen:
                seen.add(ck)
                uniq.append(ck)
        return uniq

    # -------------------- HHS 构建：index_to_chunk_key + hyperedges + hyperbolic embeddings --------------------

    async def _build_hhs_artifacts(self):
        nodes_list = list(self._graph.nodes)
        if not nodes_list:
            return

        # 1) index_to_chunk_key：叶子节点才有 chunk_key
        self.index_to_chunk_key = {
            int(n.index): n.chunk_key
            for n in nodes_list
            if getattr(n, "chunk_key", None) is not None and getattr(n, "index", None) is not None
        }

        # 2) 构造 hyperedges（层次超边）：每个 parent 节点一条超边连接其 children
        hyperedges = self._build_hyperedges_from_tree(nodes_list)

        # 3) 生成/训练 hyperbolic embeddings
        try:
            self.hhs_hyp_map = await self._compute_hyperbolic_embeddings(nodes_list, hyperedges)
            self._hhs_training_complete = True
        except Exception as e:
            logger.warning(f"[TreeGraphHhs] HHS embedding build failed, fallback expmap0: {e}")
            self.hhs_hyp_map = self._fallback_expmap0(nodes_list)
            self._hhs_training_complete = False

        # 4) 可选：写回 leaves（与 TreeGraphMvcl 一样）
        try:
            if hasattr(self._graph, "write_tree_leaves"):
                await self._graph.write_tree_leaves()
        except Exception as e:
            logger.warning(f"[TreeGraphHhs] write_tree_leaves failed: {e}")

        logger.info(
            f"[TreeGraphHhs] index_to_chunk_key size={len(self.index_to_chunk_key)}, "
            f"hyp_map size={len(self.hhs_hyp_map)}"
        )

    def _build_hyperedges_from_tree(self, nodes_list: List[TreeNode]) -> List[List[int]]:
        """
        hyperedges: List[List[int]]
        每条超边是一组 node_index，包含 parent + children（或仅 children）
        """
        hyperedges: List[List[int]] = []
        for n in nodes_list:
            ch = list(getattr(n, "children", []) or [])
            if not ch:
                continue

            pid = getattr(n, "index", None)
            if pid is None:
                pid = getattr(n, "id", None)
            if pid is None:
                continue
            pid = int(pid)

            hedge = [pid] + [int(c) for c in ch if c is not None]
            hedge = list(dict.fromkeys(hedge))
            if len(hedge) >= 2:
                hyperedges.append(hedge)
        return hyperedges

    def _fallback_expmap0(self, nodes_list: List[TreeNode]) -> Dict[int, np.ndarray]:
        """
        最稳的工程降级：把欧氏 embedding expmap0 到双曲球
        """
        out: Dict[int, np.ndarray] = {}

        if not TORCH_AVAILABLE:
            # 没 torch 就返回原 embedding（不理想，但不崩）
            for n in nodes_list:
                idx = getattr(n, "index", None)
                if idx is None:
                    idx = getattr(n, "id", None)
                if idx is None:
                    continue
                out[int(idx)] = np.asarray(n.embedding, dtype=np.float32)
            return out

        with torch.no_grad():
            for n in nodes_list:
                idx = getattr(n, "index", None)
                if idx is None:
                    idx = getattr(n, "id", None)
                if idx is None:
                    continue

                e = torch.tensor(np.asarray(n.embedding, dtype=np.float32), dtype=torch.float32)
                z = expmap0(e, c=self.hhs_c)
                z = proj(z, c=self.hhs_c)
                out[int(idx)] = z.cpu().numpy().astype(np.float32)

        return out

    async def _compute_hyperbolic_embeddings(self, nodes_list: List[TreeNode], hyperedges: List[List[int]]) -> Dict[int, np.ndarray]:
        """
        生成/训练双曲 embeddings。
        - 默认：expmap0
        - 若开启训练：轻量 HHGCL（超边内聚合 + 对比）
        输出：node_index -> hyp_vec(np.ndarray)
        """
        init_map = self._fallback_expmap0(nodes_list)

        if (not self.hhs_auto_train) or (self.hhgcl_epochs <= 0) or (not TORCH_AVAILABLE):
            return init_map

        import torch
        import torch.nn as nn
        import torch.optim as optim
        import torch.nn.functional as F

        node_ids = []
        X_rows = []

        for n in nodes_list:
            nid = getattr(n, "index", None)
            if nid is None:
                nid = getattr(n, "id", None)
            if nid is None:
                continue
            node_ids.append(int(nid))
            X_rows.append(np.asarray(n.embedding, dtype=np.float32))

        if not X_rows:
            return init_map

        X = np.stack(X_rows, axis=0)
        dim = X.shape[1]

        emb = nn.Embedding(len(node_ids), dim)
        emb.weight.data.copy_(torch.tensor(X, dtype=torch.float32))
        emb = emb.to(self._device)

        opt = optim.Adam(emb.parameters(), lr=1e-3)

        id2row = {nid: i for i, nid in enumerate(node_ids)}
        rng = np.random.default_rng(getattr(self.config, "random_seed", 224))
        temperature = float(self.hhgcl_temperature)

        def sample_negative(exclude: set, k: int = 5) -> List[int]:
            cand = []
            if len(node_ids) <= len(exclude):
                return cand

            while len(cand) < k:
                j = int(rng.integers(0, len(node_ids)))
                nid = node_ids[j]
                if nid in exclude:
                    continue
                cand.append(nid)
            return cand

        for ep in range(self.hhgcl_epochs):
            opt.zero_grad()
            losses = []

            if len(hyperedges) == 0:
                break

            batch_size = min(64, len(hyperedges))
            batch_idx = rng.choice(len(hyperedges), size=batch_size, replace=False)

            for bi in batch_idx:
                hedge = hyperedges[int(bi)]
                rows = [id2row[x] for x in hedge if x in id2row]
                if len(rows) < 2:
                    continue

                anchor_row = rows[0]
                pos_rows = rows[1:]
                if not pos_rows:
                    continue

                anchor = emb(torch.tensor(anchor_row, device=self._device))
                pos = emb(torch.tensor(pos_rows, device=self._device))

                neg_ids = sample_negative(set(hedge), k=8)
                neg_rows = [id2row[x] for x in neg_ids if x in id2row]
                if not neg_rows:
                    continue
                neg = emb(torch.tensor(neg_rows, device=self._device))

                anchor_n = F.normalize(anchor, dim=-1)
                pos_n = F.normalize(pos, dim=-1)
                neg_n = F.normalize(neg, dim=-1)

                pos_logits = (pos_n @ anchor_n) / temperature
                neg_logits = (neg_n @ anchor_n) / temperature

                loss = 0.0
                for pl in pos_logits:
                    loss = loss + torch.mean(F.softplus(neg_logits - pl))
                loss = loss / max(1, len(pos_logits))

                # 层次正则：parent 更靠近原点（启发式）
                hier = self.hhgcl_lambda_hier * torch.norm(anchor, p=2)
                losses.append(loss + hier)

            if not losses:
                break

            total = torch.stack(losses).mean()
            total.backward()
            opt.step()

            if (ep + 1) % 10 == 0:
                logger.info(
                    f"[TreeGraphHhs] HHGCL epoch {ep+1}/{self.hhgcl_epochs} "
                    f"loss={float(total.detach().cpu()):.4f}"
                )

        out: Dict[int, np.ndarray] = {}
        with torch.no_grad():
            W = emb.weight.detach().cpu()
            for i, nid in enumerate(node_ids):
                e = W[i]
                z = expmap0(e.to(torch.float32), c=self.hhs_c)
                z = proj(z, c=self.hhs_c)
                out[nid] = z.cpu().numpy().astype(np.float32)

        return out

    # -------------------- 对外：图/节点访问（给 Retriever/Query 用） --------------------

    async def get_nodes(self):
        return [int(getattr(n, "index", n.id)) for n in self._graph.nodes]

    async def get_node(self, node_id: str):
        """
        你现有代码里 EntityRetriever/ChunkRetriever 会调用 graph.get_node(x)
        这里约定 node_id 是 entity_name 或者 index（字符串）。
        由于 TreeGraphStorage 的节点 id 是 index，因此做两类兼容：
        - 若传入是数字字符串：按 index 取
        - 否则：按“名称”查找（如果你存过 entity_name->index 映射，这里可增强）
        """
        try:
            idx = int(node_id)
            return self._graph.nodes[idx]
        except Exception:
            pass

        for n in self._graph.nodes:
            if getattr(n, "entity_name", None) == node_id:
                return n

        return None

    async def get_node_index(self, entity_name: str) -> int:
        """
        BaseRetriever._run_personalized_pagerank 会用 graph.get_node_index(entity_name)
        这里默认：entity_name 如果是数字字符串，直接返回其 int。
        若是 name，需要你在构图时建立 name->index 映射（HHS/TreeGraph 可选）
        """
        try:
            return int(entity_name)
        except Exception:
            for n in self._graph.nodes:
                if getattr(n, "entity_name", None) == entity_name:
                    return int(getattr(n, "index", n.id))
        raise KeyError(f"Cannot find node_index for entity_name={entity_name}")

    async def get_node_edges(self, node_id: str):
        """
        ChunkRetriever.entity_occurrence_need_score 里会调用 graph.get_node_edges(str(dp.index))
        你的 TreeGraphStorage 很可能已经实现 get_node_edges
        """
        try:
            return await self._graph.get_node_edges(str(node_id))
        except Exception:
            try:
                return self._graph.get_node_edges(str(node_id))
            except Exception:
                return []

    # -------------------- 给索引/检索用：导出 HHS 双曲嵌入 --------------------

    def export_hhs_hyperbolic_embeddings(self) -> Dict[int, np.ndarray]:
        """
        返回 node_index -> hyp_vec，用于：
        - 初始化 HyperbolicHNSWIndex.add_batch(...)
        - 或写回 nodes
        """
        return self.hhs_hyp_map

    def hhs_training_complete(self) -> bool:
        return self._hhs_training_complete

    # =========================================================
    # 路线 A：导出接口（给 HyperGraphBuilder 用）
    # =========================================================

    def export_chunk_to_layer(self) -> Dict[str, int]:
        """
        返回每个 leaf chunk 当前映射到的最高层号。
        适合给 HyperGraphBuilder._build_depth_tree() 使用。
        """
        return dict(self._chunk_to_layer)

    def export_chunk_to_depth(self) -> Dict[str, float]:
        """
        返回 leaf chunk -> tree depth（用于路线A）。

        新定义：
        - 不再使用祖先层跨度（因为对所有 chunk 都可能相同）
        - 改为使用“直接父节点覆盖的 chunk 数”来定义 chunk depth
        - parent 覆盖越大，depth 越高（更靠近抽象主题）
        """

        out: Dict[str, float] = {}

        all_chunk_keys = set(self._chunk_to_layer.keys()) | set(self._chunk_to_parent.keys())

        raw_depth: Dict[str, float] = {}

        for ck in all_chunk_keys:
            ck = str(ck)
            parent_id = self._chunk_to_parent.get(ck, None)

            if parent_id is None:
                raw_depth[ck] = 0.0
                continue

            covered_chunks = self._parent_to_chunks.get(parent_id, [])
            cover_size = len(covered_chunks)

            # 用 log 压缩，避免大 parent 过度主导
            raw_depth[ck] = float(np.log1p(max(cover_size, 0)))

        # min-max normalize
        if not raw_depth:
            return {}

        vals = list(raw_depth.values())
        vmin, vmax = min(vals), max(vals)

        if abs(vmax - vmin) < 1e-8:
            return {k: 0.0 for k in raw_depth}

        for ck, v in raw_depth.items():
            out[ck] = float((v - vmin) / (vmax - vmin))

        return out

    def export_chunk_to_ancestor_layers(self) -> Dict[str, List[int]]:
        """
        返回 leaf chunk -> 排序后的 ancestor layers。
        """
        out: Dict[str, List[int]] = {}
        all_chunk_keys = set(self._chunk_to_layer.keys()) | set(self._chunk_to_ancestor_layers.keys())

        for ck in all_chunk_keys:
            try:
                layers = self._chunk_to_ancestor_layers.get(ck, set()) or set()
                valid_layers = sorted(
                    int(x) for x in layers
                    if x is not None and int(x) >= 0
                )
                if not valid_layers and ck in self._chunk_to_layer:
                    valid_layers = [int(self._chunk_to_layer[ck])]
                out[str(ck)] = valid_layers
            except Exception:
                out[str(ck)] = [int(self._chunk_to_layer.get(ck, 0))]
        return out

    def export_chunk_to_parent(self) -> Dict[str, int]:
        """
        返回 leaf chunk -> 最近一级 parent。
        """
        return dict(self._chunk_to_parent)

    def export_parent_to_chunks(self) -> Dict[int, List[str]]:
        """
        返回 parent -> 它覆盖到的所有 leaf chunks。
        适合给 HyperGraphBuilder._build_macro_tree() 使用。
        """
        return {int(k): list(v) for k, v in self._parent_to_chunks.items()}

    def export_node_to_layer(self) -> Dict[int, int]:
        """
        返回 node index -> layer。
        后面若做更细粒度 depth 设计会有用。
        """
        return dict(self._node_to_layer)

    def export_parent_to_children(self) -> Dict[int, List[int]]:
        return {int(k): list(v) for k, v in self._parent_to_children.items()}

    def export_tree_stats(self) -> Dict[str, Any]:
        num_layers = 0
        if self._node_to_layer:
            num_layers = max(self._node_to_layer.values()) + 1

        total_parent_chunks = [len(v) for v in self._parent_to_chunks.values()]
        avg_parent_cover = float(np.mean(total_parent_chunks)) if total_parent_chunks else 0.0

        return {
            "num_layers": int(num_layers),
            "num_leaf_chunks": int(len(self._chunk_to_layer)),
            "num_parent_nodes": int(len(self._parent_to_chunks)),
            "num_child_parent_links": int(len(self._child_to_parent)),
            "avg_parent_cover_chunks": float(avg_parent_cover),
        }

    def debug_dump_tree_cache(self) -> Dict[str, Any]:
        """
        调试用，不建议正式结果里长期保留全量。
        """
        return {
            "chunk_to_layer": dict(self._chunk_to_layer),
            "chunk_to_depth": self.export_chunk_to_depth(),
            "chunk_to_ancestor_layers": self.export_chunk_to_ancestor_layers(),
            "chunk_to_parent": dict(self._chunk_to_parent),
            "parent_to_chunks": {int(k): list(v) for k, v in self._parent_to_chunks.items()},
            "node_to_layer": dict(self._node_to_layer),
            "parent_to_children": {int(k): list(v) for k, v in self._parent_to_children.items()},
        }