import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
import igraph as ig
import numpy as np
from lazy_object_proxy.utils import await_
from scipy.sparse import csr_matrix

from Core.Common.Logger import logger
from typing import List
from Core.Common.Constants import GRAPH_FIELD_SEP
from Core.Common.Memory import Memory
from Core.Prompt import GraphPrompt
from Core.Schema.ChunkSchema import TextChunk
from Core.Schema.EntityRelation import Entity, Relationship
from Core.Common.Utils import (clean_str, build_data_for_merge, csr_from_indices, csr_from_indices_list)
from Core.Schema.TreeSchema import TreeNode
from Core.Storage.NetworkXStorage import NetworkXStorage
from Core.Utils.MergeER import MergeEntity, MergeRelationship


# 定义一个抽象基类 BaseGraph，继承自 ABC 类
class BaseGraph(ABC):

    def __init__(self, config, llm, encoder):
        # 初始化工作内存，用于存储中间数据或状态
        self.working_memory: Memory = Memory()
        # 存储构建图的配置信息
        self.config = config
        # 存储大语言模型（LLM）的实例
        self.llm = llm
        # 存储编码器实例，用于对文本等数据进行编码操作
        self.ENCODER = encoder
        # 初始化图对象，初始值为 None
        self._graph = None

        # 异步方法，用于构建或加载图
    async def build_graph(self, chunks, force: bool = False):
        """
        Builds or loads a graph based on the input chunks.

        Args:
            chunks: The input data chunks used to build the graph. 用于构建图的输入数据块
            force: Whether to re-build the graph 是否重新构建图
        Returns:
            The graph if it already exists, otherwise builds and returns the graph. 如果图已存在则返回图，否则构建并返回图
        """
        # 记录日志，表明开始为给定文档构建图
        logger.info("Starting build graph for the given documents")

        # 尝试加载图，返回图是否已存在的布尔值
        is_exist = await self._load_graph(force)
        # 如果 force 为 True 或者图不存在
        if force or not is_exist:
            # 清除当前图的相关数据
            await self._clear()
            # 根据输入的 chunks 构建图
            await self._build_graph(chunks)
            # 将构建好的图持久化到文件
            await self._persist_graph(force)
        # 记录日志，表明图构建阶段完成
        logger.info("✅ Finished the graph building stage")

    # 异步方法，用于从文件加载图
    async def _load_graph(self, force: bool = False):
        """
        Try to load the graph from the file
        尝试从文件加载图
        """
        return await self._graph.load_graph(force)

    # 获取命名空间的属性访问器
    @property
    def namespace(self):
        return None

    # 设置命名空间的属性设置器（待重写）
    @namespace.setter
    def namespace(self, namespace):
        self._graph.namespace = namespace

    # 获取实体元键的属性访问器
    @property
    def entity_metakey(self):
        # For almost of graph, entity_metakey is "entity_name" 对于大多数图，实体元键是 "entity_name"
        return "entity_name"

    # 异步方法，用于合并节点然后插入或更新节点
    async def _merge_nodes_then_upsert(self, entity_name: str, nodes_data: List[Entity]):
        # 获取指定名称的现有节点
        existing_node = await self._graph.get_node(entity_name)

        # 如果存在现有节点，构建合并数据，否则创建默认字典
        existing_data = build_data_for_merge(existing_node) if existing_node else defaultdict(list)
        # 初始化用于插入或更新节点数据的字典，按键分组
        upsert_nodes_data = defaultdict(list)
        for node in nodes_data:
            for node_key, node_value in node.as_dict.items():
                upsert_nodes_data[node_key].append(node_value)

        # 如果启用了实体描述合并，合并现有描述和新描述
        merge_description = (MergeEntity.merge_descriptions(existing_data["description"],
                                                            upsert_nodes_data[
                                                                "description"]) if self.config.enable_entity_description else None)

        # 如果有合并描述，处理实体关系摘要，否则为空字符串
        description = (
            await self._handle_entity_relation_summary(entity_name, merge_description)
            if merge_description
            else ""
        )
        # 合并源 ID
        source_id = (MergeEntity.merge_source_ids(existing_data["source_id"],
                                                  upsert_nodes_data["source_id"]))

        # 如果启用了实体类型合并，合并实体类型，否则为空字符串
        new_entity_type = (MergeEntity.merge_types(existing_data["entity_type"], upsert_nodes_data[
            "entity_type"]) if self.config.enable_entity_type else "")

        # 创建包含合并后节点数据的字典
        node_data = dict(source_id=source_id, entity_name=entity_name, entity_type=new_entity_type,
                         description=description)

        # 使用合并后的数据插入或更新节点
        await self._graph.upsert_node(entity_name, node_data=node_data)

    # 异步方法，用于合并边然后插入或更新边
    async def _merge_edges_then_upsert(self, src_id: str, tgt_id: str, edges_data: List[Relationship]) -> None:
        # 检查边是否存在并获取现有边数据
        existing_edge = await self._graph.get_edge(src_id, tgt_id) if await self._graph.has_edge(src_id,
                                                                                                 tgt_id) else None

        # 如果存在现有边，构建合并数据，否则创建默认字典
        existing_edge_data = build_data_for_merge(existing_edge) if existing_edge else defaultdict(list)

        # 初始化用于插入或更新边数据的字典，按键分组
        upsert_edge_data = defaultdict(list)
        for edge in edges_data:
            for edge_key, edge_value in edge.as_dict.items():
                upsert_edge_data[edge_key].append(edge_value)

        # 合并源 ID
        source_id = (MergeRelationship.merge_source_ids(existing_edge_data["source_id"],
                                                        upsert_edge_data["source_id"]))

        # 合并边的权重
        total_weight = (MergeRelationship.merge_weight(existing_edge_data["weight"],
                                                       upsert_edge_data["weight"]))
        # 如果启用了边描述合并，合并现有描述和新描述
        merge_description = (MergeRelationship.merge_descriptions(existing_edge_data["description"],
                                                                  upsert_edge_data[
                                                                      "description"]) if self.config.enable_edge_description else "")

        # 如果启用了边描述，处理实体关系摘要，否则为空字符串
        description = (
            await self._handle_entity_relation_summary((src_id, tgt_id), merge_description)
            if self.config.enable_edge_description
            else ""
        )

        # 如果启用了边关键字合并，合并关键字，否则为空字符串
        keywords = (MergeRelationship.merge_keywords(existing_edge_data["keywords"],
                                                     upsert_edge_data[
                                                         "keywords"]) if self.config.enable_edge_keywords else "")

        # 如果启用了边名称合并，合并关系名称，否则为空字符串
        relation_name = (MergeRelationship.merge_relation_name(existing_edge_data["relation_name"],
                                                               upsert_edge_data[
                                                                   "relation_name"]) if self.config.enable_edge_name else "")
        # 确保源节点和目标节点存在，如果不存在则插入节点
        for node_id in (src_id, tgt_id):
            if not await self._graph.has_node(node_id):
                await self._graph.upsert_node(
                    node_id,
                    node_data=dict(source_id=source_id, entity_name=node_id, entity_type="", description="")
                )

        # 创建包含合并后边数据的字典
        edge_data = dict(weight=total_weight, source_id=source_id,
                         relation_name=relation_name, keywords=keywords, description=description, src_id=src_id,
                         tgt_id=tgt_id)
        # 使用合并后的数据插入或更新边
        await self._graph.upsert_edge(src_id, tgt_id, edge_data=edge_data)

    # 抽象方法，用于提取图中的实体和它们之间的关系，由子类实现
    @abstractmethod
    def _extract_entity_relationship(self, chunk_key_pair: tuple[str, TextChunk]):
        """
        Abstract method to extract entities and the relationships between their in the graph.

        This method should be implemented by subclasses to define how node relationships are extracted.
        抽象方法，用于提取图中的实体和它们之间的关系。
        该方法应由子类实现，以定义如何提取节点关系。
        """
        pass

    # 抽象方法，用于根据输入的 chunks 构建图，由子类实现
    @abstractmethod
    def _build_graph(self, chunks):
        """
        Abstract method to build the graph based on the input chunks.

        Args:
            chunks: The input data chunks used to build the graph. 用于构建图的输入数据块

        This method should be implemented by subclasses to define how the graph is built from the input chunks.
        该方法应由子类实现，以定义如何根据输入的 chunks 构建图。
        """
        pass


    # 异步方法，通过相似性搜索来增强现有图（保留原逻辑 + 新增 MVCL 融合分支）
    async def augment_graph_by_similarity_search(self, entity_vdb=None, duplicate: bool = False):
        """
        通过相似性搜索增强现有图结构（纯 embedding 版本，不依赖 MVCL）

        策略（按优先级）：
          A) 若节点已有 embedding：直接做余弦近邻（最快、最稳、不会 dim mismatch）
          B) 若节点无 embedding 且 entity_vdb 可用：用 entity_vdb.retrieval(text) 找近邻
          C) 若都不可用：跳过增强

        兼容：
          - TreeNode / 普通 node
          - entity_vdb retrieval 同步/异步
          - upsert_edge 同步/异步
        """
        import asyncio
        import numpy as np
        from collections import defaultdict
        from sklearn.metrics.pairwise import cosine_similarity
        import tqdm

        logger.info("[Augment] Starting augment graph with similarity edges (non-MVCL)")

        # --------------------------
        # Step 1) 取节点列表
        # --------------------------
        try:
            node_list = self._graph.nodes  # 属性，不可调用
            node_count = len(node_list)
            logger.info(f"[Augment] Total nodes: {node_count}")
            if node_count <= 1:
                logger.info("[Augment] Node count too small, skip.")
                return
        except Exception as e:
            logger.error(f"[Augment] Failed to fetch nodes: {e}")
            return

        # --------------------------
        # Step 2) 提取节点 id + embedding（尽量统一）
        # --------------------------
        def _node_id(n):
            return (
                    getattr(n, "entity_name", None)
                    or getattr(n, "id", None)
                    or getattr(n, "index", None)
            )

        def _node_text(n):
            # TreeNode 常见字段 text；否则 str(n)
            return getattr(n, "text", None) or str(n)

        def _node_emb(n):
            # MVCL 已弃用：不再读 mvcl_fused / semantic，只读通用 embedding
            # 兼容：有些实现把双曲向量放在 hyp_embedding / embedding
            emb = getattr(n, "embedding", None)
            if emb is None:
                emb = getattr(n, "hyp_embedding", None)
            return emb

        ids = []
        texts = []
        embeds = []
        for n in node_list:
            nid = _node_id(n)
            if nid is None:
                continue
            ids.append(nid)
            texts.append(_node_text(n))
            e = _node_emb(n)
            embeds.append(None if e is None else np.asarray(e, dtype=np.float32).reshape(-1))

        # 统计有 embedding 的比例
        emb_ok_idx = [i for i, e in enumerate(embeds) if e is not None]
        logger.info(f"[Augment] Nodes with embedding: {len(emb_ok_idx)}/{len(ids)}")

        # --------------------------
        # Step 3) 近邻检索：优先本地余弦（embedding->topK）
        # --------------------------
        top_k = int(getattr(self.config, "similarity_top_k", 10))
        thr = float(getattr(self.config, "similarity_threshold", 0.3))
        max_w = float(getattr(self.config, "similarity_max", 1.0))

        kb_similarity = defaultdict(list)  # src_id -> [(tgt_id, score)]

        if len(emb_ok_idx) >= 2:
            # 用余弦相似度在 embedding 空间做近邻
            valid_ids = [ids[i] for i in emb_ok_idx]
            mat = np.vstack([embeds[i] for i in emb_ok_idx])  # [N, D]

            # 防止全零向量导致 NaN
            norm = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.clip(norm, 1e-12, None)

            sim = cosine_similarity(mat)  # [N,N]
            np.fill_diagonal(sim, -1.0)

            # 对每个节点取 top_k
            for ii, src in enumerate(valid_ids):
                order = np.argsort(-sim[ii])[:top_k]
                for jj in order:
                    s = float(sim[ii, jj])
                    if s < thr:
                        continue
                    tgt = valid_ids[int(jj)]
                    if (not duplicate) and tgt == src:
                        continue
                    kb_similarity[src].append((tgt, s))

            logger.info(f"[Augment] Built cosine neighbors for {len(kb_similarity)} nodes.")

        else:
            logger.warning("[Augment] Not enough node embeddings for cosine search.")

        # --------------------------
        # Step 4) 若本地 embedding 不足，再尝试 entity_vdb.retrieval(text)
        # --------------------------
        # 维度检查：不一致直接禁用 vdb，避免刷屏 dim mismatch
        if entity_vdb is not None:
            vdb_dim = getattr(getattr(entity_vdb, "config", None), "dim", None)
            # embedding.dimensions（你的 HF MiniLM 是 384）
            emb_dim = int(getattr(getattr(self.config, "embedding", None), "dimensions", 0) or 0)
            if vdb_dim is not None and emb_dim and int(vdb_dim) != int(emb_dim):
                logger.warning(
                    f"[Augment] entity_vdb dim mismatch: vdb_dim={vdb_dim}, emb_dim={emb_dim}. Disable vdb retrieval.")
                entity_vdb = None

        # 如果 kb_similarity 太少（比如没有 embedding），才走 vdb
        if entity_vdb is not None and len(kb_similarity) < max(3, node_count // 10):
            logger.info("[Augment] Falling back to entity_vdb.retrieval(text) ...")

            for n in tqdm.tqdm(node_list, total=node_count):
                src_id = _node_id(n)
                if src_id is None:
                    continue
                # 已有近邻就不重复算
                if src_id in kb_similarity and len(kb_similarity[src_id]) >= top_k:
                    continue

                try:
                    q = _node_text(n)
                    res = entity_vdb.retrieval(query=q, top_k=top_k + (0 if duplicate else 1))
                    if asyncio.iscoroutine(res):
                        res = await res

                    # 兼容 HyperbolicHNSWIndex: [(id, dist)] dist 越小越近
                    # 兼容 NodeWithScore: 有 .score / .metadata
                    pairs = []
                    if isinstance(res, list) and res:
                        if isinstance(res[0], tuple) and len(res[0]) == 2:
                            # [(id, dist)] -> score = 1/(1+dist)
                            pairs = [(str(t), 1.0 / (1.0 + float(d))) for t, d in res]
                        else:
                            # NodeWithScore-like
                            for item in res:
                                sc = getattr(item, "score", None)
                                md = getattr(item, "metadata", None)
                                tid = None
                                if isinstance(md, dict):
                                    tid = md.get("entity_name") or md.get("id") or md.get("index")
                                if tid is None:
                                    tid = getattr(item, "id", None) or getattr(item, "node_id", None)
                                if tid is not None and sc is not None:
                                    pairs.append((str(tid), float(sc)))

                    # 写入 kb_similarity（过滤自己）
                    out = []
                    for tid, sc in pairs:
                        if (not duplicate) and str(tid) == str(src_id):
                            continue
                        if sc < thr:
                            continue
                        out.append((tid, float(sc)))
                    kb_similarity[src_id] = out[:top_k]

                except Exception as e:
                    # 单点失败不影响整体
                    logger.warning(f"[Augment] vdb retrieval failed for node {src_id}: {e}")

            logger.info(f"[Augment] After vdb fallback, neighbors for {len(kb_similarity)} nodes.")

        # --------------------------
        # Step 5) 生成新边
        # --------------------------
        from Core.Schema.EntityRelation import Relationship
        from Core.Common.Utils import clean_str

        maybe_edges = defaultdict(list)
        for src_id, nns in kb_similarity.items():
            src_clean = clean_str(str(src_id))
            for idx, (tgt_id, score) in enumerate(nns):
                if idx >= top_k:
                    break
                tgt_clean = clean_str(str(tgt_id))
                if (not duplicate) and tgt_clean == src_clean:
                    continue

                # weight = similarity_max * score
                relationship = Relationship(
                    src_id=src_clean,
                    tgt_id=tgt_clean,
                    source_id="sim_augmented",
                    weight=max_w * float(score),
                    relation_name="similarity"
                )
                maybe_edges[(src_clean, tgt_clean)].append(relationship)

        logger.info(f"[Augment] Prepared {len(maybe_edges)} similarity edges.")

        # --------------------------
        # Step 6) upsert 边（同步/异步兼容）
        # --------------------------
        upsert_tasks = []
        for (src, tgt), rels in maybe_edges.items():
            try:
                w = float(np.mean([r.weight for r in rels])) if rels else 0.0
                edge_data = {
                    "relation_name": "similarity",
                    "weight": w,
                    "source_id": "sim_augmented",
                }

                ret = self._graph.upsert_edge(
                    source_node_id=src,
                    target_node_id=tgt,
                    edge_data=edge_data
                )
                if asyncio.iscoroutine(ret):
                    upsert_tasks.append(ret)
                # ret = self._graph.upsert_edge(
                #     src_id=src,
                #     tgt_id=tgt,
                #     relation_name="similarity",
                #     weight=w,
                #     source_id="sim_augmented"
                # )
                # if asyncio.iscoroutine(ret):
                #     upsert_tasks.append(ret)
            except Exception as e:
                logger.warning(f"[Augment] upsert_edge failed for {src}->{tgt}: {e}")

        if upsert_tasks:
            logger.info(f"[Augment] Executing {len(upsert_tasks)} async upserts...")
            await asyncio.gather(*upsert_tasks, return_exceptions=True)

        # --------------------------
        # Step 7) 持久化
        # --------------------------
        try:
            await self._persist_graph()
            logger.info("[Augment] ✅ Graph persisted successfully after augmentation")
        except Exception as e:
            logger.warning(f"[Augment] Graph persist failed: {e}")

        logger.info("[Augment] Finished augment graph with similarity edges (non-MVCL).")

    # 异步方法，根据输入元素构建图
    async def __graph__(self, elements: list):
        """
        Build the graph based on the input elements.
        根据输入元素构建图
        """
        # 初始化字典，用于存储聚合的节点和边信息
        maybe_nodes, maybe_edges = defaultdict(list), defaultdict(list)

        # 遍历输入元素中的每个节点和边的元组
        for m_nodes, m_edges in elements:
            # 聚合节点信息
            for k, v in m_nodes.items():
                maybe_nodes[k].extend(v)

            # 聚合边信息
            for k, v in m_edges.items():
                maybe_edges[tuple(sorted(k))].extend(v)

        # 异步合并并插入或更新节点
        await asyncio.gather(*[self._merge_nodes_then_upsert(k, v) for k, v in maybe_nodes.items()])

        # 异步合并并插入或更新边
        await asyncio.gather(*[self._merge_edges_then_upsert(k[0], k[1], v) for k, v in maybe_edges.items()])

    # 异步方法，处理实体或关系的摘要
    async def _handle_entity_relation_summary(self, entity_or_relation_name: str, description: str) -> str:
        """
           Generate a summary for an entity or relationship.

           Args:
               entity_or_relation_name (str): The name of the entity or relationship. 实体或关系的名称
               description (str): The detailed description of the entity or relationship. 实体或关系的详细描述

           Returns:
               str: The generated summary. 生成的摘要
        """

        # 使用编码器将描述编码为 token
        tokens = self.ENCODER.encode(description)

        # 检查 token 长度是否在摘要允许的最大 token 数内
        if len(tokens) < self.config.summary_max_tokens:
            return description
        # 截断描述以适应最大 token 限制
        use_description = self.ENCODER.decode(tokens[:self.config.llm_model_max_token_size])

        # 构建提示的上下文基础
        context_base = dict(
            entity_name=entity_or_relation_name,
            description_list=use_description.split(GRAPH_FIELD_SEP)
        )
        # 使用上下文基础格式化提示
        use_prompt = GraphPrompt.SUMMARIZE_ENTITY_DESCRIPTIONS.format(**context_base)
        logger.debug(f"Trigger summary: {entity_or_relation_name}")

        # 使用大语言模型异步生成摘要
        return await self.llm.aask(use_prompt, max_tokens=self.config.summary_max_tokens)

    # 异步方法，用于持久化图
    async def _persist_graph(self, force = False):
        await self._graph.persist(force)

    # 异步方法，获取节点数据
    async def nodes_data(self):
        return await self._graph.get_nodes_data()

    # 异步方法，获取节点数据
    async def diy_nodes_data(self):
        return await self._graph.get_diy_nodes_data()

    # 异步方法，获取边数据
    async def edges_data(self, need_content=True):
        return await self._graph.get_edges_data(need_content)

    # 异步方法，获取子图数据
    async def subgraphs_data(self):
        return await self._graph.get_subgraph_from_same_chunk()

    # 异步方法，获取节点元数据
    async def node_metadata(self):
        return await self._graph.get_node_metadata()

    # 异步方法，获取边元数据
    async def edge_metadata(self):
        return await self._graph.get_edge_metadata()

    # 异步方法，获取子图元数据
    async def subgraph_metadata(self):
        return await self._graph.get_subgraph_metadata()

    # 异步方法，获取稳定的最大连通分量
    async def stable_largest_cc(self):
        if isinstance(self._graph, NetworkXStorage):
            return await self._graph.get_stable_largest_cc()
        else:
            logger.exception("**Only NETWORKX is supported for finding the largest connected component.** ")
            return None

    # 异步方法，将聚类数据转换为子图
    async def cluster_data_to_subgraphs(self, cluster_data: dict):
        if isinstance(self._graph, NetworkXStorage):
            await self._graph.cluster_data_to_subgraphs(cluster_data)
        else:
            logger.exception("**Only NETWORKX is supported for constructing the cluster <-> node mapping.** ")
            return None

    # 异步方法，获取社区模式
    async def community_schema(self):
        return await self._graph.get_community_schema()

    # 异步方法，获取指定节点
    async def get_node(self, node_id):
        return await self._graph.get_node(node_id)

    # 异步方法，根据索引获取节点
    async def get_node_by_index(self, index):
        return await self._graph.get_node_by_index(index)

    # 异步方法，根据索引获取边
    async def get_edge_by_index(self, index):
        return await self._graph.get_edge_by_index(index)

    # 异步方法，根据节点索引列表获取节点
    async def get_node_by_indices(self, node_idxs):
        return await asyncio.gather(
            *[self.get_node_by_index(node_idx) for node_idx in node_idxs]
        )

    # 异步方法，根据边索引列表获取边
    async def get_edge_by_indices(self, edge_idxs):
        return await asyncio.gather(
            *[self.get_edge_by_index(edge_idx) for edge_idx in edge_idxs]
        )

    # 异步方法，获取指定源节点和目标节点之间的边
    async def get_edge(self, src, tgt):
        return await self._graph.get_edge(src, tgt)
        # 解释：该方法通过调用 _graph 对象的 get_edge 方法，异步获取指定源节点 src 和目标节点 tgt 之间的边，
        # 并返回获取到的边信息。如果边不存在，根据 _graph 对象的具体实现可能返回 None 或其他表示不存在的值。

    # 异步方法，获取图中的所有节点
    async def nodes(self):
        return await self._graph.nodes()
        # 解释：此方法调用 _graph 对象的 nodes 方法，异步获取图中的所有节点，并返回节点的相关信息，
        # 可能是节点的名称、属性等数据，具体取决于 _graph 对象的实现。

    # 异步方法，获取图中的所有边
    async def edges(self):
        return await self._graph.edges()
        # 解释：该方法通过调用 _graph 对象的 edges 方法，异步获取图中的所有边，返回的结果包含边的相关信息，
        # 例如边的源节点、目标节点、权重等，具体信息由 _graph 对象的实现决定。

    # 异步方法，获取指定节点的度（连接的边的数量）
    async def node_degree(self, node_id):
        return await self._graph.node_degree(node_id)
        # 解释：调用 _graph 对象的 node_degree 方法，传入指定的节点 ID（node_id），
        # 异步获取该节点的度，即与该节点连接的边的数量，并返回结果。

    # 异步方法，获取指定源节点和目标节点之间边的度（可能与边的权重等相关）
    async def edge_degree(self, src_id: str, tgt_id: str):
        return await self._graph.edge_degree(src_id, tgt_id)
        # 解释：通过调用 _graph 对象的 edge_degree 方法，传入源节点 ID（src_id）和目标节点 ID（tgt_id），
        # 异步获取这两个节点之间边的度，这个度的具体含义可能与边的权重、连接强度等因素有关，由 _graph 对象的实现定义。

    # 异步方法，获取指定节点的所有边
    async def get_node_edges(self, source_node_id: str):
        return await self._graph.get_node_edges(source_node_id)
        # 解释：调用 _graph 对象的 get_node_edges 方法，传入指定的源节点 ID（source_node_id），
        # 异步获取该节点的所有边的信息，并返回结果，这些边信息可能包括边的目标节点、属性等。

    # 获取节点数量的属性访问器
    @property
    def node_num(self):
        return self._graph.get_node_num()
        # 解释：这是一个属性访问器，通过调用 _graph 对象的 get_node_num 方法，获取图中节点的数量，
        # 当访问 node_num 属性时，会返回节点数量的值。

    # 获取边数量的属性访问器
    @property
    def edge_num(self):
        return self._graph.get_edge_num()
        # 解释：该属性访问器调用 _graph 对象的 get_edge_num 方法，获取图中边的数量，
        # 访问 edge_num 属性时将返回边的数量值。

    # 获取由指定节点列表诱导的子图
    def get_induced_subgraph(self, nodes: list[str]):
        return self._graph.get_induced_subgraph(nodes)
        # 解释：此方法接收一个节点名称列表（nodes）作为参数，调用 _graph 对象的 get_induced_subgraph 方法，
        # 获取由这些节点诱导的子图，并返回该子图对象。子图包含了这些节点以及它们之间的边。

    # 异步方法，获取实体到关系的映射矩阵（以稀疏矩阵形式）
    async def get_entities_to_relationships_map(self, is_directed=False):
        if self.node_num == 0:
            return csr_matrix((0, 0))

        node_neighbors = {node: list(await self._graph.neighbors(node)) for node in await self._graph.nodes()}

        # 构建 CSR 矩阵的行和列索引数据
        data = []
        for node, neighbors in node_neighbors.items():
            for neighbor in neighbors:
                # 获取边的索引（假设边索引唯一）
                edge_index = self._graph.get_edge_index(node, neighbor)
                if edge_index == -1: continue
                node_index = await self._graph.get_node_index(node)
                data.append([node_index, edge_index])
                if not is_directed:
                    neighbor_index = await self._graph.get_node_index(neighbor)
                    data.append([neighbor_index, edge_index])

        # 获取节点和边的数量
        node_count = self.node_num
        edge_count = self.edge_num
        # 构建 CSR 矩阵
        return csr_from_indices(data, shape=(node_count, edge_count))
        # 解释：该方法首先检查图中节点数量（node_num）是否为 0，如果是则返回一个空的稀疏矩阵。
        # 然后获取每个节点的邻居节点列表，对于每个节点和其邻居节点，获取它们之间边的索引和节点的索引，
        # 构建用于创建稀疏矩阵（CSR 矩阵）的行和列索引数据。最后，根据节点和边的数量以及构建好的索引数据，
        # 创建并返回实体到关系的映射稀疏矩阵。参数 is_directed 表示图是否为有向图，用于确定是否需要双向添加索引数据。

    # 异步方法，获取边的指定属性列表
    async def get_relationships_attrs(self, key):
        if self.edge_num == 0:
            return []
        lists_of_attrs = []
        for edge in await self.edges_data(False):
            lists_of_attrs.append(edge[key])
        return lists_of_attrs
        # 解释：该方法先检查图中边的数量（edge_num）是否为 0，如果是则返回空列表。
        # 然后通过调用 edges_data 方法（传入参数 False 可能表示不需要某些特定内容）获取图中的边，
        # 对于每条边，获取指定属性（由参数 key 确定）的值，并将这些值添加到 lists_of_attrs 列表中，
        # 最后返回包含所有边指定属性值的列表。

    # 异步方法，获取关系到文本块的映射矩阵（以稀疏矩阵形式）
    async def get_relationships_to_chunks_map(self, doc_chunk):
        raw_relationships_to_chunks = await self.get_relationships_attrs(key="source_id")
        # 将文本块 ID 映射到索引

        raw_relationships_to_chunks = [
            [i for i in await doc_chunk.get_index_by_merge_key(chunk_ids) if i is not None]
            for chunk_ids in raw_relationships_to_chunks
        ]
        return csr_from_indices_list(
            raw_relationships_to_chunks, shape=(len(raw_relationships_to_chunks), await doc_chunk.size)
        )
        # 解释：该方法首先调用 get_relationships_attrs 方法获取边的“source_id”属性值列表（表示关系到文本块的映射原始数据）。
        # 然后对于每个属性值列表（可能包含多个文本块 ID），通过调用 doc_chunk 的 get_index_by_merge_key 方法，
        # 将文本块 ID 映射为索引，并过滤掉 None 值。最后，根据处理后的索引数据和数据的形状，
        # 使用 csr_from_indices_list 方法创建并返回关系到文本块的映射稀疏矩阵。

    # 异步方法，获取指定源节点和目标节点之间边的权重
    async def get_edge_weight(self, src_id: str, tgt_id: str):
        return await self._graph.get_edge_weight(src_id, tgt_id)
        # 解释：调用 _graph 对象的 get_edge_weight 方法，传入源节点 ID（src_id）和目标节点 ID（tgt_id），
        # 异步获取这两个节点之间边的权重，并返回权重值。

    # 异步方法，获取指定节点的索引
    async def get_node_index(self, node_key):
        return await self._graph.get_node_index(node_key)
        # 解释：通过调用 _graph 对象的 get_node_index 方法，传入指定的节点键（node_key），
        # 异步获取该节点的索引，并返回索引值。

    # 异步方法，获取指定节点键列表对应的节点索引列表
    async def get_node_indices(self, node_keys):
        return await asyncio.gather(
            *[self.get_node_index(node_key) for node_key in node_keys]
        )
        # 解释：该方法接收一个节点键列表（node_keys）作为参数，对于列表中的每个节点键，
        # 调用 get_node_index 方法异步获取其对应的节点索引，使用 asyncio.gather 方法并发地执行这些操作，
        # 最后返回包含所有节点索引的列表。

    # 异步方法，计算个性化 PageRank 值
    async def personalized_pagerank(self, reset_prob_chunk, damping: float = 0.1):
        pageranked_probabilities = []
        igraph_ = ig.Graph.from_networkx(self._graph.graph)
        igraph_.es['weight'] = [await self.get_edge_weight(edge[0], edge[1]) for edge in list(await self.edges())]

        for reset_prob in reset_prob_chunk:
            pageranked_probs = igraph_.personalized_pagerank(vertices=range(self.node_num), damping=damping,
                                                             directed=False,
                                                             weights='weight', reset=reset_prob,
                                                             implementation='prpack')

            pageranked_probabilities.append(np.array(pageranked_probs))
        pageranked_probabilities = np.array(pageranked_probabilities)

        return pageranked_probabilities[0]
        # 解释：该方法用于计算图的个性化 PageRank 值。首先将 _graph 对象转换为 igraph 对象（igraph_），
        # 并设置边的权重为通过 get_edge_weight 方法获取的每条边的权重。然后对于 reset_prob_chunk 中的每个重置概率值，
        # 使用 igraph_ 的 personalized_pagerank 方法计算个性化 PageRank 值，将结果转换为 numpy 数组并添加到 pageranked_probabilities 列表中。
        # 最后将列表转换为 numpy 数组，并返回数组的第一个元素（具体原因可能与该方法的应用场景有关）。

    # 异步方法，获取指定节点的邻居节点
    async def get_neighbors(self, node_id: str):
        return await self._graph.neighbors(node_id)
        # 解释：调用 _graph 对象的 neighbors 方法，传入指定的节点 ID（node_id），
        # 异步获取该节点的邻居节点，并返回邻居节点的相关信息。

    # 异步方法，获取图中的所有节点（重复定义，功能同上面的 nodes 方法）
    async def get_nodes(self):
        return await self._graph.nodes()
        # 解释：此方法与 nodes 方法功能相同，调用 _graph 对象的 nodes 方法，异步获取图中的所有节点，
        # 并返回节点的相关信息。

    # 异步方法，批量查找指定起始节点的 k 跳邻居节点集合
    async def find_k_hop_neighbors_batch(self, start_nodes: list[str], k: int):
        return await self._graph.find_k_hop_neighbors_batch(start_nodes=start_nodes, k=k)  # set
        # 解释：该方法接收一个起始节点列表（start_nodes）和一个整数 k 作为参数，
        # 调用 _graph 对象的 find_k_hop_neighbors_batch 方法，异步批量查找这些起始节点的 k 跳邻居节点集合，
        # 并返回结果，结果可能是一个包含邻居节点信息的集合或列表。

    # 异步方法，批量获取指定边列表的关系名称
    async def get_edge_relation_name_batch(self, edges: list[tuple[str, str]]):
        return await self._graph.get_edge_relation_name_batch(edges=edges)
        # 解释：接收一个边的元组列表（edges，每个元组包含源节点和目标节点）作为参数，
        # 调用 _graph 对象的 get_edge_relation_name_batch 方法，异步批量获取这些边的关系名称，
        # 并返回包含关系名称的结果列表。

    # 异步方法，从指定起始节点列表获取邻居节点（可能有特定来源相关逻辑）
    async def get_neighbors_from_sources(self, start_nodes: list[str]):
        return await self._graph.get_neighbors_from_sources(start_nodes=start_nodes)
        # 解释：传入一个起始节点列表（start_nodes）作为参数，调用 _graph 对象的 get_neighbors_from_sources 方法，
        # 异步从这些起始节点获取邻居节点，返回的结果包含从特定来源相关逻辑获取的邻居节点信息。

    # 异步方法，从指定起始节点列表获取路径，截止长度默认为 5
    async def get_paths_from_sources(self, start_nodes: list[str], cutoff: int = 5) -> list[tuple[str, str, str]]:
        return await self._graph.get_paths_from_sources(start_nodes=start_nodes)
        # 解释：接收一个起始节点列表（start_nodes）和一个可选的截止长度参数（cutoff，默认为 5）作为参数，
        # 调用 _graph 对象的 get_paths_from_sources 方法，异步从这些起始节点获取路径，
        # 返回的结果是一个包含路径信息的列表，每个路径信息可能是一个包含源节点、目标节点和路径相关属性的元组。

    # 异步方法，清除图的相关数据
    async def _clear(self):
        self._graph.clear()
        # 解释：调用 _graph 对象的 clear 方法，异步清除图的相关数据，可能包括节点、边、属性等信息，
        # 使图恢复到初始的空状态。