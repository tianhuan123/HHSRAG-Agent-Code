import asyncio
import json

import numpy as np

from Core.Common.Constants import GRAPH_FIELD_SEP, TOKEN_TO_CHAR_RATIO
from Core.Common.Logger import logger
from Core.Common.Utils import truncate_list_by_token_size, split_string_by_multi_markers, min_max_normalize, \
    to_str_by_maxtokens
from Core.Retriever.BaseRetriever import BaseRetriever
from Core.Retriever.RetrieverFactory import register_retriever_method
from Core.Storage.TreeGraphStorage import TreeGraphStorage

class ChunkRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        """
        初始化 ChunkRetriever 类。
        :param kwargs: 包含配置和其他参数的关键字参数。
        """
        # 从关键字参数中提取配置
        config = kwargs.pop("config")
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 定义支持的检索模式列表
        self.mode_list = ["entity_occurrence", "ppr", "from_relation", "aug_ppr","entity_occurrence_need_score","vdb"]
        # 定义检索器类型
        self.type = "chunk"
        # 将其他关键字参数设置为实例属性
        for key, value in kwargs.items():
            setattr(self, key, value)

    @register_retriever_method(type="chunk", method_name="vdb")
    async def _find_relevant_chunks_by_vdb(
            self,
            seed,
            need_score: bool = False,
            query_struct_vec=None,
            index_to_chunk_key=None,
            query_sem_vec=None,
            sem_map=None,
    ):
        """
        VDB（Vector Database）模式下的 chunk 检索方法。

        ✅ 对齐 HhsQuery 的“混合版”约定：
        - need_score=True  -> 返回 (chunk_keys: List[str], scores: List[float])
        - need_score=False -> 返回 chunk_texts: List[str]

        参数：
        - query_sem_vec: 必须，query 的语义向量
        - sem_map: {node_id: vec}，leaf 节点的语义向量字典
        - index_to_chunk_key: {node_id: chunk_key}，用于把 node 映射到 chunk_key
        """
        if query_sem_vec is None:
            raise ValueError("[ChunkRetriever:vdb] query_sem_vec must be provided for vdb mode")

        if sem_map is None or len(sem_map) == 0:
            logger.warning("[ChunkRetriever:vdb] sem_map is empty")
            return ([], []) if need_score else []

        if index_to_chunk_key is None or len(index_to_chunk_key) == 0:
            logger.warning("[ChunkRetriever:vdb] index_to_chunk_key is empty")
            return ([], []) if need_score else []

        try:
            # 1) 构建 node_ids + 向量矩阵（只保留能映射到 chunk_key 的 node）
            node_ids = []
            vecs = []
            for nid, v in sem_map.items():
                if nid not in index_to_chunk_key:
                    continue
                try:
                    vv = np.asarray(v, dtype=np.float32).reshape(-1)
                    if vv.ndim != 1 or vv.size == 0:
                        continue
                    node_ids.append(nid)
                    vecs.append(vv)
                except Exception:
                    continue

            if not node_ids:
                logger.warning("[ChunkRetriever:vdb] no valid nodes after filtering by index_to_chunk_key")
                return ([], []) if need_score else []

            node_sem_mat = np.vstack(vecs).astype(np.float32)  # [N, D]

            # 2) 归一化
            q = np.asarray(query_sem_vec, dtype=np.float32).reshape(-1)
            q_norm = q / (np.linalg.norm(q) + 1e-12)
            node_norm = node_sem_mat / (np.linalg.norm(node_sem_mat, axis=1, keepdims=True) + 1e-12)

            # 3) 余弦相似度排序
            sims = (q_norm @ node_norm.T).flatten()  # [N]
            idx_sorted = np.argsort(-sims)

            # 你原来是 top_k * 1，这里保留；但做越界保护
            top_n = int(getattr(self.config, "top_k", 10)) * 1
            top_n = max(1, min(top_n, len(idx_sorted)))
            top_idx = idx_sorted[:top_n]

            # 4) 取 chunk_keys（对齐 HhsQuery：local rerank 需要 chunk_key）
            chunk_keys = [str(index_to_chunk_key[node_ids[i]]) for i in top_idx]
            scores = [float(sims[i]) for i in top_idx]

            # ✅ need_score=True：返回 (chunk_keys, scores)
            if need_score:
                return chunk_keys, scores

            # 5) need_score=False：返回 chunk 文本（保持你原来习惯）
            tasks = [self.doc_chunk.get_data_by_key(ck) for ck in chunk_keys]
            chunks_data = await asyncio.gather(*tasks)

            chunk_texts = []
            for obj in chunks_data:
                if obj is None:
                    continue
                txt = getattr(obj, "content", None)
                if txt is None:
                    try:
                        txt = str(obj)
                    except Exception:
                        continue
                chunk_texts.append(txt)

            return chunk_texts

        except Exception as e:
            logger.warning(f"[ChunkRetriever:vdb] semantic chunk retrieval failed: {e}")
            return ([], []) if need_score else []

    @register_retriever_method(type="chunk", method_name="entity_occurrence_need_score")
    async def _find_relevant_chunks_from_entity_occurrence_need_score(
            self, node_datas: list[dict], need_score: bool = False
    ):
        """
        兼容 entity_occurrence_need_score 的最终版本
        - 修复所有 await 同步函数的问题
        - 正确处理 TreeGraphStorage 同步边结构
        - 仅对 chunk & node 获取进行 await
        """
        #print("========= entity_occurrence_need_score START =========")

        if not node_datas:
            return ([], []) if need_score else []
        # ----------------------------------------------------
        # 阶段一：解析节点文本为 text_units
        # ----------------------------------------------------
        #print("--------- 阶段一：解析 text_units ---------")

        text_units = [
            split_string_by_multi_markers(
                json.dumps(dp.text, ensure_ascii=False) if isinstance(dp.text, dict) else str(dp.text),
                [GRAPH_FIELD_SEP]
            )
            for dp in node_datas
        ]
        # ----------------------------------------------------
        # ------------------ 阶段二：获取每个节点的一跳邻居（异步） ------------------
        #print("--------- 阶段二：获取 edges（异步）---------")
        edges = []
        for dp in node_datas:
            try:
                edge_list = await self.graph.get_node_edges(str(dp.index))  # async 方法必须 await
                edges.append(edge_list)
                #print(f"edges for node {dp.index}: {edge_list}")
            except Exception as e:
                print(f"[ERROR] get_node_edges({dp.index}) failed: {e}")
                edges.append([])

        # ----------------------------------------------------
        # 阶段三：收集一跳邻居节点ID
        # ----------------------------------------------------
        #print("--------- 阶段三：收集一跳邻居节点 ---------")

        all_one_hop_nodes = set()
        for e_list in edges:
            if e_list:
                for e in e_list:
                    # 边格式 [('10','0'), ...] → e[1] 是目标
                    all_one_hop_nodes.add(e[1])



        # ----------------------------------------------------
        # 阶段四：批量异步获取一跳邻居节点数据
        # ----------------------------------------------------
        #print("--------- 阶段四：获取一跳邻居 node 数据 ---------")

        all_one_hop_nodes_data = await asyncio.gather(
            *[self.graph.get_node(str(n)) for n in all_one_hop_nodes]
        )

        # ----------------------------------------------------
        # 阶段五：构建一跳邻居文本查找表
        # ----------------------------------------------------
        #print("--------- 阶段五：构建邻居文本单元 lookup ---------")

        all_one_hop_text_units_lookup = {
            str(k): set(
                split_string_by_multi_markers(
                    json.dumps(v.text, ensure_ascii=False) if isinstance(v.text, dict) else str(v.text),
                    [GRAPH_FIELD_SEP]
                )
            )
            for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
            if v is not None
        }
        # ----------------------------------------------------
        # 阶段六：构建当前节点 lookup
        # ----------------------------------------------------
        # print("--------- 阶段六：构建 text_unit lookup ---------")

        all_text_units_lookup = {}
        for idx, (dp, tu, es) in enumerate(zip(node_datas, text_units, edges)):
            c_id = getattr(dp, "chunk_key", None)
            if c_id is None:
                continue#排斥了摘要节点
            if c_id in all_text_units_lookup:
                continue

            # relation_counts 基于邻居匹配度计算
            # relation_counts = 0
            # for e in es:
            #     tgt = e[1]
            #     if tgt in all_one_hop_text_units_lookup:
            #         if c_id in all_one_hop_text_units_lookup[tgt]: relation_counts += 1
            # relation_counts 基于邻居匹配度计算
            relation_counts = 0
            for e in es:
                tgt = e[1]
                tgt_node = await self.graph.get_node(str(tgt))
                tgt_key = getattr(tgt_node, "chunk_key", None)
                if tgt_key and c_id in all_one_hop_text_units_lookup.get(tgt_key, set()):
                    relation_counts += 1

            # 异步读取 chunk
            chunk_obj = await self.doc_chunk.get_data_by_key(c_id)

            if chunk_obj is None:
                continue

            chunk_content = getattr(chunk_obj, "content", None)
            if chunk_content is None:
                try:
                    chunk_content = str(chunk_obj)
                except Exception:
                    continue

            all_text_units_lookup[c_id] = {
                "data": chunk_content,
                "order": idx,
                "relation_counts": relation_counts,
            }
        # for idx, (tu, es, node) in enumerate(zip(text_units, edges, node_datas)):
        #     for _ in tu:
        #         c_id = getattr(node, "chunk_key", None)  # ✅ 使用节点自带的 chunk_key
        #         if c_id is None:
        #             continue
        #         if c_id in all_text_units_lookup:
        #             continue#去重
        #         # relation_counts 基于邻居匹配度计算
        #         relation_counts = 0
        #         for e in es:
        #             tgt = e[1]
        #             if tgt in all_one_hop_text_units_lookup:
        #                 if c_id in all_one_hop_text_units_lookup[tgt]:
        #                     relation_counts += 1
        #
        #         # 异步读取 chunk
        #         chunk_obj = await self.doc_chunk.get_data_by_key(c_id)
        #         if chunk_obj is None:
        #             continue
        #
        #         chunk_content = getattr(chunk_obj, "content", None)
        #         if chunk_content is None:
        #             try:
        #                 chunk_content = str(chunk_obj)
        #             except Exception:
        #                 continue
        #
        #         all_text_units_lookup[c_id] = {
        #             "data": chunk_content,
        #             "order": idx,
        #             "relation_counts": relation_counts,
        #         }

        # 去除空内容
        all_text_units_lookup = {
            k: v for k, v in all_text_units_lookup.items()
            if v["data"] is not None
        }

        # ----------------------------------------------------
        # 阶段七：排序
        # ----------------------------------------------------
        #print("--------- 阶段七：排序 ---------")

        all_text_units = sorted(
            [{"id": k, **v} for k, v in all_text_units_lookup.items()],
            key=lambda x: (x["order"], -x["relation_counts"])
        )

        # ----------------------------------------------------
        # 阶段八：token 截断
        # ----------------------------------------------------
        #print("--------- 阶段八：token 截断 ---------")

        all_text_units = truncate_list_by_token_size(
            all_text_units,
            key=lambda x: x["data"],
            max_token_size=self.config.local_max_token_for_text_unit,
        )

        # ----------------------------------------------------
        # 阶段九：抽取最终 chunks 与 score
        # ----------------------------------------------------
        #print("--------- 阶段九：生成返回内容 ---------")

        chunks = [t["data"] for t in all_text_units]
        scores = [t["relation_counts"] + 1.0 for t in all_text_units]

        #print("========= entity_occurrence_need_score END =========")

        return (chunks, scores) if need_score else chunks

    @register_retriever_method(type="chunk", method_name="entity_occurrence")
    async def _find_relevant_chunks_from_entity_occurrence(self, node_datas: list[dict]):
        """
        根据实体出现情况查找相关的数据块。
        :param node_datas: 包含节点数据的字典列表。
        :return: 相关的数据块列表。
        """
        if len(node_datas) == 0:
            return None
        # 将节点数据中的 source_id 按分隔符分割成文本单元列表
        text_units = [
            split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
            for dp in node_datas
        ]
        # 异步获取每个节点的边信息
        edges = await asyncio.gather(
            *[self.graph.get_node_edges(dp["entity_name"]) for dp in node_datas]
        )
        # 收集所有节点的一跳邻居节点
        all_one_hop_nodes = set()
        for this_edges in edges:
            if not this_edges:
                continue
            all_one_hop_nodes.update([e[1] for e in this_edges])
        all_one_hop_nodes = list(all_one_hop_nodes)
        # 异步获取所有一跳邻居节点的数据
        all_one_hop_nodes_data = await asyncio.gather(
            *[self.graph.get_node(e) for e in all_one_hop_nodes]
        )
        # 构建一跳邻居节点的文本单元查找表
        all_one_hop_text_units_lookup = {
            k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
            for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
            if v is not None
        }
        # 构建所有文本单元的查找表
        all_text_units_lookup = {}
        for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
            for c_id in this_text_units:
                if c_id in all_text_units_lookup:
                    continue
                relation_counts = 0
                for e in this_edges:
                    if (
                            e[1] in all_one_hop_text_units_lookup
                            and c_id in all_one_hop_text_units_lookup[e[1]]
                    ):
                        relation_counts += 1
                all_text_units_lookup[c_id] = {
                    "data": await self.doc_chunk.get_data_by_key(c_id),
                    "order": index,
                    "relation_counts": relation_counts,
                }
        if any([v is None for v in all_text_units_lookup.values()]):
            # 如果查找表中存在 None 值，记录警告信息
            logger.warning("Text chunks are missing, maybe the storage is damaged")
        # 将查找表转换为包含数据块信息的列表
        all_text_units = [
            {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
        ]
        # 对数据块列表进行排序
        all_text_units = sorted(
            all_text_units, key=lambda x: (x["order"], -x["relation_counts"])
        )
        # 根据最大令牌数量限制对数据块列表进行截断
        all_text_units = truncate_list_by_token_size(
            all_text_units,
            key=lambda x: x["data"],
            max_token_size=self.config.local_max_token_for_text_unit,
        )
        # 提取数据块的内容
        all_text_units = [t["data"] for t in all_text_units]

        return all_text_units

    @register_retriever_method(type="chunk", method_name="from_relation")
    async def _find_relevant_chunks_from_relationships(self, seed: list[dict]):
        """
        根据关系查找相关的数据块。
        :param seed: 包含关系数据的字典列表。
        :return: 相关的数据块列表。
        """
        # 将关系数据中的 source_id 按分隔符分割成文本单元列表
        text_units = [
            split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
            for dp in seed
        ]

        # 构建所有文本单元的查找表
        all_text_units_lookup = {}

        for index, unit_list in enumerate(text_units):
            for c_id in unit_list:
                if c_id not in all_text_units_lookup:
                    all_text_units_lookup[c_id] = {
                        "data": await self.doc_chunk.get_data_by_key(c_id),
                        "order": index,
                    }

        if any([v is None for v in all_text_units_lookup.values()]):
            # 如果查找表中存在 None 值，记录警告信息
            logger.warning("Text chunks are missing, maybe the storage is damaged")
        # 将查找表转换为包含数据块信息的列表
        all_text_units = [
            {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
        ]
        # 对数据块列表进行排序
        all_text_units = sorted(all_text_units, key=lambda x: x["order"])
        # 根据最大令牌数量限制对数据块列表进行截断
        all_text_units = truncate_list_by_token_size(
            all_text_units,
            key=lambda x: x["data"],
            max_token_size=self.config.local_max_token_for_text_unit,
        )
        # 提取数据块的内容
        all_text_units = [t["data"] for t in all_text_units]

        return all_text_units

    @register_retriever_method(type="chunk", method_name="ppr")
    async def _find_relevant_chunks_by_ppr(self, query, seed_entities: list[dict], link_entity=False):
        """
        使用个性化 PageRank（PPR）算法查找相关的数据块。
        :param query: 用户输入的查询字符串。
        :param seed_entities: 种子实体的字典列表。
        :param link_entity: 是否链接实体，布尔值。
        :return: 排序后的数据块列表和对应的分数列表。
        """
        if link_entity:
            # 如果需要链接实体，调用 link_query_entities 方法进行实体链接
            seed_entities = await self.link_query_entities(seed_entities)
        # 获取实体到边的矩阵
        entity_to_edge_mat = await self.entities_to_relationships.get()
        # 获取关系到数据块的矩阵
        relationship_to_chunk_mat = await self.relationships_to_chunks.get()
        # 创建一个向量，用于表示节点的 PageRank 值
        if len(seed_entities) == 0:
            node_ppr_matrix = np.ones(self.graph.node_num) / self.graph.node_num
        else:
            # 运行个性化 PageRank 算法
            node_ppr_matrix = await self._run_personalized_pagerank(query, seed_entities)
        # 计算边的概率
        edge_prob = entity_to_edge_mat.T.dot(node_ppr_matrix)
        # 计算数据块的 PageRank 概率
        ppr_chunk_prob = relationship_to_chunk_mat.T.dot(edge_prob)
        # 对数据块的 PageRank 概率进行归一化处理
        ppr_chunk_prob = min_max_normalize(ppr_chunk_prob)
        # 对数据块的索引按 PageRank 概率进行排序
        sorted_doc_ids = np.argsort(ppr_chunk_prob, kind='mergesort')[::-1]
        # 获取排序后的数据块的分数
        sorted_scores = ppr_chunk_prob[sorted_doc_ids]
        # 获取前 top_k 个数据块
        top_k = self.config.top_k
        sorted_docs = await self.doc_chunk.get_data_by_indices(sorted_doc_ids[:top_k])
        return sorted_docs, sorted_scores[:top_k]

    @register_retriever_method(type="chunk", method_name="aug_ppr")
    async def _find_relevant_chunks_by_ppr(self, query, seed_entities: list[dict]):
        """
        使用增强的个性化 PageRank（aug_ppr）算法查找相关的数据块、实体和关系，并将结果转换为字符串。
        :param query: 用户输入的查询字符串。
        :param seed_entities: 种子实体的字典列表。
        :return: 包含实体、关系和数据块信息的字符串。
        """
        # 获取实体到边的矩阵
        entity_to_edge_mat = await self.entities_to_relationships.get()
        # 获取关系到数据块的矩阵
        relationship_to_chunk_mat = await self.relationships_to_chunks.get()
        # 运行个性化 PageRank 算法
        node_ppr_matrix = await self._run_personalized_pagerank(query, seed_entities)
        # 计算边的概率
        edge_prob = entity_to_edge_mat.T.dot(node_ppr_matrix)
        # 计算数据块的 PageRank 概率
        ppr_chunk_prob = relationship_to_chunk_mat.T.dot(edge_prob)
        # 对数据块的索引按 PageRank 概率进行排序
        sorted_doc_ids = np.argsort(ppr_chunk_prob, kind='mergesort')[::-1]
        # 对实体的索引按 PageRank 概率进行排序
        sorted_entity_ids = np.argsort(node_ppr_matrix, kind='mergesort')[::-1]
        # 对关系的索引按概率进行排序
        sorted_relationship_ids = np.argsort(edge_prob, kind='mergesort')[::-1]

        # 获取排序后的数据块
        sorted_docs = await self.doc_chunk.get_data_by_indices(sorted_doc_ids)
        # 获取排序后的实体
        sorted_entities = await self.graph.get_node_by_indices(sorted_entity_ids)
        # 获取排序后的关系
        sorted_relationships = await self.graph.get_edge_by_indices(sorted_relationship_ids)
        # 将实体、关系和数据块信息转换为字符串
        return to_str_by_maxtokens(max_chars={
            "entities": self.config.entities_max_tokens * TOKEN_TO_CHAR_RATIO,
            "relationships": self.config.relationships_max_tokens * TOKEN_TO_CHAR_RATIO,
            "chunks": self.config.local_max_token_for_text_unit * TOKEN_TO_CHAR_RATIO,
        }, entities=sorted_entities, relationships=sorted_relationships, chunks=sorted_docs)