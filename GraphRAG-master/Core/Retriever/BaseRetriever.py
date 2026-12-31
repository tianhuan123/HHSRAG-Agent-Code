import asyncio
from abc import ABC
from Core.Common.Utils import truncate_list_by_token_size
from Core.Common.Logger import logger
import numpy as np
import asyncio
from Core.Retriever.RetrieverFactory import get_retriever_operator


class BaseRetriever(ABC):
    def __init__(self, config):
        # 初始化配置，将传入的配置对象保存到实例属性中
        self.mode_list = None
        self.config = config

    async def retrieve_relevant_content(self, **kwargs):
        """
        为给定的查询找到相关的上下文。
        从传入的关键字参数中提取检索模式，并根据模式调用相应的检索函数。
        :param kwargs: 包含检索相关参数的关键字参数，其中必须包含 "mode" 参数指定检索模式。
        :return: 检索到的相关内容，如果模式无效则返回 None。
        """
        mode = kwargs.pop("mode")
        if mode not in self.mode_list:
            # 如果模式不在允许的模式列表中，记录警告信息
            logger.warning(f"Invalid mode: {mode}")
            return None

        # 根据检索器类型和模式获取相应的检索操作函数
        retrieve_fun = get_retriever_operator(self.type, mode)
        # 调用检索操作函数并返回结果
        return await retrieve_fun(self, **kwargs)

    async def _construct_relationship_context(self, edge_datas: list[dict]):
        """
        构建关系上下文，对边数据进行处理和筛选。
        :param edge_datas: 包含边数据的字典列表，每个字典包含边的源节点、目标节点等信息。
        :return: 处理和筛选后的边数据列表。
        """
        if not all([n is not None for n in edge_datas]):
            # 如果边数据中存在 None 值，记录警告信息，可能表示存储损坏
            logger.warning("Some edges are missing, maybe the storage is damaged")
        # 异步获取每条边的度数
        edge_degree = await asyncio.gather(
            *[self.graph.edge_degree(r["src_id"], r["tgt_id"]) for r in edge_datas]
        )
        # 将边的度数添加到边数据字典中，并过滤掉 None 值的边数据
        edge_datas = [
            {"src_id": v["src_id"], "tgt_id": v["tgt_id"], "rank": d, **v}
            for v, d in zip(edge_datas, edge_degree)
            if v is not None
        ]
        # 根据边的排名和权重对边数据进行降序排序
        edge_datas = sorted(
            edge_datas, key=lambda x: (x["rank"], x["weight"]), reverse=True
        )
        # 根据最大令牌数量限制对边数据进行截断
        edge_datas = truncate_list_by_token_size(
            edge_datas,
            key=lambda x: x["description"],
            max_token_size=self.config.max_token_for_global_context,
        )
        return edge_datas

    async def _run_personalized_pagerank(self, query, query_entities):
        """
        运行个性化 PageRank 算法。
        :param query: 用户输入的查询字符串。
        :param query_entities: 从查询中提取的实体列表。
        :return: 个性化 PageRank 算法的结果。
        """
        # 初始化重置概率矩阵
        reset_prob_matrix = np.zeros(self.graph.node_num)

        if self.config.use_entity_similarity_for_ppr:
            # 使用实体相似度计算重置概率矩阵，这里重新实现了 FastGraphRAG 的关键思想
            # 可以参考源代码获取更多详细信息：https://github.com/circlemind-ai/fast-graphrag/tree/main
            # 使用实体相似度检索节点并获取得分矩阵，加到重置概率矩阵上
            reset_prob_matrix += await self.entities_vdb.retrieval_nodes_with_score_matrix(query_entities, top_k=1,
                                                                                           graph=self.graph)
            # 对链接的实体运行个性化 PageRank，再次检索节点并获取得分矩阵加到重置概率矩阵上
            reset_prob_matrix += await self.entities_vdb.retrieval_nodes_with_score_matrix(query,
                                                                                           top_k=self.config.top_k_entity_for_ppr,
                                                                                           graph=self.graph)
        else:
            # 根据实体出现的文档数量设置检索文档的权重，更多细节请参考 HippoRAG 代码：https://github.com/OSU-NLP-Group/HippoRAG/tree/main
            if not hasattr(self, "entity_chunk_count"):
                # 首次使用时，将实体-块计数矩阵注册到类中
                e2r = await self.entities_to_relationships.get()
                r2c = await self.relationships_to_chunks.get()
                c2e = e2r.dot(r2c).T
                c2e[c2e.nonzero()] = 1
                self.entity_chunk_count = c2e.sum(0).T

            for entity in query_entities:
                # 获取实体在图中的节点索引
                entity_idx = await self.graph.get_node_index(entity["entity_name"])
                if self.config.node_specificity:
                    if self.entity_chunk_count[entity_idx] == 0:
                        weight = 1
                    else:
                        weight = 1 / float(self.entity_chunk_count[entity_idx])
                    reset_prob_matrix[entity_idx] = weight
                else:
                    reset_prob_matrix[entity_idx] = 1.0

        # TODO: 作为我们 NetworkXGraph 类中的一个方法，或者直接使用 networkx 图
        # 将图转换为 igraph 格式
        return await self.graph.personalized_pagerank([reset_prob_matrix])

    async def link_query_entities(self, query_entities):
        """
        将查询实体链接到图中的节点。
        :param query_entities: 从查询中提取的实体列表。
        :return: 链接后的实体列表。
        """
        entities = []
        for query_entity in query_entities:
            # 使用实体向量数据库检索节点数据，只取排名第一的节点
            node_datas = await self.entities_vdb.retrieval_nodes(query_entity, top_k=1, graph=self.graph)
            entities.append(node_datas[0])

        return entities