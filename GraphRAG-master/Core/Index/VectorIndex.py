from statsmodels.graphics.tukeyplot import results

from Core.Common.Utils import mdhash_id
from Core.Common.Logger import logger
import os
from typing import Any
from llama_index.core.schema import (
    Document
)
from llama_index.core import StorageContext, load_index_from_storage, VectorStoreIndex, Settings
from Core.Index.BaseIndex import BaseIndex, VectorIndexNodeResult, VectorIndexEdgeResult
import asyncio
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.schema import QueryBundle
import numpy as np


class VectorIndex(BaseIndex):
    """VectorIndex is designed to be simple and straightforward.
    向量索引设计得简单直接。

    It is a lightweight and easy-to-use vector database for ANN search.
    它是一个轻量级且易于使用的用于近似最近邻搜索（ANN）的向量数据库。
    """

    def __init__(self, config):
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 添加索引状态检查
        if not hasattr(self, "_index") or self._index is None:
            raise ValueError("索引未正确初始化！")
        print(f"1.索引已加载，包含 {len(self._index.docstore.docs)} 个文档")
        # for doc_id, node in self._index.docstore.docs.items():
        #     print(f"[DEBUG] doc_id: {doc_id}, text: {node.text}, metadata: {node.metadata}")

    async def retrieval(self, query, top_k):
        # 如果未指定 top_k，则使用默认值
        if top_k is None:
            top_k = self._get_retrieve_top_k()
        if len(self._index.docstore.docs) == 0:
            print("[WARNING] 索引中无文档！")
            return []
        retriever = self._index.as_retriever(similarity_top_k=top_k, embed_model=self.config.embed_model)
        # # 调试：直接检索前 top_k 个节点（忽略查询）
        # nodes = self._index.docstore.get_nodes(list(self._index.docstore.docs.keys())[:top_k])
        # 创建查询包，仅包含查询字符串
        query_bundle = QueryBundle(query_str=query)
        result=await retriever.aretrieve(query_bundle)
        # 异步执行检索操作并返回结果
        return result

    async def retrieval_nodes(self, query, top_k, graph, need_score=False, tree_node=False):
        #print("------------------------retrieval_nodes-------------------")
        # 执行检索操作获取结果
        results = await self.retrieval(query, top_k)
        # 封装节点检索结果
        result = VectorIndexNodeResult(results)
        if tree_node:
            # 如果需要树节点数据，则调用相应方法获取
            return await result.get_tree_node_data(graph, need_score)
        else:
            # 否则，获取普通节点数据
            return await result.get_node_data(graph, need_score)

    async def retrieval_edges(self, query, top_k, graph, need_score=False):
        # 执行检索操作获取结果
        results = await self.retrieval(query, top_k)
        # 封装边的检索结果
        result = VectorIndexEdgeResult(results)
        edge_result=await result.get_edge_data(graph, need_score)
        # 获取边的数据
        return edge_result

    async def retrieval_batch(self, queries, top_k):
        # 批量检索方法暂未实现
        pass

    async def _update_index(self, datas: list[dict[str:Any]], meta_data: list, force: bool):
       # print("-------------------------------------这里是_update_index---------------------------------------")
       #  for i, data in enumerate(datas):
       #      print(f"[DEBUG] 第 {i} 条 data: {data}")
        # async def process_document(data):
        #     # 构造唯一标识符，避免 doc_id 冲突
        #     unique_key = f"{data['content']}::{data.get('src_id', '')}::{data.get('tgt_id', '')}"
        #     doc_id = mdhash_id(unique_key)
        #     normalized_relation = self._normalize_relation(data["content"])
        #     # 处理文档数据，创建 Document 对象
        #     document = Document(
        #         doc_id=doc_id,
        #         text=normalized_relation,
        #         metadata={key: data[key] for key in meta_data},
        #         excluded_embed_metadata_keys=meta_data
        #     )
        #     print(f"[DEBUG] 构造 Document： Doc ID: {doc_id}\nText: {data['content']}")
        #     return document
        from Core.Common.Constants import normalize_relation
        async def process_document(data):

            unique_key = f"{data['content']}::{data.get('src_id', '')}::{data.get('tgt_id', '')}"
            doc_id = mdhash_id(unique_key)
            normalized_relation = normalize_relation(data["content"])

            # 构造更丰富的文本内容用于向量检索
            src = data.get("src_id", "")
            tgt = data.get("tgt_id", "")
            text = f"{src} {normalized_relation} {tgt}".strip()

            document = Document(
                doc_id=doc_id,
                text=text,
                metadata={key: data[key] for key in meta_data},
                excluded_embed_metadata_keys=meta_data
            )
            #print(f"[DEBUG] 构造 Document： Doc ID: {doc_id}\nText: {text}")
            return document

        # 异步处理所有文档数据
        documents = await asyncio.gather(*[process_document(data) for data in datas])
        # 创建简单节点解析器
        parser = SimpleNodeParser.from_defaults()
        # 从文档中获取节点
        nodes = parser.get_nodes_from_documents(documents)
        # 创建向量存储索引
        # self._index = VectorStoreIndex(nodes)
        #每次调用 _update_index 时，原来代码 self._index = VectorStoreIndex(nodes) 会 新建索引并覆盖原有数据，导致之前的节点丢失。这是索引始终为空的核心原因。
        # 关键修正：增量插入节点，而非重建索引
        if self._index is None:
            # 首次创建索引
            self._index = VectorStoreIndex(nodes, embed_model=self.config.embed_model)  # 显式指定嵌入模型
        else:
            # 增量插入节点
            self._index.insert_nodes(nodes)
        self._storage_index()  # 新增：保存索引到磁盘
        # 记录更新索引的大小
        logger.info("refresh index size is {}".format(len(nodes)))


    # async def _load_index(self) -> bool:
    #     try:
    #         # 设置嵌入模型
    #         Settings.embed_model = self.config.embed_model
    #
    #         # 创建存储上下文，指定持久化目录
    #         storage_context = StorageContext.from_defaults(persist_dir=self.config.persist_path)
    #         # 从存储上下文加载索引
    #         self._index = load_index_from_storage(storage_context)
    #         return True
    #     except Exception as e:
    #         # 记录加载索引失败的错误信息
    #         logger.error("Loading index error: {}".format(e))
    #         return False
    async def _load_index(self) -> bool:
        """加载持久化索引"""
        try:
            storage_context = StorageContext.from_defaults(
                persist_dir=self.config.persist_path
            )
            self._index = load_index_from_storage(storage_context)
            logger.info("索引加载成功")
            return True
        except Exception as e:
            logger.error(f"加载失败: {e}")
            return False

    async def upsert(self, data: dict[str: Any]):
        # 插入或更新数据的方法暂未实现
        pass

    def exist_index(self):
        # 检查索引存储路径是否存在
        return os.path.exists(self.config.persist_path)

    def _get_retrieve_top_k(self):
        # 返回配置中指定的检索 top_k 值
        return self.config.retrieve_top_k

    # def _storage_index(self):
    #     # 将索引存储到持久化目录
    #     self._index.storage_context.persist(persist_dir=self.config.persist_path)
    def _storage_index(self):
        """持久化索引"""
        if self._index is not None:
            self._index.storage_context.persist(
                persist_dir=self.config.persist_path
            )
            logger.info(f"索引已保存至 {self.config.persist_path}")
    async def _update_index_from_documents(self, docs: list[Document]):
        # 从文档列表更新索引
        refreshed_docs = self._index.refresh_ref_docs(docs)

        # 记录更新索引的大小
        logger.info("refresh index size is {}".format(len([True for doc in refreshed_docs if doc])))

    # def _get_index(self):
    #     # 设置嵌入模型
    #     Settings.embed_model = self.config.embed_model
    #
    #     # 创建一个空的向量存储索引
    #     return VectorStoreIndex([])

    def _get_index(self):
        """创建新向量索引"""
        from llama_index.core import VectorStoreIndex
        return VectorStoreIndex(nodes=[])  # 假设初始为空

    async def _similarity_score(self, object_q, object_d):
        print("_similarity_score被调用")
        # 目前对于基于 llama_index 的向量数据库，不需要计算相似度得分
        pass

    async def retrieval_nodes_with_score_matrix(self, query_list, top_k, graph):
        if isinstance(query_list, str):
            # 如果查询列表是字符串，将其转换为列表
            query_list = [query_list]
        # 异步执行多个查询的节点检索操作
        results = await asyncio.gather(
            *[self.retrieval_nodes(query, top_k, graph, need_score=True) for query in query_list])
        # 初始化重置概率矩阵
        reset_prob_matrix = np.zeros((len(query_list), graph.node_num))
        entity_indices = []
        scores = []

        async def set_idx_score(idx, res):
            for entity, score in zip(res[0], res[1]):
                # 获取实体的索引
                entity_indices.append(await graph.get_node_index(entity["entity_name"]))
                scores.append(score)

        # 异步设置实体索引和得分
        await asyncio.gather(*[set_idx_score(idx, res) for idx, res in enumerate(results)])
        # 将得分填入重置概率矩阵
        reset_prob_matrix[np.arange(len(query_list)).reshape(-1, 1), entity_indices] = scores
        # 计算所有实体的权重
        all_entity_weights = reset_prob_matrix.max(axis=0)  # (1, #all_entities)

        # 对得分进行归一化
        all_entity_weights /= all_entity_weights.sum()
        return all_entity_weights

    # @staticmethod
    # def _normalize_relation(relation: str) -> str:
    #     """将关系名标准化为预定义的形式"""
    #     from Core.Common.Constants import RELATION_ALIAS_MAPPING
    #     return RELATION_ALIAS_MAPPING.get(relation.lower(), relation.lower())
