import asyncio
import os
from typing import Any

import faiss
import numpy as np
from llama_index.core import StorageContext, load_index_from_storage, VectorStoreIndex, Settings
from llama_index.core.schema import (
    Document,
    TextNode
)
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from Core.Common.Logger import logger
from Core.Common.Utils import mdhash_id
from Core.Index.BaseIndex import BaseIndex, VectorIndexNodeResult, VectorIndexEdgeResult


class FaissIndex(BaseIndex):
    """FaissIndex is designed to be simple and straightforward.
    FaissIndex 设计得简单直接。

    It is a lightweight and easy-to-use vector database for ANN search.
    它是一个轻量级且易于使用的用于近似最近邻搜索的向量数据库。
    """

    def __init__(self, config):
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        self.embedding_model = config.embed_model
        # ✅ 子类现在再初始化索引
        self._initialize_index()
        # 初始化 SentenceTransformer 模型
        # model_path = r"D:/Program Files (x86)/modelcache/all-MiniLM-L6-v2"
        # self.embedding_model = SentenceTransformer(model_path, device="cuda")
        # self.config.embed_model=config.embed_model
        # print("config.embed_model:",self.config.embed_model)
        # print("self.embedding_model:",self.embedding_model)

        # # 兼容性修复
        # if not hasattr(config, "embed_model"):
        #     config.embed_model = self.embedding_model
        # if not hasattr(config, "embedding"):
        #     class Dummy:
        #         embed_batch_size = 16
        #     config.embedding = Dummy()
    async def retrieval(self, query, top_k):
        # 如果未指定 top_k，则使用默认值
        if top_k is None:
            top_k = self._get_retrieve_top_k()
        # 创建检索器
        retriever = self._index.as_retriever(similarity_top_k=top_k, embed_model=self.config.embed_model)
        # 对查询文本进行嵌入
        query_emb = self._embed_text(query)
        # 创建查询包
        query_bundle = QueryBundle(query_str=query, embedding=query_emb)
        # 异步执行检索操作并返回结果
        return await retriever.aretrieve(query_bundle)

    async def retrieval_nodes(self, query, top_k, graph, need_score=False, tree_node=False):
        # 执行检索操作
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
        # 执行检索操作
        results = await self.retrieval(query, top_k)
        # 封装边的检索结果
        result = VectorIndexEdgeResult(results)
        # 获取边的数据
        return await result.get_edge_data(graph, need_score)

    async def retrieval_batch(self, queries, top_k):
        # 批量检索方法暂未实现
        pass

    def _embed_text(self, text: str):
        # 对文本进行嵌入操作
        return self.embedding_model._get_text_embedding(text)

    async def _update_index(self, datas: list[dict[str, Any]], meta_data: list, force: bool):
        """更新 FaissIndex 索引，支持增量插入"""
        from Core.Common.Constants import normalize_relation
        async def process_document(data):
            unique_key = f"{data['content']}::{data.get('src_id', '')}::{data.get('tgt_id', '')}"
            doc_id = mdhash_id(unique_key)
            normalized_relation = normalize_relation(data["content"])
            src = data.get("src_id", "")
            tgt = data.get("tgt_id", "")
            text = f"{src} {normalized_relation} {tgt}".strip()

            document = Document(
                doc_id=doc_id,
                text=text,
                metadata={key: data[key] for key in meta_data},
                excluded_embed_metadata_keys=meta_data
            )
            return document

        # 异步处理文档
        documents = await asyncio.gather(*[process_document(data) for data in datas])
        texts = [doc.text for doc in documents]

        # 批量获取文本嵌入
        text_embeddings = []
        if isinstance(self.embedding_model, OpenAIEmbedding):
            batch_size = self.embedding_model.embed_batch_size
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_embeddings = self.embedding_model._get_text_embeddings(batch)
                text_embeddings.extend(batch_embeddings)
        else:
            text_embeddings = self.embedding_model._get_text_embeddings(texts)

        # 首次创建索引
        if self._index is None:
            vector_store = FaissVectorStore(
                faiss_index=faiss.IndexHNSWFlat(self.embedding_model.dimensions, 32)
            )
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            self._index = VectorStoreIndex([], storage_context=storage_context,
                                           embed_model=self.config.embed_model)

        # 创建节点并增量插入
        nodes = []
        for doc, embedding in zip(documents, text_embeddings):
            node = TextNode(text=doc.text, embedding=embedding, metadata=doc.metadata)
            nodes.append(node)
        self._index.insert_nodes(nodes)

        # 持久化索引
        self._index.storage_context.persist(persist_dir=self.config.persist_path)
        logger.info("refresh index size is {}".format(len(nodes)))

    async def _load_index(self) -> bool:
        try:
            Settings.embed_model = self.config.embed_model

            vector_store = FaissVectorStore.from_persist_dir(str(self.config.persist_path))

            storage_context = StorageContext.from_defaults(vector_store=vector_store,
                                                           persist_dir=self.config.persist_path)

            self._index = load_index_from_storage(storage_context=storage_context, embed_model=self.config.embed_model)

            return True
        except Exception as e:
            logger.error("Loading index error: {}".format(e))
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

    def _storage_index(self):
        # 将索引存储到持久化目录
        self._index.storage_context.persist(persist_dir=self.config.persist_path)

    async def _update_index_from_documents(self, docs: list[Document]):
        # 从文档列表更新索引
        refreshed_docs = self._index.refresh_ref_docs(docs)
        # 记录更新索引的大小
        logger.info("refresh index size is {}".format(len([True for doc in refreshed_docs if doc])))

    def _get_index(self):
        Settings.embed_model = self.config.embed_model
        # 防御性补充
        embed_dim = getattr(self.embedding_model, "dimensions", 384)  # 默认MiniLM维度
        vector_store = FaissVectorStore(
            faiss_index=faiss.IndexHNSWFlat(embed_dim, 32)
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex([], storage_context=storage_context, embed_model=self.config.embed_model)

    async def _similarity_score(self, object_q, object_d):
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