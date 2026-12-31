"""
Here is the colbert index for our GraphRAG
这是用于我们的 GraphRAG 的 ColBERT 索引相关代码
"""
from colbert import Indexer, Searcher
from colbert.infra import ColBERTConfig, Run, RunConfig
from pathlib import Path

from Core.Common.Logger import logger
import os
from typing import Any
from colbert.data import Queries
from Core.Index.BaseIndex import BaseIndex, ColbertNodeResult, ColbertEdgeResult


class ColBertIndex(BaseIndex):
    """VectorIndex is designed to be simple and straightforward.
    向量索引设计得简单直接。

    It is a lightweight and easy-to-use vector database for ANN search.
    它是一个轻量级且易于使用的用于近似最近邻搜索的向量数据库。
    """

    def __init__(self, config):
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 初始化 ColBERT 的配置
        self.index_config = ColBERTConfig(
            root=os.path.dirname(self.config.persist_path),  # 索引存储的根目录
            experiment=os.path.basename(self.config.persist_path),  # 实验名称
            doc_maxlen=self.config.doc_maxlen,  # 文档的最大长度
            query_maxlen=self.config.query_maxlen,  # 查询的最大长度
            nbits=self.config.nbits,  # 索引的比特数
            kmeans_niters=self.config.kmeans_niters  # K-means 聚类的迭代次数
        )

    async def _update_index(self, elements, meta_data):
        # 在 ColBERT 的运行上下文中执行索引更新操作
        with Run().context(
                RunConfig(nranks=self.config.ranks, experiment=self.index_config.experiment,
                          root=self.index_config.root)
        ):
            # 创建索引器
            indexer = Indexer(checkpoint=self.config.model_name, config=self.index_config)
            # 提取元素中的内容
            elements = [element["content"] for element in elements]
            # 对元素进行索引
            indexer.index(name=self.config.index_name, collection=elements, overwrite=True)
            # 创建搜索器
            self._index = Searcher(
                index=self.config.index_name, collection=elements, checkpoint=self.config.model_name
            )

    async def _load_index(self):
        try:
            # 从索引路径加载 ColBERT 配置
            colbert_config = ColBERTConfig.load_from_index(
                Path(self.config.persist_path) / "indexes" / self.config.index_name)
            # 创建搜索器
            searcher = Searcher(
                index=self.config.index_name, index_root=(Path(self.config.persist_path) / "indexes"),
                config=colbert_config
            )
            # 将搜索器赋值给索引对象
            self._index = searcher
            return True
        except Exception as e:
            # 记录加载索引失败的错误信息
            logger.error("Loading colbert index failed", exc_info=e)
            return False

    async def upsert(self, data: list[Any]):
        # 此方法暂时未实现
        pass

    def exist_index(self):
        # 检查索引存储路径是否存在
        return os.path.exists(self.config.persist_path)

    async def retrieval(self, query, top_k=None):
        # 如果未指定 top_k，则使用默认值
        if top_k is None:
            top_k = self._get_retrieve_top_k()
        # 执行搜索操作并返回结果
        results = tuple(self._index.search(query, k=top_k))
        return results

    async def retrieval_nodes(self, query, top_k, graph, need_score=False, tree_node=False):
        # 执行检索操作并封装结果
        result = ColbertNodeResult(*(await self.retrieval(query, top_k)))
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
        result = ColbertEdgeResult(*results)
        # 获取边的数据
        return await result.get_edge_data(graph, need_score)

    async def retrieval_batch(self, queries, top_k=None):
        # 如果未指定 top_k，则使用默认值
        if top_k is None:
            top_k = self._get_retrieve_top_k()
        try:
            if isinstance(queries, str):
                # 如果查询是字符串，将其转换为 Queries 对象
                queries = Queries(path=None, data={0: queries})
            elif not isinstance(queries, Queries):
                # 如果查询不是 Queries 对象，将其转换为 Queries 对象
                queries = Queries(data=queries)
            # 执行批量搜索操作并返回结果数据
            return self._index.search_all(queries, k=top_k).data
        except Exception as e:
            # 记录搜索失败的错误信息
            logger.exception(f"fail to search {queries} for {e}")
            return []

    def _get_retrieve_top_k(self):
        # 返回配置中指定的检索 top_k 值
        return self.config.retrieve_top_k

    def _storage_index(self):
        # 由于 ColBERT 在创建索引时会自动存储，此方法为空
        pass

    def _get_index(self):
        # 创建并返回一个新的 ColBertIndex 实例
        return ColBertIndex(self.config)

    async def _similarity_score(self, object_q, object_d):
        # 对查询对象进行编码
        encoded_q = self._index.encode(object_q, full_length_search=False)
        # 对文档对象进行编码
        encoded_d = self._index.checkpoint.docFromText(object_d).float()
        # 计算相似度得分
        real_score = encoded_q[0].matmul(encoded_d[0].T).max(
            dim=1).values.sum().detach().cpu().numpy()
        return real_score

    async def get_max_score(self, queries_):
        # 确保输入的查询是列表类型
        assert isinstance(queries_, list)
        # 对查询进行编码
        encoded_query = self._index.encode(queries_, full_length_search=False)
        # 对文档进行编码
        encoded_doc = self._index.checkpoint.docFromText(queries_).float()
        # 计算最大得分
        max_score = encoded_query[0].matmul(encoded_doc[0].T).max(dim=1).values.sum().detach().cpu().numpy()
        return max_score