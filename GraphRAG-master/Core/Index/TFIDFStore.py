import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
# 从 llama_index.legacy.data_structs.data_structs 模块导入 IndexDict，用于表示索引字典
try:
    from llama_index.legacy.data_structs.data_structs import IndexDict
except ModuleNotFoundError:
    from llama_index.core.data_structs.data_structs import IndexDict
#from llama_index.legacy.data_structs.data_structs import IndexDict
# 从 llama_index.core.indices.base 模块导入 BaseIndex，作为索引的基类
from llama_index.core.indices.base import BaseIndex
# 从 llama_index.legacy.schema 模块导入 BaseNode 和 NodeWithScore，用于表示节点和带分数的节点
from llama_index.legacy.schema import BaseNode, NodeWithScore
# 从 llama_index.core.retrievers 模块导入 BaseRetriever，用于表示检索器
from llama_index.core.retrievers import BaseRetriever
# 从 llama_index.core.storage.docstore.types 模块导入 RefDocInfo，用于表示参考文档信息
from llama_index.core.storage.docstore.types import RefDocInfo
# 从 sklearn.feature_extraction.text 模块导入 TfidfVectorizer，用于计算 TF-IDF 特征
from sklearn.feature_extraction.text import TfidfVectorizer
# 从 sklearn.metrics.pairwise 模块导入 cosine_similarity，用于计算余弦相似度
from sklearn.metrics.pairwise import cosine_similarity


class TFIDFIndex(BaseIndex[IndexDict]):
    def __init__(self) -> None:
        # 初始化 TFIDFVectorizer 对象，用于计算 TF-IDF 特征
        self.vectorizer = TfidfVectorizer()
        # 初始化 TF-IDF 矩阵，初始值为 None，后续在构建索引时填充
        self.tfidf_matrix = None

    def _insert(self, nodes: Sequence[BaseNode], **insert_kwargs: Any) -> None:
        # 插入节点的方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFIndex does not support insertion yet.")

    def _delete_node(self, node_id: str, **delete_kwargs: Any) -> None:
        # 删除节点的方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFIndex does not support deletion yet.")

    def as_retriever(self, **kwargs: Any) -> BaseRetriever:
        # 将索引转换为检索器的方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFIndex does not support deletion yet.")

    @property
    def ref_doc_info(self) -> Dict[str, RefDocInfo]:
        # 获取参考文档信息的属性，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFStoreIndex does not support ref_doc_info.")

    def _build_index_from_nodes(self, nodes: List[BaseNode]):
        # 从节点构建索引的方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFStoreIndex does not support insertion yet.")

    def _build_index_from_list(self, docs_list: List[str]):
        # 使用 TFIDFVectorizer 对文档列表进行拟合和转换，计算 TF-IDF 矩阵
        self.tfidf_matrix = self.vectorizer.fit_transform(docs_list)

    def persist(self, persist_dir: str) -> None:
        # 检查目标目录是否存在
        if os.path.exists(persist_dir):
            # 如果存在，删除现有的目标目录
            shutil.rmtree(persist_dir)

        # 复制索引相关内容到目标目录（这里代码中 self.index_path 和 self.index_name 未定义，可能存在问题）
        shutil.copytree(
            Path(self.index_path) / self.index_name, Path(persist_dir) / self.index_name
        )
        # 持久化存储上下文（这里 self._storage_context 未定义，可能存在问题）
        self._storage_context.persist(persist_dir=persist_dir)

    @classmethod
    def load_from_disk(cls, persist_dir: str, index_name: str = ""):
        # 从磁盘加载索引的类方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFStoreIndex does not support load_from_disk yet.")

    def query(self, query_str: str, top_k: int = 10):
        """
        Retrieval the Tf-Idf
        使用 TF-IDF 进行检索

        Returns: list of search results.
        返回搜索结果列表
        """
        # 对查询字符串进行转换，得到查询的 TF-IDF 向量
        query_emb = self.vectorizer.transform([query_str])
        # 计算查询向量与文档的 TF-IDF 矩阵的余弦相似度
        cosine_sim = cosine_similarity(query_emb, self.tfidf_matrix).flatten()

        # 确保 top_k 不超过余弦相似度列表的长度
        top_k = min(top_k, len(cosine_sim))
        # 获取相似度最高的 top_k 个文档的索引
        idxs = cosine_sim.argsort()[::-1][:top_k]

        return idxs

    def query_batch(self, queries, top_k):
        # 批量查询的方法，目前未实现，抛出未实现错误
        raise NotImplementedError("TFIDFStoreIndex does not support query_batch yet.")