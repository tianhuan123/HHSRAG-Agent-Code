import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from llama_index.legacy.data_structs.data_structs import IndexDict
from llama_index.legacy.schema import BaseNode, NodeWithScore

from llama_index.core.indices.base import BaseIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.storage.docstore.types import RefDocInfo
from colbert import Indexer, Searcher
from colbert.infra import ColBERTConfig, Run, RunConfig

class ColbertIndex(BaseIndex[IndexDict]):
    """
    Store for ColBERT v2 with PLAID indexing.
    用于具有PLAID索引的ColBERT v2的存储类。

    ColBERT is a neural retrieval method that tends to work
    well in a zero-shot setting on out of domain datasets, due
    to it's use of token-level encodings (rather than sentence or
    chunk level)
    ColBERT是一种神经检索方法，由于它使用词元级别的编码（而非句子或块级别 ），往往能在零样本设置下对域外数据集表现良好。

    Parameters:
    index_path: directory containing PLAID index files.
        PLAID索引文件所在的目录。
    model_name: ColBERT hugging face model name.
        Default: "colbert-ir/colbertv2.0".
        ColBERT在Hugging Face上的模型名称，默认值为"colbert-ir/colbertv2.0"。
    show_progress: whether to show progress bar when building index.
        Default: False. noop for ColBERT for now.
        构建索引时是否显示进度条，目前对ColBERT无实际作用，默认值为False。
    nbits: number of bits to quantize the residual vectors. Default: 2.
        对残差向量进行量化的比特数，默认值为2。
    kmeans_niters: number of kmeans clustering iterations. Default: 1.
        kmeans聚类的迭代次数，默认值为1。
    gpus: number of GPUs to use for indexing. Default: 0.
        索引构建时使用的GPU数量，默认值为0。
    rank: number of ranks to use for indexing. Default: 1.
        索引构建时使用的rank数量，默认值为1。
    doc_maxlen: max document length. Default: 120.
        文档的最大长度，默认值为120。
    query_maxlen: max query length. Default: 60.
        查询的最大长度，默认值为60。
    kmeans_niters: number of kmeans iterations. Default: 4.
        kmeans迭代次数，默认值为4。
    """

    def __init__(
        self,
        model_name: str = "colbert-ir/colbertv2.0",
        persist_path: str = "storage/colbert_index",
        index_name: str = "",
        nbits: int = 2,
        gpus: int = 0,
        ranks: int = 1,
        doc_maxlen: int = 120,
        query_maxlen: int = 60,
        kmeans_niters: int = 4,
        store: Optional[Searcher] = None
    ) -> None:
        self.model_name = model_name
        self.index_path = persist_path
        self.index_name = index_name
        self.nbits = nbits
        self.gpus = gpus
        self.ranks = ranks
        self.doc_maxlen = doc_maxlen
        self.query_maxlen = query_maxlen
        self.kmeans_niters = kmeans_niters
        self.store = store

    def _insert(self, nodes: Sequence[BaseNode], **insert_kwargs: Any) -> None:
        raise NotImplementedError("ColbertStoreIndex does not support insertion yet.")
        # 插入节点方法，目前不支持，抛出未实现错误

    def _delete_node(self, node_id: str, **delete_kwargs: Any) -> None:
        raise NotImplementedError("ColbertStoreIndex does not support deletion yet.")
        # 删除节点方法，目前不支持，抛出未实现错误

    def as_retriever(self, **kwargs: Any) -> BaseRetriever:
        raise NotImplementedError("ColbertStoreIndex does not support deletion yet.")
        # 转换为检索器方法，目前不支持，抛出未实现错误

    @property
    def ref_doc_info(self) -> Dict[str, RefDocInfo]:
        raise NotImplementedError("ColbertStoreIndex does not support ref_doc_info.")
        # 获取参考文档信息属性，目前不支持，抛出未实现错误

    def _build_index_from_nodes(self, nodes: List[BaseNode]):
        raise NotImplementedError("ColbertStoreIndex does not support insertion yet.")
        # 从节点构建索引方法，目前不支持，抛出未实现错误

    def _build_index_from_list(self, docs_list: List[str]) -> IndexDict:
        """Generate a PLAID index from the ColBERT checkpoint via its hugging face
        model_name.
        通过ColBERT在Hugging Face上的模型名称从检查点生成PLAID索引
        """
        # 此方法未实现具体逻辑

    def persist(self, persist_dir: str) -> None:
        # Check if the destination directory exists
        if os.path.exists(persist_dir):
            # Remove the existing destination directory
            shutil.rmtree(persist_dir)
            # 如果目标目录存在，删除它

        # Copy PLAID vectors
        shutil.copytree(
            Path(self.index_path) / self.index_name, Path(persist_dir) / self.index_name
        )
        self._storage_context.persist(persist_dir=persist_dir)
        # 复制PLAID向量到目标目录，并持久化存储上下文

    @classmethod
    def load_from_disk(cls, persist_dir: str, index_name: str = "") -> "ColbertIndex":
        colbert_config = ColBERTConfig.load_from_index(Path(persist_dir) / index_name)
        searcher = Searcher(
            index=index_name, index_root=persist_dir, config=colbert_config
        )
        return cls(store = searcher)
        # 从磁盘加载ColbertIndex实例，先加载配置，再创建Searcher，最后返回实例

    def query(self, query_str: str, top_k: int = 10):
        """
        Retrieval the Colbert v2.
        使用ColBERT v2进行检索

        Returns: list of search results.
        返回搜索结果列表
        """
        doc_ids, _, scores = self.store.search(text=query_str, k=top_k)
        # 使用存储的Searcher进行搜索，获取文档ID和分数

        nodes_with_score = []
        # 这里应该添加将文档ID和分数转换为NodeWithScore对象并添加到列表的逻辑，但目前未实现

        return nodes_with_score

    def query_batch(self, queries, top_k):
        ranking = self.store.search_all(queries, k = top_k)
        return ranking
        # 批量查询方法，使用Searcher进行批量搜索并返回结果

    @property
    def index_searcher(self):
        return self.store
        # 获取索引搜索器属性，返回存储的Searcher对象