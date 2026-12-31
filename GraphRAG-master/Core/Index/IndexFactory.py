import faiss
import os
# 从自定义模块导入基于配置的工厂类
from Core.Common.BaseFactory import ConfigBasedFactory
# 从自定义模块导入 ColBertIndex 类，用于处理 ColBERT 索引相关操作
from Core.Index.ColBertIndex import ColBertIndex
# 从自定义模块导入不同索引类型的配置类
from Core.Index.Schema import (
    BaseIndexConfig,  # 基础索引配置类
    VectorIndexConfig,  # 向量索引配置类
    ColBertIndexConfig,  # ColBERT 索引配置类
    FAISSIndexConfig,  # FAISS 索引配置类
    HyperbolicHNSWIndexConfig,   # ✅ 新增HNSW索引配置类
)
# 从自定义模块导入 VectorIndex 类，用于处理向量索引相关操作
from Core.Index.VectorIndex import VectorIndex
# 从自定义模块导入 FaissIndex 类，用于处理 FAISS 索引相关操作
from Core.Index.FaissIndex import FaissIndex
from Core.Index.HyperbolicHNSWIndex import HyperbolicHNSWIndex  # ✅ 新增
# 从 llama_index.core 模块导入相关类，用于索引的存储和加载等操作
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage


class RAGIndexFactory(ConfigBasedFactory):
    """
    RAGIndexFactory 类是一个基于配置的工厂类，用于根据不同的索引配置创建相应的索引对象。
    它继承自 ConfigBasedFactory 类，实现了根据索引配置类型创建不同索引的功能。
    """

    def __init__(self):
        # 定义一个字典，将索引配置类映射到对应的创建索引函数
        creators = {
            VectorIndexConfig: self._create_vector_index,  # 创建向量索引的函数
            ColBertIndexConfig: self._create_colbert,  # 创建 ColBERT 索引的函数
            FAISSIndexConfig: self._create_faiss,  # 创建 FAISS 索引的函数
            HyperbolicHNSWIndexConfig: self._create_hyperbolic_hnsw,  # ✅ 新增
        }
        # 调用父类的构造函数，传入 creators 字典进行初始化
        super().__init__(creators)

    def get_index(self, config: BaseIndexConfig):
        """Key is IndexType.
        传入的键是索引类型（通过传入的 BaseIndexConfig 的具体子类体现，如 VectorIndexConfig 等）。
        此方法根据传入的索引配置，调用父类的 get_instance 方法来获取相应的索引对象。
        """
        return super().get_instance(config)

    @classmethod
    def _create_vector_index(cls, config):
        """
        静态类方法，用于创建向量索引对象。
        :param config: 向量索引配置对象（VectorIndexConfig 类型）
        :return: 创建好的向量索引对象（VectorIndex 类型）
        """
        return VectorIndex(config)

    @classmethod
    def _create_colbert(cls, config: ColBertIndexConfig):
        """
        静态类方法，用于创建 ColBERT 索引对象。
        :param config: ColBERT 索引配置对象（ColBertIndexConfig 类型）
        :return: 创建好的 ColBERT 索引对象（ColBertIndex 类型）
        """
        return ColBertIndex(config)

    def _create_faiss(self, config):
        """
        方法，用于创建 FAISS 索引对象。
        :param config: FAISS 索引配置对象（FAISSIndexConfig 类型）
        :return: 创建好的 FAISS 索引对象（FaissIndex 类型）
        """
        return FaissIndex(config)

    @classmethod
    def _create_hyperbolic_hnsw(cls, config: HyperbolicHNSWIndexConfig):
        """
        ✅ 创建双曲 HNSW 索引
        """
        return HyperbolicHNSWIndex(config)  # ✅ 关键：让索引类接收 config
        # 如果你的 HyperbolicHNSWIndex 构造函数不是 (config)，而是 (dim, M, ef_search, c)
        # 那就改成：
        # return HyperbolicHNSWIndex(dim=config.dim, M=config.M, ef_search=config.ef_search, c=config.c)

# 创建 RAGIndexFactory 类的实例，并调用其 get_index 方法
# 方便外部直接使用该方法根据索引配置获取相应的索引对象
get_index = RAGIndexFactory().get_index