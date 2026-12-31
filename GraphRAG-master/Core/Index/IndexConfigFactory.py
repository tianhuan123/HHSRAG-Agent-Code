"""
Index Config Factory.
索引配置工厂类。
"""
from Core.Index import get_rag_embedding
# 从自定义模块导入不同索引类型的配置类
from Core.Index.Schema import (
    VectorIndexConfig,  # 向量索引配置类
    ColBertIndexConfig,  # ColBERT 索引配置类
    FAISSIndexConfig, HyperbolicHNSWIndexConfig  # FAISS 索引配置类
)


class IndexConfigFactory:
    def __init__(self):
        # 定义一个字典，将索引类型键映射到对应的创建配置函数
        self.creators = {
            "vector": self._create_vector_config,  # 创建向量索引配置的函数
            "colbert": self._create_colbert_config,  # 创建 ColBERT 索引配置的函数
            "faiss": self._create_faiss_config,  # 创建 FAISS 索引配置的函数
            "hyperbolic_hnsw": self._create_hyperbolic_hnsw_config,  # ✅ 改这里
        }

    def get_config(self, config, persist_path):
        """Key is PersistType.
        传入的键是持久化类型（这里通过 config.vdb_type 体现，应为 "vector"、"colbert" 或 "faiss" 之一）。
        """
        # 根据配置中的索引类型（config.vdb_type），调用对应的创建函数来获取索引配置
        return self.creators[config.vdb_type](config, persist_path)

    @staticmethod
    def _create_vector_config(config, persist_path):
        # 创建并返回向量索引配置对象
        return VectorIndexConfig(
            persist_path=persist_path,  # 持久化路径
            embed_model=get_rag_embedding(config.embedding.api_type, config)  # 嵌入模型
        )

    @staticmethod
    def _create_faiss_config(config, persist_path):
        # 创建并返回 FAISS 索引配置对象
        return FAISSIndexConfig(
            persist_path=persist_path,  # 持久化路径
            embed_model=get_rag_embedding(config.embedding.api_type, config)  # 嵌入模型
            #embed_model=get_rag_embedding_test(config.embedding.model)  # 嵌入模型
        )

    @staticmethod
    def _create_colbert_config(config, persist_path):
        # 创建并返回 ColBERT 索引配置对象
        return ColBertIndexConfig(
            persist_path=persist_path,  # 持久化路径
            index_name="nbits_2",  # 索引名称
            model_name=config.colbert_checkpoint_path,  # ColBERT 模型的检查点路径
            nbits=2  # 量化比特数
        )

    @staticmethod
    def _create_hyperbolic_hnsw_config(config, persist_path):
        embed_model = get_rag_embedding(config.embedding.api_type, config)
        dim = getattr(embed_model, "dim", None)
        if dim is None:
            dim = int(getattr(getattr(config, "embedding", None), "dimensions", 384))
            #dim = getattr(config.embedding, "embedding_dim", 768)

        return HyperbolicHNSWIndexConfig(
            persist_path=persist_path,
            embed_model=embed_model,
            dim=int(dim),
            M=int(config.index.get("hnsw_m",32) if isinstance(config.index,dict) else getattr(config.index,"hnsw_m",32)),
            ef_search=int(config.index.get("ef_search",64) if isinstance(config.index,dict) else getattr(config.index,"ef_search",64)),
            c=float(getattr(config.graph, "hhs_c", 1.0)),
        )

#
# get_index_config = IndexConfigFactory().get_config

# 创建 IndexConfigFactory 类的实例，并调用其 get_config 方法
# 方便外部直接使用该方法获取索引配置对象
get_index_config = IndexConfigFactory().get_config