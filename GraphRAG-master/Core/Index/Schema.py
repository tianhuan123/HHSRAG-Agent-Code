"""RAG schemas."""
# 从枚举模块导入 Enum，用于定义枚举类型
from enum import Enum
# 从 pathlib 模块导入 Path，用于处理文件路径相关操作
from pathlib import Path
# 从 typing 模块导入 Optional 和 Union，用于类型注解
from typing import Optional, Union

# 从 llama_index.core.embeddings 模块导入 BaseEmbedding，作为嵌入模型的基类
from llama_index.core.embeddings import BaseEmbedding
# 从 pydantic 模块导入相关类，用于创建数据模型和进行数据验证等操作
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

# 定义基础索引配置类，作为其他索引配置类的基类
class BaseIndexConfig(BaseModel):
    """Common config for index.
    索引的通用配置类。

    If add new subconfig, it is necessary to add the corresponding instance implementation in rag.factories.index.
    如果添加新的子配置类，有必要在 rag.factories.index 模块中添加相应的实例实现。
    """
    # 配置模型的选项，允许任意类型，并且不保护命名空间
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_config['protected_namespaces'] = ()
    # 定义持久化路径字段，类型可以是字符串或 Path 对象，用于描述保存数据的目录
    persist_path: Union[str, Path] = Field(description="The directory of saved data.")

# 定义基于向量的索引配置类，继承自 BaseIndexConfig
class VectorIndexConfig(BaseIndexConfig):
    """Option for vector-based index.
    基于向量的索引的配置选项类。
    """
    # 定义嵌入模型字段，类型为 BaseEmbedding，默认值为 None，用于描述嵌入模型
    embed_model: BaseEmbedding = Field(default=None, description="Embed model.")

# 定义基于 ColBERT 的索引配置类，继承自 BaseIndexConfig
class ColBertIndexConfig(BaseIndexConfig):
    """Option for colbert-based index.
    基于 ColBERT 的索引的配置选项类。
    """
    # 定义索引名称字段，类型为字符串，默认值为空字符串，用于描述索引的名称
    index_name: str = Field(default="", description="The name of the index.")
    # 定义 ColBERT 模型名称字段，类型为字符串，默认值为 "colbert-ir/colbertv2.0"，用于描述 ColBERT 模型的名称
    model_name: str = Field(default="colbert-ir/colbertv2.0", description="The name of the ColBERT model.")
    # 定义量化比特数字段，类型为整数，默认值为 2，用于描述量化的比特数
    nbits: int = Field(default=2, description="Number of bits for quantization.")
    # 定义使用的 GPU 数量字段，类型为整数，默认值为 0，用于描述使用的 GPU 数量
    gpus: int = Field(default=0, description="Number of GPUs to use.")
    # 定义分布式索引的 ranks 数量字段，类型为整数，默认值为 1，用于描述分布式索引的 ranks 数量
    ranks: int = Field(default=1, description="Number of ranks for distributed indexing.")
    # 定义文档最大长度字段，类型为整数，默认值为 120，用于描述文档的最大长度
    doc_maxlen: int = Field(default=120, description="Maximum length of documents.")
    # 定义查询最大长度字段，类型为整数，默认值为 60，用于描述查询的最大长度
    query_maxlen: int = Field(default=60, description="Maximum length of queries.")
    # 定义 K-means 聚类的迭代次数字段，类型为整数，默认值为 4，用于描述 K-means 聚类的迭代次数
    kmeans_niters: int = Field(default=4, description="Number of iterations for K-means clustering.")

# 定义基于 FAISS 的索引配置类，继承自 VectorIndexConfig
class FAISSIndexConfig(VectorIndexConfig):
    """Config for faiss-based index.
    基于 FAISS 的索引的配置类。
    目前此类没有额外定义字段，继承了 VectorIndexConfig 的字段（如 embed_model 和 persist_path 等）。
    """
    pass
from dataclasses import dataclass

@dataclass
class HyperbolicHNSWIndexConfig:
    persist_path: str
    embed_model: object
    dim: int
    M: int = 32
    ef_search: int = 64
    c: float = 1.0