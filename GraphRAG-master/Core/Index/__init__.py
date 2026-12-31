"""RAG factories"""

# 从 Core.Index.EmbeddingFactory 模块导入 get_rag_embedding 函数
# 此函数的作用是获取用于检索增强生成（RAG）的嵌入模型
from Core.Index.EmbeddingFactory import get_rag_embedding
# 从 Core.Index.IndexFactory 模块导入 get_index 函数
# 该函数可用于获取索引对象，索引在 RAG 系统里用于高效存储和检索数据
from Core.Index.IndexFactory import get_index
# 从 Core.Index.IndexConfigFactory 模块导入 get_index_config 函数
# 这个函数能获取索引的配置信息，配置信息对索引的行为和性能有影响
from Core.Index.IndexConfigFactory import get_index_config

# __all__ 列表定义了使用 from ... import * 语句导入模块时要导入的对象
# 这里将三个函数添加到 __all__ 列表中，表明在使用通配符导入时，仅导入这三个函数
__all__ = ["get_rag_embedding", "get_index", "get_index_config"]