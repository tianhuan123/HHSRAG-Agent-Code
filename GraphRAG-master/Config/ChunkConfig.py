# 从 Core.Utils.YamlModel 模块中导入 YamlModel 类
# YamlModel 类可能是一个自定义的基类，用于处理 YAML 格式的配置数据，
# 可能包含了读取、写入 YAML 文件等相关功能
from Core.Utils.YamlModel import YamlModel


# 定义 ChunkConfig 类，继承自 YamlModel 类
# ChunkConfig 类用于管理文本分块相关的配置参数
class ChunkConfig(YamlModel):
    # 每个数据块的 token 数量，默认为 1200
    # 这个参数用于指定在进行文本分块时，每个分块所包含的 token 个数
    chunk_token_size: int = 1200
    # 相邻数据块之间重叠的 token 数量，默认为 100
    # 重叠部分有助于在分块处理时保留上下文信息，避免信息断层
    chunk_overlap_token_size: int = 100
    # 分块的方法，默认为 "chunking_by_token_size"
    # 这里指定了分块的具体策略，按 token 数量进行分块
    chunk_method: str = "chunking_by_token_size"