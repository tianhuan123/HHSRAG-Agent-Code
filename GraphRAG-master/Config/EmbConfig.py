# 导入 Python 内置的 enum 模块中的 Enum 类，用于创建枚举类型
from enum import Enum
# 导入 typing 模块中的 Optional 类型，用于表示某个变量可以是指定类型或者 None
from typing import Optional
# 从 pydantic 库中导入 field_validator 装饰器，用于对类字段进行验证
from pydantic import field_validator
# 从自定义的 Core.Utils.YamlModel 模块中导入 YamlModel 类，它可能提供了处理 YAML 配置的功能
from Core.Utils.YamlModel import YamlModel

# 定义一个名为 EmbeddingType 的枚举类，继承自 Enum
# 该枚举类定义了几种不同的嵌入类型
class EmbeddingType(Enum):
    # 表示使用 OpenAI 的嵌入服务
    OPENAI = "openai"
    # 表示使用 Hugging Face 的嵌入服务
    HF = "hf"
    # 表示使用 Ollama 的嵌入服务
    OLLAMA = "ollama"

# 定义 EmbeddingConfig 类，继承自 YamlModel
# 该类用于配置嵌入服务的相关参数
class EmbeddingConfig(YamlModel):
    """嵌入配置类。用于设置嵌入服务的各项参数。

    示例:
    ---------
    """
    # 嵌入服务的 API 类型，是 EmbeddingType 枚举类型，并且可以为 None
    api_type: Optional[EmbeddingType] = None
    # 访问嵌入服务 API 的密钥，是字符串类型，并且可以为 None
    api_key: Optional[str] = None
    # 嵌入服务 API 的基础 URL，是字符串类型，并且可以为 None
    base_url: Optional[str] = None
    # 嵌入服务 API 的版本，是字符串类型，并且可以为 None
    api_version: Optional[str] = None

    # 所使用的嵌入模型名称，是字符串类型，并且可以为 None
    model: Optional[str] = None
    # 缓存文件夹的路径，用于存储模型缓存，是字符串类型，并且可以为 None
    cache_folder: Optional[str] = None
    # 嵌入操作的批处理大小，是整数类型，并且可以为 None
    embed_batch_size: Optional[int] = None
    # 嵌入模型输出向量的维度，是整数类型，并且可以为 None
    dimensions: Optional[int] = None  # 嵌入模型输出向量的维度

    # 使用 field_validator 装饰器对 api_type 字段进行验证
    # mode="before" 表示在字段赋值之前进行验证
    @field_validator("api_type", mode="before")
    @classmethod
    def check_api_type(cls, v):
        """
        检查 api_type 字段的值。
        如果传入的值为空字符串，则将其设为 None，否则返回原始值。

        参数:
        v: 传入的 api_type 字段的值

        返回:
        处理后的 api_type 字段的值
        """
        if v == "":
            return None
        return v