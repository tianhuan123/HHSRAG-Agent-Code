#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 导入 Python 内置的枚举模块，用于定义枚举类型
from enum import Enum
# 导入 typing 模块中的 Optional 类型，用于表示变量可以为指定类型或 None
from typing import Optional

from openai import api_type
# 从 pydantic 库中导入 field_validator 装饰器，用于对类字段进行验证
from pydantic import field_validator
from pydantic.v1 import validator

# 从 Core.Common.Constants 模块中导入一些常量，如配置文件根路径、LLM API 超时时间等
from Core.Common.Constants import CONFIG_ROOT, LLM_API_TIMEOUT, GRAPHRAG_ROOT
# 从 Core.Utils.YamlModel 模块中导入 YamlModel 类，可能用于处理 YAML 格式的配置文件
from Core.Utils.YamlModel import YamlModel

# 定义 LLMType 枚举类，包含多种大语言模型的 API 类型
class LLMType(Enum):
    # OpenAI 服务
    Deepseek_R1 = "deepseek-reasoner"
    OPENAI = "openai"
    # Fireworks 服务
    FIREWORKS = "fireworks"
    # DEEPSEEK_R1_1_5B 服务
    DEEPSEEK_R1_1_5B = "deepseek-r1:1.5b"
    # 自定义的 Open LLM 服务
    OPEN_LLM = "open_llm"
    # Ollama 的聊天 API
    OLLAMA = "ollama"  # /chat at ollama api
    # Ollama 的生成 API
    OLLAMA_GENERATE = "ollama.generate"  # /generate at ollama api
    # Ollama 的嵌入 API
    OLLAMA_EMBEDDINGS = "ollama.embeddings"  # /embeddings at ollama api
    # Ollama 的嵌入 API（另一种表示）
    OLLAMA_EMBED = "ollama.embed"  # /embed at ollama api
    # OpenRouter 服务
    OPENROUTER = "openrouter"
    # Amazon Bedrock 服务
    BEDROCK = "bedrock"
    # 火山引擎的 Ark 服务
    ARK = "ark"  # https://www.volcengine.com/docs/82379/1263482#python-sdk

    # 当枚举值缺失时，默认返回 OPENAI
    def __missing__(self, key):
        return self.OPENAI

# 定义 LLMConfig 类，继承自 YamlModel，用于配置大语言模型的相关参数
class LLMConfig(YamlModel):
    """大语言模型（LLM）的配置选项类。

    OpenAI 文档参考: https://github.com/openai/openai-python/blob/main/src/openai/resources/chat/completions.py#L681
    pydantic 可选字段文档参考: https://docs.pydantic.dev/latest/migration/#required-optional-and-nullable-fields
    """
    # 访问大语言模型 API 的密钥，默认值为 "sk-"
    api_key: str = "sk-"
    # 大语言模型 API 的类型，默认为 OpenAI
    api_type: LLMType = LLMType.OPENAI
    # 大语言模型 API 的基础 URL，默认为 OpenAI 的 API URL
    base_url: str = "https://api.openai.com/v1"
    # API 版本，可选参数
    api_version: Optional[str] = None

    # 所使用的大语言模型名称，也可表示部署名称，可选参数
    model: Optional[str] = None  # also stands for DEPLOYMENT_NAME
    # 定价计划，可选参数，用于成本结算计划参数
    pricing_plan: Optional[str] = None  # Cost Settlement Plan Parameters.

    # 对于像百度、阿里巴巴等云服务提供商，需要的访问密钥，可选参数
    access_key: Optional[str] = None
    # 对于云服务提供商，需要的秘密密钥，可选参数
    secret_key: Optional[str] = None
    # 会话令牌，可选参数
    session_token: Optional[str] = None
    # 对于在云端自行部署的模型，需要的端点 URL，可选参数
    endpoint: Optional[str] = None  # for self-deployed model on the cloud

    # 对于讯飞星火大语言模型，可能后续会移除这些参数
    app_id: Optional[str] = None
    api_secret: Optional[str] = None
    domain: Optional[str] = None

    # 聊天完成相关的参数
    # 生成文本的最大 token 数量，默认为 4096
    max_token: int = 16384
    # 生成文本的温度参数，控制随机性，值越大越随机，默认为 0.0
    #--------------------------------------------------修改为1.0---没用已经改回
    temperature: float = 1.0
    # 核采样的概率阈值，默认为 1.0
    top_p: float = 1.0
    # 核采样的前 k 个选项，默认为 0
    top_k: int = 0
    # 重复惩罚因子，默认为 1.0
    repetition_penalty: float = 1.0
    # 停止生成的字符串，可选参数
    stop: Optional[str] = None
    # 存在惩罚因子，默认为 0.0
    presence_penalty: float = 0.0
    # 频率惩罚因子，默认为 0.0
    frequency_penalty: float = 0.0
    # 最佳生成数量，可选参数
    best_of: Optional[int] = None
    # 生成的文本数量，可选参数
    n: Optional[int] = None
    # 是否使用流式输出，默认为 False
    stream: bool = False  # Default True
    # 随机种子，可选参数
    seed: Optional[int] = None
    # 是否返回对数概率，可选参数
    logprobs: Optional[bool] = None
    # 前 k 个对数概率，可选参数
    top_logprobs: Optional[int] = None
    # API 请求的超时时间，默认为 600 秒
    timeout: int = 600
    # 最大输入的 token 数量，可选参数
    context_length: Optional[int] = None  # Max input tokens

    # 对于 Amazon Bedrock 服务，需要的区域名称，可选参数
    region_name: str = None

    # 网络相关参数
    # 代理服务器地址，可选参数
    proxy: Optional[str] = None
    # 最大并发请求数量，默认为 20
    max_concurrent: int = 20  # Your concurrent number
    # 是否计算使用量，用于成本控制，默认为 True
    calc_usage: bool = True

    # 消息控制相关参数
    # 是否使用系统提示，默认为 True
    use_system_prompt: bool = True

    def __init__(self, **kwargs):
        #print(f"Initializing LLMConfig with kwargs: {kwargs}")  # 打印初始化时的参数
        super().__init__(**kwargs)

    # 对 api_key 字段进行验证的方法
    @validator("api_key")
    def check_llm_key(self, v):
        print(f"Validating api_key with api_type: {self.api_type}")  # 打印验证时的 api_type 值
        if self.api_type in [LLMType.OLLAMA, LLMType.OPEN_LLM] and v in ["", None, "YOUR_API_KEY"]:
            return v  # 对于ollama和open_llm类型，允许api_key为空
        elif v in ["", None, "YOUR_API_KEY"]:
            repo_config_path = GRAPHRAG_ROOT / "Option/Config2.yaml"
            root_config_path = CONFIG_ROOT / "Config2.yaml"
            if root_config_path.exists():
                raise ValueError(
                    f"Please set your API key in {root_config_path}. If you also set your config in {repo_config_path}, \n"
                    f"the former will overwrite the latter. This may cause unexpected result.\n"
                )
            elif repo_config_path.exists():
                raise ValueError(f"Please set your API key in {repo_config_path}")
            else:
                raise ValueError("Please set your API key in config2.yaml")
        return v
        # # 如果 api_key 为空字符串、None 或 "YOUR_API_KEY"，则提示用户设置 API 密钥
        #
        # if (v in ["", None, "YOUR_API_KEY"])and api_type != LLMType.OPENAI:
        #     # 定义两个配置文件的路径
        #     repo_config_path = GRAPHRAG_ROOT / "Option/Config2.yaml"
        #     root_config_path = CONFIG_ROOT / "Config2.yaml"
        #     if root_config_path.exists():
        #         # 如果根配置文件存在，提示用户在该文件中设置 API 密钥，并说明可能的覆盖情况
        #         raise ValueError(
        #             f"Please set your API111 key in {root_config_path}. If you also set your config in {repo_config_path}, \n"
        #             f"the former will overwrite the latter. This may cause unexpected result.\n"
        #         )
        #     elif repo_config_path.exists():
        #         # 如果仓库配置文件存在，提示用户在该文件中设置 API 密钥
        #         raise ValueError(f"Please set your API key in {repo_config_path}")
        #     else:
        #         # 如果两个配置文件都不存在，提示用户在 config2.yaml 中设置 API 密钥
        #         raise ValueError("Please set your API key in config2.yaml")
        # print("api_type:",api_type)
        # return v

    # 对 timeout 字段进行验证的方法
    @field_validator("timeout")
    @classmethod
    def check_timeout(cls, v):
        # 如果 timeout 为 None 或 0，则使用 LLM_API_TIMEOUT 常量作为超时时间
        return v or LLM_API_TIMEOUT