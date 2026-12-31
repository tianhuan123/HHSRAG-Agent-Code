"""
RAG Embedding Factory.
RAG（检索增强生成）嵌入工厂类。
@Reference: https://github.com/geekan/MetaGPT/blob/main/metagpt/rag/factories/embedding.py
@Provide: OllamaEmbedding, OpenAIEmbedding
提供：OllamaEmbedding（Ollama 嵌入）、OpenAIEmbedding（OpenAI 嵌入）
"""

from __future__ import annotations

from typing import Any

from llama_index.core.embeddings import BaseEmbedding
# 从 llama_index.embeddings.ollama 模块导入 OllamaEmbedding 类
# OllamaEmbedding 用于基于 Ollama 模型生成文本嵌入
from llama_index.embeddings.ollama import OllamaEmbedding
# 从 llama_index.embeddings.openai 模块导入 OpenAIEmbedding 类
# OpenAIEmbedding 用于基于 OpenAI 模型生成文本嵌入
from llama_index.embeddings.openai import OpenAIEmbedding
from sentence_transformers import SentenceTransformer

try:
    # 尝试从 llama_index.embeddings.huggingface 模块导入 HuggingFaceEmbedding 类
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError:
    print("HuggingFaceEmbedding not found, please install it by `pip install huggingface_hub`")
# 从自定义配置模块导入 EmbeddingType（嵌入类型枚举）
from Config.EmbConfig import EmbeddingType
# 从自定义配置模块导入 LLMType（大语言模型类型枚举）
from Config.LLMConfig import LLMType
# 从自定义的基类工厂模块导入 GenericFactory
from Core.Common.BaseFactory import GenericFactory
# 从自定义配置模块导入 Config
from Option.Config2 import Config

class RAGEmbeddingFactory(GenericFactory):
    """Create LlamaIndex Embedding with MetaGPT's embedding config.
    使用 MetaGPT 的嵌入配置创建 LlamaIndex 嵌入。
    """

    def __init__(self):
        # 定义一个字典，将嵌入类型映射到对应的创建函数
        creators = {
            EmbeddingType.OPENAI: self._create_openai,  # OpenAI 嵌入的创建函数
            EmbeddingType.OLLAMA: self._create_ollama,  # Ollama 嵌入的创建函数
            EmbeddingType.HF: self._create_hf,  # Hugging Face 嵌入的创建函数
        }
        # 调用父类 GenericFactory 的构造函数，传入 creators 字典
        super().__init__(creators)

    def get_rag_embedding(self, key: EmbeddingType = None, config: Config = None) -> BaseEmbedding:
        """Key is EmbeddingType.
        传入的键是 EmbeddingType 类型（嵌入类型枚举）。
        """
        # 调用父类的 get_instance 方法，根据键（嵌入类型）和配置获取对应的嵌入对象
        return super().get_instance(key or self._resolve_embedding_type(config), config = config)

    @staticmethod
    def _resolve_embedding_type(config) -> EmbeddingType | LLMType:
        """Resolves the embedding type.
        解析嵌入类型。

        If the embedding type is not specified, for backward compatibility, it checks if the LLM API type is either OPENAI or AZURE.
        如果未指定嵌入类型，为了向后兼容，它会检查大语言模型（LLM）的 API 类型是否为 OPENAI 或 AZURE。
        Raise TypeError if embedding type not found.
        如果未找到嵌入类型，则抛出 TypeError 异常。
        """
        # 如果配置中指定了嵌入的 API 类型，则直接返回该类型
        if config.embedding.api_type:
            return config.embedding.api_type

        # 如果未找到嵌入类型，则抛出异常
        raise TypeError("To use RAG, please set your embedding in Config2.yaml.")

    def _create_openai(self, config) -> OpenAIEmbedding:
        # 创建一个参数字典，用于初始化 OpenAIEmbedding
        params = dict(
            api_key = config.embedding.api_key or config.llm.api_key,  # API 密钥，优先使用嵌入配置中的，否则使用 LLM 配置中的
            api_base = config.embedding.base_url or config.llm.base_url,  # API 基础地址，优先使用嵌入配置中的，否则使用 LLM 配置中的
        )

        # 尝试设置模型名称和批量大小
        self._try_set_model_and_batch_size(params, config)

        # 使用参数字典初始化并返回 OpenAIEmbedding 对象
        return OpenAIEmbedding(**params)

    def _create_ollama(self, config) -> OllamaEmbedding:
        # 创建一个参数字典，用于初始化 OllamaEmbedding
        params = dict(
            base_url=config.embedding.base_url,  # Ollama 模型的基础地址
        )

        # 尝试设置模型名称和批量大小
        self._try_set_model_and_batch_size(params, config)

        # 使用参数字典初始化并返回 OllamaEmbedding 对象
        return OllamaEmbedding(**params)

    def _create_hf(self, config) -> HuggingFaceEmbedding:
        # 创建一个参数字典，用于初始化 HuggingFaceEmbedding
        # 对于 Hugging Face 嵌入模型，我们只需要设置模型名称
        params = dict(
            model_name=config.embedding.model,  # 模型名称
            cache_folder=config.embedding.cache_folder,  # 缓存文件夹路径
            device = "cuda",  # 使用的设备（这里设置为 CUDA）
            target_devices = ["cuda:7"],  # 目标设备（这里设置为 CUDA:7）
            embed_batch_size = 128,  # 嵌入的批量大小
        )
        # 如果缓存文件夹路径为空，则从参数字典中删除该键值对
        if config.embedding.cache_folder == "":
            del params["cache_folder"]
        # 使用参数字典初始化并返回 HuggingFaceEmbedding 对象
        return HuggingFaceEmbedding(**params)

    @staticmethod
    def _try_set_model_and_batch_size(params: dict, config):
        """Set the model_name and embed_batch_size only when they are specified.
        仅当指定了模型名称和嵌入批量大小时才设置它们。
        """
        # 如果配置中指定了嵌入模型名称，则将其添加到参数字典中
        if config.embedding.model:
            params["model_name"] = config.embedding.model

        # 如果配置中指定了嵌入批量大小，则将其添加到参数字典中
        if config.embedding.embed_batch_size:
            params["embed_batch_size"] = config.embedding.embed_batch_size

        # 如果配置中指定了嵌入维度，则将其添加到参数字典中
        if config.embedding.dimensions:
            params["dimensions"] = config.embedding.dimensions

    def _raise_for_key(self, key: Any):
        # 当遇到不支持的嵌入类型时抛出异常
        raise ValueError(f"The embedding type is currently not supported: `{type(key)}`, {key}")
    def get_rag_embedding_test(self,model_path):
        model_path = model_path
        return SentenceTransformer(model_path, device="cuda")


# 创建 RAGEmbeddingFactory 类的实例，并调用其 get_rag_embedding 方法
# 方便外部直接使用该方法获取 RAG 嵌入对象
get_rag_embedding = RAGEmbeddingFactory().get_rag_embedding
#测试直接用本地模型embedder
get_rag_embedding_test = RAGEmbeddingFactory().get_rag_embedding_test