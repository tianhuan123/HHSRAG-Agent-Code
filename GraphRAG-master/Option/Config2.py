#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from pydantic import BaseModel

# 从 Config 模块导入可能需要的内容，具体依赖该模块的定义
from Config import *
# 导入项目中自定义的路径常量，用于后续的文件路径处理
from Core.Common.Constants import CONFIG_ROOT, GRAPHRAG_ROOT
# 导入自定义的 YamlModel 类，可能用于处理 YAML 格式的配置文件
from Core.Utils.YamlModel import YamlModel


class WorkingParams(BaseModel):
    """工作参数类，用于定义工作相关的参数"""
    # 工作目录路径，默认为空字符串
    working_dir: str = ""
    # 实验名称，默认为空字符串
    exp_name: str = ""
    # 数据根目录路径，默认为空字符串
    data_root: str = ""
    # 数据集名称，默认为空字符串
    dataset_name: str = ""


class Config(WorkingParams, YamlModel):
    """项目的配置类，继承自 WorkingParams 和 YamlModel"""

    # 关键参数，这里定义了大语言模型（LLM）的配置，类型为 LLMConfig（需在其他地方定义）
    llm: LLMConfig
    # 实验名称，默认值为 "default"
    exp_name: str = "default"
    # RAG 嵌入相关配置，类型为 EmbeddingConfig（需在其他地方定义），并使用默认构造函数初始化
    embedding: EmbeddingConfig = EmbeddingConfig()

    # 基础配置
    # 是否使用实体向量数据库，默认为 True
    use_entities_vdb: bool = True
    # 是否使用关系向量数据库，仅在 LightRAG 中设置为 True，默认为 True
    use_relations_vdb: bool = True  # Only set True for LightRAG
    # 是否使用子图向量数据库，仅在 Medical-GraphRAG 中设置为 True，默认为 False
    use_subgraphs_vdb: bool = False  # Only set True for Medical-GraphRAG
    # 向量数据库类型，可选择 "vector" 或 "colbert"，默认为 "vector"
    vdb_type: str = "vector"  # vector/colbert
    # 用于处理 token 的模型名称，默认为 "gpt-3.5-turbo"
    token_model: str = "gpt-3.5-turbo"

    # 分块配置，类型为 ChunkConfig（需在其他地方定义），并使用默认构造函数初始化
    chunk: ChunkConfig = ChunkConfig()
    # 以下是原本在 ChunkConfig 中可能的配置，这里被注释掉，实际可能在 ChunkConfig 类中定义
    # chunk_token_size: int = 1200
    # chunk_overlap_token_size: int = 100
    # chunk_method: str = "chunking_by_token_size"

    # 大语言模型能够处理的最大 token 数量，默认为 32768
    llm_model_max_token_size: int = 32768

    # 是否使用实体链接分块技术，仅在 HippoRAG 和 FastGraphRAG 中设置为 True，默认为 True
    use_entity_link_chunk: bool = True  # Only set True for HippoRAG and FastGraphRAG

    # 图相关配置，类型为 GraphConfig（需在其他地方定义），并使用默认构造函数初始化
    graph: GraphConfig = GraphConfig()

    # 检索参数配置，类型为 RetrieverConfig（需在其他地方定义），并使用默认构造函数初始化
    retriever: RetrieverConfig = RetrieverConfig()

    # ColBert 相关选项
    # 是否使用 ColBert，默认为 True
    use_colbert: bool = True
    # ColBert 检查点路径，默认为 "/home/yingli/HippoRAG/exp/colbertv2.0"
    colbert_checkpoint_path: str = "/home/yingli/HippoRAG/exp/colbertv2.0"
    # 索引名称，默认为 "nbits_2"
    index_name: str = "nbits_2"
    index: dict = {}
    # 相似度最大值，默认为 1.0
    similarity_max: float = 1.0

    # 图增强配置
    # 是否启用图增强功能，默认为 True
    enable_graph_augmentation: bool = True

    # 查询配置，类型为 QueryConfig（需在其他地方定义），并使用默认构造函数初始化
    query: QueryConfig = QueryConfig()

    @classmethod
    def from_yaml_config(cls, path: str):
        """从 YAML 配置文件中加载配置并实例化 Config 类
        示例:
        llm_config = {"api_type": "xxx", "api_key": "xxx", "model": "xxx"}
        gpt4 = Option.from_llm_config(llm_config)
        A = Role(name="A", profile="Democratic candidate", goal="Win the election", actions=[a1], watch=[a2], config=gpt4)
        """
        opt = parse(path)
        return Config(**opt)

    @classmethod
    def parse(cls, _path, dataset_name):
        defaults=[Config.read_yaml(GRAPHRAG_ROOT/'Option/Config2.yaml') or {},
                  Config.read_yaml(CONFIG_ROOT/'Config2.yaml') or {}]
        final=merge_dict([*defaults,parse(Path(_path)) or {}])
        final["dataset_name"] = dataset_name
        final["working_dir"] = os.path.join(final["working_dir"], dataset_name)
        return Config(**final)


    @classmethod
    def default(cls):
        """加载默认配置
        1. 优先级：环境变量 < 默认配置文件路径中的配置
        2. 在默认配置文件路径中，后面的配置会覆盖前面的配置
        3. 先获取环境变量并转换为字典，然后加载默认配置文件路径中的配置
        4. 合并所有配置并实例化 Config 类返回
        """
        default_config_paths: List[Path] = [
            GRAPHRAG_ROOT / "Option/Config2.yaml",
            CONFIG_ROOT / "Config2.yaml",
        ]

        dicts = [dict(os.environ)]
        dicts += [Config.read_yaml(path) for path in default_config_paths]
        final = merge_dict(dicts)
        if 'llm' not in final:
            raise ValueError('默认配置缺少llm；检查 '+str(default_config_paths[0])+' 与 '+str(default_config_paths[1]))
        return Config(**final)


    @property
    def extra(self):
        return self._extra

    @extra.setter
    def extra(self, value: dict):
        self._extra = value

    def get_openai_llm(self) -> Optional[LLMConfig]:
        """根据配置获取 OpenAI 的 LLMConfig
        如果当前配置的大语言模型 API 类型是 OPENAI，则返回对应的 LLMConfig，否则返回 None
        """
        if self.llm.api_type == LLMType.OPENAI:
            return self.llm
        return None


def parse(opt_path):
    """解析 YAML 文件路径，读取文件内容并返回解析后的配置
    打开指定路径的 YAML 文件，使用 YamlModel 类的 read_yaml 方法读取内容并返回
    原本有关于设置 CUDA_VISIBLE_DEVICES 环境变量的代码，但被注释掉了
    """
    with open(opt_path, mode='r') as f:
        opt = YamlModel.read_yaml(opt_path)
    # export CUDA_VISIBLE_DEVICES
    # gpu_list = ','.join(str(x) for x in opt['gpu_ids'])
    # os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
    return opt


def merge_dict(dicts: Iterable[Dict]) -> Dict:
    """将多个字典合并为一个字典，后面的字典会覆盖前面字典中相同的键值对
    遍历传入的字典列表，依次将每个字典的键值对更新到结果字典中
    """
    result = {}
    for dictionary in dicts:
        for key,value in (dictionary or {}).items():
            if isinstance(value,dict) and isinstance(result.get(key),dict):
                result[key]=merge_dict([result[key],value])
            else:result[key]=value
    return result


# 加载默认配置，该配置在其他文件中使用，主要用于大语言模型、嵌入和保存文件相关的设置
default_config = Config.default()