#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from Option.Config2 import Config
from Config.LLMConfig import LLMConfig, LLMType
from Core.Provider.BaseLLM import BaseLLM
from Core.Provider.LLMProviderRegister import create_llm_instance
from Core.Common.CostManager import (
    CostManager,
    FireworksCostManager,
    TokenCostManager,
)


# 定义一个类 AttrDict，它继承自 Pydantic 的 BaseModel
# 这个类实现了一个类似字典的对象，允许通过属性访问键值，并且与 Pydantic 兼容
class AttrDict(BaseModel):
    """A dict-like object that allows access to keys as attributes, compatible with Pydantic."""

    # 配置模型，允许额外的属性
    model_config = ConfigDict(extra="allow")

    def __init__(self, **kwargs):
        # 调用父类的构造函数
        super().__init__(**kwargs)
        # 将传入的关键字参数更新到对象的 __dict__ 中
        self.__dict__.update(kwargs)

    def __getattr__(self, key):
        # 当访问对象的属性时，如果属性不存在，尝试从 __dict__ 中获取对应的键值
        return self.__dict__.get(key, None)

    def __setattr__(self, key, value):
        # 当设置对象的属性时，将键值对更新到 __dict__ 中
        self.__dict__[key] = value

    def __delattr__(self, key):
        # 当删除对象的属性时，如果键存在于 __dict__ 中，则删除该键值对
        if key in self.__dict__:
            del self.__dict__[key]
        else:
            # 如果键不存在，抛出 AttributeError 异常
            raise AttributeError(f"No such attribute: {key}")

    def set(self, key, val: Any):
        # 提供一个方法用于设置键值对
        self.__dict__[key] = val

    def get(self, key, default: Any = None):
        # 提供一个方法用于获取键对应的值，如果键不存在则返回默认值
        return self.__dict__.get(key, default)

    def remove(self, key):
        # 提供一个方法用于删除键值对，如果键存在则调用 __delattr__ 方法删除
        if key in self.__dict__:
            self.__delattr__(key)


# 定义一个类 Context，它继承自 Pydantic 的 BaseModel
# 这个类用于管理上下文信息，包括配置、工作空间、成本管理器和大语言模型实例等
class Context(BaseModel):
    # 配置模型，允许任意类型的属性
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 定义一个 AttrDict 类型的属性 kwargs，用于存储额外的参数
    kwargs: AttrDict = AttrDict()
    # 定义一个 Config 类型的属性 config，使用默认的配置
    config: Config = Config.default()

    # 定义一个可选的 Path 类型的属性 src_workspace，用于存储源工作空间的路径
    src_workspace: Optional[Path] = None
    # 定义一个 CostManager 类型的属性 cost_manager，用于管理成本
    cost_manager: CostManager = CostManager()

    # 定义一个可选的 BaseLLM 类型的私有属性 _llm，用于存储大语言模型实例
    _llm: Optional[BaseLLM] = None

    def new_environ(self):
        """Return a new os.environ object"""
        # 复制当前的环境变量
        env = os.environ.copy()
        # 以下代码被注释掉，可能用于更新环境变量
        # i = self.options
        # env.update({k: v for k, v in i.items() if isinstance(v, str)})
        return env

    def _select_costmanager(self, llm_config: LLMConfig) -> CostManager:
        """Return a CostManager instance"""
        # 根据大语言模型的配置选择合适的成本管理器
        if llm_config.api_type == LLMType.FIREWORKS:
            return FireworksCostManager()
        elif llm_config.api_type == LLMType.OPEN_LLM:
            return TokenCostManager()
        else:
            # 如果不匹配上述类型，使用默认的成本管理器
            return self.cost_manager

    def llm(self) -> BaseLLM:
        """Return a LLM instance, fixme: support cache"""
        # 创建一个大语言模型实例
        self._llm = create_llm_instance(self.config.llm)
        if self._llm.cost_manager is None:
            # 如果大语言模型的成本管理器为空，选择合适的成本管理器并赋值
            self._llm.cost_manager = self._select_costmanager(self.config.llm)
        return self._llm

    def llm_with_cost_manager_from_llm_config(self, llm_config: LLMConfig) -> BaseLLM:
        """Return a LLM instance, fixme: support cache"""
        # 根据传入的大语言模型配置创建一个大语言模型实例
        llm = create_llm_instance(llm_config)
        if llm.cost_manager is None:
            # 如果大语言模型的成本管理器为空，选择合适的成本管理器并赋值
            llm.cost_manager = self._select_costmanager(llm_config)
        return llm