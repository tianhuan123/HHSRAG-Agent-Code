#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2024/11/04 15:35
@Author  : Yingli 
@File    : llm_provider_registry.py
@Ref     : Based on the MetaGpt 
"""
from openai import api_type

# 从自定义模块导入LLMConfig类和LLMType枚举类，用于配置大语言模型和表示模型类型
from Config.LLMConfig import LLMConfig, LLMType
# 从自定义模块导入BaseLLM抽象基类，所有大语言模型提供类都应继承自它
from Core.Provider.BaseLLM import BaseLLM


class LLMProviderRegistry:
    def __init__(self):
        # 初始化一个空字典，用于存储注册的大语言模型提供类
        self.providers = {}

    def register(self, key, provider_cls):
        """
        注册大语言模型提供类到注册表中
        :param key: 用于标识提供类的键，通常是LLMType枚举值
        :param provider_cls: 要注册的大语言模型提供类
        """
        self.providers[key] = provider_cls

    def get_provider(self, enum: LLMType):
        """get provider instance according to the enum
        根据LLMType枚举值获取对应的大语言模型提供类
        :param enum: LLMType枚举值，用于指定要获取的大语言模型类型
        :return: 对应的大语言模型提供类
        """
        return self.providers[enum]


def register_provider(keys):
    """register provider to registry
    将大语言模型提供类注册到注册表的装饰器函数
    :param keys: 可以是单个LLMType枚举值或枚举值列表，用于标识要注册的提供类
    """
    def decorator(cls):
        if isinstance(keys, list):
            # 如果keys是列表，遍历列表并将每个键对应的类注册到注册表中
            for key in keys:
                LLM_REGISTRY.register(key, cls)
        else:
            # 如果keys是单个值，直接将该键对应的类注册到注册表中
            LLM_REGISTRY.register(keys, cls)
        return cls

    return decorator


def create_llm_instance(config: LLMConfig) -> BaseLLM:
    """get the default llm provider
    根据配置创建大语言模型实例
    :param config: LLMConfig类型的配置对象，包含大语言模型的相关配置信息
    :return: 实例化后的大语言模型对象，继承自BaseLLM
    """
    # 根据配置中的api_type获取对应的大语言模型提供类，并实例化
    llm = LLM_REGISTRY.get_provider(config.api_type)(config)
    if llm.use_system_prompt and not config.use_system_prompt:
        # 对于像o1-series这样的模型，默认的OpenAI提供类的use_system_prompt为True，
        # 但对于o1-*模型应该为False，所以进行调整
        llm.use_system_prompt = config.use_system_prompt
    return llm


# 创建LLMProviderRegistry类的实例，作为全局的注册表
LLM_REGISTRY = LLMProviderRegistry()