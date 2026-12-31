#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Optional

from Config.LLMConfig import LLMConfig
from Core.Common.Context import Context
from Core.Provider.BaseLLM import BaseLLM


# 定义一个函数 LLM，用于获取大语言模型（LLM）的实例
def LLM(llm_config: Optional[LLMConfig] = None, context: Context = None) -> BaseLLM:
    """
    get the default llm provider if name is None

    如果传入的 llm_config 为 None，则获取默认的大语言模型提供方。
    该函数根据传入的大语言模型配置（llm_config）和上下文（context）信息来获取大语言模型实例。

    :param llm_config: 大语言模型的配置信息，类型为 LLMConfig 或 None，默认为 None
    :param context: 上下文信息，类型为 Context 或 None，默认为 None
    :return: 返回一个大语言模型实例，类型为 BaseLLM
    """
    # 如果没有传入上下文信息，则创建一个默认的 Context 实例
    ctx = context or Context()
    # 如果传入了大语言模型的配置信息
    if llm_config is not None:
        # 使用上下文的 llm_with_cost_manager_from_llm_config 方法，根据配置信息获取带有成本管理器的大语言模型实例
        return ctx.llm_with_cost_manager_from_llm_config(llm_config)
    # 如果没有传入大语言模型的配置信息，则使用上下文的 llm 方法获取默认的大语言模型实例
    return ctx.llm()