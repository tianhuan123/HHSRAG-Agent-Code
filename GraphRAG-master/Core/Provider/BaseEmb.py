#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2024/11/01 00:57
@File    : BaseLLM.py
@Desc    : Refer to the MetaGPT https://github.com/geekan/MetaGPT/blob/main/metagpt/provider/base_llm.py
"""
from __future__ import annotations

# 从abc模块导入ABC和abstractmethod，用于定义抽象基类和抽象方法
from abc import ABC, abstractmethod
# 从typing模块导入Optional和Union，用于类型注解
from typing import Optional, Union

# 导入AsyncOpenAI类，用于与OpenAI进行异步交互
from openai import AsyncOpenAI
# 导入BaseModel类，用于创建数据模型
from pydantic import BaseModel
# 从tenacity模块导入一系列用于重试操作的装饰器和函数
from tenacity import (
    after_log,  # 重试后记录日志的装饰器
    retry,  # 重试装饰器
    retry_if_exception_type,  # 根据异常类型进行重试的条件
    stop_after_attempt,  # 达到指定重试次数后停止重试的条件
    wait_random_exponential,  # 等待随机指数时间的重试策略
)

# 从自定义模块导入EmbeddingConfig类，可能是用于配置嵌入相关的信息
from Config.EmbConfig import EmbeddingConfig
# 从自定义模块导入常量USE_CONFIG_TIMEOUT，可能是默认的超时时间
from Core.Common.Constants import USE_CONFIG_TIMEOUT
# 从自定义模块导入日志记录器logger，用于记录日志
from Core.Common.Logger import logger
# 从自定义模块导入函数log_and_reraise，可能用于记录异常并重新抛出
from Core.Common.Utils import log_and_reraise


class BaseEmb(ABC):
    """Emb API abstract class, requiring all inheritors to provide a series of standard capabilities
    嵌入API抽象类，要求所有继承类提供一系列标准功能
    """

    # 定义配置属性，类型为EmbeddingConfig
    config: EmbeddingConfig

    # 定义异步客户端属性，可能是用于与OpenAI或其他服务进行异步交互
    # 类型为Optional[Union[AsyncOpenAI]]，表示可以为None或AsyncOpenAI类型
    aclient: Optional[Union[AsyncOpenAI]] = None
    # cost_manager: Optional[CostManager] = None  # 这行代码被注释掉，可能原本用于管理成本
    # 定义模型名称属性，可能已弃用，类型为Optional[str]
    model: Optional[str] = None
    # pricing_plan: Optional[str] = None  # 这行代码被注释掉，可能原本用于定义定价计划

    @abstractmethod
    def __init__(self, config: EmbeddingConfig):
        """
        抽象构造函数，要求子类实现
        :param config: 嵌入配置对象
        """
        pass

    @retry(
        stop=stop_after_attempt(3),  # 最多重试3次后停止
        wait=wait_random_exponential(min=1, max=60),  # 等待时间在1到60秒之间随机指数分布
        after=after_log(logger, logger.level("WARNING").name),  # 重试后记录警告级别的日志
        retry=retry_if_exception_type(ConnectionError),  # 如果遇到ConnectionError异常则重试
        retry_error_callback=log_and_reraise  # 重试错误时调用log_and_reraise函数记录并重新抛出异常
    )
    async def acompletion_text(
        self, messages: list[dict], stream: bool = False, timeout: int = USE_CONFIG_TIMEOUT, max_tokens = None
    ) -> str:
        """Asynchronous version of completion. Return str. Support stream-print
        异步完成的版本。返回字符串。支持流式打印
        """
        if stream:
            # 如果需要流式处理，调用_achat_completion_stream方法
            return await self._achat_completion_stream(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens)
        # 否则调用_achat_completion方法获取响应
        resp = await self._achat_completion(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens)
        # 从响应中获取选择的文本并返回
        return self.get_choice_text(resp)