#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2024/11/01 00:57
@File    : BaseLLM.py
@Desc    : Refer to the MetaGPT https://github.com/geekan/MetaGPT/blob/main/metagpt/provider/base_llm.py
"""
from __future__ import annotations

import json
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

# 从自定义模块导入LLMConfig类，用于配置大语言模型相关信息
from Config.LLMConfig import LLMConfig
# 从自定义模块导入常量LLM_API_TIMEOUT和USE_CONFIG_TIMEOUT，可能用于设置API超时时间
from Core.Common.Constants import LLM_API_TIMEOUT, USE_CONFIG_TIMEOUT
# 从自定义模块导入日志记录器logger，用于记录日志
from Core.Common.Logger import logger
# 从自定义模块导入Message类，可能用于表示消息
from Core.Schema.Message import Message
# 从自定义模块导入函数log_and_reraise，可能用于记录异常并重新抛出
from Core.Common.Utils import log_and_reraise
# 从自定义模块导入CostManager类和Costs类，可能用于管理成本和记录成本信息
from Core.Common.CostManager import CostManager, Costs
from Core.Common.UsageAudit import UsageAudit


class BaseLLM(ABC):
    """LLM API abstract class, requiring all inheritors to provide a series of standard capabilities
    大语言模型API抽象类，要求所有继承类提供一系列标准功能
    """

    # 定义配置属性，类型为LLMConfig
    config: LLMConfig
    # 定义是否使用系统提示的属性，默认为True
    use_system_prompt: bool = True
    # 定义默认的系统提示内容
    system_prompt = "You are a helpful assistant."

    # 定义异步客户端属性，可能是用于与OpenAI或其他服务进行异步交互
    # 类型为Optional[Union[AsyncOpenAI]]，表示可以为None或AsyncOpenAI类型
    aclient: Optional[Union[AsyncOpenAI]] = None
    # 定义成本管理器属性，可能为None
    cost_manager: Optional[CostManager] = None
    # 定义模型名称属性，可能已弃用，类型为Optional[str]
    model: Optional[str] = None
    # 定义定价计划属性，可能为None
    pricing_plan: Optional[str] = None

    @abstractmethod
    def __init__(self, config: LLMConfig):
        """
        抽象构造函数，要求子类实现
        :param config: 大语言模型配置对象
        """
        pass

    def _user_msg(self, msg: str, images: Optional[Union[str, list[str]]] = None) -> dict[str, Union[str, dict]]:
        """
        创建用户消息字典
        :param msg: 用户消息内容
        :param images: 可选的图片（可能用于支持图像相关的模型交互，如gpt-4v）
        :return: 用户消息字典
        """
        if images:
            # 如果有图片，调用_user_msg_with_imgs方法创建带有图片的用户消息
            return self._user_msg_with_imgs(msg, images)
        else:
            # 否则，创建普通的用户消息字典
            return {"role": "user", "content": msg}

    def _assistant_msg(self, msg: str) -> dict[str, str]:
        """
        创建助手消息字典
        :param msg: 助手消息内容
        :return: 助手消息字典
        """
        return {"role": "assistant", "content": msg}

    def _system_msg(self, msg: str) -> dict[str, str]:
        """
        创建系统消息字典
        :param msg: 系统消息内容
        :return: 系统消息字典
        """
        return {"role": "system", "content": msg}

    def format_msg(self, messages: Union[str, Message, list[dict], list[Message], list[str]]) -> list[dict]:
        """
        将消息转换为list[dict]格式
        :param messages: 消息，可以是字符串、Message对象、字典列表、Message对象列表或字符串列表
        :return: 转换后的消息字典列表
        """
        from Core.Schema.Message import Message

        if not isinstance(messages, list):
            messages = [messages]

        processed_messages = []
        for msg in messages:
            if isinstance(msg, str):
                processed_messages.append({"role": "user", "content": msg})
            elif isinstance(msg, dict):
                assert set(msg.keys()) == set(["role", "content"])
                processed_messages.append(msg)
            elif isinstance(msg, Message):
                processed_messages.append(msg.to_dict())
            else:
                raise ValueError(
                    f"Only support message type are: str, Message, dict, but got {type(messages).__name__}!"
                )
        return processed_messages

    def _system_msgs(self, msgs: list[str]) -> list[dict[str, str]]:
        """
        创建系统消息字典列表
        :param msgs: 系统消息字符串列表
        :return: 系统消息字典列表
        """
        return [self._system_msg(msg) for msg in msgs]

    def _default_system_msg(self):
        """
        获取默认的系统消息字典
        :return: 默认的系统消息字典
        """
        return self._system_msg(self.system_prompt)

    def _update_costs(self, usage: Union[dict, BaseModel], model: str = None, local_calc_usage: bool = True, usage_source: str = "unknown"):
        """
        更新每次请求的令牌成本
        :param usage: 使用情况信息，可以是字典或BaseModel对象
        :param model: 模型名称或在某些场景中称为端点
        :param local_calc_usage: 某些模型不计算使用情况，它将覆盖LLMConfig.calc_usage
        """
        self._get_usage_audit().record(usage,usage_source)
        calc_usage = self.config.calc_usage and local_calc_usage
        model = model or self.pricing_plan
        model = model or self.model
        usage = usage.model_dump() if isinstance(usage, BaseModel) else usage
        if calc_usage and self.cost_manager and usage:
            try:
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                self.cost_manager.update_cost(prompt_tokens, completion_tokens, model)
            except Exception as e:
                logger.error(f"{self.__class__.__name__} updates costs failed! exp: {e}")

    def _get_usage_audit(self):
        if not hasattr(self,'_paper_usage_audit'):
            self._paper_usage_audit=UsageAudit()
        return self._paper_usage_audit

    def get_usage_audit(self):
        return self._get_usage_audit().snapshot()

    def get_costs(self) -> Costs:
        """
        获取总成本信息
        :return: Costs对象，包含总成本相关信息
        """
        if not self.cost_manager:
            return Costs(0, 0, 0, 0)
        return self.cost_manager.get_costs()

    def get_last_stage_cost(self) -> Costs:
        """
        获取上一阶段的成本信息
        :return: Costs对象，包含上一阶段成本相关信息
        """
        if not self.cost_manager:
            return Costs(0, 0, 0, 0)
        return self.cost_manager.get_last_stage_cost()

    async def aask(
        self,
        msg: Union[str, list[dict[str, str]]],
        system_msgs: Optional[list[str]] = None,
        format_msgs: Optional[list[dict[str, str]]] = None,
        images: Optional[Union[str, list[str]]] = None,
        timeout=USE_CONFIG_TIMEOUT,
        stream=None,
        max_tokens = None,
        format = "text",
    ) -> str:
        """
        异步发送请求并获取响应
        :param msg: 用户消息，可以是字符串或消息字典列表
        :param system_msgs: 可选的系统消息字符串列表
        :param format_msgs: 可选的格式化消息字典列表
        :param images: 可选的图片（可能用于支持图像相关的模型交互，如gpt-4v）
        :param timeout: 超时时间
        :param stream: 是否流式处理，默认为配置中的stream值
        :param max_tokens: 最大令牌数
        :param format: 响应格式，默认为"text"
        :return: 响应文本
        """
        if system_msgs:
            message = self._system_msgs(system_msgs)
        else:
            message = [self._default_system_msg()]
        if not self.use_system_prompt:
            message = []
        if format_msgs:
            message.extend(format_msgs)
        if isinstance(msg, str):
            message.append(self._user_msg(msg, images=images))
        else:
            message.extend(msg)
        if stream is None:
            stream = self.config.stream
        # logger.debug(message)
        async with self.semaphore:
            rsp = await self.acompletion_text(message, stream=stream, timeout=self.get_timeout(timeout), max_tokens = max_tokens, format = format)
        return rsp

    def _extract_assistant_rsp(self, context):
        """
        从上下文消息中提取助手的响应文本
        :param context: 消息上下文列表
        :return: 助手的响应文本
        """
        return "\n".join([i["content"] for i in context if i["role"] == "assistant"])

    async def aask_batch(self, msgs: list, timeout=USE_CONFIG_TIMEOUT) -> str:
        """
        批量异步发送请求并获取响应（顺序提问）
        :param msgs: 消息列表
        :param timeout: 超时时间
        :return: 最终的响应文本
        """
        context = []
        for msg in msgs:
            umsg = self._user_msg(msg)
            context.append(umsg)
            rsp_text = await self.acompletion_text(context, timeout=self.get_timeout(timeout))
            context.append(self._assistant_msg(rsp_text))
        return self._extract_assistant_rsp(context)

    async def aask_code(self, messages: Union[str, Message, list[dict]], timeout=USE_CONFIG_TIMEOUT, **kwargs) -> dict:
        """
        异步请求获取代码相关响应（未实现，子类需实现）
        :param messages: 消息，可以是字符串、Message对象或字典列表
        :param timeout: 超时时间
        :param kwargs: 其他关键字参数
        :return: 响应字典
        """
        raise NotImplementedError

    @abstractmethod
    async def _achat_completion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT):
        """
        抽象方法，由继承类实现，用于异步获取聊天完成结果
        :param messages: 消息字典列表
        :param timeout: 超时时间
        """
        """_achat_completion implemented by inherited class"""

    @abstractmethod
    async def acompletion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens: int = None):
        """
        抽象方法，由继承类实现，用于异步完成操作
        所有GPT API都需要提供标准的OpenAI完成接口
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hello, show me python hello world code"},
            # {"role": "assistant", "content": ...}, # 如果历史记录中有答案，也应包含
        ]
        :param messages: 消息字典列表
        :param timeout: 超时时间
        :param max_tokens: 最大令牌数
        """
        """Asynchronous version of completion
        All GPTAPIs are required to provide the standard OpenAI completion interface
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hello, show me python hello world code"},
            # {"role": "assistant", "content": ...}, # If there is an answer in the history, also include it
        ]
        """

    @abstractmethod
    async def _achat_completion_stream(self, messages: list[dict], timeout: int = USE_CONFIG_TIMEOUT, max_tokens: int = None) -> str:
        """
        抽象方法，由继承类实现，用于异步获取聊天完成结果（流式处理）
        :param messages: 消息字典列表
        :param timeout: 超时时间
        :param max_tokens: 最大令牌数
        """
        """_achat_completion_stream implemented by inherited class"""

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(min=1, max=60),
        after=after_log(logger, logger.level("WARNING").name),
        retry=retry_if_exception_type(ConnectionError),
        retry_error_callback=log_and_reraise,
    )
    async def acompletion_text(
        self, messages: list[dict], stream: bool = False, timeout: int = USE_CONFIG_TIMEOUT, max_tokens = None, format = "text"
    ) -> str:
        """
        异步完成操作并返回文本结果，支持流式打印
        :param messages: 消息字典列表
        :param stream: 是否流式处理
        :param timeout: 超时时间
        :param max_tokens: 最大令牌数
        :param format: 响应格式
        :return: 响应文本
        """
        if stream:
            return await self._achat_completion_stream(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens, format = format)
        resp = await self._achat_completion(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens, format = format)
        return self.get_choice_text(resp)

    def get_choice_text(self, rsp: dict) -> str:
        """
        从响应中获取第一个选择的文本内容
        :param rsp: 响应字典
        :return: 第一个选择的文本内容
        """
        return rsp.get("choices")[0]["message"]["content"]

    def get_choice_delta_text(self, rsp: dict) -> str:
        """
        从流式响应中获取第一个选择的增量文本内容
        :param rsp: 响应字典
        :return: 第一个选择的增量文本内容
        """
        return rsp.get("choices", [{}])[0].get("delta", {}).get("content", "")

    def get_choice_function(self, rsp: dict) -> dict:
        """
        从响应中获取第一个选择的函数信息
        :param rsp: OpenAI chat.completion响应JSON，注意"message"必须包含"tool_calls"，
                    并且"tool_calls"必须包含"function"
        :return: 第一个选择的函数信息字典
        """
        return rsp.get("choices")[0]["message"]["tool_calls"][0]["function"]

    def get_choice_function_arguments(self, rsp: dict) -> dict:
        """
        从响应中获取第一个选择的函数参数信息
        :param rsp: 与self.get_choice_function(rsp)中的响应字典相同
        :return: 第一个选择的函数参数信息字典
        """
        return json.loads(self.get_choice_function(rsp)["arguments"], strict=False)

    def messages_to_prompt(self, messages: list[dict]):
        """
        将消息字典列表转换为提示字符串，格式为"role: content"的形式
        :param messages: 消息字典列表
        :return: 提示字符串
        """
        return "\n".join([f"{i['role']}: {i['content']}" for i in messages])

    def messages_to_dict(self, messages):
        """
        将消息对象转换为消息字典列表
        :param messages: 消息对象，可以是Message对象列表
        :return: 消息字典列表
        """
        return [i.to_dict() for i in messages]

    def with_model(self, model: str):
        """
        设置模型名称并返回自身实例
        :param model: 模型名称
        :return: 自身实例
        """
        self.config.model = model
        return self

    def get_timeout(self, timeout: int) -> int:
        """
        获取超时时间
        :param timeout: 传入的超时时间
        :return: 最终使用的超时时间，优先使用传入的超时时间，其次是配置中的超时时间，最后是默认的LLM_API_TIMEOUT
        """
        return timeout or self.config.timeout or LLM_API_TIMEOUT

    def get_maxtokens(self) -> int:
        pass  # 该方法未实现，可能需要子类根据具体需求实现