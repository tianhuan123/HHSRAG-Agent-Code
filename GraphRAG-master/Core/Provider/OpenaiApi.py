from __future__ import annotations

import asyncio
from typing import Optional

import numpy as np
import ollama
# from langchain_ollama import ChatOllama
# 导入OpenAI相关的类和异常
from openai import AsyncOpenAI, AsyncStream
from openai._base_client import AsyncHttpxClientWrapper
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk
# 导入tenacity库用于重试机制
from tenacity import (
    after_log,
    retry,
    retry_if_exception_type,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoTokenizer

# 导入自定义的配置类、常量、日志模块、基类、注册装饰器、工具函数、成本管理类、异常处理类和令牌计数器
from Config.LLMConfig import LLMConfig, LLMType
from Core.Common.Constants import USE_CONFIG_TIMEOUT
from Core.Common.CostManager import CostManager
from Core.Common.Logger import log_llm_stream, logger
from Core.Common.Utils import log_and_reraise, prase_json_from_response
from Core.Provider.BaseLLM import BaseLLM
from Core.Provider.LLMProviderRegister import register_provider
from Core.Utils.TokenCounter import (
    count_input_tokens,
    count_output_tokens,
    get_max_completion_tokens,
)
from functools import wraps

class LLMResponseError(RuntimeError):
    """Invalid content: do not retry unchanged requests six times."""
    pass

# '''添加装饰器：创建了一个名为 batch_delay 的异步装饰器，它会跟踪函数调用次数
# 计数与延时：每调用 10 次后，装饰器会自动暂停 3 秒
# 保持主体不变：acompletion_text 方法的原始逻辑完全没有改变，所有新增功能都通过装饰器实现'''
# def batch_delay(batch_size=10, delay=60):
#     """装饰器：每执行batch_size次后暂停delay秒"""
#     counter = 0
#
#     def decorator(func):
#         @wraps(func)
#         async def wrapper(*args, **kwargs):
#             nonlocal counter
#             counter += 1
#
#             # 执行原函数
#             result = await func(*args, **kwargs)
#
#             # 检查是否需要暂停（第10次、20次、30次...之后）
#             if counter % batch_size == 0:
#                 await asyncio.sleep(delay)
#
#             return result
#
#         return wrapper
#
#     return decorator
# 使用装饰器将OpenAILLM类注册到提供者注册表中，支持多种LLM类型
@register_provider(
    [
        LLMType.OPENAI,
        LLMType.Deepseek_R1,
        LLMType.FIREWORKS,
    ]
)
class OpenAILLM(BaseLLM):
    """Check https://platform.openai.com/examples for examples"""

    def __init__(self, config: LLMConfig):
        # 保存配置信息
        self.config = config
        # 初始化OpenAI客户端
        self._init_client()
        # 是否自动计算最大令牌数的标志
        self.auto_max_tokens = False
        # 成本管理对象
        self.cost_manager: Optional[CostManager] = None
        # 异步信号量，用于控制并发请求数量
        self.semaphore = asyncio.Semaphore(config.max_concurrent)

    def _init_client(self):
        """https://github.com/openai/openai-python#async-usage"""
        # 保存模型名称
        self.model = self.config.model  # Used in _calc_usage & _cons_kwargs
        # 保存定价计划
        self.pricing_plan = self.config.pricing_plan or self.model
        # 生成客户端初始化所需的关键字参数
        kwargs = self._make_client_kwargs()
        # 初始化异步OpenAI客户端
        self.aclient = AsyncOpenAI(**kwargs)

    def _make_client_kwargs(self) -> dict:
        # 初始化客户端所需的基本关键字参数
        kwargs = {"api_key": self.config.api_key, "base_url": self.config.base_url}

        # 如果配置了代理，需要设置http_client
        if proxy_params := self._get_proxy_params():
            kwargs["http_client"] = AsyncHttpxClientWrapper(**proxy_params)

        return kwargs

    def _get_proxy_params(self) -> dict:
        params = {}
        # 如果配置了代理，设置代理参数
        if self.config.proxy:
            params = {"proxies": self.config.proxy}
            if self.config.base_url:
                params["base_url"] = self.config.base_url

        return params

    async def _achat_completion_stream(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens = None) -> str:
        try:
            # 以流式方式创建聊天完成请求
            response: AsyncStream[ChatCompletionChunk] = await self.aclient.chat.completions.create(
                **self._cons_kwargs(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens), stream=True
            )
            # 初始化使用情况信息
            usage = None
            # 存储收集到的消息块
            collected_messages = []
            # 完成标志
            has_finished = False
            # 异步迭代流式响应的每个块
            async for chunk in response:
                # 提取消息块内容
                chunk_message = chunk.choices[0].delta.content or "" if chunk.choices else ""
                # 提取完成原因
                finish_reason = (
                    chunk.choices[0].finish_reason if chunk.choices and hasattr(chunk.choices[0], "finish_reason") else None
                )
                # 记录流式消息
                log_llm_stream(chunk_message)
                # 收集消息块
                collected_messages.append(chunk_message)
                # 检查块是否包含使用情况信息
                chunk_has_usage = hasattr(chunk, "usage") and chunk.usage
                if has_finished:
                    # 对于oneapi，在完成原因不为空的块之后可能还有一个包含使用情况的块
                    if chunk_has_usage:
                        usage = CompletionUsage(**chunk.usage) if isinstance(chunk.usage, dict) else chunk.usage
                if finish_reason:
                    if chunk_has_usage:
                        # 某些服务（如Fireworks）的使用情况信息在块的属性中
                        if isinstance(chunk.usage, CompletionUsage):
                            usage = chunk.usage
                        else:
                            usage = CompletionUsage(**chunk.usage)
                    elif hasattr(chunk.choices[0], "usage"):
                        # 某些服务（如Moonshot）的使用情况信息在块的选择项的属性中
                        usage = CompletionUsage(**chunk.choices[0].usage)
                    has_finished = True
    
        except Exception:
            self._get_usage_audit().record(None)
            raise
        # 记录换行符
        log_llm_stream("\n")
        # 拼接完整的回复内容
        full_reply_content = "".join(collected_messages)
        usage_source='api' if usage else 'estimate'
        if not usage:
            # 某些服务（如OpenAI或OpenLLM）不提供使用情况属性，需要手动计算
            usage = self._calc_usage(messages, full_reply_content)

        # 更新成本信息
        self._update_costs(usage,usage_source=usage_source)
        return full_reply_content

    def _cons_kwargs(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens = None, **extra_kwargs) -> dict:
        # 生成创建聊天完成请求所需的关键字参数
        kwargs = {
            "messages": messages,
            "max_tokens": self._get_max_tokens(messages),
            # "n": 1,  # Some services do not provide this parameter, such as mistral
            "stop": ["[/INST]", "<<SYS>>"],  # default it's None and gpt4-v can't have this one
            "temperature": self.config.temperature,
            "model": self.model,
            "timeout": self.get_timeout(timeout),
        }
        if "o1-" in self.model:
            # 兼容OpenAI的o1系列模型
            kwargs["temperature"] = 1
            kwargs.pop("max_tokens")
        if max_tokens != None:
            kwargs["max_tokens"] = max_tokens
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        # DeepSeek official endpoint: explicitly disable thinking for every stage.
        # Do not send provider-specific parameters to other compatible services.
        from urllib.parse import urlparse
        if urlparse(str(self.config.base_url)).hostname == "api.deepseek.com":
            body = dict(kwargs.get("extra_body") or {})
            body["thinking"] = {"type": "disabled"}
            kwargs["extra_body"] = body
            directive = ("Output only the final result required by the task. "
                         "Do not output analysis, reasoning steps, or <think> tags. "
                         "If JSON is requested, output only valid JSON without markdown fences.")
            kwargs["messages"] = [{"role": "system", "content": directive}] + [dict(m) for m in messages]
        return kwargs

    async def _achat_completion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens = None) -> ChatCompletion:
        # 生成创建聊天完成请求所需的关键字参数
        kwargs = self._cons_kwargs(messages, timeout=self.get_timeout(timeout), max_tokens=max_tokens)

        # 发送聊天完成请求
        try:
            rsp: ChatCompletion = await self.aclient.chat.completions.create(**kwargs)
        except Exception:
            self._get_usage_audit().record(None)
            raise
        # API usage accounted even when later response parsing fails and retries.
        self._update_costs(rsp.usage,usage_source='api')
        observer=getattr(self, '_response_observer', None)
        if callable(observer):
            observer({
                'id':getattr(rsp,'id',None), 'model':getattr(rsp,'model',None),
                'created':getattr(rsp,'created',None),
                'request':{k:kwargs.get(k) for k in ('max_tokens','temperature','stop','response_format')},
                'choices':[{'index':getattr(c,'index',None),
                    'finish_reason':getattr(c,'finish_reason',None),
                    'content':getattr(c.message,'content',None),
                    'reasoning_content':getattr(c.message,'reasoning_content',None)} for c in rsp.choices],
                'usage':rsp.usage.model_dump() if rsp.usage is not None else None,
            })
        return rsp

    async def acompletion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT) -> ChatCompletion:
        # 调用内部方法进行聊天完成请求
        return await self._achat_completion(messages, timeout=self.get_timeout(timeout))

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        after=after_log(logger, logger.level("WARNING").name),
        retry=retry_if_exception(lambda exc: not isinstance(exc,LLMResponseError)),
        retry_error_callback=log_and_reraise,
    )
    # @batch_delay(batch_size=10, delay=3)  # 添加装饰器
    async def acompletion_text(self, messages: list[dict], stream=False, timeout=USE_CONFIG_TIMEOUT, max_tokens = None, format = "text") -> str:
        """when streaming, print each token in place."""

        if stream:
            # 如果是流式请求，调用流式完成方法
            return await self._achat_completion_stream(messages, timeout=timeout, max_tokens = max_tokens)
        # 发送非流式聊天完成请求
        rsp = await self._achat_completion(messages, timeout=self.get_timeout(timeout), max_tokens = max_tokens)

        choice=rsp.choices[0] if rsp.choices else None
        finish=getattr(choice,'finish_reason',None)
        rsp_text=self.get_choice_text(rsp) or ''
        reasoning=getattr(getattr(choice,'message',None),'reasoning_content','') or ''
        logger.info(f"LLM response model={self.model} finish_reason={finish} content_chars={len(rsp_text)} reasoning_chars={len(reasoning)}")
        if not rsp_text.strip() or (format=='json' and finish=='length'):
            self._get_usage_audit().invalid_responses+=1
            raise LLMResponseError(f'LLM返回空正文或JSON被截断：finish_reason={finish}, content_chars={len(rsp_text)}。检查Option方法配置中的llm.max_token（建议先16384），不要用转换器llm配置代替。')
        if format=='json':
            parsed=prase_json_from_response(rsp_text)
            if parsed is None:
                self._get_usage_audit().invalid_responses+=1
                raise LLMResponseError('LLM正文无法解析为JSON；已计入usage，不重试相同请求。')
            return parsed
        return rsp_text

    def get_choice_text(self, rsp: ChatCompletion) -> str:
        """Required to provide the first text of choice"""
        # 提取回复中的第一个选择的文本内容
        return rsp.choices[0].message.content if rsp.choices else ""

    def _calc_usage(self, messages: list[dict], rsp: str) -> CompletionUsage:
        # 初始化使用情况信息
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        if not self.config.calc_usage:
            return usage

        try:
            # 计算输入消息的令牌数
            usage.prompt_tokens = count_input_tokens(messages, self.pricing_plan)
            # 计算输出回复的令牌数
            usage.completion_tokens = count_output_tokens(rsp, self.pricing_plan)
        except Exception as e:
            # 记录使用情况计算失败的警告信息
            logger.warning(f"usage calculation failed: {e}")

        return usage

    def _get_max_tokens(self, messages: list[dict]):
        if not self.auto_max_tokens:
            # 如果不自动计算最大令牌数，使用配置中的最大令牌数
            return self.config.max_token
        # FIXME
        # https://community.openai.com/t/why-is-gpt-3-5-turbo-1106-max-tokens-limited-to-4096/494973/3
        # 计算最大完成令牌数，并取最小值
        return max(1,min(get_max_completion_tokens(messages,self.model,self.config.max_token),self.config.max_token))

    def get_maxtokens(self) -> int:
        # 此处代码有误，应该是返回配置中的最大令牌数
        return self.config.max_token

    async def openai_embedding(self, text):
        # 创建嵌入请求
        response = await self.aclient.embeddings.create(
            model = self.model, input = text, encoding_format = "float"
        )
        # 将嵌入结果转换为NumPy数组
        return np.array([dp.embedding for dp in response.data])

@register_provider([LLMType.OPEN_LLM])
class OPEN_LLM(BaseLLM):
    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model
        self.cost_manager: Optional[CostManager] = None
        self.auto_max_tokens = False
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        # 初始化 tokenizer，用于 token 统计
        try:
            #self.tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1")
            # self.tokenizer = AutoTokenizer.from_pretrained("DeepSeek-R1-Distill-Qwen-1.5B")
            # 加载本地 tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(r"D:\Program Files (x86)\deepseek-tokenizer\r1ByApi")
        except Exception as e:
            logger.warning(f"[OPEN_LLM] tokenizer loading failed: {e}, fallback to basic tokenizer")
            self.tokenizer = None

    @retry(
        wait=wait_random_exponential(min=1, max=10),
        stop=stop_after_attempt(3),
        after=after_log(logger, logger.level("WARNING").name),
        retry=retry_if_exception(lambda exc: not isinstance(exc,LLMResponseError)),
        retry_error_callback=log_and_reraise,
    )
    async def acompletion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT):
        # 调用内部实现，返回完整的聊天响应
        return await self._achat_completion(messages, timeout=timeout)

    async def acompletion_text(self, messages: list[dict], stream=False, timeout=USE_CONFIG_TIMEOUT, max_tokens=None, format="text") -> str:
        if stream:
            return await self._achat_completion_stream(messages, timeout=timeout, max_tokens=max_tokens)
        rsp = await self._achat_completion(messages, timeout=timeout, max_tokens=max_tokens)
        rsp_text = self.get_choice_text(rsp)
        if format == "json":
            return prase_json_from_response(rsp_text)
        return rsp_text

    async def _achat_completion(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens=None) -> dict:
        response = await asyncio.to_thread(
            lambda: ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": max_tokens or self.get_maxtokens()
                }
            )
        )
        # 手动计算 token usage
        usage = self._calc_usage(messages, response['message']['content'], raw_response=response)
        source='api' if isinstance(response,dict) and response.get('usage') else 'estimate'
        self._update_costs(response['usage'] if source=='api' else usage,usage_source=source)
        return response

    async def _achat_completion_stream(self, messages: list[dict], timeout=USE_CONFIG_TIMEOUT, max_tokens=None) -> str:
        collected_chunks = []
        try:
            stream = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": max_tokens or self.get_maxtokens()
                },
                stream=True
            )
            for chunk in stream:
                content = chunk['message']['content']
                log_llm_stream(content)
                collected_chunks.append(content)
            log_llm_stream("\n")
            rsp_text = "".join(collected_chunks)
            usage = self._calc_usage(messages, rsp_text)
            self._update_costs(usage,usage_source='estimate')
            return rsp_text
        except Exception as e:
            logger.error(f"[OPEN_LLM stream] error: {e}")
            raise e
#GPT 系列模型使用的是名为 tiktoken 的分词器,Ollama使用 transformers tokenizer
    def _calc_usage(self, messages: list[dict], rsp: str, raw_response: dict = None) -> CompletionUsage:
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

        if not self.config.calc_usage:
            return usage

        try:
            # ✅ 第一优先：如果模型原始返回包含 usage 字段（部分 Ollama 模型可能支持）
            if raw_response and "usage" in raw_response:
                usage.prompt_tokens = raw_response["usage"].get("prompt_tokens", 0)
                usage.completion_tokens = raw_response["usage"].get("completion_tokens", 0)
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
                return usage

            # ✅ 第二优先：使用 transformers tokenizer（推荐准确方式）
            if hasattr(self, "tokenizer") and self.tokenizer:
                prompt_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
                prompt_tokens = self.tokenizer.encode(prompt_text, add_special_tokens=False)
                completion_tokens = self.tokenizer.encode(rsp, add_special_tokens=False)
                usage.prompt_tokens = len(prompt_tokens)
                usage.completion_tokens = len(completion_tokens)
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
                return usage

            # ✅ 第三优先：粗略估算 fallback（字符长度 / 4）
            def rough_token_count(text: str) -> int:
                return max(1, int(len(text) / 4))

            usage.prompt_tokens = sum(rough_token_count(msg["content"]) for msg in messages)
            usage.completion_tokens = rough_token_count(rsp)
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

            logger.info(
                f"[OPEN_LLM fallback] Used rough estimate for token count: prompt={usage.prompt_tokens}, completion={usage.completion_tokens}")
            return usage

        except Exception as e:
            logger.warning(f"[OPEN_LLM usage] token count failed entirely: {e}")
            return usage

    def get_choice_text(self, rsp: dict) -> str:
        return rsp['message']['content']

    def get_maxtokens(self) -> int:
        return self.config.max_token

    async def openLLM_embedding(self, text):
        # ollama 目前尚无 embedding API，此处为兼容结构给出 dummy embedding
        # 若你有本地 embedding 模型，如使用 langchain + HuggingFace，可集成真实嵌入
        fake_embedding = np.random.rand(1, 768)  # dummy embedding
        return fake_embedding

