from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from Option.Config2 import Config
from Core.Common.Context import Context
from Core.Provider.BaseLLM import BaseLLM


# 定义一个混入类 ContextMixin，用于处理上下文和配置相关的功能
class ContextMixin(BaseModel):
    """Mixin class for context and config"""

    # 配置模型，允许任意类型的属性和额外的属性
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # Pydantic 在使用继承时对私有属性存在问题，因此我们使用 private_* 代替
    # 相关问题链接：
    # - https://github.com/pydantic/pydantic/issues/7142
    # - https://github.com/pydantic/pydantic/issues/7083
    # - https://github.com/pydantic/pydantic/issues/7091
    # 私有属性，用于存储上下文对象，默认值为 None，在序列化时会被排除
    private_context: Optional[Context] = Field(default=None, exclude=True)
    # 私有属性，用于存储配置对象，默认值为 None，在序列化时会被排除
    private_config: Optional[Config] = Field(default=None, exclude=True)
    # 私有属性，用于存储大语言模型对象，默认值为 None，在序列化时会被排除
    private_llm: Optional[BaseLLM] = Field(default=None, exclude=True)

    # 模型验证器，在验证完成后调用
    @model_validator(mode="after")
    def validate_context_mixin_extra(self):
        # 处理额外的上下文混合相关的属性
        self._process_context_mixin_extra()
        return self

    def _process_context_mixin_extra(self):
        """Process the extra field"""
        # 获取模型的额外属性（如果有）
        kwargs = self.model_extra or {}
        # 从额外属性中取出 "context" 并设置上下文对象
        self.set_context(kwargs.pop("context", None))
        # 从额外属性中取出 "config" 并设置配置对象
        self.set_config(kwargs.pop("config", None))
        # 从额外属性中取出 "llm" 并设置大语言模型对象
        self.set_llm(kwargs.pop("llm", None))

    def set(self, k, v, override=False):
        """Set attribute"""
        # 如果 override 为 True 或者属性 k 不存在，则设置属性 k 的值为 v
        if override or not self.__dict__.get(k):
            self.__dict__[k] = v

    def set_context(self, context: Context, override=True):
        """Set context"""
        # 设置上下文对象，调用 set 方法并传入 "private_context" 和 context
        self.set("private_context", context, override)

    def set_config(self, config: Config, override=False):
        """Set config"""
        # 设置配置对象，调用 set 方法并传入 "private_config" 和 config
        self.set("private_config", config, override)
        if config is not None:
            _ = self.llm  # 初始化大语言模型

    def set_llm(self, llm: BaseLLM, override=False):
        """Set llm"""
        # 设置大语言模型对象，调用 set 方法并传入 "private_llm" 和 llm
        self.set("private_llm", llm, override)

    # 配置属性的 getter 方法
    @property
    def config(self) -> Config:
        """Role config: role config > context config"""
        # 如果存在私有配置对象，则返回私有配置对象，否则返回上下文的配置对象
        if self.private_config:
            return self.private_config
        return self.context.config

    # 配置属性的 setter 方法
    @config.setter
    def config(self, config: Config) -> None:
        """Set config"""
        # 设置配置对象，调用 set_config 方法
        self.set_config(config)

    # 上下文属性的 getter 方法
    @property
    def context(self) -> Context:
        """Role context: role context > context"""
        # 如果存在私有上下文对象，则返回私有上下文对象，否则返回一个默认的 Context 对象
        if self.private_context:
            return self.private_context
        return Context()

    # 上下文属性的 setter 方法
    @context.setter
    def context(self, context: Context) -> None:
        """Set context"""
        # 设置上下文对象，调用 set_context 方法
        self.set_context(context)

    # 大语言模型属性的 getter 方法
    @property
    def llm(self) -> BaseLLM:
        """Role llm: if not existed, init from role.config"""
        # 如果私有大语言模型对象不存在，则根据上下文和配置初始化一个大语言模型对象
        if not self.private_llm:
            self.private_llm = self.context.llm_with_cost_manager_from_llm_config(self.config.llm)
        return self.private_llm

    # 大语言模型属性的 setter 方法
    @llm.setter
    def llm(self, llm: BaseLLM) -> None:
        """Set llm"""
        # 设置大语言模型对象，将私有大语言模型对象设置为传入的 llm
        self.private_llm = llm