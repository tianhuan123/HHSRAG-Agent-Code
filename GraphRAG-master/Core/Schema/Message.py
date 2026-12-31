from __future__ import annotations

import json
import os.path
import uuid
from abc import ABC
from json import JSONDecodeError
from typing import Any,  Optional, Type, TypeVar, Union

from pydantic import (
    BaseModel,
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from Core.Common.Constants import (
    MESSAGE_ROUTE_CAUSE_BY,
    MESSAGE_ROUTE_FROM,
    MESSAGE_ROUTE_TO,
    MESSAGE_ROUTE_TO_ALL
)
from Core.Common.Logger import logger
from Core.Common.Utils import any_to_str, any_to_str_set
from Core.Utils.Exceptions import handle_exception


class SerializationMixin(BaseModel, extra="forbid"):
    """
    多态子类的序列化/反序列化混入类。
    - 首先，我们需要知道 pydantic 并非为多态性设计。
    - 如果 Engineer 是 Role 的子类，它会被序列化为 Role。如果我们希望将其序列化为 Engineer，我们需要向 Engineer 添加 `class name`。因此，我们需要 Engineer 继承 SerializationMixin。

    更多细节：
    - https://docs.pydantic.dev/latest/concepts/serialization/
    - https://github.com/pydantic/pydantic/discussions/7008 讨论了如何避免 `__get_pydantic_core_schema__`
    """

    __is_polymorphic_base = False
    __subclasses_map__ = {}

    @model_serializer(mode="wrap")
    def __serialize_with_class_type__(self, default_serializer) -> Any:
        """
        使用默认序列化器进行序列化，然后添加 `__module_class_name` 字段并返回。
        :param default_serializer: 默认的序列化器函数。
        :return: 包含 `__module_class_name` 字段的序列化结果。
        """
        ret = default_serializer(self)
        ret["__module_class_name"] = f"{self.__class__.__module__}.{self.__class__.__qualname__}"
        return ret

    @model_validator(mode="wrap")
    @classmethod
    def __convert_to_real_type__(cls, value: Any, handler):
        """
        将输入值转换为实际的类型。
        :param value: 输入值，可能是字典或其他类型。
        :param handler: 用于处理值的函数。
        :return: 转换后的实际类型的对象。
        """
        if isinstance(value, dict) is False:
            return handler(value)

        # 处理字典，确保移除 __module_class_name 字段
        class_full_name = value.pop("__module_class_name", None)

        # 如果不是多态基类，则通过默认处理程序构造对象
        if not cls.__is_polymorphic_base:
            if class_full_name is None:
                return handler(value)
            elif str(cls) == f"<class '{class_full_name}'>":
                return handler(value)
            else:
                # 尝试实例化但不是多态基类的情况
                pass

        # 否则查找正确的多态类型并构造该类型的对象
        if class_full_name is None:
            raise ValueError("Missing __module_class_name field")

        class_type = cls.__subclasses_map__.get(class_full_name, None)

        if class_type is None:
            # 尝试动态导入（待实现）
            raise TypeError(f"Trying to instantiate {class_full_name}, which has not yet been defined!")

        return class_type(**value)

    def __init_subclass__(cls, is_polymorphic_base: bool = False, **kwargs):
        """
        子类初始化方法，设置多态基类标志并将子类添加到子类映射中。
        :param is_polymorphic_base: 是否为多态基类，布尔值。
        :param kwargs: 其他关键字参数。
        """
        cls.__is_polymorphic_base = is_polymorphic_base
        cls.__subclasses_map__[f"{cls.__module__}.{cls.__qualname__}"] = cls
        super().__init_subclass__(**kwargs)


class SimpleMessage(BaseModel):
    """
    简单消息类，包含消息内容和角色。
    """
    content: str
    role: str


class Document(BaseModel):
    """
    表示文档的类。
    """
    root_path: str = ""
    filename: str = ""
    content: str = ""

    def get_meta(self) -> Document:
        """
        获取文档的元数据，返回一个具有相同根路径和文件名的新 Document 实例。
        :return: 新的 Document 实例。
        """
        return Document(root_path=self.root_path, filename=self.filename)

    @property
    def root_relative_path(self):
        """
        获取相对于 git 仓库根目录的相对路径。
        :return: 相对路径字符串。
        """
        return os.path.join(self.root_path, self.filename)

    def __str__(self):
        """
        返回文档内容字符串。
        :return: 文档内容。
        """
        return self.content

    def __repr__(self):
        """
        返回文档内容字符串，用于表示文档对象。
        :return: 文档内容。
        """
        return self.content


class Message(BaseModel):
    """
    消息类，格式为 list[<role>: <content>]。
    """
    id: str = Field(default="", validate_default=True)  # 根据 RFC 135 第 2.2.3.1.1 节
    content: str
    instruct_content: Optional[BaseModel] = Field(default=None, validate_default=True)
    role: str = "user"  # 角色类型，如 system / user / assistant
    # cause_by: str = Field(default="", validate_default=True)
    sent_from: str = Field(default="", validate_default=True)
    send_to: set[str] = Field(default={MESSAGE_ROUTE_TO_ALL}, validate_default=True)

    @field_validator("id", mode="before")
    @classmethod
    def check_id(cls, id: str) -> str:
        """
        检查消息 ID，若为空则生成一个 UUID。
        :param id: 消息 ID 字符串。
        :return: 处理后的消息 ID 字符串。
        """
        return id if id else uuid.uuid4().hex

    @field_validator("sent_from", mode="before")
    @classmethod
    def check_sent_from(cls, sent_from: Any) -> str:
        """
        检查消息发送者，将非字符串类型转换为字符串。
        :param sent_from: 消息发送者，可以是任何类型。
        :return: 处理后的消息发送者字符串。
        """
        return any_to_str(sent_from if sent_from else "")

    @field_validator("send_to", mode="before")
    @classmethod
    def check_send_to(cls, send_to: Any) -> set:
        """
        检查消息接收者集合，将非字符串类型转换为字符串集合。
        :param send_to: 消息接收者，可以是任何类型。
        :return: 处理后的消息接收者集合。
        """
        return any_to_str_set(send_to if send_to else {MESSAGE_ROUTE_TO_ALL})

    @field_serializer("send_to", mode="plain")
    def ser_send_to(self, send_to: set) -> list:
        """
        将消息接收者集合序列化为列表。
        :param send_to: 消息接收者集合。
        :return: 消息接收者列表。
        """
        return list(send_to)

    def __init__(self, content: str = "", **data: Any):
        """
        初始化消息对象，设置内容和其他数据。
        :param content: 消息内容字符串，默认为空。
        :param data: 其他关键字参数。
        """
        data["content"] = data.get("content", content)
        super().__init__(**data)

    def __setattr__(self, key, val):
        """
        重写属性设置方法，将特定非字符串参数转换为字符串参数。
        :param key: 属性名。
        :param val: 属性值。
        """
        if key == MESSAGE_ROUTE_CAUSE_BY:
            new_val = any_to_str(val)
        elif key == MESSAGE_ROUTE_FROM:
            new_val = any_to_str(val)
        elif key == MESSAGE_ROUTE_TO:
            new_val = any_to_str_set(val)
        else:
            new_val = val
        super().__setattr__(key, new_val)

    def __str__(self):
        """
        返回消息字符串表示，根据是否有指令内容进行不同格式的返回。
        :return: 消息字符串。
        """
        # prefix = '-'.join([self.role, str(self.cause_by)])
        if self.instruct_content:
            return f"{self.role}: {self.instruct_content.model_dump()}"
        return f"{self.role}: {self.content}"

    def __repr__(self):
        """
        返回消息字符串表示，用于表示消息对象。
        :return: 消息字符串。
        """
        return self.__str__()

    def rag_key(self) -> str:
        """
        获取用于搜索的关键内容，返回消息内容。
        :return: 消息内容字符串。
        """
        return self.content

    def to_dict(self) -> dict:
        """
        将消息转换为字典，包含角色和内容，用于 LLM 调用。
        :return: 包含角色和内容的字典。
        """
        return {"role": self.role, "content": self.content}

    def dump(self) -> str:
        """
        将消息对象转换为 JSON 字符串。
        :return: JSON 字符串。
        """
        return self.model_dump_json(exclude_none=True, warnings=False)

    @staticmethod
    @handle_exception(exception_type=JSONDecodeError, default_return=None)
    def load(val):
        """
        将 JSON 字符串转换为消息对象。
        :param val: JSON 字符串。
        :return: 消息对象，若解析失败则返回 None。
        """
        try:
            m = json.loads(val)
            id = m.get("id")
            if "id" in m:
                del m["id"]
            msg = Message(**m)
            if id:
                msg.id = id
            return msg
        except JSONDecodeError as err:
            logger.error(f"parse json failed: {val}, error:{err}")
        return None


class UserMessage(Message):
    """
    用户消息类，便于支持 OpenAI 的消息，继承自 Message 类，角色固定为 "user"。
    """
    def __init__(self, content: str):
        super().__init__(content=content, role="user")


class SystemMessage(Message):
    """
    系统消息类，便于支持 OpenAI 的消息，继承自 Message 类，角色固定为 "system"。
    """
    def __init__(self, content: str):
        super().__init__(content=content, role="system")


class AIMessage(Message):
    """
    AI 消息类，便于支持 OpenAI 的消息，继承自 Message 类，角色固定为 "assistant"。
    """
    def __init__(self, content: str):
        super().__init__(content=content, role="assistant")


# 定义一个泛型类型变量
T = TypeVar("T", bound="BaseModel")


class BaseContext(BaseModel, ABC):
    """
    基础上下文抽象类，继承自 BaseModel 和 ABC。
    """
    @classmethod
    @handle_exception
    def loads(cls: Type[T], val: str) -> Optional[T]:
        """
        将 JSON 字符串加载为对象。
        :param val: JSON 字符串。
        :return: 解析后的对象，若解析失败则返回 None。
        """
        i = json.loads(val)
        return cls(**i)


class CodingContext(BaseContext):
    """
    编码上下文类，继承自 BaseContext，包含文件名和多个文档相关属性。
    """
    filename: str
    design_doc: Optional[Document] = None
    task_doc: Optional[Document] = None
    code_doc: Optional[Document] = None
    code_plan_and_change_doc: Optional[Document] = None