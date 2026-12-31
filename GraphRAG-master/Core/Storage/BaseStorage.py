from dataclasses import dataclass, field
from typing import (
    Any,
    Optional

)
from Core.Storage.NameSpace import Namespace


@dataclass
class BaseStorage:
    """
    基础存储类，用于定义存储相关的基本属性。
    该类作为其他具体存储类的基类，提供了配置和命名空间等通用属性。
    """
    config: Optional[Any] = field(default=None)
    """
    存储的配置信息，类型为 Any 表示可以是任意类型，
    用于存储与存储相关的配置参数，例如连接字符串、认证信息等。
    默认为 None，表示在实例化时如果不提供配置信息，该属性将为 None。
    """
    namespace: Optional[Namespace] = field(default=None)
    """
    存储的命名空间，类型为 Namespace 或 None，
    用于对存储的数据进行逻辑分组和管理，不同的命名空间可以隔离数据。
    默认为 None，表示在实例化时如果不提供命名空间信息，该属性将为 None。
    """