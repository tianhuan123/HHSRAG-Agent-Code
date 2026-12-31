from typing import TypedDict, Union, Literal, Generic, TypeVar
from dataclasses import dataclass, field

from Core.Storage.BaseStorage import BaseStorage

T = TypeVar("T")


class BaseKVStorage(Generic[T], BaseStorage):
    """
    基础键值存储类，继承自 BaseStorage 类，并使用泛型 T 来表示值的类型。
    该类作为其他具体键值存储实现类的基类，定义了键值存储操作的一系列抽象方法，
    用于规范对键值对的各种操作，如获取键、根据 ID 获取值、批量获取值、过滤键、插入或更新值以及删除数据等。
    """

    async def all_keys(self) -> list[str]:
        """
        异步获取存储中的所有键。
        具体的实现类需要重写该方法来实现获取所有键的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :return: 应返回包含所有键的字符串列表，但当前未实现。
        """
        raise NotImplementedError

    async def get_by_id(self, id: str) -> Union[T, None]:
        """
        异步根据给定的 ID 获取对应的值。
        具体的实现类需要重写该方法来实现根据 ID 获取值的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param id: 要获取值的键，字符串类型。
        :return: 如果键存在，返回对应类型 T 的值；否则返回 None，但当前未实现。
        """
        raise NotImplementedError

    async def get_by_ids(
            self, ids: list[str], fields: Union[set[str], None] = None
    ) -> list[Union[T, None]]:
        """
        异步根据给定的 ID 列表获取对应的值列表。
        具体的实现类需要重写该方法来实现批量根据 ID 获取值的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param ids: 要获取值的键列表，字符串类型的列表。
        :param fields: 可选参数，用于指定要获取的字段集合，集合中的元素为字符串类型，默认为 None。
        :return: 包含对应值的列表，每个元素可能是类型 T 的值或 None，但当前未实现。
        """
        raise NotImplementedError

    async def filter_keys(self, data: list[str]) -> set[str]:
        """
        异步过滤给定的键列表，返回不存在于存储中的键的集合。
        具体的实现类需要重写该方法来实现过滤键的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param data: 要过滤的键列表，字符串类型的列表。
        :return: 包含不存在的键的集合，但当前未实现。
        """
        raise NotImplementedError

    async def upsert(self, data: dict[str, T]):
        """
        异步插入或更新给定的键值对数据。
        具体的实现类需要重写该方法来实现插入或更新键值对的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param data: 包含键值对的字典，键为字符串类型，值为类型 T。
        """
        raise NotImplementedError

    async def drop(self):
        """
        异步删除存储中的所有数据。
        具体的实现类需要重写该方法来实现删除数据的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        """
        raise NotImplementedError