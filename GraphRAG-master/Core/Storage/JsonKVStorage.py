from Core.Common.Utils import load_json, write_json
from Core.Common.Logger import logger
from Core.Storage.BaseKVStorage import (
    BaseKVStorage,
)
from Core.Common.Utils import load_json, write_json
from Core.Common.Logger import logger
from Core.Storage.BaseKVStorage import (
    BaseKVStorage,
)


class JsonKVStorage(BaseKVStorage):
    """
    基于 JSON 文件的键值存储类，继承自 BaseKVStorage。
    该类使用 JSON 文件来持久化键值对数据，提供了数据的加载、持久化、增删改查等操作。
    """
    def __init__(self, namespace, name):
        """
        初始化 JsonKVStorage 类的实例。
        :param namespace: 命名空间，用于指定存储文件的路径，通常是一个包含路径信息的对象。
        :param name: 存储文件的名称，不包含文件扩展名。
        """
        super().__init__()
        self._data = {}
        """存储键值对数据的字典，键为字符串类型，值为字典类型。"""
        self.name: str = "{name}.json".format(name=name)
        """存储文件的完整名称，格式为 '{name}.json'。"""
        self.namespace = namespace
        """命名空间对象，用于获取存储文件的完整路径。"""

    async def all_keys(self) -> list[str]:
        """
        异步获取存储中所有的键。
        :return: 包含所有键的字符串列表。
        """
        return list(self._data.keys())

    @property
    def json_data(self):
        """
        获取存储的 JSON 数据。
        :return: 存储的键值对数据字典。
        """
        return self._data

    @property
    def _file_name(self):
        """
        获取存储数据的 JSON 文件的完整路径。
        :return: JSON 文件的完整路径，字符串类型。
        """
        assert self.namespace is not None
        return self.namespace.get_save_path(self.name)

    async def persist(self):
        """
        异步将存储的数据持久化到 JSON 文件中。
        调用 write_json 函数将 _data 字典写入指定的 JSON 文件，并记录日志。
        """
        write_json(self._data, self._file_name)
        logger.info(f"Write KV {self._file_name} with {len(self._data)} data")

    async def load(self):
        """
        异步从 JSON 文件中加载数据到内存中。
        调用 load_json 函数从指定的 JSON 文件中读取数据，如果文件不存在或读取失败，则将 _data 初始化为空字典，并记录日志。
        """
        self._data = load_json(self._file_name) or {}
        logger.info(f"Load KV {self._file_name} with {len(self._data)} data")

    async def get_by_id(self, id):
        """
        异步根据给定的键获取对应的值。
        :param id: 要查找的键，字符串类型。
        :return: 如果键存在，返回对应的值；否则返回 None。
        """
        return self._data.get(id, None)

    async def get_by_ids(self, ids, fields=None):
        """
        异步根据给定的键列表获取对应的值列表。
        :param ids: 要查找的键列表，字符串类型的列表。
        :param fields: 可选参数，用于指定要返回的字段集合，默认为 None。
        :return: 如果 fields 为 None，返回包含对应值的列表；否则返回包含指定字段值的字典列表。
        """
        if fields is None:
            return [self._data.get(id, None) for id in ids]
        return [
            (
                {k: v for k, v in self._data[id].items() if k in fields}
                if self._data.get(id, None)
                else None
            )
            for id in ids
        ]

    async def filter_keys(self, data: list[str]) -> set[str]:
        """
        异步过滤给定的键列表，返回不存在于存储中的键的集合。
        :param data: 要过滤的键列表，字符串类型的列表。
        :return: 包含不存在的键的集合。
        """
        return set([s for s in data if s not in self._data])

    async def upsert(self, data: dict[str, dict]):
        """
        异步插入或更新存储中的键值对数据。
        使用 update 方法将传入的字典数据合并到 _data 中。
        :param data: 要插入或更新的键值对字典，键为字符串类型，值为字典类型。
        """
        self._data.update(data)

    async def drop(self):
        """
        异步清空存储中的所有数据。
        将 _data 字典重置为空字典。
        """
        self._data = {}

    async def is_empty(self):
        """
        异步检查存储是否为空。
        :return: 如果存储为空，返回 True；否则返回 False。
        """
        return len(self._data) == 0