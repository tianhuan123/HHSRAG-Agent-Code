import pickle
from dataclasses import dataclass, field
from typing import Dict,  List, Optional, Union
from Core.Common.Utils import split_string_by_multi_markers 
from Core.Common.Constants import GRAPH_FIELD_SEP
import numpy as np
import os
import numpy.typing as npt
from Core.Common.Logger import logger
from Core.Storage.BaseKVStorage import BaseKVStorage
from Core.Schema.ChunkSchema import TextChunk


@dataclass
class ChunkKVStorage(BaseKVStorage):
    """
    用于存储文本块（TextChunk）的键值存储类，继承自 BaseKVStorage。
    主要用于管理和操作文本块数据，提供了数据的插入、更新、删除、加载和持久化等功能。
    """
    data_name = "chunk_data_idx.pkl"
    """存储数据索引的 pickle 文件名称，字符串类型。"""
    chunk_name = "chunk_data_key.pkl"
    """存储数据键的 pickle 文件名称，字符串类型。"""
    _data: Dict[int, TextChunk] = field(init=False, default_factory=dict)
    """存储文本块数据的字典，键为整数类型的索引，值为 TextChunk 实例。"""
    _chunk: Dict[str, TextChunk] = field(init=False, default_factory=dict)
    """存储文本块数据的字典，键为字符串类型的块 ID，值为 TextChunk 实例。"""
    _key_to_index: Dict[str, int] = field(init=False, default_factory=dict)
    """存储块 ID 到索引的映射字典，键为字符串类型的块 ID，值为整数类型的索引。"""
    _np_keys: Optional[npt.NDArray[np.object_]] = field(init=False, default=None)
    """存储键的 numpy 数组，可选类型，默认为 None。"""

    async def size(self) -> int:
        """
        获取存储中数据的数量。
        :return: 存储中数据的数量，整数类型。
        """
        return len(self._data)

    async def get_by_key(self, key: str) -> TextChunk:
        """
        根据给定的键获取对应的文本块。
        :param key: 要获取文本块的键，字符串类型。
        :return: 如果键存在，返回对应的 TextChunk 实例；否则返回 None。
        """
        return self._data.get(self._key_to_index.get(key, None), None)

    async def get_data_by_index(self, index) -> TextChunk:
        """
        根据给定的索引获取对应的文本块。
        :param index: 要获取文本块的索引，整数类型。
        :return: 如果索引存在，返回对应的 TextChunk 实例；否则返回 None。
        """
        return self._data.get(index, None)

    async def get_index_by_merge_key(self, merge_chunk_id: str) -> list[int]:
        """
        根据合并的块 ID 获取对应的索引列表。
        :param merge_chunk_id: 合并的块 ID，字符串类型，使用特定分隔符拼接。
        :return: 对应的索引列表，列表中的元素为整数类型。
        """
        key_list = split_string_by_multi_markers(merge_chunk_id, [GRAPH_FIELD_SEP])
        index_list = [self._key_to_index.get(chunk_id, None) for chunk_id in key_list]
        return index_list

    async def get_index_by_key(self, key: str) -> int:
        """
        根据给定的键获取对应的索引。
        :param key: 要获取索引的键，字符串类型。
        :return: 如果键存在，返回对应的索引；否则返回 None。
        """
        return self._key_to_index.get(key, None)

    async def upsert_batch(self, keys, values) -> None:
        """
        批量插入或更新文本块数据。
        :param keys: 文本块的键列表，字符串类型的列表。
        :param values: 文本块的实例列表，TextChunk 类型的列表。
        """
        for key, value in zip(keys, values):
            await self.upsert(key,value)

    async def upsert(self, key, value) -> None:
        """
        插入或更新单个文本块数据。
        :param key: 文本块的键，字符串类型。
        :param value: 文本块的实例，TextChunk 类型。
        """
        index=self._key_to_index.get(key)
        if index is None:
            index=max(self._data,default=-1)+1
            self._key_to_index[key]=index
        value.index=index
        self._chunk[key]=value
        self._data[index]=value
        self._np_keys=None

    async def delete_by_key(self, key) -> None:
        """
        根据给定的键删除对应的文本块数据。
        :param key: 要删除的文本块的键，字符串类型。
        """
        self._chunk.pop(key,None)
        self._np_keys=None
        index = self._key_to_index.pop(key, None)
        if index is not None:
            self._data.pop(index, None)
        else:
            logger.warning(f"Key '{key}' not found in indexed key-value storage.")

    async def chunk_datas(self):
        """
        获取所有的文本块数据项。
        :return: 包含所有文本块数据项的列表，每个元素为一个元组（键，值）。
        """
        inserting_chunks = {key: value for key, value in self._chunk.items() if key in self._chunk}
        return list(inserting_chunks.items())

    @property
    def dat_idx_pkl_file(self):
        """
        获取存储数据索引的 pickle 文件的路径。
        :return: 文件路径，字符串类型。
        """
        return self.namespace.get_save_path(self.data_name)

    @property
    def dat_key_pkl_file(self):
        """
        获取存储数据键的 pickle 文件的路径。
        :return: 文件路径，字符串类型。
        """
        return self.namespace.get_save_path(self.chunk_name)

    async def load_chunk(self):
        """
        从 pickle 文件加载文本块数据。
        :return: 如果成功加载，返回 True；否则返回 False。
        """
        # 尝试从指定的 pkl 文件加载图
        logger.info(f"Attempting to load the chunk data from: {self.dat_idx_pkl_file} and {self.dat_key_pkl_file}" )
        if os.path.exists(self.dat_idx_pkl_file) and os.path.exists(self.dat_key_pkl_file):
            try:
                with open(self.dat_idx_pkl_file, "rb") as file:
                    self._data = pickle.load(file)
                with open(self.dat_key_pkl_file, "rb") as file:
                    self._chunk = pickle.load(file)
                self._key_to_index = {key: value.index for key, value in self._chunk.items()}
                logger.info(
                    f"Successfully loaded chunk data (idx and key) from: {self.dat_idx_pkl_file}")
                return True
            except Exception as e:
                logger.error(
                    f"Failed to load chunk data from: {self.dat_idx_pkl_file} and {self.dat_key_pkl_file} with {e}! Need to re-chunk the documents.")
                return False
        else:
            # Pkl 文件不存在；需要从头构建树
            logger.info("Pkl file does not exist! Need to chunk the documents from scratch.")
            return False

    async def _persist(self):
        """
        持久化文本块数据到 pickle 文件（内部方法）。
        """
        logger.info(f"Writing data into {self.dat_idx_pkl_file} and {self.dat_key_pkl_file}")
        self.write_chunk_data(self._data, self.dat_idx_pkl_file)
        self.write_chunk_data(self._chunk, self.dat_key_pkl_file)

    @staticmethod
    def write_chunk_data(data, pkl_file):
        """
        将数据写入 pickle 文件的静态方法。
        :param data: 要写入的数据，字典类型。
        :param pkl_file: 要写入的 pickle 文件路径，字符串类型。
        """
        with open(pkl_file, "wb") as file:
            pickle.dump(data, file)

    async def persist(self):
        """
        持久化文本块数据到 pickle 文件。
        """
        # 尝试将图保存到指定的 pkl 文件
        await self._persist()

    async def get_chunks(self):
        """
        获取所有的文本块数据项。
        :return: 包含所有文本块数据项的列表，每个元素为一个元组（键，值）。
        """
        return list(self._chunk.items())

    async def size(self):
        """
        获取存储中数据的数量（重复定义，可能是为了检查 _data 和 _chunk 长度是否一致）。
        :return: 存储中数据的数量，整数类型。
        """
        print(len(self._data))
        print(len(self._chunk))
        assert len(self._data) == len(self._chunk)
        return len(self._data)