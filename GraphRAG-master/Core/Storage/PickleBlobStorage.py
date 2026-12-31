import pickle
from dataclasses import dataclass, field
from typing import Optional, Any
from Core.Common.Logger import logger
from Core.Storage.BaseBlobStorage import BaseBlobStorage


@dataclass
class PickleBlobStorage(BaseBlobStorage):
    """
    基于 pickle 序列化的二进制大对象（Blob）存储类，继承自 BaseBlobStorage。
    该类使用 pickle 模块将数据序列化并存储到文件中，支持数据的加载、持久化、获取和设置操作。
    """
    RESOURCE_NAME = "blob_data.pkl"
    """存储数据的文件名称，固定为 'blob_data.pkl'。"""
    _data: Optional[Any] = field(init=False, default=None)
    """存储的二进制大对象数据，初始值为 None。"""

    async def get(self):
        """
        获取存储的二进制大对象数据。
        :return: 存储的数据，如果没有则返回 None。
        """
        return self._data

    async def set(self, blob) -> None:
        """
        设置存储的二进制大对象数据。
        :param blob: 要存储的二进制大对象数据。
        """
        self._data = blob

    async def load(self, force):
        """
        从文件中加载二进制大对象数据。
        :param force: 是否强制重建映射，布尔类型。
        :return: 如果成功加载数据，返回 True；否则返回 False。
        """
        if force:
            logger.info(f"Forcing rebuild the mapping for: {self.namespace.get_load_path(self.RESOURCE_NAME)}.")
            self._data = None
            return False
        if self.namespace:
            data_file_name = self.namespace.get_load_path(self.RESOURCE_NAME)
            if data_file_name:
                try:
                    with open(data_file_name, "rb") as f:
                        self._data = pickle.load(f)
                    logger.info(f"Successfully loaded data file for blob storage {data_file_name}.")
                    return True
                except Exception as e:
                    logger.error(f"Error loading data file for blob storage {data_file_name}: {e}")
                    return False
            else:
                logger.info(f"No data file found for blob storage {data_file_name}. Loading empty storage.")
                self._data = None
                return False
        else:
            self._data = None
            logger.info("Creating new volatile blob storage.")
            return False

    async def persist(self):
        """
        将存储的二进制大对象数据持久化到文件中。
        """
        if self.namespace:
            data_file_name = self.namespace.get_save_path(self.RESOURCE_NAME)
            try:
                with open(data_file_name, "wb") as f:
                    pickle.dump(self._data, f)
                logger.info(
                    f"Saving blob storage '{data_file_name}'."
                )
            except Exception as e:
                logger.error(f"Error saving data file for blob storage {data_file_name}: {e}")