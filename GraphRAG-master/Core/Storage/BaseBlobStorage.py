from dataclasses import dataclass

from Core.Storage.BaseStorage import BaseStorage


@dataclass
class BaseBlobStorage(BaseStorage):
    """
    基础二进制大对象（Blob）存储类，继承自 BaseStorage 类。
    该类作为其他具体 Blob 存储实现类的基类，定义了 Blob 存储的基本接口方法。
    主要用于规范 Blob 存储的获取和设置操作。
    """

    async def get(self):
        """
        异步获取 Blob 数据的抽象方法。
        具体的实现类需要重写该方法来实现从存储中获取 Blob 数据的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :return: 应返回获取到的 Blob 数据，但当前未实现。
        """
        raise NotImplementedError

    async def set(self, blob) -> None:
        """
        异步设置 Blob 数据的抽象方法。
        具体的实现类需要重写该方法来实现将 Blob 数据存储到相应存储介质的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param blob: 要存储的 Blob 数据。
        """
        raise NotImplementedError