from typing import Optional, Dict

from Core.Common.Logger import logger
from Core.Community.BaseCommunity import BaseCommunity


# 定义一个社区注册表类，用于管理社区对象的注册和获取
class CommunityRegistry:
    def __init__(self):
        # 初始化一个空字典，用于存储注册的社区对象，键为社区名称，值为社区对象
        self.communities = {}

    def register_community(
            self,
            name: str,
            community_object=None,
            verbose: bool = False,
    ):
        # 检查指定名称的社区是否已经注册
        if self.has_community(name):
            return

        # 如果未注册，将社区对象存入字典
        self.communities[name] = community_object

        # 如果 verbose 为 True，记录日志表明该社区类型已注册
        if verbose:
            logger.info(f"Community type {name} registered")

    def has_community(self, name: str) -> bool:
        # 检查指定名称的社区是否存在于注册表中
        return name in self.communities

    def get_community(self, name: str) -> BaseCommunity:
        # 检查指定名称的社区是否已注册
        if not self.has_community(name):
            # 若未注册，抛出 ValueError 异常
            raise ValueError(f"Community type {name} not registered")

        # 若已注册，返回该社区对象
        return self.communities[name]


# 创建一个社区注册表的实例，用于全局使用
COM_REGISTRY = CommunityRegistry()


# 定义一个装饰器函数，用于将社区类注册到注册表中
def register_community(name):
    """register a community to registry"""

    def decorator(cls):
        # 调用注册表实例的 register_community 方法，将社区类注册到注册表中
        COM_REGISTRY.register_community(
            name=name,
            community_object=cls,
        )
        # 返回原始的类，以便类可以正常使用
        return cls

    return decorator


# 定义一个函数，用于从注册表中获取社区实例
def get_community(name: str,  **kwargs: Optional[Dict]) -> BaseCommunity:
    """
    Get a community instance from the registry.

    Args:
        name (str): The name of the community. 社区的名称

    Returns:
        BaseCommunity: The community instance. 社区实例
    """
    # 从注册表中获取指定名称的社区类
    community_class = COM_REGISTRY.get_community(name)
    # 使用传入的关键字参数实例化社区类，并返回该实例
    return community_class(**kwargs)