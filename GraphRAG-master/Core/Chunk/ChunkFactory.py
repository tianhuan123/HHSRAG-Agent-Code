from collections import defaultdict
from typing import Any


# 定义一个 ChunkingFactory 类，用于管理和注册分块方法
class ChunkingFactory:
    # 定义一个默认字典，用于存储分块方法，键为方法名，值为对应的方法函数或类
    chunk_methods: dict = defaultdict(Any)

    # 注册分块方法的函数
    def register_chunking_method(
            self,
            method_name: str,
            method_func=None  # 可以是任何类或函数
    ):
        # 检查该方法名是否已经存在于已注册的分块方法中
        if self.has_chunk_method(method_name):
            # 如果存在则直接返回，不进行重复注册
            return

        # 如果方法名不存在，则将该方法名和对应的方法函数添加到 chunk_methods 字典中
        self.chunk_methods[method_name] = method_func

    # 检查指定的键（方法名）是否存在于已注册的分块方法中的函数
    def has_chunk_method(self, key: str) -> Any:
        # 返回一个布尔值，表示该键是否在 chunk_methods 字典中
        return key in self.chunk_methods

    # 根据键（方法名）获取对应的分块方法的函数
    def get_method(self, key) -> Any:
        # 从 chunk_methods 字典中获取该键对应的方法，如果不存在则返回 None
        return self.chunk_methods.get(key)


# 创建一个 ChunkingFactory 类的实例，作为分块方法的注册表
CHUNKING_REGISTRY = ChunkingFactory()

# 定义一个装饰器，用于注册新的分块方法
def register_chunking_method(method_name):
    """ 注册一个新的分块方法

    这是一个装饰器，可用于注册新的分块方法。
    该方法将存储在 self.methods 字典中。

    参数
    ----------
    method_name: str
        分块方法的名称。
    """

    def decorator(func):
        """ 注册一个新的分块方法 """
        # 调用 CHUNKING_REGISTRY 实例的 register_chunking_method 方法，将方法名和对应的函数进行注册
        CHUNKING_REGISTRY.register_chunking_method(method_name, func)
        return func

    return decorator

# 根据方法名创建分块方法的函数
def create_chunk_method(method_name):
    # 从 CHUNKING_REGISTRY 实例中获取指定方法名对应的分块方法
    chunking_method = CHUNKING_REGISTRY.get_method(method_name)
    # 返回获取到的分块方法
    return chunking_method