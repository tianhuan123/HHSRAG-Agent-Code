"""Base Factory.

这个模块定义了基础工厂类，用于根据不同的键获取对象。
"""

from typing import Any, Callable


# 通用工厂类，设计用于根据任意键获取对象
class GenericFactory:
    """Designed to get objects based on any keys.
    设计用于根据任意键获取对象。
    """

    def __init__(self, creators: dict[Any, Callable] = None):
        """Creators is a dictionary.

        Keys are identifiers, and the values are the associated creator function, which create objects.
        creators 是一个字典，键是标识符，值是与之关联的创建对象的函数。
        """
        # 如果未传入 creators 字典，则初始化为空字典
        self._creators = creators or {}

    def get_instances(self, keys: list[Any], **kwargs) -> list[Any]:
        """Get instances by keys.

        根据给定的键列表获取对象实例列表。

        :param keys: 键的列表
        :param kwargs: 传递给创建函数的其他关键字参数
        :return: 对象实例的列表
        """
        # 对每个键调用 get_instance 方法获取对象实例，并返回实例列表
        return [self.get_instance(key, **kwargs) for key in keys]

    def get_instance(self, key: Any, **kwargs) -> Any:
        """Get instance by key.

        Raise Exception if key not found.

        根据键获取对象实例，如果键未找到则抛出异常。

        :param key: 用于获取对象实例的键
        :param kwargs: 传递给创建函数的其他关键字参数
        :return: 对象实例
        """
        # 根据键从 _creators 字典中获取对应的创建函数
        creator = self._creators.get(key)
        if creator:
            # 如果找到创建函数，则调用它并传入关键字参数，返回创建的对象实例
            return creator(**kwargs)

        # 如果未找到创建函数，则调用 _raise_for_key 方法抛出异常
        self._raise_for_key(key)

    def _raise_for_key(self, key: Any):
        # 抛出 ValueError 异常，提示指定的键未注册
        raise ValueError(f"Creator not registered for key: {key}")


# 基于配置的工厂类，继承自 GenericFactory，设计用于根据对象类型获取对象
class ConfigBasedFactory(GenericFactory):
    """Designed to get objects based on object type.
    设计用于根据对象类型获取对象。
    """

    def get_instance(self, key: Any, **kwargs) -> Any:
        """Get instance by the type of key.

        Key is config, such as a pydantic model, call func by the type of key, and the key will be passed to func.
        Raise Exception if key not found.

        根据键的类型获取对象实例。键是一个配置对象（如 pydantic 模型），根据键的类型调用对应的函数，并将键作为参数传递给该函数。如果未找到对应的函数则抛出异常。

        :param key: 用于获取对象实例的键（配置对象）
        :param kwargs: 传递给创建函数的其他关键字参数
        :return: 对象实例
        """
        # 根据键的类型从 _creators 字典中获取对应的创建函数
        creator = self._creators.get(type(key))
        if creator:
            # 如果找到创建函数，则调用它并传入键和其他关键字参数，返回创建的对象实例
            return creator(key, **kwargs)

        # 如果未找到创建函数，则调用 _raise_for_key 方法抛出异常
        self._raise_for_key(key)

    def _raise_for_key(self, key: Any):
        # 抛出 ValueError 异常，提示未知的配置类型和配置对象
        raise ValueError(f"Unknown config: `{type(key)}`, {key}")

    @staticmethod
    def _val_from_config_or_kwargs(key: str, config: object = None, **kwargs) -> Any:
        """It prioritizes the configuration object's value unless it is None, in which case it looks into kwargs.

        Return None if not found.

        优先从配置对象中获取指定键的值，如果配置对象为 None 或者该键在配置对象中对应的值为 None，则从关键字参数 kwargs 中获取。如果都未找到则返回 None。

        :param key: 要获取值的键
        :param config: 配置对象
        :param kwargs: 关键字参数
        :return: 获取到的值，如果未找到则返回 None
        """
        if config is not None and hasattr(config, key):
            val = getattr(config, key)
            if val is not None:
                return val

        if key in kwargs:
            return kwargs[key]

        return None