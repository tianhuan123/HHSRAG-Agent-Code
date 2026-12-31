"""Base Factory."""

from typing import Any, Callable


class GenericFactory:
    """Designed to get objects based on any keys.
    设计用于根据任意键获取对象的通用工厂类。
    """

    def __init__(self, creators: dict[Any, Callable] = None):
        """Creators is a dictionary.
        构造函数，初始化工厂类。

        Keys are identifiers, and the values are the associated creator function, which create objects.
        键是标识符，值是与之关联的创建对象的函数。
        """
        self._creators = creators or {}

    def get_instances(self, keys: list[Any], **kwargs) -> list[Any]:
        """Get instances by keys.
        根据键的列表获取对象实例的列表。

        :param keys: 包含键的列表，每个键用于获取一个对象实例
        :param kwargs: 传递给创建函数的关键字参数
        :return: 对象实例的列表
        """
        return [self.get_instance(key, **kwargs) for key in keys]

    def get_instance(self, key: Any, **kwargs) -> Any:
        """Get instance by key.
        根据单个键获取对象实例。

        Raise Exception if key not found.
        如果找不到对应的键，则抛出异常。

        :param key: 用于获取对象实例的键
        :param kwargs: 传递给创建函数的关键字参数
        :return: 对象实例
        """
        creator = self._creators.get(key)
        if creator:
            return creator(**kwargs)

        self._raise_for_key(key)

    def _raise_for_key(self, key: Any):
        """
        当找不到指定键时抛出异常的内部方法。

        :param key: 找不到的键
        """
        raise ValueError(f"Creator not registered for key: {key}")


class ConfigBasedFactory(GenericFactory):
    """Designed to get objects based on object type.
    设计用于根据对象类型获取对象的工厂类，继承自 GenericFactory。
    """

    def get_instance(self, key: Any, **kwargs) -> Any:
        """Get instance by the type of key.
        根据键的类型获取对象实例。

        Key is config, such as a pydantic model, call func by the type of key, and the key will be passed to func.
        键是配置对象（例如 pydantic 模型），根据键的类型调用相应的函数，并将键传递给该函数。

        Raise Exception if key not found.
        如果找不到对应的键类型，则抛出异常。

        :param key: 用于获取对象实例的配置对象
        :param kwargs: 传递给创建函数的关键字参数
        :return: 对象实例
        """
        creator = self._creators.get(type(key))
        if creator:
            return creator(key, **kwargs)

        self._raise_for_key(key)

    def _raise_for_key(self, key: Any):
        """
        当找不到指定键类型时抛出异常的内部方法。

        :param key: 找不到的键（配置对象）
        """
        raise ValueError(f"Unknown config: `{type(key)}`, {key}")

    @staticmethod
    def _val_from_config_or_kwargs(key: str, config: object = None, **kwargs) -> Any:
        """It prioritizes the configuration object's value unless it is None, in which case it looks into kwargs.
        从配置对象或关键字参数中获取值的静态方法。
        优先从配置对象中获取值，如果配置对象中该值为 None，则从关键字参数中获取。

        Return None if not found.
        如果都找不到，则返回 None。

        :param key: 要获取值的键名
        :param config: 配置对象
        :param kwargs: 关键字参数
        :return: 获取到的值，如果未找到则为 None
        """
        if config is not None and hasattr(config, key):
            val = getattr(config, key)
            if val is not None:
                return val

        if key in kwargs:
            return kwargs[key]

        return None