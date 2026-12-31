# Registry instance
from typing import Any
from collections import defaultdict


class RetrieverFactory:
    retriever_methods: dict = defaultdict(dict)

    def register_retriever_method(
            self,
            type: str,
            method_name: str,
            method_func=None  # can be any classes or functions
    ):
        """
        注册一个检索器方法。
        如果指定类型和名称的检索器方法已经存在，则不进行注册。
        :param type: 检索器的类型，例如 'entity'、'relationship' 等。
        :param method_name: 检索器方法的名称。
        :param method_func: 实际的检索器方法，可以是类或函数，默认为 None。
        """
        if self.has_retriever_method(type, method_name):
            return

        self.retriever_methods[type][method_name] = method_func

    def has_retriever_method(self, type: str, key: str) -> Any:
        """
        检查是否存在指定类型和名称的检索器方法。
        :param type: 检索器的类型。
        :param key: 检索器方法的名称。
        :return: 如果存在，返回 True；否则返回 False。
        """
        return (type in self.retriever_methods) and (key in self.retriever_methods[type])

    def get_method(self, type, key) -> Any:
        """
        获取指定类型和名称的检索器方法。
        :param type: 检索器的类型。
        :param key: 检索器方法的名称。
        :return: 如果存在，返回对应的检索器方法；否则返回 None。
        """
        return self.retriever_methods.get(type).get(key)


RETRIEVER_REGISTRY = RetrieverFactory()


def register_retriever_method(type, method_name):
    """
    注册一个新的检索器方法的装饰器。
    该装饰器可以将一个函数或类注册为特定类型和名称的检索器方法。
    注册后的方法会存储在 RETRIEVER_REGISTRY 中。

    参数
    ----------
    type: str
        检索器的类型。
    method_name: str
        检索器方法的名称。
    """

    def decorator(func):
        """ 注册一个新的检索器方法 """
        RETRIEVER_REGISTRY.register_retriever_method(type, method_name, func)
        return func

    return decorator


def get_retriever_operator(type, method_name):
    """
    获取指定类型和名称的检索器操作符（即检索器方法）。
    :param type: 检索器的类型。
    :param method_name: 检索器方法的名称。
    :return: 如果存在，返回对应的检索器方法；否则返回 None。
    """
    retriever_operator = RETRIEVER_REGISTRY.get_method(type, method_name)
    return retriever_operator