"""
Please refer to the camel agent, which is used to align the prompt for MedicalRAG.
请参考camel代理，它用于对齐MedicalRAG的提示信息。
"""
from typing import Any, Callable, Dict, Optional, Set, TypeVar, Union
import inspect
import re

# 定义类型变量T，用于泛型类型注解
T = TypeVar('T')

def return_prompt_wrapper(
    cls: Any,
    func: Callable,
) -> Callable[..., Union[Any, tuple]]:
    r"""Wrapper that converts the return value of a function to an input
    class instance if it's a string.
    如果函数的返回值是字符串，则将其转换为输入类的实例的包装器。

    Args:
        cls (Any): The class to convert to.
            要转换为的类。
        func (Callable): The function to decorate.
            要装饰的函数。

    Returns:
        Callable[..., Union[Any, str]]: Decorated function that
            returns the decorated class instance if the return value is a
            string.
            装饰后的函数，如果返回值是字符串，则返回装饰后的类实例。
    """

    def wrapper(*args: Any, **kwargs: Any) -> Union[Any, str]:
        r"""Wrapper function that performs the conversion to :obj:`TextPrompt`
            instance.
            执行转换为TextPrompt实例的包装函数。

        Args:
            *args (Any): Variable length argument list.
                可变长度参数列表。
            **kwargs (Any): Arbitrary keyword arguments.
                任意关键字参数。

        Returns:
            Union[Any, str]: The converted return value.
                转换后的返回值。
        """
        result = func(*args, **kwargs)
        if isinstance(result, str) and not isinstance(result, cls):
            return cls(result)
        elif isinstance(result, tuple):
            new_result = tuple(
                cls(item)
                if isinstance(item, str) and not isinstance(item, cls)
                else item
                for item in result
            )
            return new_result
        return result

    # 保留原始函数的属性
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__

    return wrapper

def wrap_prompt_functions(cls: T) -> T:
    r"""Decorator that wraps functions of a class inherited from :obj:`str`
    with the :obj:`return_text_prompt` decorator.
    用return_text_prompt装饰器包装从str继承的类的函数的装饰器。

    Args:
        cls (type): The class to decorate.
            要装饰的类。

    Returns:
        type: Decorated class with wrapped functions.
            带有包装函数的装饰类。
    """
    excluded_attrs = {'__init__', '__new__', '__str__', '__repr__'}
    for attr_name in dir(cls):
        attr_value = getattr(cls, attr_name)
        if callable(attr_value) and attr_name not in excluded_attrs:
            if inspect.isroutine(attr_value):
                setattr(cls, attr_name, return_prompt_wrapper(cls, attr_value))
    return cls


def get_prompt_template_key_words(template: str) -> Set[str]:
    r"""Given a string template containing curly braces {}, return a set of
    the words inside the braces.
    给定一个包含花括号{}的字符串模板，返回花括号内的单词集合。

    Args:
        template (str): A string containing curly braces.
            包含花括号的字符串。

    Returns:
        List[str]: A list of the words inside the curly braces.
            花括号内的单词列表。

    Example:
        >>> get_prompt_template_key_words('Hi, {name}! How are you {status}?')
        {'name','status'}
    """
    return set(re.findall(r'{([^}]*)}', template))


@wrap_prompt_functions
class TextPrompt(str):
    r"""A class that represents a text prompt. The :obj:`TextPrompt` class
    extends the built-in :obj:`str` class to provide a property for retrieving
    the set of keywords in the prompt.
    表示文本提示的类。TextPrompt类扩展了内置的str类，以提供一个属性来检索提示中的关键字集合。

    Attributes:
        key_words (set): A set of strings representing the keywords in the
            prompt.
            表示提示中关键字的字符串集合。
    """

    @property
    def key_words(self) -> Set[str]:
        r"""Returns a set of strings representing the keywords in the prompt."""
        return get_prompt_template_key_words(self)

    def format(self, *args: Any, **kwargs: Any) -> 'TextPrompt':
        r"""Overrides the built-in :obj:`str.format` method to allow for
        default values in the format string. This is used to allow formatting
        the partial string.
        重写内置的str.format方法，以允许在格式字符串中使用默认值。这用于允许格式化部分字符串。

        Args:
            *args (Any): Variable length argument list.
                可变长度参数列表。
            **kwargs (Any): Arbitrary keyword arguments.
                任意关键字参数。

        Returns:
            TextPrompt: A new :obj:`TextPrompt` object with the format string
                replaced with the formatted string.
                一个新的TextPrompt对象，其中格式字符串被替换为格式化后的字符串。
        """
        default_kwargs = {key: '{' + f'{key}' + '}' for key in self.key_words}
        default_kwargs.update(kwargs)
        return TextPrompt(super().format(*args, **default_kwargs))