#!/usr/bin/env python
# -*- coding: utf-8 -*-

import asyncio
import functools
import traceback
from typing import Any, Callable, Tuple, Type, TypeVar, Union

from Core.Common.Logger import logger

# 定义一个泛型类型变量 ReturnType，用于表示函数的返回类型
ReturnType = TypeVar("ReturnType")

class InvalidStorageError(Exception):
    """
    当存储操作出现错误时抛出的异常。

    属性:
        message (str): 异常的描述信息，默认为 "Invalid storage operation"
    """

    def __init__(self, message: str = "Invalid storage operation"):
        # 初始化异常信息
        self.message = message
        # 调用父类 Exception 的构造函数，传入异常信息
        super().__init__(self.message)

def handle_exception(
    _func: Callable[..., ReturnType] = None,
    *,
    exception_type: Union[Type[Exception], Tuple[Type[Exception], ...]] = Exception,
    exception_msg: str = "",
    default_return: Any = None,
) -> Callable[..., ReturnType]:
    """
    处理函数执行过程中的异常，并在出现异常时返回默认值。

    参数:
        _func (Callable[..., ReturnType]): 被装饰的函数，默认为 None
        exception_type (Union[Type[Exception], Tuple[Type[Exception], ...]]): 要捕获的异常类型，默认为 Exception
        exception_msg (str): 异常发生时记录日志的额外信息，默认为空字符串
        default_return (Any): 异常发生时返回的默认值，默认为 None

    返回:
        Callable[..., ReturnType]: 装饰后的函数
    """

    def decorator(func: Callable[..., ReturnType]) -> Callable[..., ReturnType]:
        """
        装饰器内部函数，用于创建包装函数。

        参数:
            func (Callable[..., ReturnType]): 被装饰的函数

        返回:
            Callable[..., ReturnType]: 包装后的函数
        """

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> ReturnType:
            """
            异步包装函数，用于处理异步函数的异常。

            参数:
                *args (Any): 位置参数
                **kwargs (Any): 关键字参数

            返回:
                ReturnType: 函数的返回值，如果出现异常则返回默认值
            """
            try:
                # 尝试调用被装饰的异步函数
                return await func(*args, **kwargs)
            except exception_type as e:
                # 记录异常信息，包括异常类型、额外信息、函数名、参数和堆栈信息
                logger.opt(depth=1).error(
                    f"{e}: {exception_msg}, "
                    f"\nCalling {func.__name__} with args: {args}, kwargs: {kwargs} "
                    f"\nStack: {traceback.format_exc()}"
                )
                # 返回默认值
                return default_return

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> ReturnType:
            """
            同步包装函数，用于处理同步函数的异常。

            参数:
                *args (Any): 位置参数
                **kwargs (Any): 关键字参数

            返回:
                ReturnType: 函数的返回值，如果出现异常则返回默认值
            """
            try:
                # 尝试调用被装饰的同步函数
                return func(*args, **kwargs)
            except exception_type as e:
                # 记录异常信息，包括函数名、参数、异常类型和堆栈信息
                logger.opt(depth=1).error(
                    f"Calling {func.__name__} with args: {args}, kwargs: {kwargs} failed: {e}, "
                    f"stack: {traceback.format_exc()}"
                )
                # 返回默认值
                return default_return

        # 判断被装饰的函数是否为异步函数
        if asyncio.iscoroutinefunction(func):
            # 如果是异步函数，返回异步包装函数
            return async_wrapper
        else:
            # 如果是同步函数，返回同步包装函数
            return sync_wrapper

    # 如果 _func 为 None，说明使用了带参数的装饰器语法，返回 decorator 函数
    if _func is None:
        return decorator
    else:
        # 如果 _func 不为 None，说明使用了不带参数的装饰器语法，直接调用 decorator 函数并返回结果
        return decorator(_func)