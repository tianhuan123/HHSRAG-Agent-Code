#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Desc   : pure async http_client

from typing import Any, Mapping, Optional, Union

import aiohttp
from aiohttp.client import DEFAULT_TIMEOUT

async def apost(
    url: str,
    # 请求的参数，类型为键值对的映射，默认为 None
    params: Optional[Mapping[str, str]] = None,
    # 要发送的 JSON 数据，类型为任意类型，默认为 None
    json: Any = None,
    # 要发送的数据，类型为任意类型，默认为 None
    data: Any = None,
    # 请求头，类型为字典，默认为 None
    headers: Optional[dict] = None,
    # 是否将响应解析为 JSON 格式，布尔类型，默认为 False
    as_json: bool = False,
    # 响应数据的编码格式，字符串类型，默认为 "utf-8"
    encoding: str = "utf-8",
    # 请求的超时时间，整数类型，默认为 aiohttp 默认的超时时间
    timeout: int = DEFAULT_TIMEOUT.total,
) -> Union[str, dict]:
    """
    异步发送 HTTP POST 请求。

    :param url: 请求的 URL
    :param params: 请求的参数
    :param json: 要发送的 JSON 数据
    :param data: 要发送的数据
    :param headers: 请求头
    :param as_json: 是否将响应解析为 JSON 格式
    :param encoding: 响应数据的编码格式
    :param timeout: 请求的超时时间
    :return: 响应数据，若 as_json 为 True 则返回字典，否则返回字符串
    """
    # 创建一个异步的 HTTP 客户端会话
    async with aiohttp.ClientSession() as session:
        # 异步发送 POST 请求
        async with session.post(url=url, params=params, json=json, data=data, headers=headers, timeout=timeout) as resp:
            if as_json:
                # 如果 as_json 为 True，将响应解析为 JSON 格式
                data = await resp.json()
            else:
                # 读取响应内容
                data = await resp.read()
                # 对响应内容进行解码
                data = data.decode(encoding)
    return data

async def apost_stream(
    url: str,
    # 请求的参数，类型为键值对的映射，默认为 None
    params: Optional[Mapping[str, str]] = None,
    # 要发送的 JSON 数据，类型为任意类型，默认为 None
    json: Any = None,
    # 要发送的数据，类型为任意类型，默认为 None
    data: Any = None,
    # 请求头，类型为字典，默认为 None
    headers: Optional[dict] = None,
    # 响应数据的编码格式，字符串类型，默认为 "utf-8"
    encoding: str = "utf-8",
    # 请求的超时时间，整数类型，默认为 aiohttp 默认的超时时间
    timeout: int = DEFAULT_TIMEOUT.total,
) -> Any:
    """
    异步发送 HTTP POST 请求，并以流的方式返回响应数据。

    usage:
        result = astream(url="xx")
        async for line in result:
            deal_with(line)

    :param url: 请求的 URL
    :param params: 请求的参数
    :param json: 要发送的 JSON 数据
    :param data: 要发送的数据
    :param headers: 请求头
    :param encoding: 响应数据的编码格式
    :param timeout: 请求的超时时间
    :return: 以生成器的方式返回响应数据的每一行
    """
    # 创建一个异步的 HTTP 客户端会话
    async with aiohttp.ClientSession() as session:
        # 异步发送 POST 请求
        async with session.post(url=url, params=params, json=json, data=data, headers=headers, timeout=timeout) as resp:
            # 异步迭代响应内容的每一行
            async for line in resp.content:
                # 对每一行进行解码并生成
                yield line.decode(encoding)