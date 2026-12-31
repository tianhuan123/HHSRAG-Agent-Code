#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2024/11/06 17:01
@Author  : 🛞
@File    : memory.py
"""
from collections import defaultdict
from typing import DefaultDict, Iterable, Set

from pydantic import BaseModel, Field, SerializeAsAny

from Core.Common.Constants import IGNORED_MESSAGE_ID
from Core.Schema.Message import Message
from Core.Common.Utils import any_to_str, any_to_str_set


# 定义一个名为 Memory 的类，它继承自 Pydantic 的 BaseModel，用于表示最基本的记忆（超级记忆）
class Memory(BaseModel):
    """The most basic memory: super-memory"""

    # 存储消息的列表，列表中的元素类型为 SerializeAsAny[Message]，即可以序列化的 Message 类型
    storage: list[SerializeAsAny[Message]] = []
    # 一个布尔值，用于表示是否忽略消息的 ID，默认为 False
    ignore_id: bool = False

    def add(self, message: Message):
        """Add a new message to storage, while updating the index"""
        # 如果设置了忽略 ID，则将消息的 ID 设置为 IGNORED_MESSAGE_ID
        if self.ignore_id:
            message.id = IGNORED_MESSAGE_ID
        # 如果消息已经在存储列表中，则直接返回，不进行添加操作
        if message in self.storage:
            return
        # 将消息添加到存储列表中
        self.storage.append(message)

    def add_batch(self, messages: Iterable[Message]):
        # 批量添加消息，遍历传入的可迭代消息列表
        for message in messages:
            # 调用 add 方法添加单个消息
            self.add(message)

    def get_by_content(self, content: str) -> list[Message]:
        """Return all messages containing a specified content"""
        # 从存储列表中筛选出内容包含指定字符串的所有消息，并返回这些消息的列表
        return [message for message in self.storage if content in message.content]

    def delete_newest(self) -> "Message":
        """delete the newest message from the storage"""
        # 如果存储列表中有消息
        if len(self.storage) > 0:
            # 弹出并返回存储列表中的最后一个（最新的）消息
            newest_msg = self.storage.pop()
        else:
            # 如果存储列表为空，则将 newest_msg 设置为 None
            newest_msg = None
        # 返回最新的消息（可能为 None）
        return newest_msg

    def delete(self, message: Message):
        """Delete the specified message from storage, while updating the index"""
        # 如果设置了忽略 ID，则将消息的 ID 设置为 IGNORED_MESSAGE_ID
        if self.ignore_id:
            message.id = IGNORED_MESSAGE_ID
        # 从存储列表中移除指定的消息
        self.storage.remove(message)

    def clear(self):
        """Clear storage and index"""
        # 清空存储列表，即删除所有消息
        self.storage = []

    def count(self) -> int:
        """Return the number of messages in storage"""
        # 返回存储列表中消息的数量
        return len(self.storage)

    def try_remember(self, keyword: str) -> list[Message]:
        """Try to recall all messages containing a specified keyword"""
        # 从存储列表中筛选出内容包含指定关键字的所有消息，并返回这些消息的列表
        return [message for message in self.storage if keyword in message.content]

    def get(self, k=0) -> list[Message]:
        """Return the most recent k memories, return all when k=0"""
        # 如果 k 为 0，则返回存储列表中的所有消息
        if k == 0:
            return self.storage
        # 否则返回存储列表中最近的 k 条消息
        return self.storage[-k:]

    def find_news(self, observed: list[Message], k=0) -> list[Message]:
        """find news (previously unseen messages) from the most recent k memories, from all memories when k=0"""
        # 获取最近的 k 条消息（如果 k 为 0，则获取所有消息）
        already_observed = self.get(k)
        # 用于存储新消息的列表
        news: list[Message] = []
        # 遍历传入的观察到的消息列表
        for i in observed:
            # 如果消息已经在已观察到的消息列表中，则跳过
            if i in already_observed:
                continue
            # 如果消息不在已观察到的消息列表中，则将其添加到新消息列表中
            news.append(i)
        # 返回新消息列表
        return news