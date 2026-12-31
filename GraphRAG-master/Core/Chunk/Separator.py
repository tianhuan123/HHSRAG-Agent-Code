from typing import List, Optional, Union, Literal
from Core.Chunk.ChunkFactory import register_chunking_method
from Core.Common.Constants import Default_text_separator

# 定义一个基于分隔符进行分词块划分的类
class SeparatorSplitter:
    def __init__(
            self,
            # 分隔符列表，每个分隔符是一个整数列表，默认为空列表
            separators: Optional[List[List[int]]] = None,
            # 是否保留分隔符，可为布尔值或 "start"、"end"，默认为 "end"
            keep_separator: Union[bool, Literal["start", "end"]] = "end",
            # 每个分块的最大大小，默认为 4000
            chunk_size: int = 4000,
            # 分块之间的重叠大小，默认为 200
            chunk_overlap: int = 200,
            # 用于计算长度的函数，默认为 Python 内置的 len 函数
            length_function: callable = len,
    ):
        # 初始化分隔符列表，如果未提供则使用空列表
        self._separators = separators or []
        # 初始化是否保留分隔符的设置
        self._keep_separator = keep_separator
        # 初始化分块的最大大小
        self._chunk_size = chunk_size
        # 初始化分块之间的重叠大小
        self._chunk_overlap = chunk_overlap
        # 初始化用于计算长度的函数
        self._length_function = length_function

    # 对输入的 token 列表进行分块处理
    def split_tokens(self, tokens: List[int]) -> List[List[int]]:
        # 先根据分隔符对 tokens 进行分割
        splits = self._split_tokens_with_separators(tokens)
        # 再对分割后的结果进行合并处理
        return self._merge_splits(splits)

    # 根据分隔符对 tokens 进行分割
    def _split_tokens_with_separators(self, tokens: List[int]) -> List[List[int]]:
        # 用于存储分割后的结果
        splits = []
        # 当前正在处理的分块
        current_split = []
        # 遍历 tokens 的索引
        i = 0
        while i < len(tokens):
            # 标记是否找到分隔符
            separator_found = False
            # 遍历所有分隔符
            for separator in self._separators:
                # 检查当前位置开始的 tokens 是否与分隔符匹配
                if tokens[i:i + len(separator)] == separator:
                    # 如果设置保留分隔符在末尾或始终保留
                    if self._keep_separator in [True, "end"]:
                        # 将分隔符添加到当前分块
                        current_split.extend(separator)
                    # 如果当前分块不为空
                    if current_split:
                        # 将当前分块添加到结果列表
                        splits.append(current_split)
                        # 清空当前分块
                        current_split = []
                    # 如果设置保留分隔符在开头
                    if self._keep_separator == "start":
                        # 将分隔符添加到新的当前分块
                        current_split.extend(separator)
                    # 移动索引跳过分隔符
                    i += len(separator)
                    # 标记已找到分隔符
                    separator_found = True
                    break
            # 如果未找到分隔符
            if not separator_found:
                # 将当前 token 添加到当前分块
                current_split.append(tokens[i])
                # 移动到下一个 token
                i += 1
        # 如果最后一个分块不为空
        if current_split:
            # 将其添加到结果列表
            splits.append(current_split)
        # 过滤掉空的分块
        return [s for s in splits if s]

    # 对分割后的结果进行合并处理
    def _merge_splits(self, splits: List[List[int]]) -> List[List[int]]:
        # 如果分割结果为空，直接返回空列表
        if not splits:
            return []
        # 用于存储合并后的分块
        merged_splits = []
        # 当前正在处理的合并分块
        current_chunk = []
        # 遍历分割后的每个分块
        for split in splits:
            # 如果当前合并分块为空
            if not current_chunk:
                # 将当前分块作为合并分块的起始
                current_chunk = split
            # 如果当前合并分块和当前分块的总长度不超过分块最大大小
            elif self._length_function(current_chunk) + self._length_function(split) <= self._chunk_size:
                # 将当前分块添加到合并分块中
                current_chunk.extend(split)
            else:
                # 否则将当前合并分块添加到结果列表
                merged_splits.append(current_chunk)
                # 将当前分块作为新的合并分块
                current_chunk = split
        # 如果最后一个合并分块不为空
        if current_chunk:
            # 将其添加到结果列表
            merged_splits.append(current_chunk)
        # 如果合并后的结果只有一个分块且长度超过分块最大大小
        if len(merged_splits) == 1 and self._length_function(merged_splits[0]) > self._chunk_size:
            # 对该分块进行进一步分割
            return self._split_chunk(merged_splits[0])
        # 如果设置了分块重叠大小
        if self._chunk_overlap > 0:
            # 强制应用分块重叠
            return self._enforce_overlap(merged_splits)
        # 返回合并后的结果
        return merged_splits

    # 对单个分块进行分割
    def _split_chunk(self, chunk: List[int]) -> List[List[int]]:
        # 用于存储分割后的结果
        result = []
        # 按指定步长遍历分块
        for i in range(0, len(chunk), self._chunk_size - self._chunk_overlap):
            # 截取一个新的分块
            new_chunk = chunk[i:i + self._chunk_size]
            # 只有当新分块的长度大于重叠大小才添加到结果列表
            if len(new_chunk) > self._chunk_overlap:
                result.append(new_chunk)
        return result

    # 强制应用分块重叠
    def _enforce_overlap(self, chunks: List[List[int]]) -> List[List[int]]:
        # 用于存储应用重叠后的结果
        result = []
        # 遍历每个分块
        for i, chunk in enumerate(chunks):
            # 如果是第一个分块
            if i == 0:
                # 直接添加到结果列表
                result.append(chunk)
            else:
                # 获取前一个分块的末尾重叠部分
                overlap = chunks[i - 1][-self._chunk_overlap:]
                # 将重叠部分和当前分块合并
                new_chunk = overlap + chunk
                # 如果合并后的分块长度超过最大大小
                if self._length_function(new_chunk) > self._chunk_size:
                    # 截取到最大大小
                    new_chunk = new_chunk[:self._chunk_size]
                # 将新分块添加到结果列表
                result.append(new_chunk)
        return result

# 使用装饰器注册一个分块方法
@register_chunking_method("chunking_by_seperators")
async def chunking_by_seperators(tokens_list: list[list[int]], doc_keys, tiktoken_model, overlap_token_size=128,
                                 max_token_size=1024, title_list=None):
    """
    基于分隔符进行分块处理。

    此方法会根据给定的分隔符列表将 tokens 列表划分为多个分块。

    :param overlap_token_size: 分块之间重叠的 token 数量
    :type overlap_token_size: int
    :param max_token_size: 每个分块中最大的 token 数量
    :type max_token_size: int
    :return: 分块列表
    :rtype: list
    """
    # 创建一个 SeparatorSplitter 实例
    splitter = SeparatorSplitter(
        # 将默认文本分隔符编码为 tokens 列表
        separators=[
            tiktoken_model.encode(sep) for sep in Default_text_separator],
        # 设置分块的最大大小
        chunk_size=max_token_size,
        # 设置分块之间的重叠大小
        chunk_overlap=overlap_token_size,
    )
    # 用于存储最终的分块结果
    results = []
    # 遍历每个文档的 tokens 列表
    for index, tokens in enumerate(tokens_list):
        # 对当前文档的 tokens 进行分块处理
        chunk_token = splitter.split_tokens(tokens)
        # 计算每个分块的长度
        lengths = [len(c) for c in chunk_token]

        # 这里有点复杂，因为整个分块的 tokens 结构是 list[list[list[int]]]，所以不能完全解码
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        # 遍历每个分块
        for i, chunk in enumerate(chunk_token):
            # 将分块信息添加到结果列表
            results.append(
                {
                    # 分块的 token 数量
                    "tokens": lengths[i],
                    # 分块的内容，去除首尾空格
                    "content": chunk.strip(),
                    # 分块在文档中的索引
                    "index": i,
                    # 文档的 ID
                    "doc_id": doc_keys[index],
                    # 文档的标题
                    "title": title_list[index],
                }
            )

    return results