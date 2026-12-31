from Core.Chunk.ChunkFactory import register_chunking_method

# 使用装饰器将该函数注册为名为 "chunking_by_token_size" 的分块方法
@register_chunking_method("chunking_by_token_size")
async def chunking_by_token_size(tokens_list: list[list[int]], doc_keys, tiktoken_model, overlap_token_size=128,
                                 max_token_size=1024, title_list=None):
    """
    按 token 数量进行分块。

    此方法会根据给定的最大 token 数量，将 tokens 列表分割成多个分块。

    :return: 分块列表。
    :rtype: list
    """

    # 用于存储最终的分块结果
    results = []
    # 用于记录全局的分块索引
    idx_cnt = 0
    # 遍历每个文档的 token 列表
    for index, tokens in enumerate(tokens_list):
        # 存储当前文档分块后的 token 列表
        chunk_token = []
        # 存储每个分块的 token 数量
        lengths = []
        # 按指定步长（最大 token 数量减去重叠 token 数量）遍历当前文档的 token 列表
        for start in range(0, len(tokens), max_token_size - overlap_token_size):
            # 从当前起始位置截取最大 token 数量的 token 作为一个分块
            chunk_token.append(tokens[start: start + max_token_size])
            # 计算当前分块的实际 token 数量
            lengths.append(min(max_token_size, len(tokens) - start))

        # 这里有点复杂，因为整个分块的 token 结构是 list[list[list[int]]]，表示语料库（文档（分块）），所以不能完全解码
        # 使用 tiktoken 模型对分块后的 token 列表进行解码
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        # 遍历每个分块
        for i, chunk in enumerate(chunk_token):
            # 将分块信息添加到最终结果列表中
            results.append(
                {
                    # 当前分块的 token 数量
                    "tokens": lengths[i],
                    # 当前分块的内容，去除首尾的空白字符
                    "content": chunk.strip(),
                    # 当前分块的全局索引
                    "index": idx_cnt,
                    # 当前分块所属文档的 ID
                    "doc_id": doc_keys[index],
                    # 当前分块所属文档的标题
                    "title": title_list[index],
                }
            )
            # 全局分块索引加 1
            idx_cnt += 1

    return results