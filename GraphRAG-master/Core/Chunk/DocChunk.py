import asyncio
from Core.Chunk.ChunkFactory import create_chunk_method
from Core.Common.Utils import mdhash_id
from Core.Common.Logger import logger
from Core.Schema.ChunkSchema import TextChunk
from Core.Storage.ChunkKVStorage import ChunkKVStorage
from typing import List, Union

# 定义一个文档分块类 DocChunk
class DocChunk:
    def __init__(self, config, token_model, namesapce):
        # 保存配置信息
        self.config = config
        # 根据配置中的分块方法名创建分块方法
        self.chunk_method = create_chunk_method(self.config.chunk_method)
        # 初始化一个 ChunkKVStorage 实例用于存储分块数据
        self._chunk = ChunkKVStorage(namespace=namesapce)
        # 保存分词模型
        self.token_model = token_model

    # 定义一个属性，用于获取命名空间，目前返回 None
    @property
    def namespace(self):
        return None

    # 定义命名空间的 setter 方法，目前此方法有问题，后续需重写
    # TODO: Try to rewrite here, not now
    @namespace.setter
    def namespace(self, namespace):
        self.namespace = namespace

    # 异步方法，用于对给定的文档进行分块处理
    async def build_chunks(self, docs: Union[str, List[str]], force=True):
        # 记录日志，开始对给定文档进行分块
        logger.info("Starting chunk the given documents")

        # 尝试加载已有的分块数据
        is_exist = await self._load_chunk(force)
        # 如果分块数据不存在或者强制分块
        if not is_exist or force:

            # 目前仅支持 str 和 list[str] 类型，后续可扩展更多类型
            # TODO: Now we only support the str, list[str], Maybe for more types.
            if isinstance(docs, str):
                # 如果是字符串，将其转换为列表
                docs = [docs]

            if isinstance(docs, list):
                if all(isinstance(doc, dict) for doc in docs):
                    # 如果列表中的元素都是字典，将其转换为以文档哈希值为键的字典
                    docs = {
                        mdhash_id(doc["content"].strip(), prefix="doc-"): {
                            "content": doc["content"].strip(),
                            "title": doc.get("title", ""),
                        }
                        for doc in docs
                    }
                else:
                    # 如果列表中的元素是字符串，将其转换为以文档哈希值为键的字典
                    docs = {
                        mdhash_id(doc.strip(), prefix="doc-"): {
                            "content": doc.strip(),
                            "title": "",
                        }
                        for doc in docs
                    }

            # 将字典的键值对转换为列表
            flatten_list = list(docs.items())
            # 提取文档内容列表
            docs = [doc[1]["content"] for doc in flatten_list]
            # 提取文档键列表
            doc_keys = [doc[0] for doc in flatten_list]
            # 提取文档标题列表
            title_list = [doc[1]["title"] for doc in flatten_list]
            # 使用分词模型对文档内容进行批量编码
            tokens = self.token_model.encode_batch(docs, num_threads=16)

            # 调用分块方法对编码后的 token 进行分块
            chunks = await self.chunk_method(
                tokens,
                doc_keys=doc_keys,
                tiktoken_model=self.token_model,
                title_list=title_list,
                overlap_token_size=self.config.chunk_overlap_token_size,
                max_token_size=self.config.chunk_token_size,
            )

            # 为每个分块生成唯一的 chunk_id 并存储到 ChunkKVStorage 中
            for chunk in chunks:
                chunk["chunk_id"] = mdhash_id(chunk["content"], prefix="chunk-")
                await self._chunk.upsert(chunk["chunk_id"], TextChunk(**chunk))

            # 将分块数据持久化到存储中
            await self._chunk.persist()
        # 记录日志，完成分块阶段
        logger.info("✅ Finished the chunking stage")

    async def append_chunks(self, docs):
        """Append to in-memory store without reloading or resetting old indices."""
        await self.build_chunks(docs,force=True)

    # 异步方法，用于加载已有的分块数据
    async def _load_chunk(self, force=False):
        if force:
            # 如果强制分块，返回 False 表示不加载已有数据
            return False
        # 调用 _chunk 的 load_chunk 方法加载数据
        return await self._chunk.load_chunk()

    # 异步方法，用于获取所有分块数据
    async def get_chunks(self):
        return await self._chunk.get_chunks()

    # 异步方法，根据合并键获取索引
    async def get_index_by_merge_key(self, chunk_id):
        return await self._chunk.get_index_by_merge_key(chunk_id)

    # 定义一个异步属性，用于获取分块数据的数量
    @property
    async def size(self):
        return await self._chunk.size()

    # 异步方法，根据键获取索引
    async def get_index_by_key(self, key):
        return await self._chunk.get_index_by_key(key)

    # 异步方法，根据键获取分块数据的内容
    async def get_data_by_key(self, chunk_id):
        # 从存储中获取分块数据
        chunk = await self._chunk.get_by_key(chunk_id)
        if chunk is None:
            return None
        return chunk.content

    # 异步方法，根据索引获取分块数据的内容
    async def get_data_by_index(self, index):
        # 从存储中获取分块数据
        chunk = await self._chunk.get_data_by_index(index)
        return chunk.content

    # 异步方法，根据索引获取键
    async def get_key_by_index(self, index):
        return await self._chunk.get_key_by_index(index)

    # 异步方法，根据多个索引获取多个分块数据的内容
    async def get_data_by_indices(self, indices):
        return await asyncio.gather(
            *[self.get_data_by_index(index) for index in indices]
        )