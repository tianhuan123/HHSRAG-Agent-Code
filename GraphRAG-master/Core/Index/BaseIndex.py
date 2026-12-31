import os
from abc import ABC, abstractmethod
from Core.Common.Utils import clean_storage
from Core.Common.Logger import logger
from Core.Schema.VdbResult import * 
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 在创建任何索引之前设置全局嵌入模型

#sever-config: model_name=/root/autodl-tmp/modelcache/all-MiniLM-L6-v2,cache_folder="/root/autodl-tmp/modelcache"
embed_model = HuggingFaceEmbedding(
    #D:/Program Files (x86)/modelcache/all-MiniLM-L6-v2
    model_name="D:/Program Files (x86)/modelcache/all-MiniLM-L6-v2",  # 本地模型路径
    cache_folder="D:/Program Files (x86)/modelcache"
)
Settings.embed_model = embed_model
class BaseIndex(ABC):
    def __init__(self, config):
        """
        构造函数，初始化索引对象。

        :param config: 配置对象，包含索引的相关配置信息
        """
        self.config = config
        self._index = None
        # 如果 config 没有 embed_model，则注入全局 HuggingFaceEmbedding
        if not hasattr(self.config, "embed_model") or self.config.embed_model is None:
            self.config.embed_model = Settings.embed_model
        # ----------------
        # 初始化时立即尝试加载或创建索引
       # self._initialize_index()

    def _initialize_index(self):
        """初始化索引：加载现有或创建新索引"""
        if self.exist_index():
            logger.info(f"尝试从 {self.config.persist_path} 加载索引")
            asyncio.run(self._load_index())
        else:
            logger.info(f"路径 {self.config.persist_path} 无现有索引，准备创建新索引")
            # 确保路径存在
            os.makedirs(self.config.persist_path, exist_ok=True)
            self._index = self._get_index()  # 调用子类实现的创建

    # async def build_index(self, elements, meta_data, force=True):
    #     """
    #     构建索引的方法。
    #
    #     :param elements: 要插入到索引中的元素
    #     :param meta_data: 元素的元数据
    #     :param force: 是否强制重建索引，默认为 False#强制重建索引
    #     """
    #     print("--------------------build_index------------------")
    #     logger.info("Starting insert elements of the given graph into vector database")
    #     from_load = False
    #     if self.exist_index() and not force:
    #         """
    #         如果索引存在且不强制重建，则从文件加载索引。
    #         """
    #         logger.info("Loading index from the file {}".format(self.config.persist_path))
    #         from_load = await self._load_index()
    #     else:
    #         self._index = self._get_index()
    #
    #     if not from_load:
    #         """
    #         如果不是从文件加载的索引，则进行清理、更新和存储操作。
    #         当成功从文件加载索引时，无需重建。
    #         """
    #         # Note: When you successfully load the index from a file, you don't need to rebuild it.
    #         await self.clean_index()
    #         logger.info("Building index for input elements")
    #         await self._update_index(elements, meta_data)
    #         self._storage_index()
    #         logger.info("Index successfully built and stored.")
    #     logger.info("✅ Finished starting insert entities of the given graph into vector database")
    async def build_index(self, elements, meta_data, force=False):
        """构建索引（强制重建逻辑修正）"""
        logger.info("Starting insert elements into vector database")
        # from_load = False
        """构建索引（强制保持数据新鲜度）"""
        logger.info(f"开始构建索引，force={force}")

        # 强制重建或首次构建
        if force or not self.exist_index():
            await self.clean_index()
            self._index = self._get_index()  # 新建空索引
        else:
            # 尝试加载现有索引（即使失败也会新建）
            if not await self._load_index():
                logger.warning("索引加载失败，自动重建")
                await self.clean_index()
                self._index = self._get_index()

        # 始终执行更新（增量或全量由子类实现决定）
        try:
            await self._update_index(elements, meta_data,force=False)
            self._storage_index()
            logger.info("✅ 索引更新完成")
        except Exception as e:
            logger.error(f"索引更新失败: {type(e).__name__} - {str(e)}", exc_info=True)
            raise
    def exist_index(self):
        """检查索引目录是否存在（而不仅是路径存在）"""
        return os.path.exists(self.config.persist_path) and os.path.isdir(self.config.persist_path)

    @abstractmethod
    async def retrieval(self, query, top_k):
        """
        抽象方法，用于根据查询检索索引中的元素。

        :param query: 查询内容
        :param top_k: 返回的前 k 个结果
        """
        pass

    @abstractmethod
    def _get_index(self):
        """
        抽象方法，用于获取索引对象。

        :return: 索引对象
        """
        pass

    @abstractmethod
    async def retrieval_batch(self, queries, top_k):
        """
        抽象方法，用于批量根据查询检索索引中的元素。

        :param queries: 查询内容的列表
        :param top_k: 返回的前 k 个结果
        """
        pass

    @abstractmethod
    async def _update_index(self, elements, meta_data, force):
        """
        抽象方法，用于更新索引。

        :param elements: 要更新到索引中的元素
        :param meta_data: 元素的元数据
        """
        pass

    @abstractmethod
    def _get_retrieve_top_k(self):
        """
        抽象方法，用于获取默认的检索前 k 个结果的数量。

        :return: 默认的检索前 k 个结果的数量，默认为 10
        """
        return 10

    @abstractmethod
    def _storage_index(self):
        """
        抽象方法，用于存储索引。
        """
        pass

    # @abstractmethod
    # async def _load_index(self) -> bool:
    #     """
    #     抽象方法，用于从文件加载索引。
    #
    #     :return: 如果成功加载索引返回 True，否则返回 False
    #     """
    #     pass
    async def _load_index(self) -> bool:
        """加载索引（增加空索引校验）"""
        try:
            storage_context = StorageContext.from_defaults(
                persist_dir=self.config.persist_path
            )
            self._index = load_index_from_storage(storage_context)

            # 关键校验：索引是否有效
            if len(self._index.docstore.docs) == 0:
                logger.warning("⚠️ 加载的索引为空，视为失败")
                return False

            logger.info(f"已加载索引，包含 {len(self._index.docstore.docs)} 个节点")
            return True
        except Exception as e:
            logger.error(f"加载失败: {e}")
            return False

    async def similarity_score(self, object_q, object_d):
        """
        计算两个对象之间的相似度得分的方法。

        :param object_q: 查询对象
        :param object_d: 目标对象
        :return: 相似度得分
        """
        return await self._similarity_score(object_q, object_d)

    async def _similarity_score(self, object_q, object_d):
        """
        抽象方法，具体计算两个对象之间相似度得分的实现。

        :param object_q: 查询对象
        :param object_d: 目标对象
        """
        pass

    async def get_max_score(self, query):
        """
        获取与查询相关的最大得分的方法。

        :param query: 查询内容
        """
        pass

    async def clean_index(self):
        """
        清理索引文件的方法。
        """
        clean_storage(self.config.persist_path)

    @abstractmethod
    async def retrieval_nodes(self, query, top_k, graph):
        """
        抽象方法，用于根据查询从图中检索节点。

        :param query: 查询内容
        :param top_k: 返回的前 k 个结果
        :param graph: 图对象
        """
        pass

    async def retrieval_nodes_with_score_matrix(self, query_list, top_k, graph):
        """
        用于根据查询列表从图中检索节点，并返回得分矩阵的方法。

        :param query_list: 查询内容的列表
        :param top_k: 返回的前 k 个结果
        :param graph: 图对象
        """
        pass