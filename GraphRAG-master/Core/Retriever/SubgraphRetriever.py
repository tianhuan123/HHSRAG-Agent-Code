from Core.Common.Logger import logger
from Core.Retriever.BaseRetriever import BaseRetriever
import asyncio
import json
from Core.Common.Utils import truncate_list_by_token_size
from collections import Counter
from Core.Retriever.RetrieverFactory import register_retriever_method
from Core.Prompt import QueryPrompt


class SubgraphRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        """
        初始化 SubgraphRetriever 类。
        :param kwargs: 包含配置和其他参数的关键字参数。
        """
        # 从关键字参数中提取配置
        config = kwargs.pop("config")
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 定义支持的检索模式列表
        self.mode_list = ["concatenate_information_return_list", "induced_subgraph_return_networkx", "k_hop_return_set",
                          "paths_return_list", "neighbors_return_list"]
        # 定义检索器类型
        self.type = "subgraph"
        # 将其他关键字参数设置为实例属性
        for key, value in kwargs.items():
            setattr(self, key, value)

    @register_retriever_method(type="subgraph", method_name="concatenate_information_return_list")
    async def _find_relevant_subgraph_by_concatenate_information(self, seed: str):
        """
        通过连接信息的方式查找相关子图，从子图向量数据库中检索子图数据。
        :param seed: 用于检索的种子字符串。
        :return: 相关子图数据列表；如果种子为空、未找到子图数据或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            # 断言是否使用子图向量数据库
            assert self.config.use_subgraphs_vdb
            # 使用子图向量数据库检索子图数据，不获取分数
            subgraph_datas = await self.subgraphs_vdb.retrieval_subgraphs(seed, top_k=self.config.top_k,
                                                                         need_score=False)
            if not len(subgraph_datas):
                return None

            return subgraph_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant subgraph: {e}")

    @register_retriever_method(type="subgraph", method_name="k_hop_return_set")
    async def _find_subgraph_by_k_hop(self, seed: list[str], k: int):
        """
        通过 k 跳邻居的方式查找子图，获取指定种子节点的 k 跳邻居节点集合。
        :param seed: 种子节点列表。
        :param k: 跳数。
        :return: 包含 k 跳邻居节点的集合；如果种子为空、未找到邻居节点或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            # 异步获取种子节点的 k 跳邻居节点集合
            subgraph_datas = await self.graph.find_k_hop_neighbors_batch(start_nodes=seed, k=k)
            if not len(subgraph_datas):
                return None

            return subgraph_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant subgraph: {e}")

    @register_retriever_method(type="subgraph", method_name="induced_subgraph_return_networkx")
    def _find_subgraph_by_networkx(self, seed: list[str]):
        """
        使用 NetworkX 获取由指定种子节点诱导的子图。
        :param seed: 种子节点列表。
        :return: 由种子节点诱导的子图数据；如果种子为空或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            # 获取由种子节点诱导的子图
            subgraph_datas = self.graph.get_induced_subgraph(nodes=seed)

            return subgraph_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant subgraph: {e}")

    @register_retriever_method(type="subgraph", method_name="paths_return_list")
    async def _find_subgraph_by_paths(self, seed: list[str], cutoff: int = 5):
        """
        通过路径查找子图，获取从种子节点出发的路径数据。
        :param seed: 种子节点列表。
        :param cutoff: 路径的最大长度，默认为 5。
        :return: 路径数据列表；如果种子为空、未找到路径数据或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            # 异步获取从种子节点出发的路径数据
            path_datas = await self.graph.get_paths_from_sources(start_nodes=seed, cutoff=cutoff)

            return path_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant paths: {e}")

    @register_retriever_method(type="subgraph", method_name="neighbors_return_list")
    async def _find_subgraph_by_neighbors(self, seed: list[str]):
        """
        通过邻居节点查找子图，获取种子节点的邻居节点数据。
        :param seed: 种子节点列表。
        :return: 邻居节点数据列表；如果种子为空、未找到邻居节点数据或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            # 异步获取种子节点的邻居节点数据
            nei_datas = await self.graph.get_neighbors_from_sources(start_nodes=seed)

            return nei_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant neighbors: {e}")