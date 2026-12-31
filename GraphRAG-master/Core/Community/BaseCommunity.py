from abc import ABC, abstractmethod
from Core.Common.Logger import logger


# 定义一个抽象基类 BaseCommunity，继承自 ABC 类
class BaseCommunity(ABC):
    """Base community class definition."""

    # 类的构造函数，初始化类的属性
    def __init__(self, llm, enforce_sub_communities, namespace):
        # 存储大语言模型实例
        self.llm = llm
        # 存储是否强制使用子社区的布尔值
        self.enforce_sub_communities = enforce_sub_communities
        # 存储命名空间
        self.namespace = namespace

    # 异步方法，用于生成社区报告
    async def generate_community_report(self, graph, force=False):
        """
            Generates a community report based on the provided graph.

            This function first attempts to load an existing community report. If the report does not exist or if the `force` flag is set to True, it will generate a new community report from the provided graph. After generating the report, it persists the report to a file.

            Args:
                graph: The graph data structure used to generate the community report. 用于生成社区报告的图数据结构
                force (bool): If True, forces the generation of a new community report even if one already exists. Defaults to False. 如果为 True，即使已有报告也强制生成新的社区报告，默认为 False
        """
        # 记录日志，表明开始生成社区报告
        logger.info("Generating community report...")

        # 尝试加载社区报告，返回是否存在报告的布尔值
        is_exist = await self._load_community_report(graph, force)
        # 如果 force 为 True 或者报告不存在
        if force or not is_exist:
            # 调用抽象方法，生成新的社区报告
            await self._generate_community_report(graph)
            # 调用抽象方法，将生成的社区报告持久化到文件
            await self._persist_community()
        # 记录日志，表明社区报告生成完成
        logger.info("✅ [Community Report]  Finished")

    # 异步方法，用于对输入的图进行聚类
    async def cluster(self, **kwargs):
        """
          Clusters the input graph .

          This function first attempts to load an existing cluster map. If the cluster map does not exist or if the `force` flag is set to True, it will perform clustering on the data. After clustering, it persists the cluster map to a file.

          Args:
              **kwargs: Additional keyword arguments that may include parameters for clustering. 额外的关键字参数，可能包含聚类的参数
                  - force (bool): If True, forces the clustering process even if a cluster map already exists. Defaults to False. 如果为 True，即使已有聚类映射也强制进行聚类，默认为 False
          """
        # 记录日志，表明开始对给定图构建社区
        logger.info("Starting build community of the given graph")
        # 开始记录聚类节点的时间
        logger.start("Clustering nodes")
        # 从 kwargs 中获取 force 参数，如果不存在则默认为 False
        force = kwargs.pop('force', False)
        # 尝试加载社区与节点的映射，返回是否存在映射的布尔值
        is_exist = await self._load_cluster_map(force)
        # 如果 force 为 True 或者映射不存在
        if force or not is_exist:
            # 调用抽象方法，对图进行聚类并生成社区与节点的映射
            await self.clustering(**kwargs)
            # 调用抽象方法，将社区与节点的映射持久化到文件
            await self._persist_cluster_map()

    # 抽象方法，用于生成社区报告，具体实现由子类完成
    @abstractmethod
    async def _generate_community_report(self, graph):
        pass

    # 抽象方法，用于对图进行聚类，具体实现由子类完成
    @abstractmethod
    async def clustering(self, **kwargs):
        pass

    # 抽象方法，用于加载社区报告，具体实现由子类完成
    @abstractmethod
    async def _load_community_report(self, force):
        pass

    # 抽象方法，用于将社区报告持久化到文件，具体实现由子类完成
    @abstractmethod
    async def _persist_community(self):
        pass

    # 抽象方法，用于加载社区与节点的映射，具体实现由子类完成
    @abstractmethod
    async def _load_cluster_map(self, force):
        pass

    # 抽象方法，用于将社区与节点的映射持久化到文件，具体实现由子类完成
    @abstractmethod
    async def _persist_cluster_map(self):
        pass