from abc import ABC, abstractmethod
import asyncio


class EntityResult(ABC):
    """
    实体结果的抽象基类。
    定义了获取节点数据的抽象方法，用于表示实体检索结果的通用接口。
    具体的实体结果类（如 ColbertNodeResult、VectorIndexNodeResult）需要实现该方法。
    """
    @abstractmethod
    def get_node_data(self):
        pass


class ColbertNodeResult(EntityResult):
    def __init__(self, node_idxs, ranks, scores):
        """
        初始化 ColbertNodeResult 类的实例。
        :param node_idxs: 节点索引列表，整数类型的列表，用于标识节点。
        :param ranks: 节点的排名列表，整数类型的列表。
        :param scores: 节点的分数列表，数值类型的列表。
        """
        self.node_idxs = node_idxs
        self.ranks = ranks
        self.scores = scores

    async def get_node_data(self, graph, score=False):
        """
        异步获取节点数据。
        :param graph: 图对象，用于获取节点信息。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回节点数据和分数列表；否则只返回节点数据。
        """
        nodes = await asyncio.gather(*[graph.get_node_by_index(node_idx) for node_idx in self.node_idxs])
        if score:
            return nodes, [r for r in self.scores]
        else:
            return nodes

    async def get_tree_node_data(self, graph, score=False):
        """
        异步获取树节点数据。
        :param graph: 图对象，用于获取树节点信息。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回树节点数据和分数列表；否则只返回树节点数据。
        """
        nodes = await asyncio.gather(*[graph.get_node(node_idx) for node_idx in self.node_idxs])
        if score:
            return nodes, [r for r in self.scores]
        else:
            return nodes


class VectorIndexNodeResult(EntityResult):
    def __init__(self, results):
        """
        初始化 VectorIndexNodeResult 类的实例。
        :param results: 包含节点信息的结果列表，每个元素包含节点的元数据和分数等信息。
        """
        self.results = results

    async def get_node_data(self, graph, score=False):
        """
        异步获取节点数据。
        :param graph: 图对象，用于获取节点信息。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回节点数据和分数列表；否则只返回节点数据。
        """
        nodes = await asyncio.gather(*[graph.get_node(r.metadata["entity_name"]) for r in self.results])
        if score:
            return nodes, [r.score for r in self.results]
        else:
            return nodes

    async def get_tree_node_data(self, graph, score=False):
        """
        异步获取树节点数据。
        :param graph: 图对象，用于获取树节点信息。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回树节点数据和分数列表；否则只返回树节点数据。
        """
        nodes = await asyncio.gather(*[graph.get_node(r.metadata[graph.entity_metakey]) for r in self.results])
        if score:
            return nodes, [r.score for r in self.results]
        else:
            return nodes


class RelationResult(ABC):
    """
    关系结果的抽象基类。
    定义了获取边数据的抽象方法，用于表示关系检索结果的通用接口。
    具体的关系结果类（如 VectorIndexEdgeResult、ColbertEdgeResult）需要实现该方法。
    """
    @abstractmethod
    def get_edge_data(self):
        pass


class VectorIndexEdgeResult(RelationResult):
    def __init__(self, results):
        """
        初始化 VectorIndexEdgeResult 类的实例。
        :param results: 包含边信息的结果列表，每个元素包含边的元数据和分数等信息。
        """
        self.results = results

    async def get_edge_data(self, graph, score=False):
        """
        异步获取边数据。
        :param graph: 图对象，用于获取边信息。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回边数据和分数列表；否则只返回边数据。
        """
        nodes = await asyncio.gather(*[graph.get_edge(r.metadata["src_id"], r.metadata["tgt_id"]) for r in self.results])
        if score:
            return nodes, [r.score for r in self.results]
        else:
            return nodes


class SubgraphResult(ABC):
    """
    子图结果的抽象基类。
    定义了获取子图数据的抽象方法，用于表示子图检索结果的通用接口。
    具体的子图结果类（如 VectorIndexSubgraphResult）需要实现该方法。
    """
    @abstractmethod
    def get_subgraph_data(self):
        pass


class VectorIndexSubgraphResult(SubgraphResult):
    def __init__(self, results):
        """
        初始化 VectorIndexSubgraphResult 类的实例。
        :param results: 包含子图信息的结果列表，每个元素包含子图的元数据和文本等信息。
        """
        self.results = results

    async def get_subgraph_data(self, score=False):
        """
        异步获取子图数据。
        :param score: 是否返回分数，布尔类型，默认为 False。
        :return: 如果 score 为 True，返回子图数据和分数列表；否则只返回子图数据。
        """
        subgraphs_data = list(map(lambda x: {"source_id": x.metadata["source_id"], "subgraph_content": x.text}, self.results))
        if score:
            return subgraphs_data, [r.score for r in self.results]
        else:
            return subgraphs_data


class ColbertEdgeResult(RelationResult):
    def __init__(self, edge_idxs, ranks, scores):
        """
        初始化 ColbertEdgeResult 类的实例。
        :param edge_idxs: 边索引列表，整数类型的列表，用于标识边。
        :param ranks: 边的排名列表，整数类型的列表。
        :param scores: 边的分数列表，数值类型的列表。
        """
        self.edge_idxs = edge_idxs
        self.ranks = ranks
        self.scores = scores

    async def get_edge_data(self, graph):
        """
        异步获取边数据和对应的分数。
        :param graph: 图对象，用于获取边信息。
        :return: 包含边数据和分数的元组列表。
        """
        return await asyncio.gather(
            *[(graph.get_edge_by_index(edge_idx), self.scores[idx]) for idx, edge_idx in enumerate(self.edge_idxs)]
        )