import html
import json
import os
from collections import defaultdict
from typing import Any, Union, cast
import networkx as nx
import numpy as np
from pydantic import model_validator
import asyncio
from Core.Common.Constants import GRAPH_FIELD_SEP
from Core.Common.Logger import logger
from Core.Schema.CommunitySchema import LeidenInfo
from Core.Storage.BaseGraphStorage import BaseGraphStorage


class NetworkXStorage(BaseGraphStorage):
    """
    基于 NetworkX 的图存储类，继承自 BaseGraphStorage。
    该类使用 NetworkX 库来管理和操作图数据，提供了图的加载、持久化、节点和边的操作等功能。
    """

    def __init__(self):
        """
        初始化 NetworkXStorage 类的实例。
        调用父类的初始化方法，并初始化图、边列表和节点列表等属性。
        """
        super().__init__()
        self.edge_list = None
        self.node_list = None
        self.name: str = "nx_data.graphml"  # NetworkX 有效的文件名
        self._graph: nx.Graph = nx.Graph()

    def load_nx_graph(self) -> bool:
        """
        从指定的 GraphML 文件加载图。
        :return: 如果成功加载图，返回 True；否则返回 False。
        """
        # 尝试从指定的 GraphML 文件加载图
        logger.info(f"Attempting to load the graph from: {self.graphml_xml_file}")
        if os.path.exists(self.graphml_xml_file):
            try:
                self._graph = nx.read_graphml(self.graphml_xml_file)
                logger.info(
                    f"Successfully loaded graph from: {self.graphml_xml_file} with {self._graph.number_of_nodes()} nodes and {self._graph.number_of_edges()} edges"
                )
                return True
            except Exception as e:
                logger.error(
                    f"Failed to load graph from: {self.graphml_xml_file} with {e}! Need to re-build the graph."
                )
                return False
        else:
            # GraphML 文件不存在；需要从头构建图
            logger.info("GraphML file does not exist! Need to build the graph from scratch.")
            return False

    @staticmethod
    def write_nx_graph(graph: nx.Graph, file_name):
        """
        将 NetworkX 图写入指定的 GraphML 文件。
        :param graph: 要写入的 NetworkX 图对象。
        :param file_name: 目标文件的名称。
        """
        logger.info(
            f"Writing graph with {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )
        nx.write_graphml(graph, file_name)

    @model_validator(mode="after")
    def _register_node2emb(cls, data):
        """
        注册节点嵌入算法。
        :param data: 数据对象（可能是类实例本身）。
        :return: 处理后的数据对象。
        """
        cls._node_embed_algorithms = {
            "node2vec": data._node2vec_embed,
        }
        return data

    @property
    def graphml_xml_file(self):
        """
        获取存储图的 GraphML 文件的路径。
        :return: GraphML 文件的路径，字符串类型。
        """
        assert self.namespace is not None
        return self.namespace.get_save_path(self.name)

    @staticmethod
    def _stabilize_graph(graph: nx.Graph) -> nx.Graph:
        """
        确保无向图在相同关系下始终以相同方式读取。
        参考：https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        :param graph: 输入的 NetworkX 图对象。
        :return: 稳定后的图对象。
        """
        fixed_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

        sorted_nodes = graph.nodes(data=True)
        sorted_nodes = sorted(sorted_nodes, key=lambda x: x[0])

        fixed_graph.add_nodes_from(sorted_nodes)
        edges = list(graph.edges(data=True))

        if not graph.is_directed():

            def _sort_source_target(edge):
                source, target, edge_data = edge
                if source > target:
                    temp = source
                    source = target
                    target = temp
                return source, target, edge_data

            edges = [_sort_source_target(edge) for edge in edges]

        def _get_edge_key(source: Any, target: Any) -> str:
            return f"{source} -> {target}"

        edges = sorted(edges, key=lambda x: _get_edge_key(x[0], x[1]))

        fixed_graph.add_edges_from(edges)
        return fixed_graph

    async def load_graph(self, force: bool = False) -> bool:
        """
        加载图，可选择强制重建图。
        :param force: 是否强制重建图，布尔类型，默认为 False。
        :return: 如果成功加载图，返回 True；否则返回 False。
        """
        if force:
            logger.info("Force rebuilding the graph")
            return False
        else:
            return self.load_nx_graph()

    @property
    def graph(self):
        """
        获取存储的 NetworkX 图对象。
        :return: NetworkX 图对象。
        """
        return self._graph

    async def _persist(self, force):
        """
        将图持久化到 GraphML 文件（内部方法）。
        :param force: 是否强制写入，布尔类型。
        """
        if os.path.exists(self.graphml_xml_file) and not force:
            return
        logger.info(f"Writing graph into {self.graphml_xml_file}")
        NetworkXStorage.write_nx_graph(self.graph, self.graphml_xml_file)

    async def has_node(self, node_id: str) -> bool:
        """
        检查图中是否存在指定节点。
        :param node_id: 要检查的节点 ID，字符串类型。
        :return: 如果节点存在，返回 True；否则返回 False。
        """
        return self._graph.has_node(node_id)

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """
        检查图中是否存在指定的边。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回 True；否则返回 False。
        """
        return self._graph.has_edge(source_node_id, target_node_id)

    async def get_node(self, node_id: str) -> Union[dict, None]:
        """
        获取指定节点的信息。
        :param node_id: 要获取信息的节点 ID，字符串类型。
        :return: 如果节点存在，返回包含节点信息的字典；否则返回 None。
        """
        return self._graph.nodes.get(node_id)

    async def node_degree(self, node_id: str) -> int:
        """
        获取指定节点的度数。
        :param node_id: 要获取度数的节点 ID，字符串类型。
        :return: 节点的度数，如果节点不存在则返回 0。
        """
        # [numberchiffre]: node_id 不在图中时返回 `DegreeView({})` 而不是 0
        return self._graph.degree(node_id) if self._graph.has_node(node_id) else 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """
        获取指定边的度数（源节点和目标节点度数之和）。
        :param src_id: 边的源节点 ID，字符串类型。
        :param tgt_id: 边的目标节点 ID，字符串类型。
        :return: 边的度数（源节点和目标节点度数之和），如果节点不存在则相应部分为 0。
        """
        return (self._graph.degree(src_id) if self._graph.has_node(src_id) else 0) + (
            self._graph.degree(tgt_id) if self._graph.has_node(tgt_id) else 0
        )

    async def get_edge_weight(
            self, source_node_id: str, target_node_id: str
    ) -> Union[float, None]:
        """
        获取指定边的权重。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回边的权重；否则返回 None。
        """
        edge_data = self._graph.edges.get((source_node_id, target_node_id))
        return edge_data.get("weight") if edge_data is not None else None

    async def get_edge(
            self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        """
        获取指定边的信息。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回包含边信息的字典；否则返回 None。
        """
        return self._graph.edges.get((source_node_id, target_node_id))

    async def get_node_edges(self, source_node_id: str):
        """
        获取指定节点的所有边。
        :param source_node_id: 要获取边的节点 ID，字符串类型。
        :return: 如果节点存在，返回包含该节点所有边的列表；否则返回 None。
        """
        if self._graph.has_node(source_node_id):
            return list(self._graph.edges(source_node_id))
        return None

    async def upsert_node(self, node_id: str, node_data: dict):
        """
        插入或更新指定节点。
        :param node_id: 要插入或更新的节点 ID，字符串类型。
        :param node_data: 包含节点数据的字典。
        """
        self._graph.add_node(node_id, **node_data)

    # TODO: not use dict for edge_data
    async def upsert_edge(
            self, source_node_id: str, target_node_id: str, edge_data: dict
    ):
        """
        插入或更新指定边。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :param edge_data: 包含边数据的字典。
        """
        self._graph.add_edge(source_node_id, target_node_id, **edge_data)

    async def _cluster_data_to_subgraphs(self, cluster_data: dict[str, list[dict[str, str]]]):
        """
        将聚类数据添加到子图中（内部方法）。
        :param cluster_data: 聚类数据字典，键为节点 ID，值为聚类信息列表。
        """
        for node_id, clusters in cluster_data.items():
            self._graph.nodes[node_id]["clusters"] = json.dumps(clusters)
        logger.info(f"Rewrite the graph with cluster data")
        await self._persist(force=True)

    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:
        """
        对节点进行嵌入操作。
        :param algorithm: 嵌入算法名称，字符串类型。
        :return: 包含节点嵌入向量的 numpy 数组和节点 ID 列表的元组。
        """
        if algorithm not in self._node_embed_algorithms:
            raise ValueError(f"Node embedding algorithm {algorithm} not supported")
        return await self._node_embed_algorithms[algorithm]()

    async def _node2vec_embed(self):
        """
        node2vec 节点嵌入方法（未实现）。
        """
        pass

    def stable_largest_connected_component(graph: nx.Graph) -> nx.Graph:
        """
        返回图的最大连通分量，并以稳定的方式对节点和边进行排序。
        参考：https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        :param graph: 输入的 NetworkX 图对象。
        :return: 最大连通分量的图对象。
        """
        from graspologic.utils import largest_connected_component

        graph = graph.copy()
        graph = cast(nx.Graph, largest_connected_component(graph))
        node_mapping = {node: html.unescape(node.upper().strip()) for node in graph.nodes()}  # type: ignore
        graph = nx.relabel_nodes(graph, node_mapping)
        return NetworkXStorage._stabilize_graph(graph)

    async def persist(self, force):
        """
        将图持久化到 GraphML 文件。
        :param force: 是否强制写入，布尔类型。
        """
        return await self._persist(force)

    async def get_nodes(self):
        """
        获取图中的所有节点。
        :return: 包含图中所有节点的对象。
        """
        return self._graph.nodes()

    # TODO: remove to the basegraph class
    async def get_nodes_data(self):
        """
        获取图中所有节点的数据。
        :return: 包含所有节点数据的列表，每个元素为一个包含节点信息的字典。
        """
        node_list = list(self._graph.nodes())

        async def get_node_data(node_id):
            node_data = await self.get_node(node_id)
            node_data.setdefault("description", "")
            node_data.setdefault("entity_type", "")
            content_parts = []
            content_parts.append(node_data["entity_name"])

            if node_data["entity_type"]:
                content_parts.append(f"{node_data['entity_type']}")

            if node_data["description"]:
                content_parts.append(f"{node_data['description']}")

            node_data["content"] = ": ".join(content_parts) if content_parts else ""

            return node_data

        nodes = await asyncio.gather(*[get_node_data(node) for node in node_list])

        return nodes

    async def get_edges_data(self, need_content=True):
        """
        获取图中所有边的数据。
        :param need_content: 是否需要计算边的内容，布尔类型，默认为 True。
        :return: 包含所有边数据的列表，每个元素为一个包含边信息的字典。
        """
        edge_list = list(self._graph.edges())
        edges = []

        async def get_edge_data(edge_id):
            edge_data = await self.get_edge(edge_id[0], edge_id[1])
            if need_content:
                description = edge_data.get("description", "")
                relation_name = edge_data.get("relation_name", "")
                keywords = edge_data.get("keywords", "")
                if relation_name != "":
                    edge_data["content"] = relation_name
                else:
                    edge_data["content"] = "{keywords} {src_id} {tgt_id} {description}".format(
                        keywords=keywords, src_id=edge_data["src_id"], tgt_id=edge_data["tgt_id"],
                        description=description)
            edges.append(edge_data)

        await asyncio.gather(*[get_edge_data(edge) for edge in edge_list])
        return edges

    async def get_subgraph_from_same_chunk(self):
        """
        从相同块中获取子图。
        :return: 包含子图信息的列表，每个元素为一个字典，包含源 ID 和子图内容。
        """
        # origin_nodes = await self.get_nodes_data() # list[dict]
        from Core.Common.Constants import GRAPH_FIELD_SEP
        origin_edges = await self.get_edges_data()  # list[dict]

        from collections import defaultdict
        # chunk_to_metagraph_nodes = defaultdict(list)  # {"chunk_id": [node1, node2,...]}
        chunk_to_metagraph_edges = defaultdict(list)  # {"chunk_id": [edge1, edge2,...]}
        # for node in origin_nodes:
        #     chunk_to_metagraph_nodes[node['source_id']].append(node)
        for edge in origin_edges:
            chunk_to_metagraph_edges[edge["source_id"]].append(edge)

        subgraphs = []
        async def get_subgraph_data(key, value):
            subgraph_context = ""
            for ed in value:
                seperated_edge = ed["relation_name"].split(GRAPH_FIELD_SEP)
                tmp = tuple(map(lambda x: ed['src_id'] + " " + x + " " + ed["tgt_id"], seperated_edge))
                tmp = "; ".join(tmp)
                subgraph_context += tmp
                subgraph_context += "; "
            subgraphs.append({"source_id": key, "content": subgraph_context})

        await asyncio.gather(*[get_subgraph_data(key, value) for key, value in chunk_to_metagraph_edges.items()])

        return subgraphs

    async def get_stable_largest_cc(self):
        """
        获取图的稳定最大连通分量。
        :return: 稳定最大连通分量的图对象。
        """
        return NetworkXStorage.stable_largest_connected_component(self._graph)

    async def cluster_data_to_subgraphs(self, cluster_data):
        """
        将聚类数据添加到子图中。
        :param cluster_data: 聚类数据。
        """
        await self._cluster_data_to_subgraphs(cluster_data)

    async def get_community_schema(self):
        """
        获取图的社区模式。
        :return: 包含社区模式信息的字典，键为社区 ID，值为 LeidenInfo 实例。
        """
        max_num_ids = 0
        levels = defaultdict(set)
        _schemas: dict[str, LeidenInfo] = defaultdict(LeidenInfo)
        for node_id, node_data in self._graph.nodes(data=True):
            if "clusters" not in node_data:
                continue
            clusters = json.loads(node_data["clusters"])
            this_node_edges = self._graph.edges(node_id)

            for cluster in clusters:
                level = cluster["level"]
                cluster_key = str(cluster["cluster"])
                levels[level].add(cluster_key)
                _schemas[cluster_key].level = level
                _schemas[cluster_key].title = f"Cluster {cluster_key}"
                _schemas[cluster_key].nodes.add(node_id)
                _schemas[cluster_key].edges.update(
                    [tuple(sorted(e)) for e in this_node_edges]
                )
                _schemas[cluster_key].chunk_ids.update(
                    node_data["source_id"].split(GRAPH_FIELD_SEP)
                )
                max_num_ids = max(max_num_ids, len(_schemas[cluster_key].chunk_ids))

        ordered_levels = sorted(levels.keys())
        for i, curr_level in enumerate(ordered_levels[:-1]):
            next_level = ordered_levels[i + 1]
            this_level_comms = levels[curr_level]
            next_level_comms = levels[next_level]
            # compute the sub-communities by nodes intersection
            for comm in this_level_comms:
                _schemas[comm].sub_communities = [
                    c
                    for c in next_level_comms
                    if _schemas[c].nodes.issubset(_schemas[comm].nodes)
                ]

        for _, v in _schemas.items():
            v.edges = list(v.edges)
            v.edges = [list(e) for e in v.edges]
            v.nodes = list(v.nodes)
            v.chunk_ids = list(v.chunk_ids)
            v.occurrence = len(v.chunk_ids) / max_num_ids
        return _schemas

    async def get_node_metadata(self) -> list[str]:
        """
        获取节点的元数据列表。
        :return: 包含节点元数据名称的列表，目前返回 ["entity_name"]。
        """
        return ["entity_name"]

    async def get_edge_metadata(self) -> list[str]:
        """
        获取边的元数据列表。
        :return: 包含边元数据名称的列表，目前返回 ["src_id", "tgt_id"]。
        """
        relation_metadata = ["src_id", "tgt_id"]
        return relation_metadata

    async def get_subgraph_metadata(self) -> list[str]:
        """
        获取子图的元数据列表。
        :return: 包含子图元数据名称的列表，目前返回 ["source_id"]。
        """
        return ["source_id"]

    def get_node_num(self):
        """
        获取图中节点的数量。
        :return: 图中节点的数量，整数类型。
        """
        return self._graph.number_of_nodes()

    def get_edge_num(self):
        """
        获取图中边的数量。
        :return: 图中边的数量，整数类型。
        """
        return self._graph.number_of_edges()

    async def nodes(self):
        """
        获取图中的所有节点。
        :return: 包含图中所有节点的对象。
        """
        return self._graph.nodes()

    async def edges(self):
        """
        获取图中的所有边。
        :return: 包含图中所有边的对象。
        """
        return self._graph.edges()

    async def neighbors(self, node_id):
        """
        获取指定节点的邻居节点。
        :param node_id: 要获取邻居的节点 ID，字符串类型。
        :return: 包含指定节点邻居节点的对象。
        """
        return self._graph.neighbors(node_id)

    def get_edge_index(self, src_id, tgt_id):
        """
        获取指定边在边列表中的索引。
        :param src_id: 边的源节点 ID，字符串类型。
        :param tgt_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回边在边列表中的索引；否则返回 -1。
        """
        if self.edge_list is None:
            self.edge_list = list(self._graph.edges())
        try:
            return self.edge_list.index((src_id, tgt_id))
        except ValueError:
            return -1

    async def get_induced_subgraph(self, nodes: list[str]):
        """
        获取由指定节点诱导的子图。
        :param nodes: 包含节点 ID 的列表，字符串类型的列表。
        :return: 由指定节点诱导的子图对象。
        """
        return self._graph.subgraph(nodes)

    async def get_node_index(self, node_id):
        """
        获取指定节点在节点列表中的索引。
        :param node_id: 要获取索引的节点 ID，字符串类型。
        :return: 如果节点存在，返回节点在节点列表中的索引；否则记录错误信息。
        """
        if self.node_list is None:
            self.node_list = list(self._graph.nodes())
        try:
            return self.node_list.index(node_id)
        except ValueError:
            logger.error(f"Node {node_id} not in graph")

    async def get_node_by_index(self, index):
        """
        根据索引获取节点。
        :param index: 节点的索引，整数类型。
        :return: 如果索引有效，返回对应的节点；否则根据节点列表获取节点。
        """
        if self.node_list is None:
            self.node_list = list(self._graph.nodes())
        return await self.get_node(self.node_list[index])

    async def get_edge_by_index(self, index):
        """
        根据索引获取边。
        :param index: 边的索引，整数类型。
        :return: 如果索引有效，返回对应的边；否则根据边列表获取边。
        """
        if self.edge_list is None:
            self.edge_list = list(self._graph.edges())

        return await self.get_edge(self.edge_list[index][0], self.edge_list[index][1])

    async def find_k_hop_neighbors(self, start_node: str, k: int) -> set:
        """
        查找指定节点的 k 跳邻居节点。
        :param start_node: 起始节点的 ID，字符串类型。
        :param k: 跳数，整数类型，必须大于 1。
        :return: 包含 k 跳邻居节点（包括起始节点）的集合。
        """
        if k < 1:
            raise ValueError("K-hop neighbours value must greater than 1.")

        visited = set()
        current_level = {start_node}

        for _ in range(k):
            next_level = set()  # 下一层的节点
            for node in current_level:
                neighbors = set(await self.neighbors(node))
                next_level.update(neighbors - visited)
            visited.update(next_level)
            current_level = next_level

        return current_level

    async def find_k_hop_neighbors_batch(self, start_nodes: list[str], k: int) -> set:
        """
        批量查找多个起始节点的 k 跳邻居节点。
        :param start_nodes: 起始节点 ID 的列表，字符串类型的列表。
        :param k: 跳数，整数类型，必须大于 1。
        :return: 包含所有起始节点的 k 跳邻居节点的集合。
        """
        nodes_set_list = await asyncio.gather(
            *[self.find_k_hop_neighbors(node, k) for node in start_nodes]
        )
        nodes_list = []
        for node_set in nodes_set_list:
            nodes_list.extend(list(node_set))
        return set(nodes_list)

    async def get_edge_relation_name(self, source_node_id: str, target_node_id: str):
        """
        获取指定边的关系名称。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回边的关系名称；否则返回 None。
        """
        edge_data = self._graph.edges.get((source_node_id, target_node_id))
        return edge_data.get("relation_name") if edge_data is not None else None

    async def get_edge_relation_name_batch(self, edges: list[tuple[str, str]]):
        """
        批量获取多条边的关系名称。
        :param edges: 边的元组列表，每个元组包含源节点 ID 和目标节点 ID。
        :return: 包含每条边关系名称的列表。
        """
        relations = await asyncio.gather(
            *[self.get_edge_relation_name(edge[0], edge[1]) for edge in edges]
        )
        return relations

    async def get_one_path(self, start: str, cand: list[str], cutoff: int = 5):
        """
        在图中查找从起始节点到候选节点列表中某一节点的一条路径。
        :param start: 起始节点的 ID，字符串类型。
        :param cand: 候选节点 ID 的列表，字符串类型的列表。
        :param cutoff: 路径搜索的最大深度，整数类型，默认为 5。
        :return: 如果找到路径，返回目标节点 ID 和路径列表；否则返回 None。
        """
        pred, dist = nx.dijkstra_predecessor_and_distance(self._graph, source=start, cutoff=cutoff, weight=None)
        end = None
        for node, dis in dist.items():
            if (node in cand) and (end is None or dis < dist[end]): end = node
        if end is None: return None

        path = []
        cur = end
        while cur != start:
            path.append(await self.get_edge(pred[cur][0], cur))
            cur = pred[cur][0]
        return end, path[::-1]

    async def get_paths_from_sources(self, start_nodes: list[str], cutoff: int = 5) -> list[tuple[str, str, str]]:
        """
        从多个起始节点获取路径。
        :param start_nodes: 起始节点 ID 的列表，字符串类型的列表。
        :param cutoff: 路径搜索的最大深度，整数类型，默认为 5。
        :return: 包含路径的列表，每个路径由边信息组成。
        """
        cand = set(start_nodes)
        paths = []
        while len(cand) != 0:
            start = next(iter(cand))
            cand.remove(start)

            path_concat = []
            while True:
                result = await self.get_one_path(start, cand, cutoff)
                if result is None: break
                end, path = result
                path_concat.extend(path)
                cand.remove(end)

            if (len(path_concat)): paths.append(path_concat)

        return paths

    async def get_neighbors_from_sources(self, start_nodes: list[str]):
        """
        从多个起始节点获取邻居节点和相关边信息。
        :param start_nodes: 起始节点 ID 的列表，字符串类型的列表。
        :return: 包含邻居节点相关边信息的列表。
        """
        neighbor_list = []
        neighbor_list_cand = []
        for u in start_nodes:
            neis = [(await self.get_edge(e[0], e[1]))["tgt_id"] for e in await self.get_node_edges(u)]
            neighbor_list.extend([(await self.get_edge(e[0], e[1])) for e in await self.get_node_edges(u)])

            while neis != []:
                inter = list(set(neis) & set(start_nodes))
                new_neis = []

                if len(inter) != 0:
                    for v in inter:
                        new_neis.extend(
                            [(await self.get_edge(e[0], e[1]))["tgt_id"] for e in await self.get_node_edges(v)])
                        neighbor_list_cand.extend(
                            [(await self.get_edge(e[0], e[1])) for e in await self.get_node_edges(v)])
                else:
                    for v in neis:
                        new_neis.extend(
                            [(await self.get_edge(e[0], e[1]))["tgt_id"] for e in await self.get_node_edges(v)])
                        neighbor_list_cand.extend(
                            [(await self.get_edge(e[0], e[1])) for e in await self.get_node_edges(v)])
                if len(neighbor_list_cand) > 10:
                    break
                neis = new_neis
        if len(neighbor_list) <= 5:
            neighbor_list.extend(neighbor_list_cand)
        return neighbor_list

    def clear(self):
        """
        清空图数据。
        将图对象重置为一个空的 NetworkX 图。
        """
        self._graph = nx.Graph()