import numpy as np
from typing import  Union

from Core.Storage.BaseStorage import BaseStorage


class BaseGraphStorage(BaseStorage):
    """
    基础图存储类，继承自 BaseStorage 类。
    该类作为其他具体图存储实现类的基类，定义了图存储操作的一系列抽象方法，
    用于规范对图的节点、边的各种操作以及图的聚类、节点嵌入和持久化等功能。
    """

    async def has_node(self, node_id: str) -> bool:
        """
        异步检查图中是否存在指定节点。
        具体的实现类需要重写该方法来实现检查节点存在性的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param node_id: 要检查的节点的 ID，字符串类型。
        :return: 如果节点存在返回 True，否则返回 False，但当前未实现。
        """
        raise NotImplementedError

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """
        异步检查图中是否存在指定的边（由源节点和目标节点确定）。
        具体的实现类需要重写该方法来实现检查边存在性的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在返回 True，否则返回 False，但当前未实现。
        """
        raise NotImplementedError

    async def node_degree(self, node_id: str) -> int:
        """
        异步获取指定节点的度数（与该节点相连的边的数量）。
        具体的实现类需要重写该方法来实现获取节点度数的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param node_id: 要获取度数的节点的 ID，字符串类型。
        :return: 节点的度数，整数类型，但当前未实现。
        """
        raise NotImplementedError

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """
        异步获取指定边的度数（该边的某种度量，具体含义取决于图的定义）。
        具体的实现类需要重写该方法来实现获取边度数的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param src_id: 边的源节点 ID，字符串类型。
        :param tgt_id: 边的目标节点 ID，字符串类型。
        :return: 边的度数，整数类型，但当前未实现。
        """
        raise NotImplementedError

    async def get_node(self, node_id: str) -> Union[dict, None]:
        """
        异步获取指定节点的信息。
        具体的实现类需要重写该方法来实现从存储中获取节点信息的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param node_id: 要获取信息的节点的 ID，字符串类型。
        :return: 如果节点存在，返回包含节点信息的字典；否则返回 None，但当前未实现。
        """
        raise NotImplementedError

    async def get_edge(
            self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        """
        异步获取指定边的信息。
        具体的实现类需要重写该方法来实现从存储中获取边信息的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :return: 如果边存在，返回包含边信息的字典；否则返回 None，但当前未实现。
        """
        raise NotImplementedError

    async def get_node_edges(
            self, source_node_id: str
    ) -> Union[list[tuple[str, str]], None]:
        """
        异步获取与指定节点相连的边的信息。
        具体的实现类需要重写该方法来实现获取节点边信息的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param source_node_id: 要获取边信息的节点的 ID，字符串类型。
        :return: 如果存在相连的边，返回包含边信息的元组列表（每个元组为源节点和目标节点的 ID）；否则返回 None，但当前未实现。
        """
        raise NotImplementedError

    async def upsert_node(self, node_id: str, node_data: dict[str, str]):
        """
        异步插入或更新指定节点的信息。
        具体的实现类需要重写该方法来实现插入或更新节点信息的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param node_id: 要插入或更新的节点的 ID，字符串类型。
        :param node_data: 包含节点信息的字典，键值对形式。
        """
        raise NotImplementedError

    async def upsert_edge(
            self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ):
        """
        异步插入或更新指定边的信息。
        具体的实现类需要重写该方法来实现插入或更新边信息的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param source_node_id: 边的源节点 ID，字符串类型。
        :param target_node_id: 边的目标节点 ID，字符串类型。
        :param edge_data: 包含边信息的字典，键值对形式。
        """
        raise NotImplementedError

    async def clustering(self, algorithm: str):
        """
        异步对图进行聚类操作。
        具体的实现类需要重写该方法来实现使用指定算法进行聚类的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param algorithm: 聚类算法的名称，字符串类型。
        """
        raise NotImplementedError

    # TODO: Support more community schema

    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:
        """
        异步对节点进行嵌入操作，返回节点嵌入向量和对应的节点 ID 列表。
        目前该方法抛出 NotImplementedError，并附带提示信息表示在 nano-graphrag 中未使用节点嵌入功能。
        具体的实现类如果要使用此功能需要重写该方法来实现节点嵌入的逻辑。
        :param algorithm: 节点嵌入算法的名称，字符串类型。
        :return: 包含节点嵌入向量的 numpy 数组和节点 ID 列表的元组，但当前未实现。
        """
        raise NotImplementedError("Node embedding is not used in nano-graphrag.")

    async def persist(self, force):
        """
        异步将图的状态持久化到存储介质。
        具体的实现类需要重写该方法来实现持久化的逻辑。
        目前该方法抛出 NotImplementedError，表示尚未实现。
        :param force: 一个布尔值或其他类型的参数，用于控制持久化操作的某些行为，具体含义取决于实现类。
        """
        raise NotImplementedError