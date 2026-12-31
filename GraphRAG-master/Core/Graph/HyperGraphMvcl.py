# HyperGraphMvcl.py

from typing import Dict, Set, List, Optional
import uuid

from Core.Schema.HyperSchema import HyperNode, HyperEdge


class HyperGraphMvcl:
    """
    HyperGraphMvcl：RAG 系统中的超图结构管理类

    职责（只做这些）：
    - 存储 HyperNode / HyperEdge
    - 维护 node–hyperedge 的关联索引
    - 提供结构查询接口（邻域、关联超边）

    不负责（明确不做）：
    - embedding 计算
    - 模型训练 / 对比学习
    - 欧氏 / 双曲几何运算
    """

    def __init__(self):
        # -----------------------------
        # 核心存储
        # -----------------------------
        self.nodes: Dict[str, HyperNode] = {}        # node_id -> HyperNode
        self.hyperedges: Dict[str, HyperEdge] = {}  # edge_id -> HyperEdge

        # -----------------------------
        # 结构索引（加速查询）
        # -----------------------------
        self.node2edges: Dict[str, Set[str]] = {}    # node_id -> set(edge_id)
        self.edge2nodes: Dict[str, Set[str]] = {}    # edge_id -> set(node_id)

    # =====================================================
    # 节点相关操作
    # =====================================================

    def add_node(self, node: HyperNode):
        """
        向超图中添加一个节点

        注意：
        - Graph 层不创建节点，只接收 Schema 层构造好的节点
        - 若节点已存在，则直接返回（幂等）
        """
        if node.id in self.nodes:
            return

        self.nodes[node.id] = node
        self.node2edges[node.id] = set()

    def has_node(self, node_id: str) -> bool:
        """判断节点是否存在"""
        return node_id in self.nodes

    def get_node(self, node_id: str) -> Optional[HyperNode]:
        """获取节点对象"""
        return self.nodes.get(node_id)

    # =====================================================
    # 超边相关操作
    # =====================================================

    def add_hyperedge(
        self,
        node_ids: List[str],
        edge_type: str,
        edge_id: Optional[str] = None,
        weight: float = 1.0,
        meta: Optional[dict] = None
    ) -> str:
        """
        创建并添加一条超边

        参数说明：
        - node_ids : 参与该超边的节点 ID 列表
        - edge_type: 超边类型（cooccur / cluster / topic / query 等）
        - edge_id  : 可选，若不提供则自动生成
        - weight   : 超边权重（后续可用于学习或排序）
        - meta     : 扩展信息（来源、query id、score 等）

        重要约束：
        - 所有 node_ids 对应的节点必须已存在
        - 合法性检查在 Graph 层完成，而不是 Schema 层
        """
        if edge_id is None:
            edge_id = f"he-{uuid.uuid4().hex}"

        # -------- 合法性检查 --------
        for nid in node_ids:
            if nid not in self.nodes:
                raise ValueError(
                    f"[HyperGraphMvcl] 节点 '{nid}' 不存在，"
                    f"无法创建超边 {edge_id}"
                )

        # -------- 创建超边对象 --------
        edge = HyperEdge(
            edge_id=edge_id,
            node_ids=node_ids,
            edge_type=edge_type,
            weight=weight,
            meta=meta
        )

        self.hyperedges[edge_id] = edge
        self.edge2nodes[edge_id] = set(node_ids)

        # -------- 更新 node <-> edge 关联 --------
        for nid in node_ids:
            self.node2edges[nid].add(edge_id)
            self.nodes[nid].hyperedges.add(edge_id)

        return edge_id

    def has_hyperedge(self, edge_id: str) -> bool:
        """判断超边是否存在"""
        return edge_id in self.hyperedges

    def get_hyperedge(self, edge_id: str) -> Optional[HyperEdge]:
        """获取超边对象"""
        return self.hyperedges.get(edge_id)

    # =====================================================
    # 结构查询接口（RAG 核心）
    # =====================================================

    def get_incident_hyperedges(
        self,
        node_id: str,
        edge_type: Optional[str] = None
    ) -> List[HyperEdge]:
        """
        获取与某节点关联的所有超边

        参数：
        - node_id   : 节点 ID
        - edge_type : 可选，仅返回指定类型的超边
        """
        if node_id not in self.node2edges:
            return []

        edge_ids = self.node2edges[node_id]

        if edge_type is None:
            return [self.hyperedges[eid] for eid in edge_ids]

        return [
            self.hyperedges[eid]
            for eid in edge_ids
            if self.hyperedges[eid].edge_type == edge_type
        ]

    def get_structural_neighbors(
        self,
        node_id: str,
        edge_type: Optional[str] = None
    ) -> Set[str]:
        """
        获取结构邻居节点（超图一跳）

        含义：
        - 与该节点处在同一条或多条超边中的其他节点

        这是对 TreeGraphMvcl 中 get_neighbors 的超图替代
        """
        neighbors: Set[str] = set()

        for edge in self.get_incident_hyperedges(node_id, edge_type):
            neighbors |= edge.nodes

        neighbors.discard(node_id)
        return neighbors

    # =====================================================
    # 调试 / 统计工具
    # =====================================================

    def summary(self) -> dict:
        """
        返回当前超图的统计信息（用于调试 / 日志）
        """
        return {
            "num_nodes": len(self.nodes),
            "num_hyperedges": len(self.hyperedges),
            "node_types": self._count_node_types(),
            "edge_types": self._count_edge_types(),
        }

    def _count_node_types(self) -> Dict[str, int]:
        counter: Dict[str, int] = {}
        for node in self.nodes.values():
            t = node.node_type
            counter[t] = counter.get(t, 0) + 1
        return counter

    def _count_edge_types(self) -> Dict[str, int]:
        counter: Dict[str, int] = {}
        for edge in self.hyperedges.values():
            t = edge.edge_type
            counter[t] = counter.get(t, 0) + 1
        return counter
