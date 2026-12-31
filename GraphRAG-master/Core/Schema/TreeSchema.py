from typing import List, Set, Optional

class TreeNode:
    def __init__(
        self,
        text: str,
        index: int,
        children: Optional[Set[int]] = None,
        embedding=None,
        layer: int = 0,
        chunk_key:str = None
    ):
        """
        TreeNode 节点类
        :param text: 节点文本
        :param index: 节点唯一索引
        :param children: 子节点索引集合
        :param embedding: 节点嵌入向量
        :param layer: 节点所在层
        """
        self.text = text
        self.index = index
        self.children: Set[int] = children or set()
        self.embedding = embedding
        self.layer = layer
        self.neighbors: Set[int] = set()  # MVCL边权增强时用
        self.chunk_key = chunk_key

    def __repr__(self):
        return f"TreeNode(index={self.index}, layer={self.layer}, text={self.text[:20]}...)"

class TreeSchema:
    def __init__(
        self,
        all_nodes: Optional[List[TreeNode]] = None,
        layer_to_nodes: Optional[List[List[TreeNode]]] = None
    ):
        """
        TreeSchema 树结构类
        :param all_nodes: 树中所有节点列表
        :param layer_to_nodes: 按层存储节点列表，每层是 List[TreeNode]
        """
        self.all_nodes: List[TreeNode] = all_nodes or []
        self.layer_to_nodes: List[List[TreeNode]] = layer_to_nodes or []

    @property
    def num_layers(self) -> int:
        return len(self.layer_to_nodes)

    @property
    def num_nodes(self) -> int:
        return len(self.all_nodes)

    @property
    def leaf_nodes(self) -> Optional[List[TreeNode]]:
        if self.num_layers == 0:
            return None
        return self.layer_to_nodes[0]

    @property
    def root_nodes(self) -> Optional[List[TreeNode]]:
        if self.num_layers == 0:
            return None
        return self.layer_to_nodes[-1]

    def add_layer(self, nodes: Optional[List[TreeNode]] = None):
        """
        增加一层节点
        :param nodes: 可选节点列表
        """
        self.layer_to_nodes.append(nodes or [])

    def add_node(self, node: TreeNode):
        """
        添加节点到树中
        """
        self.all_nodes.append(node)
        while len(self.layer_to_nodes) <= node.layer:
            self.layer_to_nodes.append([])
        self.layer_to_nodes[node.layer].append(node)

    def get_layer(self, layer: int) -> List[TreeNode]:
        if 0 <= layer < self.num_layers:
            return self.layer_to_nodes[layer]
        return []

    @property
    def num_leaf_nodes(self) -> int:
        return len(self.leaf_nodes) if self.leaf_nodes else 0



