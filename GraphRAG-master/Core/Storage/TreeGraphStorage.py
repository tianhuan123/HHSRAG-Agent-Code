from Core.Storage.BaseGraphStorage import BaseGraphStorage
from Core.Schema.TreeSchema import TreeNode, TreeSchema
from Core.Common.Logger import logger

from typing import Dict, Any

import os
import pickle


class TreeGraphStorage(BaseGraphStorage):
    """
    继承自 BaseGraphStorage 的树形图存储类，用于管理和操作树形图数据。
    该类使用 pickle 序列化和反序列化树形图数据到文件中，提供了树形图的加载、持久化、节点操作等功能。
    """
    def __init__(self):
        """
        初始化 TreeGraphStorage 类的实例。
        调用父类的初始化方法，并初始化树形图对象。
        """
        super().__init__()
        self._tree = TreeSchema(all_nodes=[], layer_to_nodes=[])
        # Storage 层维护自己的 edges （不放 TreeSchema 内）
        self.edges: Dict[str, list] = {}

    name: str = "tree_data.pkl"
    """存储树形图数据的文件名称。"""
    _tree: TreeSchema = TreeSchema(all_nodes=[], layer_to_nodes=[])
    """存储的树形图对象，初始化为 TreeSchema 实例。"""

    def clear(self):
        """
        清空树形图数据。
        将树形图对象重置为一个新的 TreeSchema 实例。
        """
        self._tree = TreeSchema(all_nodes=[], layer_to_nodes=[])
        self.edges = {}

    async def _persist(self, force):
        """
        将树形图数据持久化到文件中（内部方法）。
        :param force: 是否强制写入，布尔类型。
        """
        if os.path.exists(self.tree_pkl_file) and not force:
            return

        logger.info(f"Writing graph into {self.tree_pkl_file}")

        data = {
            "tree": self._tree,
            "edges": self.edges,
        }

        with open(self.tree_pkl_file, "wb") as file:
            pickle.dump(data, file)
        # if (os.path.exists(self.tree_pkl_file) and not force):
        #     return
        # logger.info(f"Writing graph into {self.tree_pkl_file}")
        # TreeGraphStorage.write_tree_graph(self.tree, self.tree_pkl_file)

    @staticmethod
    def write_tree_graph(tree, tree_pkl_file):
        """
        静态方法，将树形图对象写入指定的 pickle 文件。
        :param tree: 要写入的树形图对象。
        :param tree_pkl_file: 目标 pickle 文件的路径。
        """
        with open(tree_pkl_file, "wb") as file:
            pickle.dump(tree, file)

    async def load_tree_graph(self, force) -> bool:
        """
        从指定的 pickle 文件加载树形图数据。
        :param force: 是否强制重建树形图，布尔类型。
        :return: 如果成功加载树形图，返回 True；否则返回 False。
        """
        # 尝试从指定的 pkl 文件加载树形图
        logger.info(f"Attempting to load the tree from: {self.tree_pkl_file}")
        if not os.path.exists(self.tree_pkl_file):
            logger.info("Pkl file does not exist!")
            return False

        try:
            with open(self.tree_pkl_file, "rb") as file:
                data = pickle.load(file)

            # 兼容旧格式：只有 tree，没有 edges
            if isinstance(data, dict) and "tree" in data:
                self._tree = data["tree"]
                self.edges = data.get("edges", {})
            else:
                self._tree = data
                self.edges = {}

            logger.info(
                f"Successfully loaded tree: {len(self._tree.all_nodes)} nodes, {self._tree.num_layers} layers"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to load tree: {e}")
            return False
        # if os.path.exists(self.tree_pkl_file):
        #     try:
        #         with open(self.tree_pkl_file, "rb") as file:
        #             self._tree = pickle.load(file)
        #             # 兼容旧的 tree pickle：确保 edges 字段存在
        #             if not hasattr(self._tree, "edges") or self._tree.edges is None:
        #                 self._tree.edges = {}
        #         logger.info(
        #             f"Successfully loaded tree from: {self.tree_pkl_file} with {len(self._tree.all_nodes)} nodes and {self._tree.num_layers} layers"
        #         )
        #         return True
        #     except Exception as e:
        #         logger.error(
        #             f"Failed to load tree from: {self.tree_pkl_file} with {e}! Need to re-build the tree."
        #         )
        #         return False
        # else:
        #     # Pkl 文件不存在；需要从头构建树形图
        #     logger.info("Pkl file does not exist! Need to build the tree from scratch.")
        #     return False

    async def write_tree_leaves(self):
        """
        将树形图的叶子节点数据写入指定的 pickle 文件。
        """
        TreeGraphStorage.write_tree_graph(tree=self.tree, tree_pkl_file=self.tree_leaves_pkl_file)

    async def load_tree_graph_from_leaves(self, force=False) -> bool:
        """
        从指定的 pickle 文件加载树形图的叶子节点数据。
        :param force: 是否强制重建树形图，布尔类型，默认为 False。
        :return: 如果成功加载树形图的叶子节点数据，返回 True；否则返回 False。
        """
        # 尝试从指定的 pkl 文件加载树形图的叶子节点
        logger.info(f"Attempting to load the tree leaves from: {self.tree_leaves_pkl_file}")
        if os.path.exists(self.tree_leaves_pkl_file):
            try:
                with open(self.tree_leaves_pkl_file, "rb") as file:
                    self._tree = pickle.load(file)
                    if not hasattr(self._tree, "edges") or self._tree.edges is None:
                        self._tree.edges = {}
                logger.info(
                    f"Successfully loaded tree from: {self.tree_leaves_pkl_file} with {len(self._tree.leaf_nodes)} leaves"
                )
                return True
            except Exception as e:
                logger.error(
                    f"Failed to load tree from: {self.tree_leaves_pkl_file} with {e}! Need to re-build the tree."
                )
                return False
        else:
            # Pkl 文件不存在；需要从头构建树形图
            logger.info("Pkl file does not exist! Need to build the tree from scratch.")
            return False

    @property
    def tree(self):
        """
        获取存储的树形图对象。
        :return: 树形图对象。
        """
        return self._tree

    @property
    def tree_pkl_file(self):
        """
        获取存储树形图数据的 pickle 文件的路径。
        :return: pickle 文件的路径，字符串类型。
        """
        assert self.namespace is not None
        return self.namespace.get_save_path(self.name)

    @property
    def tree_leaves_pkl_file(self):
        """
        获取存储树形图叶子节点数据的 pickle 文件的路径。
        该路径是在存储树形图数据的文件路径基础上添加 '_leaves' 后缀得到的。
        :return: 存储树形图叶子节点数据的 pickle 文件的路径，字符串类型。
        """
        assert self.namespace is not None
        path = self.tree_pkl_file
        name, extension = os.path.splitext(path)
        path = name + "_leaves" + extension
        return path

    @property
    def root_nodes(self):
        """
        获取树形图的根节点。
        :return: 树形图的根节点。
        """
        return self.tree.root_nodes

    @property
    def leaf_nodes(self):
        """
        获取树形图的叶子节点。
        :return: 树形图的叶子节点。
        """
        return self.tree.leaf_nodes

    @property
    def num_layers(self):
        """
        获取树形图的层数。
        :return: 树形图的层数，整数类型。
        """
        return self.tree.num_layers

    @property
    def num_nodes(self):
        """
        获取树形图的节点数量。
        :return: 树形图的节点数量，整数类型。
        """
        return self.tree.num_nodes

    def add_layer(self):
        """
        为树形图添加一层。
        如果当前层数为 0，则初始化层到节点的映射和所有节点列表。
        然后在层到节点的映射中添加一个空列表表示新的一层。
        """
        if self.num_layers == 0:
            self._tree.layer_to_nodes = []
            self._tree.all_nodes = []
        self._tree.layer_to_nodes.append([])

    def get_layer(self, layer: int):
        """
        获取树形图指定层的节点列表。
        :param layer: 要获取的层的索引，整数类型。
        :return: 指定层的节点列表。
        """
        return self._tree.layer_to_nodes[layer]

    def add_node(self, node: TreeNode):
        """兼容 add_node 调用"""
        # 避免重复添加
        if node.index >= len(self._tree.all_nodes):
            self._tree.all_nodes.append(node)
        else:
            self._tree.all_nodes[node.index] = node

        while len(self._tree.layer_to_nodes) <= node.layer:
            self._tree.layer_to_nodes.append([])

        if node not in self._tree.layer_to_nodes[node.layer]:
            self._tree.layer_to_nodes[node.layer].append(node)

    def upsert_node(self, node_id: int, node_data: dict):
        # 新建节点或更新已有节点
        layer = node_data.get("layer", 0)
        node = TreeNode(
            index=node_id,
            text=node_data.get("text", ""),
            children=node_data.get("children", set()),
            embedding=node_data.get("embedding", None),
            layer=layer,
            chunk_key = node_data.get("chunk_key"),
        )
        #node.chunk_key =node_data.get("chunk_key", None)
        node.mvcl_fused = node_data.get("mvcl_fused")
        node.mvcl_struct = node_data.get("mvcl_struct")
        node.mvcl_semantic = node_data.get("mvcl_semantic")
        self.add_node(node)
        return node

    # def upsert_node(self, node_id: int, node_data: Dict[str, Any]):
    #     """
    #     插入或更新树形图中的节点。
    #     根据节点数据创建一个 TreeNode 实例，并将其添加到指定层和所有节点列表中。
    #     :param node_id: 节点的 ID，整数类型。
    #     :param node_data: 包含节点数据的字典，应包含 'text'、'children'、'embedding' 和 'layer' 字段。
    #     """
    #     node = TreeNode(index=node_id, text=node_data['text'], children=node_data['children'],
    #                     embedding=node_data['embedding'])
    #     layer = node_data['layer']
    #     self._tree.layer_to_nodes[layer].append(node)
    #     self._tree.all_nodes.append(node)
    #     return

    async def load_graph(self, force: bool = False) -> bool:
        """
        加载树形图数据。
        调用 load_tree_graph 方法加载树形图数据。
        :param force: 是否强制重建树形图，布尔类型，默认为 False。
        :return: 如果成功加载树形图，返回 True；否则返回 False。
        """
        return await self.load_tree_graph(force)

    async def persist(self, force):
        """
        将树形图数据持久化到文件中。
        调用 _persist 方法将树形图数据持久化到文件中。
        :param force: 是否强制写入，布尔类型。
        """
        return await self._persist(force)

    async def get_nodes_data(self):
        """
        获取树形图中所有节点的数据。
        返回一个列表，每个元素是一个字典，包含节点的内容和索引。
        :return: 包含所有节点数据的列表。
        """
        return [{"content": node.text, "index": node.index} for node in self._tree.all_nodes]
        #return [{"content": node.text, "index": node.index} for node in self.tree.all_nodes]

    async def get_diy_nodes_data(self):
        return [vars(node) for node in self.tree.all_nodes]

    async def get_node_metadata(self):
        """
        获取节点的元数据列表。
        目前返回 ['index'] 作为节点的元数据。
        :return: 包含节点元数据名称的列表。
        """
        return ["index"]

    def get_node_num(self):
        """
        获取树形图的节点数量。
        调用 num_nodes 属性获取树形图的节点数量。
        :return: 树形图的节点数量，整数类型。
        """
        return self.num_nodes

    async def get_node(self, node_id):
        """
        获取指定 ID 的节点。
        根据节点 ID 从所有节点列表中获取对应的节点。
        :param node_id: 要获取的节点的 ID，整数类型。
        :return: 指定 ID 的节点。
        """
        return self._tree.all_nodes[int(node_id)]#类型

    @property
    def nodes(self):
        """
        获取树形图的所有节点。
        :return: 树形图的所有节点。
        """
        return self.tree.all_nodes

    async def neighbors(self, node):
        """
        获取指定节点的邻居节点。
        如果节点没有子节点，则返回空列表；否则返回子节点对应的 TreeNode 实例列表。
        :param node: 要获取邻居的节点，TreeNode 类型。
        :return: 包含指定节点邻居节点的列表。
        """
        if not node.children:
            return []
        else:
            return [self._tree.all_nodes[idx] for idx in node.children]
            #return [self.tree.all_nodes[node_idx] for node_idx in node.children]

    async def get_community_schema(self):
        """
        获取树形图的社区模式信息。
        由于树形图不支持社区模式，返回 None。
        :return: None。
        """
        return None

    # 树形图不支持该功能
    async def get_subgraph_metadata(self) -> list[str]:
        """
        获取子图的元数据列表。
        由于树形图不支持该功能，返回 None。
        :return: None。
        """
        return None
    # ---------- 新增边操作方法（放在类末尾或合适位置） ----------
    def _ensure_edge_list(self, node_id):
        k = str(node_id)
        if k not in self._tree.edges or self._tree.edges[k] is None:
            self._tree.edges[k] = []
        return self._tree.edges[k]

    def add_edge(self, u, v, metadata: Dict[str, Any] = None, bidirectional: bool = False):
        """
        添加边 (u -> v)；u,v 接受 int 或 str。 metadata 可选。
        若 bidirectional=True，同步添加 (v -> u)。
        """
        try:
            u = str(u)
            v = str(v)

            if u not in self.edges:
                self.edges[u] = []

            entry = (u, v) if metadata is None else (u, v, metadata)

            if entry not in self.edges[u]:
                self.edges[u].append(entry)

            if bidirectional:
                if v not in self.edges:
                    self.edges[v] = []
                entry2 = (v, u) if metadata is None else (v, u, metadata)
                if entry2 not in self.edges[v]:
                    self.edges[v].append(entry2)

        except Exception as e:
            logger.warning(f"[TreeGraphStorage] add_edge error: {e}")

    async def get_node_edges(self, node_id):
        """
        返回 node_id（int 或 str）的一跳边列表，格式与现有代码兼容：list of tuples (src, dst)（字符串形式）
        若无边，返回空列表（而不是抛异常）。
        """
        try:
            node_id = str(node_id)
            return self.edges.get(node_id, [])
        except Exception as e:
            logger.warning(f"get_node_edges error: {e}")
            return []

    def has_edge(self, u, v):
        k = str(u)
        kv = str(v)
        return any( (len(t) >= 2 and t[1] == kv) for t in self._tree.edges.get(k, []) )
