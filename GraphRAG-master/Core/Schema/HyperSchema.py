# Core.Schema.HyperSchema

class HyperNode:
    def __init__(
        self,
        node_id: str,
        node_type: str,   # chunk / summary / entity / query
        text: str = None,
        layer: int = None,
        embedding = None,
        chunk_key: str = None
    ):
        self.id = node_id
        self.node_type = node_type
        self.text = text
        self.layer = layer
        self.embedding = embedding
        self.chunk_key = chunk_key

        # Structural membership
        self.hyperedges: set[str] = set()

    def __repr__(self):
        return f"HyperNode(id={self.id}, type={self.node_type})"


class HyperEdge:
    def __init__(
        self,
        edge_id: str,
        node_ids: list[str],
        edge_type: str,
        weight: float = 1.0,
        meta: dict = None
    ):
        self.id = edge_id
        self.nodes = set(node_ids)
        self.edge_type = edge_type
        self.weight = weight
        self.meta = meta or {}

    def __repr__(self):
        return (
            f"HyperEdge(id={self.id}, "
            f"type={self.edge_type}, "
            f"nodes={list(self.nodes)})"
        )
