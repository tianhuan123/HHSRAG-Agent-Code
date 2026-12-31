from dataclasses import dataclass, asdict, field


@dataclass
class Entity:
    """
    用于表示实体的数据类。
    该类定义了实体的基本属性，可用于存储和管理实体相关的数据。
    """
    entity_name: str  # 实体的名称，作为实体的主键
    source_id: str  # 实体来源的唯一标识符，标识该节点派生自哪个源
    entity_type: str = field(default="")  # 实体的类型，默认为空字符串
    description: str = field(default="")  # 实体的描述信息，默认为空字符串

    @property
    def as_dict(self):
        """
        将 Entity 实例转换为字典。
        使用 dataclasses 模块的 asdict 函数将实例的属性转换为字典形式返回。
        :return: 包含 Entity 实例属性的字典。
        """
        return asdict(self)


@dataclass
class Relationship:
    """
    用于表示关系（边）的数据类。
    初始化一个 Relationship 对象，包含边的各种属性信息，可用于存储和管理图中边的相关数据。
    Args:
        src_id (str): 边左侧实体的名称。
        tgt_id (str): 边右侧实体的名称。
        source_id (str): 该边来源的唯一标识符。
        **kwargs: 额外的关键字参数，用于设置可选属性。
            - relation_name (str, optional): 关系的名称，默认为空字符串。
            - weight (float, optional): 边的权重，在 GraphRAG 和 LightRAG 中使用，默认为 0.0。
            - description (str, optional): 边的描述，在 GraphRAG 和 LightRAG 中使用，默认为空字符串。
            - keywords (str, optional): 与边相关的关键字，在 LightRAG 中使用，默认为空字符串。
            - rank (int, optional): 边的排名，在 LightRAG 中使用，默认为 0。
    """
    src_id: str  # 边左侧实体的名称
    tgt_id: str  # 边右侧实体的名称
    # (src_id, tgt_id) 作为一条边的主键
    source_id: str  # 该边来源的唯一标识符
    relation_name: str = field(default="")  # 关系的名称
    weight: float = field(default=0.0)  # 边的权重，在 GraphRAG 和 LightRAG 中使用
    description: str = field(default="")  # 边的描述，在 GraphRAG 和 LightRAG 中使用
    keywords: str = field(default="")  # 与边相关的关键字，在 LightRAG 中使用
    rank: int = field(default=0)  # 边的排名，在 LightRAG 中使用

    @property
    def as_dict(self):
        """
        将 Relationship 实例转换为字典。
        使用 dataclasses 模块的 asdict 函数将实例的属性转换为字典形式返回。
        :return: 包含 Relationship 实例属性的字典。
        """
        return asdict(self)