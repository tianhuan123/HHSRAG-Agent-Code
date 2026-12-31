from typing import List

from Core.Schema.EntityRelation import Entity, Relationship


class ERGraphSchema:
    """
    用于表示实体关系图（ER 图）模式的数据类。
    该类定义了实体关系图的基本结构，包含节点（实体）列表和边（关系）列表。
    可用于存储和管理实体关系图的相关数据，方便在程序中进行处理和操作。
    """
    nodes: List[Entity]
    """
    实体关系图中的节点列表，列表中的每个元素是一个 Entity 类的实例，
    表示图中的一个实体，包含实体的名称、来源 ID、类型和描述等信息。
    """
    edges: List[Relationship]
    """
    实体关系图中的边列表，列表中的每个元素是一个 Relationship 类的实例，
    表示图中的一条边（关系），包含边的源实体 ID、目标实体 ID、来源 ID、关系名称、
    权重、描述、关键字和排名等信息。
    """