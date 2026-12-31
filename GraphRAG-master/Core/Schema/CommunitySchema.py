from dataclasses import dataclass, field, asdict
from typing import Set, List


class CommunityReportsResult:
    """
    Community reports result class definition.
    社区报告结果类的定义，用于表示社区报告的结果数据结构。
    该类包含报告的字符串表示和 JSON 格式的数据。
    """
    report_string: str
    report_json: dict


@dataclass
class LeidenInfo:
    """
    LeidenInfo 数据类，用于存储与 Leiden 算法相关的社区信息。
    """
    level: str = field(default="")
    """
    社区的级别，字符串类型，默认值为空字符串。
    可以用于表示社区在层次结构中的位置或层级信息。
    """
    title: str = field(default="")
    """
    社区的标题，字符串类型，默认值为空字符串。
    用于标识或描述社区的名称或主题。
    """
    edges: Set[str] = field(default_factory=set)
    """
    社区中的边集合，集合中的元素为字符串类型，默认值为空集合。
    存储社区内节点之间的连接关系。
    """
    nodes: Set[str] = field(default_factory=set)
    """
    社区中的节点集合，集合中的元素为字符串类型，默认值为空集合。
    存储社区内的节点信息。
    """
    chunk_ids: Set[str] = field(default_factory=set)
    """
    社区中包含的文本块 ID 集合，集合中的元素为字符串类型，默认值为空集合。
    用于记录与该社区相关的文本块标识。
    """
    occurrence: float = field(default=0.0)
    """
    社区出现的频率或概率，浮点数类型，默认值为 0.0。
    可以用于衡量社区在数据集中的重要程度或出现的频繁程度。
    """
    sub_communities: List[str] = field(default_factory=list)
    """
    子社区名称列表，列表中的元素为字符串类型，默认值为空列表。
    用于存储该社区所包含的子社区的名称。
    """

    @property
    def as_dict(self):
        """
        将 LeidenInfo 实例转换为字典。
        使用 dataclasses 模块的 asdict 函数将实例的属性转换为字典形式返回。
        :return: 包含 LeidenInfo 实例属性的字典。
        """
        return asdict(self)