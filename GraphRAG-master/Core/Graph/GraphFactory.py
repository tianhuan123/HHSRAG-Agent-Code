"""
Graph Factory.
"""
from Core.Graph.BaseGraph import BaseGraph
from Core.Graph.TreeGraphHhs import TreeGraphHhs



# 定义图工厂类，用于根据配置创建不同类型的图对象
class GraphFactory:
    def __init__(self):
        # 初始化一个字典，将图类型的字符串映射到对应的创建方法
        self.creators = {
            "hhs_graph": self._crease_hhs_graph
        }

    # 根据配置信息获取图对象的方法
    def get_graph(self, config, **kwargs) -> BaseGraph:
        """Key is PersistType."""
        # 根据配置中的图类型字符串，调用对应的创建方法创建图对象
        return self.creators[config.graph.graph_type](config, **kwargs)

    # 静态方法，用于创建 hhg_graph 类型的图对象
    @staticmethod
    def _crease_hhs_graph(config, **kwargs):
        # 使用传入的配置信息和额外参数创建 TreeGraphMvcl 对象
        return TreeGraphHhs(
            config, **kwargs
        )


# 创建 GraphFactory 类的实例，并将其 get_graph 方法赋值给 get_graph 变量
# 这样可以直接调用 get_graph 函数来获取图对象，而无需每次都创建 GraphFactory 实例
get_graph = GraphFactory().get_graph