"""
Query Factory.
该模块定义了一个查询工厂类，用于根据不同的查询类型创建相应的查询对象。
"""
from Core.Query.BaseQuery import BaseQuery
from Core.Query.BasicQuery import BasicQuery
from Core.Query.HhsQuery import HhsQuery

class QueryFactory:
    def __init__(self):
        # 定义一个字典，将查询类型名称映射到对应的创建方法
        self.creators = {
            "basic": self._create_base_query,
            "hhs_query": self._create_hhs_query,
        }

    def get_query(self, name, config, retriever, graph_instance) -> BaseQuery:
        """
        根据给定的查询类型名称、配置和检索器，创建并返回相应的查询对象。
        :param name: 查询类型名称，字符串类型，必须是 self.creators 字典中的键之一。
        :param config: 配置对象，用于传递查询相关的配置信息。
        :param retriever: 检索器对象，用于进行数据检索操作。
        :param graph_instance: 图实例属性。
        :return: 对应的查询对象，继承自 BaseQuery 类。
        """
        return self.creators[name](config, retriever, graph_instance)

    @staticmethod
    def _create_base_query(config, retriever, graph_instance):
        """
        创建一个 BasicQuery 对象。
        :param config: 配置对象。
        :param retriever: 检索器对象。
        :param graph_instance: 图实例属性。
        :return: BasicQuery 对象。
        """
        return BasicQuery(config, retriever, graph_instance)


    @staticmethod
    def _create_hhs_query(config, retriever, graph_instance):
        """
        创建一个 MvclQuery 对象。
        :param config: 配置对象。
        :param retriever: 检索器对象。
        :param graph_instance: 图实例属性。
        :return: DalkQuery 对象。
        """

        return HhsQuery(config, retriever, graph_instance)




# 创建 QueryFactory 实例并调用其 get_query 方法，返回一个创建查询对象的函数
get_query = QueryFactory().get_query