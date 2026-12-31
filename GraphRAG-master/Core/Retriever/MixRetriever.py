from Core.Common.Constants import Retriever
from Core.Retriever import *


class MixRetriever:
    def __init__(self, retriever_context):
        """
        初始化 MixRetriever 类。
        :param retriever_context: 包含检索器上下文信息的对象，例如配置和语言模型等。
        """
        self.context = retriever_context
        self.retrievers = {}
        self.mode_list = ["ppr", "vdb", "from_relation", "tf_df", "all", "by_neighbors", "link_entity", "get_all",
                          "from_relation_by_agent"]
        # 调用注册方法，初始化各种类型的检索器
        self.register_retrievers()

    def register_retrievers(self):
        """
        注册不同类型的检索器，将它们存储在 self.retrievers 字典中。
        每种检索器的初始化参数都来自于检索器上下文对象的字典表示。
        """
        self.retrievers[Retriever.ENTITY] = EntityRetriever(**self.context.as_dict)
        self.retrievers[Retriever.COMMUNITY] = CommunityRetriever(**self.context.as_dict)
        self.retrievers[Retriever.CHUNK] = ChunkRetriever(**self.context.as_dict)
        self.retrievers[Retriever.RELATION] = RelationshipRetriever(**self.context.as_dict)
        self.retrievers[Retriever.SUBGRAPH] = SubgraphRetriever(**self.context.as_dict)

    async def retrieve_relevant_content(self, type: Retriever, mode: str, **kwargs):
        """
        根据给定的检索器类型和模式，调用相应检索器的 retrieve_relevant_content 方法来检索相关内容。
        :param type: 检索器类型，取值为 Retriever 枚举中的成员，如 Retriever.ENTITY 等。
        :param mode: 检索模式，字符串类型。
        :param kwargs: 其他关键字参数，会传递给具体的检索器方法。
        :return: 检索到的相关内容，返回值的类型取决于具体的检索器和模式。
        """
        return await self.retrievers[type].retrieve_relevant_content(mode=mode, **kwargs)

    @property
    def llm(self):
        """
        获取存储在检索器上下文中的语言模型对象。
        :return: 语言模型对象。
        """
        return self.context.llm

    @property
    def config(self):
        """
        获取存储在检索器上下文中的配置对象。
        :return: 配置对象。
        """
        return self.context.config