import asyncio
# 从abc模块导入ABC和abstractmethod，用于定义抽象基类和抽象方法
from abc import ABC, abstractmethod
# 从自定义模块Core.Retriever.MixRetriever中导入MixRetriever类，可能用于检索相关上下文
from Core.Retriever.MixRetriever import MixRetriever
# 从typing模块导入Any类型，用于表示任意类型
from typing import Any
# 从自定义模块Core.Prompt中导入GraphPrompt和QueryPrompt类，可能包含各种提示模板
from Core.Prompt import GraphPrompt, QueryPrompt
# 从自定义模块Core.Common.Utils中导入多个工具函数，用于字符串处理、JSON解析、列表截断和列表转换等操作
from Core.Common.Utils import clean_str, prase_json_from_response, truncate_list_by_token_size, \
    list_to_quoted_csv_string
# 从自定义模块Core.Common.Logger中导入日志记录器，用于记录程序运行过程中的信息和错误
from Core.Common.Logger import logger


class BaseQuery(ABC):
    """
    抽象基类，定义查询操作的基本结构和方法
    """
    def __init__(self, config, retriever_context):
        """
        初始化BaseQuery类的实例
        :param config: 配置对象，包含查询的相关配置信息
        :param retriever_context: 检索器上下文，用于初始化MixRetriever类的实例
        """
        # 初始化MixRetriever类的实例，用于检索相关上下文
        self._retriever = MixRetriever(retriever_context)
        # 保存配置对象
        self.config = config
        # 保存LLM（大语言模型）实例，用于与模型进行交互
        self.llm = self._retriever.llm

    @abstractmethod
    async def _retrieve_relevant_contexts(self, **kwargs):
        """
        抽象方法，用于检索与查询相关的上下文
        :param kwargs: 可变关键字参数，用于传递查询相关的信息
        :return: 与查询相关的上下文
        """
        pass

    async def query(self, query):
        """
        执行查询操作，根据配置的查询类型调用相应的生成方法
        :param query: 查询内容
        :return: 查询结果
        """
        # 调用_retrieve_relevant_contexts方法检索与查询相关的上下文
        context = await self._retrieve_relevant_contexts(query=query)
        response = None
        if self.config.query_type == "summary":
            # 如果查询类型为"summary"，调用generation_summary方法生成摘要
            response = await self.generation_summary(query, context)
        elif self.config.query_type == "qa":
            # 如果查询类型为"qa"，调用generation_qa方法生成问答结果
            response = await self.generation_qa(query, context)
        else:
            # 如果查询类型无效，记录错误信息
            logger.error("Invalid query type")
        #self.graph_instance=graph_instance
        return response

    @abstractmethod
    async def generation_summary(self, query, context):
        """
        抽象方法，用于生成查询的摘要
        :param query: 查询内容
        :param context: 与查询相关的上下文
        :return: 生成的摘要
        """
        pass

    @abstractmethod
    async def generation_qa(self, query, context):
        """
        抽象方法，用于生成查询的问答结果
        :param query: 查询内容
        :param context: 与查询相关的上下文
        :return: 生成的问答结果
        """
        pass

    async def extract_query_entities(self, query):
        """
        从查询中提取命名实体
        :param query: 查询内容
        :return: 提取的命名实体列表
        """
        entities = []
        try:
            # 使用GraphPrompt.NER提示模板格式化查询内容
            ner_messages = GraphPrompt.NER.format(user_input=query)
            # 调用LLM的aask方法获取响应内容
            response_content = await self.llm.aask(ner_messages)
            # 解析响应内容为JSON格式
            entities = prase_json_from_response(response_content)
            if 'named_entities' not in entities:
                # 如果JSON数据中不包含'named_entities'字段，将实体列表置为空
                entities = []
            else:
                # 提取'named_entities'字段的值
                entities = entities['named_entities']
            # 对每个实体进行字符串清理操作
            entities = [clean_str(p) for p in entities]
        except Exception as e:
            # 如果出现异常，记录错误信息
            logger.error('Error in Retrieval NER: {}'.format(e))
        return entities

    async def extract_query_keywords(self, query, mode="low"):
        """
        从查询中提取关键词
        :param query: 查询内容
        :param mode: 关键词提取模式，可选值为"low"、"high"、"hybrid"
        :return: 提取的关键词
        """
        # 使用QueryPrompt.KEYWORDS_EXTRACTION提示模板格式化查询内容
        kw_prompt = QueryPrompt.KEYWORDS_EXTRACTION.format(query=query)
        # 调用LLM的aask方法获取响应结果
        result = await self.llm.aask(kw_prompt)
        keywords = None
        # 解析响应结果为JSON格式
        keywords_data = prase_json_from_response(result)
        if mode == "low":
            # 如果模式为"low"，提取低级别关键词并以逗号连接成字符串
            keywords = keywords_data.get("low_level_keywords", [])
            keywords = ", ".join(keywords)
        elif mode == "high":
            # 如果模式为"high"，提取高级别关键词并以逗号连接成字符串
            keywords = keywords_data.get("high_level_keywords", [])
            keywords = ", ".join(keywords)
        elif mode == "hybrid":
            # 如果模式为"hybrid"，提取低级别和高级别关键词并组成列表
            low_level = keywords_data.get("low_level_keywords", [])
            high_level = keywords_data.get("high_level_keywords", [])
            keywords = [low_level, high_level]
        return keywords

    async def _map_global_communities(
            self,
            query: str,
            communities_data
    ):
        """
        对全局社区数据进行映射处理
        :param query: 查询内容
        :param communities_data: 社区数据列表
        :return: 处理后的响应列表
        """
        # TODO: support other type of context filter
        community_groups = []
        while len(communities_data):
            # 对社区数据列表进行截断处理，确保每个组的令牌数量不超过配置的最大值
            this_group = truncate_list_by_token_size(
                communities_data,
                key=lambda x: x["report_string"],
                max_token_size=self.config.global_max_token_for_community_report,
            )
            # 将截断后的组添加到社区组列表中
            community_groups.append(this_group)
            # 移除已处理的社区数据
            communities_data = communities_data[len(this_group):]

        async def _process(community_truncated_datas: list[Any]) -> dict:
            """
            异步处理每个社区组的数据
            :param community_truncated_datas: 截断后的社区数据列表
            :return: 处理后的响应数据
            """
            communities_section_list = [["id", "content", "rating", "importance"]]
            for i, c in enumerate(community_truncated_datas):
                # 构建社区信息列表
                communities_section_list.append(
                    [
                        i,
                        c["report_string"],
                        c["report_json"].get("rating", 0),
                        c['community_info']['occurrence'],
                    ]
                )
            # 将社区信息列表转换为带引号的CSV字符串
            community_context = list_to_quoted_csv_string(communities_section_list)
            # 使用QueryPrompt.GLOBAL_MAP_RAG_POINTS提示模板格式化社区上下文信息
            sys_prompt_temp = QueryPrompt.GLOBAL_MAP_RAG_POINTS
            sys_prompt = sys_prompt_temp.format(context_data=community_context)
            # 调用LLM的aask方法获取响应
            response = await self.llm.aask(
                query,
                system_msgs=[sys_prompt]
            )
            # 解析响应内容为JSON格式
            data = prase_json_from_response(response)
            # 提取JSON数据中的"points"字段的值
            return data.get("points", [])

        # 记录分组信息
        logger.info(f"Grouping to {len(community_groups)} groups for global search")
        # 异步并发处理所有社区组的数据
        responses = await asyncio.gather(*[_process(c) for c in community_groups])
        return responses