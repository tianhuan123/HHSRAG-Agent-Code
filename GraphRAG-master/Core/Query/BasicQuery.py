from Core.Query.BaseQuery import BaseQuery
from Core.Common.Logger import logger
from Core.Common.Constants import Retriever
from Core.Common.Utils import list_to_quoted_csv_string, truncate_list_by_token_size, combine_contexts
from Core.Prompt import QueryPrompt


class BasicQuery(BaseQuery):
    def __init__(self, config, retriever_context):
        # 调用父类的构造函数，初始化配置和检索器上下文
        super().__init__(config, retriever_context)

    async def _retrieve_relevant_contexts(self, query):
        """
        检索与查询相关的上下文信息
        :param query: 用户的查询内容
        :return: 包含相关上下文信息的字符串
        """
        if self.config.tree_search:
            # 如果配置了树搜索，调用检索器的 retrieve_relevant_content 方法，用于 RAPTOR
            return await self._retriever.retrieve_relevant_content(seed=query, tree_node=True, type=Retriever.ENTITY,
                                                                   mode="vdb")

        # 初始化相关上下文变量
        entities_context, relations_context, text_units_context, communities_context = None, None, None, None
        if self.config.use_global_query and self.config.use_community:
            # 如果配置了使用全局查询和社区信息，调用 _retrieve_relevant_contexts_global 方法
            return await self._retrieve_relevant_contexts_global(query)
        if self.config.use_keywords and self.config.use_global_query:
            # 如果配置了使用关键词和全局查询，调用 _retrieve_relevant_contexts_global_keywords 方法
            entities_context, relations_context, text_units_context = await self._retrieve_relevant_contexts_global_keywords(
                query)
        if self.config.enable_local or self.config.enable_hybrid_query:
            # 如果配置了启用本地查询或混合查询，调用 _retrieve_relevant_contexts_local 方法
            entities_context, relations_context, text_units_context, communities_context = await self._retrieve_relevant_contexts_local(
                query)
        if self.config.enable_hybrid_query:
            # 如果配置了启用混合查询，调用 _retrieve_relevant_contexts_global_keywords 方法获取额外信息
            hl_entities_context, hl_relations_context, hl_text_units_context = await self._retrieve_relevant_contexts_global_keywords(
                query)
            # 合并上下文信息
            entities_context, relations_context, text_units_context = combine_contexts(
                entities=[entities_context, hl_entities_context], relationships=[relations_context, hl_relations_context],
                sources=[text_units_context, hl_text_units_context])

        # 构建包含实体、关系、来源以及社区（可选）上下文信息的结果字符串
        results = f"""
            -----Entities-----
            ```csv
            {entities_context}
            ```
            -----Relationships-----
            ```csv
            {relations_context}
            ```
            -----Sources-----
            ```csv
            {text_units_context}
            ```
            """

        if self.config.use_community and communities_context is not None:
            results = f"""
            -----Communities-----
            ```csv
            {communities_context}
            ```
            {results}
            """
        return results

    async def _retrieve_relevant_contexts_local(self, query):
        """
        Local query for GraphRAG and lightRAG 
        此函数用于执行 GraphRAG 和 lightRAG 的本地查询操作，会根据配置和查询内容获取相关的实体、关系、文本单元和社区信息
        """
        # 若配置了使用关键词，从查询中提取关键词
        if self.config.use_keywords:
            query = await self.extract_query_keywords(query)

        # 调用检索器的 retrieve_relevant_content 方法，以查询为种子，从向量数据库（vdb）中检索相关的实体数据
        node_datas = await self._retriever.retrieve_relevant_content(seed=query, type=Retriever.ENTITY, mode="vdb")

        # 初始化社区信息变量
        use_communities = None
        # 若配置了使用社区信息
        if self.config.use_communiy_info:
            # 以实体数据为种子，从实体关联中检索相关的社区数据
            use_communities = await self._retriever.retrieve_relevant_content(seed=node_datas, type=Retriever.COMMUNITY,
                                                                              mode="from_entity")

        # 以实体数据为种子，从实体关联中检索相关的关系数据
        use_relations = await self._retriever.retrieve_relevant_content(seed=node_datas, type=Retriever.RELATION,
                                                                        mode="from_entity")
        # 以实体数据为依据，根据实体出现情况检索相关的文本单元数据
        use_text_units = await self._retriever.retrieve_relevant_content(node_datas=node_datas, type=Retriever.CHUNK,
                                                                         mode="entity_occurrence")
        # 记录本次查询使用的实体、关系和文本单元的数量
        logger.info(
            f"Using {len(node_datas)} entities, {len(use_relations)} relations, {len(use_text_units)} text units"
        )

        # 若配置了使用社区信息，记录使用的社区数量
        if self.config.use_communiy_info:
            logger.info(f"Using {len(use_communities)} communities")

        # 初始化实体信息列表，添加表头
        entites_section_list = [["id", "entity", "type", "description", "rank"]]
        # 遍历实体数据，将每个实体的相关信息添加到列表中
        for i, n in enumerate(node_datas):
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                ]
            )
        # 将实体信息列表转换为带引号的 CSV 字符串
        entities_context = list_to_quoted_csv_string(entites_section_list)

        # 根据是否使用关键词，设置关系信息列表的表头
        relations_section_list = [
            ["id", "source", "target", "description", "weight", "rank"]
        ] if not self.config.use_keywords else ["id", "source", "target", "keywords", "description", "weight", "rank"]

        # 遍历关系数据，构建每行关系信息
        for i, e in enumerate(use_relations):
            row = [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
            ]
            # 若配置使用关键词，将关键词添加到行信息中
            if self.config.use_keywords:
                row.append(e["keywords"])
            # 添加关系的权重和排名信息
            row.extend([e["weight"], e["rank"]])
            # 将行信息添加到关系信息列表中
            relations_section_list.append(row)

        # 将关系信息列表转换为带引号的 CSV 字符串
        relations_context = list_to_quoted_csv_string(relations_section_list)
        # 初始化社区上下文信息为 None
        communities_context = None
        # 若配置使用社区信息
        if self.config.use_community:
            # 初始化社区信息列表，添加表头
            communities_section_list = [["id", "content"]]
            # 遍历社区数据，将每个社区的报告字符串添加到列表中
            for i, c in enumerate(use_communities):
                communities_section_list.append([i, c["report_string"]])
            # 将社区信息列表转换为带引号的 CSV 字符串
            communities_context = list_to_quoted_csv_string(communities_section_list)

        # 初始化文本单元信息列表，添加表头
        text_units_section_list = [["id", "content"]]
        # 遍历文本单元数据，将每个文本单元添加到列表中
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t])
        # 将文本单元信息列表转换为带引号的 CSV 字符串
        text_units_context = list_to_quoted_csv_string(text_units_section_list)

        # 返回实体、关系、文本单元和社区上下文信息
        return entities_context, relations_context, text_units_context, communities_context

    async def _retrieve_relevant_contexts_global(self, query):
        # 从指定级别检索相关的社区数据
        community_datas = await self._retriever.retrieve_relevant_content(type=Retriever.COMMUNITY, mode="from_level")
        # 对查询和社区数据进行映射处理，得到映射后的社区点
        map_communities_points = await self._map_global_communities(
            query, community_datas
        )
        # 初始化最终支持点列表
        final_support_points = []
        # 遍历映射后的社区点
        for i, mc in enumerate(map_communities_points):
            for point in mc:
                # 若点中不包含描述信息，则跳过
                if "description" not in point:
                    continue
                # 将符合条件的点信息添加到最终支持点列表中
                final_support_points.append(
                    {
                        "analyst": i,
                        "answer": point["description"],
                        "score": point.get("score", 1),
                    }
                )
        # 过滤出得分大于 0 的支持点
        final_support_points = [p for p in final_support_points if p["score"] > 0]
        # 若最终支持点列表为空，返回失败响应
        if not len(final_support_points):
            return QueryPrompt.FAIL_RESPONSE
        # 按得分对最终支持点列表进行降序排序
        final_support_points = sorted(
            final_support_points, key=lambda x: x["score"], reverse=True
        )
        # 根据全局社区报告的最大令牌大小截断最终支持点列表
        final_support_points = truncate_list_by_token_size(
            final_support_points,
            key=lambda x: x["answer"],
            max_token_size=self.config.global_max_token_for_community_report,
        )
        # 初始化支持点上下文列表
        points_context = []
        # 遍历最终支持点列表，构建支持点上下文信息
        for dp in final_support_points:
            points_context.append(
                f"""----Analyst {dp['analyst']}----
        Importance Score: {dp['score']}
        {dp['answer']}
        """
            )
        # 将支持点上下文列表合并为一个字符串
        points_context = "\n".join(points_context)
        # 返回支持点上下文信息
        return points_context

    async def _retrieve_relevant_contexts_global_keywords(self, query):
        # 以高优先级从查询中提取关键词
        query = await self.extract_query_keywords(query, "high")
        # 从向量数据库（vdb）中检索与查询相关的关系数据
        edge_datas = await self._retriever.retrieve_relevant_content(seed=query, type=Retriever.RELATION, mode="vdb")
        # 从关系数据中检索相关的实体数据
        use_entities = await self._retriever.retrieve_relevant_content(seed=edge_datas, type=Retriever.ENTITY,
                                                                       mode="from_relation")
        # 从关系数据中检索相关的文本单元数据
        use_text_units = await self._retriever.retrieve_relevant_content(seed=edge_datas, type=Retriever.CHUNK,
                                                                         mode="from_relation")
        # 记录全局查询使用的实体、关系和文本单元的数量
        logger.info(
            f"Global query uses {len(use_entities)} entities, {len(edge_datas)} relations, {len(use_text_units)} text units"
        )
        # 初始化关系信息列表，包含表头
        relations_section_list = [
            ["id", "source", "target", "description", "keywords", "weight", "rank"]
        ]
        # 遍历关系数据，将每个关系的信息添加到列表中
        for i, e in enumerate(edge_datas):
            relations_section_list.append(
                [
                    i,
                    e["src_id"],
                    e["tgt_id"],
                    e["description"],
                    e["keywords"],
                    e["weight"],
                    e["rank"],
                ]
            )
        # 将关系信息列表转换为带引号的 CSV 字符串
        relations_context = list_to_quoted_csv_string(relations_section_list)

        # 初始化实体信息列表，包含表头
        entites_section_list = [["id", "entity", "type", "description", "rank"]]
        # 遍历实体数据，将每个实体的信息添加到列表中
        for i, n in enumerate(use_entities):
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                ]
            )
        # 将实体信息列表转换为带引号的 CSV 字符串
        entities_context = list_to_quoted_csv_string(entites_section_list)

        # 初始化文本单元信息列表，包含表头
        text_units_section_list = [["id", "content"]]
        # 遍历文本单元数据，将每个文本单元的信息添加到列表中
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t])
        # 将文本单元信息列表转换为带引号的 CSV 字符串
        text_units_context = list_to_quoted_csv_string(text_units_section_list)
        # 返回实体、关系和文本单元上下文信息
        return entities_context, relations_context, text_units_context

    async def generation_qa(self, query, context):
        # 若上下文信息为空，返回失败响应
        if context is None:
            return QueryPrompt.FAIL_RESPONSE

        # 若配置使用树搜索
        if self.config.tree_search:
            # 构建指令，要求根据上下文对查询给出最佳完整答案
            instruction = f"Given Context: {context} Give the best full answer amongst the option to question {query}"

            # 调用大语言模型执行指令并获取响应
            response = await self.llm.aask(msg=instruction)
            # 返回响应结果
            return response

    async def generation_summary(self, query, context):
        # 若上下文信息为空，返回失败响应
        if context is None:
            return QueryPrompt.FAIL_RESPONSE

        # 根据配置情况选择合适的系统提示模板
        if self.config.community_information and self.config.use_global_query:
            sys_prompt_temp = QueryPrompt.GLOBAL_REDUCE_RAG_RESPONSE
        elif not self.config.community_information and self.config.use_keywords:
            sys_prompt_temp = QueryPrompt.RAG_RESPONSE
        elif self.config.community_information and not self.config.use_keywords and self.config.enable_local:
            sys_prompt_temp = QueryPrompt.LOCAL_RAG_RESPONSE
        else:
            # 若配置无效，记录错误信息并返回失败响应
            logger.error("Invalid query configuration")
            return QueryPrompt.FAIL_RESPONSE
        # 调用大语言模型，传入查询和格式化后的系统提示信息，获取响应
        response = await self.llm.aask(
            query,
            system_msgs=[sys_prompt_temp.format(
                report_data=context, response_type=self.config.response_type
            )],
        )
        # 返回响应结果
        return response