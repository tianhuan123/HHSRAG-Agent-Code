from Core.Common.Logger import logger
from Core.Retriever.BaseRetriever import BaseRetriever
import numpy as np
import asyncio
from collections import defaultdict
from Core.Common.Utils import truncate_list_by_token_size
from Core.Index.TFIDFStore import TFIDFIndex
from Core.Retriever.RetrieverFactory import register_retriever_method


class EntityRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        """
        初始化 EntityRetriever 类。
        :param kwargs: 包含配置和其他参数的关键字参数。
        """
        # 从关键字参数中提取配置
        config = kwargs.pop("config")
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 定义支持的检索模式列表
        self.mode_list = ["ppr", "vdb", "from_relation", "tf_df", "all", "by_neighbors", "link_entity", "get_all","get_all_nodes",
                          "from_relation_by_agent"]
        # 定义检索器类型
        self.type = "entity"
        # 将其他关键字参数设置为实例属性
        for key, value in kwargs.items():
            setattr(self, key, value)

    @register_retriever_method(type="entity", method_name="ppr")
    async def _find_relevant_entities_by_ppr(self, query, seed_entities: list[dict], link_entity=False):
        """
        使用个性化 PageRank（PPR）算法查找相关实体。
        :param query: 用户输入的查询字符串。
        :param seed_entities: 种子实体的字典列表。
        :param link_entity: 是否链接实体，布尔值。
        :return: 相关实体列表和对应的 PageRank 矩阵。
        """
        if len(seed_entities) == 0:
            return None
        if link_entity:
            # 如果需要链接实体，调用 link_query_entities 方法进行实体链接
            seed_entities = await self.link_query_entities(seed_entities)
        # 运行个性化 PageRank 算法
        ppr_node_matrix = await self._run_personalized_pagerank(query, seed_entities)
        # 获取 PageRank 矩阵中排名前 top_k 的索引
        topk_indices = np.argsort(ppr_node_matrix)[-self.config.top_k:]
        # 根据索引获取对应的节点（实体）数据
        nodes = await self.graph.get_node_by_indices(topk_indices)

        return nodes, ppr_node_matrix

    @register_retriever_method(type="entity", method_name="vdb")
    async def _find_relevant_entities_vdb(self, seed, tree_node=False, top_k=None):
        """
        使用向量数据库（VDB）查找相关实体。
        :param seed: 用于检索的种子字符串。
        :param tree_node: 是否为树节点，布尔值，默认为 False。
        :param top_k: 要返回的实体数量，默认为 None（使用配置中的 top_k 值）。
        :return: 相关实体数据列表，根据情况可能包含节点文本或实体字典；如果未找到实体或出现错误，返回 None 或记录错误日志。
        """
        try:
            if top_k is None:
                top_k = self.config.top_k

            # 使用实体向量数据库检索节点数据
            node_datas = await self.entities_vdb.retrieval_nodes(query=seed, top_k=top_k, graph=self.graph,
                                                                 tree_node=tree_node)

            if not len(node_datas):
                print("node_datas长度为0，截断数据！")
                return None
            if not all([n is not None for n in node_datas]):
                # 如果存在缺失的节点数据，记录警告信息
                logger.warning("Some nodes are missing, maybe the storage is damaged")
            if tree_node:
                try:
                    # 如果是树节点，提取节点文本并返回
                    node_datas = [node.text for node in node_datas]
                    return node_datas
                except:
                    # 如果不是树图，记录警告信息
                    logger.warning("Only tree graph support this! Please check the `graph_type' item in your config file")
            # 异步获取每个节点的度数
            node_degrees = await asyncio.gather(
                *[self.graph.node_degree(node["entity_name"]) for node in node_datas]
            )
            # 将节点度数添加到节点数据字典中，并进行处理
            node_datas = [
                {**n, "entity_name": n["entity_name"], "rank": d}
                for n, d in zip(node_datas, node_degrees)
                if n is not None
            ]

            return node_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant entities_vdb: {e}")

    @register_retriever_method(type="entity", method_name="tf_df")
    async def _find_relevant_entities_tf_df(self, seed, corpus, top_k, candidates_idx):
        """
        使用 TF-IDF 算法查找相关实体。
        :param seed: 用于检索的种子字符串。
        :param corpus: 包含实体描述的语料库字典。
        :param top_k: 要返回的实体数量。
        :param candidates_idx: 候选实体索引列表。
        :return: 相关实体的上下文列表和对应的索引列表；如果出现错误，记录错误日志。
        """
        try:
            graph_nodes = list(await self.graph.get_nodes())
            # 构建包含节点描述的语料库字典
            corpus = dict({id: (await self.graph.get_node(id))['description'] for id in graph_nodes})
            candidates_idx = list(id for id in graph_nodes)
            index = TFIDFIndex()

            # 使用候选实体的描述构建 TF-IDF 索引
            index._build_index_from_list([corpus[_] for _ in candidates_idx])
            # 根据种子字符串查询索引，获取相关实体的索引
            idxs = index.query(query_str=seed, top_k=top_k)

            # 根据索引获取新的候选实体索引和对应的上下文
            new_candidates_idx = [candidates_idx[_] for _ in idxs]
            cur_contexts = [corpus[_] for _ in new_candidates_idx]

            return cur_contexts, new_candidates_idx

        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant entities_vdb: {e}")

    @register_retriever_method(type="entity", method_name="all")
    async def _find_relevant_entities_all(self, key):
        """
        获取图中所有实体的指定键对应的值和候选实体索引。
        :param key: 要获取的实体属性键。
        :return: 包含实体属性值的语料库字典和候选实体索引列表。
        """
        graph_nodes = list(await self.graph.get_nodes())
        # 构建包含实体指定键对应值的语料库字典
        corpus = dict({id: (await self.graph.get_node(id))[key] for id in graph_nodes})
        candidates_idx = list(id for id in graph_nodes)
        return corpus, candidates_idx

    @register_retriever_method(type="entity", method_name="link_entity")
    async def _link_entities(self, query_entities):
        """
        链接查询实体到图中的节点（实体）。
        :param query_entities: 查询实体列表。
        :return: 链接后的实体列表，只取每个查询实体对应的排名第一的实体。
        """
        # 异步使用实体向量数据库检索每个查询实体对应的节点数据
        entities = await asyncio.gather(
            *[self.entities_vdb.retrieval_nodes(query_entity, top_k=1, graph=self.graph) for query_entity in
              query_entities]
        )
        # 提取每个节点数据中的第一个实体（排名第一的实体）
        entities = list(map(lambda x: x[0], entities))
        return entities

    @register_retriever_method(type="entity", method_name="get_all")
    async def _get_all_entities(self):
        """
        获取图中的所有实体数据。
        :return: 包含所有实体数据的列表。
        """
        nodes = await self.graph.nodes_data()
        return nodes

    @register_retriever_method(type="entity", method_name="get_all_nodes")
    async def _get_all_nodes_entities(self):
        """
        获取图中的所有实体数据。
        :return: 包含所有实体数据的列表。
        """
        nodes = await self.graph.diy_nodes_data()
        return nodes

    @register_retriever_method(type="entity", method_name="from_relation_by_agent")
    async def _find_relevant_entities_by_relationships_agent(self, query: str, total_entity_relation_list: list[dict],
                                                             total_relations_dict: defaultdict[list], width=3):
        """
        使用代理根据输入的查询和实体关系信息选择前 K 个关系及相关实体。
        :param query: 要处理的查询字符串。
        :param total_entity_relation_list: 实体关系列表，每个元素是一个包含实体、关系、分数和头部信息的字典。
        :param total_relations_dict: 关系字典，键为（源实体，关系），值为目标实体列表。
        :param width: 要选择的关系数量，默认为 3。
        :return: 包含是否继续推理的标志和筛选后的关系、实体等信息的元组；如果出现错误，记录错误日志。
        """
        try:
            from Core.Prompt.TogPrompt import score_entity_candidates_prompt
            total_candidates = []
            total_scores = []
            total_relations = []
            total_topic_entities = []
            total_head = []

            for index, entity in enumerate(total_entity_relation_list):
                candidate_list = total_relations_dict[(entity["entity"], entity["relation"])]

                # 对候选实体进行评分
                if len(candidate_list) == 1:
                    scores = [entity["score"]]
                elif len(candidate_list) == 0:
                    scores = [0.0]
                else:
                    # 使用代理生成评分提示并获取评分结果
                    prompt = score_entity_candidates_prompt.format(query, entity["relation"]) + '; '.join(
                        candidate_list) + ';' + '\nScore: '
                    result = await self.llm.aask(msg=[
                        {"role": "user",
                         "content": prompt}
                    ])

                    # 从评分结果中提取分数并转换为浮点数
                    import re
                    scores = re.findall(r'\d+\.\d+', result)
                    scores = [float(number) for number in scores]
                    if len(scores) != len(candidate_list):
                        # 如果分数数量与候选实体数量不一致，设置为相等分数
                        logger.info("All entities are created with equal scores.")
                        scores = [1 / len(candidate_list)] * len(candidate_list)

                # 更新相关列表
                if len(candidate_list) == 0:
                    candidate_list.append("[FINISH]")
                candidates_relation = [entity['relation']] * len(candidate_list)
                topic_entities = [entity['entity']] * len(candidate_list)
                head_num = [entity['head']] * len(candidate_list)
                total_candidates.extend(candidate_list)
                total_scores.extend(scores)
                total_relations.extend(candidates_relation)
                total_topic_entities.extend(topic_entities)
                total_head.extend(head_num)

            # 根据宽度对结果进行修剪
            zipped = list(zip(total_relations, total_candidates, total_topic_entities, total_head, total_scores))
            sorted_zipped = sorted(zipped, key=lambda x: x[4], reverse=True)
            relations = list(map(lambda x: x[0], sorted_zipped))[:width]
            candidates = list(map(lambda x: x[1], sorted_zipped))[:width]
            topics = list(map(lambda x: x[2], sorted_zipped))[:width]
            heads = list(map(lambda x: x[3], sorted_zipped))[:width]
            scores = list(map(lambda x: x[4], sorted_zipped))[:width]

            # 合并并输出结果
            merged_list = list(zip(relations, candidates, topics, heads, scores))
            filtered_list = [(rel, ent, top, hea, score) for rel, ent, top, hea, score in merged_list if score != 0]
            if len(filtered_list) == 0:
                return False, []
            else:
                return True, filtered_list
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant entities by relation agent: {e}")

    @register_retriever_method(type="entity", method_name="from_relation")
    async def _find_relevant_entities_by_relationships(self, seed):
        """
        根据给定的关系种子列表查找相关实体。
        :param seed: 关系种子列表，每个元素是一个包含源实体和目标实体的字典。
        :return: 相关实体数据列表，经过处理和按令牌数量截断；如果出现错误，记录错误日志。
        """
        entity_names = set()
        for e in seed:
            # 提取关系中的源实体和目标实体名称
            entity_names.add(e["src_id"])
            entity_names.add(e["tgt_id"])

        # 异步获取每个实体的节点数据
        node_datas = await asyncio.gather(
            *[self.graph.get_node(entity_name) for entity_name in entity_names]
        )

        # 异步获取每个实体的节点度数
        node_degrees = await asyncio.gather(
            *[self.graph.node_degrees(entity_name) for entity_name in entity_names]
        )
        for k, n, d in zip(entity_names, node_datas, node_degrees):
            if "description" not in n:
                n['description'] = ""

            node_datas = [
                {**n, "entity_name": k, "rank": d}
            ]

        # 根据最大令牌数量限制对实体数据列表进行截断
        node_datas = truncate_list_by_token_size(
            node_datas,
            key=lambda x: x["description"],
            max_token_size=self.config.max_token_for_local_context,
        )

        return node_datas

    @register_retriever_method(type="entity", method_name="by_neighbors")
    async def _find_relevant_entities_by_neighbor(self, seed):
        """
        根据给定的种子（实体）查找其邻居实体。
        :param seed: 种子实体。
        :return: 邻居实体列表；如果出现错误，记录错误日志。
        """
        return list(await self.graph.get_neighbors(seed))
