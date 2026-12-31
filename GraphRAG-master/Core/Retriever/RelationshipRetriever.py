import asyncio
from Core.Common.Utils import truncate_list_by_token_size
from Core.Retriever.BaseRetriever import BaseRetriever
from Core.Retriever.RetrieverFactory import register_retriever_method
from Core.Common.Logger import logger
import numpy as np


class RelationshipRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        """
        初始化 RelationshipRetriever 类。
        :param kwargs: 包含配置和其他参数的关键字参数。
        """
        # 从关键字参数中提取配置
        config = kwargs.pop("config")
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 定义支持的检索模式列表
        self.mode_list = ["entity_occurrence", "from_entity", "ppr", "vdb", "from_entity_by_agent", "get_all",
                          "by_source&target"]
        # 定义检索器类型
        self.type = "relationship"
        # 将其他关键字参数设置为实例属性
        for key, value in kwargs.items():
            setattr(self, key, value)

    @register_retriever_method(type="relationship", method_name="ppr")
    async def _find_relevant_relationships_by_ppr(self, query, seed_entities: list[dict], node_ppr_matrix=None):
        """
        使用个性化 PageRank（PPR）算法查找相关关系。
        :param query: 用户输入的查询字符串。
        :param seed_entities: 种子实体的字典列表。
        :param node_ppr_matrix: 节点的 PageRank 矩阵，可选参数，默认为 None。
        :return: 经过处理的相关关系上下文列表；如果未找到关系或出现错误，可能返回 None 或记录错误日志。
        """
        # 获取实体到边的矩阵
        entity_to_edge_mat = await self._entities_to_relationships.get()
        if node_ppr_matrix is None:
            # 运行个性化 PageRank 算法获取节点的 PageRank 矩阵
            node_ppr_matrix = await self._run_personalized_pagerank(query, seed_entities)
        # 计算边的概率矩阵
        edge_prob_matrix = entity_to_edge_mat.T.dot(node_ppr_matrix)
        # 获取概率矩阵中排名前 top_k 的索引
        topk_indices = np.argsort(edge_prob_matrix)[-self.config.top_k:]
        # 根据索引获取对应的边数据
        edges = await self.graph.get_edge_by_indices(topk_indices)

        return await self._construct_relationship_context(edges)

    @register_retriever_method(type="relationship", method_name="vdb")
    async def _find_relevant_relations_vdb(self, seed, need_score=False, need_context=True, top_k=None):
        """
        使用向量数据库（VDB）查找相关关系。
        :param seed: 用于检索的种子字符串。
        :param need_score: 是否需要分数，布尔值，默认为 False。
        :param need_context: 是否需要构建关系上下文，布尔值，默认为 True。
        :param top_k: 要返回的关系数量，默认为 None（使用配置中的 top_k 值）。
        :return: 相关关系数据列表，根据情况可能包含关系上下文；如果未找到关系或出现错误，返回 None 或记录错误日志。
        """
        try:
            if seed is None: return None
            if top_k is None:
                top_k = self.config.top_k
            # 使用关系向量数据库检索边数据
            edge_datas = await self.relations_vdb.retrieval_edges(query=seed, top_k=top_k, graph=self.graph,
                                                                  need_score=need_score)

            if not len(edge_datas):
                return None

            if need_context:
                # 如果需要，构建关系上下文
                edge_datas = await self._construct_relationship_context(edge_datas)
            #print("---------------_find_relevant_relations_vdb----------------------\nedge_datas:", edge_datas)
            return edge_datas
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant relationships: {e}")

    @register_retriever_method(type="relationship", method_name="from_entity")
    async def _find_relevant_relationships_from_entities(self, seed: list[dict]):
        """
        根据给定的实体种子列表查找相关关系。
        :param seed: 包含实体数据的字典列表。
        :return: 相关关系数据列表，经过处理和按令牌数量截断；如果未找到关系或出现错误，可能返回 None 或记录错误日志。
        """
        # 异步获取每个实体的边信息
        all_related_edges = await asyncio.gather(
            *[self.graph.get_node_edges(node["entity_name"]) for node in seed]
        )
        all_edges = set()
        for this_edges in all_related_edges:
            # 收集所有边，并去重
            all_edges.update([tuple(sorted(e)) for e in this_edges])
        all_edges = list(all_edges)
        # 异步获取所有边的数据
        all_edges_pack = await asyncio.gather(
            *[self.graph.get_edge(e[0], e[1]) for e in all_edges]
        )
        # 异步获取所有边的度数
        all_edges_degree = await asyncio.gather(
            *[self.graph.edge_degree(e[0], e[1]) for e in all_edges]
        )
        # 构建包含边信息、度数和排名的字典列表
        all_edges_data = [
            {"src_tgt": k, "rank": d, **v}
            for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
            if v is not None
        ]
        # 根据排名和权重对边数据进行降序排序
        all_edges_data = sorted(
            all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
        )
        # 根据最大令牌数量限制对边数据列表进行截断
        all_edges_data = truncate_list_by_token_size(
            all_edges_data,
            key=lambda x: x["description"],
            max_token_size=self.config.max_token_for_local_context,
        )
        return all_edges_data

    @register_retriever_method(type="relationship", method_name="from_entity_by_agent")
    async def _find_relevant_relations_by_entity_agent(self, query: str, entity: str, pre_relations_name=None,
                                                       pre_head=None, width=3):
        """
        使用代理根据输入的查询和实体选择前 K 个关系。
        :param query: 要处理的查询字符串。
        :param entity: 实体种子字符串。
        :param pre_relations_name: 已经存在的关系名称列表，可选参数，默认为 None。
        :param pre_head: 指示先前的头部关系是否存在的布尔值，可选参数，默认为 None。
        :param width: 代理搜索的宽度（要选择的关系数量），整数，默认为 3。
        :return: 包含筛选后的关系列表和关系字典的元组；如果未找到关系或出现错误，可能返回空列表和关系字典或记录错误日志。
        """
        try:
            from Core.Common.Constants import GRAPH_FIELD_SEP
            from collections import defaultdict
            from Core.Prompt.TogPrompt import extract_relation_prompt

            # 从图中获取与实体相关的边
            edges = await self.graph.get_node_edges(source_node_id=entity)
            # 获取边的关系名称
            relations_name_super_edge = await self.graph.get_edge_relation_name_batch(edges=edges)
            relations_name = list(map(lambda x: x.split(GRAPH_FIELD_SEP), relations_name_super_edge))  # [[], [], []]

            relations_dict = defaultdict(list)
            for index, edge in enumerate(edges):
                src, tar = edge[0], edge[1]
                for rel in relations_name[index]:
                    # 构建关系字典，键为（源实体，关系），值为目标实体列表
                    relations_dict[(src, rel)].append(tar)

            tail_relations = []
            head_relations = []
            for index, rels in enumerate(relations_name):
                if edges[index][0] == entity:
                    head_relations.extend(rels)  # 头部关系
                else:
                    tail_relations.extend(rels)  # 尾部关系

            if pre_relations_name:
                if pre_head:
                    # 如果存在先前的头部关系，从尾部关系中移除已有的关系
                    tail_relations = list(set(tail_relations) - set(pre_relations_name))
                else:
                    # 如果存在先前的非头部关系，从头部关系中移除已有的关系
                    head_relations = list(set(head_relations) - set(pre_relations_name))

            head_relations = list(set(head_relations))
            tail_relations = list(set(tail_relations))
            total_relations = head_relations + tail_relations
            total_relations.sort()  # 确保提示中的顺序一致

            head_relations = set(head_relations)

            # 生成代理提示
            prompt = extract_relation_prompt % (str(width), str(width),
                                                str(width)) + query + '\nTopic Entity: ' + entity + '\nRelations: There are %s relations provided in total, seperated by ;.' % str(
                len(
                    total_relations)) + '; '.join(
                total_relations) + ';' + "\nA: "

            # 使用代理获取结果
            result = await self.llm.aask(msg=[
                {"role": "system", "content": "You are an AI assistant that helps people find information."},
                {"role": "user", "content": prompt}
            ])

            # 清理结果，提取关系和分数
            import re
            pattern = r"{\s*(?P<relation>[^()]+)\s+\(Score:\s+(?P<score>[0-9.]+)\)}"
            relations = []
            for match in re.finditer(pattern, result):
                relation = match.group("relation").strip()
                if ';' in relation:
                    continue
                score = match.group("score")
                if not relation or not score:
                    return False, "output uncompleted.."
                try:
                    score = float(score)
                except ValueError:
                    return False, "Invalid score"
                if relation in head_relations:
                    relations.append({"entity": entity, "relation": relation, "score": score, "head": True})
                else:
                    relations.append({"entity": entity, "relation": relation, "score": score, "head": False})

            if len(relations) == 0:
                flag = False
                logger.info("No relations found by entity: {} and query: {}".format(entity, query))
            else:
                flag = True

            # 返回结果
            if flag:
                return relations, relations_dict
            else:
                return [], relations_dict
        except Exception as e:
            # 记录检索失败的异常信息
            logger.exception(f"Failed to find relevant relations by entity agent: {e}")

    @register_retriever_method(type="relationship", method_name="get_all")
    async def _get_all_relationships(self):
        """
        获取图中的所有关系数据。
        :return: 包含所有关系数据的列表；如果出现错误，记录错误日志。
        """
        edges = await self.graph.edges_data()
        return edges

    @register_retriever_method(type="relationship", method_name="by_source&target")
    async def _get_relationships_by_source_target(self, seed: list[tuple[str, str]]):
        """
        根据给定的源-目标实体对列表，获取对应的关系名称。
        :param seed: 包含源-目标实体对的列表，每个元素是一个元组（源实体，目标实体）。
        :return: 关系名称列表；如果出现错误，记录错误日志。
        """
        return await self.graph.get_edge_relation_name_batch(edges=seed)