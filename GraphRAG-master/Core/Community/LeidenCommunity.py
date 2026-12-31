"""
Please refer to the Nano-GraphRAG: https://github.com/gusye1234/nano-graphrag/blob/main/nano_graphrag/_op.py
"""
from Core.Community.BaseCommunity import BaseCommunity
from collections import defaultdict
from graspologic.partition import hierarchical_leiden
from Core.Common.Utils import (
    community_report_from_json,
    list_to_quoted_csv_string,
    encode_string_by_tiktoken,
    truncate_list_by_token_size,
    clean_str
)
from Core.Common.Logger import logger
import asyncio

from Core.Graph.BaseGraph import BaseGraph
from Core.Schema.CommunitySchema import CommunityReportsResult, LeidenInfo
from Core.Prompt import CommunityPrompt
from Core.Community.ClusterFactory import register_community
from Core.Storage.JsonKVStorage import JsonKVStorage


# 使用装饰器将 LeidenCommunity 类注册到社区注册表中，名称为 "leiden"
@register_community(name="leiden")
class LeidenCommunity(BaseCommunity):
    def __init__(self, **kwargs):
        # 调用父类的构造函数初始化父类属性
        super().__init__(**kwargs)

        # 初始化用于存储社区报告的 JsonKVStorage 对象，命名空间为当前类的命名空间，键值对存储名称为 "community_report"
        self._community_reports: JsonKVStorage = JsonKVStorage(self.namespace, "community_report")
        # 初始化用于存储社区与节点映射的 JsonKVStorage 对象，命名空间为当前类的命名空间，键值对存储名称为 "community_node_map"
        self._community_node_map: JsonKVStorage = JsonKVStorage(self.namespace, "community_node_map")
        # 初始化一个默认字典，用于存储社区模式信息，默认值为 LeidenInfo 类的实例
        self._communities_schema: dict[str, LeidenInfo] = defaultdict(LeidenInfo)

    # 社区报告的属性访问器
    @property
    def community_reports(self):
        """Getter method for community_reports."""
        return self._community_reports

    # 异步方法，用于执行聚类操作，调用内部的 _clustering 方法
    async def clustering(self, largest_cc, max_cluster_size, random_seed):
        await self._clustering(largest_cc, max_cluster_size, random_seed)

    # 内部异步方法，执行实际的聚类操作
    async def _clustering(self, largest_cc, max_cluster_size, random_seed):
        # 如果没有找到最大连通分量，记录警告信息并返回 None
        if largest_cc is None:
            logger.warning("No largest connected component found, skipping Leiden clustering; Please check the input graph.")
            return None
        # 使用 hierarchical_leiden 算法进行聚类，返回聚类结果
        community_mapping = hierarchical_leiden(
            largest_cc,
            max_cluster_size=max_cluster_size,
            random_seed=random_seed,
        )
        # 初始化一个默认字典，用于存储节点所属的社区信息
        node_communities: dict[str, list[dict[str, str]]] = defaultdict(list)

        # 初始化一个默认字典，用于存储每个层级的社区 ID 集合
        __levels = defaultdict(set)
        for partition in community_mapping:
            level_key = partition.level
            cluster_id = partition.cluster

            # 将节点所属的社区信息添加到 node_communities 字典中
            node_communities[clean_str(partition.node)].append(
                {"level": level_key, "cluster": str(cluster_id)}
            )
            # 将社区 ID 添加到对应的层级集合中
            __levels[level_key].add(cluster_id)
        node_communities = dict(node_communities)
        # 将每个层级的社区数量转换为字典形式
        __levels = {k: len(v) for k, v in __levels.items()}
        # 记录每个层级的社区数量信息
        logger.info(f"Each level has communities: {dict(__levels)}")
        # 将节点与社区的映射信息存储到 JsonKVStorage 中
        await self._community_node_map.upsert(node_communities)

    # 社区模式的属性访问器
    @property
    def community_schema(self):
        return self._communities_schema

    # 内部异步方法，用于生成社区报告
    async def _generate_community_report(self, er_graph):
        # 根据社区与节点的映射信息，将聚类数据转换为子图
        await er_graph.cluster_data_to_subgraphs(self._community_node_map.json_data)
        # 获取社区模式信息
        self._communities_schema = await er_graph.community_schema()
        # 如果没有找到社区模式信息，记录警告信息并返回 None
        if self._communities_schema is None:
            logger.warning("No community schema found, skipping community report generation.")
            return None
        # 获取社区模式的键和值
        community_keys, community_values = list(self._communities_schema.keys()), list(self._communities_schema.values())
        # 对社区层级进行排序，从大到小
        levels = sorted(set([c.level for c in community_values]), reverse=True)
        # 记录要生成报告的层级信息
        logger.info(f"Generating by levels: {levels}")
        # 初始化一个字典，用于存储每个社区的报告数据
        community_datas = {}

        for level in levels:
            # 获取当前层级的社区键和值
            this_level_community_keys, this_level_community_values = zip(
                *[(k, v) for k, v in zip(community_keys, community_values) if v.level == level]
            )
            # 异步地生成每个社区的报告
            this_level_communities_reports = await asyncio.gather(
                *[self._form_single_community_report(er_graph, c, community_datas) for c in this_level_community_values]
            )

            # 更新社区报告数据字典
            community_datas.update(
                {
                    k: {
                        "report_string": community_report_from_json(r),
                        "report_json": r,
                        **v.as_dict
                    }
                    for k, r, v in
                    zip(this_level_community_keys, this_level_communities_reports, this_level_community_values)
                }
            )

        # 将社区报告数据存储到 JsonKVStorage 中
        await self._community_reports.upsert(community_datas)

    # 内部异步方法，用于生成单个社区的报告
    async def _form_single_community_report(self, er_graph, community,
                                            already_reports: dict[str, CommunityReportsResult]) -> dict:

        # 对单个社区的描述进行打包
        describe = await self._pack_single_community_describe(er_graph, community, already_reports=already_reports)
        # 使用社区报告的提示模板生成提示
        prompt = CommunityPrompt.COMMUNITY_REPORT.format(input_text=describe)

        # 使用大语言模型进行异步询问，并要求返回 JSON 格式的响应
        response = await self.llm.aask(prompt, format = "json")
        # data = prase_json_from_response(response)

        return response

    # 静态异步方法，用于根据子社区汇总单个社区的信息
    @staticmethod
    async def _pack_single_community_by_sub_communities(
            community,
            max_token_size: int,
            already_reports: dict[str, CommunityReportsResult],
    ):

        """Pack a single community by summarizing its sub-communities."""
        # 获取当前社区的所有子社区报告
        all_sub_communities = [
            already_reports[k] for k in community.sub_communities if k in already_reports
        ]
        # 按照出现次数对所有子社区报告进行降序排序
        all_sub_communities = sorted(
            all_sub_communities, key=lambda x: x["occurrence"], reverse=True
        )
        # 根据最大 token 大小截断子社区报告列表
        truncated_sub_communities = truncate_list_by_token_size(
            all_sub_communities,
            key=lambda x: x["report_string"],
            max_token_size=max_token_size,
        )
        # 定义子社区报告的字段列表
        sub_fields = ["id", "report", "rating", "importance"]
        # 将截断后的子社区报告转换为带引号的 CSV 格式字符串
        sub_communities_describe = list_to_quoted_csv_string(
            [sub_fields]
            + [
                [
                    i,
                    c["report_string"],
                    c["report_json"].get("rating", -1),
                    c["occurrence"],
                ]
                for i, c in enumerate(truncated_sub_communities)
            ]
        )
        # 初始化已处理的节点集合和边集合
        already_nodes = set()
        already_edges = set()
        # 遍历截断后的子社区报告，更新已处理的节点集合和边集合
        for c in truncated_sub_communities:
            already_nodes.update(c["nodes"])
            already_edges.update([tuple(e) for e in c["edges"]])
        return (
            sub_communities_describe,
            len(encode_string_by_tiktoken(sub_communities_describe)),
            already_nodes,
            already_edges,
        )

    # 异步方法，用于生成单个社区的详细描述
    async def _pack_single_community_describe(
            self, er_graph: BaseGraph, community: LeidenInfo, max_token_size: int = 12000,
            already_reports=None
    ) -> str:
        """Generate a detailed description of the community based on its attributes and existing reports."""
        if already_reports is None:
            already_reports = {}
        # 对社区中的节点进行排序
        nodes_in_order = sorted(community.nodes)
        # 对社区中的边进行排序
        edges_in_order = sorted(community.edges, key=lambda x: x[0] + x[1])

        # 异步获取节点数据
        nodes_data = await asyncio.gather(*[er_graph.get_node(n) for n in nodes_in_order])
        # 异步获取边数据
        edges_data = await asyncio.gather(*[er_graph.get_edge(src, tgt) for src, tgt in edges_in_order])

        # 定义节点数据的字段列表
        node_fields = ["id", "entity", "type", "description", "degree"]
        # 定义边数据的字段列表
        edge_fields = ["id", "source", "target", "description", "rank"]

        # 生成节点数据列表
        nodes_list_data = [
            [
                i,
                node_name,
                node_data.get("entity_type", "UNKNOWN"),
                node_data.get("description", "UNKNOWN"),
                await er_graph.node_degree(node_name),
            ]
            for i, (node_name, node_data) in enumerate(zip(nodes_in_order, nodes_data))
        ]
        # 根据节点的度对节点数据列表进行降序排序
        nodes_list_data = sorted(nodes_list_data, key=lambda x: x[-1], reverse=True)
        # 根据最大 token 大小的一半截断节点数据列表
        nodes_may_truncate_list_data = truncate_list_by_token_size(
            nodes_list_data, key=lambda x: x[3], max_token_size=max_token_size // 2
        )

        # 生成边数据列表
        edges_list_data = [
            [
                i,
                edge_name[0],
                edge_name[1],
                edge_data.get("description", "UNKNOWN"),
                await er_graph.edge_degree(*edge_name),
            ]
            for i, (edge_name, edge_data) in enumerate(zip(edges_in_order, edges_data))
        ]
        # 根据边的度对边数据列表进行降序排序
        edges_list_data = sorted(edges_list_data, key=lambda x: x[-1], reverse=True)
        # 根据最大 token 大小的一半截断边数据列表
        edges_may_truncate_list_data = truncate_list_by_token_size(
            edges_list_data, key=lambda x: x[3], max_token_size=max_token_size // 2
        )

        # 判断是否进行了截断操作，以及是否有子社区和已有报告
        truncated = len(nodes_list_data) > len(nodes_may_truncate_list_data) or len(edges_list_data) > len(
            edges_may_truncate_list_data)
        report_describe = ""
        # 判断是否需要使用子社区信息
        need_to_use_sub_communities = truncated and len(community.sub_communities) and len(already_reports)

        if need_to_use_sub_communities or self.enforce_sub_communities:
            logger.info(
                f"Community {community.title} exceeds the limit or force_to_use_sub_communities is True, using sub-communities")
            # 根据子社区汇总单个社区的信息
            report_describe, report_size, contain_nodes, contain_edges = await self._pack_single_community_by_sub_communities(
                community, max_token_size, already_reports
            )

            # 生成不包含在子社区中的节点数据列表
            report_exclude_nodes_list_data = [n for n in nodes_list_data if n[1] not in contain_nodes]
            # 生成包含在子社区中的节点数据列表
            report_include_nodes_list_data = [n for n in nodes_list_data if n[1] in contain_nodes]
            # 生成不包含在子社区中的边数据列表
            report_exclude_edges_list_data = [e for e in edges_list_data if (e[1], e[2]) not in contain_edges]
            # 生成包含在子社区中的边数据列表
            report_include_edges_list_data = [e for e in edges_list_data if (e[1], e[2]) in contain_edges]

            # 根据剩余的 token 大小截断节点数据列表
            nodes_may_truncate_list_data = truncate_list_by_token_size(
                report_exclude_nodes_list_data + report_include_nodes_list_data,
                key=lambda x: x[3],
                max_token_size=(max_token_size - report_size) // 2,
            )
            # 根据剩余的 token 大小截断边数据列表
            edges_may_truncate_list_data = truncate_list_by_token_size(
                report_exclude_edges_list_data + report_include_edges_list_data,
                key=lambda x: x[3],
                max_token_size=(max_token_size - report_size) // 2,
            )

        # 将节点数据转换为带引号的 CSV 格式字符串
        nodes_describe = list_to_quoted_csv_string([node_fields] + nodes_may_truncate_list_data)
        # 将边数据转换为带引号的 CSV 格式字符串
        edges_describe = list_to_quoted_csv_string([edge_fields] + edges_may_truncate_list_data)

        return f"""-----Reports-----
            ```csv
            {report_describe}
            ```
            -----Entities-----
            ```csv
            {nodes_describe}
            ```
            -----Relationships-----
            ```csv
            {edges_describe}
        ```"""

    # 异步方法，用于加载社区报告
    async def _load_community_report(self, graph, force) -> bool:

        if force:
            logger.info("☠️ Force to regenerate the community report.")
            return True
        # 加载社区报告
        await self._community_reports.load()
        # 判断社区报告是否为空
        if await self._community_reports.is_empty():
            logger.error("Failed to load community report.")
            return False
        else:
            # 获取社区模式信息
            self._communities_schema = await graph.community_schema()
            logger.info("Successfully loaded community report.")
            return True

    # 异步方法，用于持久化社区报告
    async def _persist_community(self):
        try:
            # 调用 _community_reports 对象的 persist 方法，将社区报告数据持久化到存储中（比如保存到文件）
            await self._community_reports.persist()
        except Exception as e:
            # 如果在持久化过程中发生异常，使用 logger 的 exception 方法记录异常信息
            # 异常信息中包含了错误提示和具体的异常对象信息
            logger.exception("❌ Failed to persist community report: {error}.".format(error=e))

    # 异步方法，用于加载社区与节点的映射
    async def _load_cluster_map(self, force):
        # 如果 force 参数为 True，直接返回 False，表示不进行加载操作（可能是强制重新生成的情况）
        if force: return False
        # 调用 _community_node_map 对象的 load 方法，从存储中加载社区与节点的映射数据
        await self._community_node_map.load()
        # 判断加载后的 _community_node_map 是否为空
        if await self._community_node_map.is_empty():
            # 如果为空，记录错误日志，提示加载社区与节点映射失败
            logger.error("❌ Failed to load community <-> node map.")
            return False
        else:
            # 如果不为空，记录信息日志，提示成功加载社区与节点映射
            logger.info("✅ Successfully loaded community <-> node map.")
            return True

    # 异步方法，用于持久化社区与节点的映射
    async def _persist_cluster_map(self):
        try:
            # 调用 _community_node_map 对象的 persist 方法，将社区与节点的映射数据持久化到存储中
            await self._community_node_map.persist()
        except Exception as e:
            # 如果在持久化过程中发生异常，使用 logger 的 exception 方法记录异常信息
            # 异常信息中包含了错误提示和具体的异常对象信息
            logger.exception("❌ Failed to persist community <-> node map: {error}.".format(error=e))
