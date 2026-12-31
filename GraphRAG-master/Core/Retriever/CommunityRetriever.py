from Core.Common.Logger import logger
from Core.Retriever.BaseRetriever import BaseRetriever
import asyncio
import json
from Core.Common.Utils import truncate_list_by_token_size
from collections import Counter
from Core.Retriever.RetrieverFactory import register_retriever_method
from Core.Prompt import QueryPrompt


class CommunityRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        """
        初始化 CommunityRetriever 类。
        :param kwargs: 包含配置和其他参数的关键字参数。
        """
        # 从关键字参数中提取配置
        config = kwargs.pop("config")
        # 调用父类的构造函数进行初始化
        super().__init__(config)
        # 定义支持的检索模式列表
        self.mode_list = ["from_entity", "from_level"]
        # 定义检索器类型
        self.type = "community"
        # 将其他关键字参数设置为实例属性
        for key, value in kwargs.items():
            setattr(self, key, value)

    @register_retriever_method(type="community", method_name="from_entity")
    async def _find_relevant_community_from_entities(self, seed: list[dict]):
        """
        根据给定的实体种子列表，查找相关的社区信息。
        :param seed: 包含实体数据的字典列表。
        :return: 相关的社区报告列表，经过排序和按令牌数量截断处理。
        """
        # 获取社区报告数据
        community_reports = self.community.community_reports
        # 用于存储相关社区的列表
        related_communities = []
        for node_d in seed:
            # 如果实体数据中不包含 "clusters" 字段，则跳过该实体
            if "clusters" not in node_d:
                continue
            # 将实体所属的社区信息添加到相关社区列表中
            related_communities.extend(json.loads(node_d["clusters"]))
        # 筛选出级别小于等于配置中指定级别的社区，并提取其唯一标识字符串
        related_community_dup_keys = [
            str(dp["cluster"])
            for dp in related_communities
            if dp["level"] <= self.config.level
        ]

        # 统计每个社区唯一标识字符串的出现次数
        related_community_keys_counts = dict(Counter(related_community_dup_keys))
        # 异步获取每个社区的详细数据
        _related_community_datas = await asyncio.gather(
            *[community_reports.get_by_id(k) for k in related_community_keys_counts.keys()]
        )
        # 构建一个字典，存储社区唯一标识和对应的有效社区数据
        related_community_datas = {
            k: v
            for k, v in zip(related_community_keys_counts.keys(), _related_community_datas)
            if v is not None
        }
        # 根据社区出现次数和评分对社区唯一标识进行排序
        related_community_keys = sorted(
            related_community_keys_counts.keys(),
            key=lambda k: (
                related_community_keys_counts[k],
                related_community_datas[k]["report_json"].get("rating", -1),
            ),
            reverse=True,
        )
        # 根据排序后的社区唯一标识，获取对应的社区数据列表
        sorted_community_datas = [
            related_community_datas[k] for k in related_community_keys
        ]

        # 根据最大令牌数量限制对社区数据列表进行截断
        use_community_reports = truncate_list_by_token_size(
            sorted_community_datas,
            key=lambda x: x["report_string"],
            max_token_size=self.config.local_max_token_for_community_report,
        )
        # 如果配置要求只使用单个本地社区，则只取第一个社区数据
        if self.config.local_community_single_one:
            use_community_reports = use_community_reports[:1]
        return use_community_reports

    @register_retriever_method(type="community", method_name="from_level")
    async def find_relevant_community_by_level(self, seed=None):
        """
        根据社区级别查找相关的社区信息。
        :param seed: 该参数在本方法中未使用，可能为预留参数，默认为 None。
        :return: 相关的社区数据列表，经过筛选、排序等处理；如果没有找到符合条件的社区，则返回失败响应。
        """
        # 获取社区模式数据
        community_schema = self.community.community_schema
        # 筛选出级别小于等于配置中指定级别的社区模式数据
        community_schema = {
            k: v for k, v in community_schema.items() if v.level <= self.config.level
        }
        # 如果没有符合条件的社区模式数据，则返回失败响应
        if not len(community_schema):
            return QueryPrompt.FAIL_RESPONSE

        # 根据社区出现次数对筛选后的社区模式数据进行排序
        sorted_community_schemas = sorted(
            community_schema.items(),
            key=lambda x: x[1].occurrence,
            reverse=True,
        )

        # 截取前 global_max_consider_community 个社区模式数据
        sorted_community_schemas = sorted_community_schemas[
                                   : self.config.global_max_consider_community
                                   ]
        # 根据排序后的社区模式数据的键，获取对应的社区详细数据
        community_datas = await self.community.community_reports.get_by_ids(
            [k[0] for k in sorted_community_schemas]
        )

        # 过滤掉为 None 的社区数据
        community_datas = [c for c in community_datas if c is not None]
        # 过滤掉评分低于配置中指定最低评分的社区数据
        community_datas = [
            c
            for c in community_datas
            if c["report_json"].get("rating", 0) >= self.config.global_min_community_rating
        ]
        # 根据社区出现次数和评分对社区数据进行排序
        community_datas = sorted(
            community_datas,
            key=lambda x: (x['community_info']['occurrence'], x["report_json"].get("rating", 0)),
            reverse=True,
        )
        # 记录日志，输出检索到的社区数量
        logger.info(f"Retrieved {len(community_datas)} communities")
        return community_datas