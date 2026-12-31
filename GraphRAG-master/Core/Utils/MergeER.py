from collections import Counter
from typing import List
from Core.Common.Constants import GRAPH_FIELD_SEP


class MergeEntity:
    # 用于存储合并操作的函数映射，初始化为 None
    merge_function = None

    @staticmethod
    def merge_source_ids(existing_source_ids: List[str], new_source_ids):
        """
        合并源 ID 列表。将现有源 ID 列表和新的源 ID 列表合并，去除重复项，然后用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        existing_source_ids (List[str]): 现有的源 ID 列表
        new_source_ids: 新的源 ID 列表

        返回:
        str: 合并后的源 ID 字符串
        """
        # 合并两个列表并去除重复项
        merged_source_ids = list(set(new_source_ids) | set(existing_source_ids))
        # 用 GRAPH_FIELD_SEP 连接合并后的源 ID 列表
        return GRAPH_FIELD_SEP.join(merged_source_ids)

    @staticmethod
    def merge_types(existing_entity_types: List[str], new_entity_types):
        """
        合并实体类型列表。找出合并后实体类型列表中出现频率最高的类型作为新的实体类型。

        参数:
        existing_entity_types (List[str]): 现有的实体类型列表
        new_entity_types: 新的实体类型列表

        返回:
        str: 出现频率最高的实体类型
        """
        # 合并现有实体类型列表和新的实体类型列表
        merged_entity_types = existing_entity_types + new_entity_types
        # 统计每个实体类型的出现次数
        entity_type_counts = Counter(merged_entity_types)
        # 如果有统计结果，返回出现次数最多的实体类型；否则返回空字符串
        most_common_type = entity_type_counts.most_common(1)[0][0] if entity_type_counts else ''
        return most_common_type

    @staticmethod
    def merge_descriptions(entity_relationships: List[str], new_descriptions):
        """
        合并描述信息列表。将现有描述信息列表和新的描述信息列表合并，去除重复项，排序后用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        entity_relationships (List[str]): 现有的描述信息列表
        new_descriptions: 新的描述信息列表

        返回:
        str: 合并后的描述信息字符串
        """
        # 合并两个列表并去除重复项
        merged_descriptions = list(set(new_descriptions) | set(entity_relationships))
        # 对合并后的描述信息列表进行排序，然后用 GRAPH_FIELD_SEP 连接
        description = GRAPH_FIELD_SEP.join(sorted(merged_descriptions))
        return description

    @classmethod
    async def merge_info(cls, merge_keys, nodes_data, merge_dict):
        """
        合并特定实体名称的实体信息，包括源 ID、实体类型和描述信息。
        如果数据中存在现有键，则合并信息；否则，使用新插入的数据。

        参数:
        merge_keys: 要合并的键列表
        nodes_data: 节点数据
        merge_dict: 要合并的字典

        返回:
        tuple: 合并后的结果元组
        """
        # 如果节点数据为空，返回空列表
        if len(nodes_data) == 0:
            return []
        result = []
        # 如果 merge_function 未初始化，则进行初始化
        if cls.merge_function is None:
            cls.merge_function = {
                "source_id": cls.merge_source_ids,
                "entity_type": cls.merge_types,
                "description": cls.merge_descriptions,
            }
        # 遍历要合并的键
        for merge_key in merge_keys:
            # 如果键存在于 merge_dict 中
            if merge_key in merge_dict:
                # 调用对应的合并函数进行合并，并将结果添加到 result 列表中
                result.append(cls.merge_function[merge_key](nodes_data[merge_key], merge_dict[merge_key]))
        # 如果结果列表的长度小于要合并的键的数量
        if len(result) < len(merge_keys):
            # 用空字符串填充结果列表，使其长度与要合并的键的数量一致
            result.extend("" * (len(merge_keys) - len(result)))
        # 将结果列表转换为元组并返回
        return tuple(result)


class MergeRelationship:
    # 要合并的键列表
    merge_keys = ["source_id", "weight", "description", "keywords", "relation_name"]
    # 用于存储合并操作的函数映射，初始化为 None
    merge_function = None

    @staticmethod
    def merge_weight(merge_weight, new_weight):
        """
        合并权重。将现有权重和新的权重相加。

        参数:
        merge_weight: 现有的权重
        new_weight: 新的权重

        返回:
        int: 合并后的权重总和
        """
        return sum(new_weight + merge_weight)

    @staticmethod
    def merge_descriptions(entity_relationships, new_descriptions):
        """
        合并描述信息。将现有描述信息和新的描述信息合并，去除重复项，排序后用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        entity_relationships: 现有的描述信息
        new_descriptions: 新的描述信息

        返回:
        str: 合并后的描述信息字符串
        """
        return GRAPH_FIELD_SEP.join(
            sorted(set(new_descriptions + entity_relationships))
        )

    @staticmethod
    def merge_source_ids(existing_source_ids: List[str], new_source_ids):
        """
        合并源 ID。将现有源 ID 列表和新的源 ID 列表合并，去除重复项，用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        existing_source_ids (List[str]): 现有的源 ID 列表
        new_source_ids: 新的源 ID 列表

        返回:
        str: 合并后的源 ID 字符串
        """
        return GRAPH_FIELD_SEP.join(
            set(new_source_ids + existing_source_ids)
        )

    @staticmethod
    def merge_keywords(keywords: List[str], new_keywords):
        """
        合并关键词。将现有关键词列表和新的关键词列表合并，去除重复项，用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        keywords (List[str]): 现有的关键词列表
        new_keywords: 新的关键词列表

        返回:
        str: 合并后的关键词字符串
        """
        return GRAPH_FIELD_SEP.join(
            set(keywords + new_keywords)
        )

    @staticmethod
    def merge_relation_name(relation_name, new_relation_name):
        """
        合并关系名称。将现有关系名称和新的关系名称合并，去除重复项，排序后用 GRAPH_FIELD_SEP 连接成字符串。

        参数:
        relation_name: 现有的关系名称
        new_relation_name: 新的关系名称

        返回:
        str: 合并后的关系名称字符串
        """
        return GRAPH_FIELD_SEP.join(
            sorted(set(relation_name + new_relation_name))
        )

    @classmethod
    async def merge_info(cls, edges_data, merge_dict):
        """
        合并特定实体名称的关系信息，包括源 ID、权重、描述、关键词和关系名称。
        如果数据中存在现有键，则合并信息；否则，使用新插入的数据。

        参数:
        edges_data: 边数据
        merge_dict: 要合并的字典

        返回:
        tuple: 合并后的结果元组
        """
        # 如果边数据为空，返回空列表
        if len(edges_data) == 0:
            return []
        result = []
        # 如果 merge_function 未初始化，则进行初始化
        if cls.merge_function is None:
            cls.merge_function = {
                "weight": cls.merge_weight,
                "description": cls.merge_descriptions,
                "source_id": cls.merge_source_ids,
                "keywords": cls.merge_keywords,
                "relation_name": cls.merge_relation_name
            }
        # 遍历要合并的键
        for merge_key in cls.merge_keys:
            # 如果键存在于 merge_dict 中
            if merge_key in merge_dict:
                # 调用对应的合并函数进行合并，并将结果添加到 result 列表中
                result.append(cls.merge_function[merge_key](edges_data[merge_key], merge_dict[merge_key]))
        # 将结果列表转换为元组并返回
        return tuple(result)