# 从 Core.Utils.YamlModel 模块导入 YamlModel 类，推测该类用于处理 YAML 格式的配置数据
from Core.Utils.YamlModel import YamlModel


# 定义 RetrieverConfig 类，继承自 YamlModel，用于管理检索器相关的配置参数
class RetrieverConfig(YamlModel):
    # Retrieval Config
    # 查询类型，默认为 "ppr"，可能代表个性化 PageRank 算法相关的查询方式
    query_type: str = "ppr"
    # 是否启用本地检索功能，默认为 False
    enable_local: bool = False
    # 在个性化 PageRank（PPR）计算中是否使用实体相似度，默认为 True
    use_entity_similarity_for_ppr: bool = True
    # 在 PPR 计算中考虑的前 k 个实体数量，默认为 8
    top_k_entity_for_ppr: int = 8
    # 是否启用节点特异性，默认为 True，可能涉及对节点的特殊处理或筛选
    node_specificity: bool = True
    # 阻尼系数，用于 PPR 算法中，默认为 0.1
    damping: float = 0.1
    # 检索结果返回的前 k 个元素数量，默认为 5
    top_k: int = 5
    # 邻居节点数量，可能用于定义节点周围邻居的数量，默认为 3
    k_nei: int = 3
    # 再次定义节点特异性，与前面重复，可能是为了强调或存在特殊用途
    node_specificity: bool = True
    # 再次定义阻尼系数，与前面重复，可能是为了强调或存在特殊用途
    damping: float = 0.1
    # 本地上下文允许的最大 token 数量，计算方式为某个最大值的 0.4 倍，默认为 4800
    max_token_for_local_context: int = 4800  # maximum token  * 0.4
    # 全局上下文允许的最大 token 数量，计算方式为某个最大值的 0.3 倍，默认为 4000
    max_token_for_global_context: int = 4000 # maximum token  * 0.3
    # 本地搜索中文本单元允许的最大 token 数量，计算方式为 12000 的 0.33 倍，默认为 4000
    local_max_token_for_text_unit: int = 4000  # 12000 * 0.33
    # 是否使用关系向量数据库，默认为 False
    use_relations_vdb: bool = False
    # 是否使用子图向量数据库，默认为 False
    use_subgraphs_vdb: bool = False
    # 全局搜索中最多考虑的社区数量，默认为 512
    global_max_consider_community: int = 512
    # 全局搜索中社区的最小评分，低于此评分的社区将不被考虑，默认为 0.0
    global_min_community_rating: float = 0.0
    hhs_fusion_mode: str="rrf"  # 可选: linear / rrf
    local_full_top_k: int=60