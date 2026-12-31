# 从 typing 模块导入 Optional 类型，用于表示变量可以为指定类型或者 None
from typing import Optional
# 从 Core.Utils.YamlModel 模块导入 YamlModel 类，推测该类可能用于处理 YAML 格式的配置数据
from Core.Utils.YamlModel import YamlModel
from typing import List
from pydantic import BaseModel, Field

# 定义 GraphConfig 类，继承自 YamlModel 类，用于管理图相关的配置参数
class GraphConfig(YamlModel):
    # 图的类型，默认为 "er_graph"，可取值如 "er_graph"、"kg_graph" 等
    # ---- HHS / HHGCL ----
    hhs_auto_train: bool = False
    hhs_c: float = 1.0
    hhs_hidden: int = 128
    hhs_layers: int = 2
    hhgcl_epochs: int = 50
    hhgcl_temperature: float = 0.2
    #hhgcl_lambda_hier: float = 1.0
    hhs_entity_max_df_ratio: float = 0.25
    hhs_entity_min_len: int = 2
    hhs_filter_year_entity: bool = True
    hhs_filter_numeric_entity: bool = True
    manifold_name: str="poincare"
    encoder_type: str="baseline_hhgnn"
    optimizer_type: str="adam"
    hhgcl_lr: float=0.001
    #hhgcl_r_max: float=0.95
    hhgcl_hidden_dims: List[int] = Field(default_factory=lambda: [128, 128])
    use_layerwise_curvature: bool=False
    layer_curvatures: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    # ===== 路线 A：macro =====
    hhs_macro_type: str="tree"  # hash | tree | semantic | hybrid
    hhs_macro_cluster_k:  int=16
    hhs_macro_min_chunks: int=2

    # ===== 路线 A：node depth =====
    hhs_node_depth_type: str="hybrid"  # zero | tree | df | hybrid
    hhs_depth_alpha: float=0.5
    hhs_depth_beta: float=0.5

    # ===== 路线 A：hierarchy loss =====
    hhs_hierarchy_loss_type: str="pairwise"  # none | radial | pairwise | pairwise_crossview
    hhs_hierarchy_margin:float= 0.05

    hierarchy_loss_impl: str="trainer"  # trainer | encoder
    # 构造 N×N 全量矩阵的 _pairwise_order_loss() 改成了混合采样版 pairwise
    pair_sample_size: int=4096
    pair_adjacent_ratio: float=0.6
    pair_hard_ratio: float=0.1
    pair_depth_bins: int=16
    pair_cross_min_bin_gap: int=2
    pair_hard_candidate_multiplier: int=4
    log_sanity_every: int=10
    sanity_num_buckets: int=8

    # 结构增强版 pair sampler
    pair_parent_ratio: float=0.0
    pair_theme_ratio: float=0.0
    pair_theme_min_bin_gap: int=1
    pair_theme_max_pairs_per_group: int=8

    hard_mining_mode: str="structure_aware"
    hard_parent_ratio: float=0.5
    hard_theme_ratio: float=0.0
    hard_cross_ratio: float=0.5

    hard_parent_candidate_multiplier: int=4
    hard_theme_candidate_multiplier: int=4
    hard_cross_candidate_multiplier: int=4

    hard_enable_parent_fallback: bool=False
    hard_enable_theme_fallback: bool=False

    # ===== Route B =====
    enable_hypergraph_retrieval: bool=False  # baseline 先关
    theme_top_k: int=8
    structure_top_k_chunk:int= 80
    w_structure: float=0.25
    w_theme: float=0.45
    w_micro: float=0.45
    w_granularity: float=0.10

    hhgcl_lambda_hier: float=1.0
    hhgcl_r_max: float=0.95

    # ===== 训练/分析 =====
    hhs_log_structure_stats: bool=False
    hhs_save_train_history: bool=False


    graph_type: str = "er_graph"
    # 构建图相关的配置
    # 是否采用两步提取的方式构建图，默认为 True
    extract_two_step: bool = True
    # 最大收集次数，用于限制图构建过程中的某些操作，默认为 1
    max_gleaning: int = 1
    # 是否强制进行某些图相关操作，默认为 False
    force: bool = False

    # 对于 ER 图、KG 图和 RKG 图的相关配置
    # 是否启用实体描述，默认为 False，即不存储实体的描述信息
    enable_entity_description: bool = False
    # 是否启用实体类型，默认为 False，即不存储实体的类型信息
    enable_entity_type: bool = False
    # 是否启用边描述，默认为 False，即不存储边的描述信息
    enable_edge_description: bool = False
    # 是否启用边名称，默认为 False，即不存储边的名称信息
    enable_edge_name: bool = False
    # 先验概率，可能用于图构建或相关推理计算，默认为 0.8
    prior_prob: float = 0.8
    # 是否启用边关键词，默认为 False，即不提取图中边的关键词
    enable_edge_keywords: bool = False
    # 图聚类相关配置
    # 是否使用社区检测（聚类）功能，默认值为 False
    use_community: bool = False  # Default to False
    # 图聚类算法，默认为 "leiden" 算法
    graph_cluster_algorithm: str = "leiden"
    # 图聚类的最大大小，即每个聚类中节点的最大数量，默认为 10
    max_graph_cluster_size: int = 10
    # 图聚类的随机种子，用于保证聚类结果的可重复性，默认为 0xDEADBEEF
    graph_cluster_seed: int = 0xDEADBEEF
    # 摘要的最大 token 数量，用于对聚类结果或其他相关信息生成摘要时的长度限制，默认为 500
    summary_max_tokens: int = 500
    # 大语言模型（LLM）能够处理的最大 token 数量，默认为 32768
    llm_model_max_token_size: int = 32768

    # 对于树图的配置
    # 是否从叶子节点构建树，默认为 False
    build_tree_from_leaves: bool = False
    # 降维的维度，可能用于对图数据进行降维处理，默认为 5
    reduction_dimension: int = 5
    # 摘要长度，可能用于对树图相关信息生成摘要，默认为 100
    summarization_length: int = 100
    # 树的层数，默认为 10
    num_layers: int = 10
    # 在某些操作中选取的前 k 个元素数量，默认为 5
    top_k: int = 5
    # 阈值聚类数量，可能用于判断聚类的终止条件等，默认为 5000
    threshold_cluster_num: int = 5000
    # 起始层，可能用于指定树图中某些操作的起始层级，默认为 5
    start_layer: int = 5
    # 图聚类的参数，是一个可选的字典类型，默认为 None
    graph_cluster_params: Optional[dict] = None
    # 选择模式，默认为 "top_k"，即按某种规则选取前 k 个元素
    selection_mode: str = "top_k"
    # 在聚类中最大长度，可能用于限制聚类中数据的长度，默认为 3500
    max_length_in_cluster: int = 3500
    # 阈值，可能用于某些判断条件或计算，默认为 0.1
    threshold: float = 0.1
    # 聚类的度量方式，默认为 "cosine"，即余弦相似度
    cluster_metric: str = "cosine"
    # 是否打印详细信息，默认为 False
    verbose: bool = False
    # 随机种子，用于保证某些随机操作的可重复性，默认为 224
    random_seed: int = 224
    # 是否强制子社区结构，默认为 False
    enforce_sub_communities: bool = False
    # 每个部分的最大尺寸占比，可能用于限制聚类或其他图操作中部分的大小，默认为 0.2
    max_size_percentage: float = 0.2
    # 容差，可能用于某些迭代计算中的收敛判断，默认为 1e-4
    tol: float = 1e-4
    # 最大迭代次数，可能用于迭代算法的终止条件，默认为 300
    max_iter: int = 300
    # 聚类的大小，默认为 10
    size_of_clusters: int = 10

    # 对于图增强的相关配置
    # MVCL相似度权重
    augment_weight: int = 0.5
    # 相似度阈值，用于判断两个元素之间的相似度是否足够高，默认为 0.8
    similarity_threshold: float = 0.8
    # 相似度前 k 个，可能用于选取相似度最高的前 k 个元素，默认为 10
    similarity_top_k: int = 10
    # 相似度最大值，默认为 1.0
    similarity_max: float = 1.0

    contrastive_mode: str="sampled"
    contrastive_sample_size: int=2048
    contrastive_num_negatives: int=255
    contrastive_bidirectional: bool="False"

