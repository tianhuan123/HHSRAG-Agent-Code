# 从 Core.Utils.YamlModel 模块导入 YamlModel 类，该类可能用于处理 YAML 格式的配置数据
from Core.Utils.YamlModel import YamlModel
# 从 dataclasses 模块导入 field 函数，用于在数据类中定义字段的默认值、工厂函数等
from dataclasses import field

# 定义 QueryConfig 类，继承自 YamlModel，用于管理查询相关的配置参数
class QueryConfig(YamlModel):
    # 被注释掉的配置，可能用于允许任意类型和额外的配置项
    # model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    # 查询类型，默认为 "qa"，代表问答类型的查询
    query_type: str = "qa"
    # 是否只需要上下文信息，默认为 False
    only_need_context: bool = False
    # 响应类型，默认为 "Multiple Paragraphs"，即多段落形式的响应
    response_type: str = "Multiple Paragraphs"
    # 查询的级别，默认为 2
    level: int = 2
    # 检索时返回的前 k 个结果数量，默认为 20
    top_k: int = 20
    # 邻居节点的数量，默认为 3
    nei_k: int = 3
    # HippoRAG 方法的默认文档数量，默认为 5
    num_doc: int = 5  # Default parameter for the HippoRAG

    # 朴素搜索相关配置
    # 文本单元的最大 token 数量，用于朴素搜索，默认为 12000
    naive_max_token_for_text_unit: int = 12000
    # 是否使用关键词，默认为 False
    use_keywords: bool = False
    # 是否使用社区信息，默认为 False
    use_communiy_info: bool = False

    # 本地搜索相关配置
    # 是否启用本地搜索，默认为 False
    enable_local: bool = False
    # 本地搜索中文本单元的最大 token 数量，默认为 4000（是 12000 的 0.33 倍左右）
    local_max_token_for_text_unit: int = 4000  # 12000 * 0.33
    # 本地搜索中社区报告的最大 token 数量，默认为 3200（是 12000 的 0.27 倍左右）
    local_max_token_for_community_report: int = 3200  # 12000 * 0.27
    # 本地社区是否只考虑单个，默认为 False
    local_community_single_one: bool = False
    # 是否使用社区信息，针对基于 MS - GraphRAG 的方法，默认为 False
    community_information: bool = False  # Open for MS - GraphRAG based method

    # 全局搜索相关配置
    # 全局搜索中社区的最小评分，默认为 0
    global_min_community_rating: float = 0
    # 全局搜索中最多考虑的社区数量，默认为 512
    global_max_consider_community: float = 512
    # 全局搜索中社区报告的最大 token 数量，默认为 16384
    global_max_token_for_community_report: int = 16384
    # 全局上下文的最大 token 数量，默认为 4000
    max_token_for_global_context: int = 4000
    # 全局特殊社区映射到大语言模型的额外参数，使用 field 函数定义默认值为一个字典
    global_special_community_map_llm_kwargs: dict = field(
        default_factory=lambda: {"response_format": {"type": "json_object"}}
    )
    # 是否使用全局查询，针对 LightRAG 和 GraphRAG 方法，默认为 False
    use_global_query: bool = False  # For LightRAG and GraphRAG
    # 是否使用社区，针对 LGraphRAG 和 GGraphRAG 方法，默认为 False
    use_community: bool = False  # True for LGraphRAG and GGraphRAG
    # 是否启用混合查询，针对 LightRAG 方法，默认为 False
    enable_hybrid_query: bool = False  # For LightRAG

    # IR - COT 相关配置
    # 最大的信息检索步骤数，默认为 2
    max_ir_steps: int = 2

    # HippoRAG 相关配置
    # 是否使用 PPR 增强，默认为 False
    augmentation_ppr: bool = False
    # 实体的最大 token 数量，默认为 2000
    entities_max_tokens: int = 2000
    # 关系的最大 token 数量，默认为 2000
    relationships_max_tokens: int = 2000

    # RAPTOR 相关配置
    # 是否使用树搜索，默认为 False
    tree_search: bool = False

    # TOG 相关配置
    # 搜索的深度，默认为 3
    depth: int = 3
    # 搜索的宽度，默认为 3
    width: int = 3

    # G - Retriever (GR) 相关配置
    # 最大文本长度，默认为 512
    max_txt_len: int = 512
    # 实体的前 k 个结果数量，默认为 3
    topk_e: int = 3
    # 实体的成本，默认为 0.5
    cost_e: float = 0.5

    # 医疗 GraphRAG 相关配置
    # 实体的前 k 个结果数量，默认为 10
    topk_entity: int = 10
    # 搜索的跳数，默认为 2
    k_hop: int = 2
    # 可以是 GraphConfig 类型，也可以先设为 None
    #graph: any = None
    #hhs
    subject_bonus: float = 0.15
    entity_lexical_bonus: float =0.20
    entity_lexical_penalty: float =0.05
    chunk_lexical_bonus: float =0.20
    chunk_lexical_penalty: float =0.05
    lexical_supplement_top_k:int= 5
    lexical_scan_limit: int=2000
    title_supplement_top_k: int=10
    occ_vote_top_k: int=5

    # ==========================================================
    enable_hypergraph_retrieval: bool=False
    theme_top_k: int=8
    structure_top_k_chunk: int=80
    w_structure: float=0.25
    w_theme: float=0.45
    w_micro: float=0.45
    w_granularity: float=0.10

    # ==========================================================
    # Route B merge 参数（原来写死在 _merge_baseline_with_structure 里）
    # ==========================================================
    merge_baseline_structure_agreement_bonus: float=0.08
    merge_theme_micro_agreement_bonus: float=0.05
    merge_baseline_rank_bonus_coef: float=0.06
    merge_structure_rank_bonus_coef: float=0.04
    merge_baseline_top3_anchor_bonus: float=0.03
    merge_structure_only_penalty_scale: float=0.90
    merge_structure_weight_scale_for_identity: float=0.65

    # ==========================================================
    # Route B：theme scoring 参数
    # 对应 _retrieve_theme_scores()
    # ==========================================================
    theme_subject_exact_bonus: float=2.0
    theme_subject_token_overlap_bonus: float=0.6

    theme_term_weight_parent: float=2.2
    theme_term_weight_mixed: float=1.6
    theme_term_weight_leaf: float=0.8

    theme_query_term_weight: float=1.0

    theme_reasoning_intent_base_bonus: float=0.6
    theme_reasoning_intent_per_hit_bonus: float=0.15
    theme_summary_intent_base_bonus: float=0.6
    theme_summary_intent_per_hit_bonus: float=0.15

    theme_entity_exact_bonus:float= 1.0
    theme_entity_token_overlap_bonus: float=0.4

    theme_size_bonus_small: float=0.25
    theme_size_bonus_medium: float=0.15
    theme_size_bonus_large: float=0.05

    theme_identity_penalty_scale: float=0.85

    # ==========================================================
    # Route B：micro scoring 参数
    # 对应 _entity_to_micro_expansion()
    # ==========================================================
    micro_entity_seed_default_bonus: float=0.55
    micro_entity_seed_subject_bonus:float= 0.80
    micro_entity_seed_first_term_bonus: float=0.65

    micro_subject_exact_bonus: float=0.8
    micro_subject_token_overlap_bonus: float=0.3
    micro_query_token_overlap_bonus: float=0.2

    micro_size_bonus_small: float=0.20
    micro_size_bonus_medium: float=0.28
    micro_size_bonus_large: float=0.15
    micro_size_bonus_xlarge: float=0.05

    micro_parent_scale: float=0.85
    micro_leaf_scale: float=1.05

    micro_chunk_subject_exact_bonus: float=0.9
    micro_chunk_subject_overlap_bonus: float=0.35
    micro_chunk_entity_overlap_bonus: float=0.35
    micro_chunk_subject_hit_unit_bonus: float=0.15
    micro_chunk_subject_hit_max_bonus: float=0.4
    micro_chunk_no_entity_penalty_scale:float= 0.85

    # ===== Route B v2: post-merge identity rerank =====
    routeb_enable_postmerge_identity_rerank: bool=False
    routeb_identity_rerank_top_n: int=30

    routeb_identity_exact_bonus:float= 0.22
    routeb_identity_all_tokens_bonus:float= 0.10
    routeb_identity_title_exact_bonus:float= 0.18

    routeb_identity_surname_only_penalty:float= 0.10
    routeb_identity_disambig_penalty: float=0.20
    routeb_identity_list_penalty: float=0.12
    routeb_identity_family_penalty: float=0.12
    routeb_identity_other_person_penalty:float= 0.10

    routeb_identity_structure_boost_scale:float= 0.60
    routeb_identity_baseline_anchor_bonus:float= 0.03

    # ===== Route B only: occupation voting gate =====
    routeb_occ_vote_enable_gate: bool= False
    routeb_occ_vote_weak_page_scale: float= 0.25
    routeb_occ_vote_reject_page_scale: float= 0.0
    routeb_occ_vote_same_name_min_pages: int=2

    routeb_occ_use_extraction_v2: bool=False  # |默认为false，

    routeb_occ_v1_backup_scale: float=0.65
    routeb_occ_max_v1_backup: float=2

    ea_top_k_chunks: int=8
    ea_rank_bonus_coef: float=0.10
    ea_chunk_score_coef: float=0.20
    ea_title_hint_bonus: float=0.20

    routeb_occ_split_compound_enable: bool=False
    routeb_occ_split_compound_max_parts: int=4

    routeb_occ_protected_compound_enable: bool=False
    routeb_occ_specific_tiebreak_bonus: str="1e-4"
    # ===== Week 1: SAEA =====
    routeb_enable_saea: bool=True
    saea_cross_page_bonus: float=0.12
    saea_broad_suppress_scale: float=0.85
    saea_page_conf_min: float=0.0
    # ===== Week 2: RouteB reasoning =====
    routeb_enable_reasoning: bool=True
    routeb_reason_merge_weight: float=0.6
    routeb_reason_alpha: float=0.20
    routeb_reason_beta: float=0.30
    routeb_reason_gamma: float=0.30
    routeb_reason_delta: float=0.20
    routeb_reason_subject_bonus: float=0.10
    routeb_reason_cross_gran_bonus: float=0.10
    routeb_reason_multi_path_bonus: float=0.08
    routeb_reason_theme_top_k: int=8
    routeb_reason_micro_top_k: int=12
    routeb_reason_path_top_k: int=50
    routeb_reason_chunk_top_k: int=20
    routeb_reason_identity_coef:float=0.35

    routeb_reason_min_path_score: float=0.15
    routeb_reason_max_paths_per_seed: int=8
    routeb_reason_max_paths_per_chunk: int=4
    routeb_reason_top_m_paths_per_chunk: int=2
    routeb_reason_diversity_bonus: float=0.03
    routeb_reason_chunk_zero_prior: float=0.05
    # ==========================================================
    # debug
    # ==========================================================
    debug_top_k: int=10
    # ===== task-aware retrieval profiles =====
    # 仅作为查询侧默认档位说明；真正执行时由 TaskSpec / RetrievalPlan 落地
    query_task_profiles: dict = field(
        default_factory=lambda: {
            "short_factoid": {
                "routea_weight": 0.70,
                "routeb_weight": 0.30,
                "reasoning_intensity": 0.15,
                "evidence_intensity": 0.70,
            },
            "multi_hop": {
                "routea_weight": 0.35,
                "routeb_weight": 0.65,
                "reasoning_intensity": 0.85,
                "evidence_intensity": 0.80,
            },
            "long_doc": {
                "routea_weight": 0.45,
                "routeb_weight": 0.55,
                "reasoning_intensity": 0.55,
                "evidence_intensity": 0.75,
            },
        }
    )
    # ==========================================================
    # Path-level metrics (PTR / AER / PCS)
    # ==========================================================
    path_metrics:dict = field(
        default_factory=lambda: {
            "enable_pcs": True,
            "pcs_bridge_weight": 0.40,
            "pcs_title_weight": 0.20,
            "pcs_subject_weight": 0.20,
            "pcs_answer_weight": 0.20,
        }
    )
    #查询阶段的动态检索 top-k / 候选选择性
    dynamic_retrieval: dict = field(
        default_factory=lambda: {
            "enable_selectivity_control": True,
            "base_dynamic_top_k": 10,
            "min_dynamic_top_k": 5,
            "max_dynamic_top_k": 30,
            "density_high_threshold": 0.20,
            "touched_theme_high_threshold": 4,
            "scv_risk_high_threshold": 0.4,

        }
    )
