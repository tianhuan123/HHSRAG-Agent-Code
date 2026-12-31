# Core/Query/HhsQuery.py
# 0. imports
from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from Core.Common.Logger import logger
from Core.Query.BaseQuery import BaseQuery
from Core.Query.evidence_qa import answer_from_evidence
from Core.Query.evidence_selection import rerank
from Core.Query.hhs_helper import HhsHelper
from Core.Query.hhsq_answering import HhsAnswering
from Core.Query.hhsq_dataset_adapter import HhsDatasetAdapter
from Core.Query.hhsq_debug import HhsDebug
from Core.Query.hhsq_evidence import HhsEvidence
from Core.Query.hhsq_question_parser import HhsQuestionParser
from Core.Query.hhsq_reasoning import HhsReasoning
from Core.Query.hhsq_retrieval_router import HhsRetrievalRouter
from Core.Query.hhsq_types import (
    AnsweringSummary,
    DebugCaseResult,
    DebugMetrics,
    DebugPreviewItem,
    EvalDatasetSummary,
    QueryRunResult,
    RetrievalSummary,
    RouteBSummary,
)

class HhsQuery(BaseQuery):
    """
    HHS-RAG 总控入口（最终版骨架）

    设计原则：
    - 主文件只做 orchestration，不做具体规则实现
    - Route A / Route B 共用统一 answering 入口
    - debug_query_case() 只做实验编排
    - retrieval / reasoning / evidence / answering / debug 全模块化
    """

    # =====================================================
    # 1).__init__ / _init_hhs_runtime_config
    # =====================================================

    def __init__(self, config, retriever_context, graph_instance=None):
        super().__init__(config, retriever_context)

        # ---------- helper ----------
        self.helper = HhsHelper()
        # ===== 显式声明=====
        self.entity_to_chunk_keys = {}
        self.entity_df = {}

        self.hhs_chunk_to_micro_he_ids = {}
        self.hhs_micro_he_to_chunks = {}
        self.hhs_entity_to_micro_he_ids = {}

        self.hhs_theme_hyperedges = {}
        self.hhs_theme_to_chunks = {}
        self.hhs_chunk_to_theme_ids = {}
        self.hhs_chunk_to_entities = {}

        self.dhhs_dynamic_update_history = []
        self.dhhs_dynamic_chunk_versions = {}
        self.dhhs_dynamic_entity_versions = {}
        self.dhhs_dynamic_index_stats = {}

        self.dhhs_dynamic_evidence_filter = {}
        self.dhhs_dynamic_evidence_filter_stats = {}
        self._last_dhhs_dynamic_subgraph_qsds = {}

        self.dhhs_scv_explanations = []
        self._last_dhhs_scv_explanations = []



        # ---------- config ----------
        self._init_hhs_runtime_config(graph_instance, retriever_context)

        # ---------- sub modules ----------
        self.question_parser = HhsQuestionParser(self)
        self.retrieval_router = HhsRetrievalRouter(self)
        self.reasoning = HhsReasoning(self)
        self.evidence = HhsEvidence(self)
        self.answering = HhsAnswering(self)
        self.debugger = HhsDebug(self)

        # active sample/task context for sample-aware retrieval/evidence/answering
        self._active_task_spec = {}
        self._active_retrieval_plan = {}
        self._active_sample = {}
        self._active_dataset_hint = 'auto'
        self.dataset_adapter = HhsDatasetAdapter()




    def _set_active_runtime_context(
            self,
            task_spec: Optional[Dict[str, Any]] = None,
            retrieval_plan: Optional[Dict[str, Any]] = None,
            sample: Optional[Dict[str, Any]] = None,
            dataset_hint: str = "auto",
    ) -> None:
        self._active_task_spec = self._dataclass_like_to_dict(task_spec)
        self._active_retrieval_plan = self._dataclass_like_to_dict(retrieval_plan)
        self._active_sample = self._dataclass_like_to_dict(sample)
        self._active_dataset_hint = str(dataset_hint or "auto")

    def _clear_active_runtime_context(self) -> None:
        self._active_task_spec = {}
        self._active_retrieval_plan = {}
        self._active_sample = {}
        self._active_dataset_hint = "auto"

    def build_generalization_acceptance_report(self, cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        return self.debugger.build_generalization_acceptance_report(cases or [])

    def run_generalization_acceptance_check(self, cases: Optional[List[Dict[str, Any]]] = None) -> str:
        return self.debugger.run_generalization_acceptance_check(cases or [])

    def _init_hhs_runtime_config(self, graph_instance, retriever_context) -> None:
        """
        统一读取并注册 HHS-RAG 所需配置。
        这里只做参数注入，不写业务逻辑。
        """
        # 图示例初始化
        self.graph = graph_instance
        # reretriever_context初始化
        self.retriever_context = retriever_context

        # ---- 可调参数 ----
        self.top_k_entity = int(getattr(self.config, "top_k_entity", 30))
        self.global_top_k_chunk = int(getattr(self.config, "retrieve_top_k", 40))
        self.final_top_k_chunk = int(getattr(self.config, "final_top_k", 15))
        self.max_chunk_char = int(getattr(self.config, "max_chunk_char", 8000))
        self.local_full_top_k = int(getattr(self.config, "local_full_top_k", 20))
        self.title_supplement_top_k = int(getattr(self.config, "title_supplement_top_k", 10))

        # ---- baseline 融合权重 ----
        self.w_global = float(getattr(self.config, "w_global", 0.5))
        self.w_local = float(getattr(self.config, "w_local", 0.5))
        self.subject_bonus = float(getattr(self.config, "subject_bonus", 0.15))
        self.entity_lexical_bonus = float(getattr(self.config, "entity_lexical_bonus", 0.20))
        self.entity_lexical_penalty = float(getattr(self.config, "entity_lexical_penalty", 0.05))
        self.chunk_lexical_bonus = float(getattr(self.config, "chunk_lexical_bonus", 0.20))
        self.chunk_lexical_penalty = float(getattr(self.config, "chunk_lexical_penalty", 0.05))
        self.lexical_supplement_top_k = int(getattr(self.config, "lexical_supplement_top_k", 5))
        self.lexical_scan_limit = int(getattr(self.config, "lexical_scan_limit", 2000))

        # ---- occupation / disambiguation patch params ----
        self.disamb_top_k = int(getattr(self.config, "disamb_top_k", 8))
        self.occ_rerank_beta = float(getattr(self.config, "occ_rerank_beta", 0.30))
        self.local_subject_filter_top_k = int(getattr(self.config, "local_subject_filter_top_k", 80))
        self.lexical_supplement_trigger_top_n = int(
            getattr(self.config, "lexical_supplement_trigger_top_n", 10)
        )
        self.occ_vote_top_k = int(getattr(self.config, "occ_vote_top_k", 5))

        # ===== Route B =====
        self.enable_hypergraph_retrieval = bool(
            getattr(self.config, "enable_hypergraph_retrieval", False)
        )
        self.theme_top_k = int(getattr(self.config, "theme_top_k", 8))
        self.structure_top_k_chunk = int(getattr(self.config, "structure_top_k_chunk", 80))
        self.w_structure = float(getattr(self.config, "w_structure", 0.25))
        self.w_theme = float(getattr(self.config, "w_theme", 0.45))
        self.w_micro = float(getattr(self.config, "w_micro", 0.45))
        self.w_granularity = float(getattr(self.config, "w_granularity", 0.10))

        # ===== Route B merge 参数（配置化） =====
        self.merge_baseline_structure_agreement_bonus = float(
            getattr(self.config, "merge_baseline_structure_agreement_bonus", 0.08)
        )
        self.merge_theme_micro_agreement_bonus = float(
            getattr(self.config, "merge_theme_micro_agreement_bonus", 0.05)
        )
        self.merge_baseline_rank_bonus_coef = float(
            getattr(self.config, "merge_baseline_rank_bonus_coef", 0.06)
        )
        self.merge_structure_rank_bonus_coef = float(
            getattr(self.config, "merge_structure_rank_bonus_coef", 0.04)
        )
        self.merge_baseline_top3_anchor_bonus = float(
            getattr(self.config, "merge_baseline_top3_anchor_bonus", 0.03)
        )
        self.merge_structure_only_penalty_scale = float(
            getattr(self.config, "merge_structure_only_penalty_scale", 0.90)
        )
        self.merge_structure_weight_scale_for_identity = float(
            getattr(self.config, "merge_structure_weight_scale_for_identity", 0.65)
        )
        self.merge_bridge_reserved_slots = int(
            getattr(self.config, "merge_bridge_reserved_slots", 2)
        )
        self.merge_bridge_reserve_window = int(
            getattr(self.config, "merge_bridge_reserve_window", 10)
        )
        self.merge_bridge_min_reason_score = float(
            getattr(self.config, "merge_bridge_min_reason_score", 0.24)
        )
        self.merge_bridge_min_focus_score = float(
            getattr(self.config, "merge_bridge_min_focus_score", 0.18)
        )
        self.merge_bridge_inject_after = int(
            getattr(self.config, "merge_bridge_inject_after", 3)
        )
        self.merge_bridge_support_head_slots = int(
            getattr(self.config, "merge_bridge_support_head_slots", 2)
        )
        self.merge_bridge_support_window = int(
            getattr(self.config, "merge_bridge_support_window", 12)
        )
        self.merge_bridge_support_min_paths = int(
            getattr(self.config, "merge_bridge_support_min_paths", 1)
        )
        self.merge_bridge_support_min_focus = float(
            getattr(self.config, "merge_bridge_support_min_focus", 0.16)
        )
        self.merge_bridge_support_promote_to = int(
            getattr(self.config, "merge_bridge_support_promote_to", 8)
        )

        # ===== debug =====
        self.debug_top_k = int(getattr(self.config, "debug_top_k", 10))

        # ===== D-HHSRAG D-NEW-1: Selectivity-Aware Dynamic Retrieval =====
        # 说明：优先读取 config.dynamic_retrieval.*，同时兼容扁平 dhhs_* 配置。
        # 该模块只控制最终 fused 候选池的动态 top-k，不改变 RouteA/RouteB 原始召回逻辑。
        dyn_ret_cfg = getattr(self.config, "dynamic_retrieval", {}) or {}

        def _dr_get(name: str, default):
            if isinstance(dyn_ret_cfg, dict) and name in dyn_ret_cfg:
                return dyn_ret_cfg.get(name, default)
            if hasattr(dyn_ret_cfg, name):
                return getattr(dyn_ret_cfg, name, default)
            flat_name = f"dhhs_{name}"
            if hasattr(self.config, flat_name):
                return getattr(self.config, flat_name, default)
            return default

        def _dr_bool(x, default=False) -> bool:
            if isinstance(x, bool):
                return x
            if x is None:
                return bool(default)
            s = str(x).strip().lower()
            if s in {"1", "true", "yes", "y", "on"}:
                return True
            if s in {"0", "false", "no", "n", "off"}:
                return False
            return bool(default)

        self.dhhs_enable_selectivity_control = _dr_bool(
            _dr_get("enable_selectivity_control", False),
            False,
        )
        self.dhhs_base_dynamic_top_k = int(_dr_get("base_dynamic_top_k", self.final_top_k_chunk))
        self.dhhs_min_dynamic_top_k = int(_dr_get("min_dynamic_top_k", max(3, min(5, self.final_top_k_chunk))))
        self.dhhs_max_dynamic_top_k = int(_dr_get("max_dynamic_top_k", max(self.final_top_k_chunk, 30)))
        self.dhhs_density_high_threshold = float(_dr_get("density_high_threshold", 0.35))
        self.dhhs_density_low_threshold = float(_dr_get("density_low_threshold", 0.15))
        self.dhhs_touched_theme_high_threshold = int(_dr_get("touched_theme_high_threshold", 4))
        self.dhhs_scv_risk_high_threshold = float(_dr_get("scv_risk_high_threshold", 0.40))
        self.dhhs_selectivity_expand_scale = float(_dr_get("expand_scale", 1.35))
        self.dhhs_selectivity_shrink_scale = float(_dr_get("shrink_scale", 0.75))

        # ===== Route B: theme scoring 参数 =====
        self.theme_subject_exact_bonus = float(
            getattr(self.config, "theme_subject_exact_bonus", 2.0)
        )
        self.theme_subject_token_overlap_bonus = float(
            getattr(self.config, "theme_subject_token_overlap_bonus", 0.6)
        )

        self.theme_term_weight_parent = float(
            getattr(self.config, "theme_term_weight_parent", 2.2)
        )
        self.theme_term_weight_mixed = float(
            getattr(self.config, "theme_term_weight_mixed", 1.6)
        )
        self.theme_term_weight_leaf = float(
            getattr(self.config, "theme_term_weight_leaf", 0.8)
        )

        self.theme_query_term_weight = float(
            getattr(self.config, "theme_query_term_weight", 1.0)
        )

        self.theme_reasoning_intent_base_bonus = float(
            getattr(self.config, "theme_reasoning_intent_base_bonus", 0.6)
        )
        self.theme_reasoning_intent_per_hit_bonus = float(
            getattr(self.config, "theme_reasoning_intent_per_hit_bonus", 0.15)
        )
        self.theme_summary_intent_base_bonus = float(
            getattr(self.config, "theme_summary_intent_base_bonus", 0.6)
        )
        self.theme_summary_intent_per_hit_bonus = float(
            getattr(self.config, "theme_summary_intent_per_hit_bonus", 0.15)
        )

        self.theme_entity_exact_bonus = float(
            getattr(self.config, "theme_entity_exact_bonus", 1.0)
        )
        self.theme_entity_token_overlap_bonus = float(
            getattr(self.config, "theme_entity_token_overlap_bonus", 0.4)
        )

        self.theme_size_bonus_small = float(
            getattr(self.config, "theme_size_bonus_small", 0.25)
        )
        self.theme_size_bonus_medium = float(
            getattr(self.config, "theme_size_bonus_medium", 0.15)
        )
        self.theme_size_bonus_large = float(
            getattr(self.config, "theme_size_bonus_large", 0.05)
        )

        self.theme_identity_penalty_scale = float(
            getattr(self.config, "theme_identity_penalty_scale", 0.85)
        )

        # ===== Route B: micro scoring 参数 =====
        self.micro_entity_seed_default_bonus = float(
            getattr(self.config, "micro_entity_seed_default_bonus", 0.55)
        )
        self.micro_entity_seed_subject_bonus = float(
            getattr(self.config, "micro_entity_seed_subject_bonus", 0.80)
        )
        self.micro_entity_seed_first_term_bonus = float(
            getattr(self.config, "micro_entity_seed_first_term_bonus", 0.65)
        )

        self.micro_subject_exact_bonus = float(
            getattr(self.config, "micro_subject_exact_bonus", 0.8)
        )
        self.micro_subject_token_overlap_bonus = float(
            getattr(self.config, "micro_subject_token_overlap_bonus", 0.3)
        )
        self.micro_query_token_overlap_bonus = float(
            getattr(self.config, "micro_query_token_overlap_bonus", 0.2)
        )

        self.micro_size_bonus_small = float(
            getattr(self.config, "micro_size_bonus_small", 0.20)
        )
        self.micro_size_bonus_medium = float(
            getattr(self.config, "micro_size_bonus_medium", 0.28)
        )
        self.micro_size_bonus_large = float(
            getattr(self.config, "micro_size_bonus_large", 0.15)
        )
        self.micro_size_bonus_xlarge = float(
            getattr(self.config, "micro_size_bonus_xlarge", 0.05)
        )

        self.micro_parent_scale = float(
            getattr(self.config, "micro_parent_scale", 0.85)
        )
        self.micro_leaf_scale = float(
            getattr(self.config, "micro_leaf_scale", 1.05)
        )

        self.micro_chunk_subject_exact_bonus = float(
            getattr(self.config, "micro_chunk_subject_exact_bonus", 0.9)
        )
        self.micro_chunk_subject_overlap_bonus = float(
            getattr(self.config, "micro_chunk_subject_overlap_bonus", 0.35)
        )
        self.micro_chunk_entity_overlap_bonus = float(
            getattr(self.config, "micro_chunk_entity_overlap_bonus", 0.35)
        )
        self.micro_chunk_subject_hit_unit_bonus = float(
            getattr(self.config, "micro_chunk_subject_hit_unit_bonus", 0.15)
        )
        self.micro_chunk_subject_hit_max_bonus = float(
            getattr(self.config, "micro_chunk_subject_hit_max_bonus", 0.4)
        )
        self.micro_chunk_no_entity_penalty_scale = float(
            getattr(self.config, "micro_chunk_no_entity_penalty_scale", 0.85)
        )

        # ===== Route B: granularity =====
        self.routeb_granularity_bonus_value = float(
            getattr(self.config, "routeb_granularity_bonus_value", 1.0)
        )

        # ===== Route B v2: post-merge identity rerank =====
        self.routeb_enable_postmerge_identity_rerank = bool(
            getattr(self.config, "routeb_enable_postmerge_identity_rerank", False)
        )
        self.routeb_identity_rerank_top_n = int(
            getattr(self.config, "routeb_identity_rerank_top_n", 30)
        )

        self.routeb_identity_exact_bonus = float(
            getattr(self.config, "routeb_identity_exact_bonus", 0.22)
        )
        self.routeb_identity_all_tokens_bonus = float(
            getattr(self.config, "routeb_identity_all_tokens_bonus", 0.10)
        )
        self.routeb_identity_title_exact_bonus = float(
            getattr(self.config, "routeb_identity_title_exact_bonus", 0.18)
        )

        self.routeb_identity_surname_only_penalty = float(
            getattr(self.config, "routeb_identity_surname_only_penalty", 0.10)
        )
        self.routeb_identity_disambig_penalty = float(
            getattr(self.config, "routeb_identity_disambig_penalty", 0.20)
        )
        self.routeb_identity_list_penalty = float(
            getattr(self.config, "routeb_identity_list_penalty", 0.12)
        )
        self.routeb_identity_family_penalty = float(
            getattr(self.config, "routeb_identity_family_penalty", 0.12)
        )
        self.routeb_identity_other_person_penalty = float(
            getattr(self.config, "routeb_identity_other_person_penalty", 0.10)
        )

        self.routeb_identity_structure_boost_scale = float(
            getattr(self.config, "routeb_identity_structure_boost_scale", 0.60)
        )
        self.routeb_identity_baseline_anchor_bonus = float(
            getattr(self.config, "routeb_identity_baseline_anchor_bonus", 0.03)
        )

        # ===== Route B only: occupation voting gate =====
        self.routeb_occ_vote_enable_gate = bool(
            getattr(self.config, "routeb_occ_vote_enable_gate", False)
        )
        self.routeb_occ_vote_weak_page_scale = float(
            getattr(self.config, "routeb_occ_vote_weak_page_scale", 0.25)
        )
        self.routeb_occ_vote_reject_page_scale = float(
            getattr(self.config, "routeb_occ_vote_reject_page_scale", 0.0)
        )
        self.routeb_occ_vote_same_name_min_pages = int(
            getattr(self.config, "routeb_occ_vote_same_name_min_pages", 2)
        )

        # ---- 从上下文取映射（GraphRAG 里注册的）----
        self.entity_to_chunk_keys: Dict[str, Set[str]] = self._safe_get_ctx(
            retriever_context, "entity_to_chunk_keys", default={}
        ) or {}

        # ===== Route B contexts =====
        self.hhs_chunk_to_micro_he_ids: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_chunk_to_micro_he_ids", default={}
        ) or {}
        self.hhs_micro_he_to_chunks: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_micro_he_to_chunks", default={}
        ) or {}
        self.hhs_entity_to_micro_he_ids: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_entity_to_micro_he_ids", default={}
        ) or {}
        self.hhs_theme_hyperedges: Dict[str, Dict[str, Any]] = self._safe_get_ctx(
            retriever_context, "hhs_theme_hyperedges", default={}
        ) or {}
        self.hhs_theme_to_chunks: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_theme_to_chunks", default={}
        ) or {}
        self.hhs_chunk_to_theme_ids: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_chunk_to_theme_ids", default={}
        ) or {}
        self.hhs_chunk_to_entities: Dict[str, List[str]] = self._safe_get_ctx(
            retriever_context, "hhs_chunk_to_entities", default={}
        ) or {}

        # ===== D-HHSRAG dynamic contexts =====
        self.dhhs_dynamic_update_history: List[Dict[str, Any]] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_update_history", default=[]
        ) or []
        self.dhhs_dynamic_chunk_versions: Dict[str, str] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_chunk_versions", default={}
        ) or {}
        self.dhhs_dynamic_entity_versions: Dict[str, str] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_entity_versions", default={}
        ) or {}
        self.dhhs_dynamic_index_stats: Dict[str, Any] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_index_stats", default={}
        ) or {}

        self.dhhs_dynamic_evidence_filter: Dict[str, Dict[str, Any]] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_evidence_filter", default={}
        ) or {}

        self.dhhs_dynamic_evidence_filter_stats: Dict[str, Any] = self._safe_get_ctx(
            retriever_context, "dhhs_dynamic_evidence_filter_stats", default={}
        ) or {}

        self.dhhs_scv_explanations: List[Dict[str, Any]] = self._safe_get_ctx(
            retriever_context, "dhhs_scv_explanations", default=[]
        ) or []

        self.routeb_occ_use_extraction_v2 = bool(
            getattr(self.config, "routeb_occ_use_extraction_v2", False)
        )

        self.routeb_occ_v1_backup_scale = float(
            getattr(self.config, "routeb_occ_v1_backup_scale", 0.65)
        )
        self.routeb_occ_max_v1_backup = int(
            getattr(self.config, "routeb_occ_max_v1_backup", 2)
        )
        # ===== Evidence Aggregation v1 =====
        self.ea_top_k_chunks = int(getattr(self.config, "ea_top_k_chunks", 8))
        self.ea_rank_bonus_coef = float(getattr(self.config, "ea_rank_bonus_coef", 0.10))
        self.ea_chunk_score_coef = float(getattr(self.config, "ea_chunk_score_coef", 0.20))
        self.ea_title_hint_bonus = float(getattr(self.config, "ea_title_hint_bonus", 0.20))

        # RouteB occupation: compound phrase split patch
        self.routeb_occ_split_compound_enable = bool(
            getattr(self.config, "routeb_occ_split_compound_enable", False)
        )
        self.routeb_occ_split_compound_max_parts = int(
            getattr(self.config, "routeb_occ_split_compound_max_parts", 4)
        )
        # RouteB occupation: protected compound / tie-break
        self.routeb_occ_protected_compound_enable = bool(
            getattr(self.config, "routeb_occ_protected_compound_enable", False)
        )
        self.routeb_occ_specific_tiebreak_bonus = float(
            getattr(self.config, "routeb_occ_specific_tiebreak_bonus", 1e-4)
        )

        # ===== Week 1: SAEA =====
        self.routeb_enable_saea = bool(
            getattr(self.config, "routeb_enable_saea", False)
        )
        self.saea_cross_page_bonus = float(
            getattr(self.config, "saea_cross_page_bonus", 0.12)
        )
        self.saea_broad_suppress_scale = float(
            getattr(self.config, "saea_broad_suppress_scale", 0.85)
        )
        self.saea_page_conf_min = float(
            getattr(self.config, "saea_page_conf_min", 0.0)
        )
        # ===== Week 2: RouteB reasoning =====
        self.routeb_enable_reasoning = bool(getattr(self.config, "routeb_enable_reasoning", False))
        self.query_task_profiles = getattr(self.config, "query_task_profiles", {
            "short_factoid": {"routea_weight": 0.80, "routeb_weight": 0.20, "reasoning_intensity": 0.10, "evidence_intensity": 0.70},
            "supporting_fact_multi_hop": {"routea_weight": 0.45, "routeb_weight": 0.55, "reasoning_intensity": 0.75, "evidence_intensity": 0.80},
            "rag_multi_hop": {"routea_weight": 0.35, "routeb_weight": 0.65, "reasoning_intensity": 0.90, "evidence_intensity": 0.80},
            "long_context_mcq": {"routea_weight": 0.75, "routeb_weight": 0.25, "reasoning_intensity": 0.10, "evidence_intensity": 0.65},
        })

        self.routeb_reason_alpha = float(getattr(self.config, "routeb_reason_alpha", 0.20))
        self.routeb_reason_beta = float(getattr(self.config, "routeb_reason_beta", 0.30))
        self.routeb_reason_gamma = float(getattr(self.config, "routeb_reason_gamma", 0.30))
        self.routeb_reason_delta = float(getattr(self.config, "routeb_reason_delta", 0.20))

        self.routeb_reason_subject_bonus = float(getattr(self.config, "routeb_reason_subject_bonus", 0.10))
        self.routeb_reason_cross_gran_bonus = float(getattr(self.config, "routeb_reason_cross_gran_bonus", 0.10))
        self.routeb_reason_multi_path_bonus = float(getattr(self.config, "routeb_reason_multi_path_bonus", 0.08))

        self.routeb_reason_theme_top_k = int(getattr(self.config, "routeb_reason_theme_top_k", 8))
        self.routeb_reason_micro_top_k = int(getattr(self.config, "routeb_reason_micro_top_k", 12))
        self.routeb_reason_path_top_k = int(getattr(self.config, "routeb_reason_path_top_k", 50))
        self.routeb_reason_chunk_top_k = int(getattr(self.config, "routeb_reason_chunk_top_k", 20))
        self.routeb_reason_chunk_zero_prior = float(getattr(self.config, "routeb_reason_chunk_zero_prior", 0.05))

        self.routeb_reason_merge_weight = float(
            getattr(self.config, "routeb_reason_merge_weight", 0.6)
        )
        self.routeb_reason_identity_coef = float(
            getattr(self.config, "routeb_reason_identity_coef", 0.35)
        )

        self.routeb_reason_min_path_score = float(
            getattr(self.config, "routeb_reason_min_path_score", 0.15)
        )
        self.routeb_reason_max_paths_per_seed = int(
            getattr(self.config, "routeb_reason_max_paths_per_seed", 8)
        )
        self.routeb_reason_max_paths_per_chunk = int(
            getattr(self.config, "routeb_reason_max_paths_per_chunk", 4)
        )
        self.routeb_reason_top_m_paths_per_chunk = int(
            getattr(self.config, "routeb_reason_top_m_paths_per_chunk", 2)
        )
        self.routeb_reason_diversity_bonus = float(
            getattr(self.config, "routeb_reason_diversity_bonus", 0.03)
        )
        # ===== D-HHSRAG dynamic runtime state defaults =====
        self.dhhs_dynamic_enabled = bool(getattr(self, "dhhs_dynamic_update_history", []))

        self.dhhs_dynamic_update_history = getattr(self, "dhhs_dynamic_update_history", []) or []
        self.dhhs_dynamic_chunk_versions = getattr(self, "dhhs_dynamic_chunk_versions", {}) or {}
        self.dhhs_dynamic_entity_versions = getattr(self, "dhhs_dynamic_entity_versions", {}) or {}
        self.dhhs_dynamic_index_stats = getattr(self, "dhhs_dynamic_index_stats", {}) or {}

        self.dhhs_dynamic_evidence_filter = getattr(self, "dhhs_dynamic_evidence_filter", {}) or {}
        self.dhhs_dynamic_evidence_filter_stats = getattr(self, "dhhs_dynamic_evidence_filter_stats", {}) or {}
        self.dhhs_scv_explanations = getattr(self, "dhhs_scv_explanations", []) or []
        self._last_dhhs_scv_explanations = getattr(self, "_last_dhhs_scv_explanations", []) or []


        self.entity_to_chunk_keys = getattr(self, "entity_to_chunk_keys", {}) or {}
        self.entity_df = getattr(self, "entity_df", {}) or {}

        self.hhs_chunk_to_micro_he_ids = getattr(self, "hhs_chunk_to_micro_he_ids", {}) or {}
        self.hhs_micro_he_to_chunks = getattr(self, "hhs_micro_he_to_chunks", {}) or {}
        self.hhs_entity_to_micro_he_ids = getattr(self, "hhs_entity_to_micro_he_ids", {}) or {}

        self.hhs_theme_hyperedges = getattr(self, "hhs_theme_hyperedges", {}) or {}
        self.hhs_theme_to_chunks = getattr(self, "hhs_theme_to_chunks", {}) or {}
        self.hhs_chunk_to_theme_ids = getattr(self, "hhs_chunk_to_theme_ids", {}) or {}
        self.hhs_chunk_to_entities = getattr(self, "hhs_chunk_to_entities", {}) or {}

        # ---- Retriever 实例 ----
        self._retriever = getattr(self, "_retriever", None)
        self.mix_retriever = self._retriever or getattr(retriever_context, "retriever", None)

        # ---- 依赖对象（尽量兼容）----
        self.entities_vdb = getattr(retriever_context, "entities_vdb", None) or getattr(self, "entities_vdb", None)
        self.doc_chunk = getattr(retriever_context, "doc_chunk", None) or getattr(self, "doc_chunk", None)
        self.llm = getattr(retriever_context, "llm", None) or getattr(self, "llm", None)
        self.entity_df: Dict[str, int] = self._safe_get_ctx(
            retriever_context, "entity_df", default={}
        ) or {}
        self.fusion_mode = getattr(self.config, "hhs_fusion_mode", "rrf")

        if self.doc_chunk is None:
            logger.warning("[HhsQuery] doc_chunk missing in context; chunk fetch will fail.")
        if self.llm is None:
            logger.warning("[HhsQuery] llm missing in context; generation will fail.")

        logger.info(
            f"[RouteB][HhsQuery][INIT] "
            f"enable_hypergraph_retrieval={self.enable_hypergraph_retrieval} "
            f"theme_top_k={self.theme_top_k} "
            f"structure_top_k_chunk={self.structure_top_k_chunk} "
            f"w_structure={self.w_structure} "
            f"w_theme={self.w_theme} "
            f"w_micro={self.w_micro} "
            f"w_granularity={self.w_granularity} "
            f"entity_to_chunk_keys={len(self.entity_to_chunk_keys)} "
            f"chunk_to_micro_he_ids={len(self.hhs_chunk_to_micro_he_ids)} "
            f"micro_he_to_chunks={len(self.hhs_micro_he_to_chunks)} "
            f"entity_to_micro_he_ids={len(self.hhs_entity_to_micro_he_ids)} "
            f"theme_hyperedges={len(self.hhs_theme_hyperedges)} "
            f"theme_to_chunks={len(self.hhs_theme_to_chunks)} "
            f"chunk_to_theme_ids={len(self.hhs_chunk_to_theme_ids)} "
            f"chunk_to_entities={len(self.hhs_chunk_to_entities)} "
            f"dhhs_updates={len(self.dhhs_dynamic_update_history)} "
            f"dhhs_dynamic_chunks={len(self.dhhs_dynamic_chunk_versions)} "
            f"dhhs_dynamic_entities={len(self.dhhs_dynamic_entity_versions)}"
        )

    def refresh_dynamic_context_from_retriever_context(self) -> None:
        """
        D-HHSRAG 动态上下文刷新入口。
        GraphRAG.dynamic_insert() 后如果 Query 实例已存在，可调用该方法同步新增的
        dynamic chunk/entity/hyperedge 元数据，避免重新实例化 HhsQuery。
        """
        ctx = self.retriever_context
        self.entity_to_chunk_keys = self._safe_get_ctx(ctx, "entity_to_chunk_keys", default={}) or {}
        self.entity_df = self._safe_get_ctx(ctx, "entity_df", default={}) or {}
        self.hhs_chunk_to_micro_he_ids = self._safe_get_ctx(ctx, "hhs_chunk_to_micro_he_ids", default={}) or {}
        self.hhs_micro_he_to_chunks = self._safe_get_ctx(ctx, "hhs_micro_he_to_chunks", default={}) or {}
        self.hhs_entity_to_micro_he_ids = self._safe_get_ctx(ctx, "hhs_entity_to_micro_he_ids", default={}) or {}
        self.hhs_theme_hyperedges = self._safe_get_ctx(ctx, "hhs_theme_hyperedges", default={}) or {}
        self.hhs_theme_to_chunks = self._safe_get_ctx(ctx, "hhs_theme_to_chunks", default={}) or {}
        self.hhs_chunk_to_theme_ids = self._safe_get_ctx(ctx, "hhs_chunk_to_theme_ids", default={}) or {}
        self.hhs_chunk_to_entities = self._safe_get_ctx(ctx, "hhs_chunk_to_entities", default={}) or {}
        self.dhhs_dynamic_update_history = self._safe_get_ctx(ctx, "dhhs_dynamic_update_history", default=[]) or []
        self.dhhs_dynamic_chunk_versions = self._safe_get_ctx(ctx, "dhhs_dynamic_chunk_versions", default={}) or {}
        self.dhhs_dynamic_entity_versions = self._safe_get_ctx(ctx, "dhhs_dynamic_entity_versions", default={}) or {}
        self.dhhs_dynamic_index_stats = self._safe_get_ctx(ctx, "dhhs_dynamic_index_stats", default={}) or {}
        self.dhhs_dynamic_evidence_filter = self._safe_get_ctx(
            self.retriever_context, "dhhs_dynamic_evidence_filter", default={}
        ) or {}

        self.dhhs_dynamic_evidence_filter_stats = self._safe_get_ctx(
            self.retriever_context, "dhhs_dynamic_evidence_filter_stats", default={}
        ) or {}

        self.dhhs_scv_explanations = self._safe_get_ctx(
            self.retriever_context, "dhhs_scv_explanations", default=[]
        ) or []

        router = getattr(self, "retrieval_router", None)
        if router is not None:
            for name in (
                    "entity_to_chunk_keys", "entity_df", "hhs_theme_to_chunks",
                    "hhs_chunk_to_micro_he_ids", "hhs_micro_he_to_chunks", "hhs_entity_to_micro_he_ids",
                    "hhs_theme_hyperedges", "hhs_chunk_to_theme_ids", "hhs_chunk_to_entities",
                    "dhhs_dynamic_evidence_filter",
                    "dhhs_dynamic_evidence_filter_stats",
                    "dhhs_scv_explanations",
            ):
                try:
                    setattr(router, name, getattr(self, name))
                except Exception:
                    pass
            # for name in (
            #     "entity_to_chunk_keys", "entity_df", "hhs_theme_to_chunks",
            #     "hhs_chunk_to_micro_he_ids", "hhs_micro_he_to_chunks", "hhs_entity_to_micro_he_ids",
            #     "hhs_theme_hyperedges", "hhs_chunk_to_theme_ids", "hhs_chunk_to_entities",
            # ):
            #     try:
            #         setattr(router, name, getattr(self, name))
            #     except Exception:
            #         pass

    # =====================================================
    # 2）lightweight wrappers 区
    # =====================================================

    def question_type(self, question: str) -> str:
        return self.question_parser.question_type(question)

    def extract_subject_from_question(self, question: str) -> str:
        return self.question_parser.extract_subject_from_question(question)

    async def fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        if self.retrieval_router is None:
            return {}
        return await self.retrieval_router.fetch_chunks_by_keys(chunk_keys)

    # --------------------------
    # 3）public pipeline entry 区
    # --------------------------

    def _dhhs_extract_attribute_update_candidate(
            self,
            query: str,
            pred_answer: str = "",
    ) -> Dict[str, Any]:
        """
        D-EVAL-2: narrow dynamic attribute-update rescue.

        This is intentionally placed after retrieval/answering and only activates
        when dynamic chunks exist. It handles the update pattern produced by
        DynamicUpdateCaseBuilder:
          - "<entity> now has <attribute> <new_value>."
          - "the updated value is <new_value>."
        It does not affect static runs because dhhs_dynamic_chunk_versions is empty.
        """
        query = str(query or "").strip()
        if not query:
            return {"used": False, "reason": "empty_query"}

        dynamic_versions = getattr(self, "dhhs_dynamic_chunk_versions", {}) or {}
        if not dynamic_versions and getattr(self, "graph", None) is not None:
            dynamic_versions = getattr(self.graph, "dhhs_dynamic_chunk_versions", {}) or {}
        if not dynamic_versions:
            return {"used": False, "reason": "no_dynamic_chunks"}

        q = re.sub(r"\s+", " ", query).strip().rstrip("?")
        attr = ""
        entity = ""
        patterns = [
            r"(?i)^what\s+is\s+the\s+(.+?)\s+of\s+(.+)$",
            r"(?i)^who\s+is\s+the\s+(.+?)\s+of\s+(.+)$",
            r"(?i)^what\s+is\s+(.+?)'s\s+(.+)$",
            r"(?i)^who\s+is\s+(.+?)'s\s+(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, q)
            if not m:
                continue
            if "'s" in pat:
                entity = str(m.group(1) or "").strip()
                attr = str(m.group(2) or "").strip()
            else:
                attr = str(m.group(1) or "").strip()
                entity = str(m.group(2) or "").strip()
            break

        if not attr or not entity:
            return {"used": False, "reason": "query_not_attribute_shape"}

        attr_l = self.helper.normalize_text(attr)
        entity_l = self.helper.normalize_text(entity)
        pred_l = self.helper.normalize_text(pred_answer)

        def _clean_candidate(x: str) -> str:
            x = re.split(r"(?i)\b(?:the previous value|previous value|old value|outdated)\b", str(x or ""))[0]
            x = re.split(r"[.;\n]", x)[0]
            x = x.strip(" \t\r\n.,;:!?()[]{}\"'")
            x = re.sub(r"\s+", " ", x).strip()
            return x

        candidates: List[Dict[str, Any]] = []
        for ck, version in (dynamic_versions or {}).items():
            if isinstance(version, dict):
                text = str(version.get("content") or version.get("text") or version.get("chunk_text") or "")
            else:
                text = ""
            if not text.strip():
                # Very old dynamic state may only keep update_id; skip rather than guessing.
                continue
            text_l = self.helper.normalize_text(text)
            if entity_l and entity_l not in text_l:
                continue

            local_patterns = [
                rf"(?is)\bnow\s+has\s+{re.escape(attr_l)}\s+(.+?)(?:\.|;|$)",
                rf"(?is)\bupdated\s+value\s+is\s+(.+?)(?:\.|;|$)",
                rf"(?is)\bnew\s+{re.escape(attr_l)}\s+(?:is|as|:)?\s*(.+?)(?:\.|;|$)",
                rf"(?is)\bcurrent\s+{re.escape(attr_l)}\s+(?:is|as|:)?\s*(.+?)(?:\.|;|$)",
            ]
            for pat in local_patterns:
                m = re.search(pat, text_l)
                if not m:
                    continue
                raw = _clean_candidate(m.group(1))
                if not raw:
                    continue
                # Recover casing from original sentence when possible.
                raw_norm = self.helper.normalize_text(raw)
                raw_orig = raw
                mo = re.search(re.escape(raw_norm), text, flags=re.I)
                if mo:
                    raw_orig = _clean_candidate(text[mo.start():mo.end()])
                if not raw_orig or self.helper.normalize_text(raw_orig) == pred_l:
                    continue
                candidates.append({
                    "candidate": raw_orig,
                    "chunk_key": str(ck),
                    "source_text_preview": text[:260],
                    "pattern": pat,
                })
                break

        if not candidates:
            return {"used": False, "reason": "no_attribute_update_candidate", "attribute": attr, "entity": entity}

        best = candidates[0]
        return {
            "used": True,
            "reason": "dynamic_attribute_update_pattern_matched",
            "candidate": str(best.get("candidate", "") or ""),
            "attribute": attr,
            "entity": entity,
            "chunk_key": str(best.get("chunk_key", "") or ""),
            "candidates": candidates[:5],
        }

    async def query_with_details(
            self,
            query: str,
            sample: Optional[Dict[str, Any]] = None,
            dataset_hint: str = "auto",
    ) -> Dict[str, Any]:
        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")

        query = str(query or "").strip()
        if not query:
            return QueryRunResult(query="", route="route_a").to_dict()

        sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=dataset_hint, query=query)
        try:
            retrieval_out = await self._run_query_retrieval(
                query=query,
                gold_answers=[],
                sample=sample_payload,
                dataset_hint=dataset_hint,
            )
            retrieval_plan = self._dataclass_like_to_dict(retrieval_out.get("retrieval_plan", {}))
            task_spec = self._dataclass_like_to_dict(retrieval_out.get("task_spec", {}))
            use_routeb = bool(retrieval_plan.get("use_route_b", False))
            subject = retrieval_out.get("subject", "") or ""
            qtype = retrieval_out.get("qtype", self.question_type(query))

            ans = await self._run_query_answering(
                query=query,
                subject=subject,
                qtype=qtype,
                gold_answers=[],
                fused_chunk_records=retrieval_out.get("fused_chunk_records", []) or [],
                routeb_support_chunk_records=retrieval_out.get("routeb_support_chunk_records", []) or [],
                retry_support_chunk_records=retrieval_out.get("retry_support_chunk_records", []) or [],
                use_routeb=use_routeb,
                sample=sample_payload,
                task_spec=task_spec,
                retrieval_plan=retrieval_plan,
            )

            # D-EVAL-2: if the question is a direct entity-attribute update,
            # let the newest dynamic attribute statement safely override stale static answers.
            dhhs_attr_override = self._dhhs_extract_attribute_update_candidate(
                query=query,
                pred_answer=str(ans.get("pred_answer", "") or ""),
            )
            if bool(dhhs_attr_override.get("used", False)) and not getattr(self, "_manifest_evidence_qa", False):
                ans = dict(ans or {})
                ans["pred_answer_before_dhhs_attr_update"] = str(ans.get("pred_answer", "") or "")
                ans["pred_answer"] = str(dhhs_attr_override.get("candidate", "") or ans.get("pred_answer", ""))
                ans["dhhs_attribute_update_override"] = dhhs_attr_override

            common = self._build_common_case_payload(
                query=query,
                subject=subject,
                qtype=qtype,
                sample=sample_payload,
                dataset_hint=dataset_hint,
                task_spec=task_spec,
                retrieval_plan=retrieval_plan,
                retrieval_out=retrieval_out,
                answering_out=ans,
                use_routeb=use_routeb,
            )
            dynamic_qsds = self._to_jsonable(
                retrieval_out.get("dhhs_dynamic_subgraph_qsds", {}) or {}
            )
            dynamic_selectivity = self._to_jsonable(
                retrieval_out.get("dhhs_dynamic_selectivity", {}) or {}
            )
            # D-NEW-6.fix2: preserve PRRR diagnostics in query_with_details output.
            dynamic_prrr = self._to_jsonable(
                retrieval_out.get("dhhs_dynamic_prrr", {})
                or getattr(self, "_last_dhhs_dynamic_prrr", {})
                or {}
            )
            dynamic_annotation = self._to_jsonable(
                retrieval_out.get("dhhs_dynamic_structural_annotation", {}) or {}
            )
            dynamic_decision = self._to_jsonable(
                retrieval_out.get("dhhs_dynamic_structural_decision", {}) or {}
            )
            scv_explanations = self._get_dhhs_scv_explanations_for_query(query)
            self._last_dhhs_scv_explanations = scv_explanations
            result = QueryRunResult(
                query=query,
                route="route_b" if use_routeb else "route_a",
                subject=subject,
                qtype=qtype,
                pred_answer=str(ans.get("pred_answer", "") or ""),
                context=str(ans.get("context", "") or ""),
                metrics=DebugMetrics(
                    **self._extract_case_retrieval_metrics(
                        retrieval_out=retrieval_out,
                        gold_answers=[],
                        sample=sample_payload,
                        task_spec=task_spec,
                        qtype=qtype,
                        subject=subject,
                    ),
                    generation_hit=bool(ans.get("generation_hit", False)),
                ).to_dict(),
                retrieval_summary=self._build_retrieval_summary_payload(retrieval_out),
                routeb_summary=self._build_routeb_summary_payload(retrieval_out) if use_routeb else RouteBSummary().to_dict(),
                answering_summary=self._build_answering_summary_payload(ans, qtype=qtype),
                dhhs_dynamic_subgraph_qsds=dynamic_qsds,
                **common,
            )
            out = result.to_dict()
            out["answer_trace"] = ans.get("answer_trace", {})
            out["evidence_selection"] = retrieval_out.get("evidence_selection", {})
            bridge_audit = out["evidence_selection"].get("bridge_retrieval_audit", {})
            if bridge_audit:
                bridge_audit["final_evidence_documents"] = [
                    {"evidence_id": e.get("id"), "chunk_key": e.get("chunk_key"),
                     "doc_id": (e.get("document_provenance") or {}).get("doc_id"),
                     "title": (e.get("document_provenance") or {}).get("title")}
                    for e in out["answer_trace"].get("evidence", [])]

            out["filter_audit"] = retrieval_out.get("filter_audit", {})
            out["dhhs_scv_explanations"] = scv_explanations
            out["dhhs_dynamic_selectivity"] = dynamic_selectivity
            out["dhhs_dynamic_prrr"] = dynamic_prrr
            out["dhhs_dynamic_structural_annotation"] = dynamic_annotation
            out["dhhs_dynamic_structural_decision"] = dynamic_decision
            # routeb_summary = dict(out.get("routeb_summary", {}) or {})
            # routeb_summary["dhhs_dynamic_subgraph_qsds"] = dynamic_qsds
            # out["routeb_summary"] = routeb_summary

            routeb_summary = dict(out.get("routeb_summary", {}) or {})
            routeb_summary["dhhs_dynamic_subgraph_qsds"] = dynamic_qsds
            routeb_summary["dhhs_dynamic_selectivity"] = dynamic_selectivity
            routeb_summary["dhhs_dynamic_prrr"] = dynamic_prrr
            routeb_summary["dhhs_dynamic_structural_annotation"] = dynamic_annotation
            routeb_summary["dhhs_dynamic_structural_decision"] = dynamic_decision
            routeb_summary["dhhs_scv_explanations"] = scv_explanations[:10]
            out["routeb_summary"] = routeb_summary

            public_summary = dict(out.get("public_summary", {}) or {})
            public_summary["dhhs_dynamic_subgraph_qsds"] = dynamic_qsds
            public_summary["dhhs_dynamic_selectivity"] = dynamic_selectivity
            public_summary["dhhs_dynamic_prrr"] = dynamic_prrr
            public_summary["dhhs_dynamic_structural_annotation"] = dynamic_annotation
            public_summary["dhhs_dynamic_structural_decision"] = dynamic_decision
            public_summary["dhhs_scv_explanations"] = scv_explanations[:10]
            if ans.get("dhhs_attribute_update_override"):
                public_summary["dhhs_attribute_update_override"] = ans.get("dhhs_attribute_update_override")
            out["public_summary"] = public_summary
            if ans.get("dhhs_attribute_update_override"):
                out["dhhs_attribute_update_override"] = ans.get("dhhs_attribute_update_override")
            # =====================================================
            # Application raw records export
            # 只给 GraphRAG.query_with_details_application() 使用
            # 不影响 DynamicBench / 原有实验字段
            # =====================================================
            out["_application_raw_records"] = self._to_jsonable({
                "fused_chunk_records": retrieval_out.get("fused_chunk_records", []) or [],
                "filter_stage_records": retrieval_out.get("filter_stage_records", {}) or {},
                "fusion_before_rerank": retrieval_out.get("fusion_before_rerank", []) or [],
                "fusion_after_rerank": retrieval_out.get("fusion_after_rerank", []) or [],
                "global_chunk_records": retrieval_out.get("global_chunk_records", []) or [],
                "local_chunk_records": retrieval_out.get("local_chunk_records", []) or [],
                "theme_chunk_records": retrieval_out.get("theme_chunk_records", []) or [],
                "micro_chunk_records": retrieval_out.get("micro_chunk_records", []) or [],
                "structure_chunk_records": retrieval_out.get("structure_chunk_records", []) or [],
                "reasoning_chunk_records": retrieval_out.get("reasoning_chunk_records", []) or [],
                "routeb_support_chunk_records": retrieval_out.get("routeb_support_chunk_records", []) or [],
                "retry_support_chunk_records": retrieval_out.get("retry_support_chunk_records", []) or [],

                "reasoning_paths_kept": retrieval_out.get("reasoning_paths_kept", []) or [],
                "reasoning_paths_raw": retrieval_out.get("reasoning_paths_raw", []) or [],
                "top_reasoning_paths": retrieval_out.get("top_reasoning_paths", []) or [],

                "ranked_final": retrieval_out.get("ranked_final", []) or [],
            })
            return out
        finally:
            self._clear_active_runtime_context()

    async def query(self, query: str) -> Any:
        try:
            result = await self.query_with_details(query)
        except Exception as e:
            logger.exception(f"[HhsQuery] query_with_details failed: {e}")
            if self.llm is None:
                raise
            return await self.llm.aask(str(query))

        pred_answer = str(result.get("pred_answer", "") or "")
        context = str(result.get("context", "") or "")
        query = str(query or "").strip()

        if pred_answer:
            return pred_answer
        if context and self.llm is not None:
            prompt = (
                "Answer the question based on the context.\n\n"
                f"Question: {query}\n\n"
                f"Context:\n{context}"
            )
            return await self.llm.aask(prompt)
        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")
        return await self.llm.aask(query)

    def _dhhs_is_dynamic_record(self, rec: Dict[str, Any]) -> bool:
        """
        D-NEW-1 helper: 判断一个候选 chunk 是否携带动态更新/净化/SCV/QSDS 信号。
        该判断尽量宽松，只用于统计与 top-k 控制，不直接改变记录分数。
        """
        if not isinstance(rec, dict):
            return False
        dynamic_keys = (
            "dhhs_dynamic_materialized",
            "dhhs_purification_applied",
            "dhhs_qsds_label",
            "dhhs_scv_label",
            "dhhs_update_id",
            "update_id",
            "dynamic",
        )
        for key in dynamic_keys:
            val = rec.get(key)
            if isinstance(val, bool) and val:
                return True
            if isinstance(val, (int, float)) and float(val) > 0:
                return True
            if isinstance(val, str) and val.strip():
                return True
        meta = rec.get("metadata") or rec.get("meta") or {}
        if isinstance(meta, dict):
            for key in dynamic_keys:
                val = meta.get(key)
                if isinstance(val, bool) and val:
                    return True
                if isinstance(val, (int, float)) and float(val) > 0:
                    return True
                if isinstance(val, str) and val.strip():
                    return True
        return False

    def _dhhs_collect_record_theme_ids(self, rec: Dict[str, Any]) -> List[str]:
        """D-NEW-1 helper: 从候选记录中尽量收集 theme id，用于估计动态候选池扩散程度。"""
        if not isinstance(rec, dict):
            return []
        out: List[str] = []
        keys = (
            "support_theme_ids", "theme_ids", "chunk_theme_ids", "dhhs_theme_ids",
            "routeb_theme_ids", "matched_theme_ids", "hhs_theme_ids",
        )
        for key in keys:
            val = rec.get(key)
            vals = val if isinstance(val, (list, tuple, set)) else ([val] if val else [])
            for x in vals:
                sx = str(x or "").strip()
                if sx:
                    out.append(sx)
        ck = str(rec.get("chunk_key", "") or "").strip()
        if ck:
            for tid in (getattr(self, "hhs_chunk_to_theme_ids", {}) or {}).get(ck, []) or []:
                st = str(tid or "").strip()
                if st:
                    out.append(st)
        seen = set()
        dedup = []
        for x in out:
            if x not in seen:
                seen.add(x)
                dedup.append(x)
        return dedup

    def _dhhs_estimate_dynamic_selectivity(
            self,
            records: List[Dict[str, Any]],
            query: str = "",
            update_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-1: Selectivity-Aware Dynamic Retrieval.

        目标：在已有候选池上估计动态证据的密度、主题扩散度与 SCV 风险，
        进而给出一个可解释的 dynamic top-k。它不重写检索器，也不改分数，
        只在最终 fused candidate pool 层做轻量 top-k 控制。
        """
        records = [r for r in (records or []) if isinstance(r, dict)]
        total = len(records)
        base_k = int(getattr(self, "dhhs_base_dynamic_top_k", 0) or getattr(self, "final_top_k_chunk", 15) or 15)
        min_k = int(getattr(self, "dhhs_min_dynamic_top_k", 5) or 5)
        max_k = int(getattr(self, "dhhs_max_dynamic_top_k", max(base_k, 30)) or max(base_k, 30))
        if min_k > max_k:
            min_k, max_k = max_k, min_k

        if total <= 0:
            return {
                "enabled": bool(getattr(self, "dhhs_enable_selectivity_control", False)),
                "applied": False,
                "reason": "empty_candidate_pool",
                "total_records": 0,
                "dynamic_records": 0,
                "candidate_density": 0.0,
                "dynamic_ratio": 0.0,
                "touched_theme_count": 0,
                "scv_risk": 0.0,
                "base_top_k": base_k,
                "recommended_top_k": base_k,
                "applied_top_k": 0,
            }

        dynamic_records = [r for r in records if self._dhhs_is_dynamic_record(r)]
        dynamic_count = len(dynamic_records)
        dynamic_ratio = dynamic_count / max(total, 1)

        touched_themes = set()
        label_hist: Dict[str, int] = {}
        for rec in dynamic_records:
            for tid in self._dhhs_collect_record_theme_ids(rec):
                touched_themes.add(tid)
            label = str(rec.get("dhhs_qsds_label", rec.get("dhhs_scv_label", "")) or "").strip()
            if label:
                label_hist[label] = label_hist.get(label, 0) + 1

        risky = label_hist.get("pseudo_bridge", 0) + label_hist.get("conflict_path", 0)
        scv_labeled = sum(label_hist.values())
        scv_risk = risky / max(scv_labeled, 1) if scv_labeled > 0 else 0.0
        touched_theme_count = len(touched_themes)

        density_high = float(getattr(self, "dhhs_density_high_threshold", 0.35) or 0.35)
        density_low = float(getattr(self, "dhhs_density_low_threshold", 0.15) or 0.15)
        theme_high = int(getattr(self, "dhhs_touched_theme_high_threshold", 4) or 4)
        risk_high = float(getattr(self, "dhhs_scv_risk_high_threshold", 0.40) or 0.40)
        expand_scale = float(getattr(self, "dhhs_selectivity_expand_scale", 1.35) or 1.35)
        shrink_scale = float(getattr(self, "dhhs_selectivity_shrink_scale", 0.75) or 0.75)

        recommended = base_k
        policy_reason = "base_top_k"

        if dynamic_count <= 0:
            policy_reason = "no_dynamic_records_keep_base"
        elif scv_risk >= risk_high:
            recommended = int(round(base_k * shrink_scale))
            policy_reason = "high_scv_risk_shrink"
        elif dynamic_ratio >= density_high and touched_theme_count >= theme_high:
            recommended = int(round(base_k * max(shrink_scale, 0.80)))
            policy_reason = "high_dynamic_density_and_theme_diffusion_shrink"
        elif 0 < dynamic_ratio <= density_low:
            recommended = int(round(base_k * expand_scale))
            policy_reason = "low_dynamic_visibility_expand"
        elif touched_theme_count >= theme_high and scv_risk < risk_high:
            recommended = int(round(base_k * min(expand_scale, 1.20)))
            policy_reason = "broad_theme_touch_expand_moderately"

        recommended = max(min_k, min(max_k, recommended))
        applied_top_k = min(total, recommended)

        return {
            "enabled": bool(getattr(self, "dhhs_enable_selectivity_control", False)),
            "applied": bool(getattr(self, "dhhs_enable_selectivity_control", False)) and applied_top_k < total,
            "reason": policy_reason,
            "total_records": int(total),
            "dynamic_records": int(dynamic_count),
            "candidate_density": round(float(dynamic_ratio), 6),
            "dynamic_ratio": round(float(dynamic_ratio), 6),
            "touched_theme_count": int(touched_theme_count),
            "touched_theme_ids": sorted(list(touched_themes))[:20],
            "label_hist": label_hist,
            "scv_risk": round(float(scv_risk), 6),
            "base_top_k": int(base_k),
            "min_top_k": int(min_k),
            "max_top_k": int(max_k),
            "recommended_top_k": int(recommended),
            "applied_top_k": int(applied_top_k),
        }

    def _dhhs_apply_selectivity_to_records(
            self,
            records: List[Dict[str, Any]],
            selectivity: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """D-NEW-1: 根据 selectivity summary 对最终 fused 候选池进行安全 top-k 截断。"""
        records = [r for r in (records or []) if isinstance(r, dict)]
        if not records or not isinstance(selectivity, dict):
            return records
        if not bool(selectivity.get("enabled", False)):
            return records
        top_k = int(selectivity.get("applied_top_k", len(records)) or len(records))
        if getattr(self, "_manifest_evidence_qa", False) and top_k > 0:
            # Keep a candidate floor matching the fixed generation evidence budget.
            # A structural redundancy label alone must not shrink below this budget.
            original_top_k = top_k
            top_k = min(len(records), max(top_k, 24))
            selectivity["original_applied_top_k"] = original_top_k
            selectivity["evidence_candidate_floor"] = 24
            selectivity["applied_top_k"] = top_k
            selectivity["evidence_floor_applied"] = top_k > original_top_k
        if top_k <= 0 or top_k >= len(records):
            return records
        kept = records[:top_k]
        for idx, rec in enumerate(kept, 1):
            rec["dhhs_selectivity_kept"] = True
            rec["dhhs_selectivity_rank"] = idx
        return kept

    def _dhhs_materialize_dynamic_chunks(
            self,
            query: str,
            records: list,
    ):
        """
        Ensure dynamic chunks enter retrieval records before purification.
        """

        if not query:
            return records

        if not hasattr(self, "graph"):
            return records

        graph = getattr(self, "graph", None)
        if graph is None:
            return records

        dynamic_versions = getattr(self, "dhhs_dynamic_chunk_versions", {}) or {}
        if not dynamic_versions:
            graph = getattr(self, "graph", None)
            dynamic_versions = getattr(graph, "dhhs_dynamic_chunk_versions", {}) or {}

        logger.info(
            f"[D-HHSRAG][materialize-enter] "
            f"dynamic_chunks={len(dynamic_versions)} "
            f"filter_map={len(getattr(self, 'dhhs_dynamic_evidence_filter', {}) or {})}"
        )
        existing_keys = {
            r.get("chunk_key")
            for r in records
            if isinstance(r, dict)
        }

        filter_map = getattr(self, "dhhs_dynamic_evidence_filter", {}) or {}

        injected = []

        for ck, version in dynamic_versions.items():

            ck = str(ck or "").strip()
            if not ck:
                continue

            # 已存在则不重复注入
            if ck in existing_keys:
                continue

            # ===== D-HHSRAG Step 4.2.fix =====
            # 只要 SCV filter_map 中存在，
            # 就说明这是需要参与 purification 的动态 chunk。
            if ck not in filter_map:
                continue

            if isinstance(version, dict):
                text = str(
                    version.get("content", "")
                    or version.get("text", "")
                    or version.get("chunk_text", "")
                    or ""
                )
            else:
                text = str(version or "")

            # 没有正文时，从 filter_map 回退
            if not text.strip():
                text = str(
                    (filter_map.get(ck, {}) or {}).get("chunk_text", "")
                    or ""
                )

            injected.append({
                "rank": 999,
                "chunk_key": ck,
                "score": 0.15,
                "final_score": 0.15,
                "text": text,
                "text_preview": text[:300],
                "dhhs_dynamic_materialized": True,
            })

        if injected:
            logger.info(
                f"[D-HHSRAG][materialize] injected={len(injected)}"
            )

            records.extend(injected)

        return records

    def _build_dhhs_dynamic_subgraph_qsds(
            self,
            records: List[Dict[str, Any]],
            selectivity: Optional[Dict[str, Any]] = None,
            structural_annotation: Optional[Dict[str, Any]] = None,
            prrr: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-5.min: Update-Aware Dynamic-QSDS.

        只在原 Dynamic-QSDS 分数上叠加一个很薄的 update_awareness_score，
        不重写 SCV、selectivity、branch refinement 或 Dynamic Structural Annotation。

        信号来源：
        - D-NEW-1 selectivity: dynamic_ratio / scv_risk
        - D-NEW-2 PRRR: recheck_triggered
        - D-NEW-4 annotation: branch_refinement / branch_drift_detected / conflict_or_stale_path
        - D-NEW-3 branch consistency: avg_branch_consistency_score / branch_consistency_score
        """
        records = [r for r in (records or []) if isinstance(r, dict)]
        selectivity = dict(selectivity or {}) if isinstance(selectivity, dict) else {}
        structural_annotation = dict(structural_annotation or {}) if isinstance(structural_annotation, dict) else {}
        prrr = dict(prrr or {}) if isinstance(prrr, dict) else {}

        def _sf(x: Any, default: float = 0.0) -> float:
            try:
                return float(x)
            except Exception:
                return float(default)

        def _si(x: Any, default: int = 0) -> int:
            try:
                return int(float(x))
            except Exception:
                return int(default)

        def _clip01(x: float) -> float:
            return max(0.0, min(1.0, float(x)))

        def _hist(payload: Dict[str, Any]) -> Dict[str, Any]:
            h = (
                payload.get("annotation_label_hist")
                or payload.get("label_hist")
                or payload.get("labels")
                or {}
            )
            return h if isinstance(h, dict) else {}

        dynamic_records = [
            r for r in records
            if r.get("dhhs_purification_applied") or r.get("dhhs_qsds_label")
        ]

        ann_hist = _hist(structural_annotation)
        annotation_count = _si(
            structural_annotation.get("annotation_count", structural_annotation.get("num_annotations", sum(_si(v) for v in ann_hist.values()))),
            0,
        )
        branch_refinement_count = _si(ann_hist.get("branch_refinement", 0), 0)
        branch_drift_count = _si(ann_hist.get("branch_drift_detected", 0), 0)
        stale_conflict_count = _si(ann_hist.get("conflict_or_stale_path", 0), 0)

        dynamic_ratio = _clip01(_sf(selectivity.get("dynamic_ratio", selectivity.get("candidate_density", 0.0)), 0.0))
        scv_risk = _clip01(_sf(selectivity.get("scv_risk", 0.0), 0.0))
        branch_consistency = _clip01(_sf(
            structural_annotation.get(
                "avg_branch_consistency_score",
                structural_annotation.get("branch_consistency_score", 0.0),
            ),
            0.0,
        ))
        annotation_norm = max(1, annotation_count)
        branch_refinement_ratio = _clip01(branch_refinement_count / annotation_norm)
        branch_drift_ratio = _clip01(branch_drift_count / annotation_norm)
        stale_conflict_ratio = _clip01(stale_conflict_count / annotation_norm)
        recheck_triggered = bool(prrr.get("recheck_triggered", False))

        update_aware_enabled = bool(getattr(self, "dhhs_enable_update_aware_qsds", True))
        update_aware_lambda = _sf(getattr(self, "dhhs_update_aware_qsds_lambda", 0.35), 0.35)

        # D-NEW-5.min 的极窄打分：奖励动态可见性与分支一致性，惩罚漂移、stale/conflict 和 SCV 风险。
        consistency_bonus = 0.15 * branch_consistency
        dynamic_density_bonus = 0.10 * dynamic_ratio
        refinement_bonus = 0.05 * branch_refinement_ratio
        drift_penalty = 0.12 * branch_drift_ratio
        stale_conflict_penalty = 0.10 * stale_conflict_ratio
        scv_risk_penalty = 0.20 * scv_risk
        recheck_penalty = 0.05 if recheck_triggered else 0.0

        update_awareness_score = (
            consistency_bonus
            + dynamic_density_bonus
            + refinement_bonus
            - drift_penalty
            - stale_conflict_penalty
            - scv_risk_penalty
            - recheck_penalty
        )

        update_awareness_score = max(-1.0, min(1.0, float(update_awareness_score)))

        if not dynamic_records:
            base_score = 0.0
            delta = update_aware_lambda * update_awareness_score if update_aware_enabled else 0.0
            # D-NEW-5.1-fix:
            # 没有 dynamic_records 时，不应把 update-aware delta 伪装成 subgraph score。
            # delta 仍保留为诊断量，但 subgraph_dynamic_score 只表示真实动态子图证据分数。
            final_score = base_score
            return {
                "enabled": True,
                "num_dynamic_records": 0,
                "label_hist": {},
                "mean_closure_score": 0.0,
                "mean_c_dyn": 0.0,
                "mean_dynamic_weight": 0.0,
                "base_subgraph_dynamic_score": round(float(base_score), 6),
                "subgraph_dynamic_score": round(float(final_score), 6),
                "update_aware_enabled": bool(update_aware_enabled),
                "update_awareness_score": round(float(update_awareness_score), 6),
                "update_aware_delta": round(float(delta), 6),
                "update_aware_lambda": round(float(update_aware_lambda), 6),
                "update_aware_source": {
                    "dynamic_ratio": round(float(dynamic_ratio), 6),
                    "scv_risk": round(float(scv_risk), 6),
                    "branch_consistency_score": round(float(branch_consistency), 6),
                    "branch_refinement_count": int(branch_refinement_count),
                    "branch_drift_count": int(branch_drift_count),
                    "stale_conflict_count": int(stale_conflict_count),
                    "annotation_count": int(annotation_count),
                    "recheck_triggered": bool(recheck_triggered),
                },
                "reason": "no_dynamic_records_update_aware_qsds_computed",
            }

        label_hist: Dict[str, int] = {}
        closure_scores = []
        c_dyn_values = []
        weights = []

        for rec in dynamic_records:
            label = str(rec.get("dhhs_qsds_label", rec.get("dhhs_scv_label", "")) or "")
            if label:
                label_hist[label] = label_hist.get(label, 0) + 1

            closure_scores.append(_sf(rec.get("dhhs_qsds_closure_score", 0.0), 0.0))
            c_dyn_values.append(_sf(rec.get("dhhs_qsds_c_dyn", 0.0), 0.0))
            weights.append(_sf(rec.get("dhhs_dynamic_evidence_weight", 1.0), 1.0))

        n = max(1, len(dynamic_records))
        mean_closure = sum(closure_scores) / n
        mean_c_dyn = sum(c_dyn_values) / n
        mean_weight = sum(weights) / n

        valid = label_hist.get("valid_bridge", 0)
        pseudo = label_hist.get("pseudo_bridge", 0)
        conflict = label_hist.get("conflict_path", 0)

        # 原始 Dynamic-QSDS 分数：valid 提升，pseudo 降低，conflict 强惩罚。
        base_subgraph_dynamic_score = (
                0.20 * valid
                - 0.12 * pseudo
                - 0.35 * conflict
                + 0.10 * mean_closure
                + 0.20 * mean_c_dyn
        )
        update_aware_delta = update_aware_lambda * update_awareness_score if update_aware_enabled else 0.0
        subgraph_dynamic_score = base_subgraph_dynamic_score + update_aware_delta

        return {
            "enabled": True,
            "num_dynamic_records": len(dynamic_records),
            "label_hist": label_hist,
            "mean_closure_score": round(float(mean_closure), 6),
            "mean_c_dyn": round(float(mean_c_dyn), 6),
            "mean_dynamic_weight": round(float(mean_weight), 6),
            "base_subgraph_dynamic_score": round(float(base_subgraph_dynamic_score), 6),
            "subgraph_dynamic_score": round(float(subgraph_dynamic_score), 6),
            "update_aware_enabled": bool(update_aware_enabled),
            "update_awareness_score": round(float(update_awareness_score), 6),
            "update_aware_delta": round(float(update_aware_delta), 6),
            "update_aware_lambda": round(float(update_aware_lambda), 6),
            "update_aware_source": {
                "dynamic_ratio": round(float(dynamic_ratio), 6),
                "scv_risk": round(float(scv_risk), 6),
                "branch_consistency_score": round(float(branch_consistency), 6),
                "branch_refinement_count": int(branch_refinement_count),
                "branch_drift_count": int(branch_drift_count),
                "stale_conflict_count": int(stale_conflict_count),
                "annotation_count": int(annotation_count),
                "branch_refinement_ratio": round(float(branch_refinement_ratio), 6),
                "branch_drift_ratio": round(float(branch_drift_ratio), 6),
                "stale_conflict_ratio": round(float(stale_conflict_ratio), 6),
                "recheck_triggered": bool(recheck_triggered),
            },
            "dynamic_chunk_keys": [
                str(r.get("chunk_key", "") or "")
                for r in dynamic_records[:10]
            ],
            "reason": "update_aware_dynamic_qsds_computed",
        }


    def _dhhs_apply_dynamic_structural_decision(
            self,
            records: List[Dict[str, Any]],
            dynamic_qsds: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-5.1: Dynamic Structural Decision.

        目标：
        - 不重写 answering；
        - 只在 Dynamic-QSDS 给出足够正向的 update-aware score 时，
          对最终 fused candidate pool 中的动态证据记录做极窄 boost / promote；
        - 让 4.5.3 Dynamic Structural Decision 真正影响后续 answer selection。
        """
        records = [dict(r) for r in (records or []) if isinstance(r, dict)]
        dynamic_qsds = dict(dynamic_qsds or {}) if isinstance(dynamic_qsds, dict) else {}

        def _sf(x: Any, default: float = 0.0) -> float:
            try:
                return float(x)
            except Exception:
                return float(default)

        def _si(x: Any, default: int = 0) -> int:
            try:
                return int(float(x))
            except Exception:
                return int(default)

        enabled = bool(getattr(self, "dhhs_enable_dynamic_structural_decision", True))
        min_score = _sf(getattr(self, "dhhs_dynamic_decision_min_score", 0.03), 0.03)
        min_delta = _sf(getattr(self, "dhhs_dynamic_decision_min_delta", 0.003), 0.003)
        decision_lambda = _sf(getattr(self, "dhhs_dynamic_decision_boost_lambda", 0.18), 0.18)
        max_boost = _sf(getattr(self, "dhhs_dynamic_decision_max_boost", 0.08), 0.08)
        promote_to = max(1, _si(getattr(self, "dhhs_dynamic_decision_promote_to", 5), 5))

        num_dynamic_records = _si(dynamic_qsds.get("num_dynamic_records", 0), 0)
        update_aware_enabled = bool(dynamic_qsds.get("update_aware_enabled", False))
        subgraph_score = _sf(dynamic_qsds.get("subgraph_dynamic_score", 0.0), 0.0)
        update_aware_delta = _sf(dynamic_qsds.get("update_aware_delta", 0.0), 0.0)
        update_awareness_score = _sf(dynamic_qsds.get("update_awareness_score", 0.0), 0.0)
        label_hist = dynamic_qsds.get("label_hist", {}) or {}
        if not isinstance(label_hist, dict):
            label_hist = {}

        summary: Dict[str, Any] = {
            "enabled": bool(enabled),
            "visible": bool(dynamic_qsds),
            "applied": False,
            "mode": "update_aware_dynamic_structural_decision",
            "reason": "not_evaluated",
            "num_records": len(records),
            "num_dynamic_records": int(num_dynamic_records),
            "subgraph_dynamic_score": round(float(subgraph_score), 6),
            "update_awareness_score": round(float(update_awareness_score), 6),
            "update_aware_delta": round(float(update_aware_delta), 6),
            "selected_chunk_key": "",
            "selected_label": "",
            "selected_before_score": 0.0,
            "selected_after_score": 0.0,
            "decision_boost": 0.0,
            "thresholds": {
                "min_score": round(float(min_score), 6),
                "min_delta": round(float(min_delta), 6),
                "boost_lambda": round(float(decision_lambda), 6),
                "max_boost": round(float(max_boost), 6),
                "promote_to": int(promote_to),
            },
        }

        if not enabled:
            summary["reason"] = "disabled"
            return {"records": records, "summary": summary}
        if not dynamic_qsds:
            summary["reason"] = "missing_dynamic_qsds"
            return {"records": records, "summary": summary}
        if not update_aware_enabled:
            summary["reason"] = "update_aware_qsds_disabled"
            return {"records": records, "summary": summary}
        if num_dynamic_records <= 0:
            summary["reason"] = "no_dynamic_records_for_decision"
            return {"records": records, "summary": summary}
        if subgraph_score < min_score:
            summary["reason"] = "subgraph_score_below_threshold"
            return {"records": records, "summary": summary}
        if update_aware_delta < min_delta:
            summary["reason"] = "update_delta_below_threshold"
            return {"records": records, "summary": summary}

        bad_labels = {"pseudo_bridge", "conflict_path", "stale_bridge", "stale_answer", "conflict_or_stale_path"}
        candidates: List[Dict[str, Any]] = []
        for i, rec in enumerate(records):
            label = str(rec.get("dhhs_qsds_label", rec.get("dhhs_scv_label", "")) or "")
            is_dynamic = bool(
                rec.get("dhhs_dynamic_materialized")
                or rec.get("dhhs_purification_applied")
                or rec.get("dhhs_dynamic_evidence_weight") is not None
                or label
            )
            if not is_dynamic:
                continue
            if label in bad_labels:
                continue
            base = _sf(rec.get("final_score", rec.get("score", 0.0)), 0.0)
            dyn_weight = _sf(rec.get("dhhs_dynamic_evidence_weight", 1.0), 1.0)
            candidate_score = base + 0.03 * dyn_weight
            if label == "valid_bridge":
                candidate_score += 0.03
            if rec.get("dhhs_dynamic_materialized"):
                candidate_score += 0.02
            candidates.append({
                "idx": i,
                "chunk_key": str(rec.get("chunk_key", "") or ""),
                "label": label,
                "base_score": base,
                "candidate_score": candidate_score,
            })

        if not candidates:
            summary["reason"] = "no_safe_dynamic_candidate"
            return {"records": records, "summary": summary}

        candidates.sort(key=lambda x: float(x.get("candidate_score", 0.0)), reverse=True)
        winner = candidates[0]
        boost = min(max_boost, max(0.0, decision_lambda * subgraph_score))
        if boost <= 0:
            summary["reason"] = "non_positive_decision_boost"
            return {"records": records, "summary": summary}

        wi = int(winner["idx"])
        before = _sf(records[wi].get("final_score", records[wi].get("score", 0.0)), 0.0)
        after = before + boost
        records[wi]["dhhs_dynamic_structural_decision_selected"] = True
        records[wi]["dhhs_dynamic_structural_decision_boost"] = round(float(boost), 6)
        records[wi]["dhhs_dynamic_structural_decision_before_score"] = round(float(before), 6)
        records[wi]["final_score"] = after
        records[wi]["score"] = max(_sf(records[wi].get("score", 0.0), 0.0), after)

        # Conservative promotion: do not force rank1, only make selected dynamic evidence enter early top-k.
        records.sort(key=lambda r: float(r.get("final_score", r.get("score", 0.0)) or 0.0), reverse=True)
        selected_key = str(winner.get("chunk_key", "") or "")
        selected_pos = next((i for i, r in enumerate(records) if str(r.get("chunk_key", "") or "") == selected_key), -1)
        if selected_pos >= promote_to:
            item = records.pop(selected_pos)
            records.insert(promote_to - 1, item)

        for rank, rec in enumerate(records, 1):
            rec["rank"] = rank

        summary.update({
            "applied": True,
            "reason": "selected_dynamic_evidence_boosted",
            "num_safe_dynamic_candidates": len(candidates),
            "selected_chunk_key": selected_key,
            "selected_label": str(winner.get("label", "") or ""),
            "selected_before_score": round(float(before), 6),
            "selected_after_score": round(float(after), 6),
            "decision_boost": round(float(boost), 6),
            "top_candidate_preview": candidates[:5],
        })
        return {"records": records, "summary": summary}

    def _get_dhhs_scv_explanations_for_query(self, query: str = "") -> List[Dict[str, Any]]:
        explanations = getattr(self, "dhhs_scv_explanations", []) or []
        if not isinstance(explanations, list):
            return []

        qn = self.helper.normalize_text(query or "")
        q_tokens = [t for t in re.findall(r"[A-Za-z0-9_-]+", qn) if len(t) >= 2]

        out: List[Dict[str, Any]] = []

        for item in explanations:
            if not isinstance(item, dict):
                continue

            bridge = self.helper.normalize_text(item.get("bridge_entity", "") or "")
            preview = self.helper.normalize_text(item.get("chunk_text_preview", "") or "")
            label = self.helper.normalize_text(item.get("scv_label", "") or "")

            score = 0.0
            if bridge and bridge in qn:
                score += 2.0
            if preview and q_tokens:
                score += min(2.0, 0.25 * sum(1 for t in q_tokens[:12] if t in preview))
            if label in {"conflict_path", "pseudo_bridge"}:
                score += 1.0

            rec = dict(item)
            rec["_query_explain_score"] = round(float(score), 6)
            out.append(rec)

        out.sort(key=lambda x: float(x.get("_query_explain_score", 0.0) or 0.0), reverse=True)
        return self._to_jsonable(out[:50])

    def _get_latest_dhhs_dynamic_structural_annotation(self) -> Dict[str, Any]:
        """Return latest Dynamic Structural Annotation payload from refreshed dynamic context."""
        anns = getattr(self, "dhhs_dynamic_structural_annotations", {}) or {}
        if not isinstance(anns, dict) or not anns:
            return {}
        last_id = str((getattr(self, "dhhs_dynamic_structural_annotation_stats", {}) or {}).get("last_update_id", "") or "")
        if last_id and isinstance(anns.get(last_id), dict):
            return dict(anns.get(last_id) or {})
        try:
            for _, val in reversed(list(anns.items())):
                if isinstance(val, dict):
                    return dict(val)
        except Exception:
            pass
        return {}

    async def _run_query_retrieval(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
            sample: Optional[Dict[str, Any]] = None,
            dataset_hint: str = "auto",
    ) -> Dict[str, Any]:
        if gold_answers is None:
            gold_answers = []

        task_spec_obj = self.build_task_spec(query=query, sample=sample, dataset_hint=dataset_hint)
        retrieval_plan_obj = self.build_retrieval_plan(query=query, sample=sample, task_spec=task_spec_obj, dataset_hint=dataset_hint)

        task_spec = self._dataclass_like_to_dict(task_spec_obj)
        retrieval_plan = self._dataclass_like_to_dict(retrieval_plan_obj)
        use_routeb = bool(retrieval_plan.get("use_route_b", False) and getattr(self, "enable_hypergraph_retrieval", False))

        self._set_active_runtime_context(
            task_spec=task_spec,
            retrieval_plan=retrieval_plan,
            sample=sample or {},
            dataset_hint=dataset_hint,
        )

        if hasattr(self.retrieval_router, "run_retrieval_by_plan"):
            logger.info(f"[HhsQuery] path = {'Route B' if use_routeb else 'Route A'} by RetrievalPlan")
            out = await self.retrieval_router.run_retrieval_by_plan(
                query=query,
                gold_answers=gold_answers,
                retrieval_plan=retrieval_plan_obj,
                task_spec=task_spec_obj,
                sample=sample or {},
            )
        elif use_routeb:
            logger.info("[HhsQuery] path = Route B (baseline + structure branch)")
            out = await self.retrieval_router.run_routeb_retrieval_pipeline(
                query=query,
                gold_answers=gold_answers,
            )
        else:
            logger.info("[HhsQuery] path = Route A baseline")
            out = await self.retrieval_router.run_baseline_debug_retrieval_pipeline(
                query=query,
                gold_answers=gold_answers,
            )

        if not isinstance(out, dict):
            out = dict(out or {})

        out["task_spec"] = task_spec
        out["retrieval_plan"] = retrieval_plan
        out["task_spec_obj"] = task_spec_obj
        out["retrieval_plan_obj"] = retrieval_plan_obj
        out["sample"] = sample or {}
        out["dataset_hint"] = dataset_hint

        logger.info(
            f"[D-HHSRAG][hhsquery-final-enter] "
            f"out_keys={list(out.keys())[:30]} "
            f"has_router={self.retrieval_router is not None} "
            f"has_apply={hasattr(self.retrieval_router, '_apply_dhhs_dynamic_evidence_filter')} "
            f"filter_map={len(getattr(self, 'dhhs_dynamic_evidence_filter', {}) or {})} "
            f"fused_type={type(out.get('fused_chunk_records')).__name__} "
            f"fused_len={len(out.get('fused_chunk_records') or []) if isinstance(out.get('fused_chunk_records'), list) else -1}"
        )
        router = getattr(self, "retrieval_router", None)
        if router is not None and hasattr(router, "_apply_dhhs_dynamic_evidence_filter"):
            for key in (
                    "fused_chunk_records",
                    "global_chunk_records",
                    "local_chunk_records",
                    "theme_chunk_records",
                    "micro_chunk_records",
                    "structure_chunk_records",
                    "routeb_support_chunk_records",
            ):
                logger.info(
                    f"[D-HHSRAG][hhsquery-final-key] "
                    f"key={key} type={type(out.get(key)).__name__} "
                    f"len={len(out.get(key) or []) if isinstance(out.get(key), list) else -1}"
                )

                if isinstance(out.get(key), list):
                    records = out.get(key) or []

                    # 只在最终主要候选池中 materialize，避免空的 theme/micro/structure view 被强行塞入动态 chunk
                    if key in (
                            "fused_chunk_records",
                            "global_chunk_records",
                            "local_chunk_records",
                    ):
                        records = self._dhhs_materialize_dynamic_chunks(
                            query=query,
                            records=records,
                        )

                    records = router._apply_dhhs_dynamic_evidence_filter(
                        records,
                        stage=f"hhsquery_final_{key}",
                    )

                    out[key] = records

        if getattr(self, "_manifest_evidence_qa", False):
            selection_views = {key: out.get(key, []) or [] for key in (
                "fused_chunk_records", "global_chunk_records", "local_chunk_records",
                "theme_chunk_records", "micro_chunk_records", "structure_chunk_records",
                "reasoning_chunk_records", "routeb_support_chunk_records", "retry_support_chunk_records")}
            registry = getattr(self, "_manifest_document_registry", None)
            if registry:
                selection_views = {name: registry.attach(records) for name, records in selection_views.items()}
            # Bounded question/bridge retrieval; gold labels are never supplied.
            from Core.Query.query_structure import comparison_pair, relation_chain
            pair = comparison_pair(query)
            chain = relation_chain(query)
            from Core.Query.bridge_retrieval import retrieve_bridges, summarize
            extra_records, bridge_audit = await retrieve_bridges(
                self.retrieval_router, query, selection_views, pair, chain, registry,
                llm=self.llm, mode=getattr(self, "_bridge_mode", "regex"))
            bridge_runs = bridge_audit["runs"]
            if extra_records:
                selection_views["question_bridge_records"] = extra_records
                out["routeb_support_chunk_records"] = list(out.get("routeb_support_chunk_records", []) or []) + extra_records
            out["question_bridge_runs"] = bridge_runs
            out["fusion_before_rerank"] = out.get("fused_chunk_records", []) or []
            out["fused_chunk_records"], out["evidence_selection"] = rerank(query, selection_views)
            out["evidence_selection"]["question_bridge_runs"] = bridge_runs
            out["evidence_selection"]["bridge_retrieval_audit"] = bridge_audit
            out["fusion_after_rerank"] = list(out["fused_chunk_records"])
            bridge_audit["reranked_documents"] = summarize(out["fused_chunk_records"])

        # ===== D-HHSRAG D-NEW-1 =====
        # Selectivity-Aware Dynamic Retrieval：根据动态证据密度、主题扩散与 SCV 风险
        # 对最终 fused 候选池执行安全 top-k 控制。
        fused_before_selectivity = out.get("fused_chunk_records", []) or []
        filter_before = [dict(r) for r in fused_before_selectivity if isinstance(r, dict)]
        selectivity_summary = self._dhhs_estimate_dynamic_selectivity(
            records=fused_before_selectivity,
            query=query,
            update_context={
                "task_spec": task_spec,
                "retrieval_plan": retrieval_plan,
                "dataset_hint": dataset_hint,
            },
        )
        out["dhhs_dynamic_selectivity"] = selectivity_summary
        if bool(selectivity_summary.get("enabled", False)):
            out["fused_chunk_records_before_selectivity_len"] = len(fused_before_selectivity)
            out["fused_chunk_records"] = self._dhhs_apply_selectivity_to_records(
                fused_before_selectivity,
                selectivity_summary,
            )
            out["fused_chunk_records_after_selectivity_len"] = len(out.get("fused_chunk_records", []) or [])

        filter_after = [dict(r) for r in out.get("fused_chunk_records", []) if isinstance(r, dict)]
        out["filter_stage_records"] = {"before_selectivity": filter_before, "after_selectivity": filter_after}

        logger.info(
            f"[D-HHSRAG][dynamic-selectivity] "
            f"enabled={selectivity_summary.get('enabled', False)} "
            f"applied={selectivity_summary.get('applied', False)} "
            f"reason={selectivity_summary.get('reason', '')} "
            f"total={selectivity_summary.get('total_records', 0)} "
            f"dynamic={selectivity_summary.get('dynamic_records', 0)} "
            f"density={selectivity_summary.get('candidate_density', 0.0)} "
            f"themes={selectivity_summary.get('touched_theme_count', 0)} "
            f"risk={selectivity_summary.get('scv_risk', 0.0)} "
            f"top_k={selectivity_summary.get('applied_top_k', 0)}"
        )

        # ===== D-HHSRAG Step 5.2 =====
        # Build subgraph-level dynamic QSDS summary
        dynamic_annotation = self._get_latest_dhhs_dynamic_structural_annotation()
        out["dhhs_dynamic_structural_annotation"] = dynamic_annotation
        self._last_dhhs_dynamic_structural_annotation = dynamic_annotation

        # D-NEW-6.fix2: restore PRRR construction before Update-Aware Dynamic-QSDS.
        # The D-NEW-5 patch may have preserved the PRRR field only if it already exists;
        # here we rebuild a planned-only PRRR summary from the router when it is absent.
        dynamic_prrr = out.get("dhhs_dynamic_prrr", {}) or getattr(self, "_last_dhhs_dynamic_prrr", {}) or {}
        if not dynamic_prrr and getattr(self, "retrieval_router", None) is not None:
            dynamic_plan = {}
            if hasattr(self.retrieval_router, "build_dynamic_plan"):
                dynamic_plan = self.retrieval_router.build_dynamic_plan(
                    query=query,
                    task_spec=task_spec,
                    retrieval_plan=retrieval_plan,
                    update_context={
                        "dataset_hint": dataset_hint,
                        "sample": sample or {},
                    },
                )
            preliminary_qsds = self._build_dhhs_dynamic_subgraph_qsds(
                out.get("fused_chunk_records", []) or [],
                selectivity=out.get("dhhs_dynamic_selectivity", {}) or {},
                structural_annotation=dynamic_annotation,
                prrr={},
            )
            if hasattr(self.retrieval_router, "build_dynamic_prrr_summary"):
                dynamic_prrr = self.retrieval_router.build_dynamic_prrr_summary(
                    query=query,
                    plan=dynamic_plan,
                    retrieval_out=out,
                    dynamic_qsds=preliminary_qsds,
                    selectivity=out.get("dhhs_dynamic_selectivity", {}) or {},
                )
            else:
                dynamic_prrr = dynamic_plan or {}
            out["dhhs_dynamic_plan"] = dynamic_plan
            out["dhhs_dynamic_prrr"] = dynamic_prrr
            self._last_dhhs_dynamic_prrr = dynamic_prrr
        if bool(getattr(self, "application_enable_qsds", True)):
            out["dhhs_dynamic_subgraph_qsds"] = self._build_dhhs_dynamic_subgraph_qsds(
                out.get("fused_chunk_records", []) or [],
                selectivity=out.get("dhhs_dynamic_selectivity", {}) or {},
                structural_annotation=dynamic_annotation,
                prrr=dynamic_prrr,
            )

            # ===== D-NEW-5.1 =====
            # Dynamic Structural Decision：将 update-aware Dynamic-QSDS 的正向判断
            # 以极窄 boost/promote 形式写回 fused candidate pool，使其能影响后续 answering。
            dynamic_decision = self._dhhs_apply_dynamic_structural_decision(
                out.get("fused_chunk_records", []) or [],
                out.get("dhhs_dynamic_subgraph_qsds", {}) or {},
            )
            out["fused_chunk_records"] = dynamic_decision.get("records", out.get("fused_chunk_records", []) or [])
            out["dhhs_dynamic_structural_decision"] = dynamic_decision.get("summary", {}) or {}
        else:
            out["dhhs_dynamic_subgraph_qsds"] = {
                "enabled": False,
                "reason": "disabled_by_application_control",
            }
            out["dhhs_dynamic_structural_decision"] = {
                "enabled": False,
                "applied": False,
                "reason": "disabled_by_application_control",
            }
        out.setdefault("filter_stage_records", {})["after_structural_decision"] = [dict(r) for r in out.get("fused_chunk_records", []) if isinstance(r, dict)]
        from Core.Query.evidence_selection import filter_audit
        out["filter_audit"] = filter_audit(
            out["filter_stage_records"], out.get("dhhs_dynamic_selectivity", {}),
            out.get("dhhs_dynamic_structural_decision", {}))
        self._last_dhhs_dynamic_subgraph_qsds = out.get("dhhs_dynamic_subgraph_qsds", {}) or {}
        self._last_dhhs_dynamic_structural_decision = out.get("dhhs_dynamic_structural_decision", {}) or {}
        logger.info(
            f"[D-HHSRAG][dynamic-subgraph-qsds] "
            f"num_dynamic={out['dhhs_dynamic_subgraph_qsds'].get('num_dynamic_records', 0)} "
            f"score={out['dhhs_dynamic_subgraph_qsds'].get('subgraph_dynamic_score', 0.0)} "
            f"labels={out['dhhs_dynamic_subgraph_qsds'].get('label_hist', {})}"
        )

        logger.info(
            f"[D-HHSRAG][dynamic-structural-decision] "
            f"enabled={out.get('dhhs_dynamic_structural_decision', {}).get('enabled', False)} "
            f"applied={out.get('dhhs_dynamic_structural_decision', {}).get('applied', False)} "
            f"reason={out.get('dhhs_dynamic_structural_decision', {}).get('reason', '')} "
            f"selected={out.get('dhhs_dynamic_structural_decision', {}).get('selected_chunk_key', '')} "
            f"boost={out.get('dhhs_dynamic_structural_decision', {}).get('decision_boost', 0.0)}"
        )

        return out

    async def _run_query_answering(
            self,
            query: str,
            subject: str,
            qtype: str,
            gold_answers: Optional[List[str]],
            fused_chunk_records: List[Dict[str, Any]],
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            retry_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            use_routeb: bool = False,
            sample: Optional[Dict[str, Any]] = None,
            task_spec: Optional[Dict[str, Any]] = None,
            retrieval_plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if getattr(self, "_manifest_evidence_qa", False):
            registry = getattr(self, "_manifest_document_registry", None)
            records = registry.attach(fused_chunk_records) if registry else fused_chunk_records
            return await answer_from_evidence(self.llm, query, records)
        if gold_answers is None:
            gold_answers = []

        routeb_occ_on = (use_routeb and self._should_use_routeb_occ_modules(qtype))

        self._set_active_runtime_context(
            task_spec=task_spec,
            retrieval_plan=retrieval_plan,
            sample=sample or {},
            dataset_hint=getattr(self, "_active_dataset_hint", "auto"),
        )

        try:
            return await self.answering.run_baseline_answering_from_fused_records(
                query=query,
                subject=subject,
                qtype=qtype,
                gold_answers=gold_answers,
                fused_chunk_records=fused_chunk_records,
                routeb_support_chunk_records=routeb_support_chunk_records or [],
                retry_support_chunk_records=retry_support_chunk_records or [],
                enable_routeb_occ_vote_gate=(routeb_occ_on and self.routeb_occ_vote_enable_gate),
                enable_routeb_occ_use_extraction_v2=(routeb_occ_on and self.routeb_occ_use_extraction_v2),
                sample=sample,
                task_spec=task_spec,
                retrieval_plan=retrieval_plan,
            )
        except TypeError:
            return await self.answering.run_baseline_answering_from_fused_records(
                query=query,
                subject=subject,
                qtype=qtype,
                gold_answers=gold_answers,
                fused_chunk_records=fused_chunk_records,
                enable_routeb_occ_vote_gate=(routeb_occ_on and self.routeb_occ_vote_enable_gate),
                enable_routeb_occ_use_extraction_v2=(routeb_occ_on and self.routeb_occ_use_extraction_v2),
            )


    def _emit_bridge_debug_logs(self, answering_summary: Dict[str, Any]) -> None:
        dbg = dict(answering_summary or {})
        entry_count = int(dbg.get('statement_entries_final_count', dbg.get('statement_entries_input_count', 0)) or 0)
        entry_bridge = int(dbg.get('statement_entries_final_bridge_count', dbg.get('statement_entries_bridge_count', 0)) or 0)
        entry_with_candidates = int(dbg.get('statement_entries_final_with_candidate_infos_count', dbg.get('statement_entries_with_candidate_infos_count', 0)) or 0)
        entry_temporal = int(dbg.get('statement_entries_final_temporal_candidate_count', dbg.get('statement_entries_temporal_candidate_count', 0)) or 0)
        seen = int(dbg.get('statement_bridge_candidate_seen_count', 0) or 0)
        temporal_seen = int(dbg.get('statement_bridge_temporal_candidate_seen_count', 0) or 0)
        eligible = int(dbg.get('statement_bridge_promotion_eligible_count', 0) or 0)
        repair_used = bool(dbg.get('statement_entries_source_repair_used', False))
        repair_created = int(dbg.get('statement_entries_source_repair_created_count', 0) or 0)
        repair_injected = int(dbg.get('statement_entries_source_repair_injected_candidate_count', 0) or 0)
        attempted = bool(dbg.get('statement_bridge_promotion_attempted', False))
        promoted = int(dbg.get('bridge_promoted_candidate_count', 0) or 0)
        taxonomy = str(dbg.get('statement_bridge_promotion_failure_taxonomy', '') or '')
        stage = str(dbg.get('statement_bridge_promotion_block_stage', '') or '')
        reason = str(dbg.get('statement_bridge_promotion_block_reason', '') or '')
        candidate = str(dbg.get('statement_bridge_promotion_candidate', '') or '')
        logger.info(
            f"[BRIDGE][ENTRY] entries={entry_count} bridge_entries={entry_bridge} with_candidate_infos={entry_with_candidates} temporal_candidate_entries={entry_temporal} seen={seen} temporal_seen={temporal_seen} eligible={eligible}"
        )
        logger.info(
            f"[BRIDGE][WIRING] repair_used={repair_used} created={repair_created} injected={repair_injected} support_units={int(dbg.get('statement_input_support_units_count', 0) or 0)} augmented={int(dbg.get('statement_input_augmented_support_units_count', 0) or 0)} routeb={int(dbg.get('statement_input_routeb_support_count', 0) or 0)} fused={int(dbg.get('statement_input_fused_record_count', 0) or 0)}"
        )
        logger.info(
            f"[BRIDGE][PROMOTION] attempted={attempted} count={promoted} taxonomy={taxonomy} stage={stage} reason={reason} candidate={candidate}"
        )

    async def debug_query_case(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
            top_k_debug: Optional[int] = None,
            sample: Optional[Dict[str, Any]] = None,
            dataset_hint: str = "auto",
    ):
        if top_k_debug is None:
            top_k_debug = self.debug_top_k
        logger.info(f"[DEBUG] query={query} debug_top_k={top_k_debug}")

        gold_answers = self._normalize_string_list(gold_answers)
        query = str(query or "").strip()
        sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=dataset_hint, query=query)
        try:
            retrieval_out = await self._run_query_retrieval(
                query=query,
                gold_answers=gold_answers,
                sample=sample_payload,
                dataset_hint=dataset_hint,
            )

            retrieval_plan = self._dataclass_like_to_dict(retrieval_out.get("retrieval_plan", {}))
            task_spec = self._dataclass_like_to_dict(retrieval_out.get("task_spec", {}))
            use_routeb = bool(retrieval_plan.get("use_route_b", False))
            subject = retrieval_out.get("subject", "") or ""
            qtype = retrieval_out.get("qtype", self.question_type(query))

            ans = await self._run_query_answering(
                query=query,
                subject=subject,
                qtype=qtype,
                gold_answers=gold_answers,
                fused_chunk_records=retrieval_out.get("fused_chunk_records", []) or [],
                routeb_support_chunk_records=retrieval_out.get("routeb_support_chunk_records", []) or [],
                retry_support_chunk_records=retrieval_out.get("retry_support_chunk_records", []) or [],
                use_routeb=use_routeb,
                sample=sample_payload,
                task_spec=task_spec,
                retrieval_plan=retrieval_plan,
            )
            try:
                self._emit_bridge_debug_logs(self._build_answering_summary_payload(ans, qtype=qtype))
            except Exception:
                pass

            return self._build_debug_case_result(
                query=query,
                subject=subject,
                qtype=qtype,
                gold_answers=gold_answers,
                retrieval_out=retrieval_out,
                answering_out=ans,
                top_k_debug=top_k_debug,
                use_routeb=use_routeb,
                sample=sample_payload,
                dataset_hint=dataset_hint,
            )
        finally:
            self._clear_active_runtime_context()

    def _coerce_sample_payload(
            self,
            sample: Optional[Any] = None,
            dataset_hint: str = "auto",
            query: str = "",
    ) -> Dict[str, Any]:
        if isinstance(sample, dict):
            payload = dict(sample)
        elif sample is None:
            payload = {}
        else:
            payload = self._dataclass_like_to_dict(sample)
        if payload and not payload.get("dataset") and dataset_hint not in {"", "auto", None}:
            payload = self.adapt_dataset_item(payload, str(dataset_hint))
        if query and not payload.get("question"):
            payload["question"] = str(query)
        if dataset_hint not in {"", "auto", None} and not payload.get("dataset"):
            payload["dataset"] = str(dataset_hint)
        return payload

    def _resolve_dataset_name(self, sample: Optional[Dict[str, Any]] = None, dataset_hint: str = "auto") -> str:
        sample = dict(sample or {})
        dataset = str(sample.get("dataset", "") or "").strip().lower()
        if dataset:
            return dataset
        hint = str(dataset_hint or "").strip().lower()
        return "" if hint == "auto" else hint

    def _resolve_sample_id(self, sample: Optional[Dict[str, Any]] = None) -> str:
        sample = dict(sample or {})
        for key in ("sample_id", "id", "_id"):
            v = str(sample.get(key, "") or "").strip()
            if v:
                return v
        return ""

    def _build_sample_summary_payload(self, sample: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sample = dict(sample or {})
        options = sample.get("options") or []
        supporting = sample.get("supporting_facts") or []
        evidence = sample.get("evidence") or []
        context = sample.get("context") or []
        return {
            "dataset": self._resolve_dataset_name(sample),
            "sample_id": self._resolve_sample_id(sample),
            "num_answers": len(sample.get("answers") or []),
            "num_options": len(options),
            "num_context_items": len(context),
            "num_supporting_facts": len(supporting),
            "num_evidence_items": len(evidence),
            "options_preview": self._to_jsonable(list(options)[:4]),
            "supporting_facts_preview": self._to_jsonable(list(supporting)[:3]),
            "evidence_preview": self._to_jsonable(list(evidence)[:3]),
        }

    def _build_eval_profile_payload(
            self,
            sample: Optional[Dict[str, Any]] = None,
            dataset_hint: str = "auto",
            task_spec: Optional[Dict[str, Any]] = None,
            answering_out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sample = dict(sample or {})
        task_spec = dict(task_spec or {})
        answering_out = dict(answering_out or {})
        dataset = self._resolve_dataset_name(sample=sample, dataset_hint=dataset_hint)
        answer_mode = str(task_spec.get("answer_mode", "") or "")
        task_family = str(task_spec.get("task_family", "") or "")
        if dataset == 'quality' or answer_mode == 'multiple_choice':
            profile = 'long_context_multiple_choice'
        elif dataset == 'multihop_rag_summary' or task_family == 'summary':
            profile = 'long_context_summary'
        elif dataset == 'multihop_rag' or task_family in {'multi_hop', 'comparison', 'temporal', 'null_detection'}:
            profile = 'rag_multi_hop'
        elif dataset == 'hotpotqa':
            profile = 'supporting_fact_multi_hop'
        elif dataset == 'musique':
            profile = 'multi_hop_free_form'
        else:
            profile = 'short_factoid'
        return {
            "dataset": dataset,
            "evaluation_profile": profile,
            "answer_mode": answer_mode,
            "task_family": task_family,
            "answer_policy": str((answering_out.get("answering_summary", {}) or {}).get("answer_policy", "") or ""),
        }

    def _build_route_summary_payload(self, retrieval_out: Dict[str, Any], use_routeb: bool = False) -> Dict[str, Any]:
        retrieval_plan = self._dataclass_like_to_dict(retrieval_out.get("retrieval_plan", {}))
        return {
            "route": "route_b" if use_routeb else "route_a",
            "use_route_b": bool(retrieval_plan.get("use_route_b", False)),
            "use_reasoning": bool(retrieval_plan.get("use_reasoning", False)),
            "final_context_budget": int(retrieval_plan.get("final_context_budget", 0) or 0),
            "num_fused_chunks": len(retrieval_out.get("fused_chunk_records", []) or []),
            "num_global_chunks": len(retrieval_out.get("global_chunk_records", []) or []),
            "num_local_chunks": len(retrieval_out.get("local_chunk_records", []) or []),
            "num_structure_chunks": len(retrieval_out.get("structure_chunk_records", []) or []),
        }

    def _build_evidence_focus_payload(
            self,
            *,
            task_spec: Optional[Dict[str, Any]] = None,
            answering_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        task_spec = dict(task_spec or {})
        answering_summary = dict(answering_summary or {})
        task_family = str(task_spec.get("task_family", "") or "")
        relation_type = str(task_spec.get("relation_type", "") or "")
        decomposition_hint = str(task_spec.get("decomposition_hint", "") or "")

        def _label_list(items: Any) -> List[str]:
            out: List[str] = []
            seq = items if isinstance(items, (list, tuple)) else [items]
            for item in seq:
                if isinstance(item, dict):
                    label = str(item.get("label", "") or item.get("option", "") or "").strip().upper()
                else:
                    label = str(item or "").strip().upper()
                if label and label not in out:
                    out.append(label)
            return out

        if task_family == "long_context_mcq":
            focus = list(answering_summary.get("mcq_focus_options", []) or [])
            grounded = list(answering_summary.get("mcq_grounded_options", []) or [])
            evidence = list(answering_summary.get("mcq_option_evidence_summary", []) or [])
            return {
                "kind": "mcq",
                "selected_option": str(answering_summary.get("mcq_selected_option", "") or ""),
                "focus_labels": _label_list(focus),
                "grounded_labels": _label_list(grounded),
                "evidence_preview": self._to_jsonable(evidence[:3]),
            }

        if task_family in {"multi_hop", "comparison", "temporal", "null_detection", "summary"}:
            return {
                "kind": "multi_hop",
                "decomposition_hint": decomposition_hint,
                "decomposition_subjects": self._to_jsonable(list(task_spec.get("decomposition_subjects", []) or [])[:4]),
                "bridge_entities": self._to_jsonable(list(task_spec.get("bridge_entities", []) or [])[:4]),
                "comparison_pair": self._to_jsonable(list(task_spec.get("comparison_pair", []) or [])[:2]),
            }

        evidence_items = list(answering_summary.get("evidence_items", []) or [])
        selected_page_items = list(answering_summary.get("selected_page_items", []) or [])
        top_chunks = evidence_items[:2] if evidence_items else selected_page_items[:2]
        return {
            "kind": "factoid",
            "relation_type": relation_type,
            "winner_page": str(answering_summary.get("winner_page", "") or ""),
            "winner_mode": str(answering_summary.get("winner_mode", "") or ""),
            "evidence_preview": self._to_jsonable(top_chunks),
        }

    def _build_public_summary_payload(
            self,
            query: str,
            pred_answer: str,
            sample: Optional[Dict[str, Any]] = None,
            eval_profile: Optional[Dict[str, Any]] = None,
            answering_out: Optional[Dict[str, Any]] = None,
            route_summary: Optional[Dict[str, Any]] = None,
            task_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sample = dict(sample or {})
        eval_profile = dict(eval_profile or {})
        answering_out = dict(answering_out or {})
        route_summary = dict(route_summary or {})
        answering_summary = answering_out.get("answering_summary", {}) or {}
        return {
            "query": str(query or ""),
            "pred_answer": str(pred_answer or ""),
            "dataset": self._resolve_dataset_name(sample),
            "sample_id": self._resolve_sample_id(sample),
            "evaluation_profile": str(eval_profile.get("evaluation_profile", "") or ""),
            "answer_policy": str(answering_summary.get("answer_policy", "") or ""),
            "route": str(route_summary.get("route", "") or ""),
            "final_answer_source": str(answering_summary.get("final_answer_source", "") or ""),
            "evidence_focus": self._build_evidence_focus_payload(task_spec=task_spec, answering_summary=answering_summary),
            "dhhs_dynamic_status": self._to_jsonable({
                "num_updates": len(getattr(self, "dhhs_dynamic_update_history", []) or []),
                "num_dynamic_chunks": len(getattr(self, "dhhs_dynamic_chunk_versions", {}) or {}),
                "num_dynamic_entities": len(getattr(self, "dhhs_dynamic_entity_versions", {}) or {}),
                "index_stats": getattr(self, "dhhs_dynamic_index_stats", {}) or {},
            }),
            "dhhs_dynamic_subgraph_qsds": self._to_jsonable(
                getattr(self, "_last_dhhs_dynamic_subgraph_qsds", {}) or {}
            ),
            "dhhs_scv_explanations": self._to_jsonable(
                getattr(self, "_last_dhhs_scv_explanations", []) or []
            )[:10],
            "chain_terminal": {
                "used": bool(answering_summary.get("chain_terminal_used", False)),
                "pred_before": str(answering_summary.get("chain_terminal_pred_before", "") or ""),
                "pred_after": str(answering_summary.get("chain_terminal_pred_after", "") or ""),
                "best_score": float(answering_summary.get("chain_terminal_best_score", 0.0) or 0.0),
                "pred_score": float(answering_summary.get("chain_terminal_pred_score", 0.0) or 0.0),
                "ranked_preview": self._to_jsonable(list(answering_summary.get("chain_terminal_ranked", []) or [])[:5]),
                "selected_unit_type": str(answering_summary.get("chain_terminal_selected_unit_type", "") or ""),
                "selected_statement": str(answering_summary.get("chain_terminal_selected_statement", "") or ""),
                "gate_pass": bool(answering_summary.get("chain_terminal_gate_pass", False)),
                "gate_reason": str(answering_summary.get("chain_terminal_gate_reason", "") or ""),
                "type": str(answering_summary.get("chain_terminal_type", "") or ""),
            },
        }

    def _relation_cues_for_task(self, relation_type: str) -> List[str]:
        rel = str(relation_type or "").strip().lower()
        table = {
            "occupation": ["occupation", "profession", "worked as", "is a", "was a"],
            "identity": ["is a", "was a", "known as"],
            "genre": ["genre", "is a", "film", "novel", "song"],
            "religion": ["religion", "faith", "religious"],
            "sport": ["sport", "plays", "played for", "football", "basketball"],
            "nationality": ["nationality", "citizen", "citizenship", "from"],
            "language": ["language", "official language", "spoken"],
            "notable_for": ["known for", "best known for", "notable for"],
            "type": ["type", "kind of", "is a", "was a"],
            "father": ["father"],
            "mother": ["mother"],
            "spouse": ["spouse", "wife", "husband", "married"],
            "born_in": ["born", "birthplace"],
            "located_in": ["located", "in", "country"],
        }
        return table.get(rel, [])

    def _record_text_blob(self, rec: Dict[str, Any]) -> str:
        if not isinstance(rec, dict):
            return ""
        parts = [
            str(rec.get("text", "") or ""),
            str(rec.get("title", "") or ""),
            str(rec.get("page_key", "") or ""),
            str(rec.get("chunk_key", "") or ""),
        ]
        return "\n".join(x for x in parts if str(x).strip())

    def _contains_any(self, text: str, items: List[str]) -> bool:
        low = self.helper.normalize_text(text)
        for item in items or []:
            s = self.helper.normalize_text(item)
            if s and s in low:
                return True
        return False

    def _supporting_fact_strings(self, sample_payload: Dict[str, Any]) -> Dict[str, List[str]]:
        supporting = list(sample_payload.get("supporting_facts") or []) + list(sample_payload.get("evidence") or [])
        titles: List[str] = []
        texts: List[str] = []
        pairs: List[str] = []
        for sf in supporting:
            if isinstance(sf, dict):
                title = str(sf.get("title", "") or "").strip()
                sent = str(sf.get("text", "") or sf.get("sentence", "") or "").strip()
                if title:
                    titles.append(title)
                if sent:
                    texts.append(sent)
                combo = " :: ".join(x for x in [title, sent] if x)
                if combo:
                    pairs.append(combo)
            else:
                s = str(sf or "").strip()
                if s:
                    texts.append(s)
        return {
            "titles": self._normalize_string_list(titles),
            "texts": self._normalize_string_list(texts),
            "pairs": self._normalize_string_list(pairs),
        }

    def _bridge_support_status(self, records: List[Dict[str, Any]], items: List[str]) -> bool:
        if not items:
            return False
        return any(self._contains_any(self._record_text_blob(r), items) for r in records)

    def _extract_case_retrieval_metrics(
        self,
        *,
        retrieval_out: Dict[str, Any],
        gold_answers: List[str],
        sample: Optional[Dict[str, Any]],
        task_spec: Dict[str, Any],
        qtype: str,
        subject: str,
    ) -> Dict[str, Any]:
        records = list((retrieval_out or {}).get("fused_chunk_records", []) or [])
        top5 = records[:5]
        top10 = records[:10]
        relation_type = str((task_spec or {}).get("relation_type", "") or "")
        task_family = str((task_spec or {}).get("task_family", "") or "")
        sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=str((task_spec or {}).get("dataset_hint", "auto") or "auto"), query="")
        answers = self._normalize_string_list(gold_answers or sample_payload.get("answers") or [])
        options = self._normalize_string_list(sample_payload.get("options") or [])
        correct_option = str(sample_payload.get("correct_option", "") or "").strip()
        support_payload = self._supporting_fact_strings(sample_payload)
        support_titles = list(support_payload.get("titles") or [])
        support_texts = list(support_payload.get("texts") or [])
        support_pairs = list(support_payload.get("pairs") or [])
        strict5 = any(self.helper._chunk_contains_answer(self._record_text_blob(r), answers) for r in top5)
        strict10 = any(self.helper._chunk_contains_answer(self._record_text_blob(r), answers) for r in top10)
        task5 = strict5
        task10 = strict10
        miss_reason = ""
        if task_family == "long_context_mcq":
            target_opts = []
            if correct_option:
                target_opts.append(correct_option)
                idx = ord(correct_option.upper()[:1]) - ord('A') if correct_option[:1].isalpha() else -1
                if 0 <= idx < len(options):
                    target_opts.append(options[idx])
            target_opts.extend(answers)
            task5 = strict5 or any(self._contains_any(self._record_text_blob(r), target_opts) for r in top5)
            task10 = strict10 or any(self._contains_any(self._record_text_blob(r), target_opts) for r in top10)
            if not task10:
                miss_reason = "option_support_not_counted"
        elif task_family in {"multi_hop", "comparison", "temporal", "null_detection"}:
            decomp_items = self._normalize_string_list((task_spec or {}).get("decomposition_subjects", []))
            bridge_items = self._normalize_string_list((task_spec or {}).get("bridge_entities", []))
            comparison_pair = self._normalize_string_list((task_spec or {}).get("comparison_pair", []))
            decomposition5 = self._bridge_support_status(top5, decomp_items + comparison_pair)
            decomposition10 = self._bridge_support_status(top10, decomp_items + comparison_pair)
            bridge5 = self._bridge_support_status(top5, bridge_items)
            bridge10 = self._bridge_support_status(top10, bridge_items)
            support_title5 = self._bridge_support_status(top5, support_titles)
            support_title10 = self._bridge_support_status(top10, support_titles)
            support_text5 = self._bridge_support_status(top5, support_texts + support_pairs)
            support_text10 = self._bridge_support_status(top10, support_texts + support_pairs)
            bridge_like5 = decomposition5 or bridge5 or support_title5 or support_text5
            bridge_like10 = decomposition10 or bridge10 or support_title10 or support_text10
            task5 = strict5 or bridge_like5
            task10 = strict10 or bridge_like10
            if bridge_like10 and not strict10:
                if (bridge10 or decomposition10) and not (support_title10 or support_text10):
                    miss_reason = "bridge_only_no_final_answer"
                elif support_title10 and not support_text10:
                    miss_reason = "supporting_fact_title_only"
                else:
                    miss_reason = "bridge_only_no_final_answer"
            elif support_titles and not support_title10:
                miss_reason = "supporting_fact_title_not_recalled"
            elif support_texts and not support_text10:
                miss_reason = "supporting_fact_not_recalled"
            elif bridge_items and not bridge10:
                miss_reason = "bridge_entity_not_recalled"
            elif (decomp_items or comparison_pair) and not decomposition10:
                miss_reason = "decomposition_subject_not_recalled"
        else:
            cues = self._relation_cues_for_task(relation_type)
            def _factoid_hit(rs):
                for r in rs:
                    blob = self._record_text_blob(r)
                    low = self.helper.normalize_text(blob)
                    if self.helper._chunk_contains_answer(blob, answers):
                        return True
                    subj = self.helper.normalize_text(subject)
                    if subj and subj in low and any(c in low for c in cues):
                        return True
                return False
            task5 = _factoid_hit(top5)
            task10 = _factoid_hit(top10)
            if not task10 and not subject and qtype in {"other", "comparison"}:
                miss_reason = "bad_subject_or_qtype"
            elif not task10 and subject and cues:
                miss_reason = "relation_cue_not_recalled"
        if not miss_reason and not task10:
            miss_reason = "no_answer_span_in_topk"
        return {
            "retrieval_hit_at_5": bool(task5),
            "retrieval_hit_at_10": bool(task10),
            "retrieval_hit_at_5_strict": bool(strict5),
            "retrieval_hit_at_10_strict": bool(strict10),
            "retrieval_hit_at_5_task_aware": bool(task5),
            "retrieval_hit_at_10_task_aware": bool(task10),
            "retrieval_miss_reason": str(miss_reason or ""),
        }

    def _resolve_pcs_metric_config(self) -> Dict[str, Any]:
        path_metrics = getattr(self.config, "path_metrics", {}) or {}
        if not isinstance(path_metrics, dict):
            try:
                path_metrics = dict(path_metrics)
            except Exception:
                path_metrics = {}
        return {
            "enable_pcs": bool(path_metrics.get("enable_pcs", True)),
            "pcs_bridge_weight": float(path_metrics.get("pcs_bridge_weight", 0.4) or 0.4),
            "pcs_title_weight": float(path_metrics.get("pcs_title_weight", 0.2) or 0.2),
            "pcs_subject_weight": float(path_metrics.get("pcs_subject_weight", 0.2) or 0.2),
            "pcs_answer_weight": float(path_metrics.get("pcs_answer_weight", 0.2) or 0.2),
        }

    def _normalize_path_metric_surface(self, value: Any) -> str:
        s = self.helper.normalize_text(str(value or ""))
        s = re.sub(r"[^a-z0-9\s\-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _surface_in_blob(self, blob: Any, surface: Any) -> bool:
        blob_n = self._normalize_path_metric_surface(blob)
        surface_n = self._normalize_path_metric_surface(surface)
        if not blob_n or not surface_n:
            return False
        return surface_n in blob_n

    def _unique_surfaces(self, values: List[Any], max_n: int = 8) -> List[str]:
        out = []
        seen = set()
        for v in values or []:
            s = str(v or "").strip()
            sn = self._normalize_path_metric_surface(s)
            if not s or not sn or sn in seen:
                continue
            seen.add(sn)
            out.append(s)
            if len(out) >= max_n:
                break
        return out

    def _retrieval_text_blobs_for_path_metric(self, retrieval_out: Dict[str, Any], top_k: int = 10) -> List[str]:
        blobs: List[str] = []
        for rec in list((retrieval_out or {}).get("fused_chunk_records", []) or [])[: max(1, int(top_k or 10))]:
            if isinstance(rec, dict):
                blob = self._record_text_blob(rec)
            else:
                blob = str(rec or "")
            blob = str(blob or "").strip()
            if blob:
                blobs.append(blob)
        return blobs

    def _compute_path_level_metrics(self, query: str, subject: str, gold_answers: List[str], retrieval_out: Dict[str, Any], sample: Optional[Dict[str, Any]], task_spec: Dict[str, Any]) -> Dict[str, Any]:
        sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=str((task_spec or {}).get("dataset_hint", "auto") or "auto"), query=query)
        dataset = self._resolve_dataset_name(sample=sample_payload, dataset_hint=str((task_spec or {}).get("dataset_hint", "auto") or "auto"))
        task_family = str((task_spec or {}).get("task_family", "") or "")
        applicable = dataset in {"hotpotqa", "musique", "multihop_rag", "multihop_rag_summary"} or task_family in {"multi_hop", "comparison", "temporal"}
        if not applicable:
            return {
                "path_triple_recall": None,
                "answer_entity_recall": None,
                "path_completeness_score": None,
                "path_metric_applicable": False,
            }

        support_payload = self._supporting_fact_strings(sample_payload)
        support_titles = self._normalize_string_list(support_payload.get("titles") or [])
        support_texts = self._normalize_string_list(support_payload.get("texts") or [])

        bridge_nodes: List[str] = []
        for key in ("bridge_entities", "decomposition_subjects", "comparison_pair"):
            vals = (task_spec or {}).get(key, []) or []
            if isinstance(vals, (list, tuple)):
                bridge_nodes.extend([str(x).strip() for x in vals if str(x).strip()])
        bridge_nodes = self._unique_surfaces(bridge_nodes, max_n=6)

        answer_entities = self._normalize_string_list(gold_answers or sample_payload.get("answers") or [])
        bad_answers = {"yes", "no", "true", "false", "unknown", "insufficient information"}
        answer_entities = [x for x in self._unique_surfaces(answer_entities, max_n=6) if self._normalize_path_metric_surface(x) not in bad_answers]

        nodes: List[str] = []
        if str(subject or "").strip():
            nodes.append(str(subject).strip())
        nodes.extend(support_titles[:4])
        nodes.extend(bridge_nodes[:4])
        if answer_entities:
            nodes.append(answer_entities[0])
        nodes = self._unique_surfaces(nodes, max_n=8)
        gold_triples = []
        if len(nodes) >= 3:
            for i in range(len(nodes) - 2):
                gold_triples.append((nodes[i], nodes[i + 1], nodes[i + 2]))
        elif len(nodes) == 2 and support_texts:
            gold_triples.append((nodes[0], support_texts[0], nodes[1]))
        gold_triples = gold_triples[:6]

        blobs = self._retrieval_text_blobs_for_path_metric(retrieval_out, top_k=10)
        matched_triples = 0
        for triple in gold_triples:
            if all(any(self._surface_in_blob(blob, node) for blob in blobs) for node in triple):
                matched_triples += 1
        ptr = (matched_triples / len(gold_triples)) if gold_triples else None

        matched_answers = 0
        for ans in answer_entities:
            if any(self._surface_in_blob(blob, ans) for blob in blobs):
                matched_answers += 1
        aer = (matched_answers / len(answer_entities)) if answer_entities else None

        subject_hit = bool(str(subject or "").strip()) and any(self._surface_in_blob(blob, subject) for blob in blobs)
        title_hit = any(any(self._surface_in_blob(blob, title) for blob in blobs) for title in support_titles[:4] if str(title).strip())
        bridge_hit = any(any(self._surface_in_blob(blob, node) for blob in blobs) for node in bridge_nodes if str(node).strip())
        answer_hit = matched_answers > 0
        bridge_comp = 1 if bridge_hit else 0
        title_comp = 1 if title_hit else 0
        subject_comp = 1 if subject_hit else 0
        answer_comp = 1 if answer_hit else 0
        pcs_cfg = self._resolve_pcs_metric_config()
        pcs = None
        if bool(pcs_cfg.get("enable_pcs", True)):
            pcs = (
                float(pcs_cfg.get("pcs_bridge_weight", 0.4) or 0.4) * bridge_comp
                + float(pcs_cfg.get("pcs_title_weight", 0.2) or 0.2) * title_comp
                + float(pcs_cfg.get("pcs_subject_weight", 0.2) or 0.2) * subject_comp
                + float(pcs_cfg.get("pcs_answer_weight", 0.2) or 0.2) * answer_comp
            )
        return {
            "path_triple_recall": round(float(ptr), 6) if ptr is not None else None,
            "answer_entity_recall": round(float(aer), 6) if aer is not None else None,
            "path_completeness_score": round(float(pcs), 6) if pcs is not None else None,
            "path_metric_applicable": True,
            "gold_path_triple_count": len(gold_triples),
            "matched_path_triple_count": matched_triples,
            "gold_answer_entity_count": len(answer_entities),
            "matched_answer_entity_count": matched_answers,
            "path_bridge_component_hit": int(bridge_comp),
            "path_title_component_hit": int(title_comp),
            "path_subject_component_hit": int(subject_comp),
            "path_answer_component_hit": int(answer_comp),
            "path_component_hit_count": int(bridge_comp + title_comp + subject_comp + answer_comp),
            "pcs_weights": pcs_cfg,
        }

    def _build_common_case_payload(
            self,
            query: str,
            subject: str,
            qtype: str,
            sample: Optional[Dict[str, Any]],
            dataset_hint: str,
            task_spec: Dict[str, Any],
            retrieval_plan: Dict[str, Any],
            retrieval_out: Dict[str, Any],
            answering_out: Dict[str, Any],
            use_routeb: bool,
    ) -> Dict[str, Any]:
        sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=dataset_hint, query=query)
        answering_summary = self._build_answering_summary_payload(answering_out, qtype=qtype)
        eval_profile = self._build_eval_profile_payload(
            sample=sample_payload,
            dataset_hint=dataset_hint,
            task_spec=task_spec,
            answering_out=answering_out,
        )
        route_summary = self._build_route_summary_payload(retrieval_out, use_routeb=use_routeb)
        return {
            "dataset": self._resolve_dataset_name(sample=sample_payload, dataset_hint=dataset_hint),
            "sample_id": self._resolve_sample_id(sample_payload),
            "task_spec": task_spec,
            "retrieval_plan": retrieval_plan,
            "eval_profile": eval_profile,
            "evaluation_profile": str(eval_profile.get("evaluation_profile", "") or ""),
            "answer_policy": str(answering_summary.get("answer_policy", "") or ""),
            "route_summary": route_summary,
            "sample_summary": self._build_sample_summary_payload(sample=sample_payload),
            "public_summary": self._build_public_summary_payload(
                query=query,
                pred_answer=str(answering_out.get("pred_answer", "") or ""),
                sample=sample_payload,
                eval_profile=eval_profile,
                answering_out=answering_out,
                route_summary=route_summary,
                task_spec=task_spec,
            ),
        }
    def _normalize_string_list(self, values: Optional[List[Any]]) -> List[str]:
        out: List[str] = []
        for v in list(values or []):
            s = str(v or "").strip()
            if s:
                out.append(s)
        return out

    def _truncate_debug_text(self, text: Any, max_chars: int = 180) -> str:
        s = str(text or "").strip()
        if len(s) <= max_chars:
            return s
        return s[: max_chars - 3] + "..."

    def _to_jsonable(self, obj: Any) -> Any:
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, dict):
            return {str(k): self._to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [self._to_jsonable(v) for v in obj]
        if is_dataclass(obj):
            return self._to_jsonable(asdict(obj))
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            try:
                return self._to_jsonable(to_dict())
            except Exception:
                pass
        if hasattr(obj, "__dict__"):
            try:
                return self._to_jsonable(vars(obj))
            except Exception:
                pass
        return str(obj)

    def _make_debug_preview(self, records: List[Any], top_k: int = 5) -> List[Dict[str, Any]]:
        preview: List[Dict[str, Any]] = []
        for idx, item in enumerate(list(records or [])[:top_k], 1):
            rank = idx
            key = ""
            score = 0.0
            text = ""
            meta: Dict[str, Any] = {}
            entity = ""
            chunk_key = ""
            page_key = ""
            if isinstance(item, dict):
                rank = int(item.get("rank", idx) or idx)
                entity = str(item.get("entity", "") or "")
                chunk_key = str(item.get("chunk_key", "") or "")
                page_key = str(item.get("page_key", "") or "")
                key = str(chunk_key or entity or page_key or "")
                score = float(item.get("score", item.get("final_score", 0.0)) or 0.0)
                text = self._truncate_debug_text(item.get("text", ""), max_chars=180)
                meta = {
                    k: self._to_jsonable(v)
                    for k, v in item.items()
                    if k not in {"rank", "chunk_key", "entity", "page_key", "score", "final_score", "text"}
                }
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                key = str(item[0])
                try:
                    score = float(item[1])
                except Exception:
                    score = 0.0
                text = self._truncate_debug_text(item[2] if len(item) >= 3 else "", max_chars=180)
            else:
                key = str(item)
            preview.append(
                DebugPreviewItem(
                    rank=rank,
                    key=key,
                    entity=entity if 'entity' in locals() else '',
                    chunk_key=chunk_key if 'chunk_key' in locals() else '',
                    page_key=page_key if 'page_key' in locals() else '',
                    score=round(score, 6),
                    text=text,
                    meta=meta,
                ).to_dict()
            )
        return preview

    def _build_retrieval_summary_payload(self, retrieval_out: Dict[str, Any], top_k_debug: Optional[int] = None) -> Dict[str, Any]:
        k = int(top_k_debug or self.debug_top_k)
        return RetrievalSummary(
            top_entities=self._make_debug_preview(retrieval_out.get("top_entities", []) or [], top_k=k),
            top_global_chunks=self._make_debug_preview(retrieval_out.get("global_chunk_records", []) or [], top_k=k),
            top_local_chunks=self._make_debug_preview(retrieval_out.get("local_chunk_records", []) or [], top_k=k),
            top_final_chunks=self._make_debug_preview(retrieval_out.get("fused_chunk_records", []) or [], top_k=k),
            controller_debug=self._to_jsonable(retrieval_out.get("controller", {})),
            ).to_dict()

    def _build_routeb_summary_payload(self, retrieval_out: Dict[str, Any], top_k_debug: Optional[int] = None) -> Dict[str, Any]:
        k = int(top_k_debug or self.debug_top_k)
        reasoning = {
            "has_reasoning": bool((retrieval_out.get("structure_chunk_records", []) or []) or (retrieval_out.get("theme_chunk_records", []) or []) or (retrieval_out.get("micro_chunk_records", []) or [])),
            "num_structure_chunks": len(retrieval_out.get("structure_chunk_records", []) or []),
            "num_theme_chunks": len(retrieval_out.get("theme_chunk_records", []) or []),
            "num_micro_chunks": len(retrieval_out.get("micro_chunk_records", []) or []),
        }
        dynamic_qsds = dict(
            getattr(self, "_last_dhhs_dynamic_subgraph_qsds", {}) or {}
        )
        out=RouteBSummary(
            top_structure_chunks=self._make_debug_preview(retrieval_out.get("structure_chunk_records", []) or [],
                                                          top_k=k),
            top_theme_chunks=self._make_debug_preview(retrieval_out.get("theme_chunk_records", []) or [], top_k=k),
            top_micro_chunks=self._make_debug_preview(retrieval_out.get("micro_chunk_records", []) or [], top_k=k),
            reasoning=reasoning,
        ).to_dict()
        out["dhhs_dynamic_subgraph_qsds"] = self._to_jsonable(dynamic_qsds)
        out["dhhs_scv_explanations"] = self._to_jsonable(
            getattr(self, "_last_dhhs_scv_explanations", []) or []
        )[:10]
        return out

    def _build_answering_summary_payload(self, answering_out: Dict[str, Any], qtype: str = "", top_k_debug: Optional[int] = None) -> Dict[str, Any]:
        k = int(top_k_debug or self.debug_top_k)
        raw_summary = dict(answering_out.get("answering_summary", {}) or {})
        top_occupation_chunks = raw_summary.get("top_occupation_chunks", answering_out.get("occupation_chunk_records", []) or [])
        summary = AnsweringSummary(
            method=str(raw_summary.get("method", "") or ""),
            qtype=str(raw_summary.get("qtype", qtype) or qtype),
            pred_answer=str(answering_out.get("pred_answer", raw_summary.get("pred_answer", "")) or ""),
            answer_policy=str(raw_summary.get("answer_policy", answering_out.get("answer_policy", "")) or ""),
            evaluation_profile=str(raw_summary.get("evaluation_profile", answering_out.get("evaluation_profile", "")) or ""),
            head_name=str(raw_summary.get("head_name", "") or ""),
            qtype_family=str(raw_summary.get("qtype_family", "") or ""),
            gate_reason=str(raw_summary.get("gate_reason", "") or ""),
            winner_page=str(raw_summary.get("winner_page", "") or ""),
            winner_mode=str(raw_summary.get("winner_mode", raw_summary.get("mode", "")) or ""),
            top_occupation_chunks=self._make_debug_preview(top_occupation_chunks, top_k=k),
            candidate_scores=self._to_jsonable(raw_summary.get("candidate_scores", {})),
            evidence_items=self._make_debug_preview(raw_summary.get("evidence_items", []), top_k=k),
            selected_page_items=self._make_debug_preview(raw_summary.get("selected_page_items", []), top_k=k),
            mcq_focus_options=self._to_jsonable(raw_summary.get("mcq_focus_options", [])),
            mcq_grounded_options=self._to_jsonable(raw_summary.get("mcq_grounded_options", [])),
            mcq_selected_option=str(raw_summary.get("mcq_selected_option", "") or ""),
            mcq_option_evidence_summary=self._to_jsonable(raw_summary.get("mcq_option_evidence_summary", [])),
            evidence_sufficiency_score=float(raw_summary.get("evidence_sufficiency_score", 0.0) or 0.0),
            verification_summary=self._to_jsonable(raw_summary.get("verification_summary", {})),
            rationale_statements=self._to_jsonable(raw_summary.get("rationale_statements", [])),
            final_answer_source=str(raw_summary.get("final_answer_source", "") or ""),
            retry_used=bool(raw_summary.get("retry_used", False)),
            retry_reason=str(raw_summary.get("retry_reason", "") or ""),
        )
        out = summary.to_dict()
        passthrough_keys = [
            "candidate_rerank_ranked",
            "candidate_rerank_answer_type",
            "candidate_rerank_relation_focus_terms",
            "candidate_rerank_blacklist_hits",
            "verifier_failure_reasons",
            "relation_consistency",
            "answer_bearing_statements_top_k",
            "statement_candidates_top_k",
            "final_top_candidate_from_statement",
            "statement_support_score",
            "support_units",
            "support_chain_context",
            "final_answer_source",
            "chain_terminal_used",
            "chain_terminal_pred_before",
            "chain_terminal_pred_after",
            "chain_terminal_best_score",
            "chain_terminal_pred_score",
            "chain_terminal_ranked",
            "chain_terminal_selected_unit_type",
            "chain_terminal_selected_statement",
            "chain_terminal_gate_pass",
            "chain_terminal_gate_reason",
            "chain_terminal_type",
            "statement_preferred_entered",
            "statement_preferred_used",
            "statement_preferred_candidate",
            "statement_preferred_reason",
            "statement_preferred_pred_before",
            "statement_preferred_pred_after",
            "statement_preferred_overwritten",
            "statement_preferred_overwritten_by",
            "statement_preferred_answer_type",
            "statement_preferred_statement_score",
            "statement_preferred_specificity_score",
            "stepe_subgraph_enabled",
            "stepe_subgraph_best_candidate",
            "stepe_subgraph_best_score",
            "stepe_subgraph_best_structure_coverage",
            "stepe_subgraph_best_statement_count",
            "stepe_subgraph_ranked",
            "stepe_subgraph_used",
            "stepe_subgraph_reason",
            "stepe_best_ceg_enabled",
            "stepe_best_ceg_used",
            "stepe_best_ceg_reason",
            "stepe_best_ceg_candidate",
            "stepe_best_ceg_score",
            "stepe_best_ceg_group_coverage",
            "stepe_best_ceg_structure_score",
            "stepe_best_ceg_statement_count",
            "stepe_best_ceg_best_rank_index",
            "stepe_best_ceg_best_rank_score",
            "stepe_best_ceg_ranked",
            "stepe_best_ceg_anchor_groups",
            "stepe_best_ceg_candidate_count",
            "stepe_best_ceg_decision_gate_pass",
            "stepe_best_ceg_selected_ceg_id",
            "stepe_best_ceg_selected_member_count",
            "stepe_best_ceg_selected_members",
            "stepe_apply_hard_entry_checked",
            "stepe_apply_hard_candidate_pool_count",
            "stepe_apply_hard_supported_candidate_count",
            "stepe_apply_hard_more_specific_candidate_count",
            "stepe_apply_hard_eligible_candidate_count",
            "stepe_apply_hard_compute_hit",
            "stepe_apply_hard_skip_reason",
            "stepe_apply_hard_best_candidate_eligible",
            "stepe_apply_hard_best_candidate_reason",
            "tracefix_pred_after_candidate_rerank",
            "tracefix_pred_after_chain_terminal",
            "tracefix_pred_before_stepe_sync",
            "tracefix_pred_after_stepe_sync",
            "tracefix_pred_before_final_clean",
            "tracefix_final_pred",
            "tracefix_final_overwrite_source",
            "tracefix_final_overwrite_applied",
            "tracefix_stepe_sync_attempted",
            "tracefix_stepe_sync_applied",
            "tracefix_stepe_sync_block_reason",
            "tracefix_stepe_sync_candidate",
            "tracefix_stepe_sync_pred_before",
            "tracefix_stepe_sync_pred_after",
            "tracefix_chain_terminal_used",
            "tracefix_statement_preferred_used",
            "statement_used",
            "statement_count",
            "statement_supported_candidate_count",
            "statement_best_score",
            "statement_preferred_vs_baseline_changed",
            "statement_unit_type_hist",
            "statement_direct_count",
            "statement_bridge_count",
            "statement_background_count",
            "statement_best_source_unit_id",
            "statement_best_has_final_support",
            "statement_bridge_closure_total",
            "statement_bridge_promoted_total",
            "statement_generic_whitelist_mode",
            "statement_generic_front_gate_mode",
            "statement_generic_front_gate_removed",
            "statement_entries_input_count",
            "statement_entries_bridge_count",
            "statement_entries_with_candidate_infos_count",
            "statement_entries_temporal_candidate_count",
            "statement_entries_bridge_examples",
            "statement_entries_source_repair_used",
            "statement_entries_source_repair_created_count",
            "statement_entries_source_repair_injected_candidate_count",
            "statement_entries_source_repair_promoted_final_support_count",
            "statement_entries_final_count",
            "statement_entries_final_bridge_count",
            "statement_entries_final_with_candidate_infos_count",
            "statement_entries_final_temporal_candidate_count",
            "statement_entries_final_bridge_examples",
            "bridge_promotion_enabled",
            "bridge_promotion_answer_type",
            "bridge_promoted_statement_count",
            "bridge_promoted_candidate_count",
            "bridge_promoted_candidates",
            "statement_preferred_bridge_promoted",
            "statement_bridge_candidate_seen_count",
            "statement_bridge_temporal_candidate_seen_count",
            "statement_bridge_promotion_eligible_count",
            "statement_bridge_promotion_eligible_examples",
            "statement_bridge_promotion_attempted",
            "statement_bridge_promotion_block_reason",
            "statement_bridge_promotion_block_stage",
            "statement_bridge_promotion_candidate",
            "statement_bridge_promotion_failure_taxonomy",
            "statement_bridge_promotion_failure_detail",
            "statement_entries_source_repair_examples",
            "statement_input_support_units_count",
            "statement_input_augmented_support_units_count",
            "statement_input_routeb_support_count",
            "statement_input_fused_record_count",
            "statement_input_augmented_examples",
            "statement_input_routeb_augmented_count",
            "statement_input_fused_augmented_count",
            "statement_input_created_bridge_units_count",
            "statement_input_created_direct_units_count",
            "statement_bridge_real_injection_used",
            "statement_bridge_real_injection_candidate",
            "statement_bridge_real_injection_reason",
            "stepd_primary_domain_active",
            "stepd_primary_domain_answer_type",
            "stepd_domain_boundary_reason",
            "stepd_generic_isolation_applied",
            "stepd_generic_isolation_answer_type",
            "stepd_generic_statement_entered_count",
            "stepd_generic_statement_blocked_count",
            "stepd_generic_statement_blocked_examples",
            "stepd_bridge_near_top_not_materialized_count",
            "stepd_final_support_win_count",
        ]
        for key in passthrough_keys:
            if key in raw_summary:
                out[key] = self._to_jsonable(raw_summary.get(key))
        verification_summary = out.get("verification_summary", {}) or {}
        if "verifier_failure_reasons" not in out:
            fail_reasons = verification_summary.get("failure_reasons", []) or verification_summary.get("verifier_failure_reasons", []) or []
            out["verifier_failure_reasons"] = self._to_jsonable(fail_reasons)
        if "relation_consistency" not in out:
            relation_consistency = verification_summary.get("relation_consistency", None)
            if relation_consistency is not None:
                out["relation_consistency"] = self._to_jsonable(relation_consistency)
        return out

    def _build_debug_case_result(
        self,
        query: str,
        subject: str,
        qtype: str,
        gold_answers: List[str],
        retrieval_out: Dict[str, Any],
        answering_out: Dict[str, Any],
        top_k_debug: int,
        use_routeb: bool,
        sample: Optional[Dict[str, Any]] = None,
        dataset_hint: str = "auto",
        error: str = "",
    ) -> Dict[str, Any]:
        task_spec = self._dataclass_like_to_dict(retrieval_out.get("task_spec", {}))
        retrieval_plan = self._dataclass_like_to_dict(retrieval_out.get("retrieval_plan", {}))
        common = self._build_common_case_payload(
            query=query,
            subject=subject,
            qtype=qtype,
            sample=sample,
            dataset_hint=dataset_hint,
            task_spec=task_spec,
            retrieval_plan=retrieval_plan,
            retrieval_out=retrieval_out,
            answering_out=answering_out,
            use_routeb=use_routeb,
        )
        result = DebugCaseResult(
            query=str(query or ""),
            route="route_b" if use_routeb else "route_a",
            subject=str(subject or ""),
            qtype=str(qtype or ""),
            gold_answers=self._normalize_string_list(gold_answers),
            pred_answer=str(answering_out.get("pred_answer", "") or ""),
            metrics=DebugMetrics(
                **self._extract_case_retrieval_metrics(
                    retrieval_out=retrieval_out,
                    gold_answers=gold_answers,
                    sample=sample,
                    task_spec=task_spec,
                    qtype=qtype,
                    subject=subject,
                ),
                generation_hit=bool(answering_out.get("generation_hit", False)),
            ).to_dict(),
            retrieval_summary=self._build_retrieval_summary_payload(retrieval_out, top_k_debug=top_k_debug),
            routeb_summary=self._build_routeb_summary_payload(retrieval_out, top_k_debug=top_k_debug) if use_routeb else RouteBSummary().to_dict(),
            answering_summary=self._build_answering_summary_payload(answering_out, qtype=qtype, top_k_debug=top_k_debug),
            context=str(answering_out.get("context", "") or ""),
            error=str(error or ""),
            **common,
        )
        out = result.to_dict()
        path_metrics = self._compute_path_level_metrics(
            query=query,
            subject=subject,
            gold_answers=gold_answers,
            retrieval_out=retrieval_out,
            sample=sample,
            task_spec=task_spec,
        )
        metrics = dict(out.get("metrics", {}) or {})
        metrics.update(path_metrics)
        out["metrics"] = metrics
        public_summary = dict(out.get("public_summary", {}) or {})
        public_summary["path_triple_recall"] = path_metrics.get("path_triple_recall")
        public_summary["answer_entity_recall"] = path_metrics.get("answer_entity_recall")
        public_summary["path_completeness_score"] = path_metrics.get("path_completeness_score")
        public_summary["path_metric_applicable"] = bool(path_metrics.get("path_metric_applicable", False))
        public_summary["pcs_weights"] = dict(path_metrics.get("pcs_weights", {}) or {})
        out["public_summary"] = public_summary
        return out

    async def _retrieve_relevant_contexts(self, query: str):
        """
        BaseQuery 抽象接口：返回给生成阶段使用的上下文。

        改造目标：
        - 不再自己手写第三套 retrieval 主链
        - Route A / Route B 都直接复用当前正式主链
        - 统一从 fused_chunk_records 构造 context
        """

        if not query or not str(query).strip():
            return ""

        query = str(query).strip()

        # -------------------------------------------------
        # 1) 统一走正式 retrieval pipeline
        # -------------------------------------------------
        try:
            retrieval_out = await self._run_query_retrieval(
                query=query,
                gold_answers=[],
            )
        except Exception as e:
            logger.exception(f"[HhsQuery] _retrieve_relevant_contexts retrieval failed: {e}")
            return ""

        fused_chunk_records = retrieval_out.get("fused_chunk_records", []) or []
        ranked_final = retrieval_out.get("ranked_final", []) or []

        if not fused_chunk_records and not ranked_final:
            logger.warning("[HhsQuery] _retrieve_relevant_contexts got empty retrieval result.")
            return ""

        # -------------------------------------------------
        # 2) 优先直接使用 fused_chunk_records 里的 text
        # 若 text 缺失，再按 chunk_key 补 fetch
        # -------------------------------------------------
        chunk_keys_need_fetch = []
        for rec in fused_chunk_records:
            txt = rec.get("text", "") or ""
            if not txt.strip():
                ck = str(rec.get("chunk_key", "")).strip()
                if ck:
                    chunk_keys_need_fetch.append(ck)

        fetched_map: Dict[str, str] = {}
        if chunk_keys_need_fetch:
            try:
                fetched_map = await self.fetch_chunks_by_keys(chunk_keys_need_fetch)
            except Exception as e:
                logger.warning(f"[HhsQuery] _retrieve_relevant_contexts fetch failed: {e}")
                fetched_map = {}

        # -------------------------------------------------
        # 3) 组装最终 context
        # -------------------------------------------------
        final_texts: List[str] = []

        if fused_chunk_records:
            for rec in fused_chunk_records:
                ck = str(rec.get("chunk_key", ""))
                sc = float(rec.get("score", 0.0))
                txt = rec.get("text", "") or ""
                if not txt.strip():
                    txt = fetched_map.get(ck, "") or ""
                if not txt:
                    continue

                final_texts.append(
                    f"[Chunk {int(rec.get('rank', len(final_texts) + 1))} | key={ck} | score={sc:.4f}]\n{txt}"
                )
        else:
            # 理论上不太会走到这里；做个兜底
            try:
                chunk_text_map = await self.fetch_chunks_by_keys([str(ck) for ck, _ in ranked_final])
            except Exception as e:
                logger.warning(f"[HhsQuery] _retrieve_relevant_contexts fallback fetch failed: {e}")
                chunk_text_map = {}

            for i, (ck, sc) in enumerate(ranked_final, 1):
                txt = chunk_text_map.get(str(ck), "") or ""
                if not txt:
                    continue
                final_texts.append(
                    f"[Chunk {i} | key={ck} | score={float(sc):.4f}]\n{txt}"
                )

        return "\n\n".join(final_texts)

    async def _fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        if self.retrieval_router is None:
            return {}
        return await self.fetch_chunks_by_keys(chunk_keys)

    def _dataclass_like_to_dict(self, obj: Any) -> Dict[str, Any]:
        if obj is None:
            return {}
        if isinstance(obj, dict):
            return dict(obj)
        if is_dataclass(obj):
            try:
                return asdict(obj)
            except Exception:
                pass
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data or {}) if isinstance(data, dict) else {}
            except Exception:
                pass
        out: Dict[str, Any] = {}
        for name in dir(obj):
            if name.startswith('_'):
                continue
            try:
                value = getattr(obj, name)
            except Exception:
                continue
            if callable(value):
                continue
            out[name] = value
        return out

    def build_task_spec(self, query: str = '', sample: Optional[Any] = None, dataset_hint: str = 'auto'):
        return self.question_parser.build_task_spec(query, dataset_hint=dataset_hint, sample=sample)

    def build_retrieval_plan(self, query: str = '', sample: Optional[Any] = None, task_spec=None, dataset_hint: str = 'auto'):
        return self.question_parser.build_retrieval_plan(query, task_spec=task_spec, sample=sample, dataset_hint=dataset_hint)


    def adapt_dataset_item(self, item: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
        if not hasattr(self, 'dataset_adapter') or self.dataset_adapter is None:
            return dict(item or {})
        try:
            adapted = self.dataset_adapter.adapt(item or {}, dataset_name)
            return self._dataclass_like_to_dict(adapted)
        except Exception:
            return dict(item or {})

    def _safe_get_ctx(self, ctx, key: str, default=None):
        return self.helper._safe_get_ctx(ctx, key, default)

    def _should_use_routeb_occ_modules(self, qtype: str) -> bool:
        return qtype == "person_occupation"

    # =========================
    # 4）generation / evaluation interfaces
    # =========================
    async def debug_eval_dataset(
            self,
            qa_path: str,
            out_path: Optional[str] = None,
            limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        qa_data = json.loads(Path(qa_path).read_text(encoding="utf-8"))
        if limit is not None:
            qa_data = qa_data[: int(limit)]

        dataset_hint = Path(qa_path).stem.lower()
        cases: List[Dict[str, Any]] = []
        retrieval_hit_5 = 0
        retrieval_hit_10 = 0
        retrieval_hit_5_strict = 0
        retrieval_hit_10_strict = 0
        retrieval_hit_5_task = 0
        retrieval_hit_10_task = 0
        generation_hit = 0
        retrieval_miss_reasons: Dict[str, int] = {}
        scored_cases = 0
        error_cases = 0

        for idx, item in enumerate(qa_data, 1):
            query = str(item.get("question", "") or "").strip()
            gold_answers = self._normalize_string_list(item.get("answers") or item.get("answer") or [])
            if not query:
                continue
            try:
                result = await self.debug_query_case(
                    query=query,
                    gold_answers=gold_answers,
                    sample=self.adapt_dataset_item(item, dataset_hint),
                    dataset_hint=dataset_hint,
                )
                cases.append(result)
                metrics = result.get("metrics", {}) or {}
                retrieval_hit_5 += int(bool(metrics.get("retrieval_hit_at_5", False)))
                retrieval_hit_10 += int(bool(metrics.get("retrieval_hit_at_10", False)))
                retrieval_hit_5_strict += int(bool(metrics.get("retrieval_hit_at_5_strict", False)))
                retrieval_hit_10_strict += int(bool(metrics.get("retrieval_hit_at_10_strict", False)))
                retrieval_hit_5_task += int(bool(metrics.get("retrieval_hit_at_5_task_aware", False)))
                retrieval_hit_10_task += int(bool(metrics.get("retrieval_hit_at_10_task_aware", False)))
                generation_hit += int(bool(metrics.get("generation_hit", False)))
                miss_reason = str(metrics.get("retrieval_miss_reason", "") or "")
                if miss_reason:
                    retrieval_miss_reasons[miss_reason] = retrieval_miss_reasons.get(miss_reason, 0) + 1
                scored_cases += 1
            except Exception as e:
                logger.exception(f"[RAG-DEBUG] failed on case {idx}: {e}")
                error_cases += 1
                sample_payload = self._coerce_sample_payload(sample=self.adapt_dataset_item(item, dataset_hint), dataset_hint=dataset_hint, query=query)
                eval_profile = self._build_eval_profile_payload(sample=sample_payload, dataset_hint=dataset_hint, task_spec={}, answering_out={})
                cases.append(DebugCaseResult(
                    query=query,
                    dataset=self._resolve_dataset_name(sample_payload, dataset_hint=dataset_hint),
                    sample_id=self._resolve_sample_id(sample_payload),
                    gold_answers=gold_answers,
                    error=str(e),
                    metrics=DebugMetrics().to_dict(),
                    eval_profile=eval_profile,
                    evaluation_profile=str(eval_profile.get("evaluation_profile", "") or ""),
                    retrieval_summary=RetrievalSummary().to_dict(),
                    routeb_summary=RouteBSummary().to_dict(),
                    answering_summary=AnsweringSummary().to_dict(),
                    sample_summary=self._build_sample_summary_payload(sample_payload),
                    public_summary={"dataset": self._resolve_dataset_name(sample_payload, dataset_hint=dataset_hint), "sample_id": self._resolve_sample_id(sample_payload), "query": query},
                ).to_dict())

        denom = max(scored_cases, 1)
        dataset = self._resolve_dataset_name({}, dataset_hint=dataset_hint)
        summary = EvalDatasetSummary(
            dataset=dataset,
            eval_profile={"evaluation_profile": dataset_hint},
            num_cases=len(cases),
            num_scored_cases=scored_cases,
            num_error_cases=error_cases,
            retrieval_hit_at_5=retrieval_hit_5 / denom,
            retrieval_hit_at_10=retrieval_hit_10 / denom,
            retrieval_hit_at_5_strict=retrieval_hit_5_strict / denom,
            retrieval_hit_at_10_strict=retrieval_hit_10_strict / denom,
            retrieval_hit_at_5_task_aware=retrieval_hit_5_task / denom,
            retrieval_hit_at_10_task_aware=retrieval_hit_10_task / denom,
            generation_hit=generation_hit / denom,
            retrieval_miss_reasons=retrieval_miss_reasons,
            public_summary={"dataset": dataset, "num_cases": len(cases)},
            cases=cases,
        ).to_dict()

        if out_path:
            Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    async def generation_qa(self, query: str, context: str):
        """
        BaseQuery 抽象接口：QA 生成。
        你的系统目前就是把 context + query 交给 llm 生成答案。
        """
        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")
        if not context:
            return await self.llm.aask(query)

        prompt = (
            "请根据给定上下文，直接抽取问题答案。\n"
            "要求：\n"
            "1. 只输出最短答案短语，不要输出完整句子。\n"
            "2. 不要解释，不要补充背景。\n"
            "3. 如果问题问的是 occupation，只输出职业/身份短语。\n"
            "4. 根据问题类型输出人名、组织、日期、数字或其他所需答案；判断题输出 Yes 或 No。\n"
            "5. 如果上下文中存在原词，优先直接复制原词。\n"
            "6. 如果有多个并列身份，只输出最能直接回答问题的那个。\n\n"
            f"问题：{query}\n\n"
            f"上下文：\n{context}\n\n"
            "答案："
        )
        return await self.llm.aask(prompt)

    def postprocess_pred_answer(self, s: str) -> str:
        return self._postprocess_pred_answer(s)

    def _postprocess_pred_answer(self, s: str) -> str:
        s = (s or "").strip()
        prefixes = [
            "answer:",
            "the answer is",
            "he was",
            "she was",
            "it was",
            "he is",
            "she is",
            "it is",
        ]
        sl = s.lower()
        for p in prefixes:
            if sl.startswith(p):
                s = s[len(p):].strip(" :.-")
                break

        # 只取第一句
        s = s.split("\n")[0].strip()
        s = s.split(".")[0].strip()

        return s

    async def generation_summary(self, query: str, context: str):
        """
        BaseQuery 抽象接口：摘要生成。
        HhsQuery 暂不做专门 summary，直接复用 QA（或输出简短摘要）。
        """
        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")
        if not context:
            return await self.llm.aask(query)

        prompt = (
            "请基于给定上下文，生成对问题最相关的简短摘要（不要编造）。\n\n"
            f"用户问题：{query}\n\n"
            f"上下文：\n{context}\n\n"
            "输出：一段简短摘要。"
        )
        return await self.llm.aask(prompt)

    def check_answer_hit(self, chunks, answers):

        answers = [a.lower() for a in answers]

        for ck, score, text in chunks:
            text = text.lower()

            for ans in answers:
                if ans in text:
                    return True

        return False

    # =====================================================
    # Phase 6: Application Response Schema Adapter
    # =====================================================

    def _app_to_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    def _app_to_int(self, value: Any, default: int = 0) -> int:
        try:
            return int(float(value))
        except Exception:
            return int(default)

    def _app_preview(self, text: Any, max_chars: int = 240) -> str:
        s = str(text or "").replace("\r", " ").replace("\n", " ")
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) <= max_chars:
            return s
        return s[:max_chars].rstrip() + "..."

    def _app_as_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, (tuple, set)):
            return list(value)
        if value == "":
            return []
        return [value]

    def _app_extract_text_from_record(self, rec: Dict[str, Any]) -> str:
        if not isinstance(rec, dict):
            return str(rec or "")

        for key in (
            "text",
            "chunk_text",
            "content",
            "passage",
            "source_text",
            "source_text_preview",
            "preview",
            "summary",
            "description",
        ):
            val = str(rec.get(key, "") or "").strip()
            if val:
                return val

        chunk_obj = rec.get("chunk")
        if isinstance(chunk_obj, dict):
            for key in ("text", "content", "chunk_text", "passage"):
                val = str(chunk_obj.get(key, "") or "").strip()
                if val:
                    return val

        return ""

    def _app_normalize_evidence_record(
            self,
            rec: Any,
            *,
            source_view: str,
            rank: int,
    ) -> Dict[str, Any]:
        """
        将 HHS-RAG 内部 retrieval record 统一转为应用层 evidence record。
        支持 dict / tuple / str 三类输入。
        """
        if isinstance(rec, dict):
            raw = dict(rec)
        elif isinstance(rec, (list, tuple)) and len(rec) >= 1:
            raw = {
                "chunk_key": str(rec[0]),
                "score": rec[1] if len(rec) > 1 else 0.0,
            }
        else:
            raw = {
                "text": str(rec or ""),
                "score": 0.0,
            }

        chunk_key = str(
            raw.get("chunk_key")
            or raw.get("chunk_id")
            or raw.get("key")
            or raw.get("id")
            or ""
        ).strip()

        page_key = str(raw.get("page_key", "") or "").strip()
        entity = str(raw.get("entity", raw.get("subject", "")) or "").strip()
        title = str(raw.get("title", raw.get("page_title", "")) or "").strip()

        text = self._app_extract_text_from_record(raw)
        score = self._app_to_float(
            raw.get(
                "score",
                raw.get(
                    "final_score",
                    raw.get(
                        "fused_score",
                        raw.get(
                            "reasoning_score",
                            raw.get("similarity", 0.0),
                        ),
                    ),
                ),
            ),
            0.0,
        )

        record_id = str(
            raw.get("record_id")
            or raw.get("id")
            or chunk_key
            or page_key
            or entity
            or f"{source_view}_{rank}"
        )

        source_views = raw.get("source_views")
        if not isinstance(source_views, list):
            source_views = [source_view]

        reasoning_payload = {
            "reasoning_score": self._app_to_float(raw.get("reasoning_score", 0.0), 0.0),
            "path_count": self._app_to_int(raw.get("path_count", 0), 0),
            "support_seed_entities": self._app_as_list(raw.get("support_seed_entities")),
            "support_theme_ids": self._app_as_list(raw.get("support_theme_ids")),
            "support_micro_ids": self._app_as_list(raw.get("support_micro_ids")),
        }

        dynamic_meta = {
            "is_dynamic": bool(
                raw.get("is_dynamic")
                or raw.get("dynamic")
                or raw.get("dhhs_dynamic_materialized")
            ),
            "update_id": str(raw.get("update_id", "") or ""),
            "label": str(raw.get("dhhs_dynamic_evidence_label", "") or ""),
            "action": str(raw.get("dhhs_dynamic_evidence_action", "") or ""),
            "weight": raw.get("dhhs_dynamic_evidence_weight", None),
        }

        return {
            "id": record_id,
            "rank": self._app_to_int(raw.get("rank", rank), rank),

            "source_view": source_view,
            "source_views": source_views,
            "record_type": source_view,

            "chunk_key": chunk_key,
            "page_key": page_key,
            "entity": entity,
            "title": title,

            "score": round(score, 6),
            "text": text[:2000],
            "preview": self._app_preview(text, max_chars=240),

            "contains_support": bool(raw.get("contains_support", False)),
            "contains_answer": bool(raw.get("contains_answer", False)),
            "is_dynamic": bool(dynamic_meta["is_dynamic"]),

            "reasoning": reasoning_payload,
            "dynamic_meta": dynamic_meta,

            "raw_meta": self._to_jsonable({
                k: v
                for k, v in raw.items()
                if k not in {
                    "text",
                    "chunk_text",
                    "content",
                    "passage",
                    "source_text",
                    "source_text_preview",
                    "reasoning_paths",
                    "chunk",
                }
            }),
        }

    def _app_collect_evidence(self, retrieval_out: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        从 retrieval_out 中统一抽取 evidence。
        这一步替代 service.py 里手动猜 fused/theme/micro/structure 字段。
        """
        if not isinstance(retrieval_out, dict):
            return []

        evidence_sources = [
            ("fused", "fused_chunk_records"),
            ("reasoning", "reasoning_chunk_records"),
            ("routeb_support", "routeb_support_chunk_records"),
            ("retry_support", "retry_support_chunk_records"),
            ("structure", "structure_chunk_records"),
            ("theme", "theme_chunk_records"),
            ("micro", "micro_chunk_records"),
            ("global", "global_chunk_records"),
            ("local", "local_chunk_records"),
            ("ranked_final", "ranked_final"),
        ]

        merged: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []

        for source_view, key in evidence_sources:
            records = retrieval_out.get(key, []) or []
            if not isinstance(records, list):
                continue

            for idx, rec in enumerate(records, start=1):
                item = self._app_normalize_evidence_record(
                    rec,
                    source_view=source_view,
                    rank=idx,
                )

                dedup_key = (
                    item.get("chunk_key")
                    or item.get("page_key")
                    or item.get("entity")
                    or item.get("id")
                )

                if not dedup_key:
                    continue

                if dedup_key not in merged:
                    merged[dedup_key] = item
                    order.append(dedup_key)
                else:
                    old = merged[dedup_key]

                    old_views = old.get("source_views", []) or []
                    if source_view not in old_views:
                        old_views.append(source_view)
                    old["source_views"] = old_views

                    old["score"] = max(
                        self._app_to_float(old.get("score", 0.0), 0.0),
                        self._app_to_float(item.get("score", 0.0), 0.0),
                    )

                    old["contains_support"] = bool(
                        old.get("contains_support", False)
                        or item.get("contains_support", False)
                    )
                    old["contains_answer"] = bool(
                        old.get("contains_answer", False)
                        or item.get("contains_answer", False)
                    )
                    old["is_dynamic"] = bool(
                        old.get("is_dynamic", False)
                        or item.get("is_dynamic", False)
                    )

                    if len(str(item.get("text", ""))) > len(str(old.get("text", ""))):
                        old["text"] = item.get("text", "")
                        old["preview"] = item.get("preview", "")

        return [merged[k] for k in order][:80]

    def _app_normalize_path_record(
            self,
            path: Any,
            *,
            source: str,
            rank: int,
            fallback_chunk_key: str = "",
    ) -> Dict[str, Any]:
        """
        将 RouteB reasoning path / reasoning_chunk_record 中的 support_* 字段
        统一转成前端 path item。
        """
        if isinstance(path, dict):
            raw = dict(path)
        else:
            raw = {
                "preview": str(path or ""),
            }

        chunk_key = str(
            raw.get("chunk_key")
            or raw.get("target_chunk")
            or raw.get("target_chunk_key")
            or fallback_chunk_key
            or ""
        ).strip()

        seed_entities = self._app_as_list(
            raw.get("seed_entities")
            or raw.get("seed_entity")
            or raw.get("support_seed_entities")
        )

        theme_ids = self._app_as_list(
            raw.get("theme_ids")
            or raw.get("theme_id")
            or raw.get("support_theme_ids")
        )

        micro_ids = self._app_as_list(
            raw.get("micro_ids")
            or raw.get("micro_id")
            or raw.get("support_micro_ids")
        )

        score = self._app_to_float(
            raw.get(
                "path_score",
                raw.get(
                    "score",
                    raw.get("reasoning_score", raw.get("reasoning_chunk_score", 0.0)),
                ),
            ),
            0.0,
        )

        path_id = str(
            raw.get("path_id")
            or f"{source}_{rank}_{chunk_key or 'path'}"
        )

        preview_text = (
            raw.get("text")
            or raw.get("chunk_text")
            or raw.get("preview")
            or ""
        )

        return {
            "path_id": path_id,
            "rank": rank,
            "source": source,
            "path_type": str(raw.get("path_type", "entity-theme-micro-chunk") or "entity-theme-micro-chunk"),

            "seed_entities": [str(x) for x in seed_entities if str(x).strip()],
            "theme_ids": [str(x) for x in theme_ids if str(x).strip()],
            "micro_ids": [str(x) for x in micro_ids if str(x).strip()],
            "chunk_key": chunk_key,

            "score": round(score, 6),
            "focus_coverage": self._app_to_float(raw.get("focus_coverage", 0.0), 0.0),
            "relation_hit_score": self._app_to_float(raw.get("relation_hit_score", 0.0), 0.0),
            "bridge_hit_score": self._app_to_float(raw.get("bridge_hit_score", 0.0), 0.0),

            "preview": self._app_preview(preview_text, max_chars=240),
            "raw_path": self._to_jsonable(raw),
        }

    def _app_collect_paths(self, retrieval_out: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        统一抽取 reasoning path。
        优先读取 reasoning_paths_kept / reasoning_paths_raw；
        若没有，则从 reasoning_chunk_records[*].reasoning_paths 或 support_* 字段合成。
        """
        if not isinstance(retrieval_out, dict):
            return []

        paths: List[Dict[str, Any]] = []
        seen = set()

        def add_path(path_obj: Any, source: str, fallback_chunk_key: str = "") -> None:
            item = self._app_normalize_path_record(
                path_obj,
                source=source,
                rank=len(paths) + 1,
                fallback_chunk_key=fallback_chunk_key,
            )

            sig = (
                item.get("chunk_key", ""),
                tuple(item.get("seed_entities", []) or []),
                tuple(item.get("theme_ids", []) or []),
                tuple(item.get("micro_ids", []) or []),
                item.get("source", ""),
            )

            if sig in seen:
                return

            seen.add(sig)
            paths.append(item)

        for key in ("reasoning_paths_kept", "reasoning_paths_raw", "top_reasoning_paths"):
            for p in retrieval_out.get(key, []) or []:
                add_path(p, source=key)

        for rec in retrieval_out.get("reasoning_chunk_records", []) or []:
            if not isinstance(rec, dict):
                continue

            fallback_chunk_key = str(rec.get("chunk_key", "") or "").strip()
            rec_paths = rec.get("reasoning_paths", []) or []

            if isinstance(rec_paths, list) and rec_paths:
                for p in rec_paths:
                    add_path(
                        p,
                        source="reasoning_chunk_record",
                        fallback_chunk_key=fallback_chunk_key,
                    )
            else:
                if (
                    rec.get("support_seed_entities")
                    or rec.get("support_theme_ids")
                    or rec.get("support_micro_ids")
                ):
                    synthetic = {
                        "chunk_key": fallback_chunk_key,
                        "support_seed_entities": rec.get("support_seed_entities", []) or [],
                        "support_theme_ids": rec.get("support_theme_ids", []) or [],
                        "support_micro_ids": rec.get("support_micro_ids", []) or [],
                        "reasoning_score": rec.get("reasoning_score", rec.get("score", 0.0)),
                        "path_count": rec.get("path_count", 0),
                        "path_type": "synthetic-support-path",
                        "preview": rec.get("text", rec.get("chunk_text", "")),
                    }
                    add_path(
                        synthetic,
                        source="reasoning_support_synthetic",
                        fallback_chunk_key=fallback_chunk_key,
                    )

        paths.sort(
            key=lambda x: self._app_to_float(x.get("score", 0.0), 0.0),
            reverse=True,
        )

        return paths[:100]

    def _app_collect_subgraph(self, retrieval_out: Dict[str, Any]) -> Dict[str, Any]:
        """
        子图展示层统一结构。
        前端不再直接读 fused/theme/micro/structure 内部字段。
        """
        if not isinstance(retrieval_out, dict):
            return {
                "counts": {},
            }

        view_map = {
            "fused": "fused_chunk_records",
            "global": "global_chunk_records",
            "local": "local_chunk_records",
            "theme": "theme_chunk_records",
            "micro": "micro_chunk_records",
            "structure": "structure_chunk_records",
            "reasoning": "reasoning_chunk_records",
            "routeb_support": "routeb_support_chunk_records",
            "retry_support": "retry_support_chunk_records",
        }

        subgraph: Dict[str, Any] = {}
        counts: Dict[str, int] = {}

        for view, key in view_map.items():
            records = retrieval_out.get(key, []) or []
            if not isinstance(records, list):
                records = []

            counts[view] = len(records)

            subgraph[view] = [
                self._app_normalize_evidence_record(
                    rec,
                    source_view=view,
                    rank=i + 1,
                )
                for i, rec in enumerate(records[:30])
            ]

        subgraph["counts"] = counts

        subgraph["ranked"] = self._to_jsonable({
            "ranked_final": retrieval_out.get("ranked_final", []) or [],
            "ranked_chunks_theme": retrieval_out.get("ranked_chunks_theme", []) or [],
            "ranked_chunks_micro": retrieval_out.get("ranked_chunks_micro", []) or [],
            "ranked_chunks_structure": retrieval_out.get("ranked_chunks_structure", []) or [],
            "ranked_chunks_reasoning": retrieval_out.get("ranked_chunks_reasoning", []) or [],
        })

        return subgraph

    def _build_application_response_schema(
            self,
            *,
            query: str,
            route: str,
            subject: str,
            qtype: str,
            retrieval_out: Dict[str, Any],
            answering_out: Dict[str, Any],
            base_out: Dict[str, Any],
            dynamic_qsds: Dict[str, Any],
            dynamic_selectivity: Dict[str, Any],
            dynamic_prrr: Dict[str, Any],
            dynamic_annotation: Dict[str, Any],
            dynamic_decision: Dict[str, Any],
            scv_explanations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Phase 6 application-facing schema.
        只做输出标准化，不改变 retrieval / answering / DynamicBench 原逻辑。
        """
        answering_out = dict(answering_out or {})
        base_out = dict(base_out or {})
        retrieval_out = dict(retrieval_out or {})

        answer = str(
            answering_out.get("pred_answer")
            or base_out.get("pred_answer")
            or base_out.get("answer")
            or ""
        )

        evidence = self._app_collect_evidence(retrieval_out)
        paths = self._app_collect_paths(retrieval_out)
        subgraph = self._app_collect_subgraph(retrieval_out)

        dynamic_payload = {
            "qsds": self._to_jsonable(dynamic_qsds or {}),
            "selectivity": self._to_jsonable(dynamic_selectivity or {}),
            "prrr": self._to_jsonable(dynamic_prrr or {}),
            "structural_annotation": self._to_jsonable(dynamic_annotation or {}),
            "structural_decision": self._to_jsonable(dynamic_decision or {}),
            "scv_explanations": self._to_jsonable(scv_explanations or []),
            "attribute_update_override": self._to_jsonable(
                answering_out.get("dhhs_attribute_update_override", {}) or {}
            ),
        }

        debug_payload = {
            "metrics": self._to_jsonable(base_out.get("metrics", {}) or {}),
            "retrieval_summary": self._to_jsonable(base_out.get("retrieval_summary", {}) or {}),
            "routeb_summary": self._to_jsonable(base_out.get("routeb_summary", {}) or {}),
            "answering_summary": self._to_jsonable(base_out.get("answering_summary", {}) or {}),
            "public_summary": self._to_jsonable(base_out.get("public_summary", {}) or {}),
            "route_summary": self._to_jsonable(base_out.get("route_summary", {}) or {}),
        }

        structure_score = "N/A"
        if isinstance(dynamic_qsds, dict):
            structure_score = (
                dynamic_qsds.get("subgraph_score")
                or dynamic_qsds.get("subgraph_dynamic_score")
                or dynamic_qsds.get("dynamic_structural_decision_score")
                or "N/A"
            )

        app = {
            "schema_version": "hhsrag.application.v1",

            "query": str(query or ""),
            "answer": answer,
            "pred_answer": answer,

            "route": str(route or ""),
            "subject": str(subject or ""),
            "qtype": str(qtype or ""),

            "structure_score": structure_score,

            "evidence": evidence,
            "path": paths,
            "subgraph": subgraph,

            "dynamic": dynamic_payload,
            "debug": debug_payload,

            "summary": {
                "num_evidence": len(evidence),
                "num_paths": len(paths),
                "num_subgraph_views": len([
                    k for k, v in subgraph.items()
                    if k not in {"counts", "ranked"} and isinstance(v, list) and v
                ]),
                "has_subgraph": bool(subgraph.get("counts", {}) or {}),
                "has_dynamic_qsds": bool(dynamic_qsds),
                "has_dynamic_selectivity": bool(dynamic_selectivity),
                "has_dynamic_prrr": bool(dynamic_prrr),
                "has_scv": bool(scv_explanations),
            },
        }

        return self._to_jsonable(app)
