from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Mapping, Optional, Type, TypeVar

T = TypeVar("T", bound="_DictLikeMixin")


class _DictLikeMixin:
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls: Type[T], data: Optional[Mapping[str, Any]]) -> T:
        payload = dict(data or {})
        allowed = {f.name for f in fields(cls)}
        clean = {k: payload[k] for k in payload.keys() if k in allowed}
        return cls(**clean)

    @classmethod
    def from_object(cls: Type[T], obj: Any) -> T:
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            return cls.from_mapping(obj)
        if is_dataclass(obj):
            return cls.from_mapping(asdict(obj))
        if hasattr(obj, 'to_dict') and callable(getattr(obj, 'to_dict')):
            try:
                return cls.from_mapping(obj.to_dict())
            except Exception:
                pass
        payload: Dict[str, Any] = {}
        for f in fields(cls):
            if hasattr(obj, f.name):
                payload[f.name] = getattr(obj, f.name)
        return cls.from_mapping(payload)


@dataclass
class UnifiedSample(_DictLikeMixin):
    sample_id: str = ''
    dataset: str = ''
    question: str = ''
    answers: List[str] = field(default_factory=list)
    options: List[str] = field(default_factory=list)
    correct_option: Optional[str] = None
    context: List[Dict[str, Any]] = field(default_factory=list)
    supporting_facts: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec(_DictLikeMixin):
    dataset_hint: str = 'auto'
    task_family: str = 'factoid'
    answer_mode: str = 'short_span'
    subject_type: str = 'unknown'
    relation_type: str = 'unknown'
    hop_requirement: str = 'single'
    has_options: bool = False
    requires_supporting_facts: bool = False
    allow_abstain: bool = False
    decomposition_hint: str = ''
    decomposition_subjects: List[str] = field(default_factory=list)
    bridge_entities: List[str] = field(default_factory=list)
    comparison_pair: List[str] = field(default_factory=list)
    temporal_markers: List[str] = field(default_factory=list)


@dataclass
class RetrievalPlan(_DictLikeMixin):
    use_route_a: bool = True
    use_route_b: bool = False
    use_reasoning: bool = False
    use_long_context_mode: bool = False
    use_option_focused_retrieval: bool = False
    final_context_budget: int = 12
    prefer_supporting_fact_style: bool = False
    prefer_multi_document_aggregation: bool = False
    routea_weight: float = 0.5
    routeb_weight: float = 0.5
    reasoning_intensity: float = 0.0
    evidence_intensity: float = 0.5
    profile_name: str = ''
    decomposition_driven: bool = False
    decomposition_mode: str = ''
    subquery_budget: int = 1
    controller_mode: str = ''
    max_decompose_depth: int = 1
    confidence_stop_threshold: float = 0.75
    entity_fallback_threshold: float = 0.30
    allow_prune: bool = True
    stepping_stone_enabled: bool = False
    stepping_stone_top_k: int = 4
    stepping_stone_max_queries: int = 2
    stepping_stone_trigger_threshold: float = 0.58
    evidence_sufficiency_threshold: float = 0.52
    controller_retry_budget: int = 1
    verification_retry_budget: int = 1
    retrieval_retry_budget: int = 1
    query_rewrite_on_failure: bool = True
    retrieval_multi_view_enable: bool = True
    retrieval_relation_seeding_enable: bool = True


@dataclass
class AnswerCandidate(_DictLikeMixin):
    text: str = ''
    canon: str = ''
    score: float = 0.0
    confidence: float = 0.0
    source: str = ''
    source_type: str = ''
    page_key: str = ''
    chunk_key: str = ''
    support_count: int = 0


@dataclass
class EvidenceItem(_DictLikeMixin):
    canon: str = ''
    raw: str = ''
    source: str = ''
    source_type: str = ''
    page_conf: float = 0.0
    chunk_score: float = 0.0
    record_score: float = 0.0
    rank: int = 999999
    vote_score: float = 0.0
    final_score: float = 0.0
    gate_label: str = ''
    page_key: str = ''
    chunk_key: str = ''
    text: str = ''
    identity_label: str = ''
    identity_score: float = 0.0
    relation_match: float = 0.0
    reasoning_support: float = 0.0
    is_coord_member: bool = False


@dataclass
class DebugMetrics(_DictLikeMixin):
    retrieval_hit_at_5: bool = False
    retrieval_hit_at_10: bool = False
    retrieval_hit_at_5_strict: bool = False
    retrieval_hit_at_10_strict: bool = False
    retrieval_hit_at_5_task_aware: bool = False
    retrieval_hit_at_10_task_aware: bool = False
    retrieval_miss_reason: str = ''
    generation_hit: bool = False


@dataclass
class DebugPreviewItem(_DictLikeMixin):
    rank: int = 0
    key: str = ''
    entity: str = ''
    chunk_key: str = ''
    page_key: str = ''
    score: float = 0.0
    text: str = ''
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalSummary(_DictLikeMixin):
    top_entities: List[Dict[str, Any]] = field(default_factory=list)
    top_global_chunks: List[Dict[str, Any]] = field(default_factory=list)
    top_local_chunks: List[Dict[str, Any]] = field(default_factory=list)
    top_final_chunks: List[Dict[str, Any]] = field(default_factory=list)
    controller_debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteBSummary(_DictLikeMixin):
    top_structure_chunks: List[Dict[str, Any]] = field(default_factory=list)
    top_theme_chunks: List[Dict[str, Any]] = field(default_factory=list)
    top_micro_chunks: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnsweringSummary(_DictLikeMixin):
    method: str = ''
    qtype: str = ''
    pred_answer: str = ''
    answer_policy: str = ''
    evaluation_profile: str = ''
    head_name: str = ''
    qtype_family: str = ''
    gate_reason: str = ''
    winner_page: str = ''
    winner_mode: str = ''
    top_occupation_chunks: List[Dict[str, Any]] = field(default_factory=list)
    candidate_scores: Dict[str, Any] = field(default_factory=dict)
    evidence_items: List[Dict[str, Any]] = field(default_factory=list)
    selected_page_items: List[Dict[str, Any]] = field(default_factory=list)
    mcq_focus_options: List[Dict[str, Any]] = field(default_factory=list)
    mcq_grounded_options: List[Dict[str, Any]] = field(default_factory=list)
    mcq_selected_option: str = ''
    mcq_option_evidence_summary: List[Dict[str, Any]] = field(default_factory=list)
    evidence_sufficiency_score: float = 0.0
    verification_summary: Dict[str, Any] = field(default_factory=dict)
    rationale_statements: List[Dict[str, Any]] = field(default_factory=list)
    final_answer_source: str = ''
    retry_used: bool = False
    retry_reason: str = ''
    bridge_promotion_enabled: Optional[bool] = None
    bridge_promotion_answer_type: str = ''
    bridge_promoted_statement_count: int = 0
    bridge_promoted_candidate_count: int = 0
    bridge_promoted_candidates: List[str] = field(default_factory=list)
    statement_preferred_bridge_promoted: Optional[bool] = None
    statement_bridge_candidate_seen_count: int = 0
    statement_bridge_temporal_candidate_seen_count: int = 0
    statement_bridge_promotion_eligible_count: int = 0
    statement_bridge_promotion_eligible_examples: List[str] = field(default_factory=list)
    statement_bridge_promotion_attempted: bool = False
    statement_bridge_promotion_block_reason: str = ''
    statement_bridge_promotion_block_stage: str = ''
    statement_bridge_promotion_candidate: str = ''
    statement_bridge_promotion_failure_taxonomy: str = ''
    statement_bridge_promotion_failure_detail: Dict[str, Any] = field(default_factory=dict)
    statement_entries_input_count: int = 0
    statement_entries_bridge_count: int = 0
    statement_entries_with_candidate_infos_count: int = 0
    statement_entries_temporal_candidate_count: int = 0
    statement_entries_bridge_examples: List[str] = field(default_factory=list)
    statement_entries_source_repair_used: bool = False
    statement_entries_source_repair_created_count: int = 0
    statement_entries_source_repair_injected_candidate_count: int = 0
    statement_entries_source_repair_examples: List[str] = field(default_factory=list)
    statement_entries_final_count: int = 0
    statement_entries_final_bridge_count: int = 0
    statement_entries_final_with_candidate_infos_count: int = 0
    statement_entries_final_temporal_candidate_count: int = 0
    statement_entries_final_bridge_examples: List[str] = field(default_factory=list)
    statement_input_support_units_count: int = 0
    statement_input_augmented_support_units_count: int = 0
    statement_input_routeb_support_count: int = 0
    statement_input_fused_record_count: int = 0
    statement_input_augmented_examples: List[str] = field(default_factory=list)


@dataclass
class QueryRunResult(_DictLikeMixin):
    query: str = ''
    route: str = ''
    dataset: str = ''
    sample_id: str = ''
    subject: str = ''
    qtype: str = ''
    task_spec: Dict[str, Any] = field(default_factory=dict)
    retrieval_plan: Dict[str, Any] = field(default_factory=dict)
    pred_answer: str = ''
    context: str = ''
    metrics: Dict[str, Any] = field(default_factory=dict)
    eval_profile: Dict[str, Any] = field(default_factory=dict)
    evaluation_profile: str = ''
    answer_policy: str = ''
    retrieval_summary: Dict[str, Any] = field(default_factory=dict)
    routeb_summary: Dict[str, Any] = field(default_factory=dict)
    route_summary: Dict[str, Any] = field(default_factory=dict)
    answering_summary: Dict[str, Any] = field(default_factory=dict)
    sample_summary: Dict[str, Any] = field(default_factory=dict)
    public_summary: Dict[str, Any] = field(default_factory=dict)
    # D-HHSRAG
    dhhs_dynamic_subgraph_qsds: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DebugCaseResult(_DictLikeMixin):
    query: str = ''
    route: str = ''
    dataset: str = ''
    sample_id: str = ''
    subject: str = ''
    qtype: str = ''
    task_spec: Dict[str, Any] = field(default_factory=dict)
    retrieval_plan: Dict[str, Any] = field(default_factory=dict)
    gold_answers: List[str] = field(default_factory=list)
    pred_answer: str = ''
    metrics: Dict[str, Any] = field(default_factory=dict)
    eval_profile: Dict[str, Any] = field(default_factory=dict)
    evaluation_profile: str = ''
    answer_policy: str = ''
    retrieval_summary: Dict[str, Any] = field(default_factory=dict)
    routeb_summary: Dict[str, Any] = field(default_factory=dict)
    route_summary: Dict[str, Any] = field(default_factory=dict)
    answering_summary: Dict[str, Any] = field(default_factory=dict)
    sample_summary: Dict[str, Any] = field(default_factory=dict)
    public_summary: Dict[str, Any] = field(default_factory=dict)
    context: str = ''
    error: str = ''


@dataclass
class EvalDatasetSummary(_DictLikeMixin):
    dataset: str = ''
    eval_profile: Dict[str, Any] = field(default_factory=dict)
    num_cases: int = 0
    num_scored_cases: int = 0
    num_error_cases: int = 0
    retrieval_hit_at_5: float = 0.0
    retrieval_hit_at_10: float = 0.0
    retrieval_hit_at_5_strict: float = 0.0
    retrieval_hit_at_10_strict: float = 0.0
    retrieval_hit_at_5_task_aware: float = 0.0
    retrieval_hit_at_10_task_aware: float = 0.0
    generation_hit: float = 0.0
    retrieval_miss_reasons: Dict[str, int] = field(default_factory=dict)
    public_summary: Dict[str, Any] = field(default_factory=dict)
    cases: List[Dict[str, Any]] = field(default_factory=list)
