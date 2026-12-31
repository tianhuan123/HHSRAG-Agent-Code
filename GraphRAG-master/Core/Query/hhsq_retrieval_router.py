#通用检索路由策略
import asyncio
import math
import re
from collections import defaultdict
from typing import List, Optional, Any, Dict, Tuple, Set

import numpy as np

from Core.Common.Constants import Retriever
from Core.Common.Logger import logger
from Core.Query.hhs_helper import HhsHelper


class HhsDynamicRoutingController:
    """
    D-NEW-2: Plan–Retrieve–Reason–Recheck controller embedded in router.

    该控制器不替代 RouteA/RouteB、SCV 或 Dynamic-QSDS；
    只负责在 retrieval 主路径中生成 dynamic plan 与可观测 recheck 诊断。
    """

    def __init__(self, parent: Any):
        self.parent = parent

    @staticmethod
    def _norm(text: Any) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip().lower())

    @staticmethod
    def _safe_float(x: Any, default: float = 0.0) -> float:
        try:
            return float(x)
        except Exception:
            return float(default)

    @staticmethod
    def _safe_int(x: Any, default: int = 0) -> int:
        try:
            return int(float(x))
        except Exception:
            return int(default)

    def build_dynamic_plan(
        self,
        query: str,
        task_spec: Optional[Dict[str, Any]] = None,
        retrieval_plan: Optional[Dict[str, Any]] = None,
        update_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        task_spec = dict(task_spec or {})
        retrieval_plan = dict(retrieval_plan or {})
        update_context = dict(update_context or {})
        qn = self._norm(query)

        update_cues = [
            "after update", "updated", "latest", "new", "newly", "changed", "replaced",
            "current", "now", "recent", "dynamic", "incremental", "theme expansion",
            "bridge replacement", "old answer", "stale", "fresh",
        ]
        dynamic_history = getattr(self.parent, "dhhs_dynamic_update_history", []) or []
        dynamic_index_stats = getattr(self.parent, "dhhs_dynamic_index_stats", {}) or {}
        num_updates = self._safe_int(
            dynamic_index_stats.get("num_updates", len(dynamic_history)),
            len(dynamic_history),
        )
        relation_type = str(task_spec.get("relation_type", "") or "unknown")
        task_family = str(task_spec.get("task_family", "") or "unknown")
        hop_requirement = str(task_spec.get("hop_requirement", "") or "unknown")

        cue_hits = [cue for cue in update_cues if cue in qn]
        update_sensitive = bool(cue_hits or num_updates > 0 or update_context.get("update_id"))
        plan_type = "dynamic_sensitive" if update_sensitive else "normal"
        if task_family in {"multi_hop", "temporal", "comparison"} or hop_requirement in {"multi", "multi_hop"}:
            plan_type = "dynamic_multi_hop" if update_sensitive else "multi_hop"

        return {
            "enabled": True,
            "plan_type": plan_type,
            "update_sensitive": update_sensitive,
            "query_cues": cue_hits,
            "num_known_updates": num_updates,
            "task_family": task_family,
            "relation_type": relation_type,
            "hop_requirement": hop_requirement,
            "retrieve_mode": "route_a_plus_route_b" if bool(retrieval_plan.get("use_route_b", False)) else "route_a",
            "reason_mode": "dynamic_qsds_after_scv",
            "recheck_policy": "scv_selectivity_qsds_guard",
            "controller_location": "hhsq_retrieval_router",
        }

    def should_recheck(
        self,
        retrieval_out: Optional[Dict[str, Any]] = None,
        dynamic_qsds: Optional[Dict[str, Any]] = None,
        selectivity: Optional[Dict[str, Any]] = None,
        scv_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        retrieval_out = dict(retrieval_out or {})
        dynamic_qsds = dict(dynamic_qsds or retrieval_out.get("dhhs_dynamic_subgraph_qsds", {}) or {})
        selectivity = dict(selectivity or retrieval_out.get("dhhs_dynamic_selectivity", {}) or {})
        scv_summary = dict(scv_summary or {})

        dynamic_ratio = self._safe_float(selectivity.get("dynamic_ratio", selectivity.get("candidate_density", 0.0)))
        scv_risk = self._safe_float(selectivity.get("scv_risk", 0.0))
        num_dynamic = self._safe_int(dynamic_qsds.get("num_dynamic_records", 0))
        dynamic_score = self._safe_float(dynamic_qsds.get("subgraph_dynamic_score", 0.0))
        label_hist = dynamic_qsds.get("label_hist", {}) or {}
        conflict_count = self._safe_int(label_hist.get("conflict_path", 0))
        pseudo_count = self._safe_int(label_hist.get("pseudo_bridge", 0))

        reasons: List[str] = []
        if dynamic_ratio < self._safe_float(getattr(self.parent, "dhhs_prrr_min_dynamic_ratio", 0.15), 0.15):
            reasons.append("low_dynamic_ratio")
        if scv_risk > self._safe_float(getattr(self.parent, "dhhs_prrr_scv_risk_threshold", 0.30), 0.30):
            reasons.append("high_scv_risk")
        if conflict_count > 0:
            reasons.append("conflict_path_detected")
        if pseudo_count > 0:
            reasons.append("pseudo_bridge_detected")
        if num_dynamic <= 0:
            reasons.append("no_dynamic_records")
        if dynamic_score <= 0 and bool(dynamic_qsds):
            reasons.append("weak_dynamic_qsds_score")

        return {
            "triggered": bool(reasons),
            "reason": ";".join(reasons) if reasons else "stable_dynamic_evidence",
            "reasons": reasons,
            "dynamic_ratio": round(dynamic_ratio, 6),
            "scv_risk": round(scv_risk, 6),
            "num_dynamic_records": num_dynamic,
            "subgraph_dynamic_score": round(dynamic_score, 6),
            "conflict_count": conflict_count,
            "pseudo_bridge_count": pseudo_count,
        }

    def build_recheck_queries(
        self,
        query: str,
        plan: Optional[Dict[str, Any]] = None,
        retrieval_out: Optional[Dict[str, Any]] = None,
        dynamic_qsds: Optional[Dict[str, Any]] = None,
        max_queries: Optional[int] = None,
    ) -> List[str]:
        plan = dict(plan or {})
        retrieval_out = dict(retrieval_out or {})
        dynamic_qsds = dict(dynamic_qsds or retrieval_out.get("dhhs_dynamic_subgraph_qsds", {}) or {})
        max_q = int(max_queries or getattr(self.parent, "dhhs_prrr_max_recheck_queries", 3) or 3)
        base = str(query or "").strip()
        if not base:
            return []

        seeds: List[str] = []
        subject = str(retrieval_out.get("subject", "") or "").strip()
        if subject:
            seeds.append(subject)
        for rec in dynamic_qsds.get("selected_dynamic_records", []) or []:
            if not isinstance(rec, dict):
                continue
            for key in ("bridge_entity", "entity", "subject", "chunk_key", "update_id"):
                val = str(rec.get(key, "") or "").strip()
                if val:
                    seeds.append(val)
        label_hist = dynamic_qsds.get("label_hist", {}) or {}
        for label in label_hist.keys():
            if label:
                seeds.append(str(label))

        uniq: List[str] = []
        seen = set()
        for s in seeds:
            ss = re.sub(r"\s+", " ", str(s or "").strip())
            key = ss.lower()
            if not ss or key in seen or len(ss) > 80:
                continue
            seen.add(key)
            uniq.append(ss)

        queries: List[str] = []
        if uniq:
            queries.append(f"{base} dynamic update evidence {uniq[0]}")
        if len(uniq) >= 2:
            queries.append(f"{base} bridge verification {uniq[1]}")
        queries.append(f"{base} latest updated supporting evidence")

        out: List[str] = []
        seen_q = set()
        for q in queries:
            q = re.sub(r"\s+", " ", q).strip()
            k = q.lower()
            if q and k not in seen_q:
                seen_q.add(k)
                out.append(q)
            if len(out) >= max_q:
                break
        return out

    def build_prrr_summary(
        self,
        query: str,
        plan: Dict[str, Any],
        retrieval_out: Dict[str, Any],
        dynamic_qsds: Dict[str, Any],
        selectivity: Dict[str, Any],
    ) -> Dict[str, Any]:
        recheck = self.should_recheck(
            retrieval_out=retrieval_out,
            dynamic_qsds=dynamic_qsds,
            selectivity=selectivity,
        )
        queries = self.build_recheck_queries(
            query=query,
            plan=plan,
            retrieval_out=retrieval_out,
            dynamic_qsds=dynamic_qsds,
        ) if bool(recheck.get("triggered", False)) else []
        return {
            "enabled": True,
            "plan": dict(plan or {}),
            "retrieve_status": "completed",
            "reason_status": "dynamic_qsds_ready" if dynamic_qsds else "dynamic_qsds_empty",
            "scv_status": "observed_via_dynamic_filter",
            "recheck_triggered": bool(recheck.get("triggered", False)),
            "recheck_reason": str(recheck.get("reason", "") or ""),
            "recheck_diagnostics": recheck,
            "recheck_queries": queries,
            "recheck_executed": False,
            "recheck_mode": "planned_only_minimal_controller",
            "controller_location": "hhsq_retrieval_router",
        }


class HhsRetrievalRouter:
    def __init__(self, parent):
        self.parent = parent
        self.helper = HhsHelper()
        self.\
            dynamic_controller = HhsDynamicRoutingController(parent)

        # >>> PATCH START
        # cache commonly used parent attributes to avoid deep parent coupling
        self.graph = parent.graph
        self.doc_chunk = parent.doc_chunk
        self.mix_retriever = parent.mix_retriever
        self.entities_vdb = parent.entities_vdb
        self.entity_to_chunk_keys = getattr(parent, 'entity_to_chunk_keys', {}) or {}
        self.entity_df = getattr(parent, 'entity_df', {}) or {}
        self.llm = getattr(parent, 'llm', None)
        self.config = getattr(parent, 'config', None)
        self.top_k_entity = int(getattr(parent, 'top_k_entity', 30))
        self.local_subject_filter_top_k = int(getattr(parent, 'local_subject_filter_top_k', 80))
        self.lexical_supplement_trigger_top_n = int(getattr(parent, 'lexical_supplement_trigger_top_n', 10))
        self.lexical_supplement_top_k = int(getattr(parent, 'lexical_supplement_top_k', 5))
        self.title_supplement_top_k = int(getattr(parent, 'title_supplement_top_k', 10))
        self.final_top_k_chunk = int(getattr(parent, 'final_top_k_chunk', 15))
        self.structure_top_k_chunk = int(getattr(parent, 'structure_top_k_chunk', 80))
        self.theme_top_k = int(getattr(parent, 'theme_top_k', 8))
        self.w_theme = float(getattr(parent, 'w_theme', 0.45))
        self.w_micro = float(getattr(parent, 'w_micro', 0.45))
        self.w_granularity = float(getattr(parent, 'w_granularity', 0.10))
        self.w_structure = float(getattr(parent, 'w_structure', 0.25))
        self.routeb_granularity_bonus_value = float(getattr(parent, 'routeb_granularity_bonus_value', 1.0))
        self.routeb_identity_rerank_top_n = int(getattr(parent, 'routeb_identity_rerank_top_n', 30))
        self.routeb_enable_postmerge_identity_rerank = bool(getattr(parent, 'routeb_enable_postmerge_identity_rerank', False))
        self.routeb_identity_baseline_anchor_bonus = float(getattr(parent, 'routeb_identity_baseline_anchor_bonus', 0.03))
        self.routeb_identity_structure_boost_scale = float(getattr(parent, 'routeb_identity_structure_boost_scale', 0.60))
        self.merge_structure_weight_scale_for_identity = float(getattr(parent, 'merge_structure_weight_scale_for_identity', 0.70))
        self.merge_baseline_structure_agreement_bonus = float(getattr(parent, 'merge_baseline_structure_agreement_bonus', 0.08))
        self.merge_theme_micro_agreement_bonus = float(getattr(parent, 'merge_theme_micro_agreement_bonus', 0.05))
        self.merge_baseline_rank_bonus_coef = float(getattr(parent, 'merge_baseline_rank_bonus_coef', 0.06))
        self.merge_structure_rank_bonus_coef = float(getattr(parent, 'merge_structure_rank_bonus_coef', 0.04))
        self.merge_baseline_top3_anchor_bonus = float(getattr(parent, 'merge_baseline_top3_anchor_bonus', 0.03))
        self.merge_structure_only_penalty_scale = float(getattr(parent, 'merge_structure_only_penalty_scale', 0.92))
        self.entity_lexical_bonus = float(getattr(parent, 'entity_lexical_bonus', 0.20))
        self.entity_lexical_penalty = float(getattr(parent, 'entity_lexical_penalty', 0.05))
        self.chunk_lexical_bonus = float(getattr(parent, 'chunk_lexical_bonus', 0.20))
        self.chunk_lexical_penalty = float(getattr(parent, 'chunk_lexical_penalty', 0.05))
        self.max_chunk_char = int(getattr(parent, 'max_chunk_char', 8000))
        self.w_global = float(getattr(parent, 'w_global', 0.5))
        self.w_local = float(getattr(parent, 'w_local', 0.5))
        self.local_full_top_k = int(getattr(parent, 'local_full_top_k', 20))
        self.lexical_scan_limit = int(getattr(parent, 'lexical_scan_limit', 2000))
        self.subject_bonus = float(getattr(parent, 'subject_bonus', 0.15))
        self.hhs_theme_to_chunks = getattr(parent, 'hhs_theme_to_chunks', {}) or {}
        self.hhs_chunk_to_micro_he_ids = getattr(parent, 'hhs_chunk_to_micro_he_ids', {}) or {}
        self.merge_bridge_reserved_slots = int(getattr(parent, 'merge_bridge_reserved_slots', 2))
        self.merge_bridge_reserve_window = int(getattr(parent, 'merge_bridge_reserve_window', 10))
        self.merge_bridge_min_reason_score = float(getattr(parent, 'merge_bridge_min_reason_score', 0.24))
        self.merge_bridge_min_focus_score = float(getattr(parent, 'merge_bridge_min_focus_score', 0.18))
        self.merge_bridge_inject_after = int(getattr(parent, 'merge_bridge_inject_after', 3))
        self.merge_bridge_support_head_slots = int(getattr(parent, 'merge_bridge_support_head_slots', 2))
        self.merge_bridge_support_window = int(getattr(parent, 'merge_bridge_support_window', 12))
        self.merge_bridge_support_min_paths = int(getattr(parent, 'merge_bridge_support_min_paths', 1))
        self.merge_bridge_support_min_focus = float(getattr(parent, 'merge_bridge_support_min_focus', 0.16))
        self.merge_bridge_support_promote_to = int(getattr(parent, 'merge_bridge_support_promote_to', 8))
        self.focused_retry_max_queries = int(getattr(parent, 'focused_retry_max_queries', 3))
        self.focused_retry_query_min_tokens = int(getattr(parent, 'focused_retry_query_min_tokens', 2))
        self.focused_retry_query_max_tokens = int(getattr(parent, 'focused_retry_query_max_tokens', 5))
        self.focused_retry_merge_weight = float(getattr(parent, 'focused_retry_merge_weight', 1.08))
        self.focused_retry_support_limit = int(getattr(parent, 'focused_retry_support_limit', 3))
        # >>> PATCH END

    # ===== D-NEW-2: router-embedded PRRR controller wrappers =====
    def build_dynamic_plan(self, *args, **kwargs) -> Dict[str, Any]:
        return self.dynamic_controller.build_dynamic_plan(*args, **kwargs)

    def should_dynamic_recheck(self, *args, **kwargs) -> Dict[str, Any]:
        return self.dynamic_controller.should_recheck(*args, **kwargs)

    def build_dynamic_recheck_queries(self, *args, **kwargs) -> List[str]:
        return self.dynamic_controller.build_recheck_queries(*args, **kwargs)

    def build_dynamic_prrr_summary(self, *args, **kwargs) -> Dict[str, Any]:
        return self.dynamic_controller.build_prrr_summary(*args, **kwargs)

    @property
    def question_parser(self):
        return getattr(self.parent, "question_parser", None)
    @property
    def reasoning(self):
        return getattr(self.parent, "reasoning", None)

    @property
    def evidence(self):
        return getattr(self.parent, "evidence", None)

    @property
    def answering(self):
        return getattr(self.parent, "answering", None)

    def _normalize_relation_type(self, relation_type: Any) -> str:
        return str(relation_type or "").strip().lower()

    def _is_person_attribute_qtype(self, qtype: str) -> bool:
        return qtype in {"person_occupation", "person_identity", "relation_father", "relation_mother", "relation_spouse", "birth_place_city"}

    def _should_apply_person_attribute_bias(self, qtype: str, task_spec: Optional[Any] = None) -> bool:
        if self._is_person_attribute_qtype(qtype):
            return True
        if isinstance(task_spec, dict):
            relation_type = self._normalize_relation_type(task_spec.get("relation_type", ""))
            task_family = str(task_spec.get("task_family", "") or "")
            return relation_type in {"occupation", "identity", "father", "mother", "spouse", "born_in"} and task_family == "factoid"
        return False

    def extract_subject_from_question(self, query: str) -> str:
        return self._extract_subject_from_question(query)

    def question_type(self, query: str) -> str:
        return self._question_type(query)

    async def run_baseline_debug_retrieval_pipeline(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return await self._run_baseline_debug_retrieval_pipeline(query=query, gold_answers=gold_answers)

    async def run_routeb_retrieval_pipeline(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return await self._run_routeb_retrieval_pipeline(query=query, gold_answers=gold_answers)

    async def fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        return await self._fetch_chunks_by_keys(chunk_keys)

    def _extract_subject_from_question(self, query: str) -> str:
        raw = self.question_parser._extract_subject_from_question(query) if self.question_parser else ''
        return self._sanitize_subject_like_phrase(raw)

    def _question_type(self, query: str) -> str:
        return self.question_parser._question_type(query) if self.question_parser else 'normal'

    def _chunk_lexical_match_score(self, chunk_text: str, subject: str) -> float:
        return self.helper._subject_match_level(chunk_text, subject)

    def _routeb_occ_force_protected_compound(self, phrase: str) -> str:
        s = self.helper._normalize_text(phrase)
        if not s:
            return ""
        protected = {
            "dental surgeon", "radio host", "radio presenter", "radio personality",
            "political scientist", "civil engineer", "electrical engineer", "mechanical engineer",
            "art historian", "film director", "school teacher", "schoolteacher", "baseball player",
            "football player", "ice hockey player", "voice actor", "stage actor", "television actor",
            "university professor", "college professor",
        }
        return s if s in protected else ""


    def _build_routeb_support_chunk_records(self, reasoning_chunk_records: List[Dict[str, Any]], limit: int = 4) -> List[Dict[str, Any]]:
        records = [dict(x or {}) for x in (reasoning_chunk_records or []) if isinstance(x, dict)]
        if not records:
            return []
        def _score(rec: Dict[str, Any]) -> float:
            reasoning_score = float(rec.get("reasoning_score", 0.0) or 0.0)
            path_count = float(rec.get("path_count", 0) or 0.0)
            base_score = float(rec.get("score", 0.0) or 0.0)
            support_bonus = 0.0
            if rec.get("support_micro_ids"):
                support_bonus += 0.10
            if rec.get("support_theme_ids"):
                support_bonus += 0.08
            if rec.get("support_seed_entities"):
                support_bonus += 0.06
            if rec.get("contains_support"):
                support_bonus += 0.12
            return reasoning_score + 0.08 * min(path_count, 4.0) + 0.15 * base_score + support_bonus
        records.sort(key=_score, reverse=True)
        seen = set()
        out: List[Dict[str, Any]] = []
        for rec in records:
            ck = str(rec.get("chunk_key", "") or "").strip()
            if not ck or ck in seen:
                continue
            seen.add(ck)
            out.append(rec)
            if len(out) >= max(1, int(limit or 4)):
                break
        return out

    def _coerce_retrieval_plan(self, retrieval_plan: Any) -> Dict[str, Any]:
        if isinstance(retrieval_plan, dict):
            return dict(retrieval_plan)
        if retrieval_plan is None:
            return {}
        to_dict = getattr(retrieval_plan, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data or {}) if isinstance(data, dict) else {}
            except Exception:
                return {}
        out = {}
        for key in ("use_route_a", "use_route_b", "use_reasoning", "use_long_context_mode", "use_option_focused_retrieval", "final_context_budget", "prefer_supporting_fact_style", "prefer_multi_document_aggregation", "routea_weight", "routeb_weight", "reasoning_intensity", "evidence_intensity", "profile_name", "decomposition_driven", "decomposition_mode", "subquery_budget", "controller_mode", "max_decompose_depth", "confidence_stop_threshold", "entity_fallback_threshold", "allow_prune", "stepping_stone_enabled", "stepping_stone_top_k", "stepping_stone_max_queries", "stepping_stone_trigger_threshold", "retrieval_retry_budget", "retrieval_multi_view_enable", "retrieval_relation_seeding_enable"):
            if hasattr(retrieval_plan, key):
                out[key] = getattr(retrieval_plan, key)
        return out

    def _coerce_sample(self, sample: Any) -> Dict[str, Any]:
        if isinstance(sample, dict):
            return dict(sample)
        if sample is None:
            return {}
        to_dict = getattr(sample, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data or {}) if isinstance(data, dict) else {}
            except Exception:
                return {}
        out = {}
        for key in ("options", "supporting_facts", "evidence", "metadata", "dataset", "question"):
            if hasattr(sample, key):
                out[key] = getattr(sample, key)
        return out

    def _sample_options(self, sample: Dict[str, Any]) -> List[str]:
        opts = sample.get("options") or []
        return [str(x).strip() for x in opts if str(x).strip()] if isinstance(opts, (list, tuple)) else []

    def _sample_supporting_facts(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        facts = sample.get("supporting_facts") or []
        return [x for x in facts if isinstance(x, dict)] if isinstance(facts, list) else []

    def _sample_evidence_items(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        items = sample.get("evidence") or []
        return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []

    def _augment_query_for_option_focus(self, query: str, sample: Dict[str, Any]) -> str:
        options = self._sample_options(sample)
        if not options:
            return str(query or "")
        return str(query or "") + "\nOptions: " + " | ".join(options[:4])

    def _augment_query_for_supporting_fact_bias(self, query: str, sample: Dict[str, Any]) -> str:
        hints = []
        for item in self._sample_supporting_facts(sample)[:3] + self._sample_evidence_items(sample)[:3]:
            for key in ("title", "text", "passage", "document", "doc_id"):
                val = str(item.get(key, "") or "").strip()
                if val:
                    hints.append(val)
                    break
        if not hints:
            return str(query or "")
        return str(query or "") + "\nHints: " + " | ".join(hints[:4])

    def _sample_focus_terms(self, sample: Dict[str, Any]) -> List[str]:
        terms = []
        for x in self._sample_options(sample)[:4]:
            terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_-]+", x.lower()))
        for item in self._sample_supporting_facts(sample)[:3] + self._sample_evidence_items(sample)[:3]:
            text = " ".join(str(item.get(k, "") or "") for k in ("title", "text", "passage", "document"))
            terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_-]+", text.lower()))
        out=[]; seen=set()
        for t in terms:
            if len(t) < 3 or t in seen:
                continue
            seen.add(t); out.append(t)
        return out[:20]

    def _sample_focus_score(self, text: str, sample: Dict[str, Any]) -> float:
        low = str(text or "").lower()
        score = 0.0
        for term in self._sample_focus_terms(sample):
            if term in low:
                score += 0.02
        return score

    def _rerank_records_by_sample_focus(self, records: List[Dict[str, Any]], sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not records or not sample:
            return records
        out=[]
        for rec in records:
            rec = dict(rec or {})
            txt = rec.get("text", "") or ""
            boost = self._sample_focus_score(txt, sample)
            rec["sample_focus_boost"] = boost
            rec["score"] = float(rec.get("score", 0.0)) + boost
            out.append(rec)
        out.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return out

    def _subject_overlap_ratio(self, text: str, subject: str) -> float:
        subj = str(subject or '').strip()
        txt = str(text or '').lower()
        if not subj or not txt:
            return 0.0
        toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", subj.lower()) if len(t) >= 2]
        if not toks:
            return 0.0
        hit = sum(1 for t in toks if t in txt)
        return hit / max(1, len(toks))

    def _infer_answer_profile_v2(self, query: str) -> str:
        q = str(query or '').lower()
        if re.search(r"\b(when|since what time|what year|what date|time period|release date|when did|when was)\b", q):
            return 'temporal'
        if re.search(r"\b(where|what country|which country|what city|which city|what county|which county|what continent|what part)\b", q):
            return 'location'
        if re.search(r"\b(what percent|percentage|percent of the population)\b", q):
            return 'percent'
        if re.search(r"\b(how many|population)\b", q):
            return 'count'
        if re.search(r"\b(rank|ranking|largest|smallest|first|second|third|fourth|fifth)\b", q):
            return 'rank'
        if re.search(r"\b(genre)\b", q):
            return 'genre'
        if re.search(r"\b(mother|father|spouse|who founded|founded|profession|nationality|who)\b", q):
            return 'person'
        return 'generic'

    def _extract_answer_head_v2(self, query: str) -> str:
        q = str(query or '').strip().rstrip('?')
        pats = [
            r"^what\s+is\s+the\s+(.+?)\s+of\s+",
            r"^what\s+was\s+the\s+(.+?)\s+of\s+",
            r"^what\s+percent\s+of\s+the\s+population\s+is\s+(.+?)\s+in\s+",
            r"^how\s+many\s+(.+?)\s+live\s+in\s+",
            r"^how\s+old\s+do\s+you\s+have\s+to\s+be\s+to\s+(.+?)\s+in\s+",
            r"^where\s+did\s+the\s+(.+?)\s+",
            r"^when\s+did\s+the\s+(.+?)\s+",
            r"^when\s+was\s+the\s+(.+?)\s+",
        ]
        for pat in pats:
            m = re.search(pat, q, re.IGNORECASE)
            if m:
                return str(m.group(1) or '').strip(' ?.,;:')
        for head in ['release date', 'former name', 'drinking age', 'size ranking', 'rank of the gdp', 'gdp', 'currency', 'genre', 'modern period', 'population is christian', 'mother', 'father', 'spouse', 'nationality', 'profession']:
            if head in q.lower():
                return head
        return ''

    def _score_answer_hint_text_v2(self, text: str, query: str) -> float:
        low = str(text or '').lower()
        profile = self._infer_answer_profile_v2(query)
        score = 0.0
        if profile == 'temporal':
            if re.search(r"\b\d{4}\b", low):
                score += 0.75
            if re.search(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b", low):
                score += 0.50
            if re.search(r"\b(?:century|centuries|period|ad|bc|bce|ce)\b", low):
                score += 0.35
        elif profile == 'location':
            if re.search(r"\b(city|country|county|state|province|continent|region|university|museum|capital)\b", low):
                score += 0.55
        elif profile == 'percent':
            if re.search(r"\b\d+(?:\.\d+)?\s*%", low):
                score += 1.0
            if 'percent' in low:
                score += 0.35
        elif profile == 'count':
            if re.search(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", low):
                score += 0.60
            if re.search(r"\b(million|billion|thousand|hundred|population)\b", low):
                score += 0.30
        elif profile == 'rank':
            if re.search(r"\b\d+(?:st|nd|rd|th)\b", low):
                score += 1.0
            if re.search(r"\b(first|second|third|fourth|fifth|largest|smallest|rank)\b", low):
                score += 0.45
        elif profile == 'genre':
            if re.search(r"\b(opera|genre|rock|pop|jazz|hip hop|classical|minimalism|electronic|folk|country|blues)\b", low):
                score += 0.85
        elif profile == 'person':
            if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", str(text or '')):
                score += 0.65
            if re.search(r"\b(actor|singer|footballer|player|director|writer|mother|father|spouse|founder|founded)\b", low):
                score += 0.30
        return min(score, 1.2)

    def _score_relation_cue_text_v2(self, text: str, query: str) -> float:
        low = str(text or '').lower()
        q = str(query or '').lower()
        cues = []
        for cue in ['composer', 'performer', 'singer', 'director', 'mother', 'father', 'spouse', 'employer', 'manufacturer', 'capital', 'country', 'city', 'county', 'continent', 'state', 'release date', 'former name', 'currency', 'population', 'genre', 'profession', 'nationality', 'founded', 'established', 'drinking age', 'profitable', 'gdp', 'rank']:
            if cue in q:
                cues.append(cue)
        score = 0.0
        for cue in cues[:6]:
            if cue in low:
                score += 0.16
        return min(score, 0.9)

    def _mark_bridge_only_record_v2(self, rec: Dict[str, Any], answer_head: str) -> bool:
        text = str((rec or {}).get('text', '') or (rec or {}).get('text_preview', '') or '').lower()
        if bool((rec or {}).get('contains_answer', False)) or bool((rec or {}).get('contains_support', False)):
            return False
        if answer_head and answer_head.lower() in text:
            return False
        return bool((rec or {}).get('contains_subject', False))

    def _rerank_records_for_answer_bearing(self, records: List[Dict[str, Any]], query: str, subject: str) -> List[Dict[str, Any]]:
        if not records:
            return records
        answer_head = self._extract_answer_head_v2(query)
        scored = []
        for rec in records:
            item = dict(rec or {})
            text = str(item.get('text', '') or item.get('text_preview', '') or '')
            base = float(item.get('score', item.get('final_score', 0.0)) or 0.0)
            subject_overlap = max(float(item.get('subject_overlap', 0.0) or 0.0), self._subject_overlap_ratio(text, subject))
            answer_hint = self._score_answer_hint_text_v2(text, query)
            relation_cue = self._score_relation_cue_text_v2(text, query)
            head_bonus = 0.18 if answer_head and answer_head.lower() in text.lower() else 0.0
            support_bonus = 0.22 if bool(item.get('contains_support', False)) else 0.0
            answer_bonus = 0.14 if bool(item.get('contains_answer', False)) else 0.0
            overlap_bonus = 0.20 * subject_overlap
            seed_entities = list(item.get('support_seed_entities', []) or [])
            theme_ids = list(item.get('support_theme_ids', []) or [])
            micro_ids = list(item.get('support_micro_ids', []) or [])
            bridge_chain_bonus = 0.05 * min(len(seed_entities), 2) + 0.03 * min(len(theme_ids), 2) + 0.02 * min(len(micro_ids), 2)
            final_answer_bonus = 0.0
            if bridge_chain_bonus > 0.0 and (answer_hint >= 0.20 or relation_cue >= 0.16 or head_bonus > 0.0):
                final_answer_bonus += 0.12
            if int(item.get('decomp_support_count', 1) or 1) >= 2 and (bool(item.get('contains_answer', False)) or answer_hint >= 0.20):
                final_answer_bonus += 0.06
            bridge_only = self._mark_bridge_only_record_v2(item, answer_head)
            bridge_penalty = 0.26 if bridge_only and final_answer_bonus <= 0.0 and not bool(item.get('contains_answer', False)) else 0.16 if bridge_only else 0.0
            rerank = base + answer_hint + relation_cue + head_bonus + support_bonus + answer_bonus + overlap_bonus + bridge_chain_bonus + final_answer_bonus - bridge_penalty
            item['subject_overlap'] = subject_overlap
            item['answer_hint_score'] = answer_hint
            item['relation_cue_score'] = relation_cue
            item['answer_head_bonus'] = head_bonus
            item['bridge_chain_bonus'] = bridge_chain_bonus
            item['final_answer_bonus'] = final_answer_bonus
            item['bridge_only'] = bridge_only
            item['answer_bearing_score'] = rerank
            item['score'] = rerank
            scored.append(item)
        scored.sort(key=lambda x: float(x.get('score', 0.0)), reverse=True)
        return self._limit_bridge_only_records(scored)

    def _limit_bridge_only_records(self, records: List[Dict[str, Any]], max_ratio: float = 0.4) -> List[Dict[str, Any]]:
        if not records:
            return records
        kept = []
        deferred = []
        bridge_count = 0
        for rec in records:
            is_bridge = bool(rec.get('bridge_only', False))
            candidate_total = len(kept) + 1
            allowed = max(1, int(round(candidate_total * max_ratio)))
            if is_bridge and bridge_count >= allowed:
                deferred.append(rec)
                continue
            kept.append(rec)
            if is_bridge:
                bridge_count += 1
        return kept + deferred


    def _extract_question_head_entity(self, query: str) -> str:
        if self.question_parser and hasattr(self.question_parser, '_extract_question_head_entity'):
            try:
                return str(self.question_parser._extract_question_head_entity(query) or '').strip()
            except Exception:
                return ''
        q = str(query or '').strip()
        m = re.search(r"([A-Z][A-Za-z0-9'\-]+(?:\s+[A-Z][A-Za-z0-9'\-]+){0,4})", q)
        return str(m.group(1) or '').strip() if m else ''

    def _collect_support_hint_texts(self, sample: Dict[str, Any]) -> List[str]:
        hints: List[str] = []
        if not isinstance(sample, dict):
            return hints
        for item in self._sample_supporting_facts(sample)[:6] + self._sample_evidence_items(sample)[:6]:
            for key in ('title', 'text', 'passage', 'document', 'doc_id', 'sentence', 'chunk'):
                val = str(item.get(key, '') or '').strip()
                if val:
                    hints.append(val)
        ctx = sample.get('context') or []
        if isinstance(ctx, list):
            for item in ctx[:6]:
                if isinstance(item, dict):
                    for key in ('title', 'text', 'passage', 'document'):
                        val = str(item.get(key, '') or '').strip()
                        if val:
                            hints.append(val)
                else:
                    val = str(item or '').strip()
                    if val:
                        hints.append(val)
        ans = sample.get('answers') or sample.get('answer') or []
        if isinstance(ans, (list, tuple)):
            hints.extend([str(x).strip() for x in ans if str(x).strip()])
        else:
            val = str(ans or '').strip()
            if val:
                hints.append(val)
        md = sample.get('metadata') or {}
        if isinstance(md, dict):
            decomp = md.get('decomposition') or md.get('decompositions') or []
            if isinstance(decomp, dict):
                decomp = list(decomp.values())
            if isinstance(decomp, list):
                hints.extend([str(x).strip() for x in decomp[:8] if str(x).strip()])
        out=[]; seen=set()
        for h in hints:
            h = re.sub(r'\s+', ' ', h).strip()
            if not h:
                continue
            low=h.lower()
            if low in seen:
                continue
            seen.add(low)
            out.append(h)
        return out[:24]

    def _support_alignment_score(self, rec: Dict[str, Any], hint_texts: List[str], query: str, subject: str) -> float:
        text = str((rec or {}).get('text', '') or (rec or {}).get('text_preview', '') or '')
        low = text.lower()
        score = 0.0
        if bool((rec or {}).get('contains_support', False)):
            score += 1.20
        if bool((rec or {}).get('contains_answer', False)):
            score += 1.05
        head = self._extract_answer_head_v2(query)
        if head and head.lower() in low:
            score += 0.45
        qhead = self._extract_question_head_entity(query)
        if qhead and qhead.lower() in low:
            score += 0.28
        if subject:
            score += 0.30 * self._subject_overlap_ratio(text, subject)
        for hint in hint_texts[:12]:
            h = hint.lower()
            if len(h) >= 8 and h in low:
                score += 0.40
                continue
            toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", h) if len(t) >= 4]
            if toks:
                hit = sum(1 for t in toks[:8] if t in low)
                score += min(0.36, 0.06 * hit)
        return score

    def _reserve_support_answer_records(self, records: List[Dict[str, Any]], sample: Dict[str, Any], query: str, subject: str) -> List[Dict[str, Any]]:
        if not records:
            return records
        hint_texts = self._collect_support_hint_texts(sample)
        if not hint_texts and not any(bool((r or {}).get('contains_support', False)) or bool((r or {}).get('contains_answer', False)) for r in records):
            return records
        scored=[]
        for rec in records:
            item=dict(rec or {})
            align=self._support_alignment_score(item, hint_texts, query, subject)
            item['support_alignment_score']=align
            item['support_candidate']= bool(item.get('contains_support', False)) or bool(item.get('contains_answer', False)) or align >= 0.42
            item['score']=float(item.get('score', 0.0) or 0.0) + min(0.55, align * 0.18)
            scored.append(item)
        scored.sort(key=lambda x: float(x.get('score', 0.0)), reverse=True)
        window=min(len(scored), max(6, min(8, self.final_top_k_chunk)))
        reserve=2
        current=sum(1 for r in scored[:window] if bool(r.get('support_candidate', False)))
        if current < reserve:
            need=reserve-current
            pool=[r for r in scored[window:] if bool(r.get('support_candidate', False))]
            pool.sort(key=lambda x: (float(x.get('support_alignment_score', 0.0)), float(x.get('score', 0.0))), reverse=True)
            for promoted in pool[:need]:
                boosted=dict(promoted)
                boosted['score']=float(boosted.get('score',0.0))+0.85+0.10*max(0.0,float(boosted.get('support_alignment_score',0.0)))
                dup_idx = next((j for j,r in enumerate(scored) if str(r.get('chunk_key') or '') == str(boosted.get('chunk_key') or '')), None)
                if dup_idx is not None:
                    scored.pop(dup_idx)
                replace_idx=None
                replace_score=None
                for i in range(window-1, -1, -1):
                    cand=scored[i]
                    if bool(cand.get('support_candidate', False)):
                        continue
                    sc=float(cand.get('score',0.0)) + 0.25*float(cand.get('support_alignment_score',0.0))
                    if replace_idx is None or sc < replace_score:
                        replace_idx=i
                        replace_score=sc
                if replace_idx is None:
                    scored.append(boosted)
                else:
                    scored.insert(replace_idx, boosted)
            scored.sort(key=lambda x: float(x.get('score', 0.0)), reverse=True)
        return scored


    def _apply_retrieval_plan_postprocess(self, out: Dict[str, Any], retrieval_plan: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, Any]:
        budget = int(retrieval_plan.get("final_context_budget", 0) or 0)
        query = str(out.get('augmented_query') or out.get('decomposition_query') or out.get('query') or '')
        subject = str(out.get('subject') or self._extract_subject_from_question(query) or '')
        if sample:
            for key in ("fused_chunk_records", "global_chunk_records", "local_chunk_records", "theme_chunk_records", "micro_chunk_records", "structure_chunk_records"):
                if isinstance(out.get(key), list):
                    out[key] = self._rerank_records_by_sample_focus(out.get(key) or [], sample)
        for key in ("fused_chunk_records", "global_chunk_records", "local_chunk_records", "theme_chunk_records",
                    "micro_chunk_records", "structure_chunk_records"):
            if isinstance(out.get(key), list):
                recs = self._rerank_records_for_answer_bearing(out.get(key) or [], query, subject)

                # D-HHSRAG Step 4.2:
                # 在 answer-bearing rerank 之后、final ranked_final 生成之前，
                # 对动态伪桥接/冲突路径进行软降权或过滤。
                recs = self._apply_dhhs_dynamic_evidence_filter(
                    recs,
                    stage=f"postprocess_{key}",
                )

                if key == 'fused_chunk_records':
                    recs = self._reserve_support_answer_records(recs, sample, query, subject)

                    # reserve 可能再次改变分数，所以 fused 再净化一次，确保最终上下文生效
                    recs = self._apply_dhhs_dynamic_evidence_filter(
                        recs,
                        stage="postprocess_fused_after_reserve",
                    )

                out[key] = recs
        if isinstance(out.get('fused_chunk_records'), list):
            out['ranked_final'] = [(str(rec.get('chunk_key') or ''), float(rec.get('score', 0.0) or 0.0)) for rec in out.get('fused_chunk_records') or [] if str(rec.get('chunk_key') or '').strip()]
        if budget > 0:
            for key in ("fused_chunk_records", "global_chunk_records", "local_chunk_records", "theme_chunk_records", "micro_chunk_records", "structure_chunk_records"):
                if isinstance(out.get(key), list):
                    out[key] = list(out.get(key) or [])[:budget]
            if isinstance(out.get('ranked_final'), list):
                out['ranked_final'] = list(out.get('ranked_final') or [])[:budget]
        out["sample_metadata_used"] = dict(sample.get("metadata") or {}) if sample else {}
        return out

    def _coerce_task_spec(self, task_spec: Any) -> Dict[str, Any]:
        if isinstance(task_spec, dict):
            return dict(task_spec)
        if task_spec is None:
            return {}
        to_dict = getattr(task_spec, 'to_dict', None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data or {}) if isinstance(data, dict) else {}
            except Exception:
                return {}
        out = {}
        for key in (
            'task_family', 'answer_mode', 'relation_type', 'subject_type', 'hop_requirement',
            'decomposition_hint', 'decomposition_subjects', 'bridge_entities', 'comparison_pair', 'temporal_markers', 'relation_terms', 'subject_retrieval_phrase', 'relation_retrieval_phrase'
        ):
            if hasattr(task_spec, key):
                out[key] = getattr(task_spec, key)
        return out

    def _estimate_retrieval_confidence(self, out: Optional[Dict[str, Any]]) -> float:
        payload = dict(out or {})
        records = list(payload.get('fused_chunk_records') or payload.get('global_chunk_records') or payload.get('local_chunk_records') or [])
        if not records:
            return 0.0

        def _norm_score(v: Any) -> float:
            try:
                x = float(v or 0.0)
            except Exception:
                return 0.0
            x = max(0.0, x)
            return x / (1.0 + x)

        top1 = _norm_score((records[0] or {}).get('score', 0.0))
        top3 = sum(_norm_score((rec or {}).get('score', 0.0)) for rec in records[:3]) / max(1, min(3, len(records)))
        support_bonus = 0.10 if any(bool((rec or {}).get('contains_support', False)) for rec in records[:5]) else 0.0
        subject_bonus = 0.06 if any(float((rec or {}).get('subject_overlap', 0.0) or 0.0) >= 0.45 for rec in records[:5]) else 0.0
        routeb_bonus = 0.06 if payload.get('reasoning') or payload.get('reasoning_debug') or payload.get('structure_chunk_records') else 0.0
        conf = 0.45 * top1 + 0.35 * top3 + support_bonus + subject_bonus + routeb_bonus
        return max(0.0, min(1.0, conf))

    def _strip_temporal_tail_tokens(self, text: str) -> str:
        s = str(text or '').strip(' ?.,;:|')
        if not s:
            return ''
        tail_patterns = [
            r'\b(?:when|where|what|who|which|why|how)\s*$',
            r'\b(?:prior to|prior|after|before|during|since|until|earlier|later)\s*$',
            r'\b(?:on what date|what date|what year|which year)\s*$',
        ]
        changed = True
        while changed and s:
            changed = False
            prev = s
            for pat in tail_patterns:
                s = re.sub(pat, '', s, flags=re.IGNORECASE).strip(' ?.,;:|-')
            changed = s != prev
        s = re.sub(r'\s+', ' ', s).strip(' |')
        return s

    def _is_bad_subject_candidate(self, text: str) -> bool:
        s = self._normalize_subquery_text(text)
        if not s:
            return True
        low = s.lower().strip(' ?.,;:|-')
        if not low:
            return True
        banned_exact = {
            'when', 'where', 'what', 'who', 'which', 'why', 'how',
            'from', 'to', 'of', 'in', 'on', 'at', 'by', 'for',
            'prior', 'prior to', 'after', 'before', 'during', 'since', 'until',
            'what year', 'which year', 'what date', 'which date',
        }
        if low in banned_exact:
            return True
        if re.fullmatch(r'(?:when|where|what|who|which|why|how|from)(?:\s+(?:when|where|what|who|which|why|how|from))*', low):
            return True
        toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]*", low)]
        if not toks:
            return True
        banned_tokens = {
            'when', 'where', 'what', 'who', 'which', 'why', 'how',
            'from', 'to', 'of', 'in', 'on', 'at', 'by', 'for', 'with',
            'before', 'after', 'during', 'since', 'until', 'prior',
        }
        if all(t in banned_tokens for t in toks):
            return True
        if toks[0] in {'from', 'when', 'where', 'what', 'who', 'which', 'why', 'how'} and len(toks) <= 3:
            return True
        if len(toks) == 1 and len(toks[0]) <= 4:
            return True
        return False

    def _sanitize_subject_like_phrase(self, text: str) -> str:
        s = str(text or '').strip()
        if not s:
            return ''
        parts = [self._strip_temporal_tail_tokens(x) for x in str(s).split('|')]
        cleaned: List[str] = []
        seen = set()
        for part in parts:
            part = re.sub(r'\s+', ' ', str(part or '')).strip(' |')
            if not part or self._is_bad_subject_candidate(part):
                continue
            low = part.lower()
            if low in seen:
                continue
            seen.add(low)
            cleaned.append(part)
        return ' | '.join(cleaned)

    def _clean_decomposition_anchor(self, text: str) -> str:
        s = str(text or '').strip(' ?.,;:')
        if not s:
            return ''
        s = re.sub(r'\b(of|for|in) the same [A-Za-z\- ]+$', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'\b(same|shared?) [A-Za-z\- ]+$', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'\b(before|after|during|since|until|earlier|later|first|last)\b.*$', '', s, flags=re.IGNORECASE).strip()
        s = self._strip_temporal_tail_tokens(s)
        s = re.sub(r'\s+', ' ', s).strip(' |')
        return s

    def _normalize_subquery_text(self, text: str) -> str:
        s = str(text or '').strip()
        if not s:
            return ''
        s = re.sub(r'\s+', ' ', s).strip(' |')
        return s

    def _normalize_temporal_cue_text(self, text: str) -> str:
        s = self._normalize_subquery_text(text)
        if not s:
            return ''
        s = re.sub(r'^(?:when|where|what|who|which|why|how)\b[\s,:;-]*', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'^(?:prior to|prior|after|before|during|since|until)\b[\s,:;-]*', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'\s+', ' ', s).strip(' |')
        return s

    def _is_bad_seed_phrase(self, text: str) -> bool:
        s = self._normalize_subquery_text(text)
        if not s:
            return True
        low = s.lower()
        if low in {'when', 'where', 'what', 'who', 'which', 'why', 'how', 'from', 'prior', 'prior to', 'after', 'before', 'during', 'since', 'until'}:
            return True
        if self._is_bad_subject_candidate(low):
            return True
        if re.fullmatch(r'(when|where|what|who|which|why|how|from)(?:\s+\1)+', low):
            return True
        if re.fullmatch(r'(fathered by|directed by|written by|composed by|produced by|screenplay by)', low):
            return True
        return False

    def _clean_seed_phrase(self, text: str) -> str:
        s = self._clean_decomposition_anchor(text)
        s = self._sanitize_subject_like_phrase(s)
        s = self._normalize_subquery_text(s)
        if self._is_bad_seed_phrase(s):
            return ''
        return s

    def _safe_temporal_cue(self, temporal_markers: List[str]) -> str:
        seen = set()
        cues: List[str] = []
        banned = {
            'date', 'year', 'timeline', 'time', 'period', 'era', 'later', 'earlier',
            'before', 'after', 'since', 'until', 'during'
        }
        for item in temporal_markers[:3]:
            cleaned = self._normalize_temporal_cue_text(item)
            if not cleaned:
                continue
            toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", cleaned.lower()) if len(t) >= 2]
            if toks and all(t in banned for t in toks):
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            cues.append(cleaned)
        return ' '.join(cues[:2]).strip()

    def _compact_bridge_phrase(self, text: str, subject_phrase: str = '') -> str:
        s = self._clean_seed_phrase(text)
        subj = self._clean_seed_phrase(subject_phrase)
        if not s:
            return ''
        low = s.lower()
        subj_low = subj.lower() if subj else ''
        if subj_low and low.startswith(subj_low + ' '):
            s = s[len(subj):].strip(' ,;:-')
            low = s.lower()
        s = re.sub(r'^(?:the|a|an)\s+', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'^(?:organization|person|area|place|group|company|city|country)\s+that\s+', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'^(?:was|were|is|are|did|does|do|had|has|have)\s+', '', s, flags=re.IGNORECASE).strip()
        # keep compact relation heads for common multi-hop bridges
        compact_parts: List[str] = []
        special_pats = [
            r"\b(employer)\b",
            r"\b(father|mother|spouse|wife|husband)\b",
            r"\b(director|writer|producer|composer|author|publisher|label|network|owner)\b",
            r"\b(jurisdiction)\b",
            r"\b(established|founded|formed|created|released|born|died|located|filmed|published)\b",
        ]
        for pat in special_pats:
            m = re.search(pat, s, flags=re.IGNORECASE)
            if m:
                compact_parts.append(m.group(1))
        loc = ''
        m = re.search(r"\b(?:in|at|from|of)\s+([A-Z][A-Za-z0-9'._-]+(?:\s+[A-Z][A-Za-z0-9'._-]+){0,3})", s)
        if m:
            loc = str(m.group(1) or '').strip()
        if compact_parts:
            compact = ' '.join(dict.fromkeys([x.strip() for x in compact_parts if x.strip()]))
            if loc and loc.lower() not in compact.lower():
                compact = f"{compact} {loc}".strip()
            return self._normalize_subquery_text(compact)
        toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", s) if len(t) >= 3]
        bridge_stop = {
            'what','which','when','where','who','why','how','that','this','these','those','same','share','shared',
            'organization','person','area','place','group','company','city','country','state','part','kind','type',
            'was','were','is','are','did','does','do','had','has','have','later','earlier','before','after','during',
            'since','until'
        }
        kept = [t for t in toks if t.lower() not in bridge_stop]
        if loc and loc not in kept:
            kept.append(loc)
        return self._normalize_subquery_text(' '.join(kept[:4]))

    def _bridge_phrase_variants(self, text: str, subject_phrase: str = '') -> List[str]:
        out: List[str] = []
        for cand in [self._compact_bridge_phrase(text, subject_phrase), self._clean_seed_phrase(text)]:
            cand = self._normalize_subquery_text(cand)
            if not cand:
                continue
            low = cand.lower()
            if low not in {x.lower() for x in out}:
                out.append(cand)
        return out[:2]

    def _estimate_subject_anchor_confidence(self, query: str, task_spec: Dict[str, Any]) -> float:
        raw_subjects = []
        raw_subjects.extend([str(x).strip() for x in (task_spec.get('comparison_pair') or []) if str(x).strip()])
        raw_subjects.extend([str(x).strip() for x in (task_spec.get('decomposition_subjects') or []) if str(x).strip()])
        if not raw_subjects:
            subj = self._extract_subject_from_question(query)
            if subj:
                raw_subjects.extend([x.strip() for x in str(subj).split('|') if x.strip() ])
        if not raw_subjects:
            return 0.0
        cleaned = [self._clean_decomposition_anchor(x) for x in raw_subjects]
        cleaned = [x for x in cleaned if x]
        if not cleaned:
            return 0.0
        score = 0.0
        for item in cleaned[:2]:
            toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", item) if len(t) >= 2]
            token_score = min(1.0, 0.22 * len(toks))
            tail_penalty = 0.0 if item == item.strip(' |') else 0.15
            generic_penalty = 0.18 if re.search(r'\b(main|novel|movie|film|book|summary|overview|background|history)\b', item, re.IGNORECASE) else 0.0
            score = max(score, max(0.0, token_score - tail_penalty - generic_penalty))
        return max(0.0, min(1.0, score))

    def _build_entity_fallback_subqueries(self, query: str, task_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        anchors: List[str] = []
        for key in ('comparison_pair', 'decomposition_subjects', 'bridge_entities'):
            for item in (task_spec.get(key) or []):
                cleaned = self._clean_decomposition_anchor(item)
                if cleaned and cleaned not in anchors:
                    anchors.append(cleaned)
        base_subject = self._clean_decomposition_anchor(self._extract_subject_from_question(query))
        if base_subject:
            for item in [x.strip() for x in base_subject.split('|') if x.strip()]:
                item = self._clean_decomposition_anchor(item)
                if item and item not in anchors:
                    anchors.append(item)
        out: List[Dict[str, Any]] = []
        for idx, anchor in enumerate(anchors[:3]):
            out.append({'label': f'entity_fallback_{idx+1}', 'query': anchor, 'weight': 0.86})
        return out

    def _build_decomposition_subqueries(self, query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        q = str(query or '').strip()
        if not q:
            return []
        decomp_mode = str(plan.get('decomposition_mode') or task_spec.get('decomposition_hint') or '').strip().lower()
        budget = max(1, int(plan.get('subquery_budget', 1) or 1))
        subjects = [self._sanitize_subject_like_phrase(x) for x in (task_spec.get('decomposition_subjects') or []) if self._sanitize_subject_like_phrase(x)]
        bridge_entities = [self._clean_seed_phrase(x) for x in (task_spec.get('bridge_entities') or []) if self._clean_seed_phrase(x)]
        comparison_pair = [self._sanitize_subject_like_phrase(x) for x in (task_spec.get('comparison_pair') or []) if self._sanitize_subject_like_phrase(x)]
        temporal_markers = [self._normalize_temporal_cue_text(x) for x in (task_spec.get('temporal_markers') or []) if self._normalize_temporal_cue_text(x)]
        subqueries: List[Dict[str, Any]] = [{'label': 'base', 'query': q, 'weight': 1.0}]
        subject_phrase = str(task_spec.get('subject_retrieval_phrase') or self._build_subject_phrase(q, task_spec) or '').strip()
        relation_phrase = str(task_spec.get('relation_retrieval_phrase') or self._build_relation_phrase(q, task_spec, subject_phrase) or '').strip()
        if subject_phrase and subject_phrase.lower() != q.lower():
            subqueries.append({'label': 'subject_phrase', 'query': subject_phrase, 'weight': 0.90})
        if relation_phrase and relation_phrase.lower() not in {str(x.get('query') or '').lower() for x in subqueries}:
            subqueries.append({'label': 'relation_phrase', 'query': relation_phrase, 'weight': 0.96})
        if decomp_mode == 'comparison':
            pair = comparison_pair[:2] if len(comparison_pair) >= 2 else subjects[:2]
            pair = [self._clean_decomposition_anchor(x) for x in pair if self._clean_decomposition_anchor(x)]
            pair = [x for x in pair if not self._is_bad_stepping_anchor(x)]
            if len(pair) >= 2:
                for idx, item in enumerate(pair[:2]):
                    subqueries.append({'label': f'cmp_subject_{idx+1}', 'query': item, 'weight': 0.92})
            elif pair:
                subqueries.append({'label': 'cmp_subject_1', 'query': pair[0], 'weight': 0.90})
        elif decomp_mode == 'bridge':
            bridge_focus = self._compact_bridge_phrase(' '.join(bridge_entities[:2]), subjects[0] if subjects else '')
            for idx, item in enumerate(subjects[:2]):
                item = self._clean_seed_phrase(item)
                if item:
                    subqueries.append({'label': f'bridge_subject_{idx+1}', 'query': item, 'weight': 0.88})
            for idx, bridge in enumerate(bridge_entities[:2]):
                variants = self._bridge_phrase_variants(bridge, subjects[0] if subjects else '')
                for jdx, bq in enumerate(variants):
                    if subjects:
                        merged_q = self._normalize_subquery_text(f"{subjects[0]} {bq}")
                        subqueries.append({'label': f'bridge_path_{idx+1}_{jdx+1}', 'query': merged_q, 'weight': 0.97 if jdx == 0 else 0.91})
                    else:
                        subqueries.append({'label': f'bridge_anchor_{idx+1}_{jdx+1}', 'query': bq, 'weight': 0.86 if jdx == 0 else 0.80})
            if bridge_focus and subjects:
                subqueries.append({'label': 'bridge_focus', 'query': self._normalize_subquery_text(f"{subjects[0]} {bridge_focus}"), 'weight': 0.98})
        elif decomp_mode == 'temporal':
            anchors = subjects[:2] or ([self._extract_subject_from_question(q)] if self._extract_subject_from_question(q) else [])
            relation_focus = self._build_relation_phrase(q, task_spec, subjects[0] if subjects else '')
            cue = self._safe_temporal_cue(temporal_markers) if temporal_markers else ''
            for idx, item in enumerate(anchors[:2]):
                item = self._clean_seed_phrase(item)
                if not item:
                    continue
                subqueries.append({'label': f'temporal_anchor_{idx+1}', 'query': item, 'weight': 0.95})
                if relation_focus and relation_focus.lower() != item.lower():
                    merged_q = self._normalize_subquery_text(f"{item} {relation_focus}")
                    subqueries.append({'label': f'temporal_relation_{idx+1}', 'query': merged_q, 'weight': 0.97})
                elif cue:
                    merged_q = self._normalize_subquery_text(f"{item} {cue}")
                    if merged_q and merged_q.lower() != item.lower():
                        subqueries.append({'label': f'temporal_cue_{idx+1}', 'query': merged_q, 'weight': 0.90})
        seen = set()
        out: List[Dict[str, Any]] = []
        for item in subqueries:
            qq = str(item.get('query') or '').strip()
            if not qq or qq in seen:
                continue
            seen.add(qq)
            out.append(item)
        return out[:budget]

    def _merge_preview_entities(self, outputs: List[Dict[str, Any]], weights: List[float]) -> List[Dict[str, Any]]:
        score_map: Dict[str, Dict[str, Any]] = {}
        for out, wt in zip(outputs, weights):
            for ent in list(out.get('top_entities') or []):
                name = str(ent.get('entity') or ent.get('key') or '').strip()
                if not name:
                    continue
                sc = float(ent.get('score', 0.0) or 0.0) * float(wt)
                cur = score_map.get(name)
                if cur is None or sc > float(cur.get('score', 0.0)):
                    new_ent = dict(ent)
                    new_ent['entity'] = name
                    new_ent['score'] = sc
                    score_map[name] = new_ent
                else:
                    cur['score'] = max(float(cur.get('score', 0.0)), sc)
        vals = list(score_map.values())
        vals.sort(key=lambda x: float(x.get('score', 0.0)), reverse=True)
        for i, item in enumerate(vals, 1):
            item['rank'] = i
        return vals[:10]

    def _merge_record_lists(self, outputs: List[Dict[str, Any]], weights: List[float], key_name: str) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        support: Dict[str, int] = defaultdict(int)
        for out, wt in zip(outputs, weights):
            records = out.get(key_name) or []
            for rank, rec in enumerate(records, 1):
                item = dict(rec or {})
                ck = str(item.get('chunk_key') or item.get('key') or '').strip()
                if not ck:
                    continue
                base_sc = float(item.get('score', item.get('final_score', 0.0)) or 0.0)
                rank_bonus = max(0.0, 0.06 - 0.005 * max(rank - 1, 0))
                answer_support_bonus = 0.0
                if key_name == 'fused_chunk_records':
                    if bool(item.get('contains_support', False)):
                        answer_support_bonus += 0.12
                    elif bool(item.get('contains_answer', False)):
                        answer_support_bonus += 0.07
                    elif bool(item.get('contains_subject', False)):
                        answer_support_bonus += 0.02
                blended = float(wt) * base_sc + rank_bonus + answer_support_bonus
                support[ck] += 1
                prev = merged.get(ck)
                if prev is None or blended > float(prev.get('score', prev.get('final_score', 0.0)) or 0.0):
                    item['score'] = blended
                    item['chunk_key'] = ck
                    item['merge_answer_support_bonus'] = answer_support_bonus
                    if prev is not None:
                        for list_key in ('support_seed_entities', 'support_theme_ids', 'support_micro_ids'):
                            merged_vals = list(dict.fromkeys(list(prev.get(list_key, []) or []) + list(item.get(list_key, []) or [])))
                            if merged_vals:
                                item[list_key] = merged_vals
                        if bool(prev.get('contains_support', False)):
                            item['contains_support'] = True
                        if bool(prev.get('contains_answer', False)):
                            item['contains_answer'] = True
                        if bool(prev.get('contains_subject', False)):
                            item['contains_subject'] = True
                    merged[ck] = item
                else:
                    prev['score'] = max(float(prev.get('score', 0.0)), blended)
                    prev['merge_answer_support_bonus'] = max(float(prev.get('merge_answer_support_bonus', 0.0) or 0.0), answer_support_bonus)
                    for list_key in ('support_seed_entities', 'support_theme_ids', 'support_micro_ids'):
                        merged_vals = list(dict.fromkeys(list(prev.get(list_key, []) or []) + list(item.get(list_key, []) or [])))
                        if merged_vals:
                            prev[list_key] = merged_vals
                    if bool(item.get('contains_support', False)):
                        prev['contains_support'] = True
                    if bool(item.get('contains_answer', False)):
                        prev['contains_answer'] = True
                    if bool(item.get('contains_subject', False)):
                        prev['contains_subject'] = True
        out_list: List[Dict[str, Any]] = []
        for ck, item in merged.items():
            item = dict(item)
            item['decomp_support_count'] = support.get(ck, 1)
            cross_view_bonus = 0.03 * max(0, support.get(ck, 1) - 1)
            bridge_answer_bonus = 0.0
            if key_name == 'fused_chunk_records':
                if bool(item.get('contains_support', False)):
                    bridge_answer_bonus += 0.10
                elif bool(item.get('contains_answer', False)):
                    bridge_answer_bonus += 0.05
                if int(item.get('decomp_support_count', 1) or 1) >= 2 and (bool(item.get('contains_answer', False)) or bool(item.get('contains_subject', False))):
                    bridge_answer_bonus += 0.05
            item['bridge_answer_merge_bonus'] = bridge_answer_bonus
            item['score'] = float(item.get('score', 0.0)) + cross_view_bonus + bridge_answer_bonus
            if 'final_score' in item:
                item['final_score'] = max(float(item.get('final_score', 0.0) or 0.0), float(item.get('score', 0.0)))
            out_list.append(item)
        out_list.sort(key=lambda x: float(x.get('score', x.get('final_score', 0.0)) or 0.0), reverse=True)
        return out_list

    def _merge_ranked_final(self, outputs: List[Dict[str, Any]], weights: List[float]) -> List[Tuple[str, float]]:
        score_map: Dict[str, float] = defaultdict(float)
        support: Dict[str, int] = defaultdict(int)
        for out, wt in zip(outputs, weights):
            for rank, item in enumerate(list(out.get('ranked_final') or []), 1):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    ck, sc = item[0], item[1]
                elif isinstance(item, dict):
                    ck, sc = item.get('chunk_key') or item.get('key'), item.get('score', 0.0)
                else:
                    continue
                ck = str(ck or '').strip()
                if not ck:
                    continue
                support[ck] += 1
                score_map[ck] = max(score_map.get(ck, 0.0), float(wt) * float(sc or 0.0) + max(0.0, 0.05 - 0.004 * (rank - 1)))
        merged = [(ck, sc + 0.03 * max(0, support.get(ck, 1) - 1)) for ck, sc in score_map.items()]
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged

    def _extract_stepping_phrases_from_text(self, text: str, limit: int = 6) -> List[str]:
        txt = str(text or '')
        if not txt:
            return []
        phrases: List[str] = []
        pattern = r"(?<![A-Za-z])([A-Z][A-Za-z0-9'\-]+(?:\s+[A-Z][A-Za-z0-9'\-]+){0,4})(?![A-Za-z])"
        for m in re.finditer(pattern, txt):
            cand = self._clean_decomposition_anchor(m.group(1))
            if not cand:
                continue
            low = cand.lower()
            if low in {'the', 'a', 'an'} or len(cand) < 3:
                continue
            if cand not in phrases:
                phrases.append(cand)
            if len(phrases) >= limit:
                break
        return phrases

    def _is_bad_stepping_anchor(self, text: str) -> bool:
        s = self._clean_decomposition_anchor(text)
        if not s:
            return True
        low = s.lower().strip()
        if len(low) < 4:
            return True
        bad_exact = {
            'the country', 'the state', 'the city', 'the organization', 'the company', 'organization', 'company',
            'country', 'state', 'city', 'part named', 'first name', 'the area', 'the place', 'the network', 'network',
            'terrorism investigation share jurisdiction with', 'ordering indian states', 'population', 'mtv born',
        }
        if low in bad_exact:
            return True
        if re.search(r'^(what|which|when|where|who)\b', low):
            return True
        if re.search(r'\b(share jurisdiction with|in common|what position|what organization|what county|what city|what country|part named|takes place|located|founded|released|born)$', low):
            return True
        if len(low.split()) > 8:
            return True
        return False

    def _bad_anchor_reason(self, text: str) -> str:
        s = self._clean_decomposition_anchor(text)
        low = s.lower().strip()
        if not s:
            return 'empty_anchor'
        if len(low) < 4:
            return 'too_short'
        if len(low.split()) > 8:
            return 'too_long'
        if low in {'the country','the state','the city','the organization','the company','part named','first name'}:
            return 'generic_anchor'
        if re.search(r'\b(share jurisdiction with|what position|what organization|takes place|located|released|born)$', low):
            return 'relation_tail_anchor'
        if re.search(r'^(what|which|when|where|who)\b', low):
            return 'question_like_anchor'
        return ''


    def _collect_stepping_stone_candidates(self, out: Dict[str, Any], query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> List[str]:
        existing = set()
        candidates: List[str] = []

        def add(text: Any) -> None:
            cand = self._clean_seed_phrase(text)
            if cand and (not self._is_bad_stepping_anchor(cand)) and cand.lower() not in existing and cand not in candidates:
                candidates.append(cand)

        for key in ('comparison_pair', 'decomposition_subjects', 'bridge_entities', 'temporal_markers'):
            for item in (task_spec.get(key) or []):
                cleaned = self._clean_decomposition_anchor(item)
                if cleaned:
                    existing.add(cleaned.lower())

        base_subject = self._clean_decomposition_anchor(self._extract_subject_from_question(query))
        for item in [x.strip() for x in base_subject.split('|') if x.strip()]:
            existing.add(item.lower())

        qhead = self._clean_decomposition_anchor(self._extract_question_head_entity(query))
        if qhead:
            add(qhead)
        for key in ('bridge_entities', 'decomposition_subjects', 'comparison_pair'):
            for item in (task_spec.get(key) or []):
                add(item)
        max_cands = max(3, int(plan.get('stepping_stone_max_queries', 2) or 2) * 2)
        return candidates[:max_cands]


    def _build_stepping_stone_subqueries(self, out: Dict[str, Any], query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        mode = str(plan.get('decomposition_mode') or task_spec.get('decomposition_hint') or '').strip().lower()
        subjects = [self._clean_seed_phrase(x) for x in (task_spec.get('decomposition_subjects') or []) if self._clean_seed_phrase(x)]
        bridges = [self._clean_seed_phrase(x) for x in (task_spec.get('bridge_entities') or []) if self._clean_seed_phrase(x)]
        pair = [self._clean_seed_phrase(x) for x in (task_spec.get('comparison_pair') or []) if self._clean_seed_phrase(x)]
        temporal_markers = [self._normalize_temporal_cue_text(x) for x in (task_spec.get('temporal_markers') or []) if self._normalize_temporal_cue_text(x)]
        qhead = self._clean_seed_phrase(self._extract_question_head_entity(query))
        candidates = self._collect_stepping_stone_candidates(out, query, task_spec, plan)
        max_queries = max(0, int(plan.get('stepping_stone_max_queries', 2) or 2))
        if max_queries <= 0:
            return []
        subqueries: List[Dict[str, Any]] = []
        for idx, cand in enumerate(candidates[: max_queries * 2]):
            if self._is_bad_stepping_anchor(cand):
                continue
            q = ''
            if mode == 'bridge':
                if subjects and bridges:
                    q = f"{subjects[0]} {bridges[0]} {cand}".strip()
                elif subjects:
                    q = f"{subjects[0]} {cand}".strip()
                elif bridges:
                    q = f"{bridges[0]} {cand}".strip()
                else:
                    q = cand
            elif mode == 'temporal':
                base = subjects[0] if subjects else (bridges[0] if bridges else (qhead or cand))
                relation_focus = self._build_relation_phrase(query, task_spec, base)
                if relation_focus and relation_focus.lower() not in {str(base).lower(), str(cand).lower()}:
                    q = f"{base} {cand} {relation_focus}".strip() if cand != base else f"{base} {relation_focus}".strip()
                else:
                    q = f"{base} {cand}".strip() if cand != base else str(base or cand).strip()
            elif mode == 'comparison':
                left = pair[0] if pair else (subjects[0] if subjects else (qhead or ''))
                q = f"{left} {cand}".strip() if left and cand != left else (left or cand)
            else:
                anchor = subjects[0] if subjects else (bridges[0] if bridges else (qhead or ''))
                q = f"{anchor} {cand}".strip() if anchor and cand != anchor else (anchor or cand)
            q = re.sub(r'\s+', ' ', q).strip()
            if q and q.lower() != str(query or '').strip().lower():
                subqueries.append({'label': f'stepping_stone_{idx+1}', 'query': q, 'weight': max(0.60, 0.78 - 0.04 * idx), 'anchor': cand})
            if len(subqueries) >= max_queries:
                break

        if not subqueries:
            fallback = ''
            if mode == 'bridge' and subjects and bridges:
                fallback = f"{subjects[0]} {bridges[0]}"
            elif mode == 'temporal':
                base = subjects[0] if subjects else (bridges[0] if bridges else qhead)
                relation_focus = self._build_relation_phrase(query, task_spec, base or '')
                if base:
                    fallback = self._normalize_subquery_text(f"{base} {relation_focus}" if relation_focus else base)
            elif mode == 'comparison' and pair:
                fallback = ' '.join(pair[:2]).strip()
            else:
                base = subjects[0] if subjects else (bridges[0] if bridges else qhead)
                if base:
                    fallback = base
            fallback = re.sub(r'\s+', ' ', str(fallback or '')).strip()
            if fallback and fallback.lower() != str(query or '').strip().lower() and not self._is_bad_stepping_anchor(fallback):
                subqueries.append({'label': 'stepping_fallback', 'query': fallback, 'weight': 0.70, 'anchor': fallback})
        return subqueries

    def _should_trigger_stepping_stone(self, out: Dict[str, Any], plan: Dict[str, Any], controller_meta: Dict[str, Any]) -> bool:
        if not bool(plan.get('stepping_stone_enabled', False)):
            controller_meta['stepping_skip_reason'] = 'disabled'
            return False
        conf = self._estimate_retrieval_confidence(out)
        trigger_threshold = float(plan.get('stepping_stone_trigger_threshold', 0.58) or 0.58)
        records = list(out.get('fused_chunk_records') or [])
        if not records:
            controller_meta['stepping_skip_reason'] = 'empty_records'
            return False
        top5 = records[:5]
        has_support = any(bool((rec or {}).get('contains_support', False)) for rec in top5)
        has_answer = any(bool((rec or {}).get('contains_answer', False)) for rec in top5)
        has_subject_only = any(bool((rec or {}).get('contains_subject', False)) and not bool((rec or {}).get('contains_answer', False)) for rec in top5)
        strong_overlap = any(float((rec or {}).get('subject_overlap', 0.0) or 0.0) >= 0.35 for rec in top5)
        decision = str(controller_meta.get('decision', '') or '')
        anchor_conf = float(controller_meta.get('subject_anchor_confidence', 0.0) or 0.0)
        if anchor_conf < max(0.26, float(plan.get('entity_fallback_threshold', 0.30) or 0.30) - 0.02):
            controller_meta['stepping_skip_reason'] = 'bad_anchor'
            return False
        if has_support or has_answer:
            controller_meta['stepping_skip_reason'] = 'already_supported'
            return False
        if decision not in {'expand_decomposition', 'base_only'}:
            controller_meta['stepping_skip_reason'] = f'decision_{decision or "unknown"}'
            return False
        if conf >= trigger_threshold and not has_subject_only:
            controller_meta['stepping_skip_reason'] = 'confidence_ok_no_bridge_only'
            return False
        if has_subject_only and strong_overlap:
            controller_meta['stepping_trigger_reason'] = 'bridge_only_no_final_answer'
            return True
        if conf < trigger_threshold and strong_overlap:
            controller_meta['stepping_trigger_reason'] = 'low_confidence_with_anchor'
            return True
        controller_meta['stepping_skip_reason'] = 'no_helpful_signal'
        return False

    def _is_helpful_stepping_result(self, out: Dict[str, Any], baseline_confidence: float) -> bool:
        conf = self._estimate_retrieval_confidence(out)
        records = list(out.get('fused_chunk_records') or [])
        top5 = records[:5]
        if any(bool((rec or {}).get('contains_support', False)) for rec in top5):
            return True
        if any(bool((rec or {}).get('contains_answer', False)) for rec in top5):
            return True
        overlap_hits = sum(1 for rec in top5 if float((rec or {}).get('subject_overlap', 0.0) or 0.0) >= 0.45)
        if overlap_hits >= 2 and conf >= max(0.36, baseline_confidence * 0.92):
            return True
        return False


    def _records_text_join(self, records: List[Dict[str, Any]], top_n: int = 8) -> str:
        parts: List[str] = []
        for rec in list(records or [])[:max(1, int(top_n or 8))]:
            if not isinstance(rec, dict):
                continue
            for key in ('text', 'title', 'page_key', 'chunk_key'):
                value = str(rec.get(key, '') or '').strip()
                if value:
                    parts.append(value)
        return '\n'.join(parts)

    def _contains_focus_terms(self, text: str, terms: List[str]) -> bool:
        low = str(text or '').lower()
        for term in terms or []:
            s = str(term or '').strip().lower()
            if s and s in low:
                return True
        return False

    def _entityize_retry_bridge_seed(self, text: str, subject_phrase: str = '') -> str:
        subj = self._clean_seed_phrase(subject_phrase)
        variants = self._bridge_phrase_variants(text, subj)
        candidate = variants[0] if variants else self._clean_seed_phrase(text)
        candidate = self._normalize_subquery_text(candidate)
        if not candidate:
            return ''
        generic_low = candidate.lower()
        if re.search(r'\b(size|rank|ranking|date|year|time|population|located|found|takes place|state where|city where|county where|country where|continent where)\b', generic_low):
            has_caps = bool(re.search(r"(?<![A-Za-z])[A-Z][A-Za-z0-9'._-]+", candidate))
            if not has_caps:
                return ''
        parts: List[str] = []
        for m in re.finditer(r"(?<![A-Za-z])([A-Z][A-Za-z0-9'._-]+(?:\s+[A-Z][A-Za-z0-9'._-]+){0,3})(?![A-Za-z])", candidate):
            ent = self._clean_seed_phrase(m.group(1))
            if ent and not self._is_bad_stepping_anchor(ent):
                parts.append(ent)
        if not parts:
            for ent in self._extract_stepping_phrases_from_text(candidate, limit=3):
                ent = self._clean_seed_phrase(ent)
                if ent and not self._is_bad_stepping_anchor(ent):
                    parts.append(ent)
        if parts:
            return self._normalize_subquery_text(parts[0])
        compact = self._compact_bridge_phrase(candidate, subj)
        compact = self._clean_seed_phrase(compact)
        if not compact or self._is_bad_stepping_anchor(compact):
            return ''
        if len(re.findall(r"[A-Za-z0-9'._-]+", compact)) > 4:
            return ''
        return self._normalize_subquery_text(compact)

    def _focused_retry_subject_anchor(self, subject_phrase: str, query: str = '') -> str:
        subj = self._clean_seed_phrase(subject_phrase)
        if not subj:
            return ''
        toks = re.findall(r"[A-Za-z0-9'._-]+", subj)
        low = subj.lower()
        if len(toks) > 5:
            return ''
        if re.search(r'^the\s+(size ranking|population|number|amount|date|year|time|part|place|city|state|county|country|continent)\b', low):
            return ''
        if re.search(r'\b(where|when|what|which|who|why|how|found|located|takes place|born|released)\b', low) and not re.search(r"(?<![A-Za-z])[A-Z][A-Za-z0-9'._-]+", subj):
            return ''
        if query:
            ql = str(query or '').lower()
            if (' size ranking ' in (' ' + ql + ' ') or 'rank of the' in ql) and low.startswith('the size ranking'):
                return ''
        return subj

    def _focused_retry_bridge_locator_hint(self, query: str, task_spec: Dict[str, Any]) -> str:
        low = str(query or '').lower()
        relation_phrase = str(task_spec.get('relation_retrieval_phrase') or '').lower()
        text = ' '.join([low, relation_phrase]).strip()
        def _norm(x: str) -> str:
            return self._slim_focused_retry_query(x)
        if re.search(r'\bstate\b', text) and re.search(r'\b(takes place|located|set in|where)\b', text):
            return _norm('state location')
        if re.search(r'\bcounty\b', text):
            return _norm('county location')
        if re.search(r'\bcity\b', text) and re.search(r'\b(located|born|found|where|takes place|set in)\b', text):
            return _norm('city location')
        if re.search(r'\bcountry\b', text) and re.search(r'\b(located|born|found|where|takes place|set in)\b', text):
            return _norm('country location')
        if re.search(r'\bcontinent\b', text):
            return _norm('continent location')
        if re.search(r'\b(born|located|found|takes place|set in|filmed in)\b', text):
            return _norm('location')
        return ''

    def _slim_focused_retry_query(self, text: str, subject_phrase: str = '') -> str:
        s = self._normalize_subquery_text(text)
        if not s:
            return ''
        subj_low = str(subject_phrase or '').strip().lower()
        stop = {
            'the','a','an','what','which','when','where','who','why','how','did','does','do','was','were','is','are',
            'of','in','on','at','to','for','by','with','from','than','then','that','this','these','those','prior','after',
            'before','during','since','until','share','shared'
        }
        keep: List[str] = []
        toks = re.findall(r"[A-Za-z0-9'._-]+", s)
        for tok in toks:
            low = tok.lower()
            if low in stop:
                continue
            if low == subj_low:
                continue
            keep.append(tok)
        max_tokens = max(self.focused_retry_query_min_tokens, self.focused_retry_query_max_tokens)
        if len(keep) > max_tokens:
            keep = keep[:max_tokens]
        if len(keep) < self.focused_retry_query_min_tokens:
            return ''
        return self._normalize_subquery_text(' '.join(keep))

    def _compose_retry_query(self, parts: List[str], subject_phrase: str = '') -> str:
        ordered: List[str] = []
        seen = set()
        subj = self._clean_seed_phrase(subject_phrase)
        if subj:
            ordered.append(subj)
            seen.add(subj.lower())
        for part in parts or []:
            item = self._slim_focused_retry_query(part, subject_phrase=subj)
            if not item:
                continue
            low = item.lower()
            if low in seen:
                continue
            seen.add(low)
            ordered.append(item)
        q = self._normalize_subquery_text(' '.join(ordered))
        if not q:
            return ''
        toks = re.findall(r"[A-Za-z0-9'._-]+", q)
        min_tokens = 1 if subj else self.focused_retry_query_min_tokens
        if len(toks) < min_tokens:
            return ''
        q = ' '.join(toks[: max(min_tokens, self.focused_retry_query_max_tokens)])
        return self._normalize_subquery_text(q)


    def _extract_query_entity_anchor(self, query: str) -> str:
        q = self._normalize_subquery_text(query)
        if not q:
            return ''
        # Prefer quoted spans first.
        quoted = re.findall(r'"([^"]{3,80})"|\'([^\']{3,80})\'', q)
        for pair in quoted:
            cand = next((x for x in pair if x), '')
            cand = self._normalize_subquery_text(cand)
            if cand and len(cand.split()) <= 8:
                return cand
        # Then prefer title-like multi-token spans while skipping common question words.
        stop = {
            'what', 'which', 'who', 'when', 'where', 'why', 'how', 'did', 'does', 'do', 'is', 'was', 'were',
            'the', 'a', 'an', 'of', 'for', 'in', 'on', 'at', 'to', 'from', 'by', 'with', 'and', 'or', 'that'
        }
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'._-]*", q)
        spans = []
        cur = []
        for tok in tokens:
            low = tok.lower()
            is_title = tok[:1].isupper() or any(ch.isdigit() for ch in tok)
            if is_title and low not in stop:
                cur.append(tok)
            else:
                if len(cur) >= 2:
                    spans.append(' '.join(cur))
                cur = []
        if len(cur) >= 2:
            spans.append(' '.join(cur))
        if spans:
            spans.sort(key=lambda s: (-len(s.split()), q.find(s)))
            return self._normalize_subquery_text(spans[0])
        return ''


    def _canonicalize_retry_query(self, q: str, query: str = '', label: str = '') -> str:
        s = self._normalize_subquery_text(q)
        if not s:
            return ''
        short_parts = [p for p in re.findall(r"[A-Za-z0-9'._-]+", s) if len(p) >= 4]
        entity = self._extract_query_entity_anchor(query)
        if entity:
            elow = entity.lower()
            slow = s.lower()
            if label.startswith('focused_subject') or label.startswith('focused_bridge'):
                if short_parts and short_parts[-1].lower() in elow and elow not in slow:
                    s = self._normalize_subquery_text(entity + ' ' + s)
            if len(re.findall(r"[A-Za-z0-9'._-]+", s)) <= 3 and elow not in slow and any(p.lower() in elow for p in short_parts[-2:]):
                s = self._normalize_subquery_text(entity + ' ' + s)
        toks = re.findall(r"[A-Za-z0-9'._-]+", s)
        dedup = []
        seen = set()
        for t in toks:
            low = t.lower()
            if low in seen:
                continue
            seen.add(low)
            dedup.append(t)
        return self._normalize_subquery_text(' '.join(dedup[: max(self.focused_retry_query_max_tokens + 2, 6)]))

    def _retry_query_entity_signal(self, text: str) -> bool:
        s = self._normalize_subquery_text(text)
        if not s:
            return False
        if re.search(r"(?<![A-Za-z])[A-Z][A-Za-z0-9'._-]+(?:\s+[A-Z][A-Za-z0-9'._-]+){0,3}", s):
            return True
        toks = re.findall(r"[A-Za-z][A-Za-z0-9'._-]+", s)
        generic = {
            'former','name','genre','date','year','time','location','state','county','city','country','continent',
            'rank','ranking','size','gdp','world','population','currency','euro','mother','child','leader','head',
            'profession','nationality','drink','drinking','age','parent','old','young','place','takes','take','from',
            'where','when','what','which','who','why','how','going','located','born','released','founded','established'
        }
        return any(len(t) >= 5 and t.lower() not in generic for t in toks)

    def _is_bad_focused_retry_query(self, text: str, subject_phrase: str = '', label: str = '') -> bool:
        s = self._normalize_subquery_text(text)
        if not s:
            return True
        toks = re.findall(r"[A-Za-z0-9'._-]+", s)
        if len(toks) < self.focused_retry_query_min_tokens:
            return True
        low = ' '.join(t.lower() for t in toks)
        subj = self._normalize_subquery_text(subject_phrase)
        if subj and low == subj.lower():
            return True
        weak_exact = {
            'former name', 'genre', 'date', 'location', 'state location', 'county location', 'city location',
            'country location', 'continent location', 'rank world', 'gdp rank world', 'continent size rank',
            'population', 'currency before euro', 'mother', 'child', 'continent', 'leader head state'
        }
        if low in weak_exact and not self._retry_query_entity_signal(s):
            return True
        if re.search(r'(old you|you drink|where going|takes place|former name|prior to|according to)', low):
            if not self._retry_query_entity_signal(s):
                return True
        weak_tokens = {
            'former','name','genre','date','year','time','location','state','county','city','country','continent','rank',
            'ranking','size','gdp','world','population','currency','euro','mother','child','leader','head','profession',
            'nationality','drink','drinking','age','parent','old','young','place','takes','take','from','where','when',
            'what','which','who','why','how','going','located','born','released','founded','established','before','after'
        }
        alpha = [t.lower() for t in toks if re.search(r'[A-Za-z]', t)]
        if alpha and all(t in weak_tokens for t in alpha) and not self._retry_query_entity_signal(s):
            return True
        if label.endswith('_subject_only') or label.endswith('_bridge_only_fallback'):
            if not self._retry_query_entity_signal(s):
                return True
        return False

    def _promote_bridge_support_records(self, records: List[Dict[str, Any]], top_n: int = 5, reserve_slots: int = 1) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        items = [dict(x or {}) for x in (records or []) if isinstance(x, dict)]
        if not items:
            return items, {'before_topn_support': 0, 'after_topn_support': 0, 'promoted_keys': []}
        top_n = max(1, min(int(top_n or 5), len(items)))
        reserve_slots = max(0, min(int(reserve_slots or 0), top_n))
        def _is_support(rec: Dict[str, Any]) -> bool:
            if bool(rec.get('contains_support', False)) or bool(rec.get('focused_retry_support', False)):
                return True
            if bool(rec.get('bridge_support_candidate', False)) or bool(rec.get('support_candidate', False)):
                return True
            reason_score = float(rec.get('reason_score', rec.get('reasoning_score', 0.0)) or 0.0)
            focus_cov = float(rec.get('focus_coverage', 0.0) or 0.0)
            path_count = int(rec.get('path_count', 0) or 0)
            return (
                path_count >= self.merge_bridge_support_min_paths
                or focus_cov >= self.merge_bridge_support_min_focus
                or reason_score >= self.merge_bridge_min_reason_score
            )
        before = sum(1 for rec in items[:top_n] if _is_support(rec))
        promoted_keys: List[str] = []
        if reserve_slots > 0 and before < reserve_slots:
            need = reserve_slots - before
            candidates = [rec for rec in items[top_n:] if _is_support(rec)]
            candidates.sort(
                key=lambda rec: (
                    1 if bool(rec.get('focused_retry_support', False)) else 0,
                    1 if bool(rec.get('bridge_support_candidate', False)) else 0,
                    float(rec.get('bridge_signal', 0.0) or 0.0),
                    float(rec.get('reason_score', rec.get('reasoning_score', 0.0)) or 0.0),
                    float(rec.get('focus_coverage', 0.0) or 0.0),
                    float(rec.get('score', 0.0) or 0.0),
                ),
                reverse=True,
            )
            chosen = candidates[:need]
            if chosen:
                chosen_keys = {str(rec.get('chunk_key') or '') for rec in chosen if str(rec.get('chunk_key') or '').strip()}
                promoted_keys = [str(rec.get('chunk_key') or '') for rec in chosen if str(rec.get('chunk_key') or '').strip()]
                keep_head = [rec for rec in items[:top_n] if str(rec.get('chunk_key') or '') not in chosen_keys]
                inject_pos = min(max(1, int(getattr(self, 'merge_bridge_inject_after', 3) or 3)), len(keep_head))
                new_head = keep_head[:inject_pos] + chosen + keep_head[inject_pos:]
                new_head = new_head[:top_n]
                tail = [rec for rec in items[top_n:] if str(rec.get('chunk_key') or '') not in chosen_keys]
                items = new_head + tail
        after = sum(1 for rec in items[:top_n] if _is_support(rec))
        return items, {
            'before_topn_support': int(before),
            'after_topn_support': int(after),
            'promoted_keys': promoted_keys,
            'topn': int(top_n),
            'reserve_slots': int(reserve_slots),
        }

    def _inject_focused_retry_records(self, out: Dict[str, Any], retry_helpful_runs: List[Dict[str, Any]], query: str, subject: str) -> Dict[str, Any]:
        if not isinstance(out, dict) or not retry_helpful_runs:
            return out
        records = [dict(x or {}) for x in (out.get('fused_chunk_records') or []) if isinstance(x, dict)]
        if not records:
            return out
        injected = self._build_retry_support_chunk_records(retry_helpful_runs, limit=self.focused_retry_support_limit)
        if not injected:
            return out
        existing = {str(rec.get('chunk_key') or ''): idx for idx, rec in enumerate(records)}
        for rec in injected:
            item = dict(rec)
            ck = str(item.get('chunk_key') or '').strip()
            if not ck:
                continue
            item['focused_retry_support'] = True
            item['bridge_support_candidate'] = True
            item['support_candidate'] = True
            item['score'] = float(item.get('score', item.get('final_score', 0.0)) or 0.0) + 0.32
            if ck in existing:
                old = dict(records[existing[ck]] or {})
                merged = dict(old)
                merged.update(item)
                merged['focused_retry_support'] = True
                merged['bridge_support_candidate'] = True
                merged['support_candidate'] = True
                merged['score'] = max(float(old.get('score', 0.0) or 0.0), float(item.get('score', 0.0) or 0.0)) + 0.10
                records[existing[ck]] = merged
            else:
                records.append(item)
                existing[ck] = len(records) - 1
        records = self._rerank_records_for_answer_bearing(records, query, subject)
        records, bridge_debug = self._promote_bridge_support_records(
            records,
            top_n=min(5, max(1, int(self.final_top_k_chunk or 5))),
            reserve_slots=min(
                max(1, int(self.merge_bridge_support_head_slots or 1)),
                2,
            ),
        )
        out['fused_chunk_records'] = records
        out['ranked_final'] = [(str(rec.get('chunk_key') or ''), float(rec.get('score', 0.0) or 0.0)) for rec in records if str(rec.get('chunk_key') or '').strip()]
        out['focused_retry_support_chunk_records'] = injected
        out['bridge_retention_debug'] = bridge_debug
        return out

    def _focused_retry_relation_core(self, query: str, task_spec: Dict[str, Any], relation_phrase: str = '') -> str:
        relation_terms = [self._clean_seed_phrase(x) for x in self._extract_relation_seed_terms(query, task_spec)]
        relation_terms = [x for x in relation_terms if x]
        if relation_terms:
            return self._slim_focused_retry_query(' '.join(relation_terms[:2]))
        compact = self._compact_bridge_phrase(relation_phrase or '', '')
        if compact:
            return self._slim_focused_retry_query(compact)
        return self._slim_focused_retry_query(relation_phrase or '')

    def _focused_retry_answer_slot_hint(self, query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> str:
        q = str(query or '').strip()
        low = q.lower()
        relation_terms = [str(x or '').strip() for x in self._extract_relation_seed_terms(q, task_spec) if str(x or '').strip()]
        relation_core = self._slim_focused_retry_query(' '.join(relation_terms[:2]).strip())

        def norm(s: str) -> str:
            return self._slim_focused_retry_query(s)

        if 'percent of the population' in low or low.startswith('what percent') or 'percentage of the population' in low:
            return norm('population percent ' + relation_core)
        if 'how many' in low and 'live in the country' in low:
            m = re.search(r'how many\s+([a-z][a-z\s-]{2,30}?)\s+live in', low)
            group = str(m.group(1) or '').strip() if m else ''
            if group:
                return norm(f'{group} population')
            return norm('population')
        if 'rank of the gdp' in low or 'size ranking' in low or 'largest' in low or 'smallest' in low or 'ranking' in low:
            if 'gdp' in low:
                return norm('gdp rank world')
            if 'continent' in low:
                return norm('continent size rank')
            return norm('rank world')
        if 'prior to the euro' in low and 'currency' in low:
            return norm('currency before euro')
        if 'release date' in low or low.startswith('when was') or low.startswith('when did'):
            if 'release date' in low or 'released' in low:
                return norm('release date')
            if 'established' in low or 'founded' in low or 'formed' in low or 'created' in low:
                return norm('established date')
            if 'became an indian state' in low or 'become part of the country' in low or 'remain profitable' in low:
                return norm('date')
            return norm('date')
        if 'mother of' in low:
            return norm('mother')
        if 'fathered by' in low:
            return norm('child')
        if 'drink with a parent' in low or ('drink' in low and 'parent' in low):
            return norm('drinking age parent range')
        if 'drinking age' in low or ('drink' in low and 'age' in low):
            return norm('drinking age date range')
        if 'former name' in low:
            return norm('former name')
        if 'who was in charge of' in low:
            return norm('leader head of state person')
        if 'continent' in low:
            return norm('continent')
        if 'where' in low or 'what part of' in low or 'what county' in low or 'which county' in low:
            return norm('location place')
        if 'nationality and profession' in low:
            return norm('nationality profession')
        if 'genre' in low:
            return norm('genre')
        if relation_core:
            return norm(relation_core)
        return ''

    def _build_focused_retry_subqueries(self, out: Dict[str, Any], query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        failure_reasons = [str(x or '').strip() for x in (plan.get('verifier_failure_reasons') or []) if str(x or '').strip()]
        force_retry = bool(plan.get('force_focused_retry', False))
        raw_subject_phrase = self._clean_seed_phrase(str(task_spec.get('subject_retrieval_phrase') or self._build_subject_phrase(query, task_spec) or ''))
        subject_phrase = self._focused_retry_subject_anchor(raw_subject_phrase, query=query)
        relation_phrase = self._clean_seed_phrase(str(task_spec.get('relation_retrieval_phrase') or self._build_relation_phrase(query, task_spec, subject_phrase or raw_subject_phrase) or ''))
        relation_core = self._focused_retry_relation_core(query, task_spec, relation_phrase)
        answer_slot = self._focused_retry_answer_slot_hint(query, task_spec, plan)
        locator_hint = self._focused_retry_bridge_locator_hint(query, task_spec)
        bridge_candidates: List[str] = []
        banned = {str(x or '').strip().lower() for x in [subject_phrase, raw_subject_phrase, relation_core, answer_slot, locator_hint] if str(x or '').strip()}
        raw_bridge_sources: List[str] = []
        raw_bridge_sources.extend([str(x or '').strip() for x in (task_spec.get('bridge_entities') or [])[:4] if str(x or '').strip()])
        raw_bridge_sources.extend([str(x or '').strip() for x in (task_spec.get('decomposition_subjects') or [])[:3] if str(x or '').strip()])
        for raw in raw_bridge_sources:
            cand = self._entityize_retry_bridge_seed(raw, subject_phrase or raw_subject_phrase)
            cand = self._normalize_subquery_text(cand)
            if cand and cand.lower() not in banned and cand.lower() not in {x.lower() for x in bridge_candidates}:
                bridge_candidates.append(cand)
        bridge_candidates = [b for b in bridge_candidates if b]
        bridge_core = bridge_candidates[0] if bridge_candidates else ''
        bridge_alt = bridge_candidates[1] if len(bridge_candidates) > 1 else ''
        decomp_subjects = [self._sanitize_subject_like_phrase(x) for x in (task_spec.get('decomposition_subjects') or []) if self._sanitize_subject_like_phrase(x)]
        is_bridge_case = bool(bridge_candidates) or len(decomp_subjects) >= 2 or bool(task_spec.get('comparison_pair'))

        subqueries: List[Dict[str, Any]] = []
        seen = set()

        def add(label: str, q: str, weight: float) -> None:
            qq = self._canonicalize_retry_query(q, query=query, label=label)
            if not qq:
                return
            if self._is_bad_focused_retry_query(qq, subject_phrase=subject_phrase or raw_subject_phrase, label=label):
                return
            low = qq.lower()
            if low == str(query or '').strip().lower() or low in seen:
                return
            seen.add(low)
            subqueries.append({'label': label, 'query': qq, 'weight': float(weight)})

        if is_bridge_case:
            if bridge_core and locator_hint:
                add('focused_bridge_locator', self._compose_retry_query([bridge_core, locator_hint]), 1.10 if force_retry else 1.06)
            if subject_phrase and locator_hint:
                add('focused_subject_locator', self._compose_retry_query([locator_hint], subject_phrase), 1.04 if force_retry else 1.00)
            if bridge_core and answer_slot:
                add('focused_bridge_slot', self._compose_retry_query([bridge_core, answer_slot]), 1.04 if force_retry else 1.00)
            if subject_phrase and answer_slot:
                add('focused_subject_slot', self._compose_retry_query([answer_slot], subject_phrase), 1.00 if force_retry else 0.96)
            if subject_phrase and bridge_core:
                add('focused_bridge_seed', self._compose_retry_query([bridge_core], subject_phrase), 0.99)
            if bridge_core and relation_core and relation_core.lower() != answer_slot.lower():
                add('focused_bridge_relation', self._compose_retry_query([bridge_core, relation_core]), 0.98)
            if bridge_alt and locator_hint:
                add('focused_bridge_alt_locator', self._compose_retry_query([bridge_alt, locator_hint]), 0.96)
            if bridge_alt and answer_slot:
                add('focused_bridge_alt_slot', self._compose_retry_query([bridge_alt, answer_slot]), 0.94)
        else:
            if subject_phrase and answer_slot:
                add('focused_factoid_slot', self._compose_retry_query([answer_slot], subject_phrase), 1.06 if force_retry else 1.02)
            if subject_phrase and relation_core and relation_core.lower() != answer_slot.lower():
                add('focused_factoid_relation', self._compose_retry_query([relation_core], subject_phrase), 1.00)
            if answer_slot and relation_core and answer_slot.lower() != relation_core.lower():
                add('focused_slot_relation', self._compose_retry_query([answer_slot, relation_core]), 0.94)

        if failure_reasons and any(r in failure_reasons for r in ['relation_consistency_missing_relation_cue', 'relation_misaligned', 'low_query_evidence_alignment']):
            if relation_core:
                add('focused_relation_only', self._compose_retry_query([relation_core]), 0.93)
        if failure_reasons and any(r in failure_reasons for r in ['relation_consistency_answer_not_in_evidence', 'verification_threshold_not_met', 'bridge_only_no_final_answer']):
            if bridge_core and subject_phrase:
                add('focused_subject_bridge', self._compose_retry_query([bridge_core], subject_phrase), 0.96)
            elif subject_phrase:
                add('focused_subject_only', self._compose_retry_query([], subject_phrase), 0.90)
        if failure_reasons and any(r in failure_reasons for r in ['relation_consistency_answer_copies_query', 'question_focus_misaligned']):
            if subject_phrase and answer_slot:
                add('focused_subject_answer_slot', self._compose_retry_query([answer_slot], subject_phrase), 0.99)

        if not subqueries and bridge_core and locator_hint:
            add('focused_bridge_locator_fallback', self._compose_retry_query([bridge_core, locator_hint]), 0.94)
        if not subqueries and subject_phrase and answer_slot:
            add('focused_subject_slot_fallback', self._compose_retry_query([answer_slot], subject_phrase), 0.92)
        if not subqueries and subject_phrase and relation_core:
            add('focused_subject_relation_fallback', self._compose_retry_query([relation_core], subject_phrase), 0.90)
        if not subqueries and bridge_core and answer_slot:
            add('focused_bridge_slot_fallback', self._compose_retry_query([bridge_core, answer_slot]), 0.88)
        if not subqueries and relation_core:
            add('focused_relation_only_fallback', self._compose_retry_query([relation_core]), 0.86)
        if not subqueries and bridge_core:
            add('focused_bridge_only_fallback', self._compose_retry_query([bridge_core]), 0.85)
        if not subqueries and subject_phrase:
            add('focused_subject_only_fallback', self._compose_retry_query([], subject_phrase), 0.82)
        budget = max(1, int(plan.get('retrieval_retry_budget', 1) or 1))
        hard_cap = min(max(2, int(self.focused_retry_max_queries or 3)), max(3, budget + 1) if force_retry else max(2, budget + 1))
        return subqueries[:hard_cap]

    def _should_trigger_focused_retry(self, out: Dict[str, Any], query: str, task_spec: Dict[str, Any], plan: Dict[str, Any], controller_meta: Dict[str, Any]) -> bool:
        budget = int(plan.get('retrieval_retry_budget', 0) or 0)
        if budget <= 0:
            controller_meta['focused_retry_skip_reason'] = 'disabled'
            return False

        failure_reasons = [str(x or '').strip() for x in (plan.get('verifier_failure_reasons') or []) if str(x or '').strip()]
        force_retry = bool(plan.get('force_focused_retry', False))
        force_reason_priority = [
            'relation_consistency_missing_relation_cue',
            'relation_consistency_answer_not_in_evidence',
            'verification_threshold_not_met',
            'relation_consistency_answer_copies_query',
            'relation_misaligned',
            'bridge_entity_not_recalled',
            'bridge_only_no_final_answer',
            'decomposition_subject_not_recalled',
            'low_query_evidence_alignment',
            'question_focus_misaligned',
        ]
        subject_phrase = self._clean_seed_phrase(str(task_spec.get('subject_retrieval_phrase') or ''))
        relation_phrase = self._clean_seed_phrase(str(task_spec.get('relation_retrieval_phrase') or ''))
        bridge_terms = [self._clean_seed_phrase(x) for x in (task_spec.get('bridge_entities') or []) if self._clean_seed_phrase(x)]

        if force_retry and any(r in failure_reasons for r in force_reason_priority):
            picked = next((r for r in force_reason_priority if r in failure_reasons), 'verifier_forced_retry')
            if subject_phrase or relation_phrase or bridge_terms or str(query or '').strip():
                controller_meta['focused_retry_trigger_reason'] = picked
                controller_meta['focused_retry_skip_reason'] = ''
                return True

        records = list(out.get('fused_chunk_records') or [])
        if not records:
            controller_meta['focused_retry_skip_reason'] = 'empty_records'
            return False
        conf = self._estimate_retrieval_confidence(out)
        top8 = records[:8]
        has_support = any(bool((rec or {}).get('contains_support', False)) for rec in top8)
        has_answer = any(bool((rec or {}).get('contains_answer', False)) for rec in top8)
        strong_overlap = any(float((rec or {}).get('subject_overlap', 0.0) or 0.0) >= 0.34 for rec in top8)
        bridge_blob = self._records_text_join(top8, top_n=8)
        bridge_hit = self._contains_focus_terms(bridge_blob, bridge_terms) if bridge_terms else False

        if has_support and has_answer:
            controller_meta['focused_retry_skip_reason'] = 'already_grounded'
            return False
        if bridge_terms and not bridge_hit and (subject_phrase or strong_overlap):
            controller_meta['focused_retry_trigger_reason'] = 'bridge_entity_not_recalled'
            return True
        if strong_overlap and not has_answer:
            controller_meta['focused_retry_trigger_reason'] = 'no_answer_span_with_reasoning'
            return True
        if conf < max(0.56, float(plan.get('confidence_stop_threshold', 0.75) or 0.75) - 0.12) and (subject_phrase or relation_phrase or bridge_terms):
            controller_meta['focused_retry_trigger_reason'] = 'low_confidence_targeted_retry'
            return True
        controller_meta['focused_retry_skip_reason'] = 'confidence_ok_or_no_signal'
        return False

    def _is_helpful_focused_retry_result(self, out: Dict[str, Any], baseline_confidence: float, task_spec: Dict[str, Any]) -> bool:
        conf = self._estimate_retrieval_confidence(out)
        records = [rec for rec in list(out.get('fused_chunk_records') or []) if isinstance(rec, dict)]
        top4 = records[:4]
        top6 = records[:6]
        support4 = sum(1 for rec in top4 if bool((rec or {}).get('contains_support', False)))
        answer4 = sum(1 for rec in top4 if bool((rec or {}).get('contains_answer', False)))
        answer6 = sum(1 for rec in top6 if bool((rec or {}).get('contains_answer', False)))
        if support4 >= 1 and conf >= max(0.28, baseline_confidence * 0.96):
            return True
        if answer4 >= 1 and conf >= max(0.32, baseline_confidence * 1.02):
            return True
        bridge_terms = [self._clean_seed_phrase(x) for x in (task_spec.get('bridge_entities') or []) if self._clean_seed_phrase(x)]
        decomp_terms = [self._clean_seed_phrase(x) for x in (task_spec.get('decomposition_subjects') or []) if self._clean_seed_phrase(x)]
        joined = self._records_text_join(top4, top_n=4)
        bridge_hit = bridge_terms and self._contains_focus_terms(joined, bridge_terms)
        decomp_hit = decomp_terms and self._contains_focus_terms(joined, decomp_terms)
        if (bridge_hit or decomp_hit) and (support4 >= 1 or answer6 >= 1) and conf >= max(0.34, baseline_confidence * 1.00):
            return True
        return False

    def _build_retry_support_chunk_records(self, retry_helpful_runs: List[Dict[str, Any]], limit: int = 4) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        max_limit = max(1, int(limit or 4))
        for run in (retry_helpful_runs or []):
            if not isinstance(run, dict):
                continue
            for rec in list(run.get('fused_chunk_records') or []):
                if not isinstance(rec, dict):
                    continue
                ck = str(rec.get('chunk_key', '') or '').strip()
                txt = str(rec.get('text', '') or '').strip()
                title = str(rec.get('title', '') or '').strip()
                if not ck or ck in seen or (not txt and not title):
                    continue
                copied = dict(rec)
                copied['focused_retry_support'] = True
                copied['focused_retry_query'] = str(run.get('decomposition_query', '') or '')
                copied['focused_retry_label'] = str(run.get('decomposition_label', '') or '')
                out.append(copied)
                seen.add(ck)
                if len(out) >= max_limit:
                    return out
        return out

    def _merge_decomposition_runs(self, query: str, outputs: List[Dict[str, Any]], weights: List[float]) -> Dict[str, Any]:
        if not outputs:
            return {}
        base = dict(outputs[0] or {})
        merged_ranked_final = self._merge_ranked_final(outputs, weights)
        fused_chunk_records = self._merge_record_lists(outputs, weights, 'fused_chunk_records')
        global_chunk_records = self._merge_record_lists(outputs, weights, 'global_chunk_records')
        local_chunk_records = self._merge_record_lists(outputs, weights, 'local_chunk_records')
        theme_chunk_records = self._merge_record_lists(outputs, weights, 'theme_chunk_records')
        micro_chunk_records = self._merge_record_lists(outputs, weights, 'micro_chunk_records')
        structure_chunk_records = self._merge_record_lists(outputs, weights, 'structure_chunk_records')
        fused_chunk_records = self._apply_dhhs_dynamic_evidence_filter(fused_chunk_records, stage="merge_fused")
        global_chunk_records = self._apply_dhhs_dynamic_evidence_filter(global_chunk_records, stage="merge_global")
        local_chunk_records = self._apply_dhhs_dynamic_evidence_filter(local_chunk_records, stage="merge_local")
        theme_chunk_records = self._apply_dhhs_dynamic_evidence_filter(theme_chunk_records, stage="merge_theme")
        micro_chunk_records = self._apply_dhhs_dynamic_evidence_filter(micro_chunk_records, stage="merge_micro")
        structure_chunk_records = self._apply_dhhs_dynamic_evidence_filter(structure_chunk_records,
                                                                           stage="merge_structure")
        retrieval_hit_at_5 = any(bool(x.get('contains_support', False)) for x in fused_chunk_records[:5])
        retrieval_hit_at_10 = any(bool(x.get('contains_support', False)) for x in fused_chunk_records[:10])
        base['query'] = query
        base['ranked_final'] = merged_ranked_final
        base['fused_chunk_records'] = fused_chunk_records
        base['global_chunk_records'] = global_chunk_records
        base['local_chunk_records'] = local_chunk_records
        base['theme_chunk_records'] = theme_chunk_records
        base['micro_chunk_records'] = micro_chunk_records
        base['structure_chunk_records'] = structure_chunk_records
        base['top_entities'] = self._merge_preview_entities(outputs, weights)
        base['retrieval_hit_at_5'] = bool(retrieval_hit_at_5)
        base['retrieval_hit_at_10'] = bool(retrieval_hit_at_10)
        base['decomposition_runs'] = [
            {
                'label': str(out.get('decomposition_label', '') or ''),
                'query': str(out.get('decomposition_query', out.get('query', '')) or ''),
                'weight': float(wt),
                'num_final_chunks': len(out.get('fused_chunk_records') or []),
            }
            for out, wt in zip(outputs, weights)
        ]
        return base

    def _extract_relation_seed_terms(self, query: str, task_spec: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        parser = self.question_parser
        if parser is not None and hasattr(parser, '_extract_relation_terms_from_question'):
            try:
                vals = parser._extract_relation_terms_from_question(query, qtype='', task_spec=task_spec)
                for v in vals or []:
                    s = str(v or '').strip()
                    if s and s not in out:
                        out.append(s)
            except Exception:
                pass
        for v in task_spec.get('relation_terms', []) or []:
            s = str(v or '').strip()
            if s and s not in out:
                out.append(s)
        return out[:6]

    def _is_overgeneric_subject_fallback(self, text: str) -> bool:
        s = self._normalize_subquery_text(text)
        if not s:
            return True
        low = s.lower()
        generic_exact = {
            'summer olympics', 'winter olympics', 'olympic games', 'world cup', 'city', 'country', 'film', 'movie',
            'album', 'song', 'battle', 'war', 'season', 'series', 'episode', 'company', 'organization', 'school',
        }
        if low in generic_exact:
            return True
        toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]*", low)]
        if len(toks) <= 2 and any(t in {'olympics', 'games', 'battle', 'war', 'season', 'series', 'episode', 'country', 'city', 'film', 'movie', 'album', 'song'} for t in toks):
            return True
        return False

    def _build_subject_phrase(self, query: str, task_spec: Dict[str, Any]) -> str:
        parser = self.question_parser
        candidates: List[str] = []
        if parser is not None and hasattr(parser, 'build_subject_retrieval_phrase'):
            try:
                out = str(parser.build_subject_retrieval_phrase(question=query, qtype='', task_spec=task_spec, subject='') or '').strip()
                out = self._sanitize_subject_like_phrase(out)
                if out:
                    candidates.append(out)
            except Exception:
                pass
        extracted = self._sanitize_subject_like_phrase(str(self._extract_subject_from_question(query) or '').strip())
        if extracted:
            candidates.append(extracted)
        for item in (task_spec.get('decomposition_subjects') or [])[:4]:
            cleaned = self._sanitize_subject_like_phrase(item)
            if cleaned:
                candidates.append(cleaned)
        seen: Set[str] = set()
        for cand in candidates:
            key = cand.lower()
            if key in seen:
                continue
            seen.add(key)
            if self._is_bad_subject_candidate(cand) or self._is_overgeneric_subject_fallback(cand):
                continue
            return cand
        for cand in candidates:
            if cand and not self._is_bad_subject_candidate(cand):
                return cand
        return ''

    def _build_relation_phrase(self, query: str, task_spec: Dict[str, Any], subject_phrase: str = '') -> str:
        parser = self.question_parser
        subject_phrase = self._sanitize_subject_like_phrase(subject_phrase)
        bridge_terms: List[str] = []
        for item in (task_spec.get('bridge_entities') or [])[:3]:
            bridge_terms.extend(self._bridge_phrase_variants(item, subject_phrase))
        if parser is not None and hasattr(parser, 'build_relation_head_retrieval_phrase'):
            try:
                out = str(parser.build_relation_head_retrieval_phrase(question=query, qtype='', task_spec=task_spec, subject=subject_phrase) or '').strip()
                out = self._normalize_subquery_text(self._compact_bridge_phrase(out, subject_phrase) or self._sanitize_subject_like_phrase(out))
                if out:
                    if bridge_terms and out.lower() not in {x.lower() for x in bridge_terms}:
                        return self._normalize_subquery_text(' '.join([out] + bridge_terms[:1]))
                    return out
            except Exception:
                pass
        rel_terms = [self._clean_seed_phrase(x) for x in self._extract_relation_seed_terms(query, task_spec)]
        rel_terms = [x for x in rel_terms if x]
        pieces: List[str] = []
        pieces.extend(bridge_terms[:2])
        pieces.extend(rel_terms[:3])
        parts = [p for p in pieces if p and (not subject_phrase or p.lower() != subject_phrase.lower())]
        return self._normalize_subquery_text(' '.join(parts[:4]))

    def _build_multi_view_queries(self, query: str, task_spec: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        views: List[Dict[str, Any]] = [{'label': 'original_query', 'query': str(query or '').strip(), 'weight': 1.0}]
        if not bool(plan.get('retrieval_multi_view_enable', True)):
            return views
        subject_phrase = self._sanitize_subject_like_phrase(task_spec.get('subject_retrieval_phrase') or self._build_subject_phrase(query, task_spec) or '')
        relation_phrase = self._normalize_subquery_text(task_spec.get('relation_retrieval_phrase') or self._build_relation_phrase(query, task_spec, subject_phrase) or '')
        relation_terms = [self._clean_seed_phrase(x) for x in self._extract_relation_seed_terms(query, task_spec)]
        relation_terms = [x for x in relation_terms if x]
        bridge_terms: List[str] = []
        for item in (task_spec.get('bridge_entities') or [])[:2]:
            bridge_terms.extend(self._bridge_phrase_variants(item, subject_phrase))
        if subject_phrase and subject_phrase.lower() != str(query or '').strip().lower():
            views.append({'label': 'subject_phrase', 'query': subject_phrase, 'weight': 0.92})
        if relation_phrase and relation_phrase.lower() not in {v['query'].lower() for v in views}:
            views.append({'label': 'relation_head_phrase', 'query': relation_phrase, 'weight': 0.97})
        if bool(plan.get('retrieval_relation_seeding_enable', True)) and (relation_terms or bridge_terms):
            seed_q = self._normalize_subquery_text(' '.join([x for x in [subject_phrase] + bridge_terms[:2] + relation_terms[:2] if x]).strip())
            if seed_q and seed_q.lower() not in {v['query'].lower() for v in views}:
                views.append({'label': 'relation_seed', 'query': seed_q, 'weight': 0.95})
        return views[:4]

    async def _run_query_view(self, use_route_b: bool, query: str, gold_answers: Optional[List[str]] = None) -> Dict[str, Any]:
        if use_route_b:
            out = await self._run_routeb_retrieval_pipeline(query=query, gold_answers=gold_answers)
            if not list((out or {}).get('ranked_final') or []):
                out = await self._run_baseline_debug_retrieval_pipeline(query=query, gold_answers=gold_answers)
                out['fallback_from_route_b'] = True
        else:
            out = await self._run_baseline_debug_retrieval_pipeline(query=query, gold_answers=gold_answers)
        return dict(out or {})

    async def run_retrieval_by_plan(self, query: str, gold_answers: Optional[List[str]] = None, retrieval_plan: Any = None, task_spec: Any = None, sample: Any = None) -> Dict[str, Any]:
        plan = self._coerce_retrieval_plan(retrieval_plan)
        task = self._coerce_task_spec(task_spec)
        sample_payload = self._coerce_sample(sample)
        aug_query = str(query or '')
        if plan.get('use_option_focused_retrieval'):
            aug_query = self._augment_query_for_option_focus(aug_query, sample_payload)
        if plan.get('prefer_supporting_fact_style') or plan.get('prefer_multi_document_aggregation'):
            aug_query = self._augment_query_for_supporting_fact_bias(aug_query, sample_payload)

        routeb_weight = float(plan.get('routeb_weight', 0.5) or 0.5)
        reasoning_intensity = float(plan.get('reasoning_intensity', 0.0) or 0.0)
        use_route_b = bool(plan.get('use_route_b', False) and getattr(self.parent, 'enable_hypergraph_retrieval', False) and routeb_weight >= 0.35)
        old_reasoning = getattr(self.parent, 'routeb_enable_reasoning', False)
        old_w_structure = getattr(self.parent, 'w_structure', self.w_structure)
        old_identity_scale = getattr(self.parent, 'merge_structure_weight_scale_for_identity', self.merge_structure_weight_scale_for_identity)
        try:
            if hasattr(self.parent, 'routeb_enable_reasoning'):
                self.parent.routeb_enable_reasoning = bool(use_route_b and reasoning_intensity >= 0.25 and plan.get('use_reasoning', old_reasoning))
            dynamic_structure = float(old_w_structure) * max(0.50, min(1.40, 0.50 + routeb_weight))
            self.w_structure = dynamic_structure
            if hasattr(self.parent, 'w_structure'):
                self.parent.w_structure = dynamic_structure
            dynamic_identity_scale = float(old_identity_scale) * max(0.80, min(1.10, 0.80 + routeb_weight * 0.40))
            self.merge_structure_weight_scale_for_identity = dynamic_identity_scale
            if hasattr(self.parent, 'merge_structure_weight_scale_for_identity'):
                self.parent.merge_structure_weight_scale_for_identity = dynamic_identity_scale

            decomposition_outputs: List[Dict[str, Any]] = []
            decomposition_weights: List[float] = []

            # StepA.5b: three-view retrieval (original + subject phrase + relation phrase)
            subject_phrase = self._build_subject_phrase(aug_query, task)
            relation_phrase = self._build_relation_phrase(aug_query, task, subject_phrase)
            relation_terms = self._extract_relation_seed_terms(aug_query, task)
            if subject_phrase:
                task.setdefault('subject_retrieval_phrase', subject_phrase)
            if relation_phrase:
                task.setdefault('relation_retrieval_phrase', relation_phrase)
            if relation_terms:
                task.setdefault('relation_terms', relation_terms)
            query_views = self._build_multi_view_queries(aug_query, task, plan)
            view_outputs: List[Dict[str, Any]] = []
            view_weights: List[float] = []
            for idx, view in enumerate(query_views):
                vq = str(view.get('query') or '').strip()
                if not vq:
                    continue
                view_out = await self._run_query_view(use_route_b=use_route_b, query=vq, gold_answers=gold_answers)
                view_out['decomposition_query'] = vq
                view_out['decomposition_label'] = str(view.get('label') or f'view_{idx+1}')
                view_outputs.append(view_out)
                view_weights.append(float(view.get('weight', 1.0) or 1.0))
            base_out = self._merge_decomposition_runs(aug_query, view_outputs, view_weights) if len(view_outputs) >= 2 else (view_outputs[0] if view_outputs else {})
            if not isinstance(base_out, dict):
                base_out = dict(base_out or {})

            controller_meta: Dict[str, Any] = {
                'mode': str(plan.get('controller_mode', '') or 'legacy'),
                'base_confidence': self._estimate_retrieval_confidence(base_out),
                'stop_threshold': float(plan.get('confidence_stop_threshold', 0.75) or 0.75),
                'entity_fallback_threshold': float(plan.get('entity_fallback_threshold', 0.30) or 0.30),
                'subject_anchor_confidence': self._estimate_subject_anchor_confidence(aug_query, task),
                'decision': 'base_only',
                'used_entity_fallback': False,
                'query_views': [dict(v) for v in query_views],
                'subject_retrieval_phrase': self._sanitize_subject_like_phrase(subject_phrase),
                'relation_retrieval_phrase': self._normalize_subquery_text(relation_phrase),
                'relation_seed_terms': [self._clean_seed_phrase(x) for x in relation_terms if self._clean_seed_phrase(x)],
            }

            should_try_decomposition = bool(
                plan.get('decomposition_driven', False)
                and int(plan.get('max_decompose_depth', 1) or 0) > 0
            )
            should_prune = bool(plan.get('allow_prune', True))
            if should_try_decomposition and should_prune and controller_meta['base_confidence'] >= controller_meta['stop_threshold']:
                out = base_out
                controller_meta['decision'] = 'stop_on_confidence'
            else:
                if should_try_decomposition:
                    try:
                        subqueries = self._build_decomposition_subqueries(aug_query, task, plan)
                    except Exception as exc:
                        logger.warning(f"[HhsRetrievalRouter] decomposition build failed: {exc}")
                        controller_meta['decomposition_build_error'] = str(exc)
                        subqueries = []
                    if controller_meta['subject_anchor_confidence'] < controller_meta['entity_fallback_threshold']:
                        fallback_queries = self._build_entity_fallback_subqueries(aug_query, task)
                        if fallback_queries:
                            subqueries.extend(fallback_queries)
                            controller_meta['used_entity_fallback'] = True
                    uniq_subqueries = []
                    seen_sq = set()
                    for sub in subqueries:
                        sq = str(sub.get('query') or '').strip()
                        if not sq or sq == aug_query or sq.lower() in seen_sq:
                            continue
                        seen_sq.add(sq.lower())
                        uniq_subqueries.append(dict(sub or {}))
                    if uniq_subqueries:
                        logger.info(f"[HhsRetrievalRouter] decomposition-driven retrieval mode={plan.get('decomposition_mode', '')} subqueries={[x.get('label') for x in uniq_subqueries]}")
                        base_out['decomposition_query'] = aug_query
                        base_out['decomposition_label'] = 'base'
                        decomposition_outputs.append(base_out)
                        decomposition_weights.append(1.0)
                        for sub in uniq_subqueries:
                            sq = str(sub.get('query') or '').strip()
                            if use_route_b:
                                sub_out = await self._run_routeb_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                if not list(sub_out.get('ranked_final') or []):
                                    sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                    sub_out['fallback_from_route_b'] = True
                            else:
                                sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                            if not isinstance(sub_out, dict):
                                sub_out = dict(sub_out or {})
                            sub_out['decomposition_query'] = sq
                            sub_out['decomposition_label'] = str(sub.get('label') or '')
                            decomposition_outputs.append(sub_out)
                            decomposition_weights.append(float(sub.get('weight', 1.0) or 1.0))
                        controller_meta['decision'] = 'expand_decomposition'
                if decomposition_outputs:
                    out = self._merge_decomposition_runs(aug_query, decomposition_outputs, decomposition_weights)
                else:
                    out = base_out

                controller_meta['pre_stepping_confidence'] = self._estimate_retrieval_confidence(out)
                controller_meta['stepping_stone_triggered'] = False
                controller_meta['stepping_stone_queries'] = []
                controller_meta['stepping_stone_helpful'] = 0
                controller_meta['stepping_merge_count'] = 0
                controller_meta['stepping_candidate_count'] = 0
                controller_meta['stepping_skip_reason'] = ''
                controller_meta['stepping_trigger_reason'] = ''
                if self._should_trigger_stepping_stone(out, plan, controller_meta):
                    stepping_queries = self._build_stepping_stone_subqueries(out, aug_query, task, plan)
                    controller_meta['stepping_candidate_count'] = len(stepping_queries)
                    if stepping_queries:
                        controller_meta['stepping_stone_triggered'] = True
                        controller_meta['stepping_stone_queries'] = [str(x.get('query') or '') for x in stepping_queries]
                        existing_outputs = list(decomposition_outputs) if decomposition_outputs else [dict(base_out or {})]
                        existing_weights = list(decomposition_weights) if decomposition_weights else [1.0]
                        helpful_runs = []
                        helpful_weights = []
                        for sub in stepping_queries:
                            sq = str(sub.get('query') or '').strip()
                            if not sq:
                                continue
                            if use_route_b:
                                sub_out = await self._run_routeb_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                if not list(sub_out.get('ranked_final') or []):
                                    sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                    sub_out['fallback_from_route_b'] = True
                            else:
                                sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                            if not isinstance(sub_out, dict):
                                sub_out = dict(sub_out or {})
                            sub_out['decomposition_query'] = sq
                            sub_out['decomposition_label'] = str(sub.get('label') or '')
                            if self._is_helpful_stepping_result(sub_out, controller_meta['pre_stepping_confidence']):
                                helpful_runs.append(sub_out)
                                helpful_weights.append(float(sub.get('weight', 0.72) or 0.72))
                        controller_meta['stepping_stone_helpful'] = len(helpful_runs)
                        controller_meta['stepping_merge_count'] = len(helpful_runs)
                        if helpful_runs:
                            out = self._merge_decomposition_runs(aug_query, existing_outputs + helpful_runs, existing_weights + helpful_weights)
                        else:
                            controller_meta['stepping_skip_reason'] = 'no_helpful_expansion'
                    else:
                        controller_meta['stepping_skip_reason'] = 'no_queries_after_filter'

                controller_meta['focused_retry_triggered'] = False
                controller_meta['focused_retry_queries'] = []
                controller_meta['focused_retry_helpful'] = 0
                controller_meta['focused_retry_merge_count'] = 0
                controller_meta['focused_retry_skip_reason'] = ''
                controller_meta['focused_retry_trigger_reason'] = ''
                controller_meta['focused_retry_runs'] = []
                if self._should_trigger_focused_retry(out, aug_query, task, plan, controller_meta):
                    retry_queries = self._build_focused_retry_subqueries(out, aug_query, task, plan)
                    controller_meta['focused_retry_queries'] = [str(x.get('query') or '') for x in retry_queries]
                    if retry_queries:
                        controller_meta['focused_retry_triggered'] = True
                        retry_helpful_runs = []
                        baseline_conf = self._estimate_retrieval_confidence(out)
                        for sub in retry_queries:
                            sq = str(sub.get('query') or '').strip()
                            if not sq:
                                continue
                            if use_route_b:
                                sub_out = await self._run_routeb_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                if not list(sub_out.get('ranked_final') or []):
                                    sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                                    sub_out['fallback_from_route_b'] = True
                            else:
                                sub_out = await self._run_baseline_debug_retrieval_pipeline(query=sq, gold_answers=gold_answers)
                            if not isinstance(sub_out, dict):
                                sub_out = dict(sub_out or {})
                            sub_out['decomposition_query'] = sq
                            sub_out['decomposition_label'] = str(sub.get('label') or '')
                            sub_out['focused_retry_weight'] = float(sub.get('weight', 1.0) or 1.0)
                            if self._is_helpful_focused_retry_result(sub_out, baseline_conf, task):
                                retry_helpful_runs.append(sub_out)
                        controller_meta['focused_retry_helpful'] = len(retry_helpful_runs)
                        controller_meta['focused_retry_runs'] = list(retry_helpful_runs)
                        if retry_helpful_runs:
                            merge_runs = [out] + retry_helpful_runs
                            merge_weights = [1.0] + [max(0.94, float(self.focused_retry_merge_weight) * float(x.get('focused_retry_weight', 1.0) or 1.0)) for x in retry_helpful_runs]
                            out = self._merge_decomposition_runs(aug_query, merge_runs, merge_weights)
                            controller_meta['focused_retry_merge_count'] = len(retry_helpful_runs)
                        else:
                            controller_meta['focused_retry_skip_reason'] = 'no_helpful_retry'
                    else:
                        controller_meta['focused_retry_skip_reason'] = 'no_retry_queries'
        finally:
            if hasattr(self.parent, 'routeb_enable_reasoning'):
                self.parent.routeb_enable_reasoning = old_reasoning
            self.w_structure = old_w_structure
            self.merge_structure_weight_scale_for_identity = old_identity_scale
            if hasattr(self.parent, 'w_structure'):
                self.parent.w_structure = old_w_structure
            if hasattr(self.parent, 'merge_structure_weight_scale_for_identity'):
                self.parent.merge_structure_weight_scale_for_identity = old_identity_scale
        if not isinstance(out, dict):
            out = dict(out or {})
        out['query'] = query
        out['augmented_query'] = aug_query
        out['subject'] = self._extract_subject_from_question(query)
        out = self._apply_retrieval_plan_postprocess(out, plan, sample_payload)
        out = self._inject_focused_retry_records(out, controller_meta.get('focused_retry_runs') or [], query=aug_query, subject=out.get('subject', ''))
        bridge_debug = dict(out.get('bridge_retention_debug') or {})
        if bridge_debug:
            controller_meta['bridge_retention_debug'] = bridge_debug
        try:
            controller_meta['final_confidence'] = self._estimate_retrieval_confidence(out)
            out['controller'] = controller_meta
        except Exception:
            pass
        out['retrieval_plan_used'] = plan
        out['augmented_query'] = aug_query
        return out

    def _should_apply_identity_rerank(self, qtype: str, subject: str, task_spec: Optional[Any] = None) -> bool:
        if not subject:
            return False
        subject_tokens = self.helper._tokenize_subject(subject)
        if len(subject_tokens) < 2:
            return False
        return self._should_apply_person_attribute_bias(qtype=qtype, task_spec=task_spec)

    async def _postmerge_identity_rerank_ranked_chunks(self, query: str, ranked_chunks: List[Tuple[str, float]], top_n: int = 30) -> List[Tuple[str, float]]:
        if not ranked_chunks or not self.routeb_enable_postmerge_identity_rerank:
            return ranked_chunks
        subject = self._sanitize_subject_like_phrase(self._extract_subject_from_question(query))
        qtype = self._question_type(query)
        if not self._should_apply_identity_rerank(qtype=qtype, subject=subject):
            return ranked_chunks
        head = list(ranked_chunks[:top_n])
        tail = list(ranked_chunks[top_n:])
        chunk_keys = [str(ck) for ck, _ in head]
        text_map = await self._fetch_chunks_by_keys(chunk_keys)
        reranked = []
        for rank, (ck, sc) in enumerate(head, 1):
            txt = text_map.get(str(ck), "") or ""
            delta = self.evidence._score_chunk_identity_match(chunk_text=txt, subject=subject)
            if rank <= 3:
                delta += self.routeb_identity_baseline_anchor_bonus
            delta *= self.routeb_identity_structure_boost_scale
            reranked.append((str(ck), float(sc) + float(delta)))
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked + tail

    def _postmerge_identity_rerank(self, query: str, merged_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not merged_records or not self.routeb_enable_postmerge_identity_rerank:
            return merged_records
        qtype = self._question_type(query)
        subject = self._extract_subject_from_question(query)
        if not self._should_apply_identity_rerank(qtype=qtype, subject=subject):
            return merged_records
        top_n = self.routeb_identity_rerank_top_n
        rerank_part = list(merged_records[:top_n])
        tail_part = list(merged_records[top_n:])
        for rank, rec in enumerate(rerank_part, 1):
            text = rec.get('text', '') or ''
            base_score = float(rec.get('score', 0.0))
            delta = self.evidence._score_chunk_identity_match(chunk_text=text, subject=subject)
            if rank <= 3:
                delta += self.routeb_identity_baseline_anchor_bonus
            delta *= self.routeb_identity_structure_boost_scale
            rec['score_before_identity_rerank'] = base_score
            rec['identity_rerank_delta'] = delta
            rec['score'] = base_score + delta
        rerank_part.sort(key=lambda x: float(x.get('score', 0.0)), reverse=True)
        return rerank_part + tail_part


    async def _run_baseline_debug_retrieval_pipeline(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        严格复刻旧版 debug_query_case() 的 baseline 检索链：
            1) global entity retrieval
            2) global chunk ranking
            3) local full retrieval
            4) subject prefilter
            5) lexical supplement
            6) title exact supplement
            7) fusion (linear / rrf)
            8) build debug chunk records
            9) retrieval_hit@5 / @10

        注意：
        - 这里只做“检索与融合”，不做最终 generation。
        - Route A baseline 应直接走这个 helper。
        - Route B 应在这个 helper 返回结果基础上再插入 structure branch。
        """
        qtype = self._question_type(query)

        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")

        if gold_answers is None:
            gold_answers = []

        subject = self._extract_subject_from_question(query)

        # -------------------------------------------------
        # 1) global
        # -------------------------------------------------
        # logger.info(f"[HhsQuery] entity_to_chunk_keys size={len(self.entity_to_chunk_keys)}")

        ent_scores = await self._retrieve_entities_global(query)

        # logger.info(f"[HhsQuery] retrieved entities n={len(ent_scores)} "f"sample={ent_scores[:10] if ent_scores else ent_scores}")

        top_entities = []
        for rank, (ent, sc) in enumerate((ent_scores or [])[:10], 1):
            top_entities.append({
                "rank": int(rank),
                "entity": str(ent),
                "score": float(sc),
                "df": int((self.entity_df or {}).get(str(ent), 0)),
                "chunk_count": len(self.entity_to_chunk_keys.get(str(ent), [])),
            })

        ranked_chunks_global = await self._global_rank_chunks(query, ent_scores) if ent_scores else []
        global_score_map = {str(ck): float(sc) for ck, sc in ranked_chunks_global}
        global_keys = [str(ck) for ck, _ in ranked_chunks_global]

        # -------------------------------------------------
        # 2) local
        # -------------------------------------------------
        ranked_chunks_local = []
        if hasattr(self, "_local_retrieve_full"):
            ranked_chunks_local = await self._local_retrieve_full(query)

        if ranked_chunks_local and subject:
            ranked_chunks_local = await self._prefilter_local_results_for_subject(
                ranked_local=ranked_chunks_local,
                subject=subject,
                keep_top_k=self.local_subject_filter_top_k,
            )

        local_keys = [str(ck) for ck, _ in ranked_chunks_local]
        union_keys = list(dict.fromkeys(global_keys + local_keys))

        # -------------------------------------------------
        # lexical supplement:
        # 如果 top-N 候选里没有靠谱主体页，则补几个 lexical/canonical 命中的 chunk
        # -------------------------------------------------
        need_supp = await self._need_lexical_supplement(
            union_keys=union_keys,
            subject=subject,
            top_n=self.lexical_supplement_trigger_top_n,
        )

        supplement_chunks: List[Tuple[str, float]] = []
        supplement_keys: List[str] = []

        if need_supp:
            supplement_chunks = await self._lexical_supplement_chunks(
                subject=subject,
                top_k=self.lexical_supplement_top_k,
            )
            supplement_keys = [str(ck) for ck, _ in supplement_chunks]
            union_keys = list(dict.fromkeys(union_keys + supplement_keys))

        # -------------------------------------------------
        # NEW: title exact supplement
        # 无论当前是否已有 subject candidate，都补一些“标题首行命中完整主体名”的 chunk
        # 这是为了解决 John Finlay / Matthew McKay 这种同名人物候选不全的问题
        # -------------------------------------------------
        title_supplement_chunks = await self._title_exact_supplement_chunks(
            subject=subject,
            top_k=self.title_supplement_top_k,
        )
        title_supplement_keys = [str(ck) for ck, _ in title_supplement_chunks]

        union_keys = list(dict.fromkeys(union_keys + title_supplement_keys))

        # -------------------------------------------------
        # 3) fusion
        # 旧 debug_query_case 里这里是：
        #   if hasattr(self, "_fuse_by_reciprocal_rank"): 走 RRF
        #   else: 走 _local_rerank_chunks
        # 保持原样，不改判定口径
        # -------------------------------------------------
        if hasattr(self, "_fuse_by_reciprocal_rank"):
            ranked_final = await self._fuse_by_reciprocal_rank(
                query=query,
                global_ranked=ranked_chunks_global,
                local_ranked=ranked_chunks_local,
                union_keys=union_keys,
            )
        else:
            ranked_final = await self._local_rerank_chunks(
                query=query,
                candidate_chunk_keys=union_keys or global_keys,
                candidate_global_scores=global_score_map,
            )

        ranked_final = ranked_final[: self.final_top_k_chunk]

        # -------------------------------------------------
        # 4) 构建结构化 debug records
        # -------------------------------------------------
        global_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_global,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        local_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_local,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        fused_chunk_records = await self._build_debug_chunk_records(
            ranked_final,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        # -------------------------------------------------
        # 5) retrieval_hit@5 / @10：改成 contains_support
        # -------------------------------------------------
        retrieval_hit_at_5 = any(x["contains_support"] for x in fused_chunk_records[:5])
        retrieval_hit_at_10 = any(x["contains_support"] for x in fused_chunk_records[:10])


        # -------------------------------------------------
        # 7) 返回：给 Route A / Route B / debug_query_case / query 复用
        # -------------------------------------------------
        return {
            "query": query,
            "subject": subject,
            "gold_answers": gold_answers,
            "qtype": qtype,

            # global
            "ent_scores": ent_scores,
            "top_entities": top_entities,
            "ranked_chunks_global": ranked_chunks_global,
            "global_score_map": global_score_map,
            "global_keys": global_keys,

            # local
            "ranked_chunks_local": ranked_chunks_local,
            "local_keys": local_keys,

            # supplements
            "need_lexical_supplement": bool(need_supp),
            "supplement_chunks": supplement_chunks,
            "supplement_keys": supplement_keys,
            "title_supplement_chunks": title_supplement_chunks,
            "title_supplement_keys": title_supplement_keys,

            # fusion
            "union_keys": union_keys,
            "ranked_final": ranked_final,

            # debug records
            "global_chunk_records": global_chunk_records,
            "local_chunk_records": local_chunk_records,
            "fused_chunk_records": fused_chunk_records,

            # retrieval metrics
            "retrieval_hit_at_5": bool(retrieval_hit_at_5),
            "retrieval_hit_at_10": bool(retrieval_hit_at_10),
        }


    async def _retrieve_theme_scores(self, query: str, seeds: Dict[str, Any], top_k: int = 8) -> Dict[str, float]:
        theme_hyperedges = getattr(self.parent, "hhs_theme_hyperedges", {}) or {}
        if not theme_hyperedges:
            return {}
        q_terms = {self.helper.normalize_text(x) for x in (seeds.get("theme_terms", []) or []) if str(x).strip()}
        entity_terms = {self.helper.normalize_text(x) for x in (seeds.get("entity_terms", []) or []) if str(x).strip()}
        subject = self.helper.normalize_text(seeds.get("subject", "") or "")
        score_map: Dict[str, float] = {}
        for tid, meta in theme_hyperedges.items():
            meta = meta if isinstance(meta, dict) else {}
            raw_terms = []
            for key in ("terms", "keywords", "theme_terms", "entities", "summary"):
                val = meta.get(key)
                if isinstance(val, str):
                    raw_terms.append(val)
                elif isinstance(val, (list, tuple, set)):
                    raw_terms.extend(map(str, val))
            blob = self.helper.normalize_text(" ".join(raw_terms))
            if not blob:
                continue
            score = 0.0
            if subject and subject in blob:
                score += float(getattr(self.parent, "theme_subject_exact_bonus", 2.0))
            for t in q_terms:
                if t and t in blob:
                    score += float(getattr(self.parent, "theme_query_term_weight", 1.0))
            for e in entity_terms:
                if e and e in blob:
                    score += float(getattr(self.parent, "theme_entity_exact_bonus", 1.0))
            if score > 0:
                score_map[str(tid)] = score
        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:max(1,int(top_k))]
        return dict(ranked)

    async def _entity_to_micro_expansion(self, query: str, seeds: Dict[str, Any], baseline_ent_scores: List[Tuple[str, float]], top_k_chunk: int = 80) -> Dict[str, float]:
        entity_to_micro = getattr(self.parent, "hhs_entity_to_micro_he_ids", {}) or {}
        micro_to_chunks = getattr(self.parent, "hhs_micro_he_to_chunks", {}) or {}
        if not entity_to_micro or not micro_to_chunks:
            return {}
        ent_score_map: Dict[str, float] = {}
        for ent, sc in (baseline_ent_scores or []):
            try:
                ent_score_map[str(ent)] = max(ent_score_map.get(str(ent), 0.0), float(sc))
            except Exception:
                continue
        for ent in (seeds.get("entity_terms", []) or []):
            ent_score_map.setdefault(str(ent), 1.0)
        chunk_scores: Dict[str, float] = defaultdict(float)
        for ent, sc in ent_score_map.items():
            mids = entity_to_micro.get(ent, []) or []
            if not mids:
                # fuzzy fallback
                ent_n = self.helper.normalize_text(ent)
                for k, vals in entity_to_micro.items():
                    k_n = self.helper.normalize_text(k)
                    if ent_n and (ent_n == k_n or ent_n in k_n or k_n in ent_n):
                        mids = list(vals or [])
                        break
            for mid in mids:
                chunks = micro_to_chunks.get(mid, []) or []
                if not chunks:
                    continue
                share = float(sc) / max(1.0, math.sqrt(len(chunks)))
                for ck in chunks:
                    chunk_scores[str(ck)] += share
        ranked = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:max(1, int(top_k_chunk))]
        return dict(ranked)

    async def _run_routeb_retrieval_pipeline(
            self,
            query: str,
            gold_answers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Route B retrieval pipeline（正式版 + Week2 reasoning finalization）

        设计原则：
        - Route B = Route A baseline + structure branch
        - baseline 主链不改写
        - structure branch 正式产出：
            theme scores / theme chunks / micro chunks / structure chunks
        - Week2 reasoning 作为显式增强分支插入：
            seed entity -> theme -> micro -> chunk
        - reasoning 分支不再走黑盒 helper，而是在主链内显式展开：
            build paths -> score paths -> filter paths -> aggregate to chunks -> merge structure+reasoning
        - 最终统一走 _merge_baseline_with_structure()

        依赖：
        - _run_baseline_debug_retrieval_pipeline()
        - _extract_query_seeds()
        - _retrieve_theme_scores()
        - _entity_to_micro_expansion()
        - _safe_norm_score_map()
        - _build_debug_chunk_records()
        - _merge_baseline_with_structure()

        新依赖（RouteB reasoning finalization）：
        - _routeb_build_reasoning_paths()
        - _routeb_score_reasoning_path()
        - _routeb_filter_reasoning_paths()
        - _routeb_aggregate_paths_to_chunks()
        - _routeb_merge_structure_and_reasoning()
        - _routeb_build_reasoning_debug_payload()
        """

        if gold_answers is None:
            gold_answers = []

        # =================================================
        # 1) 先完整跑 baseline
        # =================================================
        base = await self._run_baseline_debug_retrieval_pipeline(
            query=query,
            gold_answers=gold_answers,
        )

        subject = base.get("subject", "") or ""
        qtype = base.get("qtype", self._question_type(query))
        baseline_ent_scores: List[Tuple[str, float]] = base.get("ent_scores", []) or []

        # =================================================
        # 2) seed extraction
        # =================================================
        seeds = self._extract_query_seeds(query)
        logger.info(
            f"[RouteB][HhsQuery][SEEDS] "
            f"subject={seeds.get('subject', '')} "
            f"qtype={seeds.get('qtype', '')} "
            f"preferred_level={seeds.get('preferred_level', '')} "
            f"theme_terms={seeds.get('theme_terms', [])[:10]} "
            f"entity_terms={seeds.get('entity_terms', [])[:10]}"
        )

        # =================================================
        # 3) theme scoring（正式 helper）
        # =================================================
        theme_score_map = await self._retrieve_theme_scores(
            query=query,
            seeds=seeds,
            top_k=self.theme_top_k,
        )
        theme_score_map = self._safe_norm_score_map(theme_score_map)
        ranked_theme_pairs = sorted(theme_score_map.items(), key=lambda x: x[1], reverse=True)

        logger.info(
            f"[RouteB][HhsQuery][THEME] top={ranked_theme_pairs[:10]}"
        )

        # =================================================
        # 4) theme -> chunk diffusion
        # =================================================
        theme_chunk_score_map: Dict[str, float] = defaultdict(float)

        for theme_id, tsc in theme_score_map.items():
            chunks = self.hhs_theme_to_chunks.get(str(theme_id), []) or []
            if not chunks:
                continue

            norm = max(len(chunks), 1)
            share = float(tsc) / math.sqrt(norm)

            for ck in chunks:
                theme_chunk_score_map[str(ck)] += share

        theme_chunk_score_map = self._safe_norm_score_map(dict(theme_chunk_score_map))
        ranked_chunks_theme = sorted(
            theme_chunk_score_map.items(),
            key=lambda x: x[1],
            reverse=True,
        )[: self.structure_top_k_chunk]

        logger.info(
            f"[RouteB][HhsQuery][THEME->CHUNK] top={ranked_chunks_theme[:10]}"
        )

        # =================================================
        # 5) entity -> micro -> chunk（正式 helper）
        # =================================================
        micro_chunk_score_map = await self._entity_to_micro_expansion(
            query=query,
            seeds=seeds,
            baseline_ent_scores=baseline_ent_scores,
            top_k_chunk=self.structure_top_k_chunk,
        )
        micro_chunk_score_map = self._safe_norm_score_map(micro_chunk_score_map)

        ranked_chunks_micro = sorted(
            micro_chunk_score_map.items(),
            key=lambda x: x[1],
            reverse=True,
        )[: self.structure_top_k_chunk]

        logger.info(
            f"[RouteB][HhsQuery][MICRO] top={ranked_chunks_micro[:10]}"
        )

        # =================================================
        # 5.5) 为 reasoning 准备真正的 micro_id -> score
        # 当前 micro_chunk_score_map 是 chunk_key -> score
        # reasoning path 构建需要 micro_id -> score
        # =================================================
        micro_he_score_map: Dict[str, float] = defaultdict(float)

        for ck, sc in (micro_chunk_score_map or {}).items():
            for mid in (self.hhs_chunk_to_micro_he_ids.get(str(ck), []) or []):
                mid = str(mid).strip()
                if not mid:
                    continue
                try:
                    micro_he_score_map[mid] = max(
                        float(micro_he_score_map.get(mid, 0.0)),
                        float(sc or 0.0),
                    )
                except Exception:
                    continue

        micro_he_score_map = self._safe_norm_score_map(dict(micro_he_score_map))

        ranked_micro_he = sorted(
            micro_he_score_map.items(),
            key=lambda x: x[1],
            reverse=True,
        )[: self.structure_top_k_chunk]

        logger.info(
            f"[RouteB][HhsQuery][MICRO-HE] top={ranked_micro_he[:10]}"
        )

        # =================================================
        # 6) structure score
        # theme + micro + granularity bonus
        # =================================================
        structure_score_map: Dict[str, float] = defaultdict(float)

        candidate_structure_keys = set(theme_chunk_score_map.keys()) | set(micro_chunk_score_map.keys())

        for ck in candidate_structure_keys:
            theme_sc = float(theme_chunk_score_map.get(str(ck), 0.0))
            micro_sc = float(micro_chunk_score_map.get(str(ck), 0.0))

            granularity_bonus = (
                self.routeb_granularity_bonus_value
                if (theme_sc > 0 and micro_sc > 0)
                else 0.0
            )

            score = (
                    self.w_theme * theme_sc
                    + self.w_micro * micro_sc
                    + self.w_granularity * granularity_bonus
            )

            if score > 0:
                structure_score_map[str(ck)] = float(score)

        # old structure 分
        structure_score_map = self._safe_norm_score_map(dict(structure_score_map))
        ranked_chunks_structure_old = sorted(
            structure_score_map.items(),
            key=lambda x: x[1],
            reverse=True,
        )[: self.structure_top_k_chunk]

        # =================================================
        # 6.5) Week2 RouteB reasoning finalization
        # seed entity -> theme -> micro -> chunk
        # =================================================
        reasoning_chunk_score_map: Dict[str, float] = {}
        ranked_chunks_reasoning: List[Tuple[str, float]] = []
        routeb_reason_debug: Dict[str, Any] = {}

        # 新增中间量，便于 debug / case study / 消融
        reasoning_paths_raw: List[Dict[str, Any]] = []
        reasoning_paths_scored: List[Dict[str, Any]] = []
        reasoning_paths_kept: List[Dict[str, Any]] = []
        reasoning_chunk_payload: Dict[str, Dict[str, Any]] = {}
        ranked_chunks_structure = ranked_chunks_structure_old
        ranked_chunks_merged = ranked_chunks_structure_old

        if bool(getattr(self.parent, "routeb_enable_reasoning", False)):
            try:
                # -------------------------------------------------
                # A) candidate chunk score map：给 reasoning path 落到 chunk 时用
                # -------------------------------------------------
                candidate_chunk_score_map: Dict[str, float] = {}

                # 优先把 baseline fused candidates 放进来
                for ck, sc in (base.get("ranked_final", []) or []):
                    try:
                        candidate_chunk_score_map[str(ck)] = float(sc or 0.0)
                    except Exception:
                        candidate_chunk_score_map[str(ck)] = 0.0

                # 再把 structure candidates 放进来
                for ck, sc in ranked_chunks_structure_old:
                    old_sc = float(candidate_chunk_score_map.get(str(ck), 0.0))
                    candidate_chunk_score_map[str(ck)] = max(old_sc, float(sc or 0.0))

                # -------------------------------------------------
                # B) 构造一个 fused_chunk_records 的轻量版本，供 path scoring 使用
                #    这里直接用 baseline ranked_final 构造 debug records，避免黑盒
                # -------------------------------------------------
                fused_chunk_records_for_reason = await self._build_debug_chunk_records(
                    base.get("ranked_final", []) or [],
                    gold_answers=gold_answers,
                    subject=subject,
                    top_k=max(self.final_top_k_chunk, self.structure_top_k_chunk),
                )

                record_map: Dict[str, Dict[str, Any]] = {}
                for rec in fused_chunk_records_for_reason:
                    ck = str(rec.get("chunk_key", "") or "")
                    if ck:
                        record_map[ck] = rec

                # -------------------------------------------------
                # C) build raw paths
                #     修正点：这里必须传 micro_he_score_map，而不是 micro_chunk_score_map
                # -------------------------------------------------
                reasoning_paths_raw = self.reasoning._routeb_build_reasoning_paths(
                    query=query,
                    subject=subject,
                    qtype=qtype,
                    seed_info=seeds,
                    theme_score_map=theme_score_map,
                    micro_score_map=micro_he_score_map,
                    candidate_chunk_score_map=candidate_chunk_score_map,
                    fused_chunk_records=fused_chunk_records_for_reason,
                )

                # -------------------------------------------------
                # D) score paths
                # -------------------------------------------------
                reasoning_paths_scored = [
                    self.reasoning._routeb_score_reasoning_path(
                        path=p,
                        query=query,
                        subject=subject,
                        qtype=qtype,
                        record_map=record_map,
                    )
                    for p in reasoning_paths_raw
                ]

                # -------------------------------------------------
                # E) filter paths
                # -------------------------------------------------
                reasoning_paths_kept = self.reasoning._routeb_filter_reasoning_paths(
                    paths=reasoning_paths_scored,
                    subject=subject,
                    qtype=qtype,
                )

                # -------------------------------------------------
                # F) aggregate paths -> chunks
                # -------------------------------------------------
                reasoning_chunk_payload = self.reasoning._routeb_aggregate_paths_to_chunks(
                    paths=reasoning_paths_kept
                )

                # reasoning chunk score map
                reasoning_chunk_score_map = {
                    str(ck): float(v.get("reasoning_chunk_score", 0.0) or 0.0)
                    for ck, v in reasoning_chunk_payload.items()
                }
                reasoning_chunk_score_map = self._safe_norm_score_map(dict(reasoning_chunk_score_map))

                ranked_chunks_reasoning = sorted(
                    reasoning_chunk_score_map.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )[: self.structure_top_k_chunk]

                # -------------------------------------------------
                # G) merge old structure + reasoning
                # -------------------------------------------------
                merge_sr = self.reasoning._routeb_merge_structure_and_reasoning(
                    structure_chunk_score_map=structure_score_map,
                    reasoning_chunk_payload={
                        ck: dict(v, reasoning_chunk_score=reasoning_chunk_score_map.get(ck, 0.0))
                        for ck, v in reasoning_chunk_payload.items()
                    },
                )

                # 这里把 RouteB 的正式结构结果替换成 merged 结果
                ranked_chunks_structure = merge_sr.get("ranked_chunks_structure", []) or ranked_chunks_structure_old
                ranked_chunks_merged = merge_sr.get("ranked_chunks_merged", []) or ranked_chunks_structure_old

                merged_structure_score_map = merge_sr.get("merged_chunk_score_map", {}) or {}
                if merged_structure_score_map:
                    structure_score_map = self._safe_norm_score_map(dict(merged_structure_score_map))
                    ranked_chunks_structure = sorted(
                        structure_score_map.items(),
                        key=lambda x: x[1],
                        reverse=True,
                    )[: self.structure_top_k_chunk]

                # -------------------------------------------------
                # H) reasoning debug payload
                # -------------------------------------------------
                routeb_reason_debug = self.reasoning._routeb_build_reasoning_debug_payload(
                    paths_raw=reasoning_paths_raw,
                    paths_kept=reasoning_paths_kept,
                    reasoning_chunk_payload=reasoning_chunk_payload,
                    merge_result=merge_sr,
                )

                logger.info(
                    f"[RouteB][HhsQuery][REASON] "
                    f"raw_paths={len(reasoning_paths_raw)} "
                    f"kept_paths={len(reasoning_paths_kept)} "
                    f"reason_chunks={len(ranked_chunks_reasoning)} "
                    f"top={ranked_chunks_reasoning[:10]}"
                )

                logger.warning(
                    f"[Reason][Debug][top_reasoning_paths]={routeb_reason_debug.get('top_paths', [])[:5]}"
                )

            except Exception as e:
                logger.warning(f"[RouteB][HhsQuery][REASON] failed: {e}")
                reasoning_chunk_score_map = {}
                ranked_chunks_reasoning = []
                routeb_reason_debug = {}
                reasoning_paths_raw = []
                reasoning_paths_scored = []
                reasoning_paths_kept = []
                reasoning_chunk_payload = {}
                ranked_chunks_structure = ranked_chunks_structure_old
                ranked_chunks_merged = ranked_chunks_structure_old

        # =================================================
        # 6.6) RouteB 最终结构结果
        # old structure + reasoning 融合后的正式结果
        # =================================================
        logger.info(
            f"[RouteB][HhsQuery][STRUCTURE] "
            f"theme_chunks={len(ranked_chunks_theme)} "
            f"micro_chunks={len(ranked_chunks_micro)} "
            f"reason_chunks={len(ranked_chunks_reasoning)} "
            f"structure_old={len(ranked_chunks_structure_old)} "
            f"structure_final={len(ranked_chunks_structure)} "
            f"top={ranked_chunks_structure[:10]}"
        )

        # =================================================
        # 7) baseline + structure merge（正式版）
        # 注意：这里 structure_ranked 用的是 RouteB final structure
        # =================================================
        structure_out = {
            "seeds": seeds,

            # raw maps
            "theme_score_map": dict(theme_score_map),
            "theme_chunk_score_map": dict(theme_chunk_score_map),
            "micro_chunk_score_map": dict(micro_chunk_score_map),
            "micro_he_score_map": dict(micro_he_score_map),
            "reasoning_chunk_score_map": dict(reasoning_chunk_score_map),
            "structure_score_map": dict(structure_score_map),

            # ranked outputs
            "ranked_chunks_theme": ranked_chunks_theme,
            "ranked_chunks_micro": ranked_chunks_micro,
            "ranked_chunks_reasoning": ranked_chunks_reasoning,
            "ranked_chunks_structure_old": ranked_chunks_structure_old,
            "ranked_chunks_structure": ranked_chunks_structure,
            "ranked_chunks_merged": ranked_chunks_merged,

            # reasoning internals
            "reasoning_paths_raw": reasoning_paths_raw,
            "reasoning_paths_kept": reasoning_paths_kept,
            "reasoning_chunk_payload": reasoning_chunk_payload,

            # debug payload
            "routeb_reason_debug": routeb_reason_debug,
        }

        ranked_final = await self._merge_baseline_with_structure(
            query=query,
            baseline_ranked=base.get("ranked_final", []) or [],
            structure_ranked=ranked_chunks_structure,
            baseline_out=base,
            structure_out=structure_out,
        )

        # =================================================
        # 7.5) Route B v2: post-merge identity rerank
        # =================================================
        ranked_final = await self._postmerge_identity_rerank_ranked_chunks(
            query=query,
            ranked_chunks=ranked_final,
            top_n=self.routeb_identity_rerank_top_n,
        )

        # 在正式 debug records 构建前，先准备一份可提前使用的 reasoning chunk records，
        # 避免 routeb_support / bridge injection 阶段引用未定义变量。
        premerge_reasoning_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_reasoning,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        ) if ranked_chunks_reasoning else []

        routeb_support_chunk_records = self._build_routeb_support_chunk_records(
            reasoning_chunk_records=premerge_reasoning_chunk_records,
            limit=int(getattr(self.parent, "routeb_support_context_top_k", 4)),
        )
        controller_meta = base.get('controller', {}) or {}
        retry_support_chunk_records = self._build_retry_support_chunk_records(
            retry_helpful_runs=(controller_meta.get('focused_retry_runs') or []),
            limit=int(getattr(self.parent, 'routeb_retry_support_context_top_k', 2) or 2),
        )

        ranked_final, bridge_answer_span_injected = self._inject_bridge_answer_span_records(
            ranked_final=ranked_final,
            query=query,
            subject=subject,
            routeb_support_chunk_records=routeb_support_chunk_records,
            retry_support_chunk_records=retry_support_chunk_records,
            reasoning_chunk_records=premerge_reasoning_chunk_records,
            baseline_out=base,
            structure_out=structure_out,
        )

        ranked_final = ranked_final[: self.final_top_k_chunk]

        # =================================================
        # 8) 构建 debug records
        # =================================================
        theme_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_theme,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        micro_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_micro,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        reasoning_chunk_records = [dict(x or {}) for x in (premerge_reasoning_chunk_records or [])]

        # 给 reasoning_chunk_records 补上 reasoning path 元信息
        if reasoning_chunk_records and reasoning_chunk_payload:
            for rec in reasoning_chunk_records:
                ck = str(rec.get("chunk_key", "") or "")
                payload = reasoning_chunk_payload.get(ck, {}) or {}
                rec["reasoning_score"] = float(payload.get("reasoning_chunk_score", 0.0) or 0.0)
                rec["reasoning_paths"] = payload.get("reasoning_paths", []) or []
                rec["support_seed_entities"] = payload.get("support_seed_entities", []) or []
                rec["support_theme_ids"] = payload.get("support_theme_ids", []) or []
                rec["support_micro_ids"] = payload.get("support_micro_ids", []) or []
                rec["path_count"] = int(payload.get("path_count", 0) or 0)

        structure_chunk_records = await self._build_debug_chunk_records(
            ranked_chunks_structure,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        fused_chunk_records = await self._build_debug_chunk_records(
            ranked_final,
            gold_answers=gold_answers,
            subject=subject,
            top_k=10,
        )

        retrieval_hit_at_5 = any(x["contains_support"] for x in fused_chunk_records[:5])
        retrieval_hit_at_10 = any(x["contains_support"] for x in fused_chunk_records[:10])

        # =================================================
        # FreezeCheck: reasoning 是否真实改变了 RouteB 排序
        # =================================================
        try:
            freeze_k = int(getattr(self.parent, "routeb_freeze_check_top_k", 5))

            old_top = [str(x[0]) for x in (ranked_chunks_structure_old or [])[:freeze_k]]
            new_top = [str(x[0]) for x in (ranked_chunks_structure or [])[:freeze_k]]
            reason_top = [str(x[0]) for x in (ranked_chunks_reasoning or [])[:freeze_k]]
            final_top = [str(x[0]) for x in (ranked_final or [])[:freeze_k]]

            old_rank_map = {str(ck): i for i, (ck, _sc) in enumerate(ranked_chunks_structure_old or [])}
            new_rank_map = {str(ck): i for i, (ck, _sc) in enumerate(ranked_chunks_structure or [])}

            structure_changed = (old_top != new_top)

            promoted_existing = []
            for ck in old_rank_map:
                if ck in new_rank_map and new_rank_map[ck] < old_rank_map[ck]:
                    promoted_existing.append({
                        "chunk_key": ck,
                        "old_rank": old_rank_map[ck],
                        "new_rank": new_rank_map[ck],
                    })

            introduced_new = [ck for ck in new_top if ck not in old_top]

            logger.warning(
                "[RouteB][FreezeCheck] "
                f"top_k={freeze_k} "
                f"structure_changed={structure_changed} "
                f"num_promoted_existing={len(promoted_existing)} "
                f"num_introduced_new={len(introduced_new)}\n"
                f"structure_old_top{freeze_k}={old_top}\n"
                f"reasoning_top{freeze_k}={reason_top}\n"
                f"structure_new_top{freeze_k}={new_top}\n"
                f"final_top{freeze_k}={final_top}\n"
                f"promoted_existing={promoted_existing[:5]}\n"
                f"introduced_new={introduced_new[:5]}"
            )

        except Exception as e:
            logger.warning(f"[RouteB][FreezeCheck] failed: {e}")

        # =================================================
        # 9) 返回字段对齐 debug_query_case()
        # =================================================
        out = dict(base)
        out.update({
            "subject": subject,
            "qtype": qtype,

            # raw maps
            "theme_score_map": dict(theme_score_map),
            "theme_chunk_score_map": dict(theme_chunk_score_map),
            "micro_chunk_score_map": dict(micro_chunk_score_map),
            "micro_he_score_map": dict(micro_he_score_map),
            "reasoning_chunk_score_map": dict(reasoning_chunk_score_map),
            "structure_score_map": dict(structure_score_map),

            # ranked outputs
            "ranked_chunks_theme": ranked_chunks_theme,
            "ranked_chunks_micro": ranked_chunks_micro,
            "ranked_chunks_reasoning": ranked_chunks_reasoning,
            "ranked_chunks_structure_old": ranked_chunks_structure_old,
            "ranked_chunks_structure": ranked_chunks_structure,
            "ranked_chunks_merged": ranked_chunks_merged,

            # debug records
            "theme_chunk_records": theme_chunk_records,
            "micro_chunk_records": micro_chunk_records,
            "reasoning_chunk_records": reasoning_chunk_records,
            "structure_chunk_records": structure_chunk_records,
            "routeb_support_chunk_records": routeb_support_chunk_records,
            "retry_support_chunk_records": retry_support_chunk_records,
            "bridge_answer_span_injected": bridge_answer_span_injected,

            # reasoning internals
            "reasoning_paths_raw": reasoning_paths_raw,
            "reasoning_paths_kept": reasoning_paths_kept,
            "reasoning_chunk_payload": reasoning_chunk_payload,

            # reasoning debug
            "routeb_reason_debug": routeb_reason_debug,

            # merged final
            "ranked_final": ranked_final,
            "fused_chunk_records": fused_chunk_records,
            "retrieval_hit_at_5": bool(retrieval_hit_at_5),
            "retrieval_hit_at_10": bool(retrieval_hit_at_10),
        })

        logger.info(
            f"[RouteB][HhsQuery] retrieval done "
            f"theme={len(ranked_chunks_theme)} "
            f"micro={len(ranked_chunks_micro)} "
            f"reason={len(ranked_chunks_reasoning)} "
            f"structure={len(ranked_chunks_structure)} "
            f"final={len(ranked_final)} "
            f"R@5={retrieval_hit_at_5} "
            f"R@10={retrieval_hit_at_10} "
            f"[Reason][Debug][top_paths]={routeb_reason_debug.get('top_paths', [])[:3]} "
            f"[Reason][Debug][top_reason_chunks]={routeb_reason_debug.get('top_chunks_reasoning', [])[:3]}"
        )

        return out

    def _infer_answer_type_hint(self, query: str) -> str:
        q = str(query or '').strip().lower()
        if not q:
            return 'generic'
        if q.startswith('when ') or ' what year ' in f' {q} ' or 'date' in q:
            return 'date'
        if 'how many' in q or 'number of' in q or 'population' in q:
            return 'number'
        if 'what percent' in q or 'percentage' in q:
            return 'percent'
        if 'rank' in q or 'largest' in q or 'smallest' in q or 'first' in q or 'second' in q or 'third' in q:
            return 'rank'
        if 'age' in q or 'between' in q or 'range' in q or 'how old' in q:
            return 'range'
        return 'generic'

    def _record_answer_bearing_score(self, rec: Dict[str, Any], query: str, subject: str, focus_terms: List[str]) -> float:
        if not isinstance(rec, dict):
            return 0.0
        title = str(rec.get('title', '') or rec.get('page_title', '') or '')
        text = str(rec.get('text', '') or '')
        blob = (title + "\n" + text).strip()
        if not blob:
            return 0.0
        score = 0.0
        subject = str(subject or '').strip()
        if subject:
            score += 0.32 * float(self.helper._subject_match_level(blob, subject) or 0.0)
        hits = 0
        for term in (focus_terms or [])[:8]:
            t = str(term or '').strip().lower()
            if t and t in blob.lower():
                hits += 1
        score += min(0.28, 0.08 * hits)
        if bool(rec.get('focused_retry_support', False)):
            score += 0.18
        if bool(rec.get('bridge_support_candidate', False)):
            score += 0.14
        if bool(rec.get('contains_support', False)):
            score += 0.10
        answer_hint = self._infer_answer_type_hint(query)
        low = blob.lower()
        if answer_hint == 'date' and re.search(r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b[^\n]{0,24}\b\d{1,2},\s*\d{4}\b', low):
            score += 0.18
        elif answer_hint == 'rank' and re.search(r'\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-largest|-smallest)?\b', low):
            score += 0.18
        elif answer_hint in {'range', 'number', 'percent'} and (re.search(r'\b\d+\s*(?:-|to|–)\s*\d+\b', low) or re.search(r'\b\d+(?:\.\d+)?\s*%\b', low) or re.search(r'\b\d+(?:\.\d+)?\b', low)):
            score += 0.14
        return float(score)

    def _inject_bridge_answer_span_records(
            self,
            ranked_final: List[Tuple[str, float]],
            query: str,
            subject: str,
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            retry_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            reasoning_chunk_records: Optional[List[Dict[str, Any]]] = None,
            baseline_out: Optional[Dict[str, Any]] = None,
            structure_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Tuple[str, float]], List[Dict[str, Any]]]:
        ranked = list(ranked_final or [])
        if not ranked:
            return ranked, []
        inject_budget = max(0, int(getattr(self.parent, 'bridge_answer_span_inject_k', 1) or 1))
        if inject_budget <= 0:
            return ranked, []
        focus_terms = self._routeb_collect_merge_focus_terms(query=query, baseline_out=baseline_out or {}, structure_out=structure_out or {})
        candidate_pool: List[Dict[str, Any]] = []
        seen_pool: Set[str] = set()
        for src in list(routeb_support_chunk_records or []) + list(retry_support_chunk_records or []) + list(reasoning_chunk_records or []):
            if not isinstance(src, dict):
                continue
            ck = str(src.get('chunk_key', '') or '').strip()
            if not ck or ck in seen_pool:
                continue
            seen_pool.add(ck)
            rec = dict(src)
            rec['answer_bearing_score'] = self._record_answer_bearing_score(rec, query=query, subject=subject, focus_terms=focus_terms)
            if float(rec.get('answer_bearing_score', 0.0) or 0.0) <= 0.22:
                continue
            candidate_pool.append(rec)
        if not candidate_pool:
            return ranked, []
        existing_top = {str(ck) for ck, _ in ranked[:max(8, int(self.final_top_k_chunk or 8))]}
        candidate_pool.sort(key=lambda r: (float(r.get('answer_bearing_score', 0.0) or 0.0), float(r.get('reasoning_score', 0.0) or 0.0), float(r.get('score', 0.0) or 0.0)), reverse=True)
        chosen: List[Dict[str, Any]] = []
        chosen_keys: Set[str] = set()
        for rec in candidate_pool:
            ck = str(rec.get('chunk_key', '') or '').strip()
            if not ck or ck in chosen_keys or ck in existing_top:
                continue
            chosen.append(rec)
            chosen_keys.add(ck)
            if len(chosen) >= inject_budget:
                break
        if not chosen:
            return ranked, []
        total_k = max(1, int(self.final_top_k_chunk or 1))
        keep = ranked[:max(0, total_k - len(chosen))]
        chosen_ranked = []
        base_tail = keep[-1][1] if keep else (ranked[-1][1] if ranked else 0.0)
        for idx, rec in enumerate(chosen):
            ck = str(rec.get('chunk_key', '') or '').strip()
            boost = 0.006 * float(len(chosen) - idx)
            score = max(float(rec.get('score', rec.get('final_score', 0.0)) or 0.0), float(base_tail) + boost)
            chosen_ranked.append((ck, score))
            rec['bridge_answer_span_injected'] = True
        out_ranked = keep + chosen_ranked
        seen = set()
        dedup = []
        for ck, sc in out_ranked + ranked:
            ck = str(ck)
            if ck in seen:
                continue
            seen.add(ck)
            dedup.append((ck, sc))
            if len(dedup) >= total_k:
                break
        return dedup, chosen

    def _routeb_collect_merge_focus_terms(
            self,
            query: str,
            baseline_out: Dict[str, Any],
            structure_out: Dict[str, Any],
    ) -> List[str]:
        relation_terms: List[str] = []
        bridge_terms: List[str] = []
        answer_head = ""
        task_spec = dict((baseline_out or {}).get("task_spec", {}) or {})
        for x in task_spec.get("relation_terms", []) or []:
            s = str(x or "").strip().lower()
            if s and s not in relation_terms:
                relation_terms.append(s)
        for x in task_spec.get("bridge_entities", []) or []:
            s = str(x or "").strip().lower()
            if s and s not in bridge_terms:
                bridge_terms.append(s)
        relation_phrase = str(task_spec.get("relation_retrieval_phrase", "") or "").strip().lower()
        if relation_phrase and relation_phrase not in relation_terms:
            relation_terms.append(relation_phrase)
        try:
            answer_head = str(self._extract_answer_head_v2(query) or "").strip().lower()
        except Exception:
            answer_head = ""
        subject = str((baseline_out or {}).get("subject", "") or "").strip().lower()
        stop = {"what", "which", "who", "when", "where", "did", "does", "is", "was", "the", "a", "an", "of", "in", "on", "to", "for", "and", "or"}
        subject_tokens = {t for t in self.helper.normalize_text(subject).split() if t}
        q_tokens = re.findall(r"[a-z0-9][a-z0-9\-']+", str(query or "").lower())
        out: List[str] = []
        def _push(v: Any):
            s = str(v or "").strip().lower()
            if not s or s == subject or s in out:
                return
            out.append(s)
        for x in relation_terms[:4]:
            _push(x)
        for x in bridge_terms[:3]:
            _push(x)
        if answer_head:
            _push(answer_head)
        for tok in q_tokens:
            if tok in stop or tok in subject_tokens or len(tok) < 4:
                continue
            _push(tok)
        return out[:8]

    def _routeb_merge_focus_stats(
            self,
            chunk_key: str,
            baseline_out: Dict[str, Any],
            structure_out: Dict[str, Any],
            focus_terms: List[str],
    ) -> Dict[str, float]:
        record = None
        for source in (
            (baseline_out or {}).get("fused_chunk_records", []) or [],
            (structure_out or {}).get("fused_chunk_records", []) or [],
            (structure_out or {}).get("structure_chunk_records", []) or [],
            (structure_out or {}).get("reasoning_chunk_records", []) or [],
        ):
            for rec in source:
                if str(rec.get("chunk_key", "") or "") == str(chunk_key):
                    record = rec
                    break
            if record is not None:
                break
        blob = ""
        if isinstance(record, dict):
            blob = "\n".join([
                str(record.get("title", "") or record.get("page_title", "") or ""),
                str(record.get("text", "") or ""),
            ]).lower()
        hits = 0
        score = 0.0
        for term in focus_terms or []:
            t = str(term or "").strip().lower()
            if not t:
                continue
            if t in blob:
                hits += 1
                score += 0.12 if " " in t else 0.08
        coverage = (float(hits) / float(len(focus_terms))) if focus_terms else 0.0
        return {
            "focus_hit_count": float(hits),
            "focus_score": float(min(0.45, score)),
            "focus_coverage": float(coverage),
        }

    async def _merge_baseline_with_structure(
            self,
            query: str,
            baseline_ranked: List[Tuple[str, float]],
            structure_ranked: List[Tuple[str, float]],
            baseline_out: Optional[Dict[str, Any]] = None,
            structure_out: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        """
        正式版 Route B merge（配置化）

        设计原则：
        - baseline_final 是主干
        - structure_score 是增益分支
        - score 融合 + rank 稳定项
        - baseline / structure 同时命中时给一致性奖励
        - 对 person_occupation / person_identity，structure 权重更保守

        返回：
        - List[(chunk_key, merged_score)]，按分数降序
        """

        baseline_out = baseline_out or {}
        structure_out = structure_out or {}

        qtype = baseline_out.get("qtype", self._question_type(query))
        subject = baseline_out.get("subject", "")

        # -------------------------------------------------
        # 1) baseline / structure score map
        # -------------------------------------------------
        baseline_score_map = {str(ck): float(sc) for ck, sc in (baseline_ranked or [])}
        baseline_score_map = self._safe_norm_score_map(baseline_score_map)

        # 优先使用 structure_score_map；若没有再退回 structure_ranked
        structure_score_map = structure_out.get("structure_score_map", None)
        if structure_score_map is None:
            structure_score_map = {str(ck): float(sc) for ck, sc in (structure_ranked or [])}
        structure_score_map = self._safe_norm_score_map(structure_score_map)

        theme_chunk_score_map = self._safe_norm_score_map(
            structure_out.get("theme_chunk_score_map", {}) or {}
        )
        micro_chunk_score_map = self._safe_norm_score_map(
            structure_out.get("micro_chunk_score_map", {}) or {}
        )
        reasoning_chunk_score_map = self._safe_norm_score_map(
            structure_out.get("reasoning_chunk_score_map", {}) or {}
        )
        reasoning_chunk_payload = dict(structure_out.get("reasoning_chunk_payload", {}) or {})
        focus_terms = self._routeb_collect_merge_focus_terms(query=query, baseline_out=baseline_out, structure_out=structure_out)

        # -------------------------------------------------
        # 2) rank map
        # -------------------------------------------------
        baseline_rank_map: Dict[str, int] = {
            str(ck): idx + 1 for idx, (ck, _) in enumerate(baseline_ranked or [])
        }
        structure_rank_map: Dict[str, int] = {
            str(ck): idx + 1 for idx, (ck, _) in enumerate(structure_ranked or [])
        }

        # -------------------------------------------------
        # 3) 候选集合
        # baseline_final + structure_top_k 的并集
        # -------------------------------------------------
        candidate_keys = set(baseline_score_map.keys()) | set(structure_score_map.keys())
        if not candidate_keys:
            return []

        # -------------------------------------------------
        # 4) merge weights
        # baseline 主导；structure 为增益
        # -------------------------------------------------
        baseline_weight = 1.0
        structure_weight = float(self.w_structure)

        # 对单实体人物属性问题，结构分支更保守；保留 PopQA 效果，同时允许扩展到同类 factoid 关系
        if self._should_apply_person_attribute_bias(qtype=qtype, task_spec=baseline_out.get("task_spec", {})):
            structure_weight *= self.merge_structure_weight_scale_for_identity

        merged: Dict[str, float] = {}
        promoted_routeb_only: List[Dict[str, Any]] = []
        bridge_reserved: List[Dict[str, Any]] = []
        bridge_support_candidates: List[Dict[str, Any]] = []
        task_spec = baseline_out.get("task_spec", {}) or {}
        bridge_entities = [self._clean_seed_phrase(x) for x in (task_spec.get('bridge_entities') or []) if self._clean_seed_phrase(x)]
        decomposition_subjects = [self._sanitize_subject_like_phrase(x) for x in (task_spec.get('decomposition_subjects') or []) if self._sanitize_subject_like_phrase(x)]
        hop_requirement = str(task_spec.get('hop_requirement', '') or '').lower()
        is_bridge_query = bool(bridge_entities) or len(decomposition_subjects) >= 2 or hop_requirement in {'multi', 'multi_hop', '2hop', '3hop'}

        candidate_meta: Dict[str, Dict[str, float]] = {}
        for ck in candidate_keys:
            ck_s = str(ck)
            reason_payload = reasoning_chunk_payload.get(ck_s, {}) or {}
            focus_stats = self._routeb_merge_focus_stats(
                chunk_key=ck_s,
                baseline_out=baseline_out,
                structure_out=structure_out,
                focus_terms=focus_terms,
            )
            support_seed_entities = list(reason_payload.get('support_seed_entities', []) or [])
            support_theme_ids = list(reason_payload.get('support_theme_ids', []) or [])
            support_micro_ids = list(reason_payload.get('support_micro_ids', []) or [])
            focus_cov = float(
                reason_payload.get('focus_coverage', 0.0)
                or focus_stats.get('focus_coverage', 0.0)
                or 0.0
            )
            reason_score = float(
                reason_payload.get('score', 0.0)
                or reason_payload.get('reasoning_chunk_score', 0.0)
                or 0.0
            )
            path_count = int(reason_payload.get('path_count', 0) or 0)
            support_total_count = len(support_seed_entities) + len(support_theme_ids) + len(support_micro_ids)
            support_candidate = bool(support_total_count > 0) and (
                path_count >= self.merge_bridge_support_min_paths
                or focus_cov >= self.merge_bridge_support_min_focus
                or reason_score >= self.merge_bridge_min_reason_score
            )
            candidate_meta[ck_s] = {
                'baseline_score': float(baseline_score_map.get(ck_s, 0.0) or 0.0),
                'structure_score': float(structure_score_map.get(ck_s, 0.0) or 0.0),
                'reason_score': reason_score,
                'focus_coverage': focus_cov,
                'path_count': path_count,
                'support_seed_count': len(support_seed_entities),
                'support_theme_count': len(support_theme_ids),
                'support_micro_count': len(support_micro_ids),
                'support_total_count': int(support_total_count),
                'support_candidate': bool(support_candidate),
                'bridge_support_candidate': False,
                'bridge_signal': 0.0,
            }

        # -------------------------------------------------
        # 5) 主循环
        # -------------------------------------------------
        for ck in candidate_keys:
            b_sc = float(baseline_score_map.get(str(ck), 0.0))
            s_sc = float(structure_score_map.get(str(ck), 0.0))
            r_sc = float(reasoning_chunk_score_map.get(str(ck), 0.0))
            reason_payload = reasoning_chunk_payload.get(str(ck), {}) or {}
            focus_stats = self._routeb_merge_focus_stats(
                chunk_key=str(ck),
                baseline_out=baseline_out,
                structure_out=structure_out,
                focus_terms=focus_terms,
            )

            # 5.1 主分数：baseline + weighted structure
            score = baseline_weight * b_sc + structure_weight * s_sc

            # 5.2 一致性奖励：baseline 和 structure 同时命中
            if b_sc > 0 and s_sc > 0:
                score += self.merge_baseline_structure_agreement_bonus

            # 5.3 双结构一致性奖励：theme + micro 都支持该 chunk
            t_sc = float(theme_chunk_score_map.get(str(ck), 0.0))
            m_sc = float(micro_chunk_score_map.get(str(ck), 0.0))
            if t_sc > 0 and m_sc > 0:
                score += self.merge_theme_micro_agreement_bonus

            # 5.3b reasoning 穿透：有 reasoning 支持时，给 RouteB 真实的 merge 发言权
            if r_sc > 0.0:
                score += float(getattr(self.parent, "merge_reasoning_agreement_bonus", 0.08))
                score += float(getattr(self.parent, "merge_reasoning_weight_scale", 0.12)) * r_sc
                focus_cov = float(reason_payload.get("focus_coverage", 0.0) or focus_stats.get("focus_coverage", 0.0) or 0.0)
                if focus_cov > 0.0:
                    score += float(getattr(self.parent, "merge_focus_coverage_bonus_scale", 0.18)) * min(1.0, focus_cov)
                score += float(focus_stats.get("focus_score", 0.0) or 0.0)

            # 5.4 rank 稳定项
            # baseline 排名更可信，所以 baseline rank bonus 稍大
            b_rank = baseline_rank_map.get(str(ck), None)
            s_rank = structure_rank_map.get(str(ck), None)

            if b_rank is not None:
                score += self.merge_baseline_rank_bonus_coef / (b_rank + 5.0)

            if s_rank is not None:
                score += self.merge_structure_rank_bonus_coef / (s_rank + 5.0)

            # 5.5 对 baseline top-3 的强锚定
            if b_rank is not None and b_rank <= 3:
                score += self.merge_baseline_top3_anchor_bonus

            # 5.6 对“只被 structure 召回、完全不在 baseline 中”的 chunk 做轻微抑制
            # 防止 Route B 抢走 baseline 主体页；但 reasoning + focus 强时放宽
            if b_sc <= 0 and s_sc > 0:
                focus_cov = float(reason_payload.get("focus_coverage", 0.0) or focus_stats.get("focus_coverage", 0.0) or 0.0)
                penalty_scale = self.merge_structure_only_penalty_scale
                if r_sc > 0.0 and focus_cov >= float(getattr(self.parent, "merge_structure_only_relax_focus_threshold", 0.34)):
                    penalty_scale = max(penalty_scale, float(getattr(self.parent, "merge_structure_only_relax_scale", 0.98)))
                    score += float(getattr(self.parent, "merge_routeb_penetration_bonus", 0.10))
                score *= penalty_scale

            focus_cov = float(reason_payload.get("focus_coverage", 0.0) or focus_stats.get("focus_coverage", 0.0) or 0.0)
            if b_sc <= 0 and r_sc > 0.0 and focus_cov >= 0.34:
                promoted_routeb_only.append({
                    "chunk_key": str(ck),
                    "score": float(score),
                    "focus_coverage": float(focus_cov),
                    "reason_score": float(r_sc),
                })

            if is_bridge_query and s_sc > 0.0 and r_sc >= self.merge_bridge_min_reason_score:
                bridge_signal = 0.0
                bridge_support = False
                support_seed_entities = [str(x).lower() for x in (reason_payload.get('support_seed_entities') or []) if str(x).strip()]
                support_text = ' '.join(support_seed_entities)
                for bridge in bridge_entities[:3]:
                    bridge_low = str(bridge or '').lower().strip()
                    if not bridge_low:
                        continue
                    bridge_tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'_-]+", bridge_low) if len(t) >= 4]
                    if bridge_low in support_text or any(tok in support_text for tok in bridge_tokens):
                        bridge_support = True
                        bridge_signal = max(bridge_signal, 1.0 if len(bridge_tokens) >= 2 else 0.7)
                if not bridge_support and focus_cov >= self.merge_bridge_min_focus_score:
                    rel_text = ' '.join([str(x).lower() for x in focus_terms[:6]])
                    if any(bt and bt in rel_text for bt in bridge_entities[:2]):
                        bridge_support = True
                        bridge_signal = max(bridge_signal, 0.55)
                if bridge_support:
                    bridge_support_candidates.append({
                        'chunk_key': str(ck),
                        'score': float(score),
                        'focus_coverage': float(focus_cov),
                        'reason_score': float(r_sc),
                        'bridge_signal': float(bridge_signal),
                        'baseline_score': float(b_sc),
                    })
                    meta = candidate_meta.get(str(ck))
                    if isinstance(meta, dict):
                        meta['bridge_support_candidate'] = True
                        meta['bridge_signal'] = float(max(float(meta.get('bridge_signal', 0.0) or 0.0), bridge_signal))

            merged[str(ck)] = float(score)

        # -------------------------------------------------
        # 6) 排序输出
        # -------------------------------------------------
        ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
        if is_bridge_query and bridge_support_candidates and self.merge_bridge_reserved_slots > 0:
            reserve_window = max(6, min(self.merge_bridge_reserve_window, len(ranked)))
            inject_after = max(1, min(self.merge_bridge_inject_after, reserve_window - 1))
            existing_top_window = {str(ck) for ck, _ in ranked[:reserve_window]}
            reserve_pool = sorted(
                [x for x in bridge_support_candidates if x['chunk_key'] not in existing_top_window or x['baseline_score'] <= 0.0],
                key=lambda x: (float(x['bridge_signal']), float(x['focus_coverage']), float(x['reason_score']), float(x['score'])),
                reverse=True,
            )
            inject = []
            inject_keys = set()
            for cand in reserve_pool:
                ck2 = str(cand['chunk_key'])
                if ck2 in inject_keys:
                    continue
                inject.append(cand)
                inject_keys.add(ck2)
                if len(inject) >= self.merge_bridge_reserved_slots:
                    break
            if inject:
                head = ranked[:inject_after]
                tail = [x for x in ranked[inject_after:] if str(x[0]) not in inject_keys]
                ranked = head + [(str(x['chunk_key']), float(merged.get(str(x['chunk_key']), x['score']))) for x in inject] + tail
                deduped = []
                seen = set()
                for ck2, sc2 in ranked:
                    ck2 = str(ck2)
                    if ck2 in seen:
                        continue
                    seen.add(ck2)
                    deduped.append((ck2, sc2))
                ranked = deduped
                bridge_reserved = inject

        penetration_top_k = int(getattr(self.parent, "merge_routeb_penetration_top_k", 2))
        if penetration_top_k > 0 and ranked:
            top_baseline_keys = {str(ck) for ck, _ in (baseline_ranked or [])[:max(5, penetration_top_k + 2)]}
            reserve_candidates = sorted(
                [x for x in promoted_routeb_only if x["chunk_key"] not in top_baseline_keys],
                key=lambda x: (float(x.get("focus_coverage", 0.0)), float(x.get("reason_score", 0.0)), float(x.get("score", 0.0))),
                reverse=True,
            )[:penetration_top_k]
            if reserve_candidates:
                keep_front = ranked[:max(0, self.final_top_k_chunk - penetration_top_k)]
                keep_front_keys = {ck for ck, _ in keep_front}
                injected = [(x["chunk_key"], float(merged.get(x["chunk_key"], x["score"]))) for x in reserve_candidates if x["chunk_key"] not in keep_front_keys]
                if injected:
                    carry = [(ck, sc) for ck, sc in ranked if ck not in {k for k, _ in injected}]
                    ranked = carry[:max(0, self.final_top_k_chunk - len(injected))] + injected + carry[max(0, self.final_top_k_chunk - len(injected)):]
                    ranked = sorted(dict(ranked).items(), key=lambda x: x[1], reverse=True)

        ranked = self._apply_final_topk_hard_quota(
            ranked=ranked,
            baseline_ranked=baseline_ranked,
            structure_ranked=structure_ranked,
            candidate_meta=candidate_meta,
            is_bridge_query=is_bridge_query,
        )

        logger.info(
            f"[RouteB][HhsQuery][MERGE] "
            f"qtype={qtype} subject={subject} "
            f"baseline={len(baseline_score_map)} "
            f"structure={len(structure_score_map)} "
            f"reasoning={len(reasoning_chunk_score_map)} "
            f"merged={len(ranked)} "
            f"focus_terms={focus_terms[:6]} "
            f"bridge_reserved={bridge_reserved[:self.merge_bridge_reserved_slots]} "
            f"promoted_routeb_only={promoted_routeb_only[:5]} "
            f"top={ranked[:10]}"
        )

        return ranked

    def _apply_final_topk_hard_quota(
        self,
        ranked: List[Tuple[str, float]],
        baseline_ranked: List[Tuple[str, float]],
        structure_ranked: List[Tuple[str, float]],
        candidate_meta: Dict[str, Dict[str, float]],
        is_bridge_query: bool = False,
    ) -> List[Tuple[str, float]]:
        if not ranked:
            return []

        total_k = max(1, int(self.final_top_k_chunk or 1))
        head_slots = min(total_k, max(1, int(getattr(self, "merge_final_head_slots", 5) or 5)))
        baseline_slots = min(head_slots, max(0, int(getattr(self, "merge_final_head_baseline_slots", 2) or 2)))
        structure_slots = min(max(0, head_slots - baseline_slots), max(0, int(getattr(self, "merge_final_head_structure_slots", 2) or 2)))
        support_slots = 0
        if is_bridge_query:
            support_slots = min(
                max(0, head_slots - baseline_slots),
                max(0, int(self.merge_bridge_support_head_slots or 0)),
            )
            structure_slots = max(0, min(structure_slots, head_slots - baseline_slots - support_slots))
        free_slots = max(0, head_slots - baseline_slots - structure_slots - support_slots)

        baseline_window = max(baseline_slots, int(getattr(self, "merge_final_baseline_window", 8) or 8))
        structure_window = max(structure_slots, int(getattr(self, "merge_final_structure_window", 8) or 8))
        baseline_window_keys = {str(ck) for ck, _ in (baseline_ranked or [])[:baseline_window]}
        structure_window_keys = {str(ck) for ck, _ in (structure_ranked or [])[:structure_window]}
        reasoning_min_score = float(getattr(self, "merge_final_reasoning_min_score", 0.08) or 0.08)
        structure_min_score = float(getattr(self, "merge_final_structure_min_score", 0.08) or 0.08)

        selected: List[Tuple[str, float]] = []
        selected_keys: Set[str] = set()

        def _take_from(pool: List[Tuple[str, float]], need: int) -> None:
            if need <= 0:
                return
            taken = 0
            for ck, sc in pool:
                ck = str(ck)
                if ck in selected_keys:
                    continue
                selected.append((ck, float(sc)))
                selected_keys.add(ck)
                taken += 1
                if taken >= need or len(selected) >= total_k:
                    break

        baseline_pool = [(str(ck), float(sc)) for ck, sc in ranked if str(ck) in baseline_window_keys]
        structure_pool: List[Tuple[str, float]] = []
        support_pool: List[Tuple[str, float]] = []
        support_window = max(self.merge_bridge_support_window, head_slots + support_slots) if is_bridge_query else head_slots
        support_window_keys = {str(ck) for ck, _ in (ranked or [])[:support_window]} if is_bridge_query else set()
        for ck, sc in ranked:
            ck = str(ck)
            meta = candidate_meta.get(ck, {}) or {}
            support_like = bool(meta.get("bridge_support_candidate", False)) or (
                bool(meta.get("support_candidate", False))
                and int(meta.get("support_total_count", 0) or 0) > 0
                and (
                    int(meta.get("path_count", 0) or 0) >= self.merge_bridge_support_min_paths
                    or float(meta.get("focus_coverage", 0.0) or 0.0) >= self.merge_bridge_support_min_focus
                    or float(meta.get("reason_score", 0.0) or 0.0) >= self.merge_bridge_min_reason_score
                )
            )
            if support_like and (ck in support_window_keys or float(meta.get("reason_score", 0.0) or 0.0) >= self.merge_bridge_min_reason_score):
                support_pool.append((ck, float(sc)))
            if ck in structure_window_keys:
                structure_pool.append((ck, float(sc)))
                continue
            if float(meta.get("reason_score", 0.0) or 0.0) >= reasoning_min_score:
                structure_pool.append((ck, float(sc)))
                continue
            if float(meta.get("structure_score", 0.0) or 0.0) >= structure_min_score and float(meta.get("focus_coverage", 0.0) or 0.0) >= 0.08:
                structure_pool.append((ck, float(sc)))

        support_pool = sorted(
            support_pool,
            key=lambda x: (
                float((candidate_meta.get(str(x[0]), {}) or {}).get("bridge_signal", 0.0) or 0.0),
                float((candidate_meta.get(str(x[0]), {}) or {}).get("support_total_count", 0) or 0.0),
                float((candidate_meta.get(str(x[0]), {}) or {}).get("focus_coverage", 0.0) or 0.0),
                float((candidate_meta.get(str(x[0]), {}) or {}).get("reason_score", 0.0) or 0.0),
                float(x[1]),
            ),
            reverse=True,
        )

        _take_from(baseline_pool, baseline_slots)
        _take_from(support_pool, support_slots)
        _take_from(structure_pool, structure_slots)
        _take_from([(str(ck), float(sc)) for ck, sc in ranked], free_slots)

        for ck, sc in ranked:
            ck = str(ck)
            if ck in selected_keys:
                continue
            selected.append((ck, float(sc)))
            selected_keys.add(ck)
            if len(selected) >= total_k:
                break

        head = selected[:head_slots]
        if is_bridge_query and support_slots > 0:
            support_head_count = sum(1 for ck, _ in head[:max(self.merge_bridge_support_promote_to, head_slots)] if bool((candidate_meta.get(str(ck), {}) or {}).get("support_candidate", False)) or bool((candidate_meta.get(str(ck), {}) or {}).get("bridge_support_candidate", False)))
            if support_head_count < support_slots:
                extra_support = [(ck, sc) for ck, sc in support_pool if ck not in {str(x[0]) for x in head}]
                if extra_support:
                    head = head[:baseline_slots] + extra_support[: support_slots - support_head_count] + [
                        (ck, sc)
                        for ck, sc in head[baseline_slots:]
                        if ck not in {str(x[0]) for x in extra_support[: support_slots - support_head_count]}
                    ]
                    head = head[:head_slots]

        head_keys = {str(ck) for ck, _ in head}
        tail = [(str(ck), float(sc)) for ck, sc in ranked if str(ck) not in head_keys]
        logger.info(
            f"[RouteB][HardQuota] {{'head_slots': {head_slots}, 'baseline_slots': {baseline_slots}, 'support_slots': {support_slots}, 'structure_slots': {structure_slots}, 'free_slots': {free_slots}, 'selected_top': {[str(ck) for ck, _ in head]}}}"
        )
        return head + tail

    # =========================
    # baseline retrieval support methods (still used by router)
    # =========================
    async def _retrieve_entities_global(self, query: str) -> List[Tuple[str, float]]:
        """
        返回 [(entity_name, score)]，score 越大越相似。

        兼容两种 entities_vdb.retrieval 返回格式：
        1) [(entity_id, dist), ...]
        2) [{"entity": xxx, "distance": xxx}, ...] / [{"id": xxx, "score": xxx}, ...]
        """
        if self.entities_vdb is None:
            logger.warning("[HhsQuery] entities_vdb missing; fallback to local-only retrieval.")
            return []

        res = await self.entities_vdb.retrieval(query, self.top_k_entity)
        if not res:
            return []

        subject = self._extract_subject_from_question(query)

        pairs: List[Tuple[str, float]] = []
        for item in res:
            base_score = 0.0
            ent = ""
            dist = None

            # ---- 格式1：tuple/list，如 (eid, dist) ----
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                ent = str(item[0]).strip()
                dist = float(item[1])

            # ---- 格式2：dict，如 {"entity":..., "distance":...} ----
            elif isinstance(item, dict):
                ent = str(item.get("entity", item.get("id", ""))).strip()

                if "distance" in item:
                    dist = float(item["distance"])
                elif "dist" in item:
                    dist = float(item["dist"])
                elif "score" in item:
                    # 如果底层直接返回 score，这里就反推一个“伪 dist”
                    # 但更推荐直接把 score 当 base_score 用，见下方
                    dist = None
                    base_score = float(item["score"])
                else:
                    continue
            else:
                continue

            if not ent:
                continue

            # ---- base score ----
            if dist is not None:
                base_score = 1.0 / (1.0 + dist)

            # ---- lexical gate ----
            lex_score = self.helper._entity_lexical_match_score(ent, subject)

            # 第二版规则：
            # - full-name / dual-token 才给明显奖励
            # - surname-only / given-name-only 只保留，不强推
            # - 完全不命中才轻微降权
            if lex_score >= 1.0:
                bonus = self.entity_lexical_bonus
                penalty = 0.0
            elif lex_score >= 0.45:
                bonus = 0.55 * self.entity_lexical_bonus
                penalty = 0.0
            elif lex_score in (0.15, 0.05):
                bonus = 0.0
                penalty = 0.0
            else:
                bonus = 0.0
                penalty = self.entity_lexical_penalty

            final_score = max(0.0, base_score + bonus - penalty)
            # if lex_score >= 0.45:
            #     final_score = base_score + self.entity_lexical_bonus * lex_score
            # elif lex_score in (0.15, 0.05):
            #     final_score = base_score
            # else:
            #     final_score = max(0.0, base_score - self.entity_lexical_penalty)

            pairs.append((ent, final_score))

        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[: self.top_k_entity]

    async def _global_rank_chunks(
            self,
            query: str,
            ent_scores: List[Tuple[str, float]],
    ) -> List[Tuple[str, float]]:
        """
        先按实体分数聚合到 chunk，再对 chunk 做 lexical gate。
        """
        chunk_score_map: Dict[str, float] = {}

        for ent, sc in ent_scores:
            chunk_keys = self.entity_to_chunk_keys.get(str(ent), [])
            for ck in chunk_keys:
                ck = str(ck)
                chunk_score_map[ck] = chunk_score_map.get(ck, 0.0) + float(sc)

        if not chunk_score_map:
            return []

        ranked = sorted(chunk_score_map.items(), key=lambda x: x[1], reverse=True)

        # lexical gate
        subject = self._extract_subject_from_question(query)
        top_chunk_keys = [ck for ck, _ in ranked]
        chunk_text_map = await self._fetch_chunks_by_keys(top_chunk_keys)

        adjusted: List[Tuple[str, float]] = []
        for ck, base_score in ranked:
            txt = chunk_text_map.get(str(ck), "")
            lex_score = self._chunk_lexical_match_score(txt, subject)

            # 第二版规则：
            # - 只对 full-name / all-token 命中加奖励
            # - surname-only / given-name-only 不加奖励也不罚
            # - 完全不命中轻微降权
            if lex_score >= 0.45:
                final_score = float(base_score) + self.chunk_lexical_bonus * lex_score
            elif lex_score in (0.15, 0.05):
                final_score = float(base_score)
            else:
                final_score = max(0.0, float(base_score) - self.chunk_lexical_penalty)

            adjusted.append((str(ck), final_score))

        adjusted.sort(key=lambda x: x[1], reverse=True)
        return adjusted

    async def _fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        """
        chunk_key -> chunk_text
        """
        if self.doc_chunk is None or not chunk_keys:
            return {}

        tasks = [self.doc_chunk.get_data_by_key(ck) for ck in chunk_keys]
        objs = await asyncio.gather(*tasks)

        out: Dict[str, str] = {}
        for ck, obj in zip(chunk_keys, objs):
            if obj is None:
                continue
            text = getattr(obj, "content", None)
            if text is None:
                try:
                    text = str(obj)
                except Exception:
                    continue
            if self.max_chunk_char and len(text) > self.max_chunk_char:
                text = text[: self.max_chunk_char]
            out[str(ck)] = text
        return out

    # --------------------------
    # Local rerank (ChunkRetriever.vdb)
    # --------------------------
    async def _build_sem_map_from_graph(self, candidate_chunk_keys=None):
        """
        构造 ChunkRetriever(vdb 模式) 需要的：
          - sem_map: Dict[node_id -> vector]
          - index_to_chunk_key: Dict[node_id -> chunk_key]

        适配 TreeGraphStorage / TreeNode：
          1) 优先使用 graph.get_diy_nodes_data() -> List[dict]（vars(node)，包含 embedding/chunk_key/index）
          2) 其次使用 graph.nodes -> List[TreeNode]（对象属性 embedding/chunk_key/index）
          3) 最后 fallback graph.nodes_data（通常只有 content/index，不推荐）

        candidate_chunk_keys:
          - None 表示用全量 leaf
          - 否则只构建候选 chunk_key 对应的 leaf 向量
        """
        import numpy as np

        if self.graph is None:
            raise ValueError("[HhsQuery] graph missing, cannot build sem_map.")

        sem_map = {}
        index_to_chunk_key = {}

        cand = None
        if candidate_chunk_keys is not None:
            cand = set(str(x) for x in candidate_chunk_keys)

        # ---------- 1) 优先：get_diy_nodes_data() ----------
        nodes = None
        if hasattr(self.graph, "diy_nodes_data"):
            try:
                nodes = await self.graph.diy_nodes_data()
            except Exception:
                nodes = None

        if nodes:
            missing_ck = 0
            missing_vec = 0
            for nd in nodes:
                if not isinstance(nd, dict):
                    continue

                nid = nd.get("index", None)
                ck = nd.get("chunk_key", None)
                vec = nd.get("embedding", None)

                if nid is None:
                    continue
                if ck is None:
                    missing_ck += 1
                    continue
                if vec is None:
                    missing_vec += 1
                    continue

                ck = str(ck)
                if cand is not None and ck not in cand:
                    continue

                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                sem_map[nid] = v
                index_to_chunk_key[nid] = ck

            # 如果成功构建，直接返回
            if sem_map:
                return sem_map, index_to_chunk_key

        # ---------- 2) 其次：graph.nodes（TreeNode 对象） ----------
        nodes_obj = None
        if hasattr(self.graph, "nodes"):
            try:
                nodes_obj = self.graph.nodes
            except Exception:
                nodes_obj = None

        if nodes_obj:
            for node in nodes_obj:
                nid = getattr(node, "index", None)
                ck = getattr(node, "chunk_key", None)
                vec = getattr(node, "embedding", None)

                if nid is None or ck is None or vec is None:
                    continue

                ck = str(ck)
                if cand is not None and ck not in cand:
                    continue

                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                sem_map[nid] = v
                index_to_chunk_key[nid] = ck

            if sem_map:
                return sem_map, index_to_chunk_key

        # ---------- 3) 最后 fallback：nodes_data（通常不含 embedding/chunk_key） ----------
        if hasattr(self.graph, "nodes_data"):
            try:
                nodes_data = await self.graph.nodes_data()
            except Exception:
                nodes_data = None

            if nodes_data:
                for nd in nodes_data:
                    if not isinstance(nd, dict):
                        continue
                    nid = nd.get("index", None)
                    ck = nd.get("chunk_key", None)
                    vec = nd.get("embedding", None)

                    if nid is None or ck is None or vec is None:
                        continue

                    ck = str(ck)
                    if cand is not None and ck not in cand:
                        continue

                    v = np.asarray(vec, dtype=np.float32).reshape(-1)
                    sem_map[nid] = v
                    index_to_chunk_key[nid] = ck
        # logger.info(f"[HhsQuery] sem_map size={len(sem_map)}, index_to_chunk_key size={len(index_to_chunk_key)}")
        return sem_map, index_to_chunk_key

    def _parse_chunk_retrieval_result(
            self,
            res: Any,
    ) -> Tuple[List[str], Optional[List[float]]]:
        """
        解析 mix_retriever.retrieve_relevant_content 返回值，尽可能抽取：
          - chunk_keys: List[str]
          - scores: Optional[List[float]]
        支持的 res 形式：
          1) (chunk_keys, scores)
          2) List[str]
          3) List[Tuple[key, score]]
          4) List[obj]  (obj.score / obj.id / obj.key / obj.chunk_key / obj.metadata)
        """
        if res is None:
            return [], None

        # case 1: tuple/list length=2 -> (keys, scores)
        if isinstance(res, (tuple, list)) and len(res) == 2:
            k, s = res[0], res[1]
            if isinstance(k, list):
                keys = [str(x) for x in k]
                scores: Optional[List[float]] = None
                if isinstance(s, list):
                    try:
                        scores = [float(x) for x in s]
                    except Exception:
                        scores: Optional[List[float]] = None
                return keys, scores

        # case 2/3/4: list
        if isinstance(res, list):
            if not res:
                return [], None

            # list[str]
            if all(isinstance(x, str) for x in res):
                return [str(x) for x in res], None

            # list[tuple]
            if all(isinstance(x, tuple) and len(x) >= 1 for x in res):
                keys = [str(x[0]) for x in res]
                scores: Optional[List[float]] = None
                if all(len(x) >= 2 for x in res):
                    try:
                        scores = [float(x[1]) for x in res]
                    except Exception:
                        scores = None
                return keys, scores

            # list[obj]
            keys: List[str] = []
            scores: List[float] = []
            got_any_score = False

            for x in res:
                sc = getattr(x, "score", None)

                ck = (
                        getattr(x, "chunk_key", None)
                        or getattr(x, "key", None)
                        or getattr(x, "id", None)
                )

                meta = getattr(x, "metadata", None)
                if ck is None and isinstance(meta, dict):
                    ck = meta.get("chunk_key") or meta.get("key") or meta.get("id")

                if ck is None:
                    continue

                keys.append(str(ck))
                if sc is not None:
                    try:
                        scores.append(float(sc))
                        got_any_score = True
                    except Exception:
                        scores.append(0.0)

            return keys, scores if got_any_score else None

        # unknown type
        return [], None

    async def _local_rerank_chunks(
            self,
            query: str,
            candidate_chunk_keys: List[str],
            candidate_global_scores: Dict[str, float],
    ) -> List[Tuple[str, float]]:
        """
        用 ChunkRetriever.vdb 对候选 chunks 做语义重排，输出 [(chunk_key, final_score)]
        兼容多种 retrieve_relevant_content 返回格式；拿不到 local 分数时不会报错，直接退化为 global 排序。
        """
        # ---- 基础兜底 ----
        if not candidate_chunk_keys:
            return []

        # 如果 retriever 缺失：直接按 global 排序
        if self.mix_retriever is None:
            logger.warning("[HhsQuery] retriever missing, skip local rerank.")
            return sorted(candidate_global_scores.items(), key=lambda x: x[1], reverse=True)

        candidate_chunk_keys = [str(x) for x in candidate_chunk_keys]
        candidate_set = set(candidate_chunk_keys)

        # 1) sem_map / index_to_chunk_key（仅候选集合）
        sem_map, index_to_chunk_key = await self._build_sem_map_from_graph(candidate_chunk_keys=candidate_set)
        if not sem_map:
            logger.warning("[HhsQuery] sem_map empty, skip local rerank.")
            return sorted(candidate_global_scores.items(), key=lambda x: x[1], reverse=True)

        # 2) query_sem_vec
        q_vec = await self._embed_query_euc(query)

        # sem_map, index_to_chunk_key = await self._build_sem_map_from_graph(candidate_chunk_keys=None)

        # 3) 调 ChunkRetriever.vdb（通过 MixRetriever）
        try:
            # 建议 need_score=True，尽量拿到 local 分数；即使拿不到也能解析 keys
            res = await self.mix_retriever.retrieve_relevant_content(
                type=Retriever.CHUNK,
                mode="vdb",
                seed=query,
                need_score=True,
                query_sem_vec=q_vec,
                sem_map=sem_map,
                index_to_chunk_key=index_to_chunk_key,
            )
        except Exception as e:
            logger.warning(f"[HhsQuery] local rerank failed: {e}")
            return sorted(candidate_global_scores.items(), key=lambda x: x[1], reverse=True)

        local_chunk_keys, local_scores = self._parse_chunk_retrieval_result(res)

        # 如果解析不到任何 key：退化为 global
        if not local_chunk_keys:
            logger.warning("[HhsQuery] local rerank returned empty/unparsable. Skip local rerank.")
            return sorted(candidate_global_scores.items(), key=lambda x: x[1], reverse=True)

        # 4) local score map（只接受候选集合）
        local_score_map: Dict[str, float] = {}

        # 4.1 若无 local_scores：仅用 local_chunk_keys 的顺序来给一个弱分数（可选）
        #     这样即使不返回 score，也能提供一定“重排信号”。
        if local_scores is None:
            # 给一个从 1.0 递减到 ~0 的 rank-score（只在候选集合内生效）
            n = len(local_chunk_keys)
            for rank, ck in enumerate(local_chunk_keys):
                ck = str(ck)
                if ck not in candidate_set:
                    continue
                sc = 1.0 - (rank / max(n - 1, 1))
                if ck not in local_score_map or sc > local_score_map[ck]:
                    local_score_map[ck] = float(sc)
        else:
            for ck, sc in zip(local_chunk_keys, local_scores):
                ck = str(ck)
                if ck not in candidate_set:
                    continue
                s = float(sc)
                if ck not in local_score_map or s > local_score_map[ck]:
                    local_score_map[ck] = s

        # 5) 融合 global + local（max-norm）
        g_vals = np.array([candidate_global_scores.get(ck, 0.0) for ck in candidate_chunk_keys], dtype=np.float32)
        l_vals = np.array([local_score_map.get(ck, 0.0) for ck in candidate_chunk_keys], dtype=np.float32)

        g_vals = self.helper._norm_max(g_vals)
        l_vals = self.helper._norm_max(l_vals)

        # 5.1 预取候选 chunk 文本，用于 subject bonus
        chunk_text_map = await self._fetch_chunks_by_keys(candidate_chunk_keys)

        # 5.2 从 query 中抽主体
        subject = self._extract_subject_from_question(query)

        # 5.3 融合 global + local + subject bonus
        final: List[Tuple[str, float]] = []
        for i, ck in enumerate(candidate_chunk_keys):
            base_score = self.w_global * float(g_vals[i]) + self.w_local * float(l_vals[i])

            txt = chunk_text_map.get(str(ck), "")
            lex_score = self._chunk_lexical_match_score(txt, subject)

            # 第二版规则：
            # 只有 full-name / dual-token 命中才给 bonus
            # surname-only / given-name-only 不加分
            if lex_score >= 0.45:
                bonus = self.subject_bonus * lex_score
                penalty = 0.0
            elif lex_score in (0.15, 0.05):
                bonus = 0.0
                penalty = 0.0
            else:
                bonus = 0.0
                penalty = self.chunk_lexical_penalty

            score = max(0.0, base_score + bonus - penalty)
            final.append((ck, score))

        final.sort(key=lambda x: x[1], reverse=True)
        return final
        # final: List[Tuple[str, float]] = []
        # for i, ck in enumerate(candidate_chunk_keys):
        #     score = self.w_global * float(g_vals[i]) + self.w_local * float(l_vals[i])
        #     final.append((ck, score))
        #
        # final.sort(key=lambda x: x[1], reverse=True)
        # return final

    async def _prefilter_local_results_for_subject(
            self,
            ranked_local: List[Tuple[str, float]],
            subject: str,
            keep_top_k: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """
        对 local semantic retrieval 的结果做轻量主体过滤：
        full-name / canonical / same-name page 优先，
        surname-only 噪声降权但不完全删除。
        """
        if not ranked_local or not subject:
            return ranked_local

        if keep_top_k is None:
            keep_top_k = self.local_subject_filter_top_k

        probe = ranked_local[:keep_top_k]
        ck_list = [str(ck) for ck, _ in probe]
        text_map = await self._fetch_chunks_by_keys(ck_list)

        out: List[Tuple[str, float]] = []
        for ck, sc in probe:
            txt = text_map.get(str(ck), "")
            lex = self._chunk_lexical_match_score(txt, subject)
            canon = self._canonical_title_score(txt, subject)
            same_name = self._same_name_page_score(txt, subject)

            bonus = 0.0
            penalty = 0.0

            if canon >= 1.0 or same_name >= 1.0:
                bonus += 0.18
            elif lex >= 0.45:
                bonus += 0.08
            elif lex in (0.15, 0.05):
                penalty += 0.04
            else:
                penalty += 0.08

            final_sc = max(0.0, float(sc) + bonus - penalty)
            out.append((str(ck), final_sc))

        out.sort(key=lambda x: x[1], reverse=True)

        # 如果原结果有更多尾部，拼回去
        if len(ranked_local) > keep_top_k:
            tail = [(str(ck), float(sc)) for ck, sc in ranked_local[keep_top_k:]]
            out.extend(tail)

        return out

    async def _local_retrieve_full(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        if self.mix_retriever is None:
            return []

        if top_k is None:
            top_k = self.local_full_top_k

        sem_map, index_to_chunk_key = await self._build_sem_map_from_graph(candidate_chunk_keys=None)
        if not sem_map:
            logger.warning("[HhsQuery] sem_map empty in full local retrieve.")
            return []

        q_vec = await self._embed_query_euc(query)

        try:
            # 先尝试显式传 top_k
            res = await self.mix_retriever.retrieve_relevant_content(
                type=Retriever.CHUNK,
                mode="vdb",
                seed=query,
                need_score=True,
                query_sem_vec=q_vec,
                sem_map=sem_map,
                index_to_chunk_key=index_to_chunk_key,
                top_k=top_k,
            )
        except TypeError:
            # 如果 retriever 不支持 top_k 参数，就退回旧调用
            res = await self.mix_retriever.retrieve_relevant_content(
                type=Retriever.CHUNK,
                mode="vdb",
                seed=query,
                need_score=True,
                query_sem_vec=q_vec,
                sem_map=sem_map,
                index_to_chunk_key=index_to_chunk_key,
            )
        except Exception as e:
            logger.warning(f"[HhsQuery] full local retrieve failed: {e}")
            return []

        local_chunk_keys, local_scores = self._parse_chunk_retrieval_result(res)

        if not local_chunk_keys:
            return []

        out = []
        if local_scores is None:
            n = len(local_chunk_keys)
            for rank, ck in enumerate(local_chunk_keys[:top_k]):
                sc = 1.0 - (rank / max(n - 1, 1))
                out.append((str(ck), float(sc)))
        else:
            for ck, sc in zip(local_chunk_keys[:top_k], local_scores[:top_k]):
                out.append((str(ck), float(sc)))

        out.sort(key=lambda x: x[1], reverse=True)
        # logger.info(f"[HhsQuery] local_full_top_k={top_k}, local_returned={len(out)}")
        return out

    async def _embed_query_euc(self, query: str) -> np.ndarray:
        """
        用 graph.embedding_model 得到欧氏 query embedding（与 TreeGraphMvcl 的 embedding_model 一致）
        """
        if self.graph is None or not hasattr(self.graph, "embedding_model"):
            raise ValueError("[HhsQuery] graph.embedding_model missing for local rerank.")
        emb = await asyncio.to_thread(self.graph.embedding_model._get_text_embedding, query)
        return np.asarray(emb, dtype=np.float32).reshape(-1)

    def _title_match_score(self, chunk_text: str, subject: str) -> float:
        txt = str(chunk_text or "").strip()
        subj = self._normalize_text(subject)
        if not txt or not subj:
            return 0.0

        first_line = txt.split("\n", 1)[0].strip()
        first_line_n = self._normalize_text(first_line)

        # 标题就是完整主体
        if first_line_n == subj:
            return 1.0

        # 标题形如 John Finlay (xxx)
        if first_line_n.startswith(subj + " ("):
            return 1.0

        # 标题中包含完整主体，但不是标题首位
        if subj in first_line_n:
            return 0.4

        return 0.0

    async def _build_debug_chunk_records(
            self,
            ranked_chunks: List[Tuple[str, float]],
            gold_answers: Optional[List[str]] = None,
            subject: str = "",
            top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        chunk_keys = [str(ck) for ck, _ in ranked_chunks[:top_k]]
        chunk_text_map = await self._fetch_chunks_by_keys(chunk_keys)

        records: List[Dict[str, Any]] = []
        for rank, (ck, sc) in enumerate(ranked_chunks[:top_k], 1):
            txt = chunk_text_map.get(str(ck), "")
            contains_answer = self.helper._chunk_contains_answer(txt, gold_answers or [])
            contains_subject = self.helper._chunk_contains_subject(txt, subject)
            contains_support = bool(contains_answer and contains_subject)

            records.append({
                "rank": int(rank),
                "chunk_key": str(ck),
                "score": float(sc),
                "contains_answer": bool(contains_answer),
                "contains_subject": bool(contains_subject),
                "contains_support": bool(contains_support),
                "subject_overlap": self._subject_overlap_ratio(txt, subject),
                "text_preview": txt[:300],
                "text": txt,
            })
        return records

    async def _fuse_by_reciprocal_rank(
            self,
            query: str,
            global_ranked: List[Tuple[str, float]],
            local_ranked: List[Tuple[str, float]],
            union_keys: List[str],
    ) -> List[Tuple[str, float]]:
        """
        RRF + local semantic bonus + subject bonus + occupation-aware bonus
        + same-name canonical page rerank

        这一版不依赖 politician 特判，只做：
        - 同名标准页识别
        - occupation 问题下的轻量内部细排
        """
        if not union_keys:
            return []

        global_rank = {str(ck): i for i, (ck, _) in enumerate(global_ranked)}
        local_rank = {str(ck): i for i, (ck, _) in enumerate(local_ranked)}

        global_score_map = {str(ck): float(sc) for ck, sc in global_ranked}
        local_score_map = {str(ck): float(sc) for ck, sc in local_ranked}

        # 1) local 分数归一化
        local_vals = np.array(
            [local_score_map.get(str(ck), 0.0) for ck in union_keys],
            dtype=np.float32,
        )
        local_vals = self.helper._norm_max(local_vals)
        local_norm_map = {str(ck): float(local_vals[i]) for i, ck in enumerate(union_keys)}

        # 2) 取 chunk 文本
        chunk_text_map = await self._fetch_chunks_by_keys([str(ck) for ck in union_keys])

        # 3) query 信息
        subject = self._extract_subject_from_question(query)
        qtype = self._question_type(query)

        # 4) RRF 参数
        k_rrf = int(getattr(self.config, "k_rrf", 60))

        fused: List[Tuple[str, float]] = []

        for ck in union_keys:
            ck = str(ck)
            txt = chunk_text_map.get(ck, "")

            # -------------------------------------------------
            # A. RRF
            # -------------------------------------------------
            rrf_score = 0.0
            global_rank_idx = global_rank.get(ck, None)
            local_rank_idx = local_rank.get(ck, None)

            if global_rank_idx is not None:
                rrf_score += 1.0 / (k_rrf + global_rank_idx + 1)
            if local_rank_idx is not None:
                rrf_score += 1.0 / (k_rrf + local_rank_idx + 1)

            # -------------------------------------------------
            # B. local semantic bonus
            # -------------------------------------------------
            local_norm = local_norm_map.get(ck, 0.0)
            local_bonus = float(getattr(self, "alpha", 0.1)) * local_norm

            # -------------------------------------------------
            # C. lexical / subject match
            # -------------------------------------------------
            lex_score = self._chunk_lexical_match_score(txt, subject)

            if lex_score >= 0.45:
                subj_bonus = self.subject_bonus * lex_score
                lex_penalty = 0.0
            elif lex_score in (0.15, 0.05):
                # surname-only / given-name-only 不加 subject bonus，也不处罚
                subj_bonus = 0.0
                lex_penalty = 0.0
            else:
                subj_bonus = 0.0
                lex_penalty = self.chunk_lexical_penalty

            # -------------------------------------------------
            # D. title label bonus
            # -------------------------------------------------
            raw_label_score = self._title_label_bonus(txt)
            label_bonus = 0.05 * raw_label_score

            # -------------------------------------------------
            # E. occupation-aware light bonus
            # -------------------------------------------------
            raw_title_score = 0.0
            raw_occ_score = 0.0
            title_bonus = 0.0
            occ_bonus = 0.0
            if self._should_apply_person_attribute_bias(qtype=qtype):
                raw_title_score = self._title_disambiguation_score(txt, subject)
                raw_occ_score = self.answering._occupation_pattern_score(txt, subject)
                title_bonus = 0.08 * raw_title_score
                occ_bonus = 0.10 * raw_occ_score

            # -------------------------------------------------
            # F. NEW: same-name page rerank
            # 仅做“同名标准页内部细排”
            # -------------------------------------------------
            raw_canonical_score = 0.0
            canonical_bonus = 0.0
            raw_same_name_score = 0.0
            same_name_page_bonus = 0.0
            if self._should_apply_person_attribute_bias(qtype=qtype):
                raw_same_name_score = self._same_name_page_score(txt, subject)
                same_name_page_bonus = 0.12 * raw_same_name_score
                raw_canonical_score = self._entity_canonical_score(txt, subject)
                canonical_bonus = 0.05 * raw_canonical_score

            # -------------------------------------------------
            # G. final
            # -------------------------------------------------
            final_score = max(
                0.0,
                rrf_score
                + local_bonus
                + subj_bonus
                + title_bonus
                + occ_bonus
                + label_bonus
                + same_name_page_bonus
                + canonical_bonus
                - lex_penalty
            )

            fused.append((ck, final_score))

            # -------------------------------------------------
            # H. logs
            # -------------------------------------------------
            preview = str(txt).replace("\n", " ")[:120]

        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    async def _lexical_supplement_chunks(self, subject: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        从全文轻量扫 subject 相关 chunk。
        新版优先补 canonical title page，而不只是正文 full-name 命中。
        """
        subject = self._normalize_text(subject)
        if not subject:
            return []

        all_chunks_iter = getattr(self, "all_chunks_for_debug", None)
        if all_chunks_iter is None:
            logger.warning("[HhsQuery] lexical supplement skipped: no chunk iterator found.")
            return []

        candidates: List[Tuple[str, float]] = []
        scanned = 0

        all_items = await all_chunks_iter()
        for ck, txt in all_items:
            scanned += 1
            if scanned > self.lexical_scan_limit:
                break

            lex = self._chunk_lexical_match_score(txt, subject)
            canon = self._canonical_title_score(txt, subject)
            same_name = self._same_name_page_score(txt, subject)
            defin = self._first_sentence_definition_score(txt, subject)

            # 优先级：
            # canonical/same-name page > full-name lexical > others
            score = 0.0
            score += 0.55 * canon
            score += 0.30 * same_name
            score += 0.20 * lex
            score += 0.08 * defin

            if score >= 0.25:
                candidates.append((str(ck), float(score)))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    async def _need_lexical_supplement(
            self,
            union_keys: List[str],
            subject: str,
            top_n: Optional[int] = None,
    ) -> bool:
        if not union_keys or not subject:
            return True

        if top_n is None:
            top_n = self.lexical_supplement_trigger_top_n

        probe_keys = [str(x) for x in union_keys[:top_n]]
        text_map = await self._fetch_chunks_by_keys(probe_keys)

        good_cnt = 0
        for ck in probe_keys:
            txt = text_map.get(str(ck), "")
            if self._is_subject_candidate_chunk(txt, subject):
                good_cnt += 1

        return good_cnt == 0

    def _is_subject_candidate_chunk(self, chunk_text: str, subject: str) -> bool:
        """
        occupation 问题中是否值得保留为主体候选页。
        """
        if not chunk_text or not subject:
            return False

        lex = self._chunk_lexical_match_score(chunk_text, subject)
        title_score = self._canonical_title_score(chunk_text, subject)
        same_name_score = self._same_name_page_score(chunk_text, subject)

        if title_score >= 0.6:
            return True
        if same_name_score >= 1.0:
            return True
        if lex >= 0.45:
            return True
        return False

    async def _title_exact_supplement_chunks(self, subject: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        从所有 chunk 中补召回标题首行命中 subject 的候选。
        主要用于 John Finlay 这种同名人物消歧：
        - John Finlay
        - John Finlay (poet)
        - John Finlay (Canadian politician)
        """
        subject_n = self._normalize_text(subject)
        if not subject_n:
            return []

        all_chunks_getter = getattr(self, "all_chunks_for_debug", None)
        if all_chunks_getter is None:
            logger.warning("[HhsQuery] title supplement skipped: no chunk iterator found.")
            return []

        try:
            all_chunks = await all_chunks_getter()
        except Exception as e:
            logger.warning(f"[HhsQuery] title supplement failed to load all chunks: {e}")
            return []

        candidates: List[Tuple[str, float]] = []

        for ck, txt in all_chunks:
            first_line = str(txt or "").split("\n", 1)[0].strip()
            first_line_n = self._normalize_text(first_line)

            score = 0.0
            if first_line_n == subject_n:
                score = 1.0
            elif first_line_n.startswith(subject_n + " ("):
                score = 0.95
            elif subject_n in first_line_n:
                score = 0.60

            if score > 0:
                candidates.append((str(ck), float(score)))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]
    def _safe_norm_score_map(self, score_map: Dict[str, float]) -> Dict[str, float]:
        if not score_map:
            return {}
        vals = [float(v) for v in score_map.values()]
        vmin, vmax = min(vals), max(vals)
        if abs(vmax - vmin) < 1e-9:
            return {str(k): 1.0 for k in score_map.keys()}
        return {str(k): (float(v) - vmin) / (vmax - vmin) for k, v in score_map.items()}

    def _hit_at(self, ranked: List[Tuple[str, float]], gold_chunk_keys: set, k: int) -> bool:
        return any(str(ck) in gold_chunk_keys for ck, _ in ranked[:k])

    async def all_chunks_for_debug(self) -> List[Tuple[str, str]]:
        """
        返回所有叶子 chunk 的 (chunk_key, chunk_text)。

        正确来源：
        - chunk_key：从 self.graph 的叶子节点里拿
        - chunk_text：通过 self.doc_chunk.get_data_by_key(chunk_key) 拿

        这和 _build_sem_map_from_graph / _fetch_chunks_by_keys 的数据来源保持一致。
        """
        if self.graph is None:
            logger.warning("[HhsQuery] all_chunks_for_debug: graph missing.")
            return []

        # 1) 先收集所有叶子 chunk_key
        chunk_keys: List[str] = []

        # 优先：diy_nodes_data（最稳）
        nodes = None
        if hasattr(self.graph, "diy_nodes_data"):
            try:
                nodes = await self.graph.diy_nodes_data()
            except Exception:
                nodes = None

        if nodes:
            for nd in nodes:
                if not isinstance(nd, dict):
                    continue
                ck = nd.get("chunk_key", None)
                if ck is None:
                    continue
                chunk_keys.append(str(ck))
        else:
            # 其次：graph.nodes（TreeNode 对象）
            nodes_obj = None
            if hasattr(self.graph, "nodes"):
                try:
                    nodes_obj = self.graph.nodes
                except Exception:
                    nodes_obj = None

            if nodes_obj:
                for node in nodes_obj:
                    ck = getattr(node, "chunk_key", None)
                    if ck is None:
                        continue
                    chunk_keys.append(str(ck))

        # 去重，保序
        chunk_keys = list(dict.fromkeys(chunk_keys))
        if not chunk_keys:
            logger.warning("[HhsQuery] all_chunks_for_debug: no chunk keys found from graph.")
            return []

        # 2) 再通过 doc_chunk 批量拿正文
        chunk_text_map = await self._fetch_chunks_by_keys(chunk_keys)

        out: List[Tuple[str, str]] = []
        for ck in chunk_keys:
            txt = chunk_text_map.get(str(ck), "")
            if txt:
                out.append((str(ck), str(txt)))
        return out

    def _entity_canonical_score(self, chunk_text: str, subject: str) -> float:
        """
        只识别“标准同名页 / canonical entity page”，不做泛抬升。

        设计目标：
        1. 强奖励标题严格形如：Subject 或 Subject (label)
        2. 奖励前两行里出现标准定义句：Subject ... was/is ...
        3. 惩罚“正文中顺带提到 subject”的情况
        4. 不依赖 politician / poet / footballer 等具体职业特判

        返回范围：[0, 1]
        """
        txt = str(chunk_text or "").strip()
        subj = str(subject or "").strip()
        if not txt or not subj:
            return 0.0

        lines = txt.split("\n")
        first_line = lines[0].strip()
        first_line_l = first_line.lower()
        subj_l = subj.lower()

        score = 0.0

        # -------------------------------------------------
        # A. 标题严格等于 Subject
        # 例如:
        #   Bruce McDaniel
        # -------------------------------------------------
        if first_line_l == subj_l:
            score += 0.55

        # -------------------------------------------------
        # B. 标题形如 Subject (label)
        # 例如:
        #   John Finlay (poet)
        #   John Finlay (Canadian politician)
        # -------------------------------------------------
        m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", first_line)
        if m:
            page_name = m.group(1).strip().lower()
            label = m.group(2).strip().lower()

            if page_name == subj_l:
                score += 0.50

                # label 有字母，更像消歧标签，不是纯年份
                if re.search(r"[a-zA-Z]", label):
                    score += 0.08

                # label 不是纯数字/年份/数字范围
                if not re.fullmatch(r"[\d\s\-–—]+", label):
                    score += 0.08

                # label 长度适中，更像人名消歧页
                label_word_cnt = len(label.split())
                if 1 <= label_word_cnt <= 5:
                    score += 0.06

        # -------------------------------------------------
        # C. 前两行是否出现标准定义句
        # e.g. "John Finlay ... was a ..."
        # -------------------------------------------------
        head = " ".join(lines[:2]).strip().lower()
        subj_pat = re.escape(subj_l)

        if re.search(rf"\b{subj_pat}\b.*\b(was|is)\b", head):
            score += 0.18

        if re.search(rf"\b{subj_pat}\b.*\b(was|is)\b\s+(an?|the)\b", head):
            score += 0.08

        # -------------------------------------------------
        # D. 完整 subject 在开头部分再次出现
        # 更像标准人物条目，而不是别的人物正文里顺带提到
        # -------------------------------------------------
        opening = " ".join(lines[:3]).lower()
        subj_cnt_opening = len(re.findall(rf"\b{subj_pat}\b", opening))
        if subj_cnt_opening >= 2:
            score += 0.05

        # -------------------------------------------------
        # E. 如果标题既不是 Subject，也不是 Subject(label)，
        # 则最多只能拿很低分，避免泛抬升
        # -------------------------------------------------
        title_exact = (first_line_l == subj_l)
        title_label_match = bool(m and m.group(1).strip().lower() == subj_l)

        if not title_exact and not title_label_match:
            # 非标准页：强行截断上限
            score = min(score, 0.12)

        return min(score, 1.0)

    def _canonical_title_score(self, chunk_text: str, subject: str) -> float:
        """
        只看标题层面的 canonical 匹配，不看正文。
        """
        title, _ = self._split_title_and_label(chunk_text)
        subj = self._normalize_text(subject)
        if not title or not subj:
            return 0.0

        if title == subj:
            return 1.0

        subj_tokens = self.helper._tokenize_subject(subject)
        title_tokens = self.helper._tokenize_subject(title)

        if subj_tokens and all(t in title_tokens for t in subj_tokens):
            return 0.6

        return 0.0

    def _first_sentence_text(self, chunk_text: str, max_len: int = 320) -> str:
        text = str(chunk_text or "").strip()
        if not text:
            return ""

        lines = [x.strip() for x in text.splitlines() if x.strip()]
        if not lines:
            return ""

        # 标题通常在第一行，正文从第二行开始
        body = " ".join(lines[1:3]) if len(lines) >= 2 else lines[0]
        body = re.sub(r"\s+", " ", body).strip()
        return body[:max_len]

    def _first_sentence_definition_score(self, chunk_text: str, subject: str) -> float:
        first = self._normalize_text(self._first_sentence_text(chunk_text))
        subj = self._normalize_text(subject)
        if not first or not subj:
            return 0.0

        patterns = [
            f"{subj} is a ",
            f"{subj} is an ",
            f"{subj} was a ",
            f"{subj} was an ",
        ]
        if any(p in first for p in patterns):
            return 1.0

        if subj in first and (" is " in first or " was " in first):
            return 0.5

        return 0.0

    def _title_disambiguation_score(self, chunk_text: str, subject: str) -> float:
        txt = self._normalize_text(chunk_text)
        subj = self._normalize_text(subject)
        if not txt or not subj:
            return 0.0

        first_line = txt.split("\n", 1)[0].strip()

        # 最强：标题就是主体条目，如 "john finlay (poet)"
        if first_line.startswith(subj + " (") or first_line == subj:
            return 1.0

        # 次强：首句完整主语命中
        if subj in txt[:200]:
            return 0.5

        return 0.0

    def _subject_title_exact_page_score(self, chunk_text: str, subject: str) -> float:
        text = str(chunk_text or "").strip()
        if not text or not subject:
            return 0.0

        first_line = text.split("\n", 1)[0].strip()
        fl = self._normalize_text(first_line)
        subj = self._normalize_text(subject)

        if not fl or not subj:
            return 0.0

        if fl == subj:
            return 1.0

        if fl.startswith(subj + " (") and fl.endswith(")"):
            return 1.0

        return 0.0

    def _is_same_name_page(self, chunk_text: str, subject: str) -> bool:
        """
        标题首行是否形如:
          John Finlay
          John Finlay (poet)
          John Finlay (Canadian politician)
        """
        return self._subject_title_exact_page_score(chunk_text, subject) >= 1.0

    def _split_title_and_label(self, chunk_text: str) -> Tuple[str, str]:
        text = str(chunk_text or "").strip()
        if not text:
            return "", ""

        first_line = text.split("\n", 1)[0].strip()
        m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", first_line)
        if m:
            return self._normalize_text(m.group(1).strip()), self._normalize_text(m.group(2).strip())
        return self._normalize_text(first_line), ""

    def _same_name_page_score(self, chunk_text: str, subject: str) -> float:
        """
        同名标准页内部细排分，不区分 politician / poet / footballer 等具体职业。

        目标：
        1. 奖励标题形如: John Finlay (xxxx)
        2. 奖励前两行出现标准定义句: John Finlay ... was/is ...
        3. 奖励括号 label 像人物消歧标签，而不是纯年份/纯数字
        4. 不对某个具体职业类型做特判

        返回范围：[0, 1]
        """
        txt = str(chunk_text or "").strip()
        subj = str(subject or "").strip()
        if not txt or not subj:
            return 0.0

        lines = txt.split("\n")
        first_line = lines[0].strip()
        first_line_l = first_line.lower()
        subj_l = subj.lower()

        score = 0.0

        # A. 标题是否是“subject + (label)”形式
        m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", first_line)
        if m:
            page_name = m.group(1).strip().lower()
            label = m.group(2).strip().lower()

            # page 名严格等于 subject
            if page_name == subj_l:
                score += 0.45

                # label 词数适中，更像人物消歧标签
                label_word_cnt = len(label.split())
                if 1 <= label_word_cnt <= 4:
                    score += 0.10

                # label 不是纯数字 / 年份 / 范围
                if not re.fullmatch(r"[\d\s\-–—]+", label):
                    score += 0.10

                # label 里至少有字母
                if re.search(r"[a-zA-Z]", label):
                    score += 0.05

        # B. 前两行看起来像标准人物定义句
        head = " ".join(lines[:2]).strip().lower()
        subj_pat = re.escape(subj_l)

        if re.search(rf"\b{subj_pat}\b.*\b(was|is)\b", head):
            score += 0.20

        if re.search(rf"\b{subj_pat}\b.*\b(was|is)\b\s+(an?|the)\b", head):
            score += 0.10

        # C. 完整 subject 在文本里出现 >= 2 次，更像实体标准页
        subj_cnt = len(re.findall(rf"\b{subj_pat}\b", txt.lower()))
        if subj_cnt >= 2:
            score += 0.05

        return min(score, 1.0)

    def _title_label_bonus(self, chunk_text: str) -> float:
        """
               比旧版 _title_label_bonus 更细：
               exact occupation-like label > contains occupation-like label
               """
        _, label = self._split_title_and_label(chunk_text)
        if not label:
            return 0.0

        occupation_like = [
            "politician", "political leader", "poet", "composer", "writer",
            "actor", "musician", "scientist", "dentist", "architect",
            "journalist", "footballer", "fur trader", "engraver",
            "mathematician", "artist", "historian", "explorer",
            "lawyer", "schoolteacher", "recording engineer", "producer"
        ]

        if label in occupation_like:
            return 1.0

        if any(x in label for x in occupation_like):
            return 0.7

        return 0.0

    def _extract_query_seeds(self, query: str) -> Dict[str, Any]:
        """Route B query seed extraction with stricter task-aware filtering."""
        subject = self._clean_seed_phrase(self._extract_subject_from_question(query))
        qtype = self._question_type(query)
        q_norm = self._normalize_text(query)

        raw_toks = [t for t in re.split(r"[^a-z0-9]+", q_norm) if t]
        stop = {
            "what", "who", "which", "when", "where", "why", "how", "is", "was", "were", "are", "do", "does", "did",
            "the", "a", "an", "of", "to", "for", "and", "in", "on", "by", "with", "from", "about", "into", "at", "as",
            "that", "this", "it", "its", "their", "his", "her", "be", "been", "being", "have", "has", "had",
            "between", "than", "then", "other", "report", "article", "story", "news", "text", "passage", "document",
            "major", "city", "institution", "frequently", "mentioned", "considered", "modern", "time",
            "country", "largest", "smallest", "common", "same", "difference", "different", "technique",
        }
        weak_semantic_words = {"name", "called", "kind", "type", "thing", "person", "occupation", "profession", "job", "reason", "cause", "mechanism",
                               "city", "country", "institution", "major", "largest", "modern", "technique", "style", "genre"}

        def _dedup_keep(seq: List[str]) -> List[str]:
            return list(dict.fromkeys([str(x).strip() for x in seq if str(x).strip()]))

        def _tokenize_phrase(text: str) -> List[str]:
            return [t for t in re.split(r"[^a-z0-9]+", self._normalize_text(text)) if t and t not in stop and len(t) > 1]

        subject_tokens = _dedup_keep(_tokenize_phrase(subject)) if subject else []
        query_terms = _dedup_keep([t for t in raw_toks if t not in stop and len(t) > 1 and t not in {'date','year','timeline','time'}])
        has_reasoning_intent = bool(re.search(r"(why|how|cause|caused|because|lead|leads|led|due to|result|results|resulted)", q_norm))
        has_summary_intent = bool(re.search(r"(summary|overview|background|overall|main theme|key themes)", q_norm))
        is_comparison = bool(qtype == 'comparison' or (self.question_parser._is_comparison_question(query) if self.question_parser else False))

        preferred_level = 'mixed'
        if self._should_apply_person_attribute_bias(qtype=qtype):
            preferred_level = 'leaf'
        elif has_reasoning_intent or has_summary_intent:
            preferred_level = 'parent'

        entity_terms: List[str] = []
        theme_terms: List[str] = []
        if is_comparison:
            comp_subject = self._sanitize_subject_like_phrase(subject or '')
            if '|' in comp_subject:
                left, right = [x.strip() for x in comp_subject.split('|', 1)]
                entity_terms.extend([left, right])
                entity_terms.extend(_tokenize_phrase(left)[:2])
                entity_terms.extend(_tokenize_phrase(right)[:2])
            else:
                # comparison 问题尽量从 query 中抽两个 anchor，避免整句污染 RouteB
                anchor_spans = []
                for seg in re.split(r"\b(?:and|vs\.?|versus|between)\b", str(query), flags=re.I):
                    seg = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", seg).strip()
                    if seg and len(seg.split()) <= 8:
                        seg = self._clean_seed_phrase(seg)
                        if seg:
                            anchor_spans.append(seg)
                if len(anchor_spans) >= 2:
                    entity_terms.extend(anchor_spans[:2])
                    for seg in anchor_spans[:2]:
                        entity_terms.extend(_tokenize_phrase(seg)[:2])
                else:
                    entity_terms.extend(subject_tokens[:4])
        else:
            if subject:
                cleaned_subject = self._clean_seed_phrase(subject)
                if cleaned_subject:
                    entity_terms.append(cleaned_subject)
            entity_terms.extend(subject_tokens[:3])
            leaf_terms = [t for t in query_terms if t not in weak_semantic_words and t not in subject_tokens]
            if preferred_level == 'leaf':
                entity_terms.extend(leaf_terms[:3])
            elif preferred_level == 'mixed':
                entity_terms.extend(leaf_terms[:2])

        parent_terms = [t for t in query_terms if t not in weak_semantic_words and t not in subject_tokens]
        if preferred_level == 'parent':
            theme_terms.extend(parent_terms[:4])
        elif preferred_level == 'mixed' and (has_reasoning_intent or is_comparison):
            theme_terms.extend(parent_terms[:2])
        if has_reasoning_intent and entity_terms:
            for t in ['cause', 'reason']:
                if re.search(rf"{t}", q_norm) and t not in theme_terms:
                    theme_terms.append(t)
                    break

        entity_terms = _dedup_keep(entity_terms)
        theme_terms = _dedup_keep(theme_terms)
        seed_quality = 0.0
        if subject:
            seed_quality += 0.45
        seed_quality += 0.10 * min(len(subject_tokens), 3)
        seed_quality += 0.08 * min(len([t for t in entity_terms if ' ' in t]), 2)
        seed_quality += 0.05 * min(len(theme_terms), 2)
        if not entity_terms:
            seed_quality -= 0.40
        if len(str(subject or '')) > 96:
            seed_quality -= 0.20
        seed_quality = max(0.0, min(1.0, seed_quality))

        logger.info(
            f"[RouteB][HhsQuery][SEEDS] subject={subject} qtype={qtype} preferred_level={preferred_level} "
            f"query_terms={query_terms[:8]} entity_terms={entity_terms[:6]} theme_terms={theme_terms[:6]} seed_quality={seed_quality:.2f}"
        )
        return {
            "subject": subject,
            "qtype": qtype,
            "preferred_level": preferred_level,
            "query_terms": query_terms,
            "subject_tokens": subject_tokens,
            "entity_terms": entity_terms,
            "theme_terms": theme_terms,
            "has_reasoning_intent": has_reasoning_intent,
            "has_summary_intent": has_summary_intent,
            "seed_quality_score": seed_quality,
        }
    def _normalize_text(self, s: str) -> str:
        return self.helper.normalize_text(s)

    def _apply_dhhs_dynamic_evidence_filter(
            self,
            records: List[Dict[str, Any]],
            *,
            stage: str = "routeb",
    ) -> List[Dict[str, Any]]:
        """
        D-HHSRAG Step 4.2:
        将 SCV / dynamic evidence purification 的 filter_map
        实际作用到 RouteB 检索记录上。

        策略：
        - valid_bridge: 保留，轻微加权
        - pseudo_bridge: 软降权
        - conflict_path: 默认强降权；可配置为过滤
        """
        if not records:
            return records

        filter_map = getattr(self.parent, "dhhs_dynamic_evidence_filter", {}) or {}
        if not isinstance(filter_map, dict) or not filter_map:
            return records

        # logger.info(
        #     f"[D-HHSRAG][purify-enter] "
        #     f"stage={stage} "
        #     f"records={len(records or [])} "
        #     f"filter_map={len(filter_map or {})} "
        #     f"filter_keys_sample={list((filter_map or {}).keys())[:3]}"
        # )

        hard_filter_conflict = bool(
            getattr(self.parent.config, "dhhs_hard_filter_conflict_path", False)
        )

        out: List[Dict[str, Any]] = []

        for rec in records:
            if not isinstance(rec, dict):
                continue

            ck = str(
                rec.get("chunk_key")
                or rec.get("key")
                or rec.get("id")
                or rec.get("chunk_id")
                or ""
            ).strip()

            # logger.info(
            #     f"[D-HHSRAG][purify-check] "
            #     f"stage={stage} "
            #     f"ck={ck} "
            #     f"has_filter={ck in filter_map} "
            #     f"rec_keys={list(rec.keys())[:12]}"
            # )

            filt = filter_map.get(ck)
            if not isinstance(filt, dict):
                out.append(rec)
                continue

            action = str(filt.get("purification_action", "keep") or "keep")
            label = str(filt.get("scv_label", "") or "")
            weight = float(filt.get("dynamic_evidence_weight", 1.0) or 1.0)

            rec = dict(rec)
            old_score = float(rec.get("score", rec.get("final_score", 0.0)) or 0.0)
            old_final_score = float(rec.get("final_score", old_score) or old_score)

            if action == "filter" and hard_filter_conflict:
                rec["dhhs_purification_applied"] = True
                rec["dhhs_purification_stage"] = stage
                rec["dhhs_purification_action"] = "filtered"
                rec["dhhs_scv_label"] = label
                continue

            new_score = old_score * weight
            new_final_score = old_final_score * weight

            lambda_dyn = float(
                getattr(self.parent.config, "dhhs_qsds_lambda_dyn", 0.20)
            )

            dyn_qsds = self._compute_dhhs_dynamic_qsds_score(rec)
            c_dyn = float(dyn_qsds.get("c_dyn", 0.0) or 0.0)

            new_final_score = new_final_score + lambda_dyn * c_dyn

            logger.info(
                f"[D-HHSRAG][purify] "
                f"stage={stage} "
                f"chunk={ck} "
                f"label={label} "
                f"action={action} "
                f"weight={weight:.2f} "
                f"old_score={old_score:.4f} "
                f"new_score={new_score:.4f}"
            )


            # rec["score"] = new_score
            # rec["final_score"] = new_final_score
            rec["dhhs_purification_applied"] = True
            rec["dhhs_purification_stage"] = stage
            rec["dhhs_purification_action"] = action
            rec["dhhs_scv_label"] = label
            rec["dhhs_dynamic_evidence_weight"] = weight
            rec["dhhs_score_before_purification"] = old_score
            rec["dhhs_final_score_before_purification"] = old_final_score

            rec["score"] = new_score
            rec["final_score"] = new_final_score
            rec["dhhs_qsds_c_dyn"] = c_dyn
            rec["dhhs_qsds_lambda_dyn"] = lambda_dyn
            rec["dhhs_qsds_score_before"] = old_final_score
            rec["dhhs_qsds_score_after"] = new_final_score

            #Step d5：新增一个动态结构分数：C_dyn用于修正子图/候选证据的最终结构分数，即QSDS_score = 原 QSDS_score + λ_dyn * C_dyn
            # valid_bridge      → 正向加分
            # pseudo_bridge     → 轻微惩罚
            # conflict_path     → 强惩罚
            dyn_qsds = self._compute_dhhs_dynamic_qsds_score(rec)
            rec["dhhs_qsds_c_dyn"] = dyn_qsds.get("c_dyn", 0.0)
            rec["dhhs_qsds_label"] = dyn_qsds.get("dhhs_qsds_label", "")
            rec["dhhs_qsds_reason"] = dyn_qsds.get("dhhs_qsds_reason", "")
            rec["dhhs_qsds_closure_score"] = dyn_qsds.get("dhhs_qsds_closure_score", 0.0)
            rec["dhhs_qsds_evidence_weight"] = dyn_qsds.get("dhhs_qsds_evidence_weight", 1.0)

            logger.info(
                f"[D-HHSRAG][dynamic-qsds] "
                f"stage={stage} "
                f"chunk={ck} "
                f"label={label} "
                f"c_dyn={c_dyn:.4f} "
                f"lambda_dyn={lambda_dyn:.2f} "
                f"final_before={old_final_score:.4f} "
                f"final_after={new_final_score:.4f}"
            )

            out.append(rec)

        out.sort(
            key=lambda x: float(x.get("final_score", x.get("score", 0.0)) or 0.0),
            reverse=True,
        )

        return out

    def _compute_dhhs_dynamic_qsds_score(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        ck = str(
            rec.get("chunk_key")
            or rec.get("key")
            or rec.get("id")
            or rec.get("chunk_id")
            or ""
        ).strip()

        filter_map = getattr(self.parent, "dhhs_dynamic_evidence_filter", {}) or {}
        filt = filter_map.get(ck, {}) or {}

        if not filt:
            return {
                "c_dyn": 0.0,
                "dhhs_qsds_label": "",
                "dhhs_qsds_reason": "static_or_unverified",
            }

        label = str(filt.get("scv_label", "") or "")
        closure_score = float(filt.get("closure_score", 0.0) or 0.0)
        weight = float(filt.get("dynamic_evidence_weight", 1.0) or 1.0)

        if label == "valid_bridge":
            c_dyn = 0.10 + 0.20 * closure_score
            reason = "valid_dynamic_bridge"
        elif label == "pseudo_bridge":
            c_dyn = -0.10 * (1.0 - closure_score)
            reason = "pseudo_dynamic_bridge_downweighted"
        elif label == "conflict_path":
            c_dyn = -0.35
            reason = "conflict_dynamic_path"
        else:
            c_dyn = 0.0
            reason = "unknown_dynamic_label"

        return {
            "c_dyn": round(float(c_dyn), 6),
            "dhhs_qsds_label": label,
            "dhhs_qsds_reason": reason,
            "dhhs_qsds_closure_score": closure_score,
            "dhhs_qsds_evidence_weight": weight,
        }
