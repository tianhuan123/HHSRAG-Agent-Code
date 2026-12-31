# Core/Evaluation/DynamicBench/runner.py
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from Core.Evaluation.DynamicBench.system_overhead_profiler import SystemOverheadProfiler
except Exception:
    SystemOverheadProfiler = None


def _normalize_text(s: Any) -> str:
    return str(s or "").strip().lower()


def _hit(pred: Any, gold: Any) -> bool:
    p = _normalize_text(pred)
    g = _normalize_text(gold)
    return bool(p and g and (g in p or p in g))


def _safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d or {}
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
    return cur


class DynamicBenchmarkRunner:
    async def run_paper_protocol(self, manifest, out_dir, *, method="D-HHSRAG",
                                 token_counter=None, update_ready=None):
        """Opt-in table 4.3/4.4 evaluation; use a fresh engine per manifest."""
        from Core.Evaluation.DynamicBench.paper_eval import run_protocol
        return await run_protocol(self, manifest, out_dir, method=method,
                                  token_counter=token_counter, update_ready=update_ready)

    def __init__(self, digimon):
        self.digimon = digimon
        self._static_built = False

    # =========================================================
    # D-PROFILE-1: system overhead helpers
    # =========================================================
    def _get_system_overhead_profiler(self):
        profiler = getattr(self.digimon, "system_overhead_profiler", None)
        if profiler is None and SystemOverheadProfiler is not None:
            profiler = SystemOverheadProfiler()
            try:
                setattr(self.digimon, "system_overhead_profiler", profiler)
            except Exception:
                pass
        return profiler

    def _extract_system_overhead_profile(self) -> Dict[str, Any]:
        getter = getattr(self.digimon, "get_system_overhead_profile", None)
        if callable(getter):
            try:
                profile = getter()
                if isinstance(profile, dict):
                    return dict(profile)
            except Exception:
                pass
        profiler = self._get_system_overhead_profiler()
        if profiler is not None:
            try:
                return profiler.to_dict()
            except Exception:
                pass
        return dict(getattr(self.digimon, "hhs_system_overhead_profile", {}) or {})

    def _merge_system_overhead_into_summary(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        summary = dict(summary or {})
        profile = self._extract_system_overhead_profile()
        size = profile.get("size", {}) or {}
        timing = profile.get("timing", {}) or {}
        memory = profile.get("memory", {}) or {}

        def pick(*keys, default=0.0):
            for key in keys:
                if key in profile:
                    return profile.get(key)
                if key in timing:
                    return timing.get(key)
                if key in size:
                    return size.get(key)
                if key in memory:
                    return memory.get(key)
            return default

        summary["system_overhead_profile"] = profile
        summary["hypergraph_build_time_sec"] = round(float(pick("hypergraph_build_time_sec", default=0.0) or 0.0), 6)
        summary["hhgcl_train_time_sec"] = round(float(pick("hhgcl_train_time_sec", default=0.0) or 0.0), 6)
        summary["total_static_build_time_sec"] = round(float(summary.get("static_build_time_sec", 0.0) or 0.0), 6)
        summary["avg_query_latency_sec"] = round(float(summary.get("avg_dynamic_query_time_sec", 0.0) or 0.0), 6)

        for key in [
            "num_chunks", "num_entities", "num_micro_hyperedges",
            "num_macro_hyperedges", "num_theme_hyperedges",
            "num_micro_incidence_edges", "num_macro_incidence_edges",
            "num_incidence_edges", "hypergraph_size_v_em_eM",
        ]:
            val = pick(key, default="" if key == "hypergraph_size_v_em_eM" else 0)
            summary[key] = val

        summary["rss_memory_delta_mb"] = round(float(pick("rss_memory_delta_mb", "static_build_rss_delta_mb", default=0.0) or 0.0), 6)
        summary["cuda_peak_memory_mb"] = round(float(pick("cuda_peak_memory_mb", "static_build_cuda_peak_memory_mb", default=0.0) or 0.0), 6)
        return summary

    def _extract_dynamic_qsds(self, out: Any) -> Dict[str, Any]:
        if isinstance(out, dict):
            dynamic_qsds = (
                    out.get("dhhs_dynamic_subgraph_qsds")
                    or _safe_get(out, ["routeb_summary", "dhhs_dynamic_subgraph_qsds"], {})
                    or _safe_get(out, ["public_summary", "dhhs_dynamic_subgraph_qsds"], {})
                    or {}
            )
            if dynamic_qsds:
                return dynamic_qsds

        querier = (
                getattr(self.digimon, "querier", None)
                or getattr(self.digimon, "query_obj", None)
        )

        if querier is not None:
            dynamic_qsds = getattr(querier, "_last_dhhs_dynamic_subgraph_qsds", {}) or {}
            if dynamic_qsds:
                return dynamic_qsds

        return {}

    def _extract_dynamic_selectivity(self, out: Any) -> Dict[str, Any]:
        """
        D-NEW-1.3:
        Extract query-time Selectivity-Aware Dynamic Retrieval diagnostics.

        Preferred sources:
        1. top-level query output: dhhs_dynamic_selectivity
        2. routeb_summary/public_summary mirrors
        3. querier runtime fallback, if available
        """
        if isinstance(out, dict):
            sel = (
                    out.get("dhhs_dynamic_selectivity")
                    or _safe_get(out, ["routeb_summary", "dhhs_dynamic_selectivity"], {})
                    or _safe_get(out, ["public_summary", "dhhs_dynamic_selectivity"], {})
                    or {}
            )
            if isinstance(sel, dict) and sel:
                return dict(sel)

        querier = (
                getattr(self.digimon, "_querier", None)
                or getattr(self.digimon, "query_obj", None)
                or getattr(self.digimon, "querier", None)
        )
        if querier is not None:
            sel = getattr(querier, "_last_dhhs_dynamic_selectivity", {}) or {}
            if isinstance(sel, dict) and sel:
                return dict(sel)

        return {}

    def _extract_dynamic_prrr(self, out: Any) -> Dict[str, Any]:
        """
        D-NEW-2 / D-NEW-6.fix:
        Extract Plan-Retrieve-Reason-Recheck diagnostics.
        """
        if isinstance(out, dict):
            prrr = (
                    out.get("dhhs_dynamic_prrr")
                    or _safe_get(out, ["routeb_summary", "dhhs_dynamic_prrr"], {})
                    or _safe_get(out, ["public_summary", "dhhs_dynamic_prrr"], {})
                    or {}
            )
            if isinstance(prrr, dict) and prrr:
                return dict(prrr)

        querier = (
                getattr(self.digimon, "_querier", None)
                or getattr(self.digimon, "query_obj", None)
                or getattr(self.digimon, "querier", None)
        )
        if querier is not None:
            prrr = getattr(querier, "_last_dhhs_dynamic_prrr", {}) or {}
            if isinstance(prrr, dict) and prrr:
                return dict(prrr)

        return {}

    def _extract_dynamic_structural_annotation(self, out: Any) -> Dict[str, Any]:
        """
        D-NEW-4 / D-NEW-5: extract Dynamic Structural Annotation diagnostics.
        Used by Update-Aware Dynamic-QSDS metrics and paper table aggregation.
        """
        if isinstance(out, dict):
            ann = (
                    out.get("dhhs_dynamic_structural_annotation")
                    or _safe_get(out, ["routeb_summary", "dhhs_dynamic_structural_annotation"], {})
                    or _safe_get(out, ["public_summary", "dhhs_dynamic_structural_annotation"], {})
                    or {}
            )
            if isinstance(ann, dict) and ann:
                return dict(ann)

        querier = (
                getattr(self.digimon, "_querier", None)
                or getattr(self.digimon, "query_obj", None)
                or getattr(self.digimon, "querier", None)
        )
        if querier is not None:
            ann = getattr(querier, "_last_dhhs_dynamic_structural_annotation", {}) or {}
            if isinstance(ann, dict) and ann:
                return dict(ann)

        return {}

    def _extract_dynamic_structural_decision(self, out: Any) -> Dict[str, Any]:
        """
        D-NEW-5.1: extract Dynamic Structural Decision diagnostics.
        """
        if isinstance(out, dict):
            dec = (
                    out.get("dhhs_dynamic_structural_decision")
                    or _safe_get(out, ["routeb_summary", "dhhs_dynamic_structural_decision"], {})
                    or _safe_get(out, ["public_summary", "dhhs_dynamic_structural_decision"], {})
                    or {}
            )
            if isinstance(dec, dict) and dec:
                return dict(dec)

        querier = (
                getattr(self.digimon, "_querier", None)
                or getattr(self.digimon, "query_obj", None)
                or getattr(self.digimon, "querier", None)
        )
        if querier is not None:
            dec = getattr(querier, "_last_dhhs_dynamic_structural_decision", {}) or {}
            if isinstance(dec, dict) and dec:
                return dict(dec)

        return {}

    def _extract_scv_explanations(self, dynamic_insert_out=None, dynamic_out=None):
        """
        D-EVAL-3.2.fix:
        Case-level SCV isolation.

        原则：
        1. 优先只读取当前 case 的 dynamic_insert_out；
        2. 不再从 digimon.dhhs_scv_explanations / querier 全局缓存读取；
        3. 避免后续 case 继承前面 case 的 stale bridge explanation。
        """
        candidates = []

        if isinstance(dynamic_insert_out, dict):
            candidates.extend([
                dynamic_insert_out.get("dhhs_scv_explanations"),
                _safe_get(dynamic_insert_out, ["scv_update", "explanations"], []),
            ])

        # dynamic_out 只作为兜底，但必须按当前 update_id 过滤
        current_update_id = ""
        if isinstance(dynamic_insert_out, dict):
            current_update_id = str(dynamic_insert_out.get("update_id", "") or "")

        if isinstance(dynamic_out, dict):
            candidates.extend([
                dynamic_out.get("dhhs_scv_explanations"),
                _safe_get(dynamic_out, ["routeb_summary", "dhhs_scv_explanations"], []),
                _safe_get(dynamic_out, ["public_summary", "dhhs_scv_explanations"], []),
            ])

        out = []
        seen = set()

        for cand in candidates:
            if isinstance(cand, dict):
                cand = [cand]
            if not isinstance(cand, list):
                continue

            for item in cand:
                if not isinstance(item, dict):
                    continue

                item_update_id = str(item.get("update_id", "") or "")

                # 关键隔离：只保留本次 dynamic_insert 对应的 explanation
                if current_update_id and item_update_id and item_update_id != current_update_id:
                    continue

                key = (
                    item_update_id,
                    str(item.get("chunk_key", "")),
                    str(item.get("bridge_entity", "")),
                    str(item.get("scv_label", "")),
                    str(item.get("scv_reason", "")),
                )

                if key in seen:
                    continue

                seen.add(key)
                out.append(dict(item))

        return out

    def _summarize_scv_explanations(self, explanations):
        explanations = [x for x in (explanations or []) if isinstance(x, dict)]

        label_hist = {}
        reason_hist = {}
        closure_drops = []
        weight_drops = []
        filtered_events = []

        for item in explanations:
            label = str(item.get("scv_label", "") or "unknown")
            reason = str(item.get("scv_reason", "") or "unknown")

            label_hist[label] = label_hist.get(label, 0) + 1
            reason_hist[reason] = reason_hist.get(reason, 0) + 1

            try:
                closure_drops.append(float(item.get("closure_drop", 0.0) or 0.0))
            except Exception:
                pass

            try:
                weight_drops.append(float(item.get("weight_drop", 0.0) or 0.0))
            except Exception:
                pass

            if label in {"pseudo_bridge", "conflict_path"}:
                filtered_events.append(item)

        return {
            "num_events": len(explanations),
            "label_hist": label_hist,
            "reason_hist": reason_hist,
            "num_filtered_or_downweighted_events": len(filtered_events),
            "avg_closure_drop": round(sum(closure_drops) / max(1, len(closure_drops)), 6),
            "avg_weight_drop": round(sum(weight_drops) / max(1, len(weight_drops)), 6),
            "top_events": explanations[:10],
            "filtered_events": filtered_events[:10],
        }

    def _first_number_by_key(self, data: Any, keys: set[str], default: float = 0.0) -> float:
        """
        从嵌套 dict/list 中递归提取第一个匹配 key 的数值。
        用于兼容 dynamic_insert / query_with_details 不同版本的统计字段命名。
        """
        if isinstance(data, dict):
            for k, v in data.items():
                if str(k) in keys:
                    try:
                        return float(v or 0.0)
                    except Exception:
                        return float(default)
            for v in data.values():
                got = self._first_number_by_key(v, keys, default=None)
                if got is not None:
                    return float(got)
        elif isinstance(data, list):
            for x in data:
                got = self._first_number_by_key(x, keys, default=None)
                if got is not None:
                    return float(got)
        return default

    def _extract_dynamic_runtime_stats(self, dynamic_insert_out: Any, dynamic_out: Any = None) -> Dict[str, Any]:
        """
        D-EVAL-1: 汇总动态链路关键观测字段。
        优先从本次 dynamic_insert/query 输出中取；取不到时回退到 GraphRAG / Querier runtime state。
        """
        digimon = self.digimon
        querier = (
                getattr(digimon, "_querier", None)
                or getattr(digimon, "query_obj", None)
                or getattr(digimon, "querier", None)
        )

        index_stats = {}
        scv_stats = {}
        filter_stats = {}

        if isinstance(dynamic_insert_out, dict):
            index_stats = (
                    dynamic_insert_out.get("dynamic_index_stats")
                    or dynamic_insert_out.get("dhhs_dynamic_index_stats")
                    or dynamic_insert_out.get("index_stats")
                    or {}
            )
            scv_stats = (
                    dynamic_insert_out.get("scv_stats")
                    or dynamic_insert_out.get("dhhs_scv_stats")
                    or {}
            )
            filter_stats = (
                    dynamic_insert_out.get("dynamic_evidence_filter_stats")
                    or dynamic_insert_out.get("dhhs_dynamic_evidence_filter_stats")
                    or dynamic_insert_out.get("evidence_filter_stats")
                    or {}
            )

        if not index_stats:
            index_stats = getattr(digimon, "dhhs_dynamic_index_stats", {}) or getattr(querier, "dhhs_dynamic_index_stats", {}) or {}
        if not scv_stats:
            scv_stats = getattr(digimon, "dhhs_scv_stats", {}) or getattr(querier, "dhhs_scv_stats", {}) or {}
        if not filter_stats:
            filter_stats = getattr(digimon, "dhhs_dynamic_evidence_filter_stats", {}) or getattr(querier, "dhhs_dynamic_evidence_filter_stats", {}) or {}

        dynamic_qsds = self._extract_dynamic_qsds(dynamic_out or {})
        scv_checked = self._first_number_by_key(scv_stats or dynamic_insert_out, {"num_scv_checked", "scv_checked"}, 0.0)
        scv_pseudo = self._first_number_by_key(scv_stats or dynamic_insert_out, {"num_pseudo_bridge", "num_pseudo_bridges", "pseudo_bridge_count"}, 0.0)
        filter_filtered = self._first_number_by_key(filter_stats or dynamic_insert_out, {"num_filtered", "filtered_count", "num_removed"}, 0.0)
        filter_downweighted = self._first_number_by_key(filter_stats or dynamic_insert_out, {"num_downweighted", "downweighted_count"}, 0.0)

        return {
            "dynamic_index_stats": index_stats or {},
            "scv_stats": scv_stats or {},
            "dynamic_evidence_filter_stats": filter_stats or {},
            "dynamic_qsds_used": bool(dynamic_qsds),
            "scv_checked_count": int(scv_checked),
            "scv_pseudo_bridge_count": int(scv_pseudo),
            "scv_filtered_count": int(filter_filtered),
            "dynamic_downweighted_count": int(filter_downweighted),
        }

    async def build_static_corpus_once(
            self,
            cases: List[Dict[str, Any]],
            base_docs: Optional[List[str]] = None,
    ) -> float:
        if self._static_built:
            return 0.0

        all_initial_docs = []
        seen = set()

        # 先加入真实数据集 corpus，避免 tiny synthetic corpus 导致 HHGCL pair sampling 为空
        for doc in base_docs or []:
            doc = str(doc or "").strip()
            if not doc or doc in seen:
                continue
            seen.add(doc)
            all_initial_docs.append(doc)

        # 再加入 dynamic case 的 initial_docs，保证静态阶段能回答 synthetic query
        for case in cases:
            for doc in case.get("initial_docs", []) or []:
                doc = str(doc or "").strip()
                if not doc or doc in seen:
                    continue
                seen.add(doc)
                all_initial_docs.append(doc)

        if not all_initial_docs:
            self._static_built = True
            return 0.0

        profiler = self._get_system_overhead_profiler()
        token = profiler.begin("static_build") if profiler is not None else None
        t0 = time.perf_counter()
        try:
            await self.digimon.insert(all_initial_docs)
        finally:
            dt = time.perf_counter() - t0
            if profiler is not None:
                profiler.end(token, timing_key="total_static_build_time_sec", memory_prefix="static_build")
                try:
                    setattr(self.digimon, "hhs_system_overhead_profile", profiler.to_dict())
                except Exception:
                    pass

        self._static_built = True
        return dt

    async def run_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        case_id = str(case.get("case_id", "") or "")
        update_type = str(case.get("update_type", "") or "")
        dataset = str(case.get("dataset", "") or "")

        initial_docs = list(case.get("initial_docs") or [])
        dynamic_update_docs = list(case.get("dynamic_update_docs") or [])

        original_question = str(case.get("original_question", "") or "")
        dynamic_question = str(case.get("dynamic_question", original_question) or original_question)

        original_answer = str(case.get("original_answer", "") or "")
        updated_answer = str(case.get("updated_answer", "") or "")
        rebuild_static_per_case: bool = False
        result: Dict[str, Any] = {
            "case_id": case_id,
            "dataset": dataset,
            "update_type": update_type,
            "original_question": original_question,
            "dynamic_question": dynamic_question,
            "original_answer": original_answer,
            "updated_answer": updated_answer,
            "status": "running",
        }

        # 1. static corpus has already been built once in run_file()
        static_insert_time = 0.0

        # 2. static query
        t1 = time.perf_counter()
        static_out = await self._query_with_details(dynamic_question)
        static_query_time = time.perf_counter() - t1

        static_pred = self._extract_pred(static_out)
        static_hit_old = _hit(static_pred, original_answer)
        static_hit_new = _hit(static_pred, updated_answer)

        # 3. dynamic insert
        t2 = time.perf_counter()
        dynamic_insert_out = await self.digimon.dynamic_insert(dynamic_update_docs)
        dynamic_insert_time = time.perf_counter() - t2

        # 4. dynamic query
        t3 = time.perf_counter()
        dynamic_out = await self._query_with_details(dynamic_question)
        scv_explanations = self._extract_scv_explanations(dynamic_insert_out, dynamic_out)
        scv_explanation_summary = self._summarize_scv_explanations(scv_explanations)

        dynamic_query_time = time.perf_counter() - t3

        dynamic_pred = self._extract_pred(dynamic_out)
        dynamic_hit_old = _hit(dynamic_pred, original_answer)
        dynamic_hit_new = _hit(dynamic_pred, updated_answer)

        dynamic_qsds = self._extract_dynamic_qsds(dynamic_out)
        dynamic_selectivity = self._extract_dynamic_selectivity(dynamic_out)
        dynamic_prrr = self._extract_dynamic_prrr(dynamic_out)
        dynamic_branch_refinement = (
                (dynamic_insert_out or {}).get("branch_refinement")
                or (dynamic_insert_out or {}).get("dhhs_branch_refinement")
                or {}
        ) if isinstance(dynamic_insert_out, dict) else {}
        dynamic_structural_annotation = self._extract_dynamic_structural_annotation(dynamic_out)
        if not dynamic_structural_annotation and isinstance(dynamic_insert_out, dict):
            dynamic_structural_annotation = (
                    dynamic_insert_out.get("dynamic_structural_annotation")
                    or dynamic_insert_out.get("dhhs_dynamic_structural_annotation")
                    or {}
            )
        dynamic_structural_decision = self._extract_dynamic_structural_decision(dynamic_out)
        runtime_stats = self._extract_dynamic_runtime_stats(dynamic_insert_out, dynamic_out)

        qsds_update_aware_enabled = bool(dynamic_qsds.get("update_aware_enabled", False)) if isinstance(dynamic_qsds, dict) else False
        qsds_update_awareness_score = float(dynamic_qsds.get("update_awareness_score", 0.0) or 0.0) if isinstance(dynamic_qsds, dict) else 0.0
        qsds_update_aware_delta = float(dynamic_qsds.get("update_aware_delta", 0.0) or 0.0) if isinstance(dynamic_qsds, dict) else 0.0
        qsds_base_dynamic_score = float(dynamic_qsds.get("base_subgraph_dynamic_score", dynamic_qsds.get("subgraph_dynamic_score", 0.0)) or 0.0) if isinstance(dynamic_qsds, dict) else 0.0
        qsds_final_dynamic_score = float(dynamic_qsds.get("subgraph_dynamic_score", 0.0) or 0.0) if isinstance(dynamic_qsds, dict) else 0.0

        dynamic_decision_visible = bool(dynamic_structural_decision)
        dynamic_decision_enabled = bool(dynamic_structural_decision.get("enabled", False)) if isinstance(dynamic_structural_decision, dict) else False
        dynamic_decision_applied = bool(dynamic_structural_decision.get("applied", False)) if isinstance(dynamic_structural_decision, dict) else False
        dynamic_decision_score = float(dynamic_structural_decision.get("subgraph_dynamic_score", 0.0) or 0.0) if isinstance(dynamic_structural_decision, dict) else 0.0
        dynamic_decision_boost = float(dynamic_structural_decision.get("decision_boost", 0.0) or 0.0) if isinstance(dynamic_structural_decision, dict) else 0.0

        prrr_visible = bool(dynamic_prrr)
        prrr_enabled = bool(dynamic_prrr.get("enabled", False)) if isinstance(dynamic_prrr, dict) else False
        prrr_recheck_triggered = bool(dynamic_prrr.get("recheck_triggered", False)) if isinstance(dynamic_prrr, dict) else False
        prrr_recheck_executed = bool(dynamic_prrr.get("recheck_executed", False)) if isinstance(dynamic_prrr, dict) else False
        prrr_recheck_success = bool(dynamic_prrr.get("recheck_success", False)) if isinstance(dynamic_prrr, dict) else False
        prrr_recheck_query_count = len(dynamic_prrr.get("recheck_queries", []) or []) if isinstance(dynamic_prrr, dict) else 0

        branch_visible = bool(dynamic_branch_refinement.get("visible", False)) if isinstance(dynamic_branch_refinement, dict) else False
        branch_enabled = bool(dynamic_branch_refinement.get("enabled", False)) if isinstance(dynamic_branch_refinement, dict) else False
        branch_checked = int(dynamic_branch_refinement.get("num_checked", 0) or 0) if isinstance(dynamic_branch_refinement, dict) else 0
        branch_refined = int(dynamic_branch_refinement.get("num_refined", 0) or 0) if isinstance(dynamic_branch_refinement, dict) else 0
        # Prefer annotation-level drift if available; fallback to branch_refinement raw count.
        ann_hist_for_branch = (dynamic_structural_annotation.get("annotation_label_hist", {}) or dynamic_structural_annotation.get("label_hist", {}) or {}) if isinstance(dynamic_structural_annotation, dict) else {}
        branch_drift = int(ann_hist_for_branch.get("branch_drift_detected", dynamic_branch_refinement.get("num_branch_drift", 0) if isinstance(dynamic_branch_refinement, dict) else 0) or 0)
        branch_consistency = float(dynamic_branch_refinement.get("avg_branch_consistency_score", 0.0) or 0.0) if isinstance(dynamic_branch_refinement, dict) else 0.0

        annotation_visible = bool(dynamic_structural_annotation.get("visible", dynamic_structural_annotation.get("annotation_visible", False))) if isinstance(dynamic_structural_annotation, dict) else False
        annotation_enabled = bool(dynamic_structural_annotation.get("enabled", False)) if isinstance(dynamic_structural_annotation, dict) else False
        annotation_count = int(dynamic_structural_annotation.get("num_annotations", 0) or 0) if isinstance(dynamic_structural_annotation, dict) else 0

        updated_answer_hit = bool(dynamic_hit_new)
        old_answer_suppressed = bool(not dynamic_hit_old)
        old_answer_replaced = bool(static_hit_old and dynamic_hit_new and not dynamic_hit_old)

        result.update({
            "status": "ok",

            "static": {
                "pred_answer": static_pred,
                "hit_original_answer": static_hit_old,
                "hit_updated_answer": static_hit_new,
                "query_time_sec": round(static_query_time, 6),
                "raw": static_out,
            },

            "dynamic": {
                "pred_answer": dynamic_pred,
                "hit_original_answer": dynamic_hit_old,
                "hit_updated_answer": dynamic_hit_new,
                "query_time_sec": round(dynamic_query_time, 6),
                "raw": dynamic_out,
            },

            "timing": {
                "static_insert_time_sec": round(static_insert_time, 6),
                "dynamic_insert_time_sec": round(dynamic_insert_time, 6),
                "static_query_time_sec": round(static_query_time, 6),
                "dynamic_query_time_sec": round(dynamic_query_time, 6),
            },

            "dynamic_insert": dynamic_insert_out,
            "dynamic_qsds": dynamic_qsds,
            "dynamic_selectivity": dynamic_selectivity,
            "dynamic_prrr": dynamic_prrr,
            "dynamic_branch_refinement": dynamic_branch_refinement,
            "dynamic_structural_annotation": dynamic_structural_annotation,
            "dynamic_structural_decision": dynamic_structural_decision,

            # D-EVAL-1: paper-facing dynamic evaluation fields
            "dynamic_eval": {
                "updated_answer_hit": updated_answer_hit,
                "old_answer_suppressed": old_answer_suppressed,
                "old_answer_replaced": old_answer_replaced,
                "dynamic_qsds_used": bool(runtime_stats.get("dynamic_qsds_used", False)),

                # D-NEW-5.min: Update-Aware Dynamic-QSDS metrics
                "dynamic_update_aware_qsds_visible": bool(dynamic_qsds),
                "dynamic_update_aware_qsds_enabled": qsds_update_aware_enabled,
                "dynamic_update_awareness_score": qsds_update_awareness_score,
                "dynamic_update_aware_delta": qsds_update_aware_delta,
                "dynamic_base_subgraph_score": qsds_base_dynamic_score,
                "dynamic_update_aware_subgraph_score": qsds_final_dynamic_score,
                "dynamic_update_aware_source": dynamic_qsds.get("update_aware_source", {}) if isinstance(dynamic_qsds, dict) else {},

                # D-NEW-5.1: Dynamic Structural Decision metrics
                "dynamic_structural_decision_visible": dynamic_decision_visible,
                "dynamic_structural_decision_enabled": dynamic_decision_enabled,
                "dynamic_structural_decision_applied": dynamic_decision_applied,
                "dynamic_structural_decision_score": dynamic_decision_score,
                "dynamic_structural_decision_boost": dynamic_decision_boost,
                "dynamic_structural_decision_reason": str(dynamic_structural_decision.get("reason", "") or "") if isinstance(dynamic_structural_decision, dict) else "",
                "dynamic_structural_decision_selected_chunk_key": str(dynamic_structural_decision.get("selected_chunk_key", "") or "") if isinstance(dynamic_structural_decision, dict) else "",

                # D-NEW-2 / D-NEW-3 / D-NEW-4: component diagnostics
                "dynamic_prrr_visible": prrr_visible,
                "dynamic_prrr_enabled": prrr_enabled,
                "dynamic_recheck_triggered": prrr_recheck_triggered,
                "dynamic_recheck_executed": prrr_recheck_executed,
                "dynamic_recheck_success": prrr_recheck_success,
                "dynamic_recheck_query_count": prrr_recheck_query_count,
                "dynamic_branch_visible": branch_visible,
                "dynamic_branch_enabled": branch_enabled,
                "dynamic_branch_checked_count": branch_checked,
                "dynamic_branch_refined_count": branch_refined,
                "dynamic_branch_drift_count": branch_drift,
                "dynamic_branch_consistency_score": branch_consistency,
                "dynamic_annotation_visible": annotation_visible,
                "dynamic_annotation_enabled": annotation_enabled,
                "dynamic_annotation_count": annotation_count,

                # D-NEW-1.3: Selectivity-Aware Dynamic Retrieval metrics
                "dynamic_selectivity_visible": bool(dynamic_selectivity),
                "dynamic_selectivity_enabled": bool(dynamic_selectivity.get("enabled", False)) if isinstance(dynamic_selectivity, dict) else False,
                "dynamic_selectivity_applied": bool(dynamic_selectivity.get("applied", False)) if isinstance(dynamic_selectivity, dict) else False,
                "dynamic_selectivity_reason": str(dynamic_selectivity.get("reason", "") or "") if isinstance(dynamic_selectivity, dict) else "",
                "dynamic_candidate_density": float(dynamic_selectivity.get("candidate_density", 0.0) or 0.0) if isinstance(dynamic_selectivity, dict) else 0.0,
                "dynamic_ratio": float(dynamic_selectivity.get("dynamic_ratio", 0.0) or 0.0) if isinstance(dynamic_selectivity, dict) else 0.0,
                "dynamic_touched_theme_count": int(dynamic_selectivity.get("touched_theme_count", 0) or 0) if isinstance(dynamic_selectivity, dict) else 0,
                "dynamic_scv_risk": float(dynamic_selectivity.get("scv_risk", 0.0) or 0.0) if isinstance(dynamic_selectivity, dict) else 0.0,
                "dynamic_recommended_top_k": int(dynamic_selectivity.get("recommended_top_k", 0) or 0) if isinstance(dynamic_selectivity, dict) else 0,
                "dynamic_applied_top_k": int(dynamic_selectivity.get("applied_top_k", 0) or 0) if isinstance(dynamic_selectivity, dict) else 0,

                "scv_checked_count": int(runtime_stats.get("scv_checked_count", 0) or 0),
                "scv_pseudo_bridge_count": int(runtime_stats.get("scv_pseudo_bridge_count", 0) or 0),
                "scv_filtered_count": int(runtime_stats.get("scv_filtered_count", 0) or 0),
                "dynamic_downweighted_count": int(runtime_stats.get("dynamic_downweighted_count", 0) or 0),

                "scv_explanation_event_count": int(scv_explanation_summary.get("num_events", 0) or 0),
                "scv_explanation_filtered_event_count": int(
                    scv_explanation_summary.get("num_filtered_or_downweighted_events", 0) or 0
                ),
                "scv_avg_closure_drop": float(scv_explanation_summary.get("avg_closure_drop", 0.0) or 0.0),
                "scv_avg_weight_drop": float(scv_explanation_summary.get("avg_weight_drop", 0.0) or 0.0),
                "scv_explanation_summary": scv_explanation_summary,
                "scv_explanations": scv_explanations[:20],
            },

            "dynamic_runtime_stats": runtime_stats,

            "success_flags": {
                "static_keeps_old": static_hit_old and not static_hit_new,
                "dynamic_updates_to_new": dynamic_hit_new,
                "dynamic_changed_answer": _normalize_text(static_pred) != _normalize_text(dynamic_pred),
                "dynamic_qsds_visible": bool(dynamic_qsds),
                "updated_answer_hit": updated_answer_hit,
                "old_answer_suppressed": old_answer_suppressed,
                "old_answer_replaced": old_answer_replaced,
                "dynamic_qsds_used": bool(runtime_stats.get("dynamic_qsds_used", False)),
                "dynamic_update_aware_qsds_visible": bool(dynamic_qsds),
                "dynamic_update_aware_qsds_enabled": qsds_update_aware_enabled,
                "dynamic_selectivity_visible": bool(dynamic_selectivity),
                "dynamic_selectivity_applied": bool(dynamic_selectivity.get("applied", False)) if isinstance(dynamic_selectivity, dict) else False,
            },
        })

        return result

    async def run_file(
            self,
            cases_path: str,
            out_path: Optional[str] = None,
            limit: Optional[int] = None,
            base_docs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
        if limit is not None:
            cases = cases[: int(limit)]

        results = []

        static_build_time = await self.build_static_corpus_once(
            cases,
            base_docs=base_docs,
        )
        for case in cases:
            try:
                res = await self.run_case(case)
            except Exception as e:
                res = {
                    "case_id": str((case or {}).get("case_id", "")),
                    "update_type": str((case or {}).get("update_type", "")),
                    "status": "error",
                    "error": repr(e),
                }
            results.append(res)

        summary = self._summarize(results)
        summary["static_build_time_sec"] = round(static_build_time, 6)
        summary["static_build_mode"] = "build_once_all_initial_docs"
        # D-PROFILE-1.4: merge static build / graph size / memory / latency profile.
        summary = self._merge_system_overhead_into_summary(summary)
        # D-NEW-6.1: paper-facing metric groups, no evaluation behavior change.
        summary["dynamic_component_summary"] = self._build_dynamic_component_summary(summary)
        summary["dynamic_paper_metric_groups"] = self._build_dynamic_paper_metric_groups(summary)
        payload = {
            "summary": summary,
            "cases": results,
        }

        if out_path:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return payload

    def _build_dynamic_component_summary(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """
        D-NEW-6.fix:
        Build a paper-facing component summary from top-level metrics, with
        by_update_type fallback for fields that may be absent in older summaries.
        """
        summary = dict(summary or {})
        by_type = summary.get("by_update_type", {}) or {}
        if not isinstance(by_type, dict):
            by_type = {}
        n = max(1.0, float(summary.get("num_ok_cases", summary.get("num_cases", 1)) or 1))

        def f(key: str, default: float = 0.0) -> float:
            try:
                return float(summary.get(key, default) or default)
            except Exception:
                return float(default)

        def sum_by(*keys: str) -> float:
            total = 0.0
            for b in by_type.values():
                if not isinstance(b, dict):
                    continue
                for key in keys:
                    try:
                        total += float(b.get(key, 0.0) or 0.0)
                        break
                    except Exception:
                        continue
            return total

        def rate_from_counts(top_rate: str, count_key: str) -> float:
            val = f(top_rate, -1.0)
            if val >= 0:
                return val
            return round(sum_by(count_key) / n, 6)

        structural_visible = rate_from_counts(
            "dynamic_structural_decision_visible_rate",
            "dynamic_structural_decision_visible_count",
        )
        structural_enabled = rate_from_counts(
            "dynamic_structural_decision_enabled_rate",
            "dynamic_structural_decision_enabled_count",
        )
        structural_applied = rate_from_counts(
            "dynamic_structural_decision_applied_rate",
            "dynamic_structural_decision_applied_count",
        )
        structural_score = f(
            "avg_dynamic_structural_decision_score",
            sum_by("dynamic_structural_decision_score_sum") / n,
        )
        structural_boost = f(
            "avg_dynamic_structural_decision_boost",
            sum_by("dynamic_structural_decision_boost_sum") / n,
        )

        branch_checked = f("dynamic_branch_checked_total", sum_by("dynamic_branch_checked_sum", "dynamic_branch_checked_total"))
        branch_refined = f("dynamic_branch_refined_total", sum_by("dynamic_branch_refined_sum", "dynamic_branch_refined_total"))
        branch_drift = f("dynamic_branch_drift_total", sum_by("dynamic_branch_drift_sum", "dynamic_branch_drift_total"))

        return {
            "selectivity": {
                "visible_rate": f("dynamic_selectivity_visible_rate"),
                "enabled_rate": f("dynamic_selectivity_enabled_rate"),
                "applied_rate": f("dynamic_selectivity_applied_rate"),
                "score": f("avg_dynamic_candidate_density"),
                "aux_score": f("avg_dynamic_scv_risk"),
            },
            "prrr": {
                "visible_rate": rate_from_counts("dynamic_prrr_visible_rate", "dynamic_prrr_visible_count"),
                "enabled_rate": rate_from_counts("dynamic_prrr_enabled_rate", "dynamic_prrr_enabled_count"),
                "applied_rate": f("dynamic_recheck_trigger_rate", sum_by("dynamic_recheck_triggered_count") / n),
                "score": f("avg_dynamic_recheck_query_count", sum_by("dynamic_recheck_query_count_sum") / n),
                "aux_score": f("dynamic_recheck_success_rate", sum_by("dynamic_recheck_success_count") / n),
            },
            "branch_refinement": {
                "visible_rate": rate_from_counts("dynamic_branch_visible_rate", "dynamic_branch_visible_count"),
                "enabled_rate": rate_from_counts("dynamic_branch_enabled_rate", "dynamic_branch_enabled_count"),
                "applied_rate": f("dynamic_branch_refined_rate", branch_refined / max(1.0, branch_checked)),
                "score": f("avg_dynamic_branch_consistency_score", sum_by("dynamic_branch_consistency_score_sum") / n),
                # D-NEW-6.fix2: keep drift as a diagnostic outside paper-facing aux_score.
                # Use refined-rate as the auxiliary structural maintenance signal instead.
                "aux_score": f("dynamic_branch_refined_rate", branch_refined / max(1.0, branch_checked)),
            },
            "structural_annotation": {
                "visible_rate": rate_from_counts("dynamic_annotation_visible_rate", "dynamic_annotation_visible_count"),
                "enabled_rate": rate_from_counts("dynamic_annotation_enabled_rate", "dynamic_annotation_enabled_count"),
                "applied_rate": rate_from_counts("dynamic_annotation_visible_rate", "dynamic_annotation_visible_count"),
                "score": f("avg_dynamic_annotation_count", sum_by("dynamic_annotation_count_sum") / n),
                "aux_score": f("dynamic_annotation_total", sum_by("dynamic_annotation_count_sum")),
            },
            "update_aware_qsds": {
                "visible_rate": f("dynamic_update_aware_qsds_visible_rate"),
                "enabled_rate": f("dynamic_update_aware_qsds_enabled_rate"),
                "applied_rate": f("dynamic_qsds_used_rate"),
                "score": f("avg_dynamic_update_awareness_score"),
                "aux_score": f("avg_dynamic_update_aware_delta"),
            },
            "structural_decision": {
                "visible_rate": structural_visible,
                "enabled_rate": structural_enabled,
                "applied_rate": structural_applied,
                "score": structural_score,
                "aux_score": structural_boost,
            },
        }

    def _build_dynamic_paper_metric_groups(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """
        D-NEW-6.1:
        Repackage final DynamicBench summary into groups directly usable by paper tables.
        """
        summary = dict(summary or {})
        return {
            "update_performance": {
                "dynamic_update_success_rate": summary.get("dynamic_update_success_rate", 0.0),
                "updated_answer_hit_rate": summary.get("updated_answer_hit_rate", 0.0),
                "old_answer_suppression_rate": summary.get("old_answer_suppression_rate", 0.0),
                "old_answer_replacement_rate": summary.get("old_answer_replacement_rate", 0.0),
                "dynamic_answer_changed_rate": summary.get("dynamic_answer_changed_rate", 0.0),
            },
            "dynamic_components": self._build_dynamic_component_summary(summary),
            "runtime_cost": {
                "static_build_time_sec": summary.get("static_build_time_sec", 0.0),
                "total_static_build_time_sec": summary.get("total_static_build_time_sec", summary.get("static_build_time_sec", 0.0)),
                "hypergraph_build_time_sec": summary.get("hypergraph_build_time_sec", 0.0),
                "hhgcl_train_time_sec": summary.get("hhgcl_train_time_sec", 0.0),
                "avg_dynamic_insert_time_sec": summary.get("avg_dynamic_insert_time_sec", 0.0),
                "avg_dynamic_query_time_sec": summary.get("avg_dynamic_query_time_sec", 0.0),
                "avg_query_latency_sec": summary.get("avg_query_latency_sec", summary.get("avg_dynamic_query_time_sec", 0.0)),
                "rss_memory_delta_mb": summary.get("rss_memory_delta_mb", 0.0),
                "cuda_peak_memory_mb": summary.get("cuda_peak_memory_mb", 0.0),
                "hypergraph_size": summary.get("hypergraph_size_v_em_eM", ""),
                "num_chunks": summary.get("num_chunks", 0),
                "num_entities": summary.get("num_entities", 0),
                "num_micro_hyperedges": summary.get("num_micro_hyperedges", 0),
                "num_macro_hyperedges": summary.get("num_macro_hyperedges", 0),
                "num_theme_hyperedges": summary.get("num_theme_hyperedges", 0),
                "num_incidence_edges": summary.get("num_incidence_edges", 0),
            },
        }

    async def _query_with_details(self, query: str) -> Any:
        querier = (
                getattr(self.digimon, "_querier", None)
                or getattr(self.digimon, "query_obj", None)
                or getattr(self.digimon, "querier", None)
        )

        if querier is not None and hasattr(querier, "query_with_details"):
            return await querier.query_with_details(query)

        if hasattr(self.digimon, "query_with_details"):
            return await self.digimon.query_with_details(query)

        if querier is not None and hasattr(querier, "query"):
            out = await querier.query(query)
            return {
                "pred_answer": str(out or ""),
                "dhhs_dynamic_subgraph_qsds": getattr(
                    querier,
                    "_last_dhhs_dynamic_subgraph_qsds",
                    {},
                ) or {},
            }

        if hasattr(self.digimon, "query"):
            out = await self.digimon.query(query)
            return {"pred_answer": str(out or "")}

        raise RuntimeError("No query/query_with_details interface found.")


    def _extract_pred(self, out: Any) -> str:
        if isinstance(out, dict):
            for key in ("pred_answer", "answer", "result", "response"):
                if key in out:
                    return str(out.get(key, "") or "")
            public = out.get("public_summary") or {}
            if isinstance(public, dict) and public.get("pred_answer"):
                return str(public.get("pred_answer") or "")
        return str(out or "")

    def _summarize(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        ok = [r for r in results if r.get("status") == "ok"]
        n = max(1, len(ok))

        dynamic_success = sum(int(_safe_get(r, ["success_flags", "dynamic_updates_to_new"], False)) for r in ok)
        changed = sum(int(_safe_get(r, ["success_flags", "dynamic_changed_answer"], False)) for r in ok)
        qsds_visible = sum(int(_safe_get(r, ["success_flags", "dynamic_qsds_visible"], False)) for r in ok)

        updated_hit = sum(int(_safe_get(r, ["dynamic_eval", "updated_answer_hit"], False)) for r in ok)
        old_suppressed = sum(int(_safe_get(r, ["dynamic_eval", "old_answer_suppressed"], False)) for r in ok)
        old_replaced = sum(int(_safe_get(r, ["dynamic_eval", "old_answer_replaced"], False)) for r in ok)
        qsds_used = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_qsds_used"], False)) for r in ok)
        update_qsds_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_qsds_visible"], False)) for r in ok)
        update_qsds_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_qsds_enabled"], False)) for r in ok)
        update_awareness_score_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_update_awareness_score"], 0.0) or 0.0) for r in ok)
        update_aware_delta_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_delta"], 0.0) or 0.0) for r in ok)
        update_aware_subgraph_score_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_subgraph_score"], 0.0) or 0.0) for r in ok)
        scv_checked_total = sum(int(_safe_get(r, ["dynamic_eval", "scv_checked_count"], 0) or 0) for r in ok)
        scv_pseudo_total = sum(int(_safe_get(r, ["dynamic_eval", "scv_pseudo_bridge_count"], 0) or 0) for r in ok)
        scv_filtered_total = sum(int(_safe_get(r, ["dynamic_eval", "scv_filtered_count"], 0) or 0) for r in ok)
        downweighted_total = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_downweighted_count"], 0) or 0) for r in ok)

        # D-NEW-1.3: Selectivity-Aware Dynamic Retrieval aggregate metrics
        sel_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_selectivity_visible"], False)) for r in ok)
        sel_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_selectivity_enabled"], False)) for r in ok)
        sel_applied = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_selectivity_applied"], False)) for r in ok)
        sel_density_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_candidate_density"], 0.0) or 0.0) for r in ok)
        sel_dynamic_ratio_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_ratio"], 0.0) or 0.0) for r in ok)
        sel_theme_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_touched_theme_count"], 0) or 0) for r in ok)
        sel_scv_risk_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_scv_risk"], 0.0) or 0.0) for r in ok)
        sel_recommended_top_k_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_recommended_top_k"], 0) or 0) for r in ok)
        sel_applied_top_k_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_applied_top_k"], 0) or 0) for r in ok)

        # D-NEW-6.fix: aggregate component metrics from case-level dynamic_eval.
        prrr_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_prrr_visible"], False)) for r in ok)
        prrr_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_prrr_enabled"], False)) for r in ok)
        recheck_triggered = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_recheck_triggered"], False)) for r in ok)
        recheck_success = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_recheck_success"], False)) for r in ok)
        recheck_query_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_recheck_query_count"], 0) or 0) for r in ok)

        branch_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_branch_visible"], False)) for r in ok)
        branch_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_branch_enabled"], False)) for r in ok)
        branch_checked_total = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_branch_checked_count"], 0) or 0) for r in ok)
        branch_refined_total = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_branch_refined_count"], 0) or 0) for r in ok)
        branch_drift_total = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_branch_drift_count"], 0) or 0) for r in ok)
        branch_consistency_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_branch_consistency_score"], 0.0) or 0.0) for r in ok)

        annotation_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_annotation_visible"], False)) for r in ok)
        annotation_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_annotation_enabled"], False)) for r in ok)
        annotation_total = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_annotation_count"], 0) or 0) for r in ok)

        decision_visible = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_visible"], False)) for r in ok)
        decision_enabled = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_enabled"], False)) for r in ok)
        decision_applied = sum(int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_applied"], False)) for r in ok)
        decision_score_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_score"], 0.0) or 0.0) for r in ok)
        decision_boost_sum = sum(float(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_boost"], 0.0) or 0.0) for r in ok)

        avg_dynamic_insert = sum(float(_safe_get(r, ["timing", "dynamic_insert_time_sec"], 0.0) or 0.0) for r in ok) / n
        avg_dynamic_query = sum(float(_safe_get(r, ["timing", "dynamic_query_time_sec"], 0.0) or 0.0) for r in ok) / n

        by_update_type: Dict[str, Dict[str, Any]] = {}
        for r in ok:
            typ = str(r.get("update_type", "unknown") or "unknown")
            bucket = by_update_type.setdefault(typ, {
                "num_cases": 0,
                "updated_answer_hit_count": 0,
                "old_answer_suppressed_count": 0,
                "dynamic_qsds_used_count": 0,
                "dynamic_update_aware_qsds_visible_count": 0,
                "dynamic_update_aware_qsds_enabled_count": 0,
                "dynamic_update_awareness_score_sum": 0.0,
                "dynamic_update_aware_delta_sum": 0.0,
                "dynamic_update_aware_subgraph_score_sum": 0.0,
                "dynamic_structural_decision_visible_count": 0,
                "dynamic_structural_decision_enabled_count": 0,
                "dynamic_structural_decision_applied_count": 0,
                "dynamic_structural_decision_score_sum": 0.0,
                "dynamic_structural_decision_boost_sum": 0.0,
                "dynamic_prrr_visible_count": 0,
                "dynamic_prrr_enabled_count": 0,
                "dynamic_recheck_triggered_count": 0,
                "dynamic_recheck_success_count": 0,
                "dynamic_recheck_query_count_sum": 0.0,
                "dynamic_branch_visible_count": 0,
                "dynamic_branch_enabled_count": 0,
                "dynamic_branch_checked_sum": 0.0,
                "dynamic_branch_refined_sum": 0.0,
                "dynamic_branch_drift_sum": 0.0,
                "dynamic_branch_consistency_score_sum": 0.0,
                "dynamic_annotation_visible_count": 0,
                "dynamic_annotation_enabled_count": 0,
                "dynamic_annotation_count_sum": 0.0,
                "dynamic_selectivity_visible_count": 0,
                "dynamic_selectivity_applied_count": 0,
                "dynamic_candidate_density_sum": 0.0,
                "dynamic_ratio_sum": 0.0,
                "dynamic_applied_top_k_sum": 0.0,
            })
            bucket["num_cases"] += 1
            bucket["updated_answer_hit_count"] += int(_safe_get(r, ["dynamic_eval", "updated_answer_hit"], False))
            bucket["old_answer_suppressed_count"] += int(_safe_get(r, ["dynamic_eval", "old_answer_suppressed"], False))
            bucket["dynamic_qsds_used_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_qsds_used"], False))
            bucket["dynamic_update_aware_qsds_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_qsds_visible"], False))
            bucket["dynamic_update_aware_qsds_enabled_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_qsds_enabled"], False))
            bucket["dynamic_update_awareness_score_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_update_awareness_score"], 0.0) or 0.0)
            bucket["dynamic_update_aware_delta_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_delta"], 0.0) or 0.0)
            bucket["dynamic_update_aware_subgraph_score_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_update_aware_subgraph_score"], 0.0) or 0.0)
            bucket["dynamic_structural_decision_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_visible"], False))
            bucket["dynamic_structural_decision_enabled_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_enabled"], False))
            bucket["dynamic_structural_decision_applied_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_applied"], False))
            bucket["dynamic_structural_decision_score_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_score"], 0.0) or 0.0)
            bucket["dynamic_structural_decision_boost_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_structural_decision_boost"], 0.0) or 0.0)
            bucket["dynamic_prrr_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_prrr_visible"], False))
            bucket["dynamic_prrr_enabled_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_prrr_enabled"], False))
            bucket["dynamic_recheck_triggered_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_recheck_triggered"], False))
            bucket["dynamic_recheck_success_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_recheck_success"], False))
            bucket["dynamic_recheck_query_count_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_recheck_query_count"], 0) or 0)
            bucket["dynamic_branch_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_branch_visible"], False))
            bucket["dynamic_branch_enabled_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_branch_enabled"], False))
            bucket["dynamic_branch_checked_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_branch_checked_count"], 0) or 0)
            bucket["dynamic_branch_refined_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_branch_refined_count"], 0) or 0)
            bucket["dynamic_branch_drift_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_branch_drift_count"], 0) or 0)
            bucket["dynamic_branch_consistency_score_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_branch_consistency_score"], 0.0) or 0.0)
            bucket["dynamic_annotation_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_annotation_visible"], False))
            bucket["dynamic_annotation_enabled_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_annotation_enabled"], False))
            bucket["dynamic_annotation_count_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_annotation_count"], 0) or 0)
            bucket["dynamic_selectivity_visible_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_selectivity_visible"], False))
            bucket["dynamic_selectivity_applied_count"] += int(_safe_get(r, ["dynamic_eval", "dynamic_selectivity_applied"], False))
            bucket["dynamic_candidate_density_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_candidate_density"], 0.0) or 0.0)
            bucket["dynamic_ratio_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_ratio"], 0.0) or 0.0)
            bucket["dynamic_applied_top_k_sum"] += float(_safe_get(r, ["dynamic_eval", "dynamic_applied_top_k"], 0) or 0)
        for bucket in by_update_type.values():
            bn = max(1, int(bucket.get("num_cases", 0) or 0))
            bucket["updated_answer_hit_rate"] = round(bucket["updated_answer_hit_count"] / bn, 6)
            bucket["old_answer_suppressed_rate"] = round(bucket["old_answer_suppressed_count"] / bn, 6)
            bucket["dynamic_qsds_used_rate"] = round(bucket["dynamic_qsds_used_count"] / bn, 6)
            bucket["dynamic_update_aware_qsds_visible_rate"] = round(bucket["dynamic_update_aware_qsds_visible_count"] / bn, 6)
            bucket["dynamic_update_aware_qsds_enabled_rate"] = round(bucket["dynamic_update_aware_qsds_enabled_count"] / bn, 6)
            bucket["avg_dynamic_update_awareness_score"] = round(float(bucket.get("dynamic_update_awareness_score_sum", 0.0) or 0.0) / bn, 6)
            bucket["avg_dynamic_update_aware_delta"] = round(float(bucket.get("dynamic_update_aware_delta_sum", 0.0) or 0.0) / bn, 6)
            bucket["avg_dynamic_update_aware_subgraph_score"] = round(float(bucket.get("dynamic_update_aware_subgraph_score_sum", 0.0) or 0.0) / bn, 6)
            bucket["dynamic_structural_decision_visible_rate"] = round(bucket["dynamic_structural_decision_visible_count"] / bn, 6)
            bucket["dynamic_structural_decision_enabled_rate"] = round(bucket["dynamic_structural_decision_enabled_count"] / bn, 6)
            bucket["dynamic_structural_decision_applied_rate"] = round(bucket["dynamic_structural_decision_applied_count"] / bn, 6)
            bucket["avg_dynamic_structural_decision_score"] = round(float(bucket.get("dynamic_structural_decision_score_sum", 0.0) or 0.0) / bn, 6)
            bucket["avg_dynamic_structural_decision_boost"] = round(float(bucket.get("dynamic_structural_decision_boost_sum", 0.0) or 0.0) / bn, 6)
            bucket["dynamic_prrr_visible_rate"] = round(bucket["dynamic_prrr_visible_count"] / bn, 6)
            bucket["dynamic_prrr_enabled_rate"] = round(bucket["dynamic_prrr_enabled_count"] / bn, 6)
            bucket["dynamic_recheck_trigger_rate"] = round(bucket["dynamic_recheck_triggered_count"] / bn, 6)
            bucket["dynamic_recheck_success_rate"] = round(bucket["dynamic_recheck_success_count"] / bn, 6)
            bucket["avg_dynamic_recheck_query_count"] = round(float(bucket.get("dynamic_recheck_query_count_sum", 0.0) or 0.0) / bn, 6)
            bucket["dynamic_branch_visible_rate"] = round(bucket["dynamic_branch_visible_count"] / bn, 6)
            bucket["dynamic_branch_enabled_rate"] = round(bucket["dynamic_branch_enabled_count"] / bn, 6)
            bucket["dynamic_branch_refined_rate"] = round(float(bucket.get("dynamic_branch_refined_sum", 0.0) or 0.0) / max(1.0, float(bucket.get("dynamic_branch_checked_sum", 0.0) or 0.0)), 6)
            bucket["dynamic_branch_drift_rate"] = round(float(bucket.get("dynamic_branch_drift_sum", 0.0) or 0.0) / max(1.0, float(bucket.get("dynamic_branch_checked_sum", 0.0) or 0.0)), 6)
            bucket["avg_dynamic_branch_consistency_score"] = round(float(bucket.get("dynamic_branch_consistency_score_sum", 0.0) or 0.0) / bn, 6)
            bucket["dynamic_annotation_visible_rate"] = round(bucket["dynamic_annotation_visible_count"] / bn, 6)
            bucket["dynamic_annotation_enabled_rate"] = round(bucket["dynamic_annotation_enabled_count"] / bn, 6)
            bucket["avg_dynamic_annotation_count"] = round(float(bucket.get("dynamic_annotation_count_sum", 0.0) or 0.0) / bn, 6)
            bucket["dynamic_selectivity_visible_rate"] = round(bucket["dynamic_selectivity_visible_count"] / bn, 6)
            bucket["dynamic_selectivity_applied_rate"] = round(bucket["dynamic_selectivity_applied_count"] / bn, 6)
            bucket["avg_dynamic_candidate_density"] = round(float(bucket.get("dynamic_candidate_density_sum", 0.0) or 0.0) / bn, 6)
            bucket["avg_dynamic_ratio"] = round(float(bucket.get("dynamic_ratio_sum", 0.0) or 0.0) / bn, 6)
            bucket["avg_dynamic_applied_top_k"] = round(float(bucket.get("dynamic_applied_top_k_sum", 0.0) or 0.0) / bn, 6)

        return {
            "num_cases": len(results),
            "num_ok_cases": len(ok),
            "num_error_cases": len(results) - len(ok),
            "dynamic_update_success_rate": round(dynamic_success / n, 6),
            "dynamic_answer_changed_rate": round(changed / n, 6),
            "dynamic_qsds_visible_rate": round(qsds_visible / n, 6),
            "updated_answer_hit_rate": round(updated_hit / n, 6),
            "old_answer_suppression_rate": round(old_suppressed / n, 6),
            "old_answer_replacement_rate": round(old_replaced / n, 6),
            "dynamic_qsds_used_rate": round(qsds_used / n, 6),
            "dynamic_update_aware_qsds_visible_rate": round(update_qsds_visible / n, 6),
            "dynamic_update_aware_qsds_enabled_rate": round(update_qsds_enabled / n, 6),
            "avg_dynamic_update_awareness_score": round(update_awareness_score_sum / n, 6),
            "avg_dynamic_update_aware_delta": round(update_aware_delta_sum / n, 6),
            "avg_dynamic_update_aware_subgraph_score": round(update_aware_subgraph_score_sum / n, 6),
            "dynamic_selectivity_visible_rate": round(sel_visible / n, 6),
            "dynamic_selectivity_enabled_rate": round(sel_enabled / n, 6),
            "dynamic_selectivity_applied_rate": round(sel_applied / n, 6),
            "avg_dynamic_candidate_density": round(sel_density_sum / n, 6),
            "avg_dynamic_ratio": round(sel_dynamic_ratio_sum / n, 6),
            "avg_dynamic_touched_theme_count": round(sel_theme_sum / n, 6),
            "avg_dynamic_scv_risk": round(sel_scv_risk_sum / n, 6),
            "avg_dynamic_recommended_top_k": round(sel_recommended_top_k_sum / n, 6),
            "avg_dynamic_applied_top_k": round(sel_applied_top_k_sum / n, 6),
            "dynamic_prrr_visible_rate": round(prrr_visible / n, 6),
            "dynamic_prrr_enabled_rate": round(prrr_enabled / n, 6),
            "dynamic_recheck_trigger_rate": round(recheck_triggered / n, 6),
            "dynamic_recheck_success_rate": round(recheck_success / n, 6),
            "avg_dynamic_recheck_query_count": round(recheck_query_sum / n, 6),
            "dynamic_branch_visible_rate": round(branch_visible / n, 6),
            "dynamic_branch_enabled_rate": round(branch_enabled / n, 6),
            "dynamic_branch_checked_total": branch_checked_total,
            "dynamic_branch_refined_total": branch_refined_total,
            "dynamic_branch_drift_total": branch_drift_total,
            "dynamic_branch_refined_rate": round(branch_refined_total / max(1, branch_checked_total), 6),
            "dynamic_branch_drift_rate": round(branch_drift_total / max(1, branch_checked_total), 6),
            "avg_dynamic_branch_consistency_score": round(branch_consistency_sum / n, 6),
            "dynamic_annotation_visible_rate": round(annotation_visible / n, 6),
            "dynamic_annotation_enabled_rate": round(annotation_enabled / n, 6),
            "dynamic_annotation_total": annotation_total,
            "avg_dynamic_annotation_count": round(annotation_total / n, 6),
            "dynamic_structural_decision_visible_rate": round(decision_visible / n, 6),
            "dynamic_structural_decision_enabled_rate": round(decision_enabled / n, 6),
            "dynamic_structural_decision_applied_rate": round(decision_applied / n, 6),
            "avg_dynamic_structural_decision_score": round(decision_score_sum / n, 6),
            "avg_dynamic_structural_decision_boost": round(decision_boost_sum / n, 6),
            "scv_checked_total": scv_checked_total,
            "scv_pseudo_bridge_total": scv_pseudo_total,
            "scv_filtered_total": scv_filtered_total,
            "dynamic_downweighted_total": downweighted_total,
            "avg_dynamic_insert_time_sec": round(avg_dynamic_insert, 6),
            "avg_dynamic_query_time_sec": round(avg_dynamic_query, 6),
            "avg_query_latency_sec": round(avg_dynamic_query, 6),
            "by_update_type": by_update_type,
        }