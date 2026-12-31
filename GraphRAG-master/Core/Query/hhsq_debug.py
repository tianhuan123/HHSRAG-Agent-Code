# 负责 debug 输出、summary、FreezeCheck、实验记录结构。
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from Core.Query.hhs_helper import HhsHelper


class HhsDebug:
    def __init__(self, parent):
        self.parent = parent
        self.helper = HhsHelper()

    def run_routeb_freeze_check(self, cases: Optional[List[Dict[str, Any]]] = None) -> str:
        cases = list(cases or [])
        if not cases:
            return "FREEZE-CHECK: no cases provided."

        total = len(cases)
        routeb_cases = [c for c in cases if str(c.get("route", "")).lower() == "route_b"]
        with_structure = sum(1 for c in routeb_cases if (c.get("routeb_summary", {}) or {}).get("top_structure_chunks"))
        with_reasoning = sum(1 for c in routeb_cases if self._summarize_reasoning_debug(c).get("has_reasoning", False))
        gen_hit = sum(1 for c in cases if bool(((c.get("metrics") or {}).get("generation_hit", False))))

        freeze_ready = bool(routeb_cases) and (with_structure / max(len(routeb_cases), 1) >= 0.6)
        parts = [
            f"FREEZE-CHECK: total={total}",
            f"routeb={len(routeb_cases)}",
            f"structure_covered={with_structure}",
            f"reasoning_covered={with_reasoning}",
            f"generation_hit={gen_hit}/{total}",
            f"status={'READY' if freeze_ready else 'NOT_READY'}",
        ]
        return " | ".join(parts)


    def build_generalization_acceptance_report(self, cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        cases = list(cases or [])
        report: Dict[str, Any] = {
            "num_cases": len(cases),
            "num_error_cases": 0,
            "datasets": {},
            "task_families": {},
            "answer_policies": {},
            "issues": {
                "entity_attribute_on_non_factoid": 0,
                "popqa_qtype_on_non_popqa": 0,
                "missing_eval_profile": 0,
                "missing_public_summary": 0,
                "missing_head_name": 0,
                "low_confidence_popqa_head": 0,
            },
            "issue_case_ids": {
                "entity_attribute_on_non_factoid": [],
                "popqa_qtype_on_non_popqa": [],
                "missing_eval_profile": [],
                "missing_public_summary": [],
                "missing_head_name": [],
                "low_confidence_popqa_head": [],
            },
        }

        for idx, case in enumerate(cases, 1):
            case = dict(case or {})
            dataset = self._dataset_of_case(case)
            sample_id = str(case.get("sample_id", "") or f"case_{idx}")
            qtype = str(case.get("qtype", "") or "")
            task_spec = case.get("task_spec", {}) or {}
            task_family = str(task_spec.get("task_family", "") or "unknown")
            answer_policy = str(case.get("answer_policy", "") or "unknown")
            eval_profile = self._evaluation_profile_of_case(case)
            public_summary = case.get("public_summary", {}) or {}
            answering_summary = case.get("answering_summary", {}) or {}
            head_name = str(answering_summary.get("head_name", "") or "")
            gate_reason = str(answering_summary.get("gate_reason", "") or "")
            has_error = self._has_error(case)

            ds_bucket = report["datasets"].setdefault(dataset, {
                "num_cases": 0,
                "num_error_cases": 0,
                "task_families": {},
                "answer_policies": {},
            })
            ds_bucket["num_cases"] += 1
            if has_error:
                ds_bucket["num_error_cases"] += 1
                report["num_error_cases"] += 1

            ds_bucket["task_families"][task_family] = ds_bucket["task_families"].get(task_family, 0) + 1
            ds_bucket["answer_policies"][answer_policy] = ds_bucket["answer_policies"].get(answer_policy, 0) + 1
            report["task_families"][task_family] = report["task_families"].get(task_family, 0) + 1
            report["answer_policies"][answer_policy] = report["answer_policies"].get(answer_policy, 0) + 1

            non_factoid = task_family not in {"factoid", "unknown"}
            if non_factoid and answer_policy == "entity_attribute":
                report["issues"]["entity_attribute_on_non_factoid"] += 1
                report["issue_case_ids"]["entity_attribute_on_non_factoid"].append(sample_id)

            if dataset != "popqa" and qtype in {"person_occupation", "person_identity"}:
                report["issues"]["popqa_qtype_on_non_popqa"] += 1
                report["issue_case_ids"]["popqa_qtype_on_non_popqa"].append(sample_id)

            if not eval_profile:
                report["issues"]["missing_eval_profile"] += 1
                report["issue_case_ids"]["missing_eval_profile"].append(sample_id)

            if not public_summary:
                report["issues"]["missing_public_summary"] += 1
                report["issue_case_ids"]["missing_public_summary"].append(sample_id)

            if (str(qtype).startswith("relation_") or qtype in {"person_occupation", "person_identity", "birth_place_city", "location_country", "genre", "sport", "religion", "capital", "capital_of_reverse", "type"}) and answer_policy == "entity_attribute" and not head_name:
                report["issues"]["missing_head_name"] += 1
                report["issue_case_ids"]["missing_head_name"].append(sample_id)

            if gate_reason == "low_confidence_popqa_head":
                report["issues"]["low_confidence_popqa_head"] += 1
                report["issue_case_ids"]["low_confidence_popqa_head"].append(sample_id)

        report["status"] = "READY" if sum(report["issues"].values()) == 0 else "CHECK_REQUIRED"
        return report


    def build_covered_case_supervision_row(
            self,
            case: Optional[Dict[str, Any]] = None,
            *,
            covered_case: Optional[bool] = None,
            covered_reason: str = "",
            query_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        case = dict(case or {})
        public_summary = case.get("public_summary", {}) or {}
        retrieval_summary = case.get("retrieval_summary", {}) or {}
        routeb_summary = case.get("routeb_summary", {}) or {}
        answering_summary = case.get("answering_summary", {}) or {}
        metrics = case.get("metrics", {}) or {}
        verification_summary = public_summary.get("verification_summary", {}) or answering_summary.get("verification_summary", {}) or {}
        route = str(case.get("route", "") or public_summary.get("route", "") or "")
        pred_answer = str(case.get("pred_answer", "") or public_summary.get("pred_answer", "") or "")
        final_answer_source = str(public_summary.get("final_answer_source", "") or answering_summary.get("final_answer_source", "") or "")
        subject = str(case.get("subject", "") or "")
        qtype = str(case.get("qtype", "") or "")
        dataset = self._dataset_of_case(case)
        sample_id = str(case.get("sample_id", "") or public_summary.get("sample_id", "") or "")
        retry_reason = str(public_summary.get("retry_reason", "") or answering_summary.get("retry_reason", "") or "")
        retrieval_miss_reason = str(metrics.get("retrieval_miss_reason", "") or "")
        statement_preferred_used = bool(answering_summary.get("statement_preferred_used", False))
        stepe_subgraph_used = bool(answering_summary.get("stepe_subgraph_used", False))
        stepe_best_ceg_used = bool(answering_summary.get("stepe_best_ceg_used", False))
        takeover_target = bool(
            covered_case
            and not bool(metrics.get("generation_hit", False))
            and (statement_preferred_used or stepe_subgraph_used or stepe_best_ceg_used)
            and final_answer_source not in {"stepe_subgraph", "stepe_best_ceg", "statement_preferred"}
        )
        if covered_case is True and bool(metrics.get("generation_hit", False)):
            route_target = "keep_current"
        elif covered_case is True and retry_reason:
            route_target = "retry_needed"
        elif covered_case is True and route == "route_b":
            route_target = "route_b"
        elif covered_case is True and route == "route_a":
            route_target = "route_a"
        elif retrieval_miss_reason:
            route_target = "uncovered"
        else:
            route_target = "unknown"
        return {
            "index": query_index if query_index is not None else case.get("index", None),
            "dataset": dataset,
            "sample_id": sample_id,
            "query": str(case.get("query", "") or public_summary.get("query", "") or case.get("question", "") or ""),
            "subject": subject,
            "qtype": qtype,
            "route": route,
            "eval_profile": str(case.get("evaluation_profile", "") or public_summary.get("evaluation_profile", "") or ""),
            "answer_policy": str(case.get("answer_policy", "") or public_summary.get("answer_policy", "") or ""),
            "pred_answer": pred_answer,
            "final_answer_source": final_answer_source,
            "covered_case": None if covered_case is None else bool(covered_case),
            "covered_reason": str(covered_reason or ""),
            "generation_hit": bool(metrics.get("generation_hit", False)),
            "retrieval_hit_at_5": bool(metrics.get("retrieval_hit_at_5", False)),
            "retrieval_hit_at_10": bool(metrics.get("retrieval_hit_at_10", False)),
            "retrieval_hit_at_5_strict": bool(metrics.get("retrieval_hit_at_5_strict", False)),
            "retrieval_hit_at_10_strict": bool(metrics.get("retrieval_hit_at_10_strict", False)),
            "retrieval_hit_at_5_task_aware": bool(metrics.get("retrieval_hit_at_5_task_aware", False)),
            "retrieval_hit_at_10_task_aware": bool(metrics.get("retrieval_hit_at_10_task_aware", False)),
            "retrieval_miss_reason": retrieval_miss_reason,
            "path_triple_recall": metrics.get("path_triple_recall", None),
            "answer_entity_recall": metrics.get("answer_entity_recall", None),
            "path_completeness_score": metrics.get("path_completeness_score", None),
            "path_metric_applicable": bool(metrics.get("path_metric_applicable", False)),
            "path_bridge_component_hit": bool(metrics.get("path_bridge_component_hit", False)),
            "path_title_component_hit": bool(metrics.get("path_title_component_hit", False)),
            "path_subject_component_hit": bool(metrics.get("path_subject_component_hit", False)),
            "path_answer_component_hit": bool(metrics.get("path_answer_component_hit", False)),
            "path_component_hit_count": int(metrics.get("path_component_hit_count", 0) or 0),
            "evidence_sufficiency_score": float(public_summary.get("evidence_sufficiency_score", 0.0) or 0.0),
            "retry_used": bool(public_summary.get("retry_used", False) or answering_summary.get("retry_used", False)),
            "retry_reason": retry_reason,
            "focused_retry_trigger_reason": str(retrieval_summary.get("focused_retry_trigger_reason", "") or ""),
            "focused_retry_helpful": bool(retrieval_summary.get("focused_retry_helpful", False)),
            "statement_preferred_used": statement_preferred_used,
            "statement_preferred_reason": str(answering_summary.get("statement_preferred_reason", "") or ""),
            "stepe_subgraph_used": stepe_subgraph_used,
            "stepe_subgraph_reason": str(answering_summary.get("stepe_subgraph_reason", "") or ""),
            "stepe_best_ceg_used": stepe_best_ceg_used,
            "stepe_best_ceg_reason": str(answering_summary.get("stepe_best_ceg_reason", "") or ""),
            "statement_bridge_real_injection_used": bool(public_summary.get("statement_bridge_real_injection_used", False)),
            "statement_entries_source_repair_promoted_final_support_count": int(public_summary.get("statement_entries_source_repair_promoted_final_support_count", 0) or 0),
            "verification_pass": bool(verification_summary.get("pass", False)) if isinstance(verification_summary, dict) else False,
            "verification_reason": str(verification_summary.get("reason", "") or "") if isinstance(verification_summary, dict) else "",
            "route_target": route_target,
            "takeover_target": bool(takeover_target),
            "ceg_target": str(answering_summary.get("stepe_best_ceg_candidate", "") or answering_summary.get("stepe_subgraph_best_candidate", "") or ""),
        }

    def build_covered_case_supervision_rows(
            self,
            cases: Optional[List[Dict[str, Any]]] = None,
            *,
            coverage_map: Optional[Dict[Any, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        coverage_map = dict(coverage_map or {})
        for idx, case in enumerate(list(cases or [])):
            case = dict(case or {})
            key = case.get("index", idx)
            cov = dict(coverage_map.get(key, {}) or {})
            rows.append(self.build_covered_case_supervision_row(
                case,
                covered_case=cov.get("covered_case", None),
                covered_reason=str(cov.get("covered_reason", "") or ""),
                query_index=case.get("index", idx),
            ))
        return rows

    def run_generalization_acceptance_check(self, cases: Optional[List[Dict[str, Any]]] = None) -> str:
        report = self.build_generalization_acceptance_report(cases)
        parts = [
            f"GENERALIZATION-CHECK: total={report.get('num_cases', 0)}",
            f"errors={report.get('num_error_cases', 0)}",
            f"datasets={len(report.get('datasets', {}) or {})}",
            f"entity_attr_leak={report.get('issues', {}).get('entity_attribute_on_non_factoid', 0)}",
            f"popqa_qtype_leak={report.get('issues', {}).get('popqa_qtype_on_non_popqa', 0)}",
            f"missing_eval_profile={report.get('issues', {}).get('missing_eval_profile', 0)}",
            f"missing_head_name={report.get('issues', {}).get('missing_head_name', 0)}",
            f"low_conf_popqa={report.get('issues', {}).get('low_confidence_popqa_head', 0)}",
            f"status={report.get('status', 'UNKNOWN')}",
        ]
        return " | ".join(parts)

    def _dataset_of_case(self, case: Dict[str, Any]) -> str:
        return str(case.get("dataset", "") or (case.get("sample_summary", {}) or {}).get("dataset", "") or "unknown").strip().lower()

    def _evaluation_profile_of_case(self, case: Dict[str, Any]) -> str:
        return str(case.get("evaluation_profile", "") or (case.get("eval_profile", {}) or {}).get("evaluation_profile", "") or "")

    def _has_error(self, case: Dict[str, Any]) -> bool:
        err = case.get("error", None)
        if isinstance(err, str):
            return bool(err.strip())
        return err is not None

    def _build_retrieval_summary(self, result: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        retrieval = result.get("retrieval_summary", {}) or {}
        metrics = result.get("metrics", {}) or {}
        controller_debug = retrieval.get("controller_debug", {}) or {}
        return {
            "retrieval_hit_at_5": bool(metrics.get("retrieval_hit_at_5", False)),
            "retrieval_hit_at_10": bool(metrics.get("retrieval_hit_at_10", False)),
            "top_entities_preview": self._make_topk_preview(retrieval.get("top_entities", []), top_k=top_k),
            "top_global_preview": self._make_topk_preview(retrieval.get("top_global_chunks", []), top_k=top_k),
            "top_local_preview": self._make_topk_preview(retrieval.get("top_local_chunks", []), top_k=top_k),
            "top_final_preview": self._make_topk_preview(retrieval.get("top_final_chunks", []), top_k=top_k),
            "controller_debug": {
                "stepping": {
                    "triggered": bool(controller_debug.get("stepping_stone_triggered", False)),
                    "helpful": bool(controller_debug.get("stepping_stone_helpful", False)),
                    "merge_count": int(controller_debug.get("stepping_merge_count", 0) or 0),
                    "candidate_count": int(controller_debug.get("stepping_candidate_count", 0) or 0),
                    "trigger_reason": str(controller_debug.get("stepping_trigger_reason", "") or ""),
                    "skip_reason": str(controller_debug.get("stepping_skip_reason", "") or ""),
                    "queries": controller_debug.get("stepping_stone_queries", []) or [],
                },
                "focused_retry": {
                    "triggered": bool(controller_debug.get("focused_retry_triggered", False)),
                    "helpful": int(controller_debug.get("focused_retry_helpful", 0) or 0),
                    "merge_count": int(controller_debug.get("focused_retry_merge_count", 0) or 0),
                    "trigger_reason": str(controller_debug.get("focused_retry_trigger_reason", "") or ""),
                    "skip_reason": str(controller_debug.get("focused_retry_skip_reason", "") or ""),
                    "queries": controller_debug.get("focused_retry_queries", []) or [],
                    "runs": controller_debug.get("focused_retry_runs", []) or [],
                },
                "stepping_stone_triggered": bool(controller_debug.get("stepping_stone_triggered", False)),
                "stepping_stone_helpful": bool(controller_debug.get("stepping_stone_helpful", False)),
                "stepping_merge_count": int(controller_debug.get("stepping_merge_count", 0) or 0),
                "stepping_candidate_count": int(controller_debug.get("stepping_candidate_count", 0) or 0),
                "stepping_trigger_reason": str(controller_debug.get("stepping_trigger_reason", "") or ""),
                "stepping_skip_reason": str(controller_debug.get("stepping_skip_reason", "") or ""),
                "stepping_stone_queries": controller_debug.get("stepping_stone_queries", []) or [],
                "focused_retry_triggered": bool(controller_debug.get("focused_retry_triggered", False)),
                "focused_retry_helpful": int(controller_debug.get("focused_retry_helpful", 0) or 0),
                "focused_retry_merge_count": int(controller_debug.get("focused_retry_merge_count", 0) or 0),
                "focused_retry_trigger_reason": str(controller_debug.get("focused_retry_trigger_reason", "") or ""),
                "focused_retry_skip_reason": str(controller_debug.get("focused_retry_skip_reason", "") or ""),
                "focused_retry_queries": controller_debug.get("focused_retry_queries", []) or [],
                "focused_retry_runs": controller_debug.get("focused_retry_runs", []) or [],
            },
        }

    def _build_routeb_summary(self, result: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        routeb = result.get("routeb_summary", {}) or {}
        reasoning = self._summarize_reasoning_debug(result)
        return {
            "top_structure_preview": self._make_topk_preview(routeb.get("top_structure_chunks", []), top_k=top_k),
            "top_theme_preview": self._make_topk_preview(routeb.get("top_theme_chunks", []), top_k=top_k),
            "top_micro_preview": self._make_topk_preview(routeb.get("top_micro_chunks", []), top_k=top_k),
            "reasoning": reasoning,
        }

    def _build_debug_case_output(self, result: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        payload = {
            "query": result.get("query", ""),
            "route": result.get("route", ""),
            "dataset": result.get("dataset", ""),
            "sample_id": result.get("sample_id", ""),
            "subject": result.get("subject", ""),
            "qtype": result.get("qtype", ""),
            "task_spec": result.get("task_spec", {}),
            "retrieval_plan": result.get("retrieval_plan", {}),
            "eval_profile": result.get("eval_profile", {}),
            "evaluation_profile": result.get("evaluation_profile", ""),
            "answer_policy": result.get("answer_policy", ""),
            "route_summary": result.get("route_summary", {}),
            "sample_summary": result.get("sample_summary", {}),
            "public_summary": result.get("public_summary", {}),
            "gold_answers": result.get("gold_answers", []),
            "pred_answer": result.get("pred_answer", ""),
            "metrics": result.get("metrics", {}),
            "retrieval_summary": self._build_retrieval_summary(result, top_k=top_k),
            "routeb_summary": self._build_routeb_summary(result, top_k=top_k) if result.get("route") == "route_b" else {},
            "answering_summary": result.get("answering_summary", {}),
            "chain_terminal": ((result.get("public_summary", {}) or {}).get("chain_terminal", {}) or {}),
            "context": self._truncate_debug_payload(result.get("context", ""), max_chars=2000),
        }
        return payload

    def _make_topk_preview(self, records: List[Any], top_k: int = 5) -> List[Dict[str, Any]]:
        preview: List[Dict[str, Any]] = []
        for idx, item in enumerate(list(records or [])[:top_k], 1):
            if isinstance(item, dict):
                preview.append({
                    "rank": int(item.get("rank", idx)),
                    "chunk_key": str(item.get("chunk_key", item.get("entity", "")) or ""),
                    "score": round(self.helper.safe_float(item.get("score", item.get("final_score", 0.0)), 0.0), 6),
                    "text": self._truncate_debug_payload(item.get("text", ""), max_chars=180),
                })
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                preview.append({
                    "rank": idx,
                    "chunk_key": str(item[0]),
                    "score": round(self.helper.safe_float(item[1], 0.0), 6),
                    "text": self._truncate_debug_payload(item[2] if len(item) >= 3 else "", max_chars=180),
                })
            else:
                preview.append({"rank": idx, "value": str(item)})
        return preview

    def _summarize_reasoning_debug(self, result: Dict[str, Any]) -> Dict[str, Any]:
        routeb = result.get("routeb_summary", {}) or {}
        structure = routeb.get("top_structure_chunks", []) or []
        theme = routeb.get("top_theme_chunks", []) or []
        micro = routeb.get("top_micro_chunks", []) or []
        return {
            "has_reasoning": bool(structure or theme or micro),
            "num_structure_chunks": len(structure),
            "num_theme_chunks": len(theme),
            "num_micro_chunks": len(micro),
        }

    def _truncate_debug_payload(self, payload: Any, max_chars: int = 500) -> Any:
        if isinstance(payload, str):
            text = payload.strip()
            if len(text) <= max_chars:
                return text
            return text[: max_chars - 3] + "..."
        if isinstance(payload, dict):
            return {k: self._truncate_debug_payload(v, max_chars=max_chars) for k, v in payload.items()}
        if isinstance(payload, list):
            return [self._truncate_debug_payload(v, max_chars=max_chars) for v in payload[:20]]
        try:
            text = json.dumps(payload, ensure_ascii=False)
        except Exception:
            text = str(payload)
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3] + "..."
