# Core/Evaluation/DynamicBench/reporter.py
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d or {}
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
    return cur

def _normalize_text(x: Any) -> str:
    return str(x or "").strip().lower()

def _pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


class DynamicPaperReporter:
    @staticmethod
    def export_paper_tables(results, out_dir):
        from Core.Evaluation.DynamicBench.paper_eval import export_tables
        return export_tables(results, out_dir)

    """
    D-EVAL-3.2 / D-EVAL-3.3

    输入 dynamic_synthetic_results.json，
    自动生成：
    1. 论文统计表
    2. Top-3 SCV case study
    """

    def load_payload(self, result_path: str) -> Dict[str, Any]:
        path = Path(result_path)
        if not path.exists():
            raise FileNotFoundError(f"result file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def build_paper_table(
        self,
        result_path: str,
        out_json: Optional[str] = None,
        out_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = self.load_payload(result_path)
        cases = payload.get("cases", []) or []

        buckets: Dict[str, Dict[str, Any]] = {}

        def ensure_bucket(update_type: str) -> Dict[str, Any]:
            if update_type not in buckets:
                buckets[update_type] = {
                    "update_type": update_type,
                    "num_cases": 0,
                    "success_count": 0,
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
                    "dynamic_selectivity_visible_count": 0,
                    "dynamic_selectivity_applied_count": 0,
                    "dynamic_candidate_density_sum": 0.0,
                    "dynamic_ratio_sum": 0.0,
                    "dynamic_applied_top_k_sum": 0.0,
                    "scv_events": 0,
                    "conflict_events": 0,
                    "filtered_events": 0,
                    "avg_closure_drop_sum": 0.0,
                    "avg_weight_drop_sum": 0.0,
                }
            return buckets[update_type]

        for case in cases:
            if not isinstance(case, dict):
                continue

            update_type = str(case.get("update_type", "") or "unknown")
            b = ensure_bucket(update_type)
            b["num_cases"] += 1

            flags = case.get("success_flags", {}) or {}
            dyn_eval = case.get("dynamic_eval", {}) or {}

            if bool(
                dyn_eval.get("updated_answer_hit", False)
                or flags.get("dynamic_updates_to_new", False)
            ):
                b["success_count"] += 1

            if bool(dyn_eval.get("old_answer_suppressed", False)):
                b["old_answer_suppressed_count"] += 1

            if bool(dyn_eval.get("dynamic_qsds_used", False)):
                b["dynamic_qsds_used_count"] += 1

            # D-NEW-5.min: paper-facing Update-Aware Dynamic-QSDS diagnostics
            if bool(dyn_eval.get("dynamic_update_aware_qsds_visible", False)):
                b["dynamic_update_aware_qsds_visible_count"] += 1
            if bool(dyn_eval.get("dynamic_update_aware_qsds_enabled", False)):
                b["dynamic_update_aware_qsds_enabled_count"] += 1
            b["dynamic_update_awareness_score_sum"] += float(dyn_eval.get("dynamic_update_awareness_score", 0.0) or 0.0)
            b["dynamic_update_aware_delta_sum"] += float(dyn_eval.get("dynamic_update_aware_delta", 0.0) or 0.0)
            b["dynamic_update_aware_subgraph_score_sum"] += float(dyn_eval.get("dynamic_update_aware_subgraph_score", 0.0) or 0.0)

            # D-NEW-5.1: paper-facing Dynamic Structural Decision diagnostics
            if bool(dyn_eval.get("dynamic_structural_decision_visible", False)):
                b["dynamic_structural_decision_visible_count"] += 1
            if bool(dyn_eval.get("dynamic_structural_decision_enabled", False)):
                b["dynamic_structural_decision_enabled_count"] += 1
            if bool(dyn_eval.get("dynamic_structural_decision_applied", False)):
                b["dynamic_structural_decision_applied_count"] += 1
            b["dynamic_structural_decision_score_sum"] += float(dyn_eval.get("dynamic_structural_decision_score", 0.0) or 0.0)
            b["dynamic_structural_decision_boost_sum"] += float(dyn_eval.get("dynamic_structural_decision_boost", 0.0) or 0.0)

            # D-NEW-1.4: paper-facing selectivity diagnostics
            if bool(dyn_eval.get("dynamic_selectivity_visible", False)):
                b["dynamic_selectivity_visible_count"] += 1
            if bool(dyn_eval.get("dynamic_selectivity_applied", False)):
                b["dynamic_selectivity_applied_count"] += 1
            b["dynamic_candidate_density_sum"] += float(dyn_eval.get("dynamic_candidate_density", 0.0) or 0.0)
            b["dynamic_ratio_sum"] += float(dyn_eval.get("dynamic_ratio", 0.0) or 0.0)
            b["dynamic_applied_top_k_sum"] += float(dyn_eval.get("dynamic_applied_top_k", 0) or 0)

            b["scv_events"] += int(dyn_eval.get("scv_checked_count", 0) or 0)
            b["filtered_events"] += int(
                dyn_eval.get("scv_explanation_filtered_event_count", 0) or 0
            )

            label_hist = _safe_get(
                dyn_eval,
                ["scv_explanation_summary", "label_hist"],
                {},
            ) or {}
            b["conflict_events"] += int(label_hist.get("conflict_path", 0) or 0)

            b["avg_closure_drop_sum"] += float(
                dyn_eval.get("scv_avg_closure_drop", 0.0) or 0.0
            )
            b["avg_weight_drop_sum"] += float(
                dyn_eval.get("scv_avg_weight_drop", 0.0) or 0.0
            )

        rows = []
        overall = {
            "update_type": "overall",
            "num_cases": 0,
            "success_count": 0,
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
            "dynamic_selectivity_visible_count": 0,
            "dynamic_selectivity_applied_count": 0,
            "dynamic_candidate_density_sum": 0.0,
            "dynamic_ratio_sum": 0.0,
            "dynamic_applied_top_k_sum": 0.0,
            "scv_events": 0,
            "conflict_events": 0,
            "filtered_events": 0,
            "avg_closure_drop_sum": 0.0,
            "avg_weight_drop_sum": 0.0,
        }

        preferred_order = [
            "entity_attribute_update",
            "bridge_replacement",
            "theme_expansion",
        ]

        ordered_keys = preferred_order + [
            k for k in sorted(buckets.keys()) if k not in preferred_order
        ]

        for key in ordered_keys:
            if key not in buckets:
                continue
            row = self._finalize_table_row(buckets[key])
            rows.append(row)

            raw = buckets[key]
            for k in overall:
                if k == "update_type":
                    continue
                overall[k] += raw.get(k, 0)

        rows.append(self._finalize_table_row(overall))

        table = {
            "source_path": str(result_path),
            "rows": rows,
            "latex_rows": self._build_latex_rows(rows),
        }

        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(
                json.dumps(table, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        if out_csv:
            self._write_csv(rows, out_csv)

        return table

    def _finalize_table_row(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        n = max(int(raw.get("num_cases", 0) or 0), 1)

        success_rate = raw.get("success_count", 0) / n
        suppression_rate = raw.get("old_answer_suppressed_count", 0) / n
        qsds_rate = raw.get("dynamic_qsds_used_count", 0) / n
        update_qsds_visible_rate = raw.get("dynamic_update_aware_qsds_visible_count", 0) / n
        update_qsds_enabled_rate = raw.get("dynamic_update_aware_qsds_enabled_count", 0) / n
        avg_update_awareness_score = float(raw.get("dynamic_update_awareness_score_sum", 0.0) or 0.0) / n
        avg_update_aware_delta = float(raw.get("dynamic_update_aware_delta_sum", 0.0) or 0.0) / n
        avg_update_aware_subgraph_score = float(raw.get("dynamic_update_aware_subgraph_score_sum", 0.0) or 0.0) / n
        selectivity_visible_rate = raw.get("dynamic_selectivity_visible_count", 0) / n
        selectivity_applied_rate = raw.get("dynamic_selectivity_applied_count", 0) / n
        avg_dynamic_density = float(raw.get("dynamic_candidate_density_sum", 0.0) or 0.0) / n
        avg_dynamic_ratio = float(raw.get("dynamic_ratio_sum", 0.0) or 0.0) / n
        avg_applied_top_k = float(raw.get("dynamic_applied_top_k_sum", 0.0) or 0.0) / n

        return {
            "update_type": raw.get("update_type", "unknown"),
            "num_cases": int(raw.get("num_cases", 0) or 0),
            "success_count": int(raw.get("success_count", 0) or 0),
            "success_rate": round(success_rate, 6),
            "success_rate_str": _pct(success_rate),
            "old_answer_suppressed_count": int(
                raw.get("old_answer_suppressed_count", 0) or 0
            ),
            "old_answer_suppression_rate": round(suppression_rate, 6),
            "old_answer_suppression_rate_str": _pct(suppression_rate),
            "dynamic_qsds_used_count": int(raw.get("dynamic_qsds_used_count", 0) or 0),
            "dynamic_qsds_used_rate": round(qsds_rate, 6),
            "dynamic_qsds_used_rate_str": _pct(qsds_rate),
            "dynamic_update_aware_qsds_visible_count": int(raw.get("dynamic_update_aware_qsds_visible_count", 0) or 0),
            "dynamic_update_aware_qsds_visible_rate": round(update_qsds_visible_rate, 6),
            "dynamic_update_aware_qsds_visible_rate_str": _pct(update_qsds_visible_rate),
            "dynamic_update_aware_qsds_enabled_count": int(raw.get("dynamic_update_aware_qsds_enabled_count", 0) or 0),
            "dynamic_update_aware_qsds_enabled_rate": round(update_qsds_enabled_rate, 6),
            "dynamic_update_aware_qsds_enabled_rate_str": _pct(update_qsds_enabled_rate),
            "avg_dynamic_update_awareness_score": round(avg_update_awareness_score, 6),
            "avg_dynamic_update_aware_delta": round(avg_update_aware_delta, 6),
            "avg_dynamic_update_aware_subgraph_score": round(avg_update_aware_subgraph_score, 6),
            "dynamic_selectivity_visible_count": int(raw.get("dynamic_selectivity_visible_count", 0) or 0),
            "dynamic_selectivity_visible_rate": round(selectivity_visible_rate, 6),
            "dynamic_selectivity_visible_rate_str": _pct(selectivity_visible_rate),
            "dynamic_selectivity_applied_count": int(raw.get("dynamic_selectivity_applied_count", 0) or 0),
            "dynamic_selectivity_applied_rate": round(selectivity_applied_rate, 6),
            "dynamic_selectivity_applied_rate_str": _pct(selectivity_applied_rate),
            "avg_dynamic_candidate_density": round(avg_dynamic_density, 6),
            "avg_dynamic_ratio": round(avg_dynamic_ratio, 6),
            "avg_dynamic_applied_top_k": round(avg_applied_top_k, 6),
            "scv_events": int(raw.get("scv_events", 0) or 0),
            "conflict_events": int(raw.get("conflict_events", 0) or 0),
            "filtered_events": int(raw.get("filtered_events", 0) or 0),
            "avg_closure_drop": round(
                float(raw.get("avg_closure_drop_sum", 0.0) or 0.0) / n,
                6,
            ),
            "avg_weight_drop": round(
                float(raw.get("avg_weight_drop_sum", 0.0) or 0.0) / n,
                6,
            ),
        }

    def _write_csv(self, rows: List[Dict[str, Any]], out_csv: str) -> None:
        path = Path(out_csv)
        path.parent.mkdir(parents=True, exist_ok=True)

        fields = [
            "update_type",
            "num_cases",
            "success_rate_str",
            "old_answer_suppression_rate_str",
            "dynamic_qsds_used_rate_str",
            "dynamic_update_aware_qsds_enabled_rate_str",
            "avg_dynamic_update_awareness_score",
            "avg_dynamic_update_aware_delta",
            "dynamic_selectivity_applied_rate_str",
            "avg_dynamic_ratio",
            "avg_dynamic_applied_top_k",
            "scv_events",
            "conflict_events",
            "filtered_events",
            "avg_closure_drop",
            "avg_weight_drop",
        ]

        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fields})

    def _build_latex_rows(self, rows: List[Dict[str, Any]]) -> List[str]:
        out = []
        for row in rows:
            name = self._pretty_update_type(row.get("update_type", ""))
            out.append(
                f"{name} & "
                f"{row.get('num_cases', 0)} & "
                f"{row.get('success_rate_str', '')} & "
                f"{row.get('old_answer_suppression_rate_str', '')} & "
                f"{row.get('dynamic_qsds_used_rate_str', '')} & "
                f"{row.get('dynamic_update_aware_qsds_enabled_rate_str', '')} & "
                f"{row.get('avg_dynamic_update_awareness_score', 0.0)} & "
                f"{row.get('dynamic_selectivity_applied_rate_str', '')} & "
                f"{row.get('avg_dynamic_applied_top_k', 0.0)} & "
                f"{row.get('scv_events', 0)} & "
                f"{row.get('conflict_events', 0)} \\\\"
            )
        return out

    def _pretty_update_type(self, update_type: str) -> str:
        table = {
            "entity_attribute_update": "Entity Attribute Update",
            "bridge_replacement": "Bridge Replacement",
            "theme_expansion": "Theme Expansion",
            "overall": "Overall",
        }
        return table.get(update_type, str(update_type).replace("_", " ").title())

    def build_selectivity_table(
        self,
        result_path: str,
        out_json: Optional[str] = None,
        out_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-1.4:
        Build a paper-facing table dedicated to Selectivity-Aware Dynamic Retrieval.
        """
        payload = self.load_payload(result_path)
        cases = payload.get("cases", []) or []

        rows = []
        for case in cases:
            if not isinstance(case, dict):
                continue
            dyn_eval = case.get("dynamic_eval", {}) or {}
            sel = case.get("dynamic_selectivity", {}) or _safe_get(case, ["dynamic", "raw", "dhhs_dynamic_selectivity"], {}) or {}
            rows.append({
                "case_id": case.get("case_id", ""),
                "update_type": case.get("update_type", ""),
                "visible": bool(dyn_eval.get("dynamic_selectivity_visible", bool(sel))),
                "enabled": bool(dyn_eval.get("dynamic_selectivity_enabled", _safe_get(sel, ["enabled"], False))),
                "applied": bool(dyn_eval.get("dynamic_selectivity_applied", _safe_get(sel, ["applied"], False))),
                "reason": str(dyn_eval.get("dynamic_selectivity_reason", _safe_get(sel, ["reason"], "")) or ""),
                "candidate_density": float(dyn_eval.get("dynamic_candidate_density", _safe_get(sel, ["candidate_density"], 0.0)) or 0.0),
                "dynamic_ratio": float(dyn_eval.get("dynamic_ratio", _safe_get(sel, ["dynamic_ratio"], 0.0)) or 0.0),
                "touched_theme_count": int(dyn_eval.get("dynamic_touched_theme_count", _safe_get(sel, ["touched_theme_count"], 0)) or 0),
                "scv_risk": float(dyn_eval.get("dynamic_scv_risk", _safe_get(sel, ["scv_risk"], 0.0)) or 0.0),
                "recommended_top_k": int(dyn_eval.get("dynamic_recommended_top_k", _safe_get(sel, ["recommended_top_k"], 0)) or 0),
                "applied_top_k": int(dyn_eval.get("dynamic_applied_top_k", _safe_get(sel, ["applied_top_k"], 0)) or 0),
            })

        n = max(1, len(rows))
        summary = {
            "num_cases": len(rows),
            "visible_rate": round(sum(int(r["visible"]) for r in rows) / n, 6),
            "enabled_rate": round(sum(int(r["enabled"]) for r in rows) / n, 6),
            "applied_rate": round(sum(int(r["applied"]) for r in rows) / n, 6),
            "avg_candidate_density": round(sum(float(r["candidate_density"]) for r in rows) / n, 6),
            "avg_dynamic_ratio": round(sum(float(r["dynamic_ratio"]) for r in rows) / n, 6),
            "avg_touched_theme_count": round(sum(float(r["touched_theme_count"]) for r in rows) / n, 6),
            "avg_scv_risk": round(sum(float(r["scv_risk"]) for r in rows) / n, 6),
            "avg_recommended_top_k": round(sum(float(r["recommended_top_k"]) for r in rows) / n, 6),
            "avg_applied_top_k": round(sum(float(r["applied_top_k"]) for r in rows) / n, 6),
        }

        result = {
            "source_path": str(result_path),
            "summary": summary,
            "rows": rows,
        }

        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if out_csv:
            path = Path(out_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = [
                "case_id", "update_type", "visible", "enabled", "applied", "reason",
                "candidate_density", "dynamic_ratio", "touched_theme_count", "scv_risk",
                "recommended_top_k", "applied_top_k",
            ]
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fields})

        return result

    def build_update_aware_qsds_table(
        self,
        result_path: str,
        out_json: Optional[str] = None,
        out_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-5.min:
        Build a paper-facing table dedicated to Update-Aware Dynamic-QSDS.
        """
        payload = self.load_payload(result_path)
        cases = payload.get("cases", []) or []

        rows = []
        for case in cases:
            if not isinstance(case, dict):
                continue
            dyn_eval = case.get("dynamic_eval", {}) or {}
            qsds = case.get("dynamic_qsds", {}) or _safe_get(case, ["dynamic", "raw", "dhhs_dynamic_subgraph_qsds"], {}) or {}
            source = dyn_eval.get("dynamic_update_aware_source", {}) or qsds.get("update_aware_source", {}) or {}
            rows.append({
                "case_id": case.get("case_id", ""),
                "update_type": case.get("update_type", ""),
                "visible": bool(dyn_eval.get("dynamic_update_aware_qsds_visible", bool(qsds))),
                "enabled": bool(dyn_eval.get("dynamic_update_aware_qsds_enabled", qsds.get("update_aware_enabled", False))),
                "update_awareness_score": float(dyn_eval.get("dynamic_update_awareness_score", qsds.get("update_awareness_score", 0.0)) or 0.0),
                "update_aware_delta": float(dyn_eval.get("dynamic_update_aware_delta", qsds.get("update_aware_delta", 0.0)) or 0.0),
                "base_subgraph_score": float(dyn_eval.get("dynamic_base_subgraph_score", qsds.get("base_subgraph_dynamic_score", 0.0)) or 0.0),
                "update_aware_subgraph_score": float(dyn_eval.get("dynamic_update_aware_subgraph_score", qsds.get("subgraph_dynamic_score", 0.0)) or 0.0),
                "dynamic_ratio": float(source.get("dynamic_ratio", 0.0) or 0.0),
                "scv_risk": float(source.get("scv_risk", 0.0) or 0.0),
                "branch_consistency_score": float(source.get("branch_consistency_score", 0.0) or 0.0),
                "branch_drift_count": int(source.get("branch_drift_count", 0) or 0),
                "stale_conflict_count": int(source.get("stale_conflict_count", 0) or 0),
            })

        n = max(1, len(rows))
        summary = {
            "num_cases": len(rows),
            "visible_rate": round(sum(int(r["visible"]) for r in rows) / n, 6),
            "enabled_rate": round(sum(int(r["enabled"]) for r in rows) / n, 6),
            "avg_update_awareness_score": round(sum(float(r["update_awareness_score"]) for r in rows) / n, 6),
            "avg_update_aware_delta": round(sum(float(r["update_aware_delta"]) for r in rows) / n, 6),
            "avg_base_subgraph_score": round(sum(float(r["base_subgraph_score"]) for r in rows) / n, 6),
            "avg_update_aware_subgraph_score": round(sum(float(r["update_aware_subgraph_score"]) for r in rows) / n, 6),
            "avg_branch_consistency_score": round(sum(float(r["branch_consistency_score"]) for r in rows) / n, 6),
            "total_branch_drift_count": int(sum(int(r["branch_drift_count"]) for r in rows)),
            "total_stale_conflict_count": int(sum(int(r["stale_conflict_count"]) for r in rows)),
        }

        result = {"source_path": str(result_path), "summary": summary, "rows": rows}

        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if out_csv:
            path = Path(out_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = [
                "case_id", "update_type", "visible", "enabled",
                "update_awareness_score", "update_aware_delta",
                "base_subgraph_score", "update_aware_subgraph_score",
                "dynamic_ratio", "scv_risk", "branch_consistency_score",
                "branch_drift_count", "stale_conflict_count",
            ]
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fields})

        return result

    def extract_top_scv_case_studies(
            self,
            result_path: str,
            out_json: Optional[str] = None,
            top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        D-EVAL-3.3.fix:
        Success / Failure stratified SCV case study extraction.

        输出三类：
        1. success_cases：SCV conflict 存在，答案成功从 old -> new，且 old != new
        2. failure_cases：SCV conflict 存在，但动态答案仍未命中新答案
        3. neutral_cases：SCV conflict 存在，但 old == new，答案表面不变化
        """
        payload = self.load_payload(result_path)
        cases = payload.get("cases", []) or []

        success_cases = []
        failure_cases = []
        neutral_cases = []

        for case in cases:
            if not isinstance(case, dict):
                continue

            dyn_eval = case.get("dynamic_eval", {}) or {}
            summary = dyn_eval.get("scv_explanation_summary", {}) or {}
            label_hist = summary.get("label_hist", {}) or {}

            conflict_events = int(label_hist.get("conflict_path", 0) or 0)
            filtered_events = int(
                dyn_eval.get("scv_explanation_filtered_event_count", 0) or 0
            )
            avg_closure_drop = float(dyn_eval.get("scv_avg_closure_drop", 0.0) or 0.0)
            avg_weight_drop = float(dyn_eval.get("scv_avg_weight_drop", 0.0) or 0.0)

            if conflict_events <= 0 and filtered_events <= 0:
                continue

            original_answer = str(case.get("original_answer", "") or "")
            updated_answer = str(case.get("updated_answer", "") or "")
            old_new_changed = _normalize_text(original_answer) != _normalize_text(updated_answer)

            updated_answer_hit = bool(dyn_eval.get("updated_answer_hit", False))
            old_answer_suppressed = bool(dyn_eval.get("old_answer_suppressed", False))
            dynamic_qsds_used = bool(dyn_eval.get("dynamic_qsds_used", False))

            rank_score = (
                    conflict_events * 2.0
                    + filtered_events * 1.0
                    + avg_closure_drop * 10.0
                    + avg_weight_drop * 5.0
            )

            filtered = summary.get("filtered_events", []) or []
            top_events = summary.get("top_events", []) or []
            representative_event = (
                filtered[0]
                if filtered
                else (top_events[0] if top_events else {})
            )

            item = {
                "case_id": case.get("case_id", ""),
                "dataset": case.get("dataset", ""),
                "update_type": case.get("update_type", ""),
                "case_study_type": "",
                "rank_score": round(rank_score, 6),

                "question": case.get("dynamic_question", "")
                            or case.get("original_question", ""),
                "original_answer": original_answer,
                "updated_answer": updated_answer,

                "static_pred": _safe_get(case, ["static", "pred_answer"], ""),
                "dynamic_pred": _safe_get(case, ["dynamic", "pred_answer"], ""),

                "old_new_changed": old_new_changed,
                "updated_answer_hit": updated_answer_hit,
                "old_answer_suppressed": old_answer_suppressed,
                "dynamic_qsds_used": dynamic_qsds_used,

                "conflict_events": conflict_events,
                "filtered_events": filtered_events,
                "avg_closure_drop": round(avg_closure_drop, 6),
                "avg_weight_drop": round(avg_weight_drop, 6),

                "representative_event": representative_event,
                "case_study_summary": self._build_case_study_summary(
                    case,
                    representative_event,
                    conflict_events,
                    filtered_events,
                    avg_closure_drop,
                    avg_weight_drop,
                ),
            }

            if old_new_changed and updated_answer_hit and old_answer_suppressed:
                item["case_study_type"] = "success"
                success_cases.append(item)
            elif old_new_changed and not updated_answer_hit:
                item["case_study_type"] = "failure_boundary"
                failure_cases.append(item)
            else:
                item["case_study_type"] = "neutral_scv_only"
                neutral_cases.append(item)

        def _sort_key(x: Dict[str, Any]):
            return (
                float(x.get("rank_score", 0.0) or 0.0),
                int(x.get("conflict_events", 0) or 0),
                int(x.get("filtered_events", 0) or 0),
                float(x.get("avg_weight_drop", 0.0) or 0.0),
            )

        success_cases.sort(key=_sort_key, reverse=True)
        failure_cases.sort(key=_sort_key, reverse=True)
        neutral_cases.sort(key=_sort_key, reverse=True)

        # 展示用 Top-K：优先成功案例；不足则补失败边界；最后补 neutral SCV-only。
        selected = []
        selected.extend(success_cases[:top_k])

        if len(selected) < top_k:
            selected.extend(failure_cases[: top_k - len(selected)])

        if len(selected) < top_k:
            selected.extend(neutral_cases[: top_k - len(selected)])

        result = {
            "source_path": str(result_path),
            "top_k": int(top_k),

            "selection_policy": (
                "success first; then failure boundary; then neutral SCV-only cases"
            ),

            "num_success_cases": len(success_cases),
            "num_failure_boundary_cases": len(failure_cases),
            "num_neutral_scv_only_cases": len(neutral_cases),

            "success_cases": success_cases[: int(top_k)],
            "failure_cases": failure_cases[: int(top_k)],
            "neutral_cases": neutral_cases[: int(top_k)],

            "cases": selected[: int(top_k)],
        }

        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return result

    def _build_case_study_summary(
        self,
        case: Dict[str, Any],
        event: Dict[str, Any],
        conflict_events: int,
        filtered_events: int,
        avg_closure_drop: float,
        avg_weight_drop: float,
    ) -> Dict[str, Any]:
        return {
            "case_id": case.get("case_id", ""),
            "update_type": case.get("update_type", ""),
            "question": case.get("dynamic_question", "")
                        or case.get("original_question", ""),

            "before_answer": _safe_get(case, ["static", "pred_answer"], ""),
            "after_answer": _safe_get(case, ["dynamic", "pred_answer"], ""),
            "gold_old_answer": case.get("original_answer", ""),
            "gold_updated_answer": case.get("updated_answer", ""),

            "bridge_entity": event.get("bridge_entity", ""),
            "scv_label": event.get("scv_label", ""),
            "scv_reason": event.get("scv_reason", ""),

            "affected_chunks": event.get("affected_chunks", []),
            "dynamic_chunk_key": event.get("dynamic_chunk_key", ""),
            "stale_bridge_suppressed_by": event.get(
                "stale_bridge_suppressed_by", ""
            ),

            "closure_before": event.get("closure_before", 0.0),
            "closure_after": event.get("closure_after", 0.0),
            "closure_drop": event.get("closure_drop", avg_closure_drop),

            "weight_before": event.get("weight_before", 1.0),
            "weight_after": event.get("weight_after", 1.0),
            "weight_drop": event.get("weight_drop", avg_weight_drop),

            "conflict_events": conflict_events,
            "filtered_events": filtered_events,
            "chunk_text_preview": event.get("chunk_text_preview", ""),
        }

    def _latex_escape(self, s: Any) -> str:
        s = str(s or "")
        return (
            s.replace("\\", r"\textbackslash{}")
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("$", r"\$")
            .replace("#", r"\#")
            .replace("_", r"\_")
            .replace("{", r"\{")
            .replace("}", r"\}")
        )

    def export_latex_table(
            self,
            result_path: str,
            out_tex: str,
            caption: str = "Dynamic evaluation results of D-HHSRAG.",
            label: str = "tab:dhhs_dynamic_eval",
    ) -> str:
        table = self.build_paper_table(result_path=result_path)
        rows = table.get("rows", []) or []

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{self._latex_escape(caption)}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Update Type & Cases & Success & Old Supp. & Dyn-QSDS & Sel. Applied & Avg $K_d$ & SCV Events & Conflict \\",
            r"\midrule",
        ]

        for row in rows:
            name = self._pretty_update_type(row.get("update_type", ""))
            if row.get("update_type") == "overall":
                lines.append(r"\midrule")
            lines.append(
                f"{self._latex_escape(name)} & "
                f"{row.get('num_cases', 0)} & "
                f"{row.get('success_rate_str', '')} & "
                f"{row.get('old_answer_suppression_rate_str', '')} & "
                f"{row.get('dynamic_qsds_used_rate_str', '')} & "
                f"{row.get('dynamic_update_aware_qsds_enabled_rate_str', '')} & "
                f"{row.get('avg_dynamic_update_awareness_score', 0.0)} & "
                f"{row.get('dynamic_selectivity_applied_rate_str', '')} & "
                f"{row.get('avg_dynamic_applied_top_k', 0.0)} & "
                f"{row.get('scv_events', 0)} & "
                f"{row.get('conflict_events', 0)} \\\\"
            )

        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])

        tex = "\n".join(lines)
        Path(out_tex).parent.mkdir(parents=True, exist_ok=True)
        Path(out_tex).write_text(tex, encoding="utf-8")
        return tex

    def export_case_figure_payload(
            self,
            case_study_path: str,
            out_json: str,
            top_k: int = 3,
    ) -> Dict[str, Any]:
        payload = self.load_payload(case_study_path)
        cases = payload.get("cases", []) or []

        figures = []
        for case in cases[:top_k]:
            ev = case.get("representative_event", {}) or {}
            summary = case.get("case_study_summary", {}) or {}

            figures.append({
                "case_id": case.get("case_id", ""),
                "case_study_type": case.get("case_study_type", ""),
                "question": case.get("question", ""),

                "before": {
                    "bridge": summary.get("bridge_entity", ""),
                    "answer": summary.get("before_answer", case.get("static_pred", "")),
                    "gold_answer": case.get("original_answer", ""),
                },
                "after": {
                    "new_bridge_hint": case.get("updated_answer", ""),
                    "answer": summary.get("after_answer", case.get("dynamic_pred", "")),
                    "gold_answer": case.get("updated_answer", ""),
                },
                "scv": {
                    "label": ev.get("scv_label", ""),
                    "reason": ev.get("scv_reason", ""),
                    "closure_before": ev.get("closure_before", 0.0),
                    "closure_after": ev.get("closure_after", 0.0),
                    "closure_drop": ev.get("closure_drop", 0.0),
                    "weight_before": ev.get("weight_before", 1.0),
                    "weight_after": ev.get("weight_after", 1.0),
                    "weight_drop": ev.get("weight_drop", 0.0),
                    "conflict_events": case.get("conflict_events", 0),
                    "filtered_events": case.get("filtered_events", 0),
                },
                "figure_text": {
                    "left_title": "Before dynamic update",
                    "middle_title": "SCV purification",
                    "right_title": "After dynamic update",
                    "left_node": f"{case.get('question', '')}",
                    "middle_node": f"{ev.get('scv_label', '')}: {ev.get('bridge_entity', '')}",
                    "right_node": f"Predicted answer: {case.get('dynamic_pred', '')}",
                }
            })

        result = {
            "source_path": str(case_study_path),
            "num_figures": len(figures),
            "figures": figures,
        }

        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    # =========================================================
    # D-NEW-6.2: LaTeX table export
    # =========================================================
    def export_dynamic_latex_tables(
            self,
            result_path: str,
            out_dir: str,
    ) -> Dict[str, Any]:
        """
        D-NEW-6.2:
        Export three paper-facing LaTeX tables from DynamicBench results:
        1) update performance;
        2) dynamic structural components;
        3) runtime cost.

        This function only formats existing DynamicBench metrics and does not
        change evaluation or retrieval behavior.
        """
        payload = self.load_payload(result_path)
        summary = payload.get("summary", {}) or {}
        by_type = summary.get("by_update_type", {}) or {}
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        table_update = self._latex_dynamic_update_performance(summary, by_type)
        table_components = self._latex_dynamic_components(summary)
        table_runtime = self._latex_dynamic_runtime(summary)

        files = {
            "table_dynamic_update_performance": out_root / "table_dynamic_update_performance.tex",
            "table_dynamic_components": out_root / "table_dynamic_components.tex",
            "table_runtime_cost": out_root / "table_runtime_cost.tex",
        }
        files["table_dynamic_update_performance"].write_text(table_update, encoding="utf-8")
        files["table_dynamic_components"].write_text(table_components, encoding="utf-8")
        files["table_runtime_cost"].write_text(table_runtime, encoding="utf-8")

        manifest = {
            "source_path": str(result_path),
            "out_dir": str(out_root),
            "files": {k: str(v) for k, v in files.items()},
        }
        (out_root / "dynamic_latex_tables_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    def _latex_rate(self, x: Any) -> str:
        try:
            return f"{100.0 * float(x or 0.0):.1f}"
        except Exception:
            return "0.0"

    def _latex_num(self, x: Any, ndigits: int = 3) -> str:
        try:
            return f"{float(x or 0.0):.{ndigits}f}"
        except Exception:
            return f"{0.0:.{ndigits}f}"

    def _latex_dynamic_update_performance(self, summary: Dict[str, Any], by_type: Dict[str, Any]) -> str:
        order = ["entity_attribute_update", "bridge_replacement", "theme_expansion"]
        names = {
            "entity_attribute_update": "Entity Attribute",
            "bridge_replacement": "Bridge Replacement",
            "theme_expansion": "Theme Expansion",
        }
        rows = []
        for key in order:
            b = by_type.get(key, {}) or {}
            if not b:
                continue
            rows.append(
                f"{self._latex_escape(names.get(key, key))} & "
                f"{int(b.get('num_cases', 0) or 0)} & "
                f"{self._latex_rate(b.get('updated_answer_hit_rate', 0.0))} & "
                f"{self._latex_rate(b.get('old_answer_suppressed_rate', 0.0))} & "
                f"{self._latex_rate(b.get('old_answer_replacement_rate', b.get('old_answer_replaced_rate', 0.0)))} \\\\" 
            )
        if not rows:
            rows.append(
                f"Overall & {int(summary.get('num_ok_cases', 0) or 0)} & "
                f"{self._latex_rate(summary.get('updated_answer_hit_rate', 0.0))} & "
                f"{self._latex_rate(summary.get('old_answer_suppression_rate', 0.0))} & "
                f"{self._latex_rate(summary.get('old_answer_replacement_rate', 0.0))} \\\\" 
            )
        body = "\n".join(rows)
        return (
            "\\begin{table}[t]\n"
            "\\centering\n"
            "\\caption{Dynamic update performance by update type.}\n"
            "\\label{tab:dynamic-update-performance}\n"
            "\\begin{tabular}{lrrrr}\n"
            "\\toprule\n"
            "Update Type & Cases & Updated Hit (\\%) & Old Supp. (\\%) & Replacement (\\%) \\\\\n"
            "\\midrule\n"
            f"{body}\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table}\n"
        )

    def _latex_dynamic_components(self, summary: Dict[str, Any]) -> str:
        component_summary = summary.get("dynamic_component_summary", {}) or {}
        if not component_summary:
            component_summary = {
                "selectivity": {
                    "visible_rate": summary.get("dynamic_selectivity_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_selectivity_applied_rate", 0.0),
                    "score": summary.get("avg_dynamic_candidate_density", 0.0),
                },
                "prrr": {
                    "visible_rate": summary.get("dynamic_prrr_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_recheck_trigger_rate", 0.0),
                    "score": summary.get("avg_dynamic_recheck_query_count", 0.0),
                },
                "branch_refinement": {
                    "visible_rate": summary.get("dynamic_branch_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_branch_refined_rate", 0.0),
                    "score": summary.get("avg_dynamic_branch_consistency_score", 0.0),
                },
                "structural_annotation": {
                    "visible_rate": summary.get("dynamic_annotation_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_annotation_visible_rate", 0.0),
                    "score": summary.get("avg_dynamic_annotation_count", 0.0),
                },
                "update_aware_qsds": {
                    "visible_rate": summary.get("dynamic_update_aware_qsds_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_qsds_used_rate", 0.0),
                    "score": summary.get("avg_dynamic_update_awareness_score", 0.0),
                },
                "structural_decision": {
                    "visible_rate": summary.get("dynamic_structural_decision_visible_rate", 0.0),
                    "applied_rate": summary.get("dynamic_structural_decision_applied_rate", 0.0),
                    "score": summary.get("avg_dynamic_structural_decision_score", 0.0),
                },
            }
        names = {
            "selectivity": "Selectivity",
            "prrr": "PRRR",
            "branch_refinement": "Branch Refinement",
            "structural_annotation": "Structural Annotation",
            "update_aware_qsds": "Update-Aware QSDS",
            "structural_decision": "Structural Decision",
        }
        rows = []
        for key in ["selectivity", "prrr", "branch_refinement", "structural_annotation", "update_aware_qsds", "structural_decision"]:
            c = component_summary.get(key, {}) or {}
            rows.append(
                f"{self._latex_escape(names.get(key, key))} & "
                f"{self._latex_rate(c.get('visible_rate', 0.0))} & "
                f"{self._latex_rate(c.get('applied_rate', c.get('enabled_rate', 0.0)))} & "
                f"{self._latex_num(c.get('score', 0.0), 3)} \\\\" 
            )
        body = "\n".join(rows)
        return (
            "\\begin{table}[t]\n"
            "\\centering\n"
            "\\caption{Visibility, activation, and average score of dynamic structural components.}\n"
            "\\label{tab:dynamic-components}\n"
            "\\begin{tabular}{lrrr}\n"
            "\\toprule\n"
            "Component & Visible (\\%) & Applied (\\%) & Avg. Score \\\\\n"
            "\\midrule\n"
            f"{body}\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table}\n"
        )

    def _latex_dynamic_runtime(self, summary: Dict[str, Any]) -> str:
        """
        D-PROFILE-1.5.fix:
        Export the reviewer-facing efficiency and scalability table.

        Columns:
          Dataset, Chunks, Hypergraph Size, NNZ, Construction,
          Training, Latency, Memory.

        Hypergraph Size is |V|/|E_m|/|E_M|.
        NNZ is the number of non-zero node--hyperedge incidence entries.
        If only DynamicBench has been profiled, benchmark dataset rows are
        emitted as placeholders so the paper table shape remains stable.
        """
        profile = summary.get("system_overhead_profile", {}) or {}
        size = profile.get("size", {}) or {}

        def _first(*values, default=""):
            for v in values:
                if v not in (None, "", [], {}):
                    return v
            return default

        def _fmt_num(value: Any, ndigits: int = 3, placeholder: str = "...") -> str:
            if value in (None, ""):
                return placeholder
            if isinstance(value, str) and value.strip() in {"...", "--", "-"}:
                return value.strip()
            try:
                return f"{float(value):.{ndigits}f}"
            except Exception:
                return placeholder

        def _fmt_int(value: Any, placeholder: str = "...") -> str:
            if value in (None, ""):
                return placeholder
            if isinstance(value, str) and value.strip() in {"...", "--", "-"}:
                return value.strip()
            try:
                return str(int(float(value)))
            except Exception:
                return placeholder

        def _make_row(row: Dict[str, Any]) -> str:
            dataset = str(row.get("dataset", "") or "...")
            chunks = _fmt_int(row.get("num_chunks", row.get("chunks", "")))
            hypergraph_size = str(_first(
                row.get("hypergraph_size_v_em_eM"),
                row.get("hypergraph_size"),
                default="...",
            ))
            nnz = _fmt_int(row.get("num_incidence_edges", row.get("nnz", "")))
            construction = _fmt_num(_first(
                row.get("hypergraph_build_time_sec"),
                row.get("construction_time_sec"),
                row.get("construction"),
                default="",
            ), 3)
            training = _fmt_num(_first(
                row.get("hhgcl_train_time_sec"),
                row.get("training_time_sec"),
                row.get("training"),
                default="",
            ), 3)
            latency = _fmt_num(_first(
                row.get("avg_query_latency_sec"),
                row.get("avg_dynamic_query_time_sec"),
                row.get("latency_sec"),
                row.get("latency"),
                default="",
            ), 3)
            memory = _fmt_num(_first(
                row.get("rss_memory_delta_mb"),
                row.get("memory_mb"),
                row.get("memory"),
                default="",
            ), 1)
            return (
                f"{self._latex_escape(dataset)} & {chunks} & "
                f"{self._latex_escape(hypergraph_size)} & {nnz} & "
                f"{construction} & {training} & {latency} & {memory} \\\\" 
            )

        # Current DynamicBench row generated from the summary-level profiler.
        dynamicbench_row = {
            "dataset": str(summary.get("dataset", "DynamicBench") or "DynamicBench"),
            "num_chunks": _first(summary.get("num_chunks"), size.get("num_chunks"), default=""),
            "hypergraph_size_v_em_eM": _first(
                summary.get("hypergraph_size_v_em_eM"),
                size.get("hypergraph_size_v_em_eM"),
                default=f"{int(_first(summary.get('num_entities'), size.get('num_entities'), default=0) or 0)}/"
                        f"{int(_first(summary.get('num_micro_hyperedges'), size.get('num_micro_hyperedges'), default=0) or 0)}/"
                        f"{int(_first(summary.get('num_macro_hyperedges'), size.get('num_macro_hyperedges'), default=0) or 0)}",
            ),
            "num_incidence_edges": _first(summary.get("num_incidence_edges"), size.get("num_incidence_edges"), default=""),
            "hypergraph_build_time_sec": _first(summary.get("hypergraph_build_time_sec"), profile.get("hypergraph_build_time_sec"), default=""),
            "hhgcl_train_time_sec": _first(summary.get("hhgcl_train_time_sec"), profile.get("hhgcl_train_time_sec"), default=""),
            "avg_query_latency_sec": _first(summary.get("avg_query_latency_sec"), summary.get("avg_dynamic_query_time_sec"), default=""),
            "rss_memory_delta_mb": _first(summary.get("rss_memory_delta_mb"), profile.get("rss_memory_delta_mb"), default=""),
        }

        # Optional future multi-dataset/scale rows. These allow the same reporter
        # to populate PopQA/HotpotQA/MuSiQue/2Wiki/QuALITY once profiled.
        extra_rows = []
        for key in ("system_overhead_rows", "efficiency_rows", "scalability_rows"):
            rows = summary.get(key, []) or []
            if isinstance(rows, list):
                extra_rows.extend([r for r in rows if isinstance(r, dict)])

        ordered_names = ["DynamicBench", "PopQA", "HotpotQA", "MuSiQue", "2Wiki", "QuALITY"]
        row_by_name: Dict[str, Dict[str, Any]] = {"DynamicBench": dynamicbench_row}
        for r in extra_rows:
            name = str(r.get("dataset", "") or "").strip()
            if name:
                row_by_name[name] = r

        body_rows = []
        for name in ordered_names:
            row = row_by_name.get(name)
            if row is None:
                row = {
                    "dataset": name,
                    "num_chunks": "...",
                    "hypergraph_size_v_em_eM": "...",
                    "num_incidence_edges": "...",
                    "hypergraph_build_time_sec": "...",
                    "hhgcl_train_time_sec": "...",
                    "avg_query_latency_sec": "...",
                    "rss_memory_delta_mb": "...",
                }
            body_rows.append(_make_row(row))

        body = "\n".join(body_rows)
        return (
            "\\begin{table}[t]\n"
            "\\centering\n"
            "\\caption{Efficiency and scalability statistics of HHS-RAG. Hypergraph size is reported as $|V|/|\\mathcal{E}_m|/|\\mathcal{E}_M|$.}\n"
            "\\label{tab:system-overhead}\n"
            "\\begin{tabular}{lrrrrrrr}\n"
            "\\toprule\n"
            "Dataset & Chunks & Hypergraph Size & NNZ & Construction & Training & Latency & Memory \\\\\n"
            "\\midrule\n"
            f"{body}\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table}\n"
        )

    # =========================================================
    # D-NEW-6.3: Case figure payload export
    # =========================================================
    def export_dynamic_case_figure_payload(
            self,
            result_path: str,
            out_json: str,
            top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        D-NEW-6.3:
        Export a compact end-to-end figure payload from raw DynamicBench cases.
        The output is intended for paper figures and does not depend on the older
        SCV-only case-study JSON.
        """
        payload = self.load_payload(result_path)
        cases = [c for c in (payload.get("cases", []) or []) if isinstance(c, dict) and c.get("status") == "ok"]

        def score_case(c: Dict[str, Any]) -> tuple:
            de = c.get("dynamic_eval", {}) or {}
            return (
                int(bool(de.get("updated_answer_hit", False))),
                int(bool(de.get("old_answer_suppressed", False))),
                float(de.get("dynamic_structural_decision_score", 0.0) or 0.0),
                float(de.get("dynamic_update_aware_subgraph_score", 0.0) or 0.0),
            )

        cases = sorted(cases, key=score_case, reverse=True)[: int(top_k or 3)]
        figures = []
        for c in cases:
            de = c.get("dynamic_eval", {}) or {}
            figures.append({
                "case_id": c.get("case_id", ""),
                "update_type": c.get("update_type", ""),
                "question": c.get("dynamic_question", c.get("original_question", "")),
                "answers": {
                    "original_answer": c.get("original_answer", ""),
                    "updated_answer": c.get("updated_answer", ""),
                    "static_pred": c.get("static_pred", ""),
                    "dynamic_pred": c.get("dynamic_pred", ""),
                },
                "selectivity": c.get("dynamic_selectivity", {}) or {},
                "prrr": c.get("dynamic_prrr", {}) or {},
                "branch_refinement": c.get("dynamic_branch_refinement", {}) or {},
                "annotation": c.get("dynamic_structural_annotation", {}) or {},
                "scv": {
                    "checked_count": de.get("scv_checked_count", 0),
                    "pseudo_bridge_count": de.get("scv_pseudo_bridge_count", 0),
                    "filtered_count": de.get("scv_filtered_count", 0),
                    "label_hist": (de.get("scv_explanation_summary", {}) or {}).get("label_hist", {}),
                    "top_events": (de.get("scv_explanation_summary", {}) or {}).get("top_events", []),
                },
                "dynamic_qsds": c.get("dynamic_qsds", {}) or {},
                "decision": {
                    "visible": bool(de.get("dynamic_structural_decision_visible", False)),
                    "enabled": bool(de.get("dynamic_structural_decision_enabled", False)),
                    "applied": bool(de.get("dynamic_structural_decision_applied", False)),
                    "score": float(de.get("dynamic_structural_decision_score", 0.0) or 0.0),
                    "boost": float(de.get("dynamic_structural_decision_boost", 0.0) or 0.0),
                    "reason": str(de.get("dynamic_structural_decision_reason", "") or ""),
                    "selected_chunk_key": str(de.get("dynamic_structural_decision_selected_chunk_key", "") or ""),
                },
                "figure_nodes": [
                    {"id": "query", "label": "Query", "text": c.get("dynamic_question", c.get("original_question", ""))},
                    {"id": "selectivity", "label": "Selectivity", "text": str(de.get("dynamic_selectivity_reason", ""))},
                    {"id": "scv", "label": "SCV", "text": f"filtered={de.get('scv_filtered_count', 0)}"},
                    {"id": "qsds", "label": "Update-Aware QSDS", "text": f"score={de.get('dynamic_update_aware_subgraph_score', 0.0)}"},
                    {"id": "decision", "label": "Decision", "text": c.get("dynamic_pred", "")},
                ],
                "figure_edges": [
                    ["query", "selectivity"],
                    ["selectivity", "scv"],
                    ["scv", "qsds"],
                    ["qsds", "decision"],
                ],
            })

        result = {
            "source_path": str(result_path),
            "num_figures": len(figures),
            "figures": figures,
        }
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def export_case_narratives(
            self,
            case_study_path: str,
            out_json: str,
            out_md: Optional[str] = None,
            top_k: int = 3,
    ) -> Dict[str, Any]:
        payload = self.load_payload(case_study_path)
        cases = payload.get("cases", []) or []

        narratives = []
        md_lines = []

        for idx, case in enumerate(cases[:top_k], 1):
            ev = case.get("representative_event", {}) or {}
            ctype = case.get("case_study_type", "")
            question = case.get("question", "")
            old_ans = case.get("original_answer", "")
            new_ans = case.get("updated_answer", "")
            static_pred = case.get("static_pred", "")
            dynamic_pred = case.get("dynamic_pred", "")
            bridge = ev.get("bridge_entity", "")
            reason = ev.get("scv_reason", "")
            weight_drop = ev.get("weight_drop", 0.0)

            if ctype == "success":
                text = (
                    f"Case {idx} is a successful bridge-replacement example. "
                    f"The question asks: \"{question}\". Before the update, the stale bridge "
                    f"entity {bridge} led the system to the old answer \"{static_pred}\". "
                    f"After the dynamic update, SCV labeled this path as a conflict path "
                    f"because of {reason}, reducing its evidence weight by {weight_drop}. "
                    f"Dynamic-QSDS then selected the updated evidence path and changed the "
                    f"answer from \"{old_ans}\" to \"{dynamic_pred}\", matching the updated "
                    f"answer \"{new_ans}\"."
                )
            elif ctype == "failure_boundary":
                text = (
                    f"Case {idx} is a failure-boundary example. The question asks: \"{question}\". "
                    f"SCV correctly detected the stale bridge {bridge} and labeled it as a "
                    f"conflict path, but the final answer remained \"{dynamic_pred}\" instead "
                    f"of the updated answer \"{new_ans}\". This indicates that although "
                    f"dynamic evidence purification was triggered, the final answer selector "
                    f"did not fully transfer decision authority to the updated path."
                )
            else:
                text = (
                    f"Case {idx} is a neutral SCV-only example. SCV detected a stale bridge "
                    f"through {bridge}, but the old and updated answers are both \"{new_ans}\". "
                    f"Therefore, the case verifies structural purification behavior but does "
                    f"not demonstrate an observable answer change."
                )

            item = {
                "case_id": case.get("case_id", ""),
                "case_study_type": ctype,
                "question": question,
                "narrative": text,
            }
            narratives.append(item)

            md_lines.append(f"### Case {idx}: {case.get('case_id', '')}")
            md_lines.append("")
            md_lines.append(text)
            md_lines.append("")

        result = {
            "source_path": str(case_study_path),
            "num_narratives": len(narratives),
            "narratives": narratives,
        }

        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if out_md:
            Path(out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(out_md).write_text("\n".join(md_lines), encoding="utf-8")

        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--result_path", required=True)
    parser.add_argument("--out_dir", default="Core/Evaluation/DynamicBench/dynamic_cases")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    reporter = DynamicPaperReporter()

    table = reporter.build_paper_table(
        result_path=args.result_path,
        out_json=str(out_dir / "dynamic_eval_table.json"),
        out_csv=str(out_dir / "dynamic_eval_table.csv"),
    )

    cases = reporter.extract_top_scv_case_studies(
        result_path=args.result_path,
        out_json=str(out_dir / "dynamic_scv_case_studies.json"),
        top_k=args.top_k,
    )

    print(json.dumps({
        "table_rows": table["rows"],
        "top_cases": cases["cases"],
    }, ensure_ascii=False, indent=2))