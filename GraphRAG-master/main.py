# 从 Core.GraphRAG 模块导入 GraphRAG 类，用于处理图相关的 RAG 任务
import json
# 导入 argparse 模块，用于解析命令行参数
# 导入 os 模块，用于与操作系统进行交互，如文件和目录操作
import os
import re
import time
import sys

os.environ["OMP_NUM_THREADS"] = "1"  # 避免 KMeans 内存泄漏
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 临时允许重复 OpenMP 库

import numpy as np
from sklearn.model_selection import KFold

async def run_chapter4_paper(digimon, manifest_path, out_dir, *, method="D-HHSRAG",
                             token_counter=None, update_ready=None):
    from Core.Evaluation.DynamicBench.runner import DynamicBenchmarkRunner
    with open(manifest_path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    return await DynamicBenchmarkRunner(digimon).run_paper_protocol(
        manifest, out_dir, method=method, token_counter=token_counter,
        update_ready=update_ready)

from Core.GraphRAG import GraphRAG
# 从 Option.Config2 模块导入 Config 类，用于配置实验参数
from Option.Config2 import Config

# 导入 asyncio 模块，用于支持异步编程
import asyncio
# 从 pathlib 模块导入 Path 类，用于处理文件路径
from pathlib import Path
# 从 shutil 模块导入 copyfile 函数，用于复制文件
from shutil import copyfile
# 从 Data.QueryDataset 模块导入 RAGQueryDataset 类，用于加载查询数据集
from Data.QueryDataset import RAGQueryDataset
# 导入 pandas 库并简称为 pd，用于数据处理和分析
import pandas as pd
# 从 Core.Utils.Evaluation 模块导入 Evaluator 类，用于评估实验结果
from Core.Utils.Evaluation import Evaluator
import warnings

# 忽略所有 RuntimeWarning（包括 threadpoolctl 的 OpenMP 警告）
warnings.filterwarnings("ignore", category=RuntimeWarning)


def normalize_dataset_name(dataset_name: str) -> str:
    name = str(dataset_name or "").strip().lower()
    alias = {
        "popqa": "popqa",
        "popqa_test": "popqa",
        "popqa_dev": "popqa",
        "musique": "musique",
        "hotpot": "hotpotqa",
        "hotpotqa": "hotpotqa",
        "multihop_rag": "multihop_rag",
        "multihop-rag": "multihop_rag",
        "multihoprag": "multihop_rag",
        "multihop_rag_summary": "multihop_rag_summary",
        "multihop-rag-summary": "multihop_rag_summary",
        "multihopragsummary": "multihop_rag_summary",
        "quality": "quality",
    }
    return alias.get(name, name or "unknown")


def resolve_dataset_eval_config(dataset_name: str) -> dict:
    dataset = normalize_dataset_name(dataset_name)
    table = {
        "popqa": {
            "eval_profile": "short_factoid",
            "expects_multiple_choice": False,
            "expects_abstain": False,
            "prefer_supporting_facts": False,
        },
        "musique": {
            "eval_profile": "multi_hop_free_form",
            "expects_multiple_choice": False,
            "expects_abstain": False,
            "prefer_supporting_facts": True,
        },
        "hotpotqa": {
            "eval_profile": "supporting_fact_multi_hop",
            "expects_multiple_choice": False,
            "expects_abstain": False,
            "prefer_supporting_facts": True,
        },
        "multihop_rag": {
            "eval_profile": "rag_multi_hop",
            "expects_multiple_choice": False,
            "expects_abstain": True,
            "prefer_supporting_facts": True,
        },
        "multihop_rag_summary": {
            "eval_profile": "long_context_summary",
            "expects_multiple_choice": False,
            "expects_abstain": False,
            "prefer_supporting_facts": True,
        },
        "quality": {
            "eval_profile": "long_context_multiple_choice",
            "expects_multiple_choice": True,
            "expects_abstain": False,
            "prefer_supporting_facts": False,
        },
    }
    out = {"dataset": dataset}
    out.update(table.get(dataset, {
        "eval_profile": "generic",
        "expects_multiple_choice": False,
        "expects_abstain": False,
        "prefer_supporting_facts": False,
    }))
    return out



def _resolve_pcs_weights_from_config(cfg) -> dict:
    path_metrics = getattr(cfg, 'path_metrics', {}) or {}
    if not isinstance(path_metrics, dict):
        path_metrics = {}
    return {
        'enable_pcs': bool(path_metrics.get('enable_pcs', True)),
        'pcs_bridge_weight': float(path_metrics.get('pcs_bridge_weight', 0.4) or 0.4),
        'pcs_title_weight': float(path_metrics.get('pcs_title_weight', 0.2) or 0.2),
        'pcs_subject_weight': float(path_metrics.get('pcs_subject_weight', 0.2) or 0.2),
        'pcs_answer_weight': float(path_metrics.get('pcs_answer_weight', 0.2) or 0.2),
    }

def _resolve_gold_answers_from_item(item: dict, sample_payload: dict | None = None) -> list[str]:
    payload = sample_payload or {}
    answers = payload.get("answers") or item.get("answers")
    if answers:
        if isinstance(answers, str):
            return [x.strip() for x in answers.split("|") if x.strip()]
        return [str(x).strip() for x in list(answers) if str(x).strip()]

    ans = payload.get("answer", item.get("answer", ""))
    if isinstance(ans, str) and ans.strip():
        return [x.strip() for x in ans.split("|") if x.strip()]
    return []


def _build_case_public_summary(row: dict) -> dict:
    return {
        "dataset": row.get("dataset", ""),
        "sample_id": row.get("sample_id", ""),
        "route": row.get("route", ""),
        "eval_profile": row.get("evaluation_profile", row.get("eval_profile", "")),
        "answer_policy": row.get("answer_policy", ""),
        "head_name": row.get("head_name", ""),
        "qtype_family": row.get("qtype_family", ""),
        "gate_reason": row.get("gate_reason", ""),
        "pred_answer": row.get("pred_answer", ""),
        "final_answer_source": row.get("final_answer_source", ""),
        "generation_hit": bool(row.get("generation_hit", False)),
        "evidence_focus": row.get("evidence_focus", {}) or {},
        "evidence_sufficiency_score": float(row.get("evidence_sufficiency_score", 0.0) or 0.0),
        "verification_summary": row.get("verification_summary", {}) or {},
        "rationale_statements": row.get("rationale_statements", []) or [],
        "retry_used": bool(row.get("retry_used", False)),
        "retry_reason": str(row.get("retry_reason", "") or ""),
        "statement_entries_source_repair_promoted_final_support_count": int(row.get("statement_entries_source_repair_promoted_final_support_count", 0) or 0),
        "statement_input_routeb_augmented_count": int(row.get("statement_input_routeb_augmented_count", 0) or 0),
        "statement_input_fused_augmented_count": int(row.get("statement_input_fused_augmented_count", 0) or 0),
        "statement_input_created_bridge_units_count": int(row.get("statement_input_created_bridge_units_count", 0) or 0),
        "statement_input_created_direct_units_count": int(row.get("statement_input_created_direct_units_count", 0) or 0),
        "statement_bridge_real_injection_used": bool(row.get("statement_bridge_real_injection_used", False)),
        "statement_bridge_real_injection_candidate": str(row.get("statement_bridge_real_injection_candidate", "") or ""),
        "statement_bridge_real_injection_reason": str(row.get("statement_bridge_real_injection_reason", "") or ""),
        "stepd_primary_domain_active": bool(row.get("stepd_primary_domain_active", False)),
        "stepd_primary_domain_answer_type": str(row.get("stepd_primary_domain_answer_type", "") or ""),
        "stepd_domain_boundary_reason": str(row.get("stepd_domain_boundary_reason", "") or ""),
        "stepd_generic_isolation_applied": bool(row.get("stepd_generic_isolation_applied", False)),
        "stepd_generic_statement_entered_count": int(row.get("stepd_generic_statement_entered_count", 0) or 0),
        "stepd_generic_statement_blocked_count": int(row.get("stepd_generic_statement_blocked_count", 0) or 0),
        "stepd_bridge_near_top_not_materialized_count": int(row.get("stepd_bridge_near_top_not_materialized_count", 0) or 0),
        "stepd_final_support_win_count": int(row.get("stepd_final_support_win_count", 0) or 0),
        "stepe_subgraph_enabled": bool(row.get("stepe_subgraph_enabled", False)),
        "stepe_subgraph_best_candidate": str(row.get("stepe_subgraph_best_candidate", "") or ""),
        "stepe_subgraph_best_score": float(row.get("stepe_subgraph_best_score", 0.0) or 0.0),
        "stepe_subgraph_best_structure_coverage": float(row.get("stepe_subgraph_best_structure_coverage", 0.0) or 0.0),
        "stepe_subgraph_best_statement_count": int(row.get("stepe_subgraph_best_statement_count", 0) or 0),
        "stepe_subgraph_ranked": row.get("stepe_subgraph_ranked", []) or [],
        "stepe_subgraph_used": bool(row.get("stepe_subgraph_used", False)),
        "stepe_subgraph_reason": str(row.get("stepe_subgraph_reason", "") or ""),
        "stepe_stage2_baseline_candidate": str(row.get("stepe_stage2_baseline_candidate", "") or ""),
        "stepe_stage2_statement_candidate": str(row.get("stepe_stage2_statement_candidate", "") or ""),
        "stepe_stage2_subgraph_candidate": str(row.get("stepe_stage2_subgraph_candidate", "") or ""),
        "stepe_stage2_takeover_pass": bool(row.get("stepe_stage2_takeover_pass", False)),
        "stepe_stage2_takeover_reason": str(row.get("stepe_stage2_takeover_reason", "") or ""),
        "stepe_stage2_final_source": str(row.get("stepe_stage2_final_source", "") or ""),
        "stepe_best_ceg_enabled": bool(row.get("stepe_best_ceg_enabled", False)),
        "stepe_best_ceg_best_candidate": str(row.get("stepe_best_ceg_candidate", "") or ""),
        "stepe_best_ceg_best_score": float(row.get("stepe_best_ceg_score", 0.0) or 0.0),
        "stepe_best_ceg_best_group_coverage": float(row.get("stepe_best_ceg_group_coverage", 0.0) or 0.0),
        "stepe_best_ceg_best_structure_score": float(row.get("stepe_best_ceg_structure_score", 0.0) or 0.0),
        "stepe_best_ceg_best_statement_count": int(row.get("stepe_best_ceg_statement_count", 0) or 0),
        "stepe_best_ceg_ranked": row.get("stepe_best_ceg_ranked", []) or [],
        "stepe_best_ceg_used": bool(row.get("stepe_best_ceg_used", False)),
        "stepe_best_ceg_reason": str(row.get("stepe_best_ceg_reason", "") or ""),
        "stepe_apply_hard_entry_checked": bool(row.get("stepe_apply_hard_entry_checked", False)),
        "stepe_apply_hard_candidate_pool_count": int(row.get("stepe_apply_hard_candidate_pool_count", 0) or 0),
        "stepe_apply_hard_supported_candidate_count": int(row.get("stepe_apply_hard_supported_candidate_count", 0) or 0),
        "stepe_apply_hard_more_specific_candidate_count": int(row.get("stepe_apply_hard_more_specific_candidate_count", 0) or 0),
        "stepe_apply_hard_eligible_candidate_count": int(row.get("stepe_apply_hard_eligible_candidate_count", 0) or 0),
        "stepe_apply_hard_compute_hit": bool(row.get("stepe_apply_hard_compute_hit", False)),
        "stepe_apply_hard_skip_reason": str(row.get("stepe_apply_hard_skip_reason", "") or ""),
        "stepe_apply_hard_best_candidate_eligible": bool(row.get("stepe_apply_hard_best_candidate_eligible", False)),
        "stepe_apply_hard_best_candidate_reason": str(row.get("stepe_apply_hard_best_candidate_reason", "") or ""),
        "dhhs_dynamic_selectivity": row.get("dhhs_dynamic_selectivity", {}) or {},
        "dhhs_dynamic_status": row.get("dhhs_dynamic_status", {}) or {},
    }




def _mcq_label_list(items) -> list[str]:
    out: list[str] = []
    if not items:
        return out
    seq = items if isinstance(items, (list, tuple)) else [items]
    for item in seq:
        if isinstance(item, dict):
            label = str(item.get("label", "") or item.get("option", "") or "").strip().upper()
        else:
            label = str(item or "").strip().upper()
        if label and label not in out:
            out.append(label)
    return out


def _mcq_debug_correct_flag(mcq_debug: dict | None, correct_option: str) -> bool:
    debug = mcq_debug or {}
    correct = str(correct_option or "").strip().upper()
    if not correct:
        return False
    selected = str(
        debug.get("selected_option", "")
        or debug.get("selected", "")
        or debug.get("predicted_option", "")
        or ""
    ).strip().upper()
    return bool(selected) and selected == correct

def _coerce_case_public_fields(result: dict, *, dataset_name: str, sample_payload: dict, item: dict, eval_config: dict) -> dict:
    answering_summary = result.get("answering_summary", {}) or {}
    routeb_summary = result.get("routeb_summary", {}) or {}
    metrics = result.get("metrics", {}) or {}
    answering_head_name = str(answering_summary.get("head_name", "") or "")
    qtype_family = str(answering_summary.get("qtype_family", "") or "")
    gate_reason = str(answering_summary.get("gate_reason", "") or "")
    evidence_sufficiency_score = float(answering_summary.get("evidence_sufficiency_score", 0.0) or 0.0)
    verification_summary = answering_summary.get("verification_summary", {}) or {}
    rationale_statements = answering_summary.get("rationale_statements", []) or []
    retry_used = bool(answering_summary.get("retry_used", False))
    retry_reason = str(answering_summary.get("retry_reason", "") or "")
    statement_entries_source_repair_promoted_final_support_count = int(answering_summary.get("statement_entries_source_repair_promoted_final_support_count", 0) or 0)
    statement_input_routeb_augmented_count = int(answering_summary.get("statement_input_routeb_augmented_count", 0) or 0)
    statement_input_fused_augmented_count = int(answering_summary.get("statement_input_fused_augmented_count", 0) or 0)
    statement_input_created_bridge_units_count = int(answering_summary.get("statement_input_created_bridge_units_count", 0) or 0)
    statement_input_created_direct_units_count = int(answering_summary.get("statement_input_created_direct_units_count", 0) or 0)
    statement_bridge_real_injection_used = bool(answering_summary.get("statement_bridge_real_injection_used", False))
    statement_bridge_real_injection_candidate = str(answering_summary.get("statement_bridge_real_injection_candidate", "") or "")
    statement_bridge_real_injection_reason = str(answering_summary.get("statement_bridge_real_injection_reason", "") or "")
    stepd_primary_domain_active = bool(answering_summary.get("stepd_primary_domain_active", False))
    stepd_primary_domain_answer_type = str(answering_summary.get("stepd_primary_domain_answer_type", "") or "")
    stepd_domain_boundary_reason = str(answering_summary.get("stepd_domain_boundary_reason", "") or "")
    stepd_generic_isolation_applied = bool(answering_summary.get("stepd_generic_isolation_applied", False))
    stepd_generic_statement_entered_count = int(answering_summary.get("stepd_generic_statement_entered_count", 0) or 0)
    stepd_generic_statement_blocked_count = int(answering_summary.get("stepd_generic_statement_blocked_count", 0) or 0)
    stepd_bridge_near_top_not_materialized_count = int(answering_summary.get("stepd_bridge_near_top_not_materialized_count", 0) or 0)
    stepd_final_support_win_count = int(answering_summary.get("stepd_final_support_win_count", 0) or 0)
    stepe_subgraph_enabled = bool(answering_summary.get("stepe_subgraph_enabled", False))
    stepe_subgraph_best_candidate = str(answering_summary.get("stepe_subgraph_best_candidate", "") or "")
    stepe_subgraph_best_score = float(answering_summary.get("stepe_subgraph_best_score", 0.0) or 0.0)
    stepe_subgraph_best_structure_coverage = float(answering_summary.get("stepe_subgraph_best_structure_coverage", 0.0) or 0.0)
    stepe_subgraph_best_statement_count = int(answering_summary.get("stepe_subgraph_best_statement_count", 0) or 0)
    stepe_subgraph_ranked = answering_summary.get("stepe_subgraph_ranked", []) or []
    stepe_subgraph_used = bool(answering_summary.get("stepe_subgraph_used", False))
    stepe_subgraph_reason = str(answering_summary.get("stepe_subgraph_reason", "") or "")
    stepe_stage2_baseline_candidate = str(answering_summary.get("stepe_stage2_baseline_candidate", "") or "")
    stepe_stage2_statement_candidate = str(answering_summary.get("stepe_stage2_statement_candidate", "") or "")
    stepe_stage2_subgraph_candidate = str(answering_summary.get("stepe_stage2_subgraph_candidate", "") or "")
    stepe_stage2_takeover_pass = bool(answering_summary.get("stepe_stage2_takeover_pass", False))
    stepe_stage2_takeover_reason = str(answering_summary.get("stepe_stage2_takeover_reason", "") or "")
    stepe_stage2_final_source = str(answering_summary.get("stepe_stage2_final_source", "") or "")
    stepe_best_ceg_enabled = bool(answering_summary.get("stepe_best_ceg_enabled", False))
    stepe_best_ceg_best_candidate = str(answering_summary.get("stepe_best_ceg_candidate", "") or "")
    stepe_best_ceg_best_score = float(answering_summary.get("stepe_best_ceg_score", 0.0) or 0.0)
    stepe_best_ceg_best_group_coverage = float(answering_summary.get("stepe_best_ceg_group_coverage", 0.0) or 0.0)
    stepe_best_ceg_best_structure_score = float(answering_summary.get("stepe_best_ceg_structure_score", 0.0) or 0.0)
    stepe_best_ceg_best_statement_count = int(answering_summary.get("stepe_best_ceg_statement_count", 0) or 0)
    stepe_best_ceg_ranked = answering_summary.get("stepe_best_ceg_ranked", []) or []
    stepe_best_ceg_used = bool(answering_summary.get("stepe_best_ceg_used", False))
    stepe_best_ceg_reason = str(answering_summary.get("stepe_best_ceg_reason", "") or "")
    stepe_apply_hard_entry_checked = bool(answering_summary.get("stepe_apply_hard_entry_checked", False))
    stepe_apply_hard_candidate_pool_count = int(answering_summary.get("stepe_apply_hard_candidate_pool_count", 0) or 0)
    stepe_apply_hard_supported_candidate_count = int(answering_summary.get("stepe_apply_hard_supported_candidate_count", 0) or 0)
    stepe_apply_hard_more_specific_candidate_count = int(answering_summary.get("stepe_apply_hard_more_specific_candidate_count", 0) or 0)
    stepe_apply_hard_eligible_candidate_count = int(answering_summary.get("stepe_apply_hard_eligible_candidate_count", 0) or 0)
    stepe_apply_hard_compute_hit = bool(answering_summary.get("stepe_apply_hard_compute_hit", False))
    stepe_apply_hard_skip_reason = str(answering_summary.get("stepe_apply_hard_skip_reason", "") or "")
    stepe_apply_hard_best_candidate_eligible = bool(answering_summary.get("stepe_apply_hard_best_candidate_eligible", False))
    stepe_apply_hard_best_candidate_reason = str(answering_summary.get("stepe_apply_hard_best_candidate_reason", "") or "")
    final_answer_source = str(
        answering_summary.get("final_answer_source", "")
        or (result.get("public_summary", {}) or {}).get("final_answer_source", "")
        or ""
    )
    public_summary_payload = result.get("public_summary", {}) or {}
    chain_terminal = (public_summary_payload or {}).get("chain_terminal", {}) or {}
    dhhs_dynamic_status = (public_summary_payload or {}).get("dhhs_dynamic_status", {}) or {}
    dhhs_dynamic_selectivity = (
        result.get("dhhs_dynamic_selectivity", {})
        or (routeb_summary or {}).get("dhhs_dynamic_selectivity", {})
        or (public_summary_payload or {}).get("dhhs_dynamic_selectivity", {})
        or {}
    )

    eval_profile_payload = result.get("eval_profile", {}) or {}
    evaluation_profile = str(
        result.get("evaluation_profile", "")
        or eval_profile_payload.get("evaluation_profile", "")
        or eval_profile_payload.get("eval_profile", "")
        or eval_config.get("eval_profile", "")
    )

    answer_policy = str(
        result.get("answer_policy", "")
        or answering_summary.get("answer_policy", "")
        or answering_summary.get("method", "")
    )

    route_summary = result.get("route_summary", {}) or {
        "route": result.get("route", ""),
        "used_route_b": str(result.get("route", "")).lower() == "route_b",
        "has_reasoning": bool((routeb_summary.get("reasoning") or {}).get("has_reasoning", False)),
    }

    sample_summary = result.get("sample_summary", {}) or {
        "dataset": sample_payload.get("dataset", dataset_name),
        "sample_id": sample_payload.get("sample_id", "") or item.get("id", item.get("_id", "")),
        "num_answers": len(sample_payload.get("answers", []) or []),
        "num_options": len(sample_payload.get("options", []) or []),
        "num_context_items": len(sample_payload.get("context", []) or []),
        "num_supporting_facts": len(sample_payload.get("supporting_facts", []) or []),
        "num_evidence_items": len(sample_payload.get("evidence", []) or []),
    }

    row = {
        "dataset": str(result.get("dataset", "") or dataset_name),
        "sample_id": str(result.get("sample_id", "") or sample_summary.get("sample_id", "")),
        "route": result.get("route", ""),
        "eval_profile": eval_profile_payload,
        "evaluation_profile": evaluation_profile,
        "answer_policy": answer_policy,
        "route_summary": route_summary,
        "sample_summary": sample_summary,
        "public_summary": result.get("public_summary", {}) or {},
        "evidence_focus": ((result.get("public_summary", {}) or {}).get("evidence_focus", {}) or {}),
        "pred_answer": result.get("pred_answer", ""),
        "final_answer_source": final_answer_source,
        "head_name": answering_head_name,
        "qtype_family": qtype_family,
        "gate_reason": gate_reason,
        "generation_hit": bool(metrics.get("generation_hit", False)),
        "evidence_sufficiency_score": evidence_sufficiency_score,
        "verification_summary": verification_summary,
        "rationale_statements": rationale_statements,
        "retry_used": retry_used,
        "retry_reason": retry_reason,
        "statement_entries_source_repair_promoted_final_support_count": statement_entries_source_repair_promoted_final_support_count,
        "statement_input_routeb_augmented_count": statement_input_routeb_augmented_count,
        "statement_input_fused_augmented_count": statement_input_fused_augmented_count,
        "statement_input_created_bridge_units_count": statement_input_created_bridge_units_count,
        "statement_input_created_direct_units_count": statement_input_created_direct_units_count,
        "statement_bridge_real_injection_used": statement_bridge_real_injection_used,
        "statement_bridge_real_injection_candidate": statement_bridge_real_injection_candidate,
        "statement_bridge_real_injection_reason": statement_bridge_real_injection_reason,
        "stepd_primary_domain_active": stepd_primary_domain_active,
        "stepd_primary_domain_answer_type": stepd_primary_domain_answer_type,
        "stepd_domain_boundary_reason": stepd_domain_boundary_reason,
        "stepd_generic_isolation_applied": stepd_generic_isolation_applied,
        "stepd_generic_statement_entered_count": stepd_generic_statement_entered_count,
        "stepd_generic_statement_blocked_count": stepd_generic_statement_blocked_count,
        "stepd_bridge_near_top_not_materialized_count": stepd_bridge_near_top_not_materialized_count,
        "stepd_final_support_win_count": stepd_final_support_win_count,
        "stepe_subgraph_enabled": stepe_subgraph_enabled,
        "stepe_subgraph_best_candidate": stepe_subgraph_best_candidate,
        "stepe_subgraph_best_score": stepe_subgraph_best_score,
        "stepe_subgraph_best_structure_coverage": stepe_subgraph_best_structure_coverage,
        "stepe_subgraph_best_statement_count": stepe_subgraph_best_statement_count,
        "stepe_subgraph_ranked": stepe_subgraph_ranked,
        "stepe_subgraph_used": stepe_subgraph_used,
        "stepe_subgraph_reason": stepe_subgraph_reason,
        "stepe_stage2_baseline_candidate": stepe_stage2_baseline_candidate,
        "stepe_stage2_statement_candidate": stepe_stage2_statement_candidate,
        "stepe_stage2_subgraph_candidate": stepe_stage2_subgraph_candidate,
        "stepe_stage2_takeover_pass": stepe_stage2_takeover_pass,
        "stepe_stage2_takeover_reason": stepe_stage2_takeover_reason,
        "stepe_stage2_final_source": stepe_stage2_final_source,
        "stepe_best_ceg_enabled": stepe_best_ceg_enabled,
        "stepe_best_ceg_best_candidate": stepe_best_ceg_best_candidate,
        "stepe_best_ceg_best_score": stepe_best_ceg_best_score,
        "stepe_best_ceg_best_group_coverage": stepe_best_ceg_best_group_coverage,
        "stepe_best_ceg_best_structure_score": stepe_best_ceg_best_structure_score,
        "stepe_best_ceg_best_statement_count": stepe_best_ceg_best_statement_count,
        "stepe_best_ceg_ranked": stepe_best_ceg_ranked,
        "stepe_best_ceg_used": stepe_best_ceg_used,
        "stepe_best_ceg_reason": stepe_best_ceg_reason,
        "stepe_apply_hard_entry_checked": stepe_apply_hard_entry_checked,
        "stepe_apply_hard_candidate_pool_count": stepe_apply_hard_candidate_pool_count,
        "stepe_apply_hard_supported_candidate_count": stepe_apply_hard_supported_candidate_count,
        "stepe_apply_hard_more_specific_candidate_count": stepe_apply_hard_more_specific_candidate_count,
        "stepe_apply_hard_eligible_candidate_count": stepe_apply_hard_eligible_candidate_count,
        "stepe_apply_hard_compute_hit": stepe_apply_hard_compute_hit,
        "stepe_apply_hard_skip_reason": stepe_apply_hard_skip_reason,
        "stepe_apply_hard_best_candidate_eligible": stepe_apply_hard_best_candidate_eligible,
        "stepe_apply_hard_best_candidate_reason": stepe_apply_hard_best_candidate_reason,
        "chain_terminal": chain_terminal,
        "dhhs_dynamic_selectivity": dhhs_dynamic_selectivity,
        "dhhs_dynamic_status": dhhs_dynamic_status,
    }
    if not row["public_summary"]:
        row["public_summary"] = _build_case_public_summary(row)
    return row


def build_dataset_summary_view(summary: dict) -> dict:
    details = list(summary.get("details", []) or [])
    route_counts = {}
    answer_policy_counts = {}
    head_name_counts = {}
    gate_reason_counts = {}
    evidence_focus_kind_counts = {}
    statement_bridge_real_injection_used_count = 0
    statement_entries_source_repair_promoted_final_support_count = 0
    statement_input_routeb_augmented_count = 0
    statement_input_fused_augmented_count = 0
    statement_input_created_bridge_units_count = 0
    statement_input_created_direct_units_count = 0
    stepd_primary_domain_case_count = 0
    stepd_generic_isolation_applied_count = 0
    stepd_generic_statement_entered_count = 0
    stepd_generic_statement_blocked_count = 0
    stepd_bridge_near_top_not_materialized_count = 0
    stepd_final_support_win_count = 0
    stepe_subgraph_used_count = 0
    stepe_subgraph_best_score_sum = 0.0
    stepe_best_ceg_used_count = 0
    stepe_best_ceg_best_score_sum = 0.0
    stepe_apply_hard_entry_checked_count = 0
    stepe_apply_hard_compute_hit_count = 0
    stepe_apply_hard_candidate_pool_sum = 0
    stepe_apply_hard_supported_candidate_sum = 0
    stepe_apply_hard_more_specific_candidate_sum = 0
    stepe_apply_hard_eligible_candidate_sum = 0
    dhhs_dynamic_case_count = 0
    dhhs_dynamic_update_max = 0
    dhhs_selectivity_visible_count = 0
    dhhs_selectivity_enabled_count = 0
    dhhs_selectivity_applied_count = 0
    dhhs_selectivity_candidate_density_sum = 0.0
    dhhs_selectivity_dynamic_ratio_sum = 0.0
    dhhs_selectivity_touched_theme_sum = 0.0
    dhhs_selectivity_scv_risk_sum = 0.0
    dhhs_selectivity_recommended_top_k_sum = 0.0
    dhhs_selectivity_applied_top_k_sum = 0.0
    for row in details:
        route = str(row.get("route", "") or "")
        if route:
            route_counts[route] = route_counts.get(route, 0) + 1
        policy = str(row.get("answer_policy", "") or "")
        if policy:
            answer_policy_counts[policy] = answer_policy_counts.get(policy, 0) + 1
        head_name = str(row.get("head_name", "") or "")
        if head_name:
            head_name_counts[head_name] = head_name_counts.get(head_name, 0) + 1
        gate_reason = str(row.get("gate_reason", "") or "")
        if gate_reason:
            gate_reason_counts[gate_reason] = gate_reason_counts.get(gate_reason, 0) + 1
        evidence_focus = row.get("evidence_focus", {}) or ((row.get("public_summary", {}) or {}).get("evidence_focus", {}) or {})
        kind = str((evidence_focus or {}).get("kind", "") or "")
        if kind:
            evidence_focus_kind_counts[kind] = evidence_focus_kind_counts.get(kind, 0) + 1
        statement_bridge_real_injection_used_count += int(bool(row.get("statement_bridge_real_injection_used", False)))
        statement_entries_source_repair_promoted_final_support_count += int(row.get("statement_entries_source_repair_promoted_final_support_count", 0) or 0)
        statement_input_routeb_augmented_count += int(row.get("statement_input_routeb_augmented_count", 0) or 0)
        statement_input_fused_augmented_count += int(row.get("statement_input_fused_augmented_count", 0) or 0)
        statement_input_created_bridge_units_count += int(row.get("statement_input_created_bridge_units_count", 0) or 0)
        statement_input_created_direct_units_count += int(row.get("statement_input_created_direct_units_count", 0) or 0)
        stepd_primary_domain_case_count += int(bool(row.get("stepd_primary_domain_active", False)))
        stepd_generic_isolation_applied_count += int(bool(row.get("stepd_generic_isolation_applied", False)))
        stepd_generic_statement_entered_count += int(row.get("stepd_generic_statement_entered_count", 0) or 0)
        stepd_generic_statement_blocked_count += int(row.get("stepd_generic_statement_blocked_count", 0) or 0)
        stepd_bridge_near_top_not_materialized_count += int(row.get("stepd_bridge_near_top_not_materialized_count", 0) or 0)
        stepd_final_support_win_count += int(row.get("stepd_final_support_win_count", 0) or 0)
        stepe_subgraph_used_count += int(bool(row.get("stepe_subgraph_used", False)))
        stepe_subgraph_best_score_sum += float(row.get("stepe_subgraph_best_score", 0.0) or 0.0)
        stepe_best_ceg_used_count += int(bool(row.get("stepe_best_ceg_used", False)))
        stepe_best_ceg_best_score_sum += float(row.get("stepe_best_ceg_best_score", 0.0) or 0.0)
        stepe_apply_hard_entry_checked_count += int(bool(row.get("stepe_apply_hard_entry_checked", False)))
        stepe_apply_hard_compute_hit_count += int(bool(row.get("stepe_apply_hard_compute_hit", False)))
        stepe_apply_hard_candidate_pool_sum += int(row.get("stepe_apply_hard_candidate_pool_count", 0) or 0)
        stepe_apply_hard_supported_candidate_sum += int(row.get("stepe_apply_hard_supported_candidate_count", 0) or 0)
        stepe_apply_hard_more_specific_candidate_sum += int(row.get("stepe_apply_hard_more_specific_candidate_count", 0) or 0)
        stepe_apply_hard_eligible_candidate_sum += int(row.get("stepe_apply_hard_eligible_candidate_count", 0) or 0)
        dhhs_status = row.get("dhhs_dynamic_status", {}) or {}
        dhhs_updates = int(dhhs_status.get("num_updates", (dhhs_status.get("index_stats", {}) or {}).get("num_updates", 0)) or 0)
        if dhhs_updates > 0:
            dhhs_dynamic_case_count += 1
            dhhs_dynamic_update_max = max(dhhs_dynamic_update_max, dhhs_updates)

        dhhs_sel = row.get("dhhs_dynamic_selectivity", {}) or ((row.get("public_summary", {}) or {}).get("dhhs_dynamic_selectivity", {}) or {})
        if isinstance(dhhs_sel, dict) and dhhs_sel:
            dhhs_selectivity_visible_count += 1
            dhhs_selectivity_enabled_count += int(bool(dhhs_sel.get("enabled", False)))
            dhhs_selectivity_applied_count += int(bool(dhhs_sel.get("applied", False)))
            dhhs_selectivity_candidate_density_sum += float(dhhs_sel.get("candidate_density", 0.0) or 0.0)
            dhhs_selectivity_dynamic_ratio_sum += float(dhhs_sel.get("dynamic_ratio", 0.0) or 0.0)
            dhhs_selectivity_touched_theme_sum += float(dhhs_sel.get("touched_theme_count", 0) or 0)
            dhhs_selectivity_scv_risk_sum += float(dhhs_sel.get("scv_risk", 0.0) or 0.0)
            dhhs_selectivity_recommended_top_k_sum += float(dhhs_sel.get("recommended_top_k", 0) or 0)
            dhhs_selectivity_applied_top_k_sum += float(dhhs_sel.get("applied_top_k", 0) or 0)
    return {
        "dataset": summary.get("dataset", ""),
        "eval_profile": summary.get("eval_profile", {}).get("eval_profile", summary.get("eval_profile", "")),
        "num_cases": int(summary.get("num_cases", 0) or 0),
        "num_scored_cases": int(summary.get("num_scored_cases", 0) or 0),
        "num_error_cases": int(summary.get("num_error_cases", 0) or 0),
        "retrieval_hit_at_5": float(summary.get("retrieval_hit_at_5", 0.0) or 0.0),
        "retrieval_hit_at_10": float(summary.get("retrieval_hit_at_10", 0.0) or 0.0),
        "retrieval_hit_at_5_strict": float(summary.get("retrieval_hit_at_5_strict", 0.0) or 0.0),
        "retrieval_hit_at_10_strict": float(summary.get("retrieval_hit_at_10_strict", 0.0) or 0.0),
        "retrieval_hit_at_5_task_aware": float(summary.get("retrieval_hit_at_5_task_aware", 0.0) or 0.0),
        "retrieval_hit_at_10_task_aware": float(summary.get("retrieval_hit_at_10_task_aware", 0.0) or 0.0),
        "generation_hit": float(summary.get("generation_hit", 0.0) or 0.0),
        "path_triple_recall": (float(summary.get("path_triple_recall", 0.0) or 0.0) if summary.get("path_triple_recall", None) is not None else None),
        "answer_entity_recall": (float(summary.get("answer_entity_recall", 0.0) or 0.0) if summary.get("answer_entity_recall", None) is not None else None),
        "path_metric_case_count": int(summary.get("path_metric_case_count", 0) or 0),
        "path_completeness_score": (float(summary.get("path_completeness_score", 0.0) or 0.0) if summary.get("path_completeness_score", None) is not None else None),
        "retrieval_miss_reasons": dict(summary.get("retrieval_miss_reasons", {}) or {}),
        "route_counts": route_counts,
        "answer_policy_counts": answer_policy_counts,
        "head_name_counts": head_name_counts,
        "gate_reason_counts": gate_reason_counts,
        "evidence_focus_kind_counts": evidence_focus_kind_counts,
        "statement_bridge_real_injection_used_count": statement_bridge_real_injection_used_count,
        "statement_entries_source_repair_promoted_final_support_count": statement_entries_source_repair_promoted_final_support_count,
        "statement_input_routeb_augmented_count": statement_input_routeb_augmented_count,
        "statement_input_fused_augmented_count": statement_input_fused_augmented_count,
        "statement_input_created_bridge_units_count": statement_input_created_bridge_units_count,
        "statement_input_created_direct_units_count": statement_input_created_direct_units_count,
        "stepd_primary_domain_case_count": stepd_primary_domain_case_count,
        "stepd_generic_isolation_applied_count": stepd_generic_isolation_applied_count,
        "stepd_generic_statement_entered_count": stepd_generic_statement_entered_count,
        "stepd_generic_statement_blocked_count": stepd_generic_statement_blocked_count,
        "stepd_bridge_near_top_not_materialized_count": stepd_bridge_near_top_not_materialized_count,
        "stepd_final_support_win_count": stepd_final_support_win_count,
        "stepe_subgraph_used_count": stepe_subgraph_used_count,
        "stepe_subgraph_best_score_avg": (stepe_subgraph_best_score_sum / max(1, len(details))),
        "stepe_best_ceg_used_count": stepe_best_ceg_used_count,
        "stepe_best_ceg_best_score_avg": (stepe_best_ceg_best_score_sum / max(1, len(details))),
        "stepe_apply_hard_entry_checked_count": stepe_apply_hard_entry_checked_count,
        "stepe_apply_hard_compute_hit_count": stepe_apply_hard_compute_hit_count,
        "stepe_apply_hard_candidate_pool_avg": (stepe_apply_hard_candidate_pool_sum / max(1, len(details))),
        "stepe_apply_hard_supported_candidate_avg": (stepe_apply_hard_supported_candidate_sum / max(1, len(details))),
        "stepe_apply_hard_more_specific_candidate_avg": (stepe_apply_hard_more_specific_candidate_sum / max(1, len(details))),
        "stepe_apply_hard_eligible_candidate_avg": (stepe_apply_hard_eligible_candidate_sum / max(1, len(details))),
        "dhhs_selectivity_visible_count": dhhs_selectivity_visible_count,
        "dhhs_selectivity_enabled_count": dhhs_selectivity_enabled_count,
        "dhhs_selectivity_applied_count": dhhs_selectivity_applied_count,
        "dhhs_selectivity_visible_rate": (dhhs_selectivity_visible_count / max(1, len(details))),
        "dhhs_selectivity_applied_rate": (dhhs_selectivity_applied_count / max(1, len(details))),
        "dhhs_selectivity_candidate_density_avg": (dhhs_selectivity_candidate_density_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_selectivity_dynamic_ratio_avg": (dhhs_selectivity_dynamic_ratio_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_selectivity_touched_theme_avg": (dhhs_selectivity_touched_theme_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_selectivity_scv_risk_avg": (dhhs_selectivity_scv_risk_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_selectivity_recommended_top_k_avg": (dhhs_selectivity_recommended_top_k_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_selectivity_applied_top_k_avg": (dhhs_selectivity_applied_top_k_sum / max(1, dhhs_selectivity_visible_count)),
        "dhhs_dynamic_case_count": dhhs_dynamic_case_count,
        "dhhs_dynamic_update_max": dhhs_dynamic_update_max,
    }



# 定义检查并创建实验所需目录的函数
def check_dirs(opt):
    # 为每个查询结果创建一个单独的目录
    result_dir = os.path.join(opt.working_dir, opt.exp_name, "Results")
    # 为当前使用的配置文件创建一个单独的目录
    config_dir = os.path.join(opt.working_dir, opt.exp_name, "Configs")
    # 为整个实验的指标创建一个单独的目录
    metric_dir = os.path.join(opt.working_dir, opt.exp_name, "Metrics")
    # 创建结果目录，如果目录已存在则不会报错
    os.makedirs(result_dir, exist_ok=True)
    # 创建配置目录，如果目录已存在则不会报错
    os.makedirs(config_dir, exist_ok=True)
    # 创建指标目录，如果目录已存在则不会报错
    os.makedirs(metric_dir, exist_ok=True)
    # 提取命令行参数中指定的配置文件名
    opt_name = args.opt[args.opt.rindex("/") + 1 :]
    # 提取基础配置文件的路径
    basic_name = os.path.join(args.opt.split("/")[0], "Config2.yaml")
    # 将命令行指定的配置文件复制到配置目录中
    copyfile(args.opt, os.path.join(config_dir, opt_name))
    # 将基础配置文件复制到配置目录中
    copyfile(basic_name, os.path.join(config_dir, "Config2.yaml"))
    # 返回结果目录的路径
    return result_dir

async def query_one(digimon: GraphRAG, question: str):
    return await digimon.query(question)

async def wrapper_query_async(query_dataset, digimon, result_dir, indices):
    """
    在指定 indices 上执行 query，并保存 results.json。

    D-PROFILE-2.static-main:
      - 为每条静态查询记录 query_latency_sec；
      - 额外导出 query_latency.json，供系统开销表读取 avg_query_latency_sec。
    """
    all_res = []
    query_latencies = []

    for i in indices:
        item = query_dataset[i]
        q = item["question"]

        t0 = time.perf_counter()
        out = await query_one(digimon, q)
        dt = time.perf_counter() - t0
        query_latencies.append(float(dt))

        item = dict(item)
        item["output"] = out
        item["query_latency_sec"] = round(float(dt), 6)
        all_res.append(item)

    all_res_df = pd.DataFrame(all_res)
    save_path = os.path.join(result_dir, "results.json")
    all_res_df.to_json(save_path, orient="records", force_ascii=False)

    latency_payload = {
        "num_queries": len(query_latencies),
        "avg_query_latency_sec": round(sum(query_latencies) / max(1, len(query_latencies)), 6),
        "query_latency_sec_list": [round(float(x), 6) for x in query_latencies],
    }
    latency_path = os.path.join(result_dir, "query_latency.json")
    with open(latency_path, "w", encoding="utf-8") as f:
        json.dump(latency_payload, f, indent=2, ensure_ascii=False)

    return save_path

async def wrapper_evaluation(result_path, opt, result_dir):
    evaluator = Evaluator(result_path, opt.dataset_name)
    res_dict = await evaluator.evaluate()
    save_path = os.path.join(result_dir, "metrics.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(res_dict, f, indent=4, ensure_ascii=False)
    return save_path


async def static_insert_with_profile(digimon: GraphRAG, docs: list[str]) -> float:
    """
    D-PROFILE-2.static-main:
    Profile the original static HHS-RAG corpus construction path in main.py.

    This does not use DynamicBenchmarkRunner and does not create dynamic updates.
    It only wraps digimon.insert(docs), while GraphRAG internally records
    hypergraph_build_time_sec / hhgcl_train_time_sec / hypergraph size.
    """
    profiler = getattr(digimon, "system_overhead_profiler", None)
    if profiler is None:
        getter = getattr(digimon, "_get_system_overhead_profiler", None)
        if callable(getter):
            try:
                profiler = getter()
            except Exception:
                profiler = None

    token = profiler.begin("static_build") if profiler is not None else None
    t0 = time.perf_counter()
    try:
        await digimon.insert(docs)
    finally:
        dt = time.perf_counter() - t0
        if profiler is not None:
            try:
                profiler.end(
                    token,
                    timing_key="total_static_build_time_sec",
                    memory_prefix="static_build",
                )
                digimon.hhs_system_overhead_profile = profiler.to_dict()
            except Exception as e:
                print(f"[D-PROFILE-2.static] profiler finalization failed: {e}")

    return float(dt)


def _profile_pick(profile: dict, key: str, default=0):
    """Pick a field from top-level / timing / memory / size dicts."""
    profile = profile or {}
    if key in profile:
        return profile.get(key, default)
    for group_name in ("timing", "memory", "size", "notes"):
        group = profile.get(group_name, {}) or {}
        if isinstance(group, dict) and key in group:
            return group.get(key, default)
    return default


def _pretty_dataset_name(dataset_name: str) -> str:
    key = normalize_dataset_name(dataset_name)
    pretty = {
        "popqa": "PopQA",
        "hotpotqa": "HotpotQA",
        "musique": "MuSiQue",
        "multihop_rag": "2Wiki",
        "multihop_rag_summary": "2Wiki",
        "2wiki": "2Wiki",
        "2wikimultihopqa": "2Wiki",
        "quality": "QuALITY",
    }
    return pretty.get(key, str(dataset_name or key or "unknown"))


def export_static_system_overhead_row(
    *,
    dataset_name: str,
    digimon: GraphRAG,
    result_dir: str,
    avg_query_latency_sec: float,
    static_build_time_sec: float = 0.0,
) -> str:
    """
    D-PROFILE-2.static-main:
    Export one paper-facing static HHS-RAG efficiency row.

    Output file:
      Results/system_overhead_<dataset>.json

    Fields correspond to the paper table:
      Dataset / Chunks / Hypergraph Size / NNZ / Construction / Training / Latency / Memory
    """
    getter = getattr(digimon, "get_system_overhead_profile", None)
    if callable(getter):
        try:
            profile = getter()
        except Exception:
            profile = getattr(digimon, "hhs_system_overhead_profile", {}) or {}
    else:
        profile = getattr(digimon, "hhs_system_overhead_profile", {}) or {}
    profile = dict(profile or {})

    dataset_key = normalize_dataset_name(dataset_name)
    row = {
        "dataset": _pretty_dataset_name(dataset_name),
        "dataset_key": dataset_key,
        "num_chunks": int(_profile_pick(profile, "num_chunks", 0) or 0),
        "hypergraph_size_v_em_eM": str(_profile_pick(profile, "hypergraph_size_v_em_eM", "") or ""),
        "num_incidence_edges": int(_profile_pick(profile, "num_incidence_edges", 0) or 0),
        "hypergraph_build_time_sec": round(float(_profile_pick(profile, "hypergraph_build_time_sec", 0.0) or 0.0), 6),
        "hhgcl_train_time_sec": round(float(_profile_pick(profile, "hhgcl_train_time_sec", 0.0) or 0.0), 6),
        "total_static_build_time_sec": round(float(static_build_time_sec or _profile_pick(profile, "total_static_build_time_sec", 0.0) or 0.0), 6),
        "avg_query_latency_sec": round(float(avg_query_latency_sec or 0.0), 6),
        "rss_memory_delta_mb": round(float(_profile_pick(profile, "rss_memory_delta_mb", _profile_pick(profile, "static_build_rss_delta_mb", 0.0)) or 0.0), 6),
        "cuda_peak_memory_mb": round(float(_profile_pick(profile, "cuda_peak_memory_mb", _profile_pick(profile, "static_build_cuda_peak_memory_mb", 0.0)) or 0.0), 6),
        "system_overhead_profile": profile,
    }

    out_path = os.path.join(result_dir, f"system_overhead_{dataset_key}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, ensure_ascii=False)

    # A one-line LaTeX row for easy copy-paste into tab:system-overhead.
    latex_row = (
        f"{row['dataset']} & {row['num_chunks']} & {row['hypergraph_size_v_em_eM'] or 'N/A'} "
        f"& {row['num_incidence_edges']} & {row['hypergraph_build_time_sec']:.3f} "
        f"& {row['hhgcl_train_time_sec']:.3f} & {row['avg_query_latency_sec']:.3f} "
        f"& {row['rss_memory_delta_mb']:.1f} \\\\"
    )
    latex_path = os.path.join(result_dir, f"system_overhead_{dataset_key}_row.tex")
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex_row + "\n")

    print("\n========== Static System Overhead ==========")
    print(json.dumps(row, indent=2, ensure_ascii=False))
    print("LaTeX row:")
    print(latex_row)
    print("===========================================\n")

    return out_path


def load_avg_query_latency(result_dir: str) -> float:
    latency_path = os.path.join(result_dir, "query_latency.json")
    if not os.path.exists(latency_path):
        return 0.0
    with open(latency_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return float(payload.get("avg_query_latency_sec", 0.0) or 0.0)


def build_evaluator_records_from_debug(debug_result_path: str, eval_result_path: str | None = None) -> str:
    """
    将 wrapper_debug_async 产出的 batch debug summary 转换为 Evaluator 可读取的 records JSON。
    仅抽取 Evaluator 需要的最小字段：question / output / answer，保留部分辅助字段便于追踪。
    """
    with open(debug_result_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    details = payload.get("details", []) if isinstance(payload, dict) else []
    rows = []
    for row in details:
        if not isinstance(row, dict):
            continue
        gold_answers = row.get("gold_answers", []) or []
        if isinstance(gold_answers, str):
            gold_answers = [x.strip() for x in gold_answers.split("|") if x.strip()]
        else:
            gold_answers = [str(x).strip() for x in list(gold_answers) if str(x).strip()]

        pred = row.get("output", None)
        if pred is None or pred == "":
            pred = row.get("pred_answer", "")
        pred = str(pred or "")

        rows.append({
            "question": str(row.get("question", "") or ""),
            "output": pred,
            "answer": gold_answers,
            "answers": gold_answers,
            "pred_answer": str(row.get("pred_answer", "") or ""),
            "route": str(row.get("route", "") or ""),
            "covered_case": bool(row.get("covered_case", False)),
            "covered_reason": str(row.get("covered_reason", "") or ""),
        })

    if eval_result_path is None:
        base, ext = os.path.splitext(debug_result_path)
        eval_result_path = f"{base}.eval_records.json"
    with open(eval_result_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    return eval_result_path

async def wrapper_debug_async(query_dataset, digimon, result_dir, indices, save_name="debug_results.json"):
    """
    批量跑 debug_query_case，并保存详细结果。
    对齐单条 case 的公共输出结构：
      - eval_profile / evaluation_profile
      - answer_policy
      - route_summary
      - public_summary
      - sample_summary
    """
    path_triple_recall_sum = 0.0
    answer_entity_recall_sum = 0.0
    path_metric_case_count = 0
    coveredcase_bridge_prior_case_count = 0
    coveredcase_bridge_soft_match_hit_count = 0
    path_completeness_score_sum=0
    all_debug = []
    hit5 = 0
    hit10 = 0
    hit5_strict = 0
    hit10_strict = 0
    hit5_task = 0
    hit10_task = 0
    gen_hit = 0
    retrieval_miss_reasons = {}
    num_scored_cases = 0
    num_error_cases = 0

    dataset_name = normalize_dataset_name(
        getattr(getattr(digimon, "config", None), "dataset_name", "") or ""
    )
    eval_config = resolve_dataset_eval_config(dataset_name)
    pcs_weights = _resolve_pcs_weights_from_config(getattr(digimon, "config", None))
    querier = getattr(digimon, "_querier", None)
    adapter = getattr(querier, "dataset_adapter", None)

    for i in indices:
        item = query_dataset[i]
        sample_payload = {}
        if adapter is not None:
            try:
                sample_obj = adapter.adapt(dict(item), dataset_name)
                sample_payload = sample_obj.to_dict() if hasattr(sample_obj, "to_dict") else {}
            except Exception:
                sample_payload = {}

        q = str(sample_payload.get("question") or item.get("question") or "").strip()
        gold_answers = _resolve_gold_answers_from_item(dict(item), sample_payload=sample_payload)

        try:
            result = await digimon._querier.debug_query_case(
                query=q,
                gold_answers=gold_answers,
            )
        except Exception as e:
            result = {
                "query": q,
                "route": "",
                "subject": "",
                "qtype": "",
                "pred_answer": "",
                "metrics": {},
                "retrieval_summary": {},
                "routeb_summary": {},
                "answering_summary": {},
                "context": "",
                "error": str(e),
            }

        metrics = result.get("metrics", {}) or {}
        retrieval_summary = result.get("retrieval_summary", {}) or {}
        routeb_summary = result.get("routeb_summary", {}) or {}
        answering_summary = result.get("answering_summary", {}) or {}
        error = str(result.get("error", "") or "")

        common_public = _coerce_case_public_fields(
            result,
            dataset_name=dataset_name,
            sample_payload=sample_payload,
            item=dict(item),
            eval_config=eval_config,
        )

        correct_option_label = str(sample_payload.get("correct_option", "") or item.get("correct_option", "") or "").strip().upper()

        mcq_debug = {
            "selected_option": answering_summary.get("mcq_selected_option", ""),
            "focus": answering_summary.get("mcq_focus_options", []),
            "grounded": answering_summary.get("mcq_grounded_options", []),
            "evidence": answering_summary.get("mcq_option_evidence_summary", []),
        }

        row = {
            "index": int(i),
            **common_public,
            "question": q,
            "subject": result.get("subject", ""),
            "qtype": result.get("qtype", ""),
            "gold_answers": gold_answers,
            "retrieval_hit_at_5": bool(metrics.get("retrieval_hit_at_5", False)),
            "retrieval_hit_at_10": bool(metrics.get("retrieval_hit_at_10", False)),
            "retrieval_hit_at_5_strict": bool(metrics.get("retrieval_hit_at_5_strict", False)),
            "retrieval_hit_at_10_strict": bool(metrics.get("retrieval_hit_at_10_strict", False)),
            "retrieval_hit_at_5_task_aware": bool(metrics.get("retrieval_hit_at_5_task_aware", metrics.get("retrieval_hit_at_5", False))),
            "retrieval_hit_at_10_task_aware": bool(metrics.get("retrieval_hit_at_10_task_aware", metrics.get("retrieval_hit_at_10", False))),
            "retrieval_miss_reason": str(metrics.get("retrieval_miss_reason", "") or ""),
            "path_triple_recall": metrics.get("path_triple_recall", None),
            "answer_entity_recall": metrics.get("answer_entity_recall", None),
            "path_completeness_score": metrics.get("path_completeness_score", None),
            "path_component_hit_count": int(metrics.get("path_component_hit_count", 0) or 0),
            "pcs_bridge_weight": metrics.get("pcs_bridge_weight", pcs_weights.get("pcs_bridge_weight")),
            "pcs_title_weight": metrics.get("pcs_title_weight", pcs_weights.get("pcs_title_weight")),
            "pcs_subject_weight": metrics.get("pcs_subject_weight", pcs_weights.get("pcs_subject_weight")),
            "pcs_answer_weight": metrics.get("pcs_answer_weight", pcs_weights.get("pcs_answer_weight")),
            "path_metric_applicable": bool(metrics.get("path_metric_applicable", False)),
            "gold_path_triple_count": int(metrics.get("gold_path_triple_count", 0) or 0),
            "matched_path_triple_count": int(metrics.get("matched_path_triple_count", 0) or 0),
            "gold_answer_entity_count": int(metrics.get("gold_answer_entity_count", 0) or 0),
            "matched_answer_entity_count": int(metrics.get("matched_answer_entity_count", 0) or 0),
            "top_entities": retrieval_summary.get("top_entities", []),
            "top_global_chunks": retrieval_summary.get("top_global_chunks", []),
            "top_local_chunks": retrieval_summary.get("top_local_chunks", []),
            "top_final_chunks": retrieval_summary.get("top_final_chunks", []),
            "controller_debug": retrieval_summary.get("controller_debug", {}),
            "top_theme_chunks": routeb_summary.get("top_theme_chunks", []),
            "top_micro_chunks": routeb_summary.get("top_micro_chunks", []),
            "top_structure_chunks": routeb_summary.get("top_structure_chunks", []),
            "top_occupation_chunks": answering_summary.get("top_occupation_chunks", []),
            "answering_summary": answering_summary,
            "mcq_correct_option": correct_option_label,
            "mcq_debug": mcq_debug,
            "context": result.get("context", ""),
            "error": error,
        }
        row["mcq_focus_labels"] = _mcq_label_list((row.get("mcq_debug", {}) or {}).get("focus", []))
        row["mcq_grounded_labels"] = _mcq_label_list((row.get("mcq_debug", {}) or {}).get("grounded", []))
        row["mcq_selected_is_correct"] = _mcq_debug_correct_flag(row.get("mcq_debug", {}), row.get("mcq_correct_option", ""))

        all_debug.append(row)

        if error:
            num_error_cases += 1
        else:
            num_scored_cases += 1
            hit5 += int(bool(metrics.get("retrieval_hit_at_5", False)))
            hit10 += int(bool(metrics.get("retrieval_hit_at_10", False)))
            hit5_strict += int(bool(metrics.get("retrieval_hit_at_5_strict", False)))
            hit10_strict += int(bool(metrics.get("retrieval_hit_at_10_strict", False)))
            hit5_task += int(bool(metrics.get("retrieval_hit_at_5_task_aware", metrics.get("retrieval_hit_at_5", False))))
            hit10_task += int(bool(metrics.get("retrieval_hit_at_10_task_aware", metrics.get("retrieval_hit_at_10", False))))
            gen_hit += int(bool(metrics.get("generation_hit", False)))
            ptr = metrics.get("path_triple_recall", None)
            aer = metrics.get("answer_entity_recall", None)
            if ptr is not None and aer is not None:
                path_triple_recall_sum += float(ptr or 0.0)
                answer_entity_recall_sum += float(aer or 0.0)
                path_metric_case_count += 1
            miss_reason = str(metrics.get("retrieval_miss_reason", "") or "")
            if miss_reason:
                retrieval_miss_reasons[miss_reason] = retrieval_miss_reasons.get(miss_reason, 0) + 1

        print(f"[DEBUG] {i} | dataset={row['dataset']} | Q={q}")
        print(f"         route={row['route']} eval={row['evaluation_profile']} policy={row['answer_policy']}")
        print(f"         subject={row['subject']}")
        if row.get("evidence_focus"):
            print(f"         evidence_focus={row['evidence_focus']}")
        if row.get("dhhs_dynamic_status"):
            dhhs_status = row.get("dhhs_dynamic_status", {}) or {}
            print(f"         dhhs_dynamic_status={dhhs_status}")
        if row.get("dhhs_dynamic_selectivity"):
            dhhs_sel = row.get("dhhs_dynamic_selectivity", {}) or {}
            print(
                "         dhhs_dynamic_selectivity="
                f"applied={dhhs_sel.get('applied', False)} "
                f"reason={dhhs_sel.get('reason', '')} "
                f"density={float(dhhs_sel.get('candidate_density', 0.0) or 0.0):.4f} "
                f"dyn_ratio={float(dhhs_sel.get('dynamic_ratio', 0.0) or 0.0):.4f} "
                f"themes={dhhs_sel.get('touched_theme_count', 0)} "
                f"risk={float(dhhs_sel.get('scv_risk', 0.0) or 0.0):.4f} "
                f"top_k={dhhs_sel.get('applied_top_k', 0)}"
            )
        metric_line = (
            f"         retrieval_hit@5={row['retrieval_hit_at_5']} "
            f"retrieval_hit@10={row['retrieval_hit_at_10']} "
            f"strict@5={row['retrieval_hit_at_5_strict']} "
            f"strict@10={row['retrieval_hit_at_10_strict']} "
            f"task@5={row['retrieval_hit_at_5_task_aware']} "
            f"task@10={row['retrieval_hit_at_10_task_aware']} "
            f"generation_hit={row['generation_hit']}"
        )
        if row.get('path_metric_applicable', False):
            ptr = row.get('path_triple_recall', None)
            aer = row.get('answer_entity_recall', None)
            metric_line += (
                f" PTR={('%.4f' % float(ptr)) if ptr is not None else 'NA'}"
                f" AER={('%.4f' % float(aer)) if aer is not None else 'NA'}"
                f" PCS={('%.4f' % float(row.get('path_completeness_score', 0.0))) if row.get('path_completeness_score', None) is not None else 'NA'}"
            )
        print(metric_line)
        if row['retrieval_miss_reason']:
            print(f"         retrieval_miss_reason={row['retrieval_miss_reason']}")
        controller_debug = row.get("controller_debug", {}) or {}
        if controller_debug:
            stepping = controller_debug.get("stepping", {}) or {}
            focused_retry = controller_debug.get("focused_retry", {}) or {}
            if not stepping:
                stepping = {
                    "triggered": controller_debug.get('stepping_stone_triggered', False),
                    "helpful": controller_debug.get('stepping_stone_helpful', False),
                    "merge_count": controller_debug.get('stepping_merge_count', 0),
                    "candidate_count": controller_debug.get('stepping_candidate_count', 0),
                    "trigger_reason": controller_debug.get('stepping_trigger_reason', ''),
                    "skip_reason": controller_debug.get('stepping_skip_reason', ''),
                    "queries": controller_debug.get('stepping_stone_queries', []) or [],
                }
            if not focused_retry:
                focused_retry = {
                    "triggered": controller_debug.get('focused_retry_triggered', False),
                    "helpful": controller_debug.get('focused_retry_helpful', 0),
                    "merge_count": controller_debug.get('focused_retry_merge_count', 0),
                    "trigger_reason": controller_debug.get('focused_retry_trigger_reason', ''),
                    "skip_reason": controller_debug.get('focused_retry_skip_reason', ''),
                    "queries": controller_debug.get('focused_retry_queries', []) or [],
                    "runs": controller_debug.get('focused_retry_runs', []) or [],
                }
            print(
                "         controller_debug="
                f"stepping(triggered={stepping.get('triggered', False)} "
                f"helpful={stepping.get('helpful', False)} "
                f"merge_count={stepping.get('merge_count', 0)} "
                f"candidate_count={stepping.get('candidate_count', 0)}) "
                f"focused_retry(triggered={focused_retry.get('triggered', False)} "
                f"helpful={focused_retry.get('helpful', 0)} "
                f"merge_count={focused_retry.get('merge_count', 0)})"
            )
            stepping_trigger_reason = str(stepping.get("trigger_reason", "") or "")
            stepping_skip_reason = str(stepping.get("skip_reason", "") or "")
            stepping_queries = stepping.get("queries", []) or []
            focused_trigger_reason = str(focused_retry.get("trigger_reason", "") or "")
            focused_skip_reason = str(focused_retry.get("skip_reason", "") or "")
            focused_queries = focused_retry.get("queries", []) or []
            focused_runs = focused_retry.get("runs", []) or []
            if stepping_trigger_reason:
                print(f"         stepping_trigger_reason={stepping_trigger_reason}")
            if stepping_skip_reason:
                print(f"         stepping_skip_reason={stepping_skip_reason}")
            if stepping_queries:
                print(f"         stepping_queries={stepping_queries}")
            if focused_trigger_reason:
                print(f"         focused_retry_trigger_reason={focused_trigger_reason}")
            if focused_skip_reason:
                print(f"         focused_retry_skip_reason={focused_skip_reason}")
            if focused_queries:
                print(f"         focused_retry_queries={focused_queries}")
            if focused_runs:
                print(f"         focused_retry_helpful_runs={focused_runs}")
        if error:
            print(f"         error={error}")
        print(f"         pred_answer={row['pred_answer']}")
        answering_debug = row.get("answering_summary", {}) or {}
        ranked = answering_debug.get("candidate_rerank_ranked", []) or []
        answer_type = str(answering_debug.get("candidate_rerank_answer_type", "") or "")
        relation_focus = answering_debug.get("candidate_rerank_relation_focus_terms", []) or []
        blacklist_hits = answering_debug.get("candidate_rerank_blacklist_hits", []) or []
        verifier_failure_reasons = answering_debug.get("verifier_failure_reasons", []) or []
        relation_consistency = answering_debug.get("relation_consistency", None)
        if answer_type:
            print(f"         answer_type={answer_type}")
        if relation_focus:
            print(f"         relation_focus={relation_focus}")
        if blacklist_hits:
            print(f"         blacklist_hits={blacklist_hits}")
        if verifier_failure_reasons:
            print(f"         verifier_failure_reasons={verifier_failure_reasons}")
        if relation_consistency not in (None, "", []):
            print(f"         relation_consistency={relation_consistency}")
        if ranked:
            try:
                ranked_preview = ranked[:5]
            except Exception:
                ranked_preview = ranked
            print(f"         candidate_rerank_ranked={ranked_preview}")
        bridge_entry_count = int(answering_debug.get("statement_entries_final_count", answering_debug.get("statement_entries_input_count", 0)) or 0)
        bridge_entry_bridge_count = int(answering_debug.get("statement_entries_final_bridge_count", answering_debug.get("statement_entries_bridge_count", 0)) or 0)
        bridge_entry_with_candidates = int(answering_debug.get("statement_entries_final_with_candidate_infos_count", answering_debug.get("statement_entries_with_candidate_infos_count", 0)) or 0)
        bridge_entry_temporal = int(answering_debug.get("statement_entries_final_temporal_candidate_count", answering_debug.get("statement_entries_temporal_candidate_count", 0)) or 0)
        bridge_seen = int(answering_debug.get("statement_bridge_candidate_seen_count", 0) or 0)
        bridge_temporal_seen = int(answering_debug.get("statement_bridge_temporal_candidate_seen_count", 0) or 0)
        bridge_eligible = int(answering_debug.get("statement_bridge_promotion_eligible_count", 0) or 0)
        bridge_repair_used = bool(answering_debug.get("statement_entries_source_repair_used", False))
        bridge_repair_created = int(answering_debug.get("statement_entries_source_repair_created_count", 0) or 0)
        bridge_repair_injected = int(answering_debug.get("statement_entries_source_repair_injected_candidate_count", 0) or 0)
        bridge_attempted = bool(answering_debug.get("statement_bridge_promotion_attempted", False))
        bridge_stage = str(answering_debug.get("statement_bridge_promotion_block_stage", "") or "")
        bridge_reason = str(answering_debug.get("statement_bridge_promotion_block_reason", "") or "")
        bridge_candidate = str(answering_debug.get("statement_bridge_promotion_candidate", "") or "")
        print(
            "         bridge_entry="
            f"entries={bridge_entry_count} bridge_entries={bridge_entry_bridge_count} "
            f"with_candidate_infos={bridge_entry_with_candidates} temporal_candidate_entries={bridge_entry_temporal} "
            f"seen={bridge_seen} temporal_seen={bridge_temporal_seen} eligible={bridge_eligible}"
        )
        print(
            "         bridge_wiring="
            f"repair_used={bridge_repair_used} created={bridge_repair_created} injected={bridge_repair_injected} "
            f"promoted_final_support={int(answering_debug.get('statement_entries_source_repair_promoted_final_support_count', 0) or 0)} "
            f"support_units={int(answering_debug.get('statement_input_support_units_count', 0) or 0)} "
            f"augmented={int(answering_debug.get('statement_input_augmented_support_units_count', 0) or 0)} "
            f"routeb={int(answering_debug.get('statement_input_routeb_support_count', 0) or 0)} "
            f"fused={int(answering_debug.get('statement_input_fused_record_count', 0) or 0)} "
            f"routeb_augmented={int(answering_debug.get('statement_input_routeb_augmented_count', 0) or 0)} "
            f"fused_augmented={int(answering_debug.get('statement_input_fused_augmented_count', 0) or 0)} "
            f"created_bridge_units={int(answering_debug.get('statement_input_created_bridge_units_count', 0) or 0)} "
            f"created_direct_units={int(answering_debug.get('statement_input_created_direct_units_count', 0) or 0)}"
        )
        print(
            "         bridge_promotion="
            f"attempted={bridge_attempted} stage={bridge_stage} reason={bridge_reason} candidate={bridge_candidate} "
            f"taxonomy={str(answering_debug.get('statement_bridge_promotion_failure_taxonomy', '') or '')} "
            f"promoted={int(answering_debug.get('bridge_promoted_candidate_count', 0) or 0)} "
            f"real_injection_used={bool(answering_debug.get('statement_bridge_real_injection_used', False))} "
            f"real_injection_candidate={str(answering_debug.get('statement_bridge_real_injection_candidate', '') or '')} "
            f"real_injection_reason={str(answering_debug.get('statement_bridge_real_injection_reason', '') or '')}"
        )
        statement_preferred_entered = bool(answering_debug.get("statement_preferred_entered", False))
        statement_preferred_used = bool(answering_debug.get("statement_preferred_used", False))
        statement_preferred_candidate = str(answering_debug.get("statement_preferred_candidate", "") or "")
        statement_preferred_reason = str(answering_debug.get("statement_preferred_reason", "") or "")
        statement_preferred_pred_before = str(answering_debug.get("statement_preferred_pred_before", "") or "")
        statement_preferred_pred_after = str(answering_debug.get("statement_preferred_pred_after", "") or "")
        statement_preferred_overwritten = bool(answering_debug.get("statement_preferred_overwritten", False))
        statement_preferred_overwritten_by = str(answering_debug.get("statement_preferred_overwritten_by", "") or "")
        statement_preferred_answer_type = str(answering_debug.get("statement_preferred_answer_type", "") or "")
        statement_preferred_statement_score = float(answering_debug.get("statement_preferred_statement_score", 0.0) or 0.0)
        statement_preferred_specificity_score = float(answering_debug.get("statement_preferred_specificity_score", 0.0) or 0.0)
        statement_unit_type_hist = answering_debug.get("statement_unit_type_hist", {}) or {}
        statement_direct_count = int(answering_debug.get("statement_direct_count", 0) or 0)
        statement_bridge_count = int(answering_debug.get("statement_bridge_count", 0) or 0)
        statement_background_count = int(answering_debug.get("statement_background_count", 0) or 0)
        statement_best_source_unit_id = str(answering_debug.get("statement_best_source_unit_id", "") or "")
        statement_best_has_final_support = bool(answering_debug.get("statement_best_has_final_support", False))
        if any([
            statement_preferred_entered,
            statement_preferred_used,
            statement_preferred_candidate,
            statement_preferred_reason,
            statement_preferred_pred_before,
            statement_preferred_pred_after,
            statement_preferred_overwritten,
            statement_preferred_overwritten_by,
            statement_preferred_answer_type,
            statement_preferred_statement_score,
            statement_preferred_specificity_score,
        ]):
            print(
                "         statement_preferred="
                f"entered={statement_preferred_entered} used={statement_preferred_used} "
                f"candidate={statement_preferred_candidate} reason={statement_preferred_reason} "
                f"pred_before={statement_preferred_pred_before} pred_after={statement_preferred_pred_after} "
                f"overwritten={statement_preferred_overwritten} overwritten_by={statement_preferred_overwritten_by} "
                f"answer_type={statement_preferred_answer_type} "
                f"statement_score={statement_preferred_statement_score:.4f} "
                f"specificity_score={statement_preferred_specificity_score:.4f} "
                f"source_unit_id={statement_best_source_unit_id} has_final_support={statement_best_has_final_support}"
            )
        if statement_unit_type_hist or statement_direct_count or statement_bridge_count or statement_background_count or statement_best_source_unit_id:
            print(
                "         statement_source="
                f"hist={statement_unit_type_hist} direct={statement_direct_count} "
                f"bridge={statement_bridge_count} background={statement_background_count} "
                f"best_source_unit_id={statement_best_source_unit_id} "
                f"best_has_final_support={statement_best_has_final_support}"
            )
        stepe_subgraph_enabled = bool(answering_debug.get("stepe_subgraph_enabled", False))
        stepe_subgraph_best_candidate = str(answering_debug.get("stepe_subgraph_best_candidate", "") or "")
        stepe_subgraph_best_score = float(answering_debug.get("stepe_subgraph_best_score", 0.0) or 0.0)
        stepe_subgraph_best_structure_coverage = float(answering_debug.get("stepe_subgraph_best_structure_coverage", 0.0) or 0.0)
        stepe_subgraph_best_statement_count = int(answering_debug.get("stepe_subgraph_best_statement_count", 0) or 0)
        stepe_subgraph_used = bool(answering_debug.get("stepe_subgraph_used", False))
        stepe_subgraph_reason = str(answering_debug.get("stepe_subgraph_reason", "") or "")
        if stepe_subgraph_enabled or stepe_subgraph_used or stepe_subgraph_best_candidate:
            print(
                "         stepe_subgraph="
                f"used={stepe_subgraph_used} candidate={stepe_subgraph_best_candidate} "
                f"score={stepe_subgraph_best_score:.4f} structure={stepe_subgraph_best_structure_coverage:.4f} "
                f"statement_count={stepe_subgraph_best_statement_count} reason={stepe_subgraph_reason}"
            )
        tracefix_pred_after_candidate_rerank = str(answering_debug.get("tracefix_pred_after_candidate_rerank", "") or "")
        tracefix_pred_after_chain_terminal = str(answering_debug.get("tracefix_pred_after_chain_terminal", "") or "")
        tracefix_pred_before_stepe_sync = str(answering_debug.get("tracefix_pred_before_stepe_sync", "") or "")
        tracefix_pred_after_stepe_sync = str(answering_debug.get("tracefix_pred_after_stepe_sync", "") or "")
        tracefix_pred_before_final_clean = str(answering_debug.get("tracefix_pred_before_final_clean", "") or "")
        tracefix_final_pred = str(answering_debug.get("tracefix_final_pred", "") or "")
        tracefix_final_overwrite_source = str(answering_debug.get("tracefix_final_overwrite_source", "") or "")
        tracefix_final_overwrite_applied = bool(answering_debug.get("tracefix_final_overwrite_applied", False))
        tracefix_stepe_sync_attempted = bool(answering_debug.get("tracefix_stepe_sync_attempted", False))
        tracefix_stepe_sync_applied = bool(answering_debug.get("tracefix_stepe_sync_applied", False))
        tracefix_stepe_sync_block_reason = str(answering_debug.get("tracefix_stepe_sync_block_reason", "") or "")
        tracefix_stepe_sync_candidate = str(answering_debug.get("tracefix_stepe_sync_candidate", "") or "")
        tracefix_stepe_sync_pred_before = str(answering_debug.get("tracefix_stepe_sync_pred_before", "") or "")
        tracefix_stepe_sync_pred_after = str(answering_debug.get("tracefix_stepe_sync_pred_after", "") or "")
        tracefix_chain_terminal_used = bool(answering_debug.get("tracefix_chain_terminal_used", False))
        tracefix_statement_preferred_used = bool(answering_debug.get("tracefix_statement_preferred_used", False))
        if any([
            tracefix_pred_after_candidate_rerank,
            tracefix_pred_after_chain_terminal,
            tracefix_pred_before_stepe_sync,
            tracefix_pred_after_stepe_sync,
            tracefix_pred_before_final_clean,
            tracefix_final_pred,
            tracefix_final_overwrite_source,
            tracefix_final_overwrite_applied,
            tracefix_stepe_sync_attempted,
            tracefix_stepe_sync_applied,
            tracefix_stepe_sync_block_reason,
            tracefix_stepe_sync_candidate,
            tracefix_stepe_sync_pred_before,
            tracefix_stepe_sync_pred_after,
            tracefix_chain_terminal_used,
            tracefix_statement_preferred_used,
        ]):
            print(
                "         tracefix="
                f"rerank={tracefix_pred_after_candidate_rerank} chain={tracefix_pred_after_chain_terminal} "
                f"before_stepe={tracefix_pred_before_stepe_sync} after_stepe={tracefix_pred_after_stepe_sync} "
                f"before_clean={tracefix_pred_before_final_clean} final={tracefix_final_pred} "
                f"overwrite_source={tracefix_final_overwrite_source} overwrite_applied={tracefix_final_overwrite_applied}"
            )
            print(
                "         tracefix_stepe_sync="
                f"attempted={tracefix_stepe_sync_attempted} applied={tracefix_stepe_sync_applied} "
                f"candidate={tracefix_stepe_sync_candidate} pred_before={tracefix_stepe_sync_pred_before} "
                f"pred_after={tracefix_stepe_sync_pred_after} block_reason={tracefix_stepe_sync_block_reason} "
                f"chain_terminal_used={tracefix_chain_terminal_used} statement_preferred_used={tracefix_statement_preferred_used}"
            )
        chain_terminal = row.get("chain_terminal", {}) or {}
        if chain_terminal:
            ct_used = bool(chain_terminal.get("used", False))
            ct_before = str(chain_terminal.get("pred_before", "") or "")
            ct_after = str(chain_terminal.get("pred_after", "") or "")
            ct_best = float(chain_terminal.get("best_score", 0.0) or 0.0)
            ct_pred = float(chain_terminal.get("pred_score", 0.0) or 0.0)
            ct_type = str(chain_terminal.get("selected_unit_type", "") or "")
            ct_gate_pass = bool(chain_terminal.get("gate_pass", False))
            ct_gate_reason = str(chain_terminal.get("gate_reason", "") or "")
            ct_cal_type = str(chain_terminal.get("type", "") or "")
            print(
                "         chain_terminal="
                f"used={ct_used} pred_before={ct_before} pred_after={ct_after} "
                f"best_score={ct_best:.4f} pred_score={ct_pred:.4f} unit_type={ct_type} "
                f"type={ct_cal_type} gate_pass={ct_gate_pass} reason={ct_gate_reason}"
            )
            ct_ranked = chain_terminal.get("ranked_preview", []) or []
            if ct_ranked:
                print(f"         chain_terminal_ranked={ct_ranked}")
        print(
            f"         top_entities(sample)="
            f"{[(x.get('entity', '') or x.get('key', '')) for x in retrieval_summary.get('top_entities', [])[:5]]}"
        )
        print("-" * 80)

    denom = max(num_scored_cases, 1)
    summary = {
        "dataset": dataset_name,
        "eval_profile": eval_config,
        "num_cases": len(all_debug),
        "num_scored_cases": num_scored_cases,
        "num_error_cases": num_error_cases,
        "retrieval_hit_at_5": hit5 / denom,
        "retrieval_hit_at_10": hit10 / denom,
        "retrieval_hit_at_5_strict": hit5_strict / denom,
        "retrieval_hit_at_10_strict": hit10_strict / denom,
        "retrieval_hit_at_5_task_aware": hit5_task / denom,
        "retrieval_hit_at_10_task_aware": hit10_task / denom,
        "generation_hit": gen_hit / denom,
        "path_triple_recall": (path_triple_recall_sum / max(1, path_metric_case_count)) if path_metric_case_count else None,
        "answer_entity_recall": (answer_entity_recall_sum / max(1, path_metric_case_count)) if path_metric_case_count else None,
        "path_completeness_score": (path_completeness_score_sum / max(1, path_metric_case_count)) if path_metric_case_count else None,
        "path_metric_case_count": int(path_metric_case_count),
        "pcs_weights": pcs_weights,
        "retrieval_miss_reasons": retrieval_miss_reasons,
        "details": all_debug,
    }
    summary["public_summary"] = build_dataset_summary_view(summary)

    acceptance_report = {}
    acceptance_check = ""
    if querier is not None:
        try:
            if hasattr(querier, "build_generalization_acceptance_report"):
                acceptance_report = querier.build_generalization_acceptance_report(all_debug) or {}
            if hasattr(querier, "run_generalization_acceptance_check"):
                acceptance_check = str(querier.run_generalization_acceptance_check(all_debug) or "")
        except Exception as e:
            acceptance_report = {"status": "ERROR", "error": str(e)}
            acceptance_check = f"GENERALIZATION-CHECK: ERROR | {e}"

    summary["generalization_acceptance_report"] = acceptance_report
    summary["generalization_acceptance_check"] = acceptance_check

    save_path = os.path.join(result_dir, save_name)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n========== Batch Debug Summary ==========")
    print(f"dataset             = {summary['dataset']}")
    print(f"eval_profile        = {summary['public_summary'].get('eval_profile', '')}")
    print(f"num_cases           = {summary['num_cases']}")
    print(f"num_scored_cases    = {summary['num_scored_cases']}")
    print(f"num_error_cases     = {summary['num_error_cases']}")
    print(f"retrieval_hit@5     = {summary['retrieval_hit_at_5']:.4f}")
    print(f"retrieval_hit@10    = {summary['retrieval_hit_at_10']:.4f}")
    print(f"retrieval_hit@5(str)= {summary['retrieval_hit_at_5_strict']:.4f}")
    print(f"retrieval_hit@10(str)= {summary['retrieval_hit_at_10_strict']:.4f}")
    print(f"retrieval_hit@5(task)= {summary['retrieval_hit_at_5_task_aware']:.4f}")
    print(f"retrieval_hit@10(task)= {summary['retrieval_hit_at_10_task_aware']:.4f}")
    print(f"generation_hit      = {summary['generation_hit']:.4f}")
    if summary.get('path_metric_case_count', 0):
        print(f"path_triple_recall  = {float(summary.get('path_triple_recall', 0.0) or 0.0):.4f}")
        print(f"answer_entity_recall = {float(summary.get('answer_entity_recall', 0.0) or 0.0):.4f}")
        print(f"path_completeness_score = {float(summary.get('path_completeness_score', 0.0) or 0.0):.4f}")
        print(f"path_metric_cases   = {int(summary.get('path_metric_case_count', 0) or 0)}")
    ps = summary.get("public_summary", {}) or {}
    print(f"statement_bridge_real_injection_used_count = {int(ps.get('statement_bridge_real_injection_used_count', 0) or 0)}")
    print(f"statement_entries_source_repair_promoted_final_support_count = {int(ps.get('statement_entries_source_repair_promoted_final_support_count', 0) or 0)}")
    print(f"statement_input_routeb_augmented_count = {int(ps.get('statement_input_routeb_augmented_count', 0) or 0)}")
    print(f"statement_input_fused_augmented_count = {int(ps.get('statement_input_fused_augmented_count', 0) or 0)}")
    print(f"statement_input_created_bridge_units_count = {int(ps.get('statement_input_created_bridge_units_count', 0) or 0)}")
    print(f"statement_input_created_direct_units_count = {int(ps.get('statement_input_created_direct_units_count', 0) or 0)}")
    print(f"stepd_primary_domain_case_count = {int(ps.get('stepd_primary_domain_case_count', 0) or 0)}")
    print(f"stepd_generic_isolation_applied_count = {int(ps.get('stepd_generic_isolation_applied_count', 0) or 0)}")
    print(f"stepd_generic_statement_entered_count = {int(ps.get('stepd_generic_statement_entered_count', 0) or 0)}")
    print(f"stepd_generic_statement_blocked_count = {int(ps.get('stepd_generic_statement_blocked_count', 0) or 0)}")
    print(f"stepd_bridge_near_top_not_materialized_count = {int(ps.get('stepd_bridge_near_top_not_materialized_count', 0) or 0)}")
    print(f"stepd_final_support_win_count = {int(ps.get('stepd_final_support_win_count', 0) or 0)}")
    print(f"stepe_subgraph_used_count = {int(ps.get('stepe_subgraph_used_count', 0) or 0)}")
    print(f"stepe_subgraph_best_score_avg = {float(ps.get('stepe_subgraph_best_score_avg', 0.0) or 0.0):.4f}")
    print(f"dhhs_selectivity_visible_count = {int(ps.get('dhhs_selectivity_visible_count', 0) or 0)}")
    print(f"dhhs_selectivity_applied_count = {int(ps.get('dhhs_selectivity_applied_count', 0) or 0)}")
    print(f"dhhs_selectivity_applied_rate = {float(ps.get('dhhs_selectivity_applied_rate', 0.0) or 0.0):.4f}")
    print(f"dhhs_selectivity_candidate_density_avg = {float(ps.get('dhhs_selectivity_candidate_density_avg', 0.0) or 0.0):.4f}")
    print(f"dhhs_selectivity_dynamic_ratio_avg = {float(ps.get('dhhs_selectivity_dynamic_ratio_avg', 0.0) or 0.0):.4f}")
    print(f"dhhs_selectivity_applied_top_k_avg = {float(ps.get('dhhs_selectivity_applied_top_k_avg', 0.0) or 0.0):.4f}")
    print(f"stepe_best_ceg_used_count = {int(ps.get('stepe_best_ceg_used_count', 0) or 0)}")
    print(f"stepe_best_ceg_best_score_avg = {float(ps.get('stepe_best_ceg_best_score_avg', 0.0) or 0.0):.4f}")
    print(f"stepe_apply_hard_entry_checked_count = {int(ps.get('stepe_apply_hard_entry_checked_count', 0) or 0)}")
    print(f"stepe_apply_hard_compute_hit_count = {int(ps.get('stepe_apply_hard_compute_hit_count', 0) or 0)}")
    print(f"stepe_apply_hard_candidate_pool_avg = {float(ps.get('stepe_apply_hard_candidate_pool_avg', 0.0) or 0.0):.4f}")
    print(f"stepe_apply_hard_supported_candidate_avg = {float(ps.get('stepe_apply_hard_supported_candidate_avg', 0.0) or 0.0):.4f}")
    print(f"stepe_apply_hard_more_specific_candidate_avg = {float(ps.get('stepe_apply_hard_more_specific_candidate_avg', 0.0) or 0.0):.4f}")
    print(f"stepe_apply_hard_eligible_candidate_avg = {float(ps.get('stepe_apply_hard_eligible_candidate_avg', 0.0) or 0.0):.4f}")
    if summary.get("generalization_acceptance_check"):
        print(f"generalization_chk  = {summary['generalization_acceptance_check']}")
    if summary.get("retrieval_miss_reasons"):
        print(f"retrieval_miss_reasons = {summary['retrieval_miss_reasons']}")
    if summary.get("pcs_weights"):
        print(f"pcs_weights         = {summary.get('pcs_weights')}")
    print(f"saved to            = {save_path}")
    print("=========================================\n")

    return summary


def normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_answers_for_debug(item: dict) -> list[str]:
    answers = item.get("answers", None)
    if answers:
        if isinstance(answers, str):
            out = [x.strip() for x in answers.split("|") if x.strip()]
        else:
            out = [str(x).strip() for x in list(answers) if str(x).strip()]
    else:
        ans = item.get("answer", "")
        if isinstance(ans, str) and ans.strip():
            out = [x.strip() for x in ans.split("|") if x.strip()]
        else:
            out = []

    # quality / mcq fallback
    if not out:
        options = item.get("options", None)
        answer_idx = item.get("answer_idx", item.get("gold_label", item.get("correct_option", None)))
        if isinstance(options, (list, tuple)) and options and answer_idx not in (None, ""):
            try:
                idx = int(answer_idx)
                if 0 <= idx < len(options):
                    out = [str(options[idx]).strip()]
            except Exception:
                s = str(answer_idx).strip()
                if len(s) == 1 and s.isalpha():
                    idx = ord(s.upper()) - ord("A")
                    if 0 <= idx < len(options):
                        out = [str(options[idx]).strip()]
    # unique keep order
    seen = set()
    uniq = []
    for x in out:
        xn = normalize_text(x)
        if xn and xn not in seen:
            seen.add(xn)
            uniq.append(x)
    return uniq


def _infer_debug_dataset_type(item: dict) -> str:
    ds = normalize_text(item.get("dataset_type", item.get("dataset", "")))
    if ds:
        return ds
    if item.get("supporting_facts") or normalize_text(item.get("type", "")) in {"bridge", "comparison"}:
        return "hotpotqa"
    if item.get("question_decomposition") or item.get("decomposition") or item.get("sub_questions"):
        return "musique"
    if item.get("options") or item.get("answer_idx") is not None or item.get("gold_label") is not None:
        return "quality"
    if item.get("evidence") or item.get("documents") or item.get("contexts") or item.get("context_list") or item.get("expects_abstain"):
        return "multihop_rag"
    return "popqa"


def _extract_quoted_phrases(text: str) -> list[str]:
    if not text:
        return []
    out = []
    for pat in [r'"([^"]+)"', r"'([^']+)'", r'“([^”]+)”', r'‘([^’]+)’']:
        out.extend([x.strip() for x in re.findall(pat, text) if str(x).strip()])
    return out


def _clean_entity_surface(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"^[,\-\s]+|[,\-\s]+$", "", s)
    s = re.sub(r"^(the|a|an)\s+", "", s, flags=re.I)
    return s.strip()


def _extract_entities_from_comparison(question: str) -> list[str]:
    q = str(question or "").strip().rstrip("?").strip()

    patterns = [
        r"^(?:are|were|do|does|did|is|was)\s+(.+?)\s+and\s+(.+?)\s+(?:both|of the same|in the same|from the same|located in the same|share|have)\b",
        r"^(?:are|were|is|was)\s+(.+?)\s+and\s+(.+?)\b",
        r"^(?:who|which)\s+is\s+(?:older|younger|larger|smaller|taller|earlier|later|better|worse|more famous|more populous|heavier)\s*,\s*(.+?)\s+or\s+(.+)$",
        r"^(?:who|which)\s+was\s+(?:older|younger|larger|smaller|taller|earlier|later|better|worse|more famous|more populous|heavier)\s*,\s*(.+?)\s+or\s+(.+)$",
        r"^between\s+(.+?)\s+and\s+(.+?)\s*,\s*which\b",
    ]
    for pat in patterns:
        m = re.match(pat, q, re.I)
        if m:
            ents = [_clean_entity_surface(m.group(1)), _clean_entity_surface(m.group(2))]
            return [x for x in ents if x]

    # fallback: split on " and " / " or " for title-like spans
    if re.match(r"^(are|were|is|was|do|does|did|who|which)\b", q, re.I):
        if " and " in q:
            parts = re.split(r"\band\b", q, maxsplit=1, flags=re.I)
            if len(parts) == 2:
                left = re.sub(r"^(are|were|is|was|do|does|did)\s+", "", parts[0], flags=re.I).strip(" ,")
                right = re.split(r"\b(?:both|of the same|in the same|from the same|share|have|located)\b", parts[1], maxsplit=1, flags=re.I)[0].strip(" ,")
                ents = [_clean_entity_surface(left), _clean_entity_surface(right)]
                return [x for x in ents if x]
        if " or " in q:
            parts = re.split(r"\bor\b", q, maxsplit=1, flags=re.I)
            if len(parts) == 2:
                left = re.sub(r"^(who|which)\s+is\s+[a-z\-\s,]+,\s*", "", parts[0], flags=re.I).strip(" ,")
                left = re.sub(r"^(who|which)\s+was\s+[a-z\-\s,]+,\s*", "", left, flags=re.I).strip(" ,")
                right = parts[1].strip(" ,")
                ents = [_clean_entity_surface(left), _clean_entity_surface(right)]
                return [x for x in ents if x]
    return []


def extract_subject_from_question(question: str, item: dict | None = None) -> str:
    """
    通用 debug 主体抽取：
    - PopQA 单实体属性题：返回单主体
    - comparison：返回 "A | B"
    - bridge / multi-hop：优先返回可用于 debug 的 anchor（作品名 / 主实体）
    - Quality：优先返回引号标题或首个显著 anchor
    """
    if not question:
        return ""

    question = re.sub(r"\s+", " ", str(question).strip())
    ds = _infer_debug_dataset_type(item or {})

    comp_ents = _extract_entities_from_comparison(question)
    if comp_ents:
        return " | ".join(comp_ents[:2])

    patterns = [
        r"^What is (.+?)'s .+\?$",
        r"^What was (.+?)'s .+\?$",
        r"^Who is (.+?)\?$",
        r"^Who was (.+?)\?$",
        r"^What does (.+?) do\?$",
        r"^Where was (.+?) born\?$",
        r"^What city was (.+?) born in\?$",
        r"^In what city was (.+?) born\?$",
        r"^Who is the father of (.+?)\?$",
        r"^Who was the father of (.+?)\?$",
        r"^Who is the mother of (.+?)\?$",
        r"^Who was the mother of (.+?)\?$",
        r"^Who is the spouse of (.+?)\?$",
        r"^Who was the spouse of (.+?)\?$",
        r"^What genre is (.+?)\?$",
        r"^What type of .+? is (.+?)\?$",
        r"^What kind of .+? is (.+?)\?$",
    ]
    for pat in patterns:
        m = re.match(pat, question, re.I)
        if m:
            return _clean_entity_surface(m.group(1))

    quoted = _extract_quoted_phrases(question)
    if quoted:
        return quoted[0]

    # bridge-style: "The director of X ..." / "the woman who portrayed Y ..."
    bridge_patterns = [
        r"^The director of (.+?) is based in .+$",
        r"^The director of (.+?) .+$",
        r"^What government position was held by the woman who portrayed (.+?) in .+$",
        r"^Who was known by .+ and .+$",
        r"^The arena where (.+?) played .+$",
    ]
    for pat in bridge_patterns:
        m = re.match(pat, question, re.I)
        if m:
            return _clean_entity_surface(m.group(1))

    if ds == "quality":
        return quoted[0] if quoted else question[:80]

    # generic fallback: take the longest title-case multi-word span
    caps = re.findall(r"\b(?:[A-Z][\w'’\-]+(?:\s+[A-Z][\w'’\-]+){0,5})\b", question)
    caps = [c.strip() for c in caps if len(c.strip().split()) >= 2]
    if caps:
        caps = sorted(caps, key=lambda x: (len(x.split()), len(x)), reverse=True)
        return caps[0]

    return ""


def _extract_anchor_entities(question: str, item: dict | None = None) -> list[str]:
    question = str(question or "").strip()
    item = item or {}

    ents = []
    subj = extract_subject_from_question(question, item=item)
    if subj:
        if " | " in subj:
            ents.extend([x.strip() for x in subj.split(" | ") if x.strip()])
        else:
            ents.append(subj)

    ents.extend(_extract_entities_from_comparison(question))
    ents.extend(_extract_quoted_phrases(question))

    # hotpot / musique supporting facts titles are powerful anchors
    sf = item.get("supporting_facts") or []
    if isinstance(sf, list):
        for x in sf[:4]:
            if isinstance(x, dict):
                t = str(x.get("title", "") or "").strip()
                if t:
                    ents.append(t)
            elif isinstance(x, (list, tuple)) and len(x) >= 1:
                t = str(x[0]).strip()
                if t:
                    ents.append(t)

    decomp = item.get("question_decomposition") or item.get("decomposition") or []
    if isinstance(decomp, list):
        for dq in decomp[:2]:
            if isinstance(dq, dict):
                dq = dq.get("question", dq.get("sub_question", ""))
            dq = str(dq or "").strip()
            if dq:
                quoted = _extract_quoted_phrases(dq)
                ents.extend(quoted)

    # title-case spans
    caps = re.findall(r"\b(?:[A-Z][\w'’\-]+(?:\s+[A-Z][\w'’\-]+){0,5})\b", question)
    for c in caps:
        c = c.strip()
        if len(c) >= 3:
            ents.append(c)

    seen = set()
    out = []
    for x in ents:
        xn = normalize_text(_clean_entity_surface(x))
        if xn and xn not in seen:
            seen.add(xn)
            out.append(_clean_entity_surface(x))
    return out[:8]


def _build_corpus_debug_index(corpus) -> dict:
    docs = []
    title_to_docids = {}
    for idx, d in enumerate(corpus):
        title = str(d.get("title", "") or "")
        text = str(d.get("context", "") or d.get("content", "") or "")
        full_text = normalize_text(title + "\n" + text)
        title_n = normalize_text(title)
        docs.append({
            "id": idx,
            "title": title,
            "title_n": title_n,
            "text": text,
            "full_text": full_text,
        })
        if title_n:
            title_to_docids.setdefault(title_n, []).append(idx)
    return {"docs": docs, "title_to_docids": title_to_docids}


def _docs_containing_phrase(corpus_index: dict, phrase: str) -> set:
    phrase_n = normalize_text(phrase)
    if not phrase_n:
        return set()
    out = set()
    for d in corpus_index["docs"]:
        if phrase_n in d["full_text"] or phrase_n == d["title_n"]:
            out.add(d["id"])
    return out


def _coverage_by_titles(corpus_index: dict, titles: list[str]) -> tuple[bool, str]:
    if not titles:
        return False, "missing_titles"
    title_hits = 0
    missing = []
    for t in titles:
        tn = normalize_text(t)
        if not tn:
            continue
        if tn in corpus_index["title_to_docids"] or _docs_containing_phrase(corpus_index, t):
            title_hits += 1
        else:
            missing.append(t)
    need = 1 if len(titles) == 1 else min(2, len(titles))
    ok = title_hits >= need
    reason = f"title_hits={title_hits}/{len(titles)}"
    if missing and not ok:
        reason += f" missing={missing[:2]}"
    return ok, reason


def _lexical_question_coverage(corpus_index: dict, question: str, min_hits: int = 2) -> tuple[bool, str]:
    q = str(question or "")
    anchors = _extract_quoted_phrases(q)
    if not anchors:
        anchors = re.findall(r"\b(?:[A-Z][\w'’\-]+(?:\s+[A-Z][\w'’\-]+){0,3})\b", q)
    anchors = [_clean_entity_surface(x) for x in anchors if len(_clean_entity_surface(x)) >= 3]
    if not anchors:
        toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]+", q) if len(t) >= 5]
        anchors = toks[:4]
    hit = 0
    for a in anchors[:6]:
        if _docs_containing_phrase(corpus_index, a):
            hit += 1
    return hit >= min_hits, f"lexical_hits={hit}/{min(len(anchors), 6)}"


def _title_base(title: str) -> str:
    t = str(title or "").strip()
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)
    return normalize_text(t)


def _collect_doc_ids_for_phrases(corpus_index: dict, phrases, max_phrases: int = 6) -> set:
    out = set()
    if not phrases:
        return out
    seen = set()
    for phrase in list(phrases)[:max_phrases]:
        p = normalize_text(phrase)
        if not p or p in seen:
            continue
        seen.add(p)
        out |= set(_docs_containing_phrase(corpus_index, phrase))
    return out


def _strict_subject_doc_ids(corpus_index: dict, subject: str) -> set:
    subj_n = normalize_text(subject)
    if not subj_n:
        return set()
    docs = corpus_index.get("docs", [])
    out = set()
    for did in _docs_containing_phrase(corpus_index, subject):
        if did < 0 or did >= len(docs):
            continue
        d = docs[did]
        title_n = _title_base(d.get("title", ""))
        full_text = d.get("full_text", "")
        if title_n == subj_n or full_text.startswith(subj_n + "\n") or subj_n in full_text[:400]:
            out.add(did)
    return out


def _subject_title_variants(corpus_index: dict, subject: str, doc_ids: set) -> list[str]:
    subj_n = normalize_text(subject)
    docs = corpus_index.get("docs", [])
    variants = []
    seen = set()
    for did in sorted(doc_ids):
        if did < 0 or did >= len(docs):
            continue
        title = str(docs[did].get("title", "") or "").strip()
        if _title_base(title) == subj_n and title not in seen:
            variants.append(title)
            seen.add(title)
    return variants


def _has_ambiguous_subject_docs(corpus_index: dict, subject: str, doc_ids: set) -> tuple[bool, str]:
    variants = _subject_title_variants(corpus_index, subject, doc_ids)
    if len(variants) > 1:
        return True, f"ambiguous_subject_docs={len(variants)} sample={variants[:3]}"
    return False, ""


def _doc_has_definitional_answer(doc: dict, subject: str, gold_answers: list[str]) -> tuple[bool, str]:
    title = str(doc.get("title", "") or "")
    text = str(doc.get("text", "") or "")
    full = str(doc.get("full_text", "") or "")
    window = (title + "\n" + text)[:600] if text else full[:600]
    subj_n = normalize_text(subject)
    if subj_n and subj_n not in normalize_text(window) and _title_base(title) != subj_n:
        return False, "window_missing_subject"
    for ans in gold_answers[:4]:
        ans_n = normalize_text(ans)
        if not ans_n:
            continue
        if ans_n in normalize_text(window):
            return True, f"definitional_answer={ans}"
    return False, "window_missing_answer"


def _has_strict_singlehop_support(corpus_index: dict, subject: str, gold_answers: list[str]) -> tuple[bool, str]:
    """
    PopQA / 单跳 factoid covered 规则：
    只要求 subject 与任一 gold answer 在同一文档共现。
    不做 ambiguous_subject 过滤，不与多跳规则共用。
    """
    import re

    def _contains_phrase(text: str, phrase: str) -> bool:
        phrase = normalize_text(phrase)
        if not phrase:
            return False
        return re.search(rf"(?<!\\w){re.escape(phrase)}(?!\\w)", text) is not None

    subj_n = normalize_text(subject)
    gold_answers_n = [
        normalize_text(x)
        for x in gold_answers
        if normalize_text(x) and len(normalize_text(x)) >= 4
    ]

    if not subj_n or not gold_answers_n:
        return False, "missing_subject_or_answer"

    hit_docs = 0
    subj_docs = 0
    ans_docs = 0

    for d in corpus_index.get("docs", []):
        full_text = str(d.get("full_text", "") or "")
        subj_hit = _contains_phrase(full_text, subj_n)
        ans_hit = any(_contains_phrase(full_text, ans) for ans in gold_answers_n)

        if subj_hit:
            subj_docs += 1
        if ans_hit:
            ans_docs += 1
        if subj_hit and ans_hit:
            hit_docs += 1

    if hit_docs > 0:
        return True, f"singlehop_same_doc=1 docs={hit_docs}"

    if subj_docs == 0:
        return False, "singlehop_subject_docs=0"

    return False, f"singlehop_same_doc=0 subject_docs={subj_docs} answer_docs={ans_docs}"



def _extract_multihop_path_phrases(item: dict, question: str, subject: str, anchors: list[str], title_anchors: list[str]) -> dict:
    """
    近似“路径级 coverage”所需的 phrase 集合。
    不追求严格图路径重建，但要求：
    - 支撑标题（support titles）
    - 题面 bridge / decomposition phrase
    - 主体 / anchor
    这些至少能构成一条从问题到答案的可检索链。
    """
    def _uniq(seq, max_n: int = 8):
        out = []
        seen = set()
        for x in seq:
            s = _clean_entity_surface(str(x or "").strip())
            sn = normalize_text(s)
            if not sn or sn in seen:
                continue
            seen.add(sn)
            out.append(s)
            if len(out) >= max_n:
                break
        return out

    bridge_phrases = []
    decomp = item.get('decomposition') or item.get('decompositions') or item.get('decomp') or []
    if isinstance(decomp, str):
        bridge_phrases.extend(_extract_quoted_phrases(decomp))
        bridge_phrases.extend(re.findall(r"(?:[A-Z][\w'’\-]+(?:\s+[A-Z][\w'’\-]+){0,4})", decomp))
    elif isinstance(decomp, list):
        for x in decomp[:4]:
            if isinstance(x, str):
                bridge_phrases.append(x)
            elif isinstance(x, dict):
                for k in ('question', 'sub_question', 'subject', 'bridge', 'bridge_entity'):
                    v = str(x.get(k, '') or '').strip()
                    if v:
                        bridge_phrases.append(v)

    # 从题面中提取 where/who/what X of Y 的潜在 bridge phrase
    q = str(question or '')
    bridge_patterns = [
        r"(?:state|city|country|county|organization|network|continent|region|place)\s+where\s+([^?.,;]+)",
        r"(?:performer|writer|director|spouse|parent|child)\s+of\s+([^?.,;]+)",
        r"part\s+named\s+after\s+([^?.,;]+)",
    ]
    for pat in bridge_patterns:
        for m in re.findall(pat, q, flags=re.I):
            s = _clean_entity_surface(m)
            if len(normalize_text(s)) >= 4:
                bridge_phrases.append(s)

    subject_phrases = []
    if subject and len(normalize_text(subject)) >= 3:
        subject_phrases.append(subject)
    subject_phrases.extend(anchors[:4])

    return {
        'title_phrases': _uniq(title_anchors, max_n=4),
        'bridge_phrases': _uniq(bridge_phrases, max_n=6),
        'subject_phrases': _uniq(subject_phrases, max_n=6),
    }


def _has_multihop_path_support(
    corpus_index: dict,
    item: dict,
    question: str,
    subject: str,
    gold_answers: list[str],
    anchors: list[str],
    title_anchors: list[str],
    ds: str,
) -> tuple[bool, str]:
    """
    比原来的 title/anchor 命中更严格：
    需要同时看到“路径侧信号”与“答案侧信号”，避免把仅词面可覆盖误判成可答。
    """
    gold_answers_n = [normalize_text(x) for x in gold_answers if normalize_text(x)]
    answer_docs = _collect_doc_ids_for_phrases(corpus_index, gold_answers[:4], max_phrases=4)

    phrases = _extract_multihop_path_phrases(item, question, subject, anchors, title_anchors)
    title_phrases = phrases['title_phrases']
    bridge_phrases = phrases['bridge_phrases']
    subject_phrases = phrases['subject_phrases']

    title_docs = _collect_doc_ids_for_phrases(corpus_index, title_phrases, max_phrases=4)
    bridge_docs = _collect_doc_ids_for_phrases(corpus_index, bridge_phrases, max_phrases=6)
    subject_docs = _collect_doc_ids_for_phrases(corpus_index, subject_phrases, max_phrases=6)

    path_docs = set(title_docs) | set(bridge_docs) | set(subject_docs)
    title_hit_cnt = sum(1 for t in title_phrases[:4] if _docs_containing_phrase(corpus_index, t))
    bridge_hit_cnt = sum(1 for p in bridge_phrases[:6] if _docs_containing_phrase(corpus_index, p))
    subject_hit_cnt = sum(1 for p in subject_phrases[:6] if _docs_containing_phrase(corpus_index, p))

    # 最强条件：support titles 至少命中 2 个，且 answer 也在语料中。
    if title_phrases and title_hit_cnt >= min(2, len(title_phrases)) and answer_docs:
        return True, f"path_title_hits={title_hit_cnt}/{len(title_phrases)} answer_docs={len(answer_docs)}"

    # 退化条件：没有明确 support titles 时，要求 bridge/subject 路径 + answer 同时存在。
    if answer_docs and path_docs:
        # 同 doc 闭环：答案与路径 phrase 落在同一文档，优先认为可答。
        overlap = answer_docs & path_docs
        if overlap:
            return True, f"path_answer_overlap=1 path_docs={len(path_docs)} answer_docs={len(answer_docs)}"
        # 跨 doc 闭环：至少两个路径 hit，且答案在独立 doc 中，近似两跳闭环。
        if (bridge_hit_cnt + subject_hit_cnt + title_hit_cnt) >= 2 and len(path_docs | answer_docs) >= 2:
            return True, f"path_hits={bridge_hit_cnt + subject_hit_cnt + title_hit_cnt} path_docs={len(path_docs)} answer_docs={len(answer_docs)}"

    # MultiHop-RAG summary 可以保留很弱 lexical fallback，但不应无 answer 命中。
    if ds == 'multihop_rag_summary':
        lex_ok, lex_reason = _lexical_question_coverage(corpus_index, question, min_hits=2)
        if lex_ok and answer_docs:
            return True, f"{lex_reason} answer_docs={len(answer_docs)}"

    return False, (
        f"path_title_hits={title_hit_cnt}/{len(title_phrases)} "
        f"bridge_hits={bridge_hit_cnt}/{len(bridge_phrases)} "
        f"subject_hits={subject_hit_cnt}/{len(subject_phrases)} "
        f"answer_docs={len(answer_docs)}"
    )

def build_covered_debug_indices(query_dataset, corpus, max_q=20, verbose=True):
    """
    面向 5 数据集的 dataset-aware covered 判定。
    目标不是“最严格”，而是“尽量选到当前建图子集里确实可回答/可调试”的 case。

    规则概览：
    - PopQA / 单实体 factoid：主体命中 + gold answer 命中；若主体抽不出，则退化为 anchor/entity 命中 + gold answer 命中
    - HotpotQA / MuSiQue：优先使用 supporting_facts / decomposition / title anchors
    - comparison：要求双实体都在语料中出现；若 gold answer 非 yes/no，再加 answer lexical hit
    - MultiHop-RAG：优先 evidence/supporting titles；其次实体 anchor + answer/evidence hit
    - QuALITY：不要求 subject/answer 同文；只要问题锚点与语料有足够 lexical overlap 即可
    """
    corpus_index = _build_corpus_debug_index(corpus)

    covered = []
    uncovered = []

    yesno_alias = {"yes", "no", "true", "false"}

    for i in range(len(query_dataset)):
        item = dict(query_dataset[i])
        q = str(item.get("question", "") or "").strip()
        ds = _infer_debug_dataset_type(item)
        q_lower = normalize_text(q)
        subj = extract_subject_from_question(q, item=item)
        gold_answers = _normalize_answers_for_debug(item)
        gold_answers_n = [normalize_text(x) for x in gold_answers if normalize_text(x)]
        anchors = _extract_anchor_entities(q, item=item)

        covered_flag = False
        reason = ""

        # 1) quality / long-context mcq
        if ds == "quality":
            covered_flag, reason = _lexical_question_coverage(corpus_index, q, min_hits=1)

        # 2) comparison questions
        elif item.get("question_type") == "comparison" or normalize_text(item.get("type", "")) == "comparison" or _extract_entities_from_comparison(q):
            comp_ents = _extract_entities_from_comparison(q) or anchors[:2]
            ent_hits = [bool(_docs_containing_phrase(corpus_index, e)) for e in comp_ents[:2]]
            if len(comp_ents) >= 2 and all(ent_hits[:2]):
                if gold_answers_n and any(a not in yesno_alias for a in gold_answers_n):
                    ans_hit = any(_docs_containing_phrase(corpus_index, a) for a in gold_answers[:3])
                    covered_flag = ans_hit
                    reason = f"comparison_entities=2/2 answer_hit={int(ans_hit)}"
                else:
                    covered_flag = True
                    reason = "comparison_entities=2/2"
            else:
                reason = f"comparison_entity_hits={sum(ent_hits)}/{min(2, len(comp_ents))}"

        # 3) hotpot / musique / multihop use path-level coverage instead of weak title/anchor co-hit
        elif ds in {"hotpotqa", "musique", "multihop_rag", "multihop_rag_summary"}:
            title_anchors = []
            sf = item.get("supporting_facts") or []
            if isinstance(sf, list):
                for x in sf:
                    if isinstance(x, dict):
                        t = str(x.get("title", "") or "").strip()
                    elif isinstance(x, (list, tuple)) and len(x) >= 1:
                        t = str(x[0]).strip()
                    else:
                        t = ""
                    if t:
                        title_anchors.append(t)
            if not title_anchors:
                ev = item.get("evidence") or item.get("documents") or item.get("contexts") or []
                if isinstance(ev, list):
                    for x in ev[:6]:
                        if isinstance(x, dict):
                            t = str(x.get("title") or x.get("doc_title") or x.get("page_title") or "").strip()
                            if t:
                                title_anchors.append(t)
            if not title_anchors:
                title_anchors.extend(_extract_quoted_phrases(q))
            if not title_anchors:
                title_anchors = anchors[:3]

            covered_flag, reason = _has_multihop_path_support(
                corpus_index=corpus_index,
                item=item,
                question=q,
                subject=subj,
                gold_answers=gold_answers,
                anchors=anchors,
                title_anchors=title_anchors[:4],
                ds=ds,
            )

        # 4) popqa / generic single-factoid
        else:
            covered_flag, reason = _has_strict_singlehop_support(
                corpus_index=corpus_index,
                subject=subj,
                gold_answers=gold_answers,
            )

        if covered_flag:
            covered.append(i)
        else:
            uncovered.append((i, q, reason or subj or "not_covered"))

        if len(covered) >= max_q:
            break

    if verbose:
        print("\n========== Covered Debug Selection ==========")
        print(f"requested max_q   = {max_q}")
        print(f"covered selected  = {len(covered)}")
        print(f"covered indices   = {covered}")
        if uncovered:
            print("uncovered sample  =")
            for x in uncovered[:10]:
                print("  ", x)
        print("============================================\n")

    return covered

def run_k_fold_query_only(query_dataset, digimon, opt, result_dir, k=5, dataset_len=100):
    """
    ✅ 图只建一次；只对 query 做 KFold
    """
    n = min(dataset_len, len(query_dataset))
    used_indices = np.arange(n)

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    all_metrics = []

    for fold_id, (_, test_idx) in enumerate(kf.split(used_indices)):
        print(f"\n========== Fold {fold_id+1}/{k} ==========")
        fold_result_dir = os.path.join(result_dir, f"fold_{fold_id}")
        os.makedirs(fold_result_dir, exist_ok=True)

        test_indices = used_indices[test_idx]

        save_path = asyncio.run(wrapper_query_async(query_dataset, digimon, fold_result_dir, test_indices))
        asyncio.run(wrapper_evaluation(save_path, opt, fold_result_dir))

        with open(os.path.join(fold_result_dir, "metrics.json"), "r", encoding="utf-8") as f:
            fold_metrics = json.load(f)
        all_metrics.append(fold_metrics)

    final_result = {key: float(np.mean([m[key] for m in all_metrics])) for key in all_metrics[0].keys()}

    print("\n========== Final Cross-Validation Result ==========")
    for kk, vv in final_result.items():
        print(f"{kk}: {vv:.4f}")

    final_save_path = os.path.join(result_dir, "final_cv_metrics.json")
    with open(final_save_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    return final_result

if __name__ == "__main__":
    from argparse import Namespace

    args_dict = {
        "opt": "Option/Method/HHSRAG.yaml",
        "dataset_name": "musique",  # hotpotqa | 2WikiMultiHopQA-official | musique | popqa | quality
        "run_mode": "static_profile",  # static_profile | dynamic_bench
    }
    args = Namespace(**args_dict)

    opt = Config.parse(Path(args.opt), dataset_name=args.dataset_name)
    #result_dir = check_dirs(opt, args)
    result_dir = check_dirs(opt)

    # ✅ 用标准化数据集（读 Corpus_standard.json / Question_standard.json）
    query_dataset = RAGQueryDataset(
        data_dir=os.path.join(opt.data_root, opt.dataset_name)
    )

    corpus = query_dataset.get_corpus()

    # ✅ 控制建图语料规模（可调）
    corpus_len = len(corpus)
    dataset_len = 100
    corpus = corpus[:dataset_len]

    # ✅ 安全：把 dict 语料转成 List[str] 传给 GraphRAG.insert
    #docs = [f"{d.get('title','')}\n{d.get('content','')}" for d in corpus]
    docs = [f"{d.get('title', '')}\n{d.get('context', '') or d.get('content', '') or ''}" for d in corpus]

    digimon = GraphRAG(config=opt)

    # =========================================================
    # D-PROFILE-2.static-main
    # Static HHS-RAG profiling on ordinary benchmark datasets.
    # This path keeps the original corpus -> insert -> query -> evaluation pipeline,
    # and does NOT use dynamic_insert or DynamicBenchmarkRunner.
    # =========================================================
    run_mode = str(getattr(args, "run_mode", "static_profile") or "static_profile").lower()
    if run_mode in {"static", "static_profile", "profile_static"}:
        static_build_time_sec = asyncio.run(static_insert_with_profile(digimon, docs))

        debug_num = min(dataset_len, len(query_dataset))

        debug_indices = build_covered_debug_indices(
            query_dataset=query_dataset,
            corpus=corpus,
            max_q=debug_num,
            verbose=True,
        )

        summary = asyncio.run(
            wrapper_debug_async(
                query_dataset=query_dataset,
                digimon=digimon,
                result_dir=result_dir,
                indices=debug_indices,
                save_name="debug_results_batch_covered.json",
                dataset_name=opt.dataset_name,
                profile_latency=True,
            )
        )

        debug_result_path = os.path.join(result_dir, "debug_results_batch_covered.json")
        eval_records_path = build_evaluator_records_from_debug(debug_result_path)
        asyncio.run(wrapper_evaluation(eval_records_path, opt, result_dir))

        avg_query_latency_sec = float(
            summary.get("avg_query_latency_sec", 0.0)
            or load_avg_query_latency(result_dir)
            or 0.0
        )

        export_static_system_overhead_row(
            dataset_name=opt.dataset_name,
            digimon=digimon,
            result_dir=result_dir,
            avg_query_latency_sec=avg_query_latency_sec,
            static_build_time_sec=static_build_time_sec,
        )

        print(
            "[D-PROFILE-2.static-main.fix3] finished static profiling with original debug/eval path; skip DynamicBench.")
        sys.exit(0)

    #-------------暂时注释26-5.13---------
    #asyncio.run(digimon.insert(docs))
    # -------------暂时注释26-5.13---------

    #---------debug部分----------
    # --------- debug部分：批量测试 ----------
    # debug_num = dataset_len
    #
    # debug_indices = build_covered_debug_indices(
    #     query_dataset=query_dataset,
    #     corpus=corpus,  # 注意：这里传的是当前实际用于建图的 corpus 子集
    #     max_q=debug_num,
    #     verbose=True,
    # )
    # #failed_indices = [3, 4, 6]
    # summary = asyncio.run(
    #     wrapper_debug_async(
    #         query_dataset=query_dataset,
    #         digimon=digimon,
    #         result_dir=result_dir,
    #         indices=debug_indices,
    #         save_name="debug_results_batch_covered.json",
    #     )
    # )

    # # ===== D-HHSRAG dynamic_insert smoke test =====
    # dynamic_docs = [
    #     "D-HHSRAG Smoke Test Entity is a synthetic test entity. "
    #     "It is connected to Dynamic Bridge Node and belongs to Dynamic Test Theme."
    # ]
    #
    # dynamic_result = asyncio.run(digimon.dynamic_insert(dynamic_docs))
    #
    # print("\n========== D-HHSRAG Dynamic Insert Smoke Test ==========")
    # print(dynamic_result)
    # print("=======================================================\n")
    # answer = asyncio.run(digimon.query(
    #     "What is D-HHSRAG Smoke Test Entity connected to?"
    # ))
    # print("What is D-HHSRAG Smoke Test Entity connected to?\n")
    # print(answer)
    #
    # print("retrieval_hit@5 =", summary["retrieval_hit_at_5"])
    # print("retrieval_hit@10 =", summary["retrieval_hit_at_10"])
    # print("retrieval_hit@5(strict) =", summary.get("retrieval_hit_at_5_strict"))
    # print("retrieval_hit@10(strict) =", summary.get("retrieval_hit_at_10_strict"))
    # print("retrieval_hit@5(task) =", summary.get("retrieval_hit_at_5_task_aware"))
    # print("retrieval_hit@10(task) =", summary.get("retrieval_hit_at_10_task_aware"))
    # print("generation_hit =", summary["generation_hit"])
    #
    # print("corpus_len:", corpus_len)
    from Core.Evaluation.DynamicBench.builder import save_default_dynamic_cases
    from Core.Evaluation.DynamicBench.runner import DynamicBenchmarkRunner
    from Core.Evaluation.DynamicBench.reporter import DynamicPaperReporter

    dynamic_out_dir = "Core/Evaluation/DynamicBench/dynamic_cases"
    dynamic_cases_path = save_default_dynamic_cases()
    dynamic_result_path = os.path.join(dynamic_out_dir, "dynamic_synthetic_results.json")

    runner = DynamicBenchmarkRunner(digimon)

    #eval
    dynamic_eval_result = asyncio.run(
        runner.run_file(
            cases_path=dynamic_cases_path,
            out_path=dynamic_result_path,
            limit=None,
            base_docs=docs,  # 原始真实 corpus 一起交给 runner 一次性建图
        )
    )

    print(json.dumps(dynamic_eval_result["summary"], ensure_ascii=False, indent=2))

    #reporter draw
    reporter = DynamicPaperReporter()
    dynamic_table = reporter.build_paper_table(
        result_path=dynamic_result_path,
        out_json=os.path.join(dynamic_out_dir, "dynamic_eval_table.json"),
        out_csv=os.path.join(dynamic_out_dir, "dynamic_eval_table.csv"),
    )

    dynamic_case_studies = reporter.extract_top_scv_case_studies(
        result_path=dynamic_result_path,
        out_json=os.path.join(dynamic_out_dir, "dynamic_scv_case_studies.json"),
        top_k=3,
    )

    reporter.export_latex_table(
        result_path=dynamic_result_path,
        out_tex=os.path.join(dynamic_out_dir, "dynamic_eval_table.tex"),
    )

    # D-NEW-6.2: paper-facing LaTeX tables for dynamic update, components, and runtime.
    if hasattr(reporter, "export_dynamic_latex_tables"):
        reporter.export_dynamic_latex_tables(
            result_path=dynamic_result_path,
            out_dir=os.path.join(dynamic_out_dir, "dynamic_latex_tables"),
        )

    # D-NEW-5.min: Update-Aware Dynamic-QSDS paper-facing table.
    if hasattr(reporter, "build_update_aware_qsds_table"):
        reporter.build_update_aware_qsds_table(
            result_path=dynamic_result_path,
            out_json=os.path.join(dynamic_out_dir, "dynamic_update_aware_qsds_table.json"),
            out_csv=os.path.join(dynamic_out_dir, "dynamic_update_aware_qsds_table.csv"),
        )

    case_study_path = os.path.join(dynamic_out_dir, "dynamic_scv_case_studies.json")

    reporter.export_case_figure_payload(
        case_study_path=case_study_path,
        out_json=os.path.join(dynamic_out_dir, "dynamic_case_figures.json"),
        top_k=3,
    )

    # D-NEW-6.3: full-pipeline case figure payload from raw DynamicBench results.
    if hasattr(reporter, "export_dynamic_case_figure_payload"):
        reporter.export_dynamic_case_figure_payload(
            result_path=dynamic_result_path,
            out_json=os.path.join(dynamic_out_dir, "dynamic_case_fig_payload.json"),
            top_k=3,
        )

    reporter.export_case_narratives(
        case_study_path=case_study_path,
        out_json=os.path.join(dynamic_out_dir, "dynamic_case_narratives.json"),
        out_md=os.path.join(dynamic_out_dir, "dynamic_case_narratives.md"),
        top_k=3,
    )

    # print("\n========== D-EVAL-3.2 Paper Table ==========")
    # print(json.dumps(dynamic_table["rows"], ensure_ascii=False, indent=2))
    #
    # print("\n========== D-EVAL-3.3 Top SCV Case Studies ==========")
    # print(json.dumps(dynamic_case_studies["cases"], ensure_ascii=False, indent=2))

#---------一下为旧版本内容----------------
    # ---------debug部分----------
    # ✅ query 的 K 折评测
    #run_k_fold_query_only(query_dataset, digimon, opt, result_dir, k=5, dataset_len=dataset_len)

# if __name__ == "__main__":
#
#     # 打开 book.txt 文件并读取内容
#     # with open("./book.txt") as f:
#     #     doc = f.read()
#
#     # 配置文件参数以及所有数据集
#     args_dict = {
#         "opt": "Option/Method/HHSRAG.yaml",#GGraphRAG.yaml，MVCLRAG.yaml
#         "dataset_name": "PopQa",
#     }
#
#     # 创建模拟的 args 对象（这里使用 argparse.Namespace 来模拟命令行解析后的对象）
#     from argparse import Namespace
#
#     args = Namespace(**args_dict)
#     # 解析配置文件，创建配置对象
#     opt = Config.parse(Path(args.opt), dataset_name=args.dataset_name)
#     # 检查并创建实验所需的目录，返回结果目录的路径
#     result_dir = check_dirs(opt)
#
#     # # 创建 RAGQueryDataset 类的实例，加载查询数据集
#     # query_dataset = RAGQueryDataset(
#     #     data_dir=os.path.join(opt.data_root,opt.dataset_name)
#     # )
#     #统一所用数据集的长度
#     dataset_len=100
#     # 创建 RAGQueryDataset 类的实例，加载查询数据集
#     query_dataset = BaseGraphRAGQueryDataset(
#         data_dir=os.path.join(opt.data_root, opt.dataset_name)
#     )
#     # ✅ 限制最多前个用于查询
#     query_dataset_used = [query_dataset[i] for i in range(dataset_len)]
#     # 获取查询数据集的语料库
#     corpus = query_dataset.get_corpus()
#     #如果省略 start，默认从 0 开始；省略 end，默认到列表末尾。
#     # 切片区间为 [50, 101)，即包含索引50到100的元素，corpus[start:end]：从索引 start 开始，到索引 end-1 结束（不包含 end）。
#     # 为了测试方便，可对语料库进行切片，将原始 corpus（从查询数据集中获取的全部语料）截断为前 n 条记录【：n】
#     # 取前dataset_len个进行交叉验证
#     corpus = corpus[:dataset_len]
#     # ✅ 一次性构建全图
#     digimon = GraphRAG(config=opt)
#     asyncio.run(digimon.insert(corpus))
#     # ✅ 对查询任务执行 K 折交叉验证（图结构不变）
#     # 对查询任务执行 K 折交叉验证（图结构不变）
#     run_k_fold_query_only(query_dataset_used, digimon, opt, result_dir, k=5)
#
#     # # 异步执行插入操作，将语料库插入到 GraphRAG 实例中
#     # asyncio.run(digimon.insert(corpus))
#     #
#     # # 执行查询操作，并保存查询结果，返回保存路径
#     # save_path = wrapper_query(query_dataset, digimon, result_dir)
#     #
#     # # 异步执行评估操作，评估查询结果并保存评估指标
#     # asyncio.run(wrapper_evaluation(save_path, opt, result_dir))
#
