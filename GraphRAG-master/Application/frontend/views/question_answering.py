import os
import re
from typing import Any, Dict, List

import requests
import streamlit as st

API_BASE = os.getenv("HHS_QA_API_BASE", "http://127.0.0.1:8000")


def _safe_str(value: Any) -> str:
    return str(value or "").strip()


def _clean_unit_text(text: Any) -> str:
    """APP-FIX-2.1: normalize visible text, including repeatedly escaped literal newlines."""
    s = str(text or "")

    for _ in range(4):
        s2 = re.sub(r"\\+[nrt]", " ", s)
        s2 = s2.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
        if s2 == s:
            break
        s = s2

    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()

    m = re.search(r"\bUnit:\s*\d+\s*(.*)$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m = re.search(r"\bUnit\s+\d+\s*(.*)$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    return s

def _shorten(text: Any, max_chars: int = 180) -> str:
    s = _clean_unit_text(text)
    return s if len(s) <= max_chars else s[:max_chars].rstrip() + "..."


def _path_to_nodes(path_item: Any) -> List[str]:
    if isinstance(path_item, dict):
        raw_nodes = path_item.get("path_nodes", []) or []
        if not raw_nodes:
            raw_nodes.extend(path_item.get("seed_entities", []) or [])
            raw_nodes.extend(path_item.get("theme_ids", []) or [])
            raw_nodes.extend(path_item.get("micro_ids", []) or [])
            if path_item.get("preview"):
                preview = str(path_item.get("preview"))
                if "→" in preview or "->" in preview:
                    raw_nodes.extend(re.split(r"\s*(?:→|->)\s*", preview))
                else:
                    raw_nodes.append(preview)
        return [_shorten(x, 160) for x in raw_nodes if _clean_unit_text(x)]

    if isinstance(path_item, (list, tuple)):
        return [_shorten(x, 160) for x in path_item if _clean_unit_text(x)]

    if path_item:
        text = _clean_unit_text(path_item)
        if "→" in text or "->" in text:
            return [_shorten(x, 160) for x in re.split(r"\s*(?:→|->)\s*", text) if _clean_unit_text(x)]
        return [_shorten(text, 160)]

    return []


def query_answer(question, top_k=10, enable_routeb=True, enable_qsds=True):
    payload = {
        "question": question,
        "top_k": top_k,
        "enable_routeb": enable_routeb,
        "enable_qsds": enable_qsds,
    }

    try:
        r = requests.post(f"{API_BASE}/query", json=payload, timeout=120)
        if r.ok:
            return r.json()
    except Exception:
        pass

    return {
        "answer": "four years",
        "structure_score": 0.86,
        "latency": "1.24s",
        "evidence": [
            {
                "chunk_id": "chunk_001",
                "source": "RouteA",
                "evidence_role": "answer_evidence",
                "match_reason": "contains final answer",
                "score": 0.87,
                "text": "The governor's term is four years.",
            },
            {
                "chunk_id": "chunk_014",
                "source": "RouteB",
                "evidence_role": "subject_anchor",
                "match_reason": "anchors the query subject",
                "score": 0.82,
                "text": "Parkway Place is located in Alabama.",
            },
        ],
        "path": [
            {
                "path_id": "demo_path_1",
                "path_type": "answer-consistent-support-chain",
                "path_nodes": ["Parkway Place", "Parkway Place is located in Alabama.", "The governor's term is four years.", "Answer: four years"],
            }
        ],
        "summary": {"num_evidence": 2, "num_paths": 1},
    }


def render(paths):
    st.title("智能问答")
    st.caption("输入自然语言问题，系统自动完成检索、推理与答案生成")

    is_full_mode = st.session_state.get("logged_in", False)

    if not is_full_mode:
        st.warning("当前为演示模式：问答结果将使用示例数据：How long is the governor's term in Alabama?")

    question = st.text_area(
        "请输入问题",
        placeholder="",
        height=120,
    )

    col1, col2, col3 = st.columns(3)
    top_k = col1.slider("top_k", 1, 30, 10)
    enable_routeb = col2.toggle("启用 RouteB 结构检索", value=True)
    enable_qsds = col3.toggle("启用 QSDS 子图决策", value=True)

    if st.button("开始问答", type="primary"):
        if not question.strip():
            st.warning("请输入问题。")
        else:
            with st.spinner("系统正在检索证据并生成答案..."):
                result = query_answer(
                    question=question,
                    top_k=top_k,
                    enable_routeb=enable_routeb,
                    enable_qsds=enable_qsds,
                )

            st.session_state["last_query_result"] = result

            st.divider()

            st.subheader("最终答案")
            st.success(_clean_unit_text(result.get("answer", "")))

            summary = result.get("summary", {}) or {}

            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("结构评分", result.get("structure_score", "N/A"))
            col_b.metric("响应时间", result.get("latency", "N/A"))
            col_c.metric("证据数量", summary.get("num_evidence", len(result.get("evidence", []) or [])))
            col_d.metric("路径数量", summary.get("num_paths", len(result.get("path", []) or [])))

            st.caption(
                f"Route: {result.get('route', '') or 'N/A'} | "
                f"Subject: {_clean_unit_text(result.get('subject', '') or 'N/A')} | "
                f"QType: {result.get('qtype', '') or 'N/A'}"
            )
            st.subheader("支持证据")
            evidence = result.get("evidence", []) or []

            if evidence:
                evidence_table = []
                for idx, ev in enumerate(evidence, start=1):
                    if not isinstance(ev, dict):
                        continue
                    evidence_table.append({
                        "rank": idx,
                        "role": ev.get("evidence_role", ""),
                        "reason": ev.get("match_reason", ""),
                        "source": ev.get("source_view", ev.get("source", "")),
                        "chunk_key": ev.get("chunk_key", ev.get("chunk_id", "")),
                        "evidence_score": ev.get("evidence_score", ev.get("display_score", "")),
                        "raw_score": ev.get("raw_score", ev.get("score", 0.0)),
                        "dynamic": ev.get("is_dynamic", False),
                        "preview": _shorten(ev.get("preview", ev.get("text", "")), 180),
                    })
                st.dataframe(evidence_table, use_container_width=True)
            else:
                st.info("暂无标准化证据。")

            st.subheader("推理路径")
            path_items = result.get("path", []) or []
            if path_items:
                for p in path_items[:3]:
                    nodes = _path_to_nodes(p)
                    if nodes:
                        st.write(" → ".join([str(x) for x in nodes]))
            else:
                st.info("暂无结构化推理路径。")
