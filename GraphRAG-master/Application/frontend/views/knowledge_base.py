import json
import os
from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st

API_BASE = os.getenv("HHS_QA_API_BASE", "http://127.0.0.1:8000")


def get_status():
    try:
        r = requests.get(f"{API_BASE}/status", timeout=3)
        if r.ok:
            return r.json()
    except Exception:
        pass

    return {
        "document_count": 2,
        "normalized_document_count": 2,
        "chunk_count": 128,
        "entity_count": 356,
        "micro_hyperedge_count": 214,
        "theme_hyperedge_count": 32,
        "embedding_dim": 384,
        "index_status": "Demo",
        "core_status": "Demo",
        "normalized_path": "",
        "build_logs": [
            "文档解析完成",
            "实体抽取完成",
            "层级超图构建完成",
            "HHGCL 编码完成",
            "双曲索引建立完成",
        ],
    }


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _load_normalized_records(status: Dict[str, Any], paths) -> List[Dict[str, Any]]:
    candidates = []
    normalized_path = str(status.get("normalized_path", "") or "").strip()
    if normalized_path:
        candidates.append(Path(normalized_path))
    try:
        candidates.append(Path(paths.parsed_docs_dir) / "normalized_documents.json")
    except Exception:
        pass

    for p in candidates:
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict)]
                if isinstance(data, dict):
                    return [data]
        except Exception:
            continue
    return []


def _doc_table(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    table = []
    for idx, item in enumerate(records, start=1):
        content = str(item.get("content", "") or "")
        metadata = item.get("metadata", {}) or {}
        table.append(
            {
                "序号": idx,
                "文档ID": item.get("id", f"doc_{idx:06d}"),
                "标题": item.get("title", ""),
                "来源文件": item.get("source_file", ""),
                "类型": item.get("source_type", ""),
                "字符数": len(content),
                "上传时间": metadata.get("upload_time", ""),
            }
        )
    return table


def _build_structure_table(status: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunk_count = _safe_int(status.get("chunk_count", 0))
    entity_count = _safe_int(status.get("entity_count", 0))
    micro_count = _safe_int(status.get("micro_hyperedge_count", 0))
    theme_count = _safe_int(status.get("theme_hyperedge_count", 0))

    return [
        {
            "结构对象": "Chunk 文本片段",
            "数量": chunk_count,
            "说明": "由原始文档解析切分得到，是后续检索与证据展示的基础单元。",
        },
        {
            "结构对象": "实体节点",
            "数量": entity_count,
            "说明": "从文本片段中抽取得到，用于连接问题主体、桥接实体与支持证据。",
        },
        {
            "结构对象": "微观超边",
            "数量": micro_count,
            "说明": "刻画局部事实中的实体共现与证据关联关系。",
        },
        {
            "结构对象": "主题超边",
            "数量": theme_count,
            "说明": "聚合同一主题下的跨片段证据，用于结构化检索与多跳扩展。",
        },
    ]


def render(paths):
    st.title("知识库管理")
    st.caption("查看标准化文档、层级超图建模结果与双曲索引状态")

    if st.session_state.get("demo_mode", False):
        st.warning("当前为演示模式，知识库统计为示例数据。")

    status = get_status()
    records = _load_normalized_records(status, paths)

    st.subheader("知识库状态")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("标准化文档", status.get("normalized_document_count", len(records)))
    col2.metric("Chunk 数", status.get("chunk_count", 0))
    col3.metric("实体数", status.get("entity_count", 0))
    col4.metric("索引状态", status.get("index_status", "未构建"))

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("微观超边", status.get("micro_hyperedge_count", 0))
    col6.metric("主题超边", status.get("theme_hyperedge_count", 0))
    col7.metric("向量维度", status.get("embedding_dim", 384))
    col8.metric("核心状态", status.get("core_status", "Demo"))

    st.divider()

    st.subheader("标准化文档明细")
    normalized_path = status.get("normalized_path", "")
    if normalized_path:
        st.caption("标准化文档路径")
        st.code(normalized_path)

    if records:
        st.dataframe(_doc_table(records), use_container_width=True)
    else:
        st.info("暂无标准化文档。请先进入“文档管理”页面上传文档并构建知识库。")

    st.divider()

    st.subheader("层级超图结构统计")
    st.dataframe(_build_structure_table(status), use_container_width=True)

    chunk_count = max(_safe_int(status.get("chunk_count", 0)), 1)
    entity_count = _safe_int(status.get("entity_count", 0))
    micro_count = _safe_int(status.get("micro_hyperedge_count", 0))
    theme_count = _safe_int(status.get("theme_hyperedge_count", 0))

    d1, d2, d3 = st.columns(3)
    d1.metric("实体 / Chunk", f"{entity_count / chunk_count:.2f}")
    d2.metric("微观超边 / Chunk", f"{micro_count / chunk_count:.2f}")
    d3.metric("主题超边 / Chunk", f"{theme_count / chunk_count:.2f}")

    st.info(
        "知识库管理页面只展示知识建模与索引细节；系统入口、操作流程和最近问答概览已移至系统首页。"
    )

    st.divider()

    st.subheader("索引与构建日志")
    index_status = status.get("index_status", "未构建")
    if str(index_status) in {"已构建", "Ready"}:
        st.success(f"当前索引状态：{index_status}")
    else:
        st.warning(f"当前索引状态：{index_status}")

    logs = status.get("build_logs", []) or []
    if logs:
        for log in logs:
            st.success(log)
    else:
        st.info("暂无构建日志。")
