import os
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
        "chunk_count": 128,
        "entity_count": 356,
        "micro_hyperedge_count": 214,
        "theme_hyperedge_count": 32,
        "embedding_dim": 384,
        "index_status": "Demo",
        "core_status": "Demo",
        "build_logs": [
            "文档解析完成",
            "实体抽取完成",
            "层级超图构建完成",
            "HHGCL 编码完成",
            "双曲索引建立完成",
        ],
    }


def _bool_has_payload(value) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_bool_has_payload(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return len(value) > 0
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _render_module_card(title: str, desc: str, status: str = "可用"):
    st.markdown(
        f"""
        <div style="border:1px solid #E6E8EB; border-radius:12px; padding:16px 18px; min-height:132px; background:#FFFFFF;">
            <div style="font-size:18px; font-weight:700; margin-bottom:8px;">{title}</div>
            <div style="font-size:13px; color:#667085; line-height:1.65; min-height:48px;">{desc}</div>
            <div style="margin-top:12px; font-size:12px; color:#027A48; background:#ECFDF3; display:inline-block; padding:4px 8px; border-radius:999px;">
                {status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(paths):
    st.title("系统首页")
    st.caption("展示系统运行入口、当前工作状态与最近一次问答概览")

    if st.session_state.get("demo_mode", False):
        st.warning("当前为演示模式，页面展示示例状态数据。")

    status = get_status()
    last_result = st.session_state.get("last_query_result", {}) or {}

    is_full_mode = st.session_state.get("logged_in", False)
    mode_text = "完整功能模式" if is_full_mode else "演示模式"
    core_status = status.get("core_status", "Ready" if status.get("index_status") == "已构建" else "Demo")
    index_status = status.get("index_status", "未构建")
    document_count = status.get("document_count", 0)
    last_answer = str(last_result.get("answer", "") or "").strip()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("运行模式", mode_text)
    col2.metric("核心状态", core_status)
    col3.metric("索引状态", index_status)
    col4.metric("最近问答", "有结果" if last_answer else "暂无")

    st.divider()

    st.subheader("工作流程")
    st.caption("首页只保留系统入口和流程概览；知识库的详细统计请进入“知识库管理”页面查看。")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_module_card(
            "1. 文档管理",
            "上传 TXT、JSON、DOCX 等知识文档，并触发解析、切分与知识库构建流程。",
            "入口模块",
        )
    with c2:
        _render_module_card(
            "2. 知识库管理",
            "查看标准化文档、实体、微观超边、主题超边和双曲索引状态。",
            "建模详情",
        )
    with c3:
        _render_module_card(
            "3. 智能问答",
            "输入自然语言问题，调用双路径检索、QSDS 子图决策与答案生成链路。",
            "核心功能",
        )
    with c4:
        _render_module_card(
            "4. 检索路径展示",
            "展示支持证据、答案支持推理路径、证据诱导子超图与核心摘要。",
            "可解释展示",
        )

    st.divider()

    st.subheader("当前状态提示")
    if int(document_count or 0) <= 0:
        st.info("尚未上传知识文档。建议先进入“文档管理”页面上传文档。")
    elif str(index_status) not in {"已构建", "Ready"}:
        st.warning("已检测到文档，但知识库索引尚未完成构建。建议进入“文档管理”页面点击“构建知识库”。")
    elif not last_answer:
        st.success("知识库已构建，可以进入“智能问答”页面开始提问。")
    else:
        st.success("已生成问答结果，可以进入“检索路径展示”页面查看证据、路径与证据子超图。")

    if last_answer:
        st.markdown("#### 最近一次问答概览")
        st.write("**问题：**", last_result.get("query", ""))
        st.write("**答案：**", last_answer)
        summary = last_result.get("summary", {}) or {}
        qc1, qc2, qc3, qc4 = st.columns(4)
        qc1.metric("响应时间", last_result.get("latency", "N/A"))
        qc2.metric("证据数量", summary.get("num_evidence", len(last_result.get("evidence", []) or [])))
        qc3.metric("路径数量", summary.get("num_paths", len(last_result.get("path", []) or [])))
        qc4.metric("子超图", "有" if _bool_has_payload(last_result.get("subgraph", {})) else "无")

    st.divider()

    st.subheader("最近构建日志")
    logs = status.get("build_logs", []) or []
    if logs:
        for log in logs[-4:]:
            st.success(log)
        if len(logs) > 4:
            with st.expander("查看全部构建日志"):
                for log in logs:
                    st.write(log)
    else:
        st.info("暂无构建日志。")
