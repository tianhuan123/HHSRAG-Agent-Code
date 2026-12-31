import os
import requests
import streamlit as st

API_BASE = os.getenv("HHS_QA_API_BASE", "http://127.0.0.1:8000")


def update_config(config):
    try:
        r = requests.post(f"{API_BASE}/config", json=config, timeout=10)
        if r.ok:
            return r.json()
    except Exception:
        pass

    return {"status": "demo", "message": "演示模式：配置已保存"}


def render(paths):
    st.title("系统设置")
    st.caption("配置模型、检索参数与系统运行参数")

    is_full_mode = st.session_state.get("logged_in", False)

    if not is_full_mode:
        st.warning("当前为演示模式：配置保存仅返回示例结果。")

    st.subheader("Embedding 设置")
    embedding_model = st.text_input("Embedding 模型名称", value="all-MiniLM-L6-v2")
    embedding_dim = st.number_input("向量维度", value=384)

    st.subheader("LLM 设置")
    api_base = st.text_input("API Base", value="http://localhost:8000/v1")
    api_key = st.text_input("API Key", type="password")
    llm_model = st.text_input("Model Name", value="openai-compatible-model")

    st.subheader("检索设置")
    top_k = st.slider("默认 top_k", 1, 50, 10)
    enable_routeb = st.toggle("默认启用 RouteB", value=True)
    enable_qsds = st.toggle("默认启用 QSDS", value=True)

    st.subheader("存储设置")
    upload_dir = st.text_input("上传目录", value="Application/runtime/uploaded_files")
    index_dir = st.text_input("索引目录", value="Application/runtime/vector_index")
    log_dir = st.text_input("日志目录", value="Application/runtime/query_logs")

    if st.button("保存配置", type="primary"):
        config = {
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "api_base": api_base,
            "api_key": api_key,
            "llm_model": llm_model,
            "top_k": top_k,
            "enable_routeb": enable_routeb,
            "enable_qsds": enable_qsds,
            "upload_dir": upload_dir,
            "index_dir": index_dir,
            "log_dir": log_dir,
        }

        result = update_config(config)
        st.success(result.get("message", "配置已保存"))