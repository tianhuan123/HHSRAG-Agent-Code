import os
import requests
import streamlit as st

API_BASE = os.getenv("HHS_QA_API_BASE", "http://127.0.0.1:8000")


def upload_file(uploaded_file):
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        r = requests.post(f"{API_BASE}/upload", files=files, timeout=30)
        if r.ok:
            return r.json()
    except Exception:
        pass

    return {"status": "demo", "message": "演示模式：文件上传完成"}


def build_knowledge_base():
    try:
        r = requests.post(f"{API_BASE}/build", timeout=300)
        if r.ok:
            return r.json()
    except Exception:
        pass

    return {"status": "demo", "message": "演示模式：知识库构建完成"}


def render(paths):
    st.title("文档管理")
    st.caption("上传、解析并管理知识文档（支持TXT、JSON、DOCX 格式文档上传）")

    is_full_mode = st.session_state.get("logged_in", False)

    if not is_full_mode:
        st.warning("当前为演示模式：上传与知识库构建将返回示例结果。")

    uploaded_file = st.file_uploader(
        "上传知识文档",
        type=["txt", "json", "docx"],
    )

    if uploaded_file is not None:
        st.info(f"已选择文件：{uploaded_file.name}")

        if st.button("上传文件", type="primary"):
            result = upload_file(uploaded_file)
            st.success(result.get("message", "上传完成"))

    st.divider()

    st.subheader("知识库构建")
    st.write("点击下方按钮触发文档解析、文本切分、实体抽取、层级超图构建与索引建立流程。")

    if st.button("构建知识库"):
        with st.spinner("正在构建知识库，请稍候..."):
            result = build_knowledge_base()
        st.success(result.get("message", "知识库构建完成"))

    st.divider()

    st.subheader("文档列表")

    docs = []

    for p in paths.uploaded_files_dir.iterdir():
        if p.is_file():
            docs.append(
                {
                    "文件名": p.name,
                    "类型": p.suffix.replace(".", "").lower(),
                    "状态": "已上传",
                }
            )

    if docs:
        st.dataframe(docs, use_container_width=True)
    else:
        st.info("当前暂无上传文档。")