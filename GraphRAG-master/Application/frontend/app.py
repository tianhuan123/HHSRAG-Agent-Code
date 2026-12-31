import streamlit as st

from views import dashboard
from views import document_manager
from views import knowledge_base
from views import question_answering
from views import retrieval_visualization
from views import settings


st.set_page_config(
    page_title="HHS-QA System V1.0",
    page_icon="🧠",
    layout="wide",
)
import sys
from pathlib import Path

APPLICATION_ROOT = Path(__file__).resolve().parents[1]
if str(APPLICATION_ROOT) not in sys.path:
    sys.path.insert(0, str(APPLICATION_ROOT))

from Application.path_manager import PATHS


PAGE_ITEMS = [
    ("Dashboard", "系统首页"),
    ("Document Manager", "文档管理"),
    ("Knowledge Base", "知识库管理"),
    ("Question Answering", "智能问答"),
    ("Retrieval Visualization", "检索路径展示"),
    ("Settings", "系统设置"),
]


def init_state():
    st.session_state.setdefault("logged_in", False)
    st.session_state.setdefault("demo_mode", False)
    st.session_state.setdefault("user_name", "")
    st.session_state.setdefault("last_query_result", {})
    st.session_state.setdefault("current_page", "Dashboard")


def login_page():
    st.markdown(
        """
        <div style="text-align:center; padding-top:40px;">
            <h1>HHS-QA System V1.0</h1>
            <h3>基于超图检索增强生成的智能问答系统</h3>
            <p style="color:gray;">Hypergraph Retrieval-Augmented Generation Question Answering System</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    left, center, right = st.columns([1, 1.2, 1])

    with center:
        st.markdown("### 用户登录")

        username = st.text_input("用户名", placeholder="请输入用户名")
        password = st.text_input("密码", type="password", placeholder="请输入密码")

        if st.button("登录系统", type="primary", use_container_width=True):
            if username == "admin" and password == "admin123":
                st.session_state["logged_in"] = True
                st.session_state["demo_mode"] = False
                st.session_state["user_name"] = username
                st.session_state["current_page"] = "Dashboard"
                st.success("登录成功")
                st.rerun()
            else:
                st.error("用户名或密码错误。演示账号：admin / admin123")

        if st.button("进入演示模式", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["demo_mode"] = True
            st.session_state["user_name"] = "Demo User"
            st.session_state["current_page"] = "Dashboard"
            st.rerun()

    st.divider()

    st.markdown(
        """
        <div style="text-align:center; color:gray; font-size:13px;">
            Version 1.0 · Copyright © 2026
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_sidebar_style():
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #202331 0%, #171a24 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }

        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #F8FAFC;
        }

        .hhs-sidebar-logo {
            padding: 6px 2px 12px 2px;
            margin-bottom: 2px;
        }

        .hhs-sidebar-title {
            font-size: 27px;
            font-weight: 800;
            letter-spacing: 0.2px;
            color: #FFFFFF;
            line-height: 1.1;
        }

        .hhs-sidebar-subtitle {
            margin-top: 7px;
            font-size: 12px;
            color: #9CA3AF;
        }

        .hhs-user-card {
            margin: 10px 0 16px 0;
            padding: 12px 14px;
            border-radius: 14px;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.08);
            color: #E5E7EB;
            font-size: 14px;
        }

        .hhs-nav-label {
            margin: 4px 0 8px 2px;
            font-size: 12px;
            font-weight: 700;
            color: #9CA3AF;
            letter-spacing: 0.06em;
        }

        .hhs-nav-active {
            display: flex;
            align-items: center;
            width: 100%;
            box-sizing: border-box;
            padding: 11px 16px;
            margin: 4px 0;
            border-radius: 13px;
            background: linear-gradient(90deg, #FF5C5C 0%, #FF7A5A 100%);
            color: white;
            font-size: 15px;
            font-weight: 800;
            box-shadow: 0 8px 18px rgba(255, 92, 92, 0.22);
        }

        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            padding: 10px 16px;
            margin: 2px 0;
            border: 1px solid transparent;
            border-radius: 13px;
            background: transparent;
            color: #E5E7EB;
            font-size: 15px;
            font-weight: 650;
            transition: all 0.15s ease;
        }

        section[data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(255,255,255,0.08);
            border-color: rgba(255,255,255,0.08);
            color: #FFFFFF;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] .stButton > button:active {
            transform: translateX(1px) scale(0.995);
        }

        .hhs-sidebar-divider {
            height: 1px;
            margin: 14px 0;
            background: rgba(255,255,255,0.10);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_router():
    _inject_sidebar_style()

    st.sidebar.markdown(
        """
        <div class="hhs-sidebar-logo">
            <div class="hhs-sidebar-title">HHS-QA</div>
            <div class="hhs-sidebar-subtitle">超图检索增强生成问答系统</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    user_name = st.session_state.get("user_name", "") or "未登录"
    st.sidebar.markdown(
        f"""
        <div class="hhs-user-card">
            <div style="color:#9CA3AF; font-size:12px; margin-bottom:4px;">当前用户</div>
            <div style="font-weight:800; color:#FFFFFF;">{user_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="hhs-nav-label">功能导航</div>', unsafe_allow_html=True)

    current_page = st.session_state.get("current_page", "Dashboard")
    page_keys = {item[0] for item in PAGE_ITEMS}
    if current_page not in page_keys:
        current_page = "Dashboard"
        st.session_state["current_page"] = current_page

    for page_key, label in PAGE_ITEMS:
        if page_key == current_page:
            st.sidebar.markdown(
                f"""
                <div class="hhs-nav-active">
                    <span>{label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if st.sidebar.button(label, key=f"nav_{page_key}", use_container_width=True):
                st.session_state["current_page"] = page_key
                st.rerun()

    st.sidebar.markdown('<div class="hhs-sidebar-divider"></div>', unsafe_allow_html=True)

    if st.sidebar.button("退出系统", key="logout_button", use_container_width=True):
        st.session_state["logged_in"] = False
        st.session_state["demo_mode"] = False
        st.session_state["user_name"] = ""
        st.session_state["last_query_result"] = {}
        st.session_state["current_page"] = "Dashboard"
        st.rerun()

    return st.session_state.get("current_page", "Dashboard")


def route_page(page: str):
    if page == "Dashboard":
        dashboard.render(PATHS)
    elif page == "Document Manager":
        document_manager.render(PATHS)
    elif page == "Knowledge Base":
        knowledge_base.render(PATHS)
    elif page == "Question Answering":
        question_answering.render(PATHS)
    elif page == "Retrieval Visualization":
        retrieval_visualization.render(PATHS)
    elif page == "Settings":
        settings.render(PATHS)
    else:
        dashboard.render(PATHS)


def main():
    init_state()

    if not st.session_state["logged_in"] and not st.session_state["demo_mode"]:
        login_page()
        return

    page = sidebar_router()
    route_page(page)


if __name__ == "__main__":
    main()
