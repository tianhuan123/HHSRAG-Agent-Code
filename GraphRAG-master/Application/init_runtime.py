from pathlib import Path
import json
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent

RUNTIME_DIR = PROJECT_ROOT / "runtime"

RUNTIME_SUBDIRS = [
    "uploaded_files",
    "parsed_docs",
    "knowledge_base",
    "graph_cache",
    "vector_index",
    "query_logs",
    "config",
]


DEFAULT_CONFIG = {
    "system_name": "基于超图检索增强生成的智能问答系统V1.0",
    "version": "V1.0",
    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "paths": {
        "uploaded_files": "Application/runtime/uploaded_files",
        "parsed_docs": "Application/runtime/parsed_docs",
        "knowledge_base": "Application/runtime/knowledge_base",
        "graph_cache": "Application/runtime/graph_cache",
        "vector_index": "Application/runtime/vector_index",
        "query_logs": "Application/runtime/query_logs",
        "config": "Application/runtime/config",
    },
    "retrieval": {
        "top_k": 10,
        "enable_routeb": True,
        "enable_qsds": True,
    },
    "embedding": {
        "model_name": "all-MiniLM-L6-v2",
        "embedding_dim": 384,
    },
    "llm": {
        "provider": "openai_compatible",
        "api_base": "http://localhost:8000/v1",
        "model_name": "openai-compatible-model",
    },
}


def init_runtime_dirs() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    for subdir in RUNTIME_SUBDIRS:
        path = RUNTIME_DIR / subdir
        path.mkdir(parents=True, exist_ok=True)

        keep_file = path / ".gitkeep"
        if not keep_file.exists():
            keep_file.write_text("", encoding="utf-8")


def init_default_config() -> None:
    config_path = RUNTIME_DIR / "config" / "system_config.json"

    if not config_path.exists():
        config_path.write_text(
            json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def init_runtime() -> None:
    init_runtime_dirs()
    init_default_config()


if __name__ == "__main__":
    init_runtime()
    print("Runtime directories initialized successfully.")