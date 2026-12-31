from pathlib import Path


class HHSQAPathManager:
    """
    HHS-QA 全局路径管理器。
    所有前端、后端、runtime 路径都从这里统一获取。
    """

    def __init__(self):
        self.application_root = Path(__file__).resolve().parent
        self.project_root = self.application_root.parent

        self.frontend_dir = self.application_root / "frontend"
        self.backend_dir = self.application_root / "backend"
        self.runtime_dir = self.application_root / "runtime"

        self.uploaded_files_dir = self.runtime_dir / "uploaded_files"
        self.parsed_docs_dir = self.runtime_dir / "parsed_docs"
        self.knowledge_base_dir = self.runtime_dir / "knowledge_base"
        self.graph_cache_dir = self.runtime_dir / "graph_cache"
        self.vector_index_dir = self.runtime_dir / "vector_index"
        self.query_logs_dir = self.runtime_dir / "query_logs"
        self.config_dir = self.runtime_dir / "config"

        self.system_config_path = self.config_dir / "system_config.json"
        self.status_path = self.runtime_dir / "status.json"

    def init_dirs(self):
        for path in [
            self.frontend_dir,
            self.backend_dir,
            self.runtime_dir,
            self.uploaded_files_dir,
            self.parsed_docs_dir,
            self.knowledge_base_dir,
            self.graph_cache_dir,
            self.vector_index_dir,
            self.query_logs_dir,
            self.config_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def as_dict(self):
        return {
            "application_root": str(self.application_root),
            "project_root": str(self.project_root),
            "frontend_dir": str(self.frontend_dir),
            "backend_dir": str(self.backend_dir),
            "runtime_dir": str(self.runtime_dir),
            "uploaded_files_dir": str(self.uploaded_files_dir),
            "parsed_docs_dir": str(self.parsed_docs_dir),
            "knowledge_base_dir": str(self.knowledge_base_dir),
            "graph_cache_dir": str(self.graph_cache_dir),
            "vector_index_dir": str(self.vector_index_dir),
            "query_logs_dir": str(self.query_logs_dir),
            "config_dir": str(self.config_dir),
            "system_config_path": str(self.system_config_path),
            "status_path": str(self.status_path),
        }


PATHS = HHSQAPathManager()
PATHS.init_dirs()