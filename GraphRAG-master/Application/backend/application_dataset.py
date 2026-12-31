from pathlib import Path
import json
from typing import Any, Dict, List


class ApplicationDocumentDataset:
    """
    HHS-QA 应用层文档数据集适配器。

    作用：
    - 读取 normalized_documents.json
    - 向 GraphRAG 提供 docs: List[str]
    - 保留原始 records 供前端展示与后续扩展
    """

    def __init__(self, normalized_path: Path):
        self.normalized_path = Path(normalized_path)
        self.records = self._load_records()

    def _load_records(self) -> List[Dict[str, Any]]:
        if not self.normalized_path.exists():
            return []

        try:
            data = json.loads(self.normalized_path.read_text(encoding="utf-8"))
        except Exception:
            return []

        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]

        if isinstance(data, dict):
            return [data]

        return []

    def get_records(self) -> List[Dict[str, Any]]:
        return self.records

    def get_documents(self) -> List[str]:
        docs = []

        for item in self.records:
            title = str(item.get("title", "") or "").strip()
            source_file = str(item.get("source_file", "") or "").strip()
            content = str(item.get("content", "") or "").strip()

            if not content:
                continue

            # 按空行或换行切分，避免整个文件只作为 1 个 doc 进入 GraphRAG
            units = []
            for part in content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                part = part.strip()
                if part:
                    units.append(part)

            for idx, unit in enumerate(units, start=1):
                doc_text = (
                    f"Title: {title}\n"
                    f"Source: {source_file}\n"
                    f"Unit: {idx}\n\n"
                    f"{unit}"
                )
                docs.append(doc_text)

        return docs

    def summary(self) -> Dict[str, Any]:
        docs = self.get_documents()
        return {
            "record_count": len(self.records),
            "document_count": len(docs),
            "source_files": [
                item.get("source_file", "")
                for item in self.records
            ],
        }