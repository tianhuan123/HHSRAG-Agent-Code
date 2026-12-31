from pathlib import Path
from datetime import datetime
import json
import re
from typing import Any, Dict, List


class DocumentNormalizer:
    """
    多类型知识文件标准化器。

    支持：
    - txt
    - json
    - docx

    输出：
    - runtime/parsed_docs/normalized_documents.json
    """

    def __init__(self, upload_dir: Path, output_path: Path):
        self.upload_dir = Path(upload_dir)
        self.output_path = Path(output_path)

    def normalize(self) -> List[Dict[str, Any]]:
        records = []

        files = [
            p for p in self.upload_dir.iterdir()
            if p.is_file() and p.suffix.lower() in [".txt", ".json", ".docx"]
        ]

        for idx, path in enumerate(files, start=1):
            content = self._load_file(path)

            if not content.strip():
                continue

            record = {
                "id": f"doc_{idx:06d}",
                "title": path.stem,
                "content": self._clean_text(content),
                "source_file": path.name,
                "source_type": path.suffix.replace(".", "").lower(),
                "source_path": str(path),
                "metadata": {
                    "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "file_size": path.stat().st_size,
                },
            }

            records.append(record)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return records

    def _load_file(self, path: Path) -> str:
        suffix = path.suffix.lower()

        if suffix == ".txt":
            return self._load_txt(path)

        if suffix == ".json":
            return self._load_json(path)

        if suffix == ".docx":
            return self._load_docx(path)

        return ""

    def _load_txt(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="ignore")

    def _load_json(self, path: Path) -> str:
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return path.read_text(encoding="utf-8", errors="ignore")

        return self._json_to_text(data)

    def _json_to_text(self, data: Any) -> str:
        if isinstance(data, str):
            return data

        if isinstance(data, list):
            texts = []
            for item in data:
                texts.append(self._json_to_text(item))
            return "\n".join([t for t in texts if t.strip()])

        if isinstance(data, dict):
            preferred_keys = [
                "content",
                "text",
                "body",
                "passage",
                "document",
                "paragraph",
                "summary",
                "description",
            ]

            parts = []

            for key in preferred_keys:
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())

            if not parts:
                for key, value in data.items():
                    if isinstance(value, str) and value.strip():
                        parts.append(f"{key}: {value.strip()}")
                    elif isinstance(value, (dict, list)):
                        nested = self._json_to_text(value)
                        if nested.strip():
                            parts.append(nested)

            return "\n".join(parts)

        return str(data)

    def _load_docx(self, path: Path) -> str:
        try:
            import docx
            doc = docx.Document(str(path))
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            return "\n".join(paragraphs)
        except Exception:
            return ""

    def _clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()