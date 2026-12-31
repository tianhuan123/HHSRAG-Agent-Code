from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from Core.Query.hhsq_types import UnifiedSample


class HhsDatasetAdapter:
    """
    把不同数据集原始样本统一映射成 UnifiedSample。
    当前支持：
      - popqa
      - musique
      - hotpotqa
      - multihop_rag
      - quality
    """

    def adapt(self, item: Dict[str, Any], dataset_name: str) -> UnifiedSample:
        dataset_key = self._normalize_dataset_name(dataset_name)
        fn = getattr(self, f"_adapt_{dataset_key}", None)
        if fn is None:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        sample = fn(item or {})
        if not sample.dataset:
            sample.dataset = dataset_key
        if not sample.sample_id:
            sample.sample_id = self._fallback_sample_id(sample)
        return sample

    def _normalize_dataset_name(self, dataset_name: str) -> str:
        name = str(dataset_name or "").strip().lower()
        alias = {
            "popqa": "popqa",
            "musique": "musique",
            "hotpotqa": "hotpotqa",
            "hotpot": "hotpotqa",
            "multihop_rag": "multihop_rag",
            "multihop-rag": "multihop_rag",
            "multihoprag": "multihop_rag",
            "multihop_rag_summary": "multihop_rag_summary",
            "multihop-rag-summary": "multihop_rag_summary",
            "multihopragsummary": "multihop_rag_summary",
            "quality": "quality",
        }
        return alias.get(name, name)

    def _fallback_sample_id(self, sample: UnifiedSample) -> str:
        q = str(sample.question or "").strip()
        if not q:
            return ""
        return f"{sample.dataset}:{abs(hash(q))}"

    def _ensure_list_of_str(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, (list, tuple, set)):
            out: List[str] = []
            for x in value:
                if isinstance(x, dict):
                    txt = str(x.get("text") or x.get("label") or x.get("value") or "").strip()
                else:
                    txt = str(x).strip()
                if txt:
                    out.append(txt)
            return out
        s = str(value).strip()
        return [s] if s else []

    def _first_nonempty(self, item: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
        for k in keys:
            if k in item and item[k] not in (None, "", [], {}):
                return item[k]
        return default

    def _coerce_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, dict):
            return str(value.get("text") or value.get("sentence") or value.get("content") or value.get("value") or "").strip()
        if isinstance(value, (list, tuple)):
            return " ".join(str(x).strip() for x in value if str(x).strip())
        return str(value).strip()

    def _as_context_item(self, raw: Any, idx: int = 0) -> Dict[str, Any]:
        if isinstance(raw, dict):
            item = dict(raw)
            if "id" not in item:
                item["id"] = str(idx)
            if "text" not in item:
                item["text"] = self._coerce_text(raw)
            return item
        return {"id": str(idx), "text": self._coerce_text(raw)}

    def _as_context_list(self, raw: Any) -> List[Dict[str, Any]]:
        if raw is None:
            return []
        if isinstance(raw, list):
            return [self._as_context_item(x, idx=i) for i, x in enumerate(raw)]
        if isinstance(raw, dict):
            # 某些数据会把 title -> sentences 放成 dict
            if all(isinstance(v, list) for v in raw.values()):
                out: List[Dict[str, Any]] = []
                for idx, (title, sents) in enumerate(raw.items()):
                    out.append({
                        "id": str(idx),
                        "title": str(title),
                        "sentences": sents,
                        "text": self._coerce_text(sents),
                    })
                return out
            return [self._as_context_item(raw, idx=0)]
        return [self._as_context_item(raw, idx=0)]

    def _normalize_option_label(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        s = str(value).strip()
        if not s:
            return None
        m = re.match(r"^\(?\s*([A-Za-z])\s*\)?$", s)
        if m:
            return m.group(1).upper()
        if s.isdigit():
            idx = int(s)
            if 0 <= idx <= 25:
                return chr(ord("A") + idx)
        return s.upper()

    def _normalize_options(self, raw: Any) -> List[str]:
        if raw is None:
            return []
        options: List[str] = []
        if isinstance(raw, dict):
            for key, value in sorted(raw.items(), key=lambda kv: str(kv[0])):
                txt = str(value or "").strip()
                txt = re.sub(r"^\(?[A-Da-d]\)?[\.:\-\s]+", "", txt).strip()
                if txt:
                    options.append(txt)
            return options
        if isinstance(raw, list):
            for idx, x in enumerate(raw):
                if isinstance(x, dict):
                    txt = str(x.get("text") or x.get("option") or x.get("value") or x.get("label") or "").strip()
                else:
                    txt = str(x).strip()
                txt = re.sub(r"^\(?[A-Da-d]\)?[\.:\-\s]+", "", txt).strip()
                if txt:
                    options.append(txt)
        return options

    def _extract_inline_mcq_options(self, text: str) -> List[str]:
        q = str(text or "")
        if not q.strip():
            return []
        matches = re.findall(r"(?:^|\n)\s*[A-D][).:]\s+(.+?)(?=(?:\n\s*[A-D][).:]\s+)|$)", q, flags=re.IGNORECASE | re.DOTALL)
        return [re.sub(r"\s+", " ", m).strip() for m in matches if str(m).strip()]

    def _option_text_from_correct_option(self, options: List[str], correct_option: Any) -> List[str]:
        if not options or correct_option is None:
            return []
        label = self._normalize_option_label(correct_option)
        if label and len(label) == 1 and "A" <= label <= "Z":
            idx = ord(label) - ord("A")
            if 0 <= idx < len(options):
                return [options[idx]]
        if str(correct_option).isdigit():
            idx = int(str(correct_option))
            if 0 <= idx < len(options):
                return [options[idx]]
        return []

    def _adapt_popqa(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question"], "")).strip()
        answers = self._ensure_list_of_str(
            self._first_nonempty(item, ["answers", "possible_answers", "answer"], [])
        )
        metadata = {
            "subject": self._first_nonempty(item, ["subject", "subject_entity", "subj"], ""),
            "object": self._first_nonempty(item, ["object", "object_entity", "obj"], ""),
            "relation": self._first_nonempty(item, ["relation", "predicate", "prop"], ""),
            "raw_fields": {
                "prop": item.get("prop"),
                "s_aliases": item.get("s_aliases"),
                "o_aliases": item.get("o_aliases"),
            },
        }
        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["id", "_id"], "")),
            dataset="popqa",
            question=question,
            answers=answers,
            metadata=metadata,
        )

    def _adapt_musique(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question"], "")).strip()
        answers = self._ensure_list_of_str(self._first_nonempty(item, ["answers", "answer"], []))

        paragraphs_raw = self._first_nonempty(item, ["paragraphs", "contexts", "context"], [])
        context: List[Dict[str, Any]] = []
        if isinstance(paragraphs_raw, list):
            for idx, para in enumerate(paragraphs_raw):
                if isinstance(para, dict):
                    title = str(para.get("title") or para.get("paragraph_title") or para.get("id") or idx)
                    text = self._coerce_text(
                        para.get("paragraph_text")
                        or para.get("text")
                        or para.get("context")
                        or para.get("sentences")
                    )
                    rec = dict(para)
                    rec.setdefault("id", str(idx))
                    rec.setdefault("title", title)
                    rec["text"] = text
                    context.append(rec)
                else:
                    context.append({"id": str(idx), "text": self._coerce_text(para)})

        supporting = self._as_context_list(
            self._first_nonempty(item, ["supporting_paragraphs", "supporting_facts"], [])
        )
        if not supporting and context:
            # 某些格式只提供 is_supporting 标记
            supporting = [c for c in context if bool(c.get("is_supporting"))]

        metadata = {
            "decomposition": self._first_nonempty(item, ["question_decomposition", "decomposition", "subquestions"], []),
            "hop_count": self._first_nonempty(item, ["question_hops", "hop_count"], None),
        }
        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["id", "_id"], "")),
            dataset="musique",
            question=question,
            answers=answers,
            context=context,
            supporting_facts=supporting,
            metadata=metadata,
        )

    def _adapt_hotpotqa(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question"], "")).strip()
        answers = self._ensure_list_of_str(self._first_nonempty(item, ["answers", "answer"], []))
        context_raw = self._first_nonempty(item, ["context"], [])
        context: List[Dict[str, Any]] = []

        if isinstance(context_raw, list):
            for idx, entry in enumerate(context_raw):
                if isinstance(entry, list) and len(entry) >= 2:
                    title = str(entry[0])
                    sents = entry[1] if isinstance(entry[1], list) else [entry[1]]
                    context.append({
                        "id": str(idx),
                        "title": title,
                        "text": " ".join(str(x) for x in sents if str(x).strip()),
                        "sentences": sents,
                    })
                elif isinstance(entry, dict):
                    rec = dict(entry)
                    rec.setdefault("id", str(idx))
                    rec.setdefault("text", self._coerce_text(entry))
                    context.append(rec)
                else:
                    context.append({"id": str(idx), "text": self._coerce_text(entry)})
        elif isinstance(context_raw, dict):
            context = self._as_context_list(context_raw)

        supporting: List[Dict[str, Any]] = []
        sf_raw = self._first_nonempty(item, ["supporting_facts"], [])
        if isinstance(sf_raw, list):
            for x in sf_raw:
                if isinstance(x, list) and len(x) >= 2:
                    supporting.append({"title": str(x[0]), "sent_id": x[1]})
                elif isinstance(x, dict):
                    supporting.append(x)

        metadata = {
            "type": self._first_nonempty(item, ["type"], ""),
            "level": self._first_nonempty(item, ["level"], ""),
        }
        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["_id", "id"], "")),
            dataset="hotpotqa",
            question=question,
            answers=answers,
            context=context,
            supporting_facts=supporting,
            metadata=metadata,
        )

    def _adapt_multihop_rag(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question", "query"], "")).strip()
        answers = self._ensure_list_of_str(self._first_nonempty(item, ["answers", "answer", "gold_answers"], []))

        evidence_raw = self._first_nonempty(item, ["evidence", "supporting_evidence", "documents", "context"], [])
        evidence = self._as_context_list(evidence_raw)

        metadata_obj = item.get("metadata", {}) if isinstance(item.get("metadata", {}), dict) else {}
        query_type = self._first_nonempty(item, ["query_type", "type"], "") or metadata_obj.get("query_type") or metadata_obj.get("type")
        decomposition = self._first_nonempty(item, ["question_decomposition", "decomposition", "subquestions"], [])
        answerable = item.get("answerable")
        normalized_answer = " | ".join(answers).strip().lower()

        # 对 null / abstain 类样本打显式标记，避免 adapter 层强行伪造答案
        normalized_qt = str(query_type or "").strip().lower()
        expects_abstain = (
            "null" in normalized_qt
            or bool(item.get("requires_abstain", False))
            or (answerable is False)
            or normalized_answer in {"insufficient information.", "insufficient information", "unknown"}
        )

        metadata = {
            "query_type": query_type,
            "expects_abstain": expects_abstain,
            "answerable": answerable,
            "decomposition": decomposition,
            "metadata": metadata_obj,
        }
        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["id", "_id"], "")),
            dataset="multihop_rag",
            question=question,
            answers=answers,
            evidence=evidence,
            metadata=metadata,
        )

    def _adapt_multihop_rag_summary(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question", "query"], "")).strip()
        answers = self._ensure_list_of_str(self._first_nonempty(item, ["answers", "answer", "gold_answers"], []))
        metadata = {
            "query_type": "summary",
            "expects_abstain": False,
            "answerable": True,
            "metadata": item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {},
        }
        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["id", "_id"], "")),
            dataset="multihop_rag_summary",
            question=question,
            answers=answers,
            evidence=[],
            metadata=metadata,
        )

    def _adapt_quality(self, item: Dict[str, Any]) -> UnifiedSample:
        question = str(self._first_nonempty(item, ["question"], "")).strip()
        options = self._normalize_options(self._first_nonempty(item, ["options", "choices"], []))
        if not options:
            options = self._extract_inline_mcq_options(question)
        correct_option = self._first_nonempty(item, ["correct_option", "answer_idx", "gold_label", "label", "answer"], None)
        article = self._first_nonempty(item, ["article", "document", "context"], "")

        context: List[Dict[str, Any]] = []
        if isinstance(article, list):
            context = self._as_context_list(article)
        else:
            article_text = self._coerce_text(article)
            context = [{"id": "0", "text": article_text}] if article_text else []

        answers: List[str] = []
        gold_text = self._first_nonempty(item, ["gold_label_text", "answer_text", "gold_answer"], None)
        if gold_text not in (None, ""):
            answers = self._ensure_list_of_str(gold_text)
        if not answers:
            answers = self._option_text_from_correct_option(options, correct_option)

        return UnifiedSample(
            sample_id=str(self._first_nonempty(item, ["id", "_id", "question_unique_id"], "")),
            dataset="quality",
            question=question,
            answers=answers,
            options=options,
            correct_option=self._normalize_option_label(correct_option),
            context=context,
            metadata={
                "is_multiple_choice": True,
                "has_options": bool(options),
                "source_correct_option": correct_option,
            },
        )
