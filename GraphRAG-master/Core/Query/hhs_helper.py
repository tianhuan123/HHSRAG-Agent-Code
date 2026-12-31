import re
from typing import Dict, Any, List

import numpy as np


class HhsHelper:
    # ---- 可选：放在类内部靠近其他常量 helper 的位置 ----
    @staticmethod
    def safe_float(x, default=0.0) -> float:
        try:
            return float(x)
        except Exception:
            return float(default)

    @staticmethod
    def get_record_score(rec: Dict[str, Any]) -> float:
        if not isinstance(rec, dict):
            return 0.0
        try:
            return float(rec.get("final_score", rec.get("score", 0.0)) or 0.0)
        except Exception:
            return 0.0

    @staticmethod
    def first_line(text: str) -> str:
        return str(text or "").split("\n", 1)[0].strip()

    @staticmethod
    def split_sentences_light(text: str) -> List[str]:
        text = str(text or "").strip()
        if not text:
            return []
        parts = re.split(r"(?<=[\.\!\?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def normalize_text(s: str) -> str:
        s = (s or "").strip().lower()
        s = re.sub(r"\s+", " ", s)
        return s
    @staticmethod
    def safe_dict(x) -> Dict[str, Any]:
        return x if isinstance(x, dict) else {}

    @staticmethod
    def safe_list(x) -> List[Any]:
        return list(x) if isinstance(x, (list, tuple, set)) else []


    def _clean_text_inline(self, s: str) -> str:
        s = re.sub(r"\s+", " ", str(s or "")).strip()
        return s


    def _normalize_answer(self, s: str) -> str:
        s = self.normalize_text(s)
        s = s.strip(".,;:!?\"'()[]{}")
        return s


    def _answer_match(self, pred: str, gold_answers: List[str]) -> bool:
        pred_n = self._normalize_answer(pred)
        if not pred_n:
            return False
        for ans in gold_answers or []:
            ans_n = self._normalize_answer(ans)
            if not ans_n:
                continue
            if pred_n == ans_n:
                return True
            if pred_n in ans_n or ans_n in pred_n:
                return True
        return False


    def _chunk_contains_answer(self, chunk_text: str, gold_answers: List[str]) -> bool:
        txt = self.normalize_text(chunk_text)
        if not txt:
            return False
        for ans in gold_answers or []:
            ans_n = self._normalize_answer(ans)
            if ans_n and ans_n in txt:
                return True
        return False

    @staticmethod
    def _safe_get_ctx(ctx, key: str, default=None):
        # 1) attribute
        if hasattr(ctx, key):
            v = getattr(ctx, key)
            return default if v is None else v

        # 2) dict-like containers
        for attr in ("context", "_context", "contexts"):
            if hasattr(ctx, attr):
                d = getattr(ctx, attr)
                if isinstance(d, dict) and key in d:
                    v = d.get(key)
                    return default if v is None else v

        # 3) method
        if hasattr(ctx, "get_context"):
            try:
                v = ctx.get_context(key)
                return default if v is None else v
            except Exception:
                return default

        return default

    @staticmethod
    def _norm_max(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        m = float(x.max()) if x.size else 0.0
        if m > 0:
            return x / (m + 1e-12)
        return x


    def _chunk_contains_subject(self, chunk_text: str, subject: str) -> bool:
        txt = self.normalize_text(chunk_text)
        subj = self.normalize_text(subject)
        if not txt or not subj:
            return False
        return subj in txt


    def _tokenize_subject(self, subject: str) -> List[str]:
        s = self.normalize_text(subject)
        if not s:
            return []
        toks = [x for x in re.split(r"[^a-z0-9]+", s) if x]
        return toks


    def _subject_match_level(self,text: str, subject: str) -> float:
        """
        返回分级 lexical match score：

        1.00 -> full subject exact match
        0.45 -> 所有 subject token 都出现，但不是连续短语
        0.15 -> 只有 surname 命中
        0.05 -> 只有 given-name 命中
        0.00 -> 都不命中
        """
        txt = self.normalize_text(text)
        subj = self.normalize_text(subject)
        if not txt or not subj:
            return 0.0

        # 完整主体短语直接命中
        if subj in txt:
            return 1.0

        subj_tokens = self._tokenize_subject(subject)
        if not subj_tokens:
            return 0.0

        # 通常最后一个 token 视为 surname，第一个视为 given name
        given = subj_tokens[0]
        surname = subj_tokens[-1]

        token_hits = [t for t in subj_tokens if t in txt]

        # 所有 token 都出现
        if len(token_hits) == len(subj_tokens):
            return 0.45

        has_given = given in txt
        has_surname = surname in txt

        if has_surname and not has_given:
            return 0.15

        if has_given and not has_surname:
            return 0.05

        return 0.0


    def _entity_lexical_match_score(self, entity_text: str, subject: str) -> float:
        """
        与 _subject_match_level 保持同口径的 entity lexical 匹配分。
        供 RetrievalRouter / 其它模块直接复用，避免未解析引用。
        """
        return self._subject_match_level(entity_text, subject)

    def entity_lexical_match_score(self, entity_text: str, subject: str) -> float:
        return self._entity_lexical_match_score(entity_text, subject)

    def _normalize_text(self, txt: str) -> str:
        return self.normalize_text(txt)

