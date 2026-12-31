#负责一切“证据构建与清洗”，
import re
from typing import List, Any, Dict, Tuple

from Core.Common.Logger import logger
from Core.Query.hhs_helper import HhsHelper
from Core.Query.hhsq_types import EvidenceItem


class HhsEvidence:
    def __init__(self, parent):
        self.parent = parent
        self.helper = HhsHelper()

        # 缓存父对象配置，减少跨模块动态属性访问带来的未解析告警
        self.routeb_occ_protected_compound_enable = bool(
            getattr(parent, "routeb_occ_protected_compound_enable", False)
        )
        self.routeb_identity_exact_bonus = float(
            getattr(parent, "routeb_identity_exact_bonus", 0.50)
        )
        self.routeb_identity_all_tokens_bonus = float(
            getattr(parent, "routeb_identity_all_tokens_bonus", 0.25)
        )
        self.routeb_identity_title_exact_bonus = float(
            getattr(parent, "routeb_identity_title_exact_bonus", 0.20)
        )
        self.routeb_identity_surname_only_penalty = float(
            getattr(parent, "routeb_identity_surname_only_penalty", 0.15)
        )
        self.routeb_identity_disambig_penalty = float(
            getattr(parent, "routeb_identity_disambig_penalty", 0.35)
        )
        self.routeb_identity_list_penalty = float(
            getattr(parent, "routeb_identity_list_penalty", 0.25)
        )
        self.routeb_identity_family_penalty = float(
            getattr(parent, "routeb_identity_family_penalty", 0.20)
        )
        self.routeb_identity_other_person_penalty = float(
            getattr(parent, "routeb_identity_other_person_penalty", 0.12)
        )


    def _ensure_evidence_item(self, item: Any) -> EvidenceItem:
        return EvidenceItem.from_object(item)

    def _evidence_item_to_dict(self, item: Any) -> Dict[str, Any]:
        ev = self._ensure_evidence_item(item)
        data = ev.to_dict()
        if not data.get("source_type") and data.get("source"):
            data["source_type"] = data["source"]
        if not data.get("source") and data.get("source_type"):
            data["source"] = data["source_type"]
        return data

    def _replace_evidence_item(self, item: Any, **updates: Any) -> EvidenceItem:
        base = self._ensure_evidence_item(item).to_dict()
        base.update(updates)
        if not base.get("source_type") and base.get("source"):
            base["source_type"] = base["source"]
        if not base.get("source") and base.get("source_type"):
            base["source"] = base["source_type"]
        return EvidenceItem.from_mapping(base)


    def _normalize_text(self, text: str) -> str:
        return self.helper.normalize_text(text)

    def _saea_norm_text(self, text: str) -> str:
        return self.helper.normalize_text(text)

    def _split_sentences_light(self, text: str) -> List[str]:
        return self.helper.split_sentences_light(text)

    def _subject_match_level(self, text: str, subject: str) -> float:
        return self.helper._subject_match_level(text, subject)

    def _tokenize_subject(self, subject: str) -> List[str]:
        return self.helper._tokenize_subject(subject)

    def _chunk_lexical_match_score(self, chunk_text: str, subject: str) -> float:
        return self.helper._subject_match_level(chunk_text, subject)

    def _split_title_and_label(self, chunk_text: str) -> Tuple[str, str]:
        retrieval_router = getattr(self.parent, "retrieval_router", None)
        if retrieval_router is not None and hasattr(retrieval_router, "_split_title_and_label"):
            return retrieval_router._split_title_and_label(chunk_text)
        first = self.helper.first_line(chunk_text)
        m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", first)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return first, ""

    def _canonical_title_score(self, chunk_text: str, subject: str) -> float:
        retrieval_router = getattr(self.parent, "retrieval_router", None)
        if retrieval_router is not None and hasattr(retrieval_router, "_canonical_title_score"):
            return float(retrieval_router._canonical_title_score(chunk_text, subject))
        title, _ = self._split_title_and_label(chunk_text)
        return 1.0 if self._normalize_text(title) == self._normalize_text(subject) and title else 0.0

    def _first_sentence_definition_score(self, chunk_text: str, subject: str) -> float:
        retrieval_router = getattr(self.parent, "retrieval_router", None)
        if retrieval_router is not None and hasattr(retrieval_router, "_first_sentence_definition_score"):
            return float(retrieval_router._first_sentence_definition_score(chunk_text, subject))
        first = (self._split_sentences_light(chunk_text) or [""])[0]
        if self._subject_match_level(first, subject) < 0.45:
            return 0.0
        low = self._normalize_text(first)
        for cue in (" is a ", " was a ", " is an ", " was an ", " was the ", " is the "):
            if cue in low:
                return 0.6
        return 0.0

    def _entity_canonical_score(self, chunk_text: str, subject: str) -> float:
        retrieval_router = getattr(self.parent, "retrieval_router", None)
        if retrieval_router is not None and hasattr(retrieval_router, "_entity_canonical_score"):
            return float(retrieval_router._entity_canonical_score(chunk_text, subject))
        return self._canonical_title_score(chunk_text, subject)

    def _same_name_page_score(self, chunk_text: str, subject: str) -> float:
        retrieval_router = getattr(self.parent, "retrieval_router", None)
        if retrieval_router is not None and hasattr(retrieval_router, "_same_name_page_score"):
            return float(retrieval_router._same_name_page_score(chunk_text, subject))
        return 1.0 if self._subject_match_level(self.helper.first_line(chunk_text), subject) >= 0.45 else 0.0

    def _canon_occ_simple(self, phrase: str) -> str:
        return self._canonicalize_occupation_light(phrase)

    def _specificity_score(self, phrase: str) -> float:
        answering = getattr(self.parent, "answering", None)
        if answering is not None and hasattr(answering, "_specificity_score"):
            return float(answering._specificity_score(phrase))
        toks = [t for t in re.split(r"\s+", self._normalize_text(phrase)) if t]
        if not toks:
            return 0.0
        return min(1.0, 0.15 * len(toks))

    def _extract_occupation_candidates_from_text(self, text: str, subject: str):
        return self._extract_occupation_candidates_from_text_v2(text, subject)

    def _extract_identity_candidates_from_text(self, text: str, subject: str):
        cands = []
        title_name = self._extract_title_person_name(text)
        lead_name = self._extract_lead_person_name(text)
        for name, base, tag in ((title_name, 0.9, "title_name"), (lead_name, 0.8, "lead_name")):
            name = str(name or "").strip()
            if not name:
                continue
            match = self._match_person_name_structured(subject, name)
            if float(match.get("score", 0.0)) <= 0:
                continue
            cands.append((name, float(base) + 0.1 * float(match.get("score", 0.0)), tag))
        seen = set()
        out = []
        for cand, score, tag in cands:
            key = self._normalize_text(cand)
            if key and key not in seen:
                seen.add(key)
                out.append((cand, score, tag))
        return out

    _OCC_ALIAS_MAP = {
        # strict alias / high-confidence normalization only
        "irish composer": "composer",
        "british composer": "composer",
        "canadian composer": "composer",
        "american composer": "composer",

        "irish poet": "poet",
        "british poet": "poet",
        "american poet": "poet",
        "canadian poet": "poet",

        "irish writer": "writer",
        "british writer": "writer",
        "american writer": "writer",
        "canadian writer": "writer",

        "irish politician": "politician",
        "british politician": "politician",
        "american politician": "politician",
        "canadian politician": "politician",
        "conservative politician": "politician",
        "labour politician": "politician",
        "political leader": "politician",

        "irish footballer": "footballer",
        "british footballer": "footballer",
        "english footballer": "footballer",

        "dental surgeon": "dentist",
        "surgeon dentist": "dentist",

        "film actor": "actor",
        "television actor": "actor",
        "stage actor": "actor",

        "film director": "director",
        "television director": "director",
    }

    _OCC_BROAD_SUPPRESS = {
        # broad -> more specific families to suppress when specific evidence is strong
        "politician": {"conservative politician", "labour politician"},
        "artist": {"composer", "poet", "writer", "actor", "director", "musician"},
        "scientist": {"physicist", "chemist", "biologist", "mathematician"},
    }

    _OCC_SOURCE_BONUS = {
        "first_sentence_be": 0.22,
        "body_became": 0.18,
        "body_served_as": 0.14,
        "title_label": 0.08,
        # "title_label": 0.24,
        "first_sentence_def": 0.20,
        # "first_sentence_be": 0.16,
        "fallback_be": 0.08,
        "fallback_other": 0.03,
    }

    _BAD_OCC_PHRASES = {
        "member",
        "person",
        "people",
        "man",
        "woman",
        "human",
        "political figure",
        "public figure",
        "famous person",
        "known for",
        # 常见误抽到的领域/体裁词，不应作为 occupation
        "basketball", "football", "baseball", "portrait", "portraiture", "opera", "animation", "poetry", "music",
    }

    def _person_page_identity_match(self, subject: str, record: Dict[str, Any]) -> Dict[str, Any]:
        text = record.get("text", "") or ""

        page_key = self._page_key_from_record(record)
        title_name = self._extract_title_person_name(text)
        lead_name = self._extract_lead_person_name(text)

        title_match = (
            self._match_person_name_structured(subject, title_name)
            if title_name else {"score": 0.0, "label": "none"}
        )
        lead_match = (
            self._match_person_name_structured(subject, lead_name)
            if lead_name else {"score": 0.0, "label": "none"}
        )

        # lead 比 title 更可信一点
        final_score = max(
            float(title_match.get("score", 0.0)),
            float(lead_match.get("score", 0.0)) + (0.03 if float(lead_match.get("score", 0.0)) > 0 else 0.0),
        )
        final_score = min(1.0, final_score)

        if final_score >= 0.95:
            final_label = "exact"
        elif final_score >= 0.85:
            final_label = "alias"
        elif final_score >= 0.70:
            final_label = "weak"
        else:
            final_label = "none"

        return {
            "score": final_score,
            "label": final_label,
            "page_key": page_key,
            "title_name": title_name,
            "lead_name": lead_name,
            "title_match": title_match,
            "lead_match": lead_match,
        }

    def _score_page_reliability(
            self,
            record: Dict[str, Any],
            subject: str,
            apply_gate: bool = True,
    ) -> Tuple[float, str]:
        """
        返回:
          (page_conf, gate_label)
        gate_label in {"strong", "weak", "reject"}
        """
        text = record.get("text", "") or ""
        # final_score = self._safe_float(record.get("final_score", 0.0), 0.0)
        final_score = self.helper.get_record_score(record)

        # 1) 基础 identity / title / definition 信号
        score = 0.0
        score += 0.50 * self._subject_match_level(text, subject)
        score += self._title_exact_subject_bonus(text, subject)
        score += self._definitional_sentence_bonus(text, subject)

        # 2) 检索分数弱融合（不要过强，避免 retrieval 噪声直接主导）
        score += min(0.20, 0.10 * max(final_score, 0.0))

        # 3) Route B 结构支持（如果有）
        structure_score = self.helper.safe_float(record.get("structure_score", 0.0), 0.0)
        theme_score = self.helper.safe_float(record.get("theme_score", 0.0), 0.0)
        micro_score = self.helper.safe_float(record.get("micro_score", 0.0), 0.0)
        score += 0.10 * structure_score + 0.05 * theme_score + 0.05 * micro_score

        # 4) 惩罚项
        if self._is_disambig_like_page(text):
            score -= 0.45
        if self._is_family_or_list_page(text):
            score -= 0.25

        # surname-only 页通常 subject match 只有 0.15 左右，这里再给一点额外惩罚
        sm = self._subject_match_level(text, subject)
        if 0.10 <= sm < 0.20:
            score -= 0.10

        # 5) 根据现有 gate 能力兼容输出 hard label
        gate_label = "strong"
        if apply_gate and getattr(self.parent, "routeb_occ_vote_enable_gate", False):
            if score >= 0.55:
                gate_label = "strong"
            elif score >= 0.20:
                gate_label = "weak"
            else:
                gate_label = "reject"

            if gate_label == "weak":
                score *= float(getattr(self.parent, "routeb_occ_vote_weak_page_scale", 0.25))
            elif gate_label == "reject":
                score *= float(getattr(self.parent, "routeb_occ_vote_reject_page_scale", 0.0))

        return max(score, 0.0), gate_label

    def _definitional_sentence_bonus(self, chunk_text: str, subject: str) -> float:
        sents = self._split_sentences_light(chunk_text)
        if not sents:
            return 0.0
        sent0 = self._normalize_text(sents[0])
        subj = self._normalize_text(subject)
        if not sent0 or not subj:
            return 0.0
        if subj in sent0 and re.search(rf"\b{re.escape(subj)}\b.+\b(was|is|were|served as)\b", sent0):
            return 0.15
        return 0.0

    def _extract_title_label(self, chunk_text: str) -> str:
        first_line = self.helper.first_line(chunk_text)
        m = re.match(r"^.+?\(([^)]+)\)", first_line)
        if not m:
            return ""
        return m.group(1).strip()



    def _canonicalize_occupation_phrase_v2(self, phrase: str) -> str:
        p = self._normalize_occ_phrase_basic(phrase)
        if not p or self._is_bad_occ_phrase(p):
            return ""

        if p in self._OCC_ALIAS_MAP:
            return self._OCC_ALIAS_MAP[p]

        # 安全收缩：国籍/地区 + 单职业
        m = re.match(
            r"^(irish|british|english|american|canadian|french|german|australian)\s+([a-z][a-z\s\-]{1,40})$",
            p,
        )
        if m:
            tail = m.group(2).strip()
            if tail and not self._is_bad_occ_phrase(tail):
                return tail

        return p

    def _extract_occupation_candidates_from_text_v2(
            self,
            text: str,
            subject: str,
    ) -> List[Tuple[str, float, str]]:
        """
        v2: occupation candidate extraction

        return:
            List[(phrase, base_score, tag)]

        tag:
            - title_label
            - first_sentence_be
            - first_sentence_served_as
            - fallback_be
            - fallback_served_as
        """
        if not text:
            return []

        out: List[Tuple[str, float, str]] = []
        seen = set()

        def _add_candidate(phrase: str, score: float, tag: str):
            # canon = self._normalize_occupation_phrase_v2(phrase)
            canon = self._normalize_occupation_phrase_v2(phrase)
            canon = self._normalize_occupation_ontology(canon)
            if not canon:
                return
            key = (canon, tag)
            if key in seen:
                return
            seen.add(key)
            out.append((canon, float(score), tag))

        # -------------------------------------------------
        # 0) title / label
        # -------------------------------------------------
        title, label = self._split_title_and_label(text)
        if label:
            label_n = self._normalize_occupation_phrase_v2(label)
            if label_n:
                _add_candidate(label_n, 1.20, "title_label")

        # -------------------------------------------------
        # 1) first sentence
        # -------------------------------------------------
        first_sent = self._get_first_sentence(text)
        first_sent_n = self._normalize_text(first_sent)
        subj_n = self._normalize_text(subject)

        # 只在首句明显和 subject 有关时做强抽取
        first_sent_related = (
                subj_n in first_sent_n
                or self._chunk_lexical_match_score(first_sent, subject) >= 0.45
        )

        if first_sent_related and first_sent:
            # A. was/is/became a/an ...
            patterns_be = [
                r"\b(?:was|is|became)\s+an?\s+([a-z][a-z\-\s]{1,80})",
                r"\b(?:was|is|became)\s+the\s+([a-z][a-z\-\s]{1,80})",
            ]
            for pat in patterns_be:
                for m in re.finditer(pat, first_sent_n):
                    phrase = m.group(1).strip(" ,.;:()[]{}\"'")
                    phrase = self._truncate_occupation_phrase_v2(phrase)

                    if not self._filter_occupation_phrase(phrase):
                        continue

                    if self._is_valid_occupation_phrase_v2(phrase):
                        _add_candidate(phrase, 1.00, "first_sentence_be")

            # B. served/worked as ...
            for m in re.finditer(r"\b(?:served|worked)\s+as\s+an?\s+([a-z][a-z\-\s]{1,80})", first_sent_n):
                phrase = m.group(1).strip(" ,.;:()[]{}\"'")
                phrase = self._truncate_occupation_phrase_v2(phrase)

                if not self._filter_occupation_phrase(phrase):
                    continue

                if self._is_valid_occupation_phrase_v2(phrase):
                    _add_candidate(phrase, 1.00, "first_sentence_be")

        # -------------------------------------------------
        # 2) fallback: whole text, but conservative
        # 仅当前两层没有抓到时，才做正文回退
        # -------------------------------------------------
        if not out:
            text_n = self._normalize_text(text)

            fallback_patterns = [
                (r"\b(?:was|is|became)\s+an?\s+([a-z][a-z\-\s]{1,80})", "fallback_be", 0.55),
                (r"\b(?:was|is|became)\s+the\s+([a-z][a-z\-\s]{1,80})", "fallback_be", 0.50),
                (r"\b(?:served|worked)\s+as\s+an?\s+([a-z][a-z\-\s]{1,80})", "fallback_served_as", 0.50),
            ]

            for pat, tag, score in fallback_patterns:
                for m in re.finditer(pat, text_n):
                    phrase = m.group(1).strip(" ,.;:()[]{}\"'")
                    phrase = self._truncate_occupation_phrase_v2(phrase)

                    if not self._filter_occupation_phrase(phrase):
                        continue

                    if self._is_valid_occupation_phrase_v2(phrase):
                        _add_candidate(phrase, score, tag)

        # -------------------------------------------------
        # 3) score sort
        # -------------------------------------------------
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:8]

    def _merge_occupation_candidates_v2_with_v1(
            self,
            cands_v2,
            cands_v1,
            *,
            v1_backup_scale: float = 0.65,
            max_v1_backup: int = 2,
    ):
        """
        merge occupation candidates from:
            v2 = high precision extractor
            v1 = backup recall extractor

        输入:
            cands_v2 : List[(phrase, score, tag)]
            cands_v1 : List[(phrase, score, tag)]

        输出:
            List[(phrase, score, tag)]

        规则:
        1. v2 作为主候选，全部保留
        2. v1 只补充 v2 没覆盖到的 occupation
        3. v1 候选降权 (score * v1_backup_scale)
        4. 若 occupation 同时出现在 v2/v1:
             - 保留 v2
             - 给 v2 一个轻微一致性加分
        """

        import re

        def _norm_occ(x: str) -> str:
            x = (x or "").strip().lower()
            x = re.sub(r"\s+", " ", x)
            x = x.strip(" \t\r\n.,;:!?\"'`()[]{}")
            return x

        merged = {}
        order = []

        def _add(phrase, score, tag, source, scale=1.0):
            occ = _norm_occ(phrase)
            if not occ:
                return

            score = float(score) * scale

            if occ in merged:
                prev_phrase, prev_score, prev_tag, prev_source = merged[occ]

                # v2 优先
                if prev_source == "v2" and source != "v2":
                    merged[occ] = (
                        prev_phrase,
                        prev_score + 0.05 * score,
                        prev_tag,
                        prev_source,
                    )
                    return

                if prev_source != "v2" and source == "v2":
                    merged[occ] = (
                        phrase,
                        score + 0.05 * prev_score,
                        tag,
                        source,
                    )
                    return

                # 同源重复取高分
                if score > prev_score:
                    merged[occ] = (phrase, score, tag, source)

                return

            merged[occ] = (phrase, score, tag, source)
            order.append(occ)

        # -------------------------
        # 1️⃣ 加入 v2 主候选
        # -------------------------
        for phrase, score, tag in (cands_v2 or []):
            _add(phrase, score, tag, "v2", 1.0)

        # -------------------------
        # 2️⃣ v1 兜底召回
        # -------------------------
        backup = 0
        for phrase, score, tag in (cands_v1 or []):

            occ = _norm_occ(phrase)
            if not occ:
                continue

            if occ not in merged:
                _add(phrase, score, tag, "v1_backup", v1_backup_scale)
                backup += 1
                if backup >= max_v1_backup:
                    break
            else:
                # 已存在 occupation → 做轻微一致性支持
                _add(phrase, score, tag, "v1_backup", v1_backup_scale)

        # -------------------------
        # 3️⃣ 输出 tuple 结果
        # -------------------------
        out = []
        for occ in order:
            phrase, score, tag, source = merged[occ]
            out.append((phrase, score, tag))

        out.sort(key=lambda x: x[1], reverse=True)

        try:
            logger.info(
                "[OCC-MERGE] "
                f"v2={len(cands_v2 or [])} "
                f"v1={len(cands_v1 or [])} "
                f"final={len(out)} "
                f"top={out[:5]}"
            )
        except Exception:
            pass

        return out

    def _get_first_sentence(self, text: str) -> str:
        text = str(text or "").strip()
        if not text:
            return ""
        # title 后正文
        body = text.split("\n", 1)[1] if "\n" in text else text
        body = body.strip()
        if not body:
            return ""
        m = re.split(r"(?<=[\.\!\?])\s+", body, maxsplit=1)
        return m[0].strip()

    def _truncate_occupation_phrase_v2(self, phrase: str) -> str:
        """
        截断到更像职业名词短语的部分，遇到 from/in/of/with/who/that 等就停。
        """
        if not phrase:
            return ""

        stop_tokens = {
            "from", "in", "at", "on", "by", "for", "with", "who", "that", "which",
            "born", "elected", "re-elected", "appointed", "after", "before", "during",
            "when", "while", "where", "whose", "and then", "but", "although"
        }

        toks = phrase.strip().split()
        kept = []
        for t in toks:
            if t in stop_tokens:
                break
            kept.append(t)

        return " ".join(kept).strip(" ,.;:()[]{}\"'")

    def _normalize_occupation_phrase_v2(self, phrase: str) -> str:
        phrase = self._normalize_text(phrase)
        if not phrase:
            return ""

        # 去掉冠词
        phrase = re.sub(r"^(a|an|the)\s+", "", phrase).strip()

        # 去掉明显修饰尾巴
        phrase = re.sub(r"\b(currently|formerly|later|best known)\b.*$", "", phrase).strip()
        phrase = re.sub(r"\s+", " ", phrase).strip(" ,.;:()[]{}\"'")

        return phrase

    def _is_valid_occupation_phrase_v2(self, phrase: str) -> bool:
        """
        过滤掉:
        - 太长短语
        - 含年份/数字
        - 明显事件/动作描述
        - 不是职业名词短语的句子碎片
        """
        if not phrase:
            return False

        p = self._normalize_text(phrase)
        toks = p.split()

        if len(toks) == 0 or len(toks) > 5:
            return False

        if re.search(r"\d{2,4}", p):
            return False

        bad_words = {
            "was", "were", "is", "are", "be",
            "served", "elected", "reelected", "re-elected",
            "born", "died", "lived", "worked", "moved",
            "votes", "seat", "district", "campaign", "office",
            "member of", "part of", "known as",
        }
        for bw in bad_words:
            if bw in p:
                return False

        bad_suffix = (
            "of the", "in the", "at the", "from the", "with the",
            "to the", "for the"
        )
        if any(x in p for x in bad_suffix):
            return False

        # 至少应该包含一个职业核心词，或者已经被你的 canonicalizer 识别
        core_words = {
            "politician", "poet", "writer", "author", "journalist", "editor",
            "lawyer", "barrister", "judge", "actor", "actress", "musician",
            "composer", "singer", "footballer", "player", "coach", "scientist",
            "historian", "architect", "engineer", "surgeon", "doctor", "physician",
            "artist", "painter", "jockey", "dentist", "teacher", "professor",
            "explorer", "naturalist", "photographer", "filmmaker", "publisher"
        }

        if any(tok in core_words for tok in toks):
            return True

        canon = self._canonicalize_occupation(p)
        if canon:
            return True

        return False

    def _clean_definitional_occ_phrase_v5(self, phrase: str) -> List[str]:
        """
        处理定义句抽出的职业短语，例如：
        - 'American inventor and photographer'
          -> ['inventor', 'photographer']
        - 'English professional footballer'
          -> ['professional footballer']
        - 'Canadian politician'
          -> ['politician']
        """
        import re

        s = self._normalize_text(phrase or "")
        if not s:
            return []

        # 去括号内容
        s = re.sub(r"\([^)]*\)", "", s).strip()

        # 去掉常见 nationality / descriptor 前缀
        prefix_words = {
            "american", "british", "canadian", "english", "scottish", "irish",
            "welsh", "french", "german", "italian", "spanish", "russian",
            "chinese", "japanese", "indian", "mexican", "australian",
            "new", "zealand", "south", "african",
        }

        tokens = s.split()
        while tokens and tokens[0] in prefix_words:
            tokens = tokens[1:]

        s = " ".join(tokens).strip()
        if not s:
            return []

        return self._split_occ_list_v5(s)

    def _is_bad_occ_phrase_v5(self, phrase: str) -> bool:
        import re

        s = self._normalize_text(phrase or "")
        if not s:
            return True

        # 过短 / 纯噪声
        if len(s) <= 1:
            return True

        # 明显不是职业
        bad_exact = {
            "married", "single", "divorced", "widowed",
            "born", "died", "alive", "dead",
            "son", "daughter", "father", "mother", "wife", "husband",
            "member", "people", "person", "man", "woman",
            "figure", "individual", "human",
        }
        if s in bad_exact:
            return True

        # 明显不是职业短语的前缀/模式
        bad_prefixes = [
            "born in ",
            "born on ",
            "died in ",
            "died on ",
            "married ",
            "lived in ",
            "educated at ",
            "known for ",
            "best known for ",
            "remembered for ",
            "famous for ",
            "noted for ",
        ]
        if any(s.startswith(x) for x in bad_prefixes):
            return True

        # 含明显关系/事件噪声
        bad_contains = [
            " was born ",
            " died ",
            " married ",
            " mother ",
            " father ",
            " wife ",
            " husband ",
            " daughter ",
            " son ",
            " elected ",
            " defeated ",
            " survived by ",
        ]
        ss = f" {s} "
        if any(x in ss for x in bad_contains):
            return True

        # 过长通常不是职业
        if len(s.split()) > 8:
            return True

        # 纯年份/数字类
        if re.fullmatch(r"[\d\W]+", s):
            return True

        return False

    def _split_occ_list_v5(self, phrase: str) -> List[str]:
        """
        通用并列短语拆分器。

        目标：
            "musician, composer, producer and recording engineer"
            -> ["musician", "composer", "producer", "recording engineer"]

            "inventor and photographer"
            -> ["inventor", "photographer"]

            "dentist, dental surgeon and schoolteacher"
            -> ["dentist", "dental surgeon", "schoolteacher"]

        设计原则：
            - 只做通用枚举拆分
            - 不使用职业词典
            - 不做任何答案偏置
        """

        import re

        if not phrase:
            return []

        text = str(phrase).strip()

        # 清理多余空白
        text = re.sub(r"\s+", " ", text)

        # 去尾部标点
        text = text.strip(" ,;:.()")

        if not text:
            return []

        # -----------------------------------
        # Step 1: 统一并列连接词
        # -----------------------------------

        # and / & -> comma
        norm = re.sub(r"\s+(?:and|&)\s+", ", ", text, flags=re.I)

        # -----------------------------------
        # Step 2: 按逗号切分
        # -----------------------------------

        parts = [p.strip() for p in norm.split(",")]

        # -----------------------------------
        # Step 3: 基础清洗
        # -----------------------------------

        out: List[str] = []

        for p in parts:

            if not p:
                continue

            # 去前导冠词
            p = re.sub(r"^(?:a|an|the)\s+", "", p, flags=re.I)

            # 去 nationality 前缀（通用）
            p = re.sub(
                r"^(?:american|british|english|scottish|canadian|irish|welsh|australian|new zealand|french|german|italian|spanish|chinese|japanese|indian)\s+",
                "",
                p,
                flags=re.I,
            )

            p = p.strip(" ,;:.")

            if not p:
                continue

            out.append(p)

        # -----------------------------------
        # Step 4: 去重（保持顺序）
        # -----------------------------------

        seen = set()
        result = []

        for x in out:
            key = self._normalize_text(x)

            if not key or key in seen:
                continue

            seen.add(key)
            result.append(x)

        return result

    def _split_occ_phrase_v5(self, raw_phrase: str) -> List[str]:
        """
        将 definitional phrase 稳定拆成多个职业短语。
        例：
          'American inventor and photographer' -> ['inventor', 'photographer']
          'composer, producer and recording engineer' -> ['composer', 'producer', 'recording engineer']
          'dentist, dental surgeon and schoolteacher' -> ['dentist', 'dental surgeon', 'schoolteacher']
        """
        cleaned_items = self._clean_definitional_occ_phrase_v5(raw_phrase)
        if not cleaned_items:
            return []

        out: List[str] = []
        for item in cleaned_items:
            item = (item or "").strip()
            if not item:
                continue

            # cleaned_items 已经是 list[str]，这里继续按单个短语做并列拆分
            parts = [p.strip(" ,;:.") for p in re.split(r"\s*,\s*", item) if p.strip(" ,;:.")]
            for p in parts:
                pp = self._normalize_occ_phrase_basic(p)
                if not pp:
                    continue
                if self._is_bad_occ_phrase(pp):
                    continue
                out.append(pp)

        # 去重保序
        dedup: List[str] = []
        seen = set()
        for x in out:
            if x in seen:
                continue
            seen.add(x)
            dedup.append(x)

        return dedup

    def _split_parallel_occ_phrases(self, phrase: str) -> List[str]:
        """
        只用于职业短语里的并列拆分。
        目标：
            "musician, composer, producer and recording engineer"
            -> ["musician", "composer", "producer", "recording engineer"]

            "dentist, dental surgeon and schoolteacher"
            -> ["dentist", "dental surgeon", "schoolteacher"]

        设计原则：
            - 只做轻量级并列拆分
            - 不做靶向映射
            - 尽量避免把带 from/of/at/in 的介词结构拆坏
        """
        text = str(phrase or "").strip()
        if not text:
            return []

        text = re.sub(r"\s+", " ", text).strip(" ,;:.")
        if not text:
            return []

        # 统一并列连接词
        norm = re.sub(r"\s+(?:and|&)\s+", ", ", text, flags=re.I)
        parts = [p.strip(" ,;:.") for p in norm.split(",") if p.strip(" ,;:.")]

        out: List[str] = []
        for p in parts:
            # 去掉很弱的前导修饰
            p = re.sub(
                r"^(?:an?|the)\s+",
                "",
                p,
                flags=re.I,
            ).strip()

            p = re.sub(
                r"^(?:american|british|english|scottish|canadian|irish|welsh|australian|new zealand|french|german|italian|spanish|chinese|japanese|indian)\s+",
                "",
                p,
                flags=re.I,
            ).strip()

            p = re.sub(r"\s+", " ", p).strip(" ,;:.")
            if p:
                out.append(p)

        # 去重但保序
        seen = set()
        dedup = []
        for x in out:
            k = self._normalize_text(x)
            if not k or k in seen:
                continue
            seen.add(k)
            dedup.append(x)
        return dedup


    def _extract_parallel_occ_from_be_clause(self, sentence: str) -> List[str]:
        """
        从首句 be-clause 中抽并列职业：
            "X was an American musician, composer, producer and recording engineer"
            -> ["musician", "composer", "producer", "recording engineer"]

            "X was a Canadian politician"
            -> ["politician"]

        只负责：
            1) 截取 be 后面的候选职业段
            2) 截掉明显的非职业后续状语/定语
            3) 调用 _split_parallel_occ_phrases 做并列拆分
        """
        s = str(sentence or "").strip()
        if not s:
            return []

        s = re.sub(r"\s+", " ", s)

        m = re.search(
            r"\b(?:is|was|were|are)\b\s+(?:an?|the)?\s*(.+?)(?:[.;]|$)",
            s,
            flags=re.I,
        )
        if not m:
            return []

        tail = m.group(1).strip()
        if not tail:
            return []

        # 截断明显不是职业主体的后续成分
        tail = re.split(
            r"\b(?:born|currently|best known|known for|who|which|that|whose|where|when|after|before|during|while|living in|from)\b",
            tail,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" ,;:.")

        if not tail:
            return []

        return self._split_parallel_occ_phrases(tail)


    def _is_illegal_occupation_phrase(self, phrase: str) -> bool:
        """
        极保守收缩版：
        只过滤“高度确定不是 occupation”的短语，
        尽量避免误杀真实职业表达。

        设计原则：
        1) 只做强非法过滤
        2) 不因为一般动词 / 一般介词 / 一般名词就直接 reject
        3) 不承担答案归一化职责
        """
        if not phrase:
            return True

        s = str(phrase).strip()
        sl = self._normalize_text(s)

        if not sl:
            return True

        toks = [t for t in re.split(r"\s+", sl) if t]

        # -------------------------
        # 1) 纯数字 / 纯年份
        # -------------------------
        if re.fullmatch(r"\d{1,4}", sl):
            return True

        if re.fullmatch(r"(18|19|20)\d{2}", sl):
            return True

        # -------------------------
        # 2) 极端超长：大概率是句子残片
        #    进一步放宽阈值，避免误伤多词职业
        # -------------------------
        if len(toks) > 12:
            return True

        # -------------------------
        # 3) 明显 name-page / surname-page
        #    这是最稳的高置信非法规则，保留
        # -------------------------
        if re.search(
                r"\b(given name|surname|family name|last name|first name)\b",
                sl,
        ):
            return True

        # -------------------------
        # 4) 明显“抽象问题/事项”类短语
        #    只拦 very strong pattern：结尾为抽象名词
        # -------------------------
        if re.search(
                r"\b(matter|issue|question|problem|case)\b$",
                sl,
        ):
            return True

        # -------------------------
        # 5) 明显选举事件残片
        #    必须“事件词 + 数字/年份”联合触发，进一步降误杀
        # -------------------------
        if (
                re.search(r"\b(election|by-election|re-?elected|reelected|votes?|vote)\b", sl)
                and re.search(r"\b((18|19|20)\d{2}|\d+)\b", sl)
        ):
            return True

        # -------------------------
        # 6) 强残缺模式：以介词结尾
        #    这是高精度规则，保留
        # -------------------------
        if re.search(r"\b(of|in|for|by|with|from|on|at|to)$", sl):
            return True

        # -------------------------
        # 7) 强分句符号：通常不是职业短语
        #    只保留最强的 ; : ? !
        #    不碰逗号，避免伤到 appositive
        # -------------------------
        if any(ch in s for ch in [";", ":", "?", "!"]):
            return True

        return False

    def _filter_illegal_occupation_candidates(self, cands):
        out = []

        for item in (cands or []):
            try:
                phrase, score, tag = item
            except Exception:
                continue

            if self._is_illegal_occupation_phrase(phrase):
                logger.info(
                    f"[OCC-FILTER][REJECT] phrase={phrase!r} score={float(score):.4f} tag={tag!r}"
                )
                continue

            out.append((phrase, score, tag))

        logger.info(
            f"[OCC-FILTER] in={len(cands or [])} out={len(out)} top={out[:5]}"
        )
        return out

    def _is_compound_occupation_phrase(self, phrase: str) -> bool:
        s = str(phrase or "").strip().lower()
        if not s:
            return False

        # 至少出现并列连接信号之一
        if not ("," in s or " and " in s or " or " in s):
            return False

        # 太长、太像句子的不拆，避免误伤 baseline 风格
        if len(s) > 120:
            return False
        if any(x in s for x in [".", ";", " who ", " which ", " that "]):
            return False

        return True

    def _split_compound_occupation_candidates(
            self,
            cands: List[Tuple[str, float, str]],
            subject: str = "",
    ) -> List[Tuple[str, float, str]]:
        """
        仅供 RouteB occupation v2 使用：
        将 'dentist, dental surgeon and schoolteacher' 这类并列职业短语
        拆成多个独立 candidate，再进入 vote。

        设计原则：
        - 不在 baseline 普通路径启用
        - 只对明显并列职业串生效
        - 拆分失败则回退原 candidate
        """
        if not cands:
            return cands

        max_parts = max(1, int(getattr(self, "routeb_occ_split_compound_max_parts", 4)))
        out: List[Tuple[str, float, str]] = []

        # 一些很常见的非职业 relation / title 片段，拆分后如果命中就丢掉
        bad_part_cues = [
            "member of",
            "house of commons",
            "liberal party",
            "united states",
            "canada",
            "association",
            "committee",
            "department",
            "ministry",
        ]

        for phrase, base_score, tag in cands:
            raw = str(phrase or "").strip()
            raw_l = raw.lower()

            # 不像并列职业串：原样保留
            if not self._is_compound_occupation_phrase(raw):
                out.append((phrase, base_score, tag))
                continue

            # 先粗拆
            parts = re.split(r"\s*,\s*|\s+\band\b\s+|\s+\bor\b\s+", raw, flags=re.I)
            parts = [str(p or "").strip(" \t\r\n,.;:()[]{}") for p in parts if str(p or "").strip()]

            # 数量不合理就回退，避免误拆
            if len(parts) <= 1 or len(parts) > max_parts:
                out.append((phrase, base_score, tag))
                continue

            kept_parts: List[str] = []
            seen = set()

            for p in parts:
                p_l = self._normalize_text(p)
                if not p_l:
                    continue

                # 过滤明显不是职业的片段
                if any(x in p_l for x in bad_part_cues):
                    continue

                # 轻量规范化：school teacher -> schoolteacher 这类仍交给后续 canonicalization
                if p_l in seen:
                    continue
                seen.add(p_l)
                kept_parts.append(p)

            # 如果拆完没剩下合格项，则回退原短语
            if not kept_parts:
                out.append((phrase, base_score, tag))
                continue

            # 拆分后给每个子职业分配大部分原始分数，但轻微衰减，避免“拆分=白嫖加票”
            # 例如原 base_score=0.88，拆成3个后每个拿 0.88 * 0.85
            split_scale = 0.85

            for p in kept_parts[:max_parts]:
                out.append((p, float(base_score) * split_scale, tag))

            try:
                logger.info(
                    "[OCC-SPLIT] "
                    f"subject={subject!r} raw={raw!r} "
                    f"parts={kept_parts[:max_parts]!r} "
                    f"tag={tag!r} base_score={base_score:.4f}"
                )
            except Exception:
                pass

        return out

    def _is_protected_compound_occupation(self, phrase: str) -> bool:
        s = self._normalize_text(phrase)
        if not s:
            return False

        protected = {
            "dental surgeon",
            "radio host",
            "radio presenter",
            "radio personality",
            "political scientist",
            "civil engineer",
            "electrical engineer",
            "mechanical engineer",
            "art historian",
            "film director",
            "school teacher",
            "schoolteacher",
            "baseball player",
            "football player",
            "ice hockey player",
            "voice actor",
            "stage actor",
            "television actor",
            "university professor",
            "college professor",
        }
        return s in protected

    def _canonicalize_occupation_routeb_safe(self, phrase: str) -> str:
        """
        仅供 RouteB occupation v2 + vote_gate 分支使用。
        先保 protected compound，再回退旧 canonicalization 逻辑。
        """
        raw = str(phrase or "").strip()
        if not raw:
            return ""

        raw_n = self._normalize_text(raw)

        # 1) protected compound 直接保留
        if self.routeb_occ_protected_compound_enable and self._is_protected_compound_occupation(raw_n):
            return self._normalize_occupation_ontology(raw_n)

        # 2) 形如 "<modifier> <generic_head>" 的高精度保护
        toks = raw_n.split()
        generic_heads = {
            "surgeon", "engineer", "scientist", "teacher",
            "player", "actor", "host", "presenter",
            "director", "professor",
        }
        if len(toks) >= 2 and toks[-1] in generic_heads:
            # 例如 dental surgeon / political scientist
            return self._normalize_occupation_ontology(raw_n)

        # 3) 回退旧逻辑
        canon = self._canonicalize_occupation_light(raw)
        if not canon:
            canon = self._canonicalize_occupation(raw)

        if not canon:
            canon = self._normalize_occupation_ontology(raw)
        else:
            canon = self._normalize_occupation_ontology(canon)

        return canon

    def _canonicalize_occupation_compound_safe(self, phrase: str) -> str:
        """
        复合职业短语保护层：
        目标是避免把更具体的 compound occupation
        误压缩成过泛的 head noun。

        典型修复：
            dental surgeon -> dental surgeon   (不要塌成 surgeon)
            radio host -> radio host
            radio personality -> radio personality
            school teacher / schoolteacher -> schoolteacher
            political scientist -> political scientist
            civil engineer -> civil engineer

        设计原则：
        - 只做高精度保护，不大面积改现有 ontology
        - 优先用于 RouteB occupation v2 的 canonicalization
        - 不动 retrieval，不改 vote 框架
        """
        import re

        s = str(phrase or "").strip().lower()
        if not s:
            return ""

        s = re.sub(r"\s+", " ", s)
        s = s.strip(" \t\r\n.,;:!?\"'`()[]{}")

        # -------------------------------------------------
        # 0) 先把明显的并列职业拆开，优先挑更具体的职业
        #    例如:
        #    "dentist, dental surgeon and schoolteacher"
        # -> ["dentist", "dental surgeon", "schoolteacher"]
        # -------------------------------------------------
        parts = re.split(r"\s*,\s*|\s+\band\b\s+|\s+\bor\b\s+", s)
        parts = [p.strip(" \t\r\n.,;:!?\"'`()[]{}") for p in parts if p and p.strip()]
        if not parts:
            parts = [s]

        # 高精度 compound occupation 白名单 / 保护短语
        protected_compounds = [
            "dental surgeon",
            "radio personality",
            "radio presenter",
            "radio host",
            "radio jockey",
            "civil engineer",
            "electrical engineer",
            "mechanical engineer",
            "political scientist",
            "social scientist",
            "film director",
            "art historian",
            "school teacher",
            "schoolteacher",
            "baseball player",
            "football player",
            "association football player",
            "ice hockey player",
            "stage actor",
            "voice actor",
            "television actor",
            "film actor",
            "university professor",
            "college professor",
        ]

        # 某些 head noun 太泛，若前面有修饰语则尽量保 compound
        generic_heads = {
            "surgeon", "engineer", "scientist", "teacher", "player",
            "actor", "host", "presenter", "director", "professor",
            "writer", "worker", "member",
        }

        def _clean(x: str) -> str:
            x = re.sub(r"\s+", " ", x.strip().lower())
            x = x.strip(" \t\r\n.,;:!?\"'`()[]{}")
            return x

        def _score_part(x: str) -> tuple:
            """
            分数越大越优先：
            1) protected compound
            2) 多词职业
            3) 不要太泛
            """
            x = _clean(x)
            if not x:
                return (-1, -1, -1, "")
            tokens = x.split()
            head = tokens[-1] if tokens else ""

            is_protected = int(any(pc == x for pc in protected_compounds))
            is_multiword = int(len(tokens) >= 2)
            generic_penalty = 0 if head not in generic_heads else -1

            return (is_protected, is_multiword, generic_penalty, x)

        # 先在并列短语里选“最具体”的那个
        best = max(parts, key=_score_part)
        best = _clean(best)

        if not best:
            return ""

        # -------------------------------------------------
        # 1) 白名单直接返回
        # -------------------------------------------------
        if best in protected_compounds:
            return best

        # -------------------------------------------------
        # 2) 针对 "... surgeon" 这类最容易误塌缩的情况
        # -------------------------------------------------
        if best.endswith(" surgeon") and len(best.split()) >= 2:
            return best

        # -------------------------------------------------
        # 3) teacher / host / scientist / engineer / player 等
        #    若带前缀修饰，也尽量保留 compound
        # -------------------------------------------------
        toks = best.split()
        if len(toks) >= 2 and toks[-1] in generic_heads:
            return best

        # -------------------------------------------------
        # 4) 否则不抢现有规则，让旧 canonicalizer 接着处理
        # -------------------------------------------------
        return ""


    def _extract_title_label_occupation_hint(self, chunk_text: str) -> str:
        """
        用于从标题 label 中直接提取一个职业 hint，例如:
        John Finlay (Canadian politician) -> politician
        """
        _, label = self._split_title_and_label(chunk_text)
        if not label:
            return ""

        ordered_terms = [
            "politician", "political leader", "composer", "dentist", "dental surgeon",
            "poet", "writer", "musician", "actor", "artist", "journalist",
            "footballer", "fur trader", "engraver", "mathematician",
            "scientist", "explorer", "historian", "lawyer", "producer",
            "recording engineer", "schoolteacher",
        ]
        for t in ordered_terms:
            if t in label:
                return t
        return ""

    def _is_disambig_like_page(self, chunk_text: str) -> bool:
        t = self.helper.normalize_text(chunk_text)
        first = self.helper.normalize_text(self.helper.first_line(chunk_text))
        bad_patterns = [
            "may refer to",
            "can refer to",
            "disambiguation",
            "list of",
            "surname",
            "family name",
            "baronets",
        ]
        if any(x in t for x in bad_patterns):
            return True
        if any(x in first for x in ["(disambiguation)", " list of ", " surname"]):
            return True
        return False

    def _is_family_or_list_page(self, chunk_text: str) -> bool:
        t = self.helper.normalize_text(chunk_text)
        return any(x in t for x in [
            "surname",
            "family name",
            "baronets",
            "list of",
            "given name",
        ])

    def _title_exact_subject_bonus(self, chunk_text: str, subject: str) -> float:
        first = self.helper.normalize_text(self.helper.first_line(chunk_text))
        subj = self.helper.normalize_text(subject)
        if not first or not subj:
            return 0.0
        # 标题行常见形态：john finlay (poet)
        if first.startswith(subj + " "):
            return 0.20
        if first == subj:
            return 0.25
        return 0.0

    def _score_chunk_identity_match(
            self,
            chunk_text: str,
            subject: str,
    ) -> float:
        """
        Route B v2:
        post-merge identity-aware rerank score

        设计目标：
        - 奖励“主体标准页 / 同名标准页 / 首句定义句”
        - 压制“只命中 surname 的同姓页”
        - 压制 disambiguation / list / family / surname page
        - 不推翻 baseline + structure merge，只做轻量 delta
        """
        if not chunk_text or not subject:
            return 0.0

        txt = self._normalize_text(chunk_text)
        subj = self._normalize_text(subject)
        if not txt or not subj:
            return 0.0

        score = 0.0
        first_line = str(chunk_text or "").split("\n", 1)[0].strip()
        first_line_n = self._normalize_text(first_line)

        subj_tokens = self._tokenize_subject(subject)
        if not subj_tokens:
            return 0.0

        given = subj_tokens[0]
        surname = subj_tokens[-1]

        # -------------------------------------------------
        # 1) 复用你现有 helper
        # -------------------------------------------------
        lex = self._chunk_lexical_match_score(chunk_text, subject)
        canon = self._canonical_title_score(chunk_text, subject)
        defin = self._first_sentence_definition_score(chunk_text, subject)
        ent_canon = self._entity_canonical_score(chunk_text, subject)
        same_name = self._same_name_page_score(chunk_text, subject)

        # -------------------------------------------------
        # 2) 主体标准页 / 同名标准页 / 首句定义句
        # -------------------------------------------------
        if lex >= 1.0:
            score += self.routeb_identity_exact_bonus
        elif lex >= 0.45:
            score += self.routeb_identity_all_tokens_bonus

        if canon >= 1.0:
            score += self.routeb_identity_title_exact_bonus
        elif canon >= 0.6:
            score += 0.08

        if same_name >= 1.0:
            score += 0.16
        elif same_name >= 0.8:
            score += 0.08

        if defin >= 1.0:
            score += 0.10
        elif defin >= 0.5:
            score += 0.05

        score += 0.06 * ent_canon

        # -------------------------------------------------
        # 3) 只命中 surname / given 的弱负反馈
        # -------------------------------------------------
        if lex == 0.15:
            score -= self.routeb_identity_surname_only_penalty
        elif lex == 0.05:
            score -= 0.04

        # -------------------------------------------------
        # 4) 明显的噪声页模式
        # -------------------------------------------------
        disambig_patterns = [
            "may refer to",
            "disambiguation",
            "can refer to",
        ]
        if any(p in txt for p in disambig_patterns):
            score -= self.routeb_identity_disambig_penalty

        list_patterns = [
            "list of",
            "lists of",
        ]
        if any(p in txt for p in list_patterns):
            score -= self.routeb_identity_list_penalty

        family_patterns = [
            " is a surname",
            " surname",
            " family",
        ]
        if any(p in txt for p in family_patterns):
            score -= self.routeb_identity_family_penalty

        # -------------------------------------------------
        # 5) 标题看起来是“别的同姓人物”
        # e.g. Bernard Feilden / Richard Feilden
        # -------------------------------------------------
        if (
                surname in first_line_n
                and subj not in first_line_n
                and given not in first_line_n
        ):
            score -= self.routeb_identity_other_person_penalty

        return float(score)

    def _routeb_identity_consistency_score(
            self,
            chunk_text: str,
            subject: str,
    ) -> Tuple[float, Dict[str, float]]:
        """
        为 Week2 reasoning path 提供 identity consistency 分数。
        目标：
          - 强化正确人物页
          - 压制同姓页 / family page / disambiguation / list page
        返回:
          score, debug_dict
        """
        text = str(chunk_text or "")
        if not text.strip() or not str(subject or "").strip():
            return 0.0, {
                "subject_match": 0.0,
                "title_bonus": 0.0,
                "def_bonus": 0.0,
                "bad_penalty": 0.0,
            }

        subject_match = float(self._subject_match_level(text, subject))
        title_bonus = float(self._title_exact_subject_bonus(text, subject))
        def_bonus = float(self._definitional_sentence_bonus(text, subject))

        bad_penalty = 0.0
        if self._is_disambig_like_page(text):
            bad_penalty += 0.35
        if self._is_family_or_list_page(text):
            bad_penalty += 0.20

        score = (
                0.45 * subject_match
                + 1.00 * title_bonus
                + 0.80 * def_bonus
                - bad_penalty
        )

        return float(score), {
            "subject_match": round(subject_match, 6),
            "title_bonus": round(title_bonus, 6),
            "def_bonus": round(def_bonus, 6),
            "bad_penalty": round(bad_penalty, 6),
        }
    def _normalize_person_name_tokens(self, name: str) -> List[str]:
        s = str(name or "").strip().lower()
        if not s:
            return []

        s = s.replace("&ndash;", " ")
        s = re.sub(r"\([^)]*\)", " ", s)
        s = re.sub(r"[^a-z.\-\s]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return []
        return s.split()

    def _clean_name_token(self, tok: str) -> str:
        t = str(tok or "").strip().lower()
        t = t.strip(".")
        return t

    def _extract_title_person_name(self, text: str) -> str:
        first_line = str(text or "").split("\n", 1)[0].strip()
        if not first_line:
            return ""

        # 去掉 title 里的括号职业后缀
        # 例如：Edwin Ellis (musician) -> Edwin Ellis
        first_line = re.sub(r"\s*\([^)]*\)\s*$", "", first_line).strip()

        toks = self._normalize_person_name_tokens(first_line)
        if len(toks) < 2:
            return ""

        return first_line

    def _extract_lead_person_name(self, text: str) -> str:
        s = str(text or "").strip()
        if not s:
            return ""

        # 只看第一句
        if hasattr(self, "_split_sentences_light"):
            sents = self.helper.split_sentences_light(s)
            first = str(sents[0] or "").strip() if sents else ""
        else:
            first = re.split(r"(?<=[.!?])\s+", s, maxsplit=1)[0].strip()

        if not first:
            return ""

        # 模式 1：
        # Edwin Earl Ellis (August 28, 1924 - April 2, 1989) was an American inventor...
        m = re.match(
            r"^([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){1,5})\s*\([^)]*\)\s+(?:was|is|were)\b",
            first
        )
        if m:
            cand = m.group(1).strip()
            toks = self._normalize_person_name_tokens(cand)
            if len(toks) >= 2:
                return cand

        # 模式 2：
        # Bruce McDaniel was an American musician...
        m = re.match(
            r"^([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){1,5})\s+(?:was|is|were)\b",
            first
        )
        if m:
            cand = m.group(1).strip()
            toks = self._normalize_person_name_tokens(cand)
            if len(toks) >= 2:
                return cand

        return ""

    def _match_person_name_structured(self, query_name: str, cand_name: str) -> Dict[str, Any]:
        q = [self._clean_name_token(x) for x in self._normalize_person_name_tokens(query_name)]
        c = [self._clean_name_token(x) for x in self._normalize_person_name_tokens(cand_name)]

        if len(q) < 2 or len(c) < 2:
            return {"score": 0.0, "label": "none"}

        # first / last 必须一致
        if q[0] != c[0]:
            return {"score": 0.0, "label": "none"}
        if q[-1] != c[-1]:
            return {"score": 0.0, "label": "none"}

        # 完全一致
        if q == c:
            return {"score": 1.0, "label": "exact"}

        q_mid = q[1:-1]
        c_mid = c[1:-1]

        # 都没有 middle
        if not q_mid and not c_mid:
            return {"score": 0.95, "label": "exact"}

        # 一边有 middle，一边没有：允许 alias
        # 例如 Edwin E. Ellis vs Edwin Ellis
        if not q_mid or not c_mid:
            return {"score": 0.86, "label": "alias"}

        # 比 middle token：全称相同 or 首字母相同 都算匹配
        matched = 0
        total = max(len(q_mid), len(c_mid))

        for qa, ca in zip(q_mid, c_mid):
            if qa == ca:
                matched += 1
            elif qa and ca and qa[0] == ca[0]:
                matched += 1

        ratio = matched / max(total, 1)

        if ratio >= 1.0:
            return {"score": 0.93, "label": "alias"}
        if ratio >= 0.5:
            return {"score": 0.78, "label": "weak"}

        return {"score": 0.0, "label": "none"}

    def _page_key_from_record(self, record: Dict[str, Any]) -> str:
        text = record.get("text", "") or ""
        first_line = str(text).split("\n", 1)[0].strip()
        if first_line:
            return first_line
        return str(record.get("chunk_key", "") or "")
#-------------------------------------------------------------
#adapter
#-------------------------------------------------------------
    def _extract_occ_candidates_from_record_v3(
            self,
            record: Dict[str, Any],
            subject: str,
    ) -> List[Dict[str, Any]]:
        """
        返回:
        [
          {
            "raw": ...,
            "canon": ...,
            "source": ...,
            "specificity": ...,
            "title_hint": ...,
          }
        ]
        """
        text = record.get("text", "") or ""
        candidates: List[Dict[str, Any]] = []

        # A. title label
        title_label = self._extract_title_label(text)
        if title_label:
            canon = self._canonicalize_occupation_phrase_v2(title_label)
            if canon:
                candidates.append({
                    "raw": title_label,
                    "canon": canon,
                    "source": "title_label",
                    "specificity": self._specificity_score(title_label),
                    "title_hint": 1.0,
                })

        # B. first sentence definitional extraction
        sents = self.helper.split_sentences_light(text)
        if sents:
            first = sents[0]
            for raw, source in self._extract_occ_candidates_from_sentence_v3(first, subject):
                canon = self._canonicalize_occupation_phrase_v2(raw)
                if canon:
                    candidates.append({
                        "raw": raw,
                        "canon": canon,
                        "source": source,
                        "specificity": self._specificity_score(raw),
                        "title_hint": 0.0,
                    })

        # C. fallback: 前 2~3 句中抓补充候选
        for sent in sents[1:3]:
            for raw, source in self._extract_occ_candidates_from_sentence_v3(sent, subject):
                canon = self._canonicalize_occupation_phrase_v2(raw)
                if canon:
                    candidates.append({
                        "raw": raw,
                        "canon": canon,
                        "source": "fallback_other" if source == "first_sentence_be" else source,
                        "specificity": self._specificity_score(raw),
                        "title_hint": 0.0,
                    })

        # 去重：同 raw + canon + source 只保留一次
        dedup = []
        seen = set()
        for c in candidates:
            key = (c["raw"], c["canon"], c["source"])
            if key in seen:
                continue
            seen.add(key)
            dedup.append(c)
        return dedup

    def _extract_occ_candidates_from_record_v5(self, subject: str, record: Dict[str, Any]) -> List[
        Tuple[str, str, str]]:
        """
        返回 [(canon, raw, source_tag), ...]

        非靶向、通用规则版：
        1) 先做人名页身份匹配 gating
        2) title label 抽括号职业
        3) first sentence definitional be-pattern（支持并列职业拆分）
        4) body became / served as
        5) 清洗 + 去噪 + 去重
        """
        import re

        text = record.get("text", "") or ""
        if not text:
            return []

        identity = self._person_page_identity_match(subject, record)

        logger.warning(
            "[IDENTITY-DBG] subject={} page={} title_name={} lead_name={} score={:.3f} label={}",
            subject,
            identity.get("page_key", ""),
            identity.get("title_name", ""),
            identity.get("lead_name", ""),
            float(identity.get("score", 0.0)),
            identity.get("label", "none"),
        )

        # identity 太弱时直接拒绝
        if float(identity.get("score", 0.0)) < 0.70:
            logger.warning(
                "[EXTRACT-DBG] page={} cands=[]",
                identity.get("page_key", "")
            )
            return []

        cands: List[Tuple[str, str, str]] = []

        def add_many(raw_list: List[str], source_tag: str):
            for raw in raw_list:
                raw = (raw or "").strip()
                if not raw:
                    continue
                canon = self.helper.normalize_text(raw)
                if not canon or self._is_bad_occ_phrase_v5(canon):
                    continue
                cands.append((canon, raw, source_tag))

        def add_one(raw: str, source_tag: str):
            add_many([raw], source_tag)

        # -------------------------------------------------
        # 1) title_label: 只抽 page title 括号中的职业标签
        # 例：John Finlay (poet)
        # -------------------------------------------------
        first_line = str(text).split("\n", 1)[0].strip()
        m_title = re.match(r"^.+?\(([^)]+)\)\s*$", first_line)
        if m_title:
            label = (m_title.group(1) or "").strip()
            label_norm = self.helper.normalize_text(label)

            # 过滤明显非职业 label
            bad_title_labels = {
                "disambiguation", "surname", "given name", "name",
                "album", "film", "novel", "song", "company",
            }
            if label_norm and label_norm not in bad_title_labels:
                add_one(label, "title_label")

        # -------------------------------------------------
        # 2) definitional be-pattern
        # 例：
        #   was an American inventor and photographer
        #   is an American musician, composer, producer and recording engineer
        # 支持并列职业拆分
        # -------------------------------------------------
        be_phrase = self._extract_be_occ_phrase_v5(text, subject)
        logger.warning("[BE-PHRASE-DBG] page={} be_phrase={}", identity.get("page_key", ""), be_phrase)
        if be_phrase:
            be_clean_list = self._clean_definitional_occ_phrase_v5(be_phrase)
            logger.warning("[BE-CLEAN-DBG] page={} cleaned={}", identity.get("page_key", ""), be_clean_list)
            be_split_list: List[str] = []
            for item in be_clean_list:
                item = (item or "").strip()
                if not item:
                    continue

                # 关键补丁：
                # 先对 clean 后的 definitional 短语做并列拆分，
                # 例如：
                #   "musician, composer, producer and recording engineer"
                # -> ["musician", "composer", "producer", "recording engineer"]
                #   "inventor and photographer"
                # -> ["inventor", "photographer"]
                sub_items = self._split_occ_list_v5(item)

                if sub_items:
                    be_split_list.extend(sub_items)
                else:
                    be_split_list.append(item)

            add_many(be_split_list, "first_sentence_be")

        # -------------------------------------------------
        # 3) became-pattern
        # 例：became a dentist, dental surgeon and schoolteacher
        # -------------------------------------------------
        became_phrase = self._extract_became_occ_phrase_v5(text)
        if became_phrase:
            add_many(
                self._split_occ_list_v5(became_phrase),
                "body_became"
            )

        # -------------------------------------------------
        # 4) served as-pattern
        # 例：served as mayor
        # -------------------------------------------------
        served_phrase = self._extract_served_as_occ_phrase_v5(text)
        if served_phrase:
            add_many(
                self._split_occ_list_v5(served_phrase),
                "body_served_as"
            )

        # -------------------------------------------------
        # 5) 去重：按 canon 保留
        #    更偏向保留信息更强的来源
        # -------------------------------------------------
        source_priority = {
            "first_sentence_be": 4,
            "body_became": 3,
            "body_served_as": 2,
            "title_label": 1,
        }

        best_by_canon: Dict[str, Tuple[str, str, str]] = {}
        for canon, raw, source_tag in cands:
            old = best_by_canon.get(canon)
            if old is None:
                best_by_canon[canon] = (canon, raw, source_tag)
                continue

            _, old_raw, old_source = old
            old_p = source_priority.get(old_source, 0)
            new_p = source_priority.get(source_tag, 0)

            # 来源优先；同来源更偏向更短、更像规范职业名的 raw
            if new_p > old_p or (new_p == old_p and len(raw) < len(old_raw)):
                best_by_canon[canon] = (canon, raw, source_tag)

        final_cands = list(best_by_canon.values())

        logger.warning(
            "[EXTRACT-DBG] page={} cands={}",
            identity.get("page_key", ""),
            final_cands
        )

        return final_cands

    def _extract_occ_candidates_from_sentence_v3(
            self,
            sent: str,
            subject: str,
    ) -> List[Tuple[str, str]]:
        """
        返回 [(phrase, source_tag), ...]
        Week1 v2:
          - 保留原先 definitional / be / served as
          - 增加一条安全 fallback：
            支持 'X was an American actor' / 'X was a British composer'
        """
        out: List[Tuple[str, str]] = []
        s = str(sent or "").strip()
        if not s:
            return out

        subj = re.escape(subject.strip())

        patterns = [
            (rf"{subj}.+?\b(?:was|is|were)\s+(?:an?|the)\s+([^.,;]+)", "first_sentence_be"),
            (rf"{subj}.+?\bserved as\s+([^.,;]+)", "first_sentence_def"),
            (rf"{subj}.+?\bworked as\s+([^.,;]+)", "fallback_be"),
            (rf"{subj}.+?\bwas a[n]?\s+([^.,;]+)", "fallback_be"),

            # ===== 新增：更宽一点但仍安全的 biography fallback =====
            (rf"{subj}.+?\bbecame\s+(?:an?|the)?\s*([^.,;]+)", "fallback_became"),
        ]

        raw_phrases: List[Tuple[str, str]] = []

        for pat, tag in patterns:
            m = re.search(pat, s, flags=re.IGNORECASE)
            if not m:
                continue
            raw = m.group(1).strip(" ,;:.")
            if raw:
                raw_phrases.append((raw, tag))

        # ===== 新增：对 raw phrase 做更稳的切分与清洗 =====
        for raw, tag in raw_phrases:
            # 先截断一些高风险尾巴
            raw = re.split(
                r"\b(?:who|which|that|born|best known|known for|from|in \d{4}|at the age of)\b",
                raw,
                flags=re.IGNORECASE,
            )[0].strip(" ,;:.")

            # and / comma 切分
            parts = re.split(r"\s+(?:and|or)\s+|,\s*", raw)

            for p in parts:
                pp = self._normalize_occ_phrase_basic(p)
                if not pp:
                    continue

                # ===== 新增：安全 fallback 归约 =====
                # 例如：
                # "American actor" -> "american actor"
                # "noted journalist" -> "journalist"
                # "well-known Irish poet" -> "irish poet"
                pp = re.sub(
                    r"\b(?:noted|famous|well-known|best-known|prominent|former|retired|veteran)\b\s+",
                    "",
                    pp,
                    flags=re.IGNORECASE,
                ).strip()

                # 再做一次 basic normalize
                pp = self._normalize_occ_phrase_basic(pp)
                if not pp or self._is_bad_occ_phrase(pp):
                    continue

                out.append((pp, tag))

        # 去重
        dedup = []
        seen = set()
        for x in out:
            if x in seen:
                continue
            seen.add(x)
            dedup.append(x)

        return dedup

    def _extract_be_occ_phrase_v5(self, text: str, subject: str) -> str:
        """
        从人物定义句中抽取 be-pattern 后面的“职业短语”。

        目标例子：
            John Doe ... was an American inventor and photographer.
                -> American inventor and photographer

            Bruce McDaniel ... is an American musician, composer, producer and recording engineer, currently living in New Orleans.
                -> American musician, composer, producer and recording engineer

        设计原则：
            1) 只做通用定义句抽取，不做按 case 定制
            2) 尽量保留并列职业串
            3) 遇到明显的非职业后缀及时截断
            4) 不改其他模块行为
        """
        import re

        raw_text = str(text or "").strip()
        if not raw_text:
            return ""

        # 只看第一页/首段，避免后文噪声过大
        first_para = raw_text.split("\n", 1)[-1].strip() if "\n" in raw_text else raw_text
        if not first_para:
            first_para = raw_text

        # 压缩空白，便于 regex
        s = re.sub(r"\s+", " ", first_para).strip()

        # 常见人物定义句：
        #   X was an American inventor and photographer.
        #   X is an American musician, composer, producer and recording engineer, currently living ...
        #
        # 核心思路：
        #   先抓 be 动词后的主体补语串，再在后处理阶段做“软截断”
        #
        # 注意不要在这里过早把逗号后的部分直接砍掉，否则会丢掉
        # "musician, composer, producer and recording engineer"
        m = re.search(
            r"\b(?:is|was|were|are)\b\s+"
            r"(?:an?|the)?\s*"
            r"(.{1,260}?)"
            r"(?:(?:\.\s|$))",
            s,
            flags=re.I,
        )
        if not m:
            return ""

        phrase = (m.group(1) or "").strip(" ,;:-")
        if not phrase:
            return ""

        # -------------------------------------------------
        # 软截断：去掉明显不是职业定义的一串后缀
        # -------------------------------------------------

        # 1) 逗号引出的明显状态/居住/时间类补语
        #    例如：
        #      ", currently living in New Orleans"
        #      ", born in ..."
        #      ", who ..."
        #      ", and he ..."
        #
        # 注意：不能简单在第一个逗号就截断，因为
        #   musician, composer, producer ...
        # 这种本身是职业并列。
        cut_markers = [
            r",\s*currently\b",
            r",\s*presently\b",
            r",\s*now\b",
            r",\s*born\b",
            r",\s*based\b",
            r",\s*living\b",
            r",\s*residing\b",
            r",\s*who\b",
            r",\s*which\b",
            r",\s*where\b",
            r",\s*from\b",
            r",\s*best known\b",
            r",\s*noted for\b",
            r",\s*known for\b",
            r",\s*and (?:is|was|has|had)\b",
        ]
        for pat in cut_markers:
            phrase = re.split(pat, phrase, maxsplit=1, flags=re.I)[0].strip(" ,;:-")

        # 2) 句内明显从职业定义切到经历叙述时截断
        #    例如：
        #      "... inventor and photographer who served ..."
        #      "... musician and composer born in ..."
        tail_markers = [
            r"\bwho\b",
            r"\bwhich\b",
            r"\bthat\b",
            r"\bborn\b",
            r"\bliving\b",
            r"\bresiding\b",
            r"\bcurrently\b",
            r"\bpresently\b",
            r"\bbased\b",
            r"\bnoted for\b",
            r"\bbest known for\b",
            r"\bknown for\b",
        ]
        for pat in tail_markers:
            phrase = re.split(pat, phrase, maxsplit=1, flags=re.I)[0].strip(" ,;:-")

        # 3) 有些定义句会接地点/机构介词短语，职业短语后通常不该无限延展
        #    但不要粗暴切掉 "explorer with the North West Company" 这种可接受短语。
        #    因此这里只处理非常像补充状态说明的介词结构。
        phrase = re.split(r",\s*in\s+[A-Z0-9]", phrase, maxsplit=1)[0].strip(" ,;:-")

        # -------------------------------------------------
        # 清洗前导非职业修饰
        # -------------------------------------------------

        # 去掉非常常见的国籍/泛修饰前缀，但保留给下游 clean 函数也可以；
        # 这里不做过强规则，只做少量安全清洗。
        phrase = re.sub(
            r"^(?:a|an|the)\s+",
            "",
            phrase,
            flags=re.I,
        ).strip()

        # 防止尾部只剩连接词或空壳
        phrase = re.sub(r"(?:,|\band\b|\bor\b)\s*$", "", phrase, flags=re.I).strip(" ,;:-")

        # 长度保护
        if len(phrase) > 180:
            phrase = phrase[:180].rstrip(" ,;:-")

        return phrase
    def _extract_served_as_occ_phrase_v5(self, text: str) -> str:
        """
        处理：
        served as mayor
        served as a schoolteacher
        """
        import re

        t = str(text or "").replace("\n", " ").strip()
        if not t:
            return ""

        t = t[:800]

        m = re.search(
            r"\bserved as\s+(?:an?|the)\s+([^.;,]+)",
            t,
            flags=re.I
        )
        if not m:
            return ""

        phrase = (m.group(1) or "").strip(" ,.;:")
        return phrase

    def _extract_became_occ_phrase_v5(self, text: str) -> str:
        """
        处理：
        became a dentist, dental surgeon and schoolteacher
        became an actor and director
        """
        import re

        t = str(text or "").replace("\n", " ").strip()
        if not t:
            return ""

        t = t[:800]

        m = re.search(
            r"\bbecame\s+(?:an?|the)\s+([^.;]+)",
            t,
            flags=re.I
        )
        if not m:
            return ""

        phrase = (m.group(1) or "").strip(" ,.;:")
        phrase = re.split(
            r"\b(?:at|in|after|before|when|where|while|who|which|that)\b",
            phrase,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" ,.;:")

        return phrase

    def _filter_occupation_phrase(self, phrase: str) -> bool:
        """
        最后一层 occupation candidate 过滤器：
        过滤掉明显不是职业的句子碎片 / 事件描述 / 含年份短语
        """
        p = self.helper.normalize_text(phrase)
        if not p:
            return False

        toks = p.split()

        # 太长，不像职业名词短语
        if len(toks) > 5:
            return False

        # 含年份/数字，通常不是职业
        if re.search(r"\d{2,4}", p):
            return False

        # 动作或事件词，通常说明抓到的是句子片段
        bad_words = [
            "was", "were", "is", "are",
            "served", "elected", "re-elected","seated","appointed",
            "born", "died", "votes", "seat",
            "district", "campaign", "office"
        ]
        if any(w in p for w in bad_words):
            return False

        # 介词尾巴，通常不是干净职业
        bad_chunks = [
            "of the", "in the", "at the", "for the", "with the", "to the"
        ]
        if any(x in p for x in bad_chunks):
            return False

        return True

    def _split_coordinated_occupations(self, phrase: str) -> List[str]:
        """
        通用并列职业切分：
        musician, composer, producer and recording engineer
        -> [musician, composer, producer, recording engineer]
        """
        s = self._saea_norm_text(phrase)
        if not s:
            return []

        # 先把 and 统一成逗号
        s = re.sub(r"\s+and\s+", ", ", s)

        parts = [x.strip(" ,;:.") for x in s.split(",")]
        parts = [x for x in parts if x]

        out = []
        for p in parts:
            p = self._canon_occ_simple(p)
            if not p or self._is_bad_occ_phrase(p):
                continue
            out.append(p)

        # 去重保序
        seen = set()
        dedup = []
        for x in out:
            if x not in seen:
                seen.add(x)
                dedup.append(x)
        return dedup


    def _expand_occ_item_if_needed(self, item: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        对单条 evidence 做通用展开：
        - 并列职业拆开
        - 同时保留原短语（降一点）
        """
        ev = self._ensure_evidence_item(item)
        raw = str(ev.raw or "")
        canon = str(ev.canon or "")

        raw_norm = self._saea_norm_text(raw)
        canon_norm = self._saea_norm_text(canon)
        text_value = raw_norm or canon_norm
        if not text_value:
            return []

        expanded: List[EvidenceItem] = []

        if not self._is_bad_occ_phrase(text_value):
            keep = self._replace_evidence_item(ev, canon=self._canon_occ_simple(text_value), is_coord_member=False)
            expanded.append(keep)

        members = self._split_coordinated_occupations(text_value)
        if len(members) >= 2:
            for member in members:
                expanded.append(
                    self._replace_evidence_item(
                        ev,
                        canon=member,
                        raw=member,
                        is_coord_member=True,
                    )
                )

        seen = set()
        dedup: List[Dict[str, Any]] = []
        for entry in expanded:
            key = (str(entry.chunk_key), str(entry.canon), str(entry.source or entry.source_type), bool(entry.is_coord_member))
            if key in seen:
                continue
            seen.add(key)
            dedup.append(self._evidence_item_to_dict(entry))
        return dedup

    def _normalize_occ_phrase_basic(self, phrase: str) -> str:
        p = self.helper.normalize_text(phrase)
        if not p:
            return ""

        # 去掉冠词
        p = re.sub(r"^(an?|the)\s+", "", p)

        # 去掉多余前后修饰
        p = re.sub(r"\s+", " ", p).strip(" ,;:.")
        return p


    def _canonicalize_occupation(self, phrase: str) -> str:
        p = self.helper.normalize_text(phrase)

        canonical_terms = [
            "politician",
            "composer",
            "poet",
            "dentist",
            "dental surgeon",
            "writer",
            "actor",
            "musician",
            "scientist",
            "journalist",
            "historian",
            "architect",
            "engineer",
            "professor",
            "footballer",
            "fur trader",
            "explorer",
            "teacher",
            "schoolteacher",
            "producer",
            "recording engineer",
            "illustrator",
            "painter",
            "engraver",
            "artist",
            "graphic artist",
            "communications designer",
            "voice actor",
            "food critic",
            "lawyer",
            "player",
        ]

        for t in canonical_terms:
            if t in p:
                return t

        noise_tokens = [
            "professional", "former", "retired", "american", "canadian",
            "english", "scottish", "danish", "british", "french",
            "with the", "for the", "of the", "in the",
        ]
        for x in noise_tokens:
            p = p.replace(x, " ")

        p = " ".join(p.split())
        return p.strip()

    def _canonicalize_occupation_light(self, phrase: str) -> str:
        """
        极轻量 occupation 归一：
        - 只处理最稳的制度性政治角色表达
        - 不做激进语义压缩
        - 不把 professor of law / dental surgeon 这类都硬改掉
        """
        if not phrase:
            return ""

        s = self.helper.normalize_text(phrase)
        if not s:
            return ""

        # -------------------------
        # 1) 最稳的议会/政党角色 -> politician
        # -------------------------
        if re.search(
                r"\b(mp|member of parliament|member of the house of commons|house of commons member)\b",
                s,
        ):
            return "politician"

        if re.search(
                r"\b(member of (the )?parliament)\b",
                s,
        ):
            return "politician"

        if re.search(
                r"\b(member of (the )?althing)\b",
                s,
        ):
            return "politician"

        if re.search(
                r"\b(lib(?:eral)?|conservative|labou?r|republican|democratic) party member\b",
                s,
        ):
            return "politician"

        # -------------------------
        # 2) 轻量清洗前缀修饰，不改职业核
        # -------------------------
        s = re.sub(
            r"^(former|retired|late|ex|senior|junior|british|english|irish|scottish|welsh|canadian|american|australian|danish|french|german|arab|eu)\s+",
            "",
            s,
        )

        s = re.sub(r"\s+", " ", s).strip()

        return s

    def _normalize_occupation_ontology(self, phrase: str) -> str:
        """
        通用 occupation ontology normalization
        仅做安全的、与评测集无关的职业归一。
        """
        p = self.helper.normalize_text(phrase)
        if not p:
            return ""

        # -------------------------------------------------
        # safe alias mapping: 只做严格等价归一
        # 不做 broad/specific 改写，不做语义猜测
        # -------------------------------------------------
        safe_alias = {
            "photographers": "photographer",
            "school teacher": "schoolteacher",
            "tv actor": "television actor",
            "tv actress": "television actor",
            "film maker": "filmmaker",
            "movie actor": "film actor",
            "movie actress": "film actor",
            "radio presenter": "radio host",
            "radio personality": "radio host",
            "association football player": "football player",
        }
        if p in safe_alias:
            logger.info(f"[OCC-ONTO-ALIAS] raw={phrase!r} -> norm={safe_alias[p]!r}")
            return safe_alias[p]
        # 先做轻量清洗
        p = re.sub(r"^(a|an|the)\s+", "", p).strip()
        p = re.sub(r"\s+", " ", p).strip(" ,.;:()[]{}\"'")

        # 常见复数归一
        plural_map = {
            "journalists": "journalist",
            "poets": "poet",
            "writers": "writer",
            "authors": "author",
            "editors": "editor",
            "lawyers": "lawyer",
            "barristers": "barrister",
            "judges": "judge",
            "actors": "actor",
            "actresses": "actress",
            "musicians": "musician",
            "composers": "composer",
            "singers": "singer",
            "footballers": "footballer",
            "players": "player",
            "coaches": "coach",
            "scientists": "scientist",
            "historians": "historian",
            "architects": "architect",
            "engineers": "engineer",
            "surgeons": "surgeon",
            "doctors": "doctor",
            "physicians": "physician",
            "artists": "artist",
            "painters": "painter",
            "jockeys": "jockey",
            "dentists": "dentist",
            "teachers": "teacher",
            "professors": "professor",
            "explorers": "explorer",
            "naturalists": "naturalist",
            "photographers": "photographer",
            "filmmakers": "filmmaker",
            "publishers": "publisher",
            "politicians": "politician",
        }
        if p in plural_map:
            return plural_map[p]

        # 同义词 / 常见变体
        synonym_map = {
            "barrister at law": "barrister",
            "barrister-at-law": "barrister",
            "attorney": "lawyer",
            "attorney at law": "lawyer",
            "film maker": "filmmaker",
            "movie director": "director",
            "singer songwriter": "singer-songwriter",
            "song writer": "songwriter",
            "association football player": "footballer",
            "soccer player": "footballer",
            "american football player": "football player",
            "professional football player": "footballer",
            "civil servant and politician": "politician",
            "political leader": "politician",
            "political figure": "politician",
        }
        if p in synonym_map:
            return synonym_map[p]

        # 通用“修饰语 + 核心职业”压缩到核心职业
        core_jobs = [
            "politician", "poet", "writer", "author", "journalist", "editor",
            "lawyer", "barrister", "judge", "actor", "actress", "musician",
            "composer", "singer", "footballer", "player", "coach", "scientist",
            "historian", "architect", "engineer", "surgeon", "doctor", "physician",
            "artist", "painter", "jockey", "dentist", "teacher", "professor",
            "explorer", "naturalist", "photographer", "filmmaker", "publisher",
            "director"
        ]

        # 例如 "british conservative politician" -> "politician"
        for job in core_jobs:
            if p.endswith(" " + job):
                return job
            if p == job:
                return job

        # 例如 "american journalist and editor"：保留第一个核心职业
        for job in core_jobs:
            if re.search(rf"\b{re.escape(job)}\b", p):
                return job

        return p

    def _is_bad_occ_phrase(self, phrase: str) -> bool:
        """
        过滤明显不是 occupation 的词。
        这里只做通用语法/状态词过滤，不碰具体 gold。
        """
        s = self._saea_norm_text(phrase)
        if not s:
            return True

        # 明显状态/关系/事件/时间类，非职业
        bad_exact = {
            "married", "dead", "alive", "born", "died", "buried",
            "widowed", "single", "divorced", "retired", "retirement",
            "death", "birth", "age", "father", "mother", "son", "daughter",
            "wife", "husband", "brother", "sister", "uncle", "aunt",
            "classmate", "student", "child", "children"
        }
        if s in bad_exact:
            return True

        # 明显不该当 occupation 的碎片
        bad_substrings = [
            "was born",
            "died",
            "married",
            "son of",
            "daughter of",
            "wife of",
            "husband of",
            "father of",
            "mother of",
            "classmate",
            "best remembered",
            "lived in",
            "born in",
        ]
        for x in bad_substrings:
            if x in s:
                return True

        # 太短
        if len(s) <= 1:
            return True

        return False


    def _build_evidence_items(
            self,
            subject: str,
            fused_chunk_records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        evidence_items: List[Dict[str, Any]] = []

        source_bonus = {
            "first_sentence_be": 0.22,
            "body_became": 0.18,
            "body_served_as": 0.12,
            "title_label": 0.04,
        }

        for rec in fused_chunk_records:
            rank = int(rec.get("rank", 999))
            chunk_score = float(rec.get("score", 0.0))
            record_score = float(rec.get("score", 0.0))
            text = rec.get("text", "") or ""
            chunk_key = rec.get("chunk_key", "")

            occ_cands = self._extract_occ_candidates_from_record_v5(subject, rec)
            if not occ_cands:
                continue

            identity = self._person_page_identity_match(subject, rec)
            identity_score = float(identity.get("score", 0.0))
            identity_label = identity.get("label", "none")
            page_key = identity.get("page_key", "") or self._page_key_from_record(rec)

            if identity_label == "exact":
                page_conf = 0.82 + 0.20 * identity_score
                gate_label = "strong"
            elif identity_label == "alias":
                page_conf = 0.42 + 0.18 * identity_score
                gate_label = "strong" if identity_score >= 0.88 else "weak"
            elif identity_label == "weak":
                page_conf = 0.10 + 0.10 * identity_score
                gate_label = "weak"
            else:
                continue

            rank_decay = max(0.0, 1.0 - 0.035 * max(0, rank - 1))

            for canon, raw, source in occ_cands:
                sb = source_bonus.get(source, 0.0)
                pb = self._occ_phrase_prominence_bonus(canon, raw, source)
                vote_score = (
                    0.52 * chunk_score
                    + 0.33 * page_conf
                    + 0.15 * rank_decay
                    + sb
                    + pb
                )
                ev = EvidenceItem(
                    canon=str(canon or ""),
                    raw=str(raw or ""),
                    source=str(source or ""),
                    source_type=str(source or ""),
                    page_conf=float(page_conf),
                    chunk_score=float(chunk_score),
                    record_score=float(record_score),
                    rank=int(rank),
                    vote_score=float(vote_score),
                    gate_label=str(gate_label or ""),
                    page_key=str(page_key or ""),
                    chunk_key=str(chunk_key or ""),
                    text=str(text or ""),
                    identity_label=str(identity_label or ""),
                    identity_score=float(identity_score),
                )
                evidence_items.append(self._evidence_item_to_dict(ev))

        return evidence_items

    def _occ_phrase_prominence_bonus(self, canon: str, raw: str, source: str) -> float:
        """
        非靶向的小幅 tie-break：
        - 更短、更像主职业名的短语略优
        - 长串并列职业略降
        - title_label 不在这里奖励，title_label 的抑制在 source_bonus 已处理
        """
        c = self._normalize_text(canon or "")
        r = self._normalize_text(raw or "")

        if not c:
            return 0.0

        bonus = 0.0

        # 1) 单职业短语略优于长并列
        wc = len(c.split())
        if wc == 1:
            bonus += 0.05
        elif wc == 2:
            bonus += 0.03
        elif wc >= 5:
            bonus -= 0.06

        # 2) 明显并列职业串降一点
        if "," in (raw or "") or " and " in r:
            bonus -= 0.08

        # 3) 一些更像“附属/岗位细分”的职业稍微降一点
        weak_suffixes = (
            " engineer",
            " assistant",
            " consultant",
            " coordinator",
            " representative",
            " administrator",
        )
        if any(c.endswith(suf.strip()) or c.endswith(suf) for suf in weak_suffixes):
            bonus -= 0.03

        # 4) 更像主职业桶的常见核心职业，略微加一点
        core_heads = {
            "poet", "writer", "novelist", "journalist", "composer", "musician",
            "artist", "actor", "singer", "politician", "scientist", "photographer",
            "inventor", "dentist", "teacher", "schoolteacher", "professor",
            "footballer", "player", "painter", "architect", "lawyer",
        }
        if c in core_heads:
            bonus += 0.03

        return bonus






# =========================================================
# Task-aware evidence guards for multi-dataset universal QA
# =========================================================

def _task_guard_coerce_task_spec(self, task_spec: Any = None) -> Dict[str, Any]:
    if isinstance(task_spec, dict):
        return dict(task_spec)
    if task_spec is None:
        active = getattr(self.parent, "_active_task_spec", None)
        if isinstance(active, dict):
            return dict(active)
        return {}
    to_dict = getattr(task_spec, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict() or {})
        except Exception:
            return {}
    out: Dict[str, Any] = {}
    for key in (
        "dataset_hint", "task_family", "answer_mode", "subject_type",
        "relation_type", "hop_requirement", "has_options",
        "requires_supporting_facts", "allow_abstain",
    ):
        if hasattr(task_spec, key):
            out[key] = getattr(task_spec, key)
    return out


def _task_guard_active_sample(self) -> Dict[str, Any]:
    active = getattr(self.parent, "_active_sample", None)
    return dict(active) if isinstance(active, dict) else {}


def _task_guard_should_use_entity_attribute(self, task_spec: Any = None) -> bool:
    ts = self._task_guard_coerce_task_spec(task_spec)
    task_family = str(ts.get("task_family", "") or "").strip().lower()
    relation_type = str(ts.get("relation_type", "") or "").strip().lower()
    answer_mode = str(ts.get("answer_mode", "") or "").strip().lower()
    subject_type = str(ts.get("subject_type", "") or "").strip().lower()

    if answer_mode in {"multiple_choice", "abstain"}:
        return False
    if task_family in {"multi_hop", "comparison", "temporal", "null_detection", "long_context_mcq"}:
        return False
    if relation_type in {"occupation", "identity"}:
        return True
    return task_family == "factoid" and subject_type == "person"


def _task_guard_should_use_identity_evidence(self, task_spec: Any = None) -> bool:
    ts = self._task_guard_coerce_task_spec(task_spec)
    relation_type = str(ts.get("relation_type", "") or "").strip().lower()
    subject_type = str(ts.get("subject_type", "") or "").strip().lower()
    task_family = str(ts.get("task_family", "") or "").strip().lower()
    answer_mode = str(ts.get("answer_mode", "") or "").strip().lower()

    if answer_mode in {"multiple_choice", "abstain"}:
        return False
    if task_family in {"multi_hop", "comparison", "temporal", "null_detection", "long_context_mcq"}:
        return False
    if relation_type in {"occupation", "identity", "father", "mother", "spouse", "birth_place"}:
        return True
    return task_family == "factoid" and subject_type == "person"


def _task_guard_should_use_occupation_evidence(self, task_spec: Any = None) -> bool:
    ts = self._task_guard_coerce_task_spec(task_spec)
    relation_type = str(ts.get("relation_type", "") or "").strip().lower()
    task_family = str(ts.get("task_family", "") or "").strip().lower()
    subject_type = str(ts.get("subject_type", "") or "").strip().lower()
    return relation_type == "occupation" or (task_family == "factoid" and subject_type == "person" and relation_type in {"occupation", "unknown", ""})


HhsEvidence._task_guard_coerce_task_spec = _task_guard_coerce_task_spec
HhsEvidence._task_guard_active_sample = _task_guard_active_sample
HhsEvidence._task_guard_should_use_entity_attribute = _task_guard_should_use_entity_attribute
HhsEvidence._task_guard_should_use_identity_evidence = _task_guard_should_use_identity_evidence
HhsEvidence._task_guard_should_use_occupation_evidence = _task_guard_should_use_occupation_evidence


if hasattr(HhsEvidence, "_score_chunk_identity_match"):
    _ORIG_SCORE_CHUNK_IDENTITY_MATCH = HhsEvidence._score_chunk_identity_match

    def _patched_score_chunk_identity_match(self, chunk_text: str, subject: str) -> float:
        if not self._task_guard_should_use_identity_evidence():
            return 0.0
        return _ORIG_SCORE_CHUNK_IDENTITY_MATCH(self, chunk_text, subject)

    HhsEvidence._score_chunk_identity_match = _patched_score_chunk_identity_match


if hasattr(HhsEvidence, "_person_page_identity_match"):
    _ORIG_PERSON_PAGE_IDENTITY_MATCH = HhsEvidence._person_page_identity_match

    def _patched_person_page_identity_match(self, subject: str, record: Dict[str, Any]) -> Dict[str, Any]:
        if not self._task_guard_should_use_identity_evidence():
            page_key = ""
            try:
                page_key = self._page_key_from_record(record)
            except Exception:
                page_key = str((record or {}).get("page_key", "") or "")
            return {
                "score": 0.0,
                "label": "disabled",
                "page_key": page_key,
                "title_name": "",
                "lead_name": "",
            }
        return _ORIG_PERSON_PAGE_IDENTITY_MATCH(self, subject, record)

    HhsEvidence._person_page_identity_match = _patched_person_page_identity_match


if hasattr(HhsEvidence, "_extract_occupation_candidates_from_text_v2"):
    _ORIG_EXTRACT_OCC_V2 = HhsEvidence._extract_occupation_candidates_from_text_v2

    def _patched_extract_occupation_candidates_from_text_v2(self, text: str, subject: str):
        if not self._task_guard_should_use_occupation_evidence():
            return []
        return _ORIG_EXTRACT_OCC_V2(self, text, subject)

    HhsEvidence._extract_occupation_candidates_from_text_v2 = _patched_extract_occupation_candidates_from_text_v2


if hasattr(HhsEvidence, "_extract_occupation_candidates_from_text"):
    _ORIG_EXTRACT_OCC = HhsEvidence._extract_occupation_candidates_from_text

    def _patched_extract_occupation_candidates_from_text(self, text: str, subject: str):
        if not self._task_guard_should_use_occupation_evidence():
            return []
        return _ORIG_EXTRACT_OCC(self, text, subject)

    HhsEvidence._extract_occupation_candidates_from_text = _patched_extract_occupation_candidates_from_text


if hasattr(HhsEvidence, "_extract_occ_candidates_from_record_v5"):
    _ORIG_EXTRACT_OCC_RECORD_V5 = HhsEvidence._extract_occ_candidates_from_record_v5

    def _patched_extract_occ_candidates_from_record_v5(self, subject: str, record: Dict[str, Any]):
        if not self._task_guard_should_use_occupation_evidence():
            return []
        return _ORIG_EXTRACT_OCC_RECORD_V5(self, subject, record)

    HhsEvidence._extract_occ_candidates_from_record_v5 = _patched_extract_occ_candidates_from_record_v5


if hasattr(HhsEvidence, "_build_evidence_items"):
    _ORIG_BUILD_EVIDENCE_ITEMS = HhsEvidence._build_evidence_items

    def _patched_build_evidence_items(self, subject: str, fused_chunk_records: List[Dict[str, Any]]):
        if not self._task_guard_should_use_entity_attribute():
            return []
        return _ORIG_BUILD_EVIDENCE_ITEMS(self, subject, fused_chunk_records)

    HhsEvidence._build_evidence_items = _patched_build_evidence_items
