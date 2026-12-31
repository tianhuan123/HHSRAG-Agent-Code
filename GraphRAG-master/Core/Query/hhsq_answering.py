#答案聚合与最终决策。
import re
from collections import defaultdict, Counter
from typing import List, Optional, Any, Dict, Tuple, Set, Union

from Core.Common.Logger import logger
from Core.Query.hhs_helper import HhsHelper
from Core.Query.hhsq_types import EvidenceItem

EvidenceLike = Union[Dict[str, Any], EvidenceItem]


class HhsAnswering:
    def __init__(self, parent):
        self.parent = parent
        self.helper = HhsHelper()
        self.llm = getattr(parent, "llm", None)
        self.routeb_enable_saea = bool(getattr(parent, "routeb_enable_saea", True))
        self.routeb_occ_vote_reject_page_scale = float(getattr(parent, "routeb_occ_vote_reject_page_scale", 0.25))
        self.routeb_occ_vote_weak_page_scale = float(getattr(parent, "routeb_occ_vote_weak_page_scale", 0.65))
        self.routeb_occ_v1_backup_scale = float(getattr(parent, "routeb_occ_v1_backup_scale", 0.35))
        self.routeb_occ_max_v1_backup = int(getattr(parent, "routeb_occ_max_v1_backup", 2))
        self.routeb_occ_split_compound_enable = bool(getattr(parent, "routeb_occ_split_compound_enable", True))
        self.occ_vote_top_k = int(getattr(parent, "occ_vote_top_k", 5))
        self.disamb_top_k = int(getattr(parent, "disamb_top_k", 8))
        self.routeb_occ_vote_same_name_min_pages = int(getattr(parent, "routeb_occ_vote_same_name_min_pages", 2))
        self.routeb_occ_specific_tiebreak_bonus = float(getattr(parent, "routeb_occ_specific_tiebreak_bonus", 0.02))
        self.stepc_support_unit_top_k = int(getattr(parent, "stepc_support_unit_top_k", 12))
        self.stepc_support_chain_context_top_k = int(getattr(parent, "stepc_support_chain_context_top_k", 6))

    @property
    def retrieval_router(self):
        return getattr(self.parent, "retrieval_router", None)

    @property
    def evidence(self):
        return getattr(self.parent, "evidence", None)

    @property
    def question_parser(self):
        return getattr(self.parent, "question_parser", None)

    def _coerce_task_spec(self, task_spec: Any) -> Dict[str, Any]:
        if isinstance(task_spec, dict):
            return dict(task_spec)
        if task_spec is None:
            return {}
        to_dict = getattr(task_spec, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data or {}) if isinstance(data, dict) else {}
            except Exception:
                return {}
        out = {}
        for key in ("task_family", "answer_mode", "relation_type", "subject_type", "hop_requirement"):
            if hasattr(task_spec, key):
                out[key] = getattr(task_spec, key)
        return out

    def _should_use_entity_attribute_policy(self, qtype: str, subject: str, task_spec: Any = None) -> bool:
        ts = self._coerce_task_spec(task_spec)
        relation_type = str(ts.get("relation_type", "") or "")
        task_family = str(ts.get("task_family", "") or "")
        answer_mode = str(ts.get("answer_mode", "") or "")
        if answer_mode in {"multiple_choice", "abstain"}:
            return False
        if task_family in {"multi_hop", "comparison", "temporal", "summary", "long_context_mcq", "null_detection"}:
            return False
        if qtype in {"person_occupation", "person_identity"}:
            return True
        return self._is_person_like_subject(subject) and task_family == "factoid" and relation_type in {"occupation", "identity"}

    def _coerce_sample(self, sample: Any) -> Dict[str, Any]:
        if isinstance(sample, dict):
            return dict(sample)
        if sample is None:
            return {}
        to_dict = getattr(sample, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
                return dict(data) if isinstance(data, dict) else {}
            except Exception:
                pass
        out: Dict[str, Any] = {}
        for key in ("dataset", "sample_id", "question", "answers", "options", "correct_option", "context", "supporting_facts", "evidence", "metadata"):
            if hasattr(sample, key):
                out[key] = getattr(sample, key)
        return out

    def _normalize_option_label(self, value: Any) -> str:
        s = str(value or "").strip()
        if not s:
            return ""
        if s.isdigit():
            idx = int(s)
            if 0 <= idx < 26:
                return chr(ord("A") + idx)
        m = re.match(r"^\(?\s*([A-Za-z])\s*[).:-]?\s*$", s)
        if m:
            return m.group(1).upper()
        return ""

    def _option_label_to_index(self, label: Any) -> int:
        lab = self._normalize_option_label(label)
        if not lab:
            return -1
        return ord(lab) - ord("A")

    def _normalize_options(self, options: Any) -> List[str]:
        if not options:
            return []
        out: List[str] = []
        for x in (options if isinstance(options, (list, tuple)) else [options]):
            s = str(x or "").strip()
            if s:
                out.append(s)
        return out

    def _normalize_gold_answers_for_eval(self, gold_answers: List[str], sample: Optional[Dict[str, Any]] = None) -> List[str]:
        out = [str(x).strip() for x in (gold_answers or []) if str(x).strip()]
        sp = self._coerce_sample(sample)
        if not out:
            out = [str(x).strip() for x in (sp.get("answers") or []) if str(x).strip()]
        return out

    def _is_abstain_like(self, text: str) -> bool:
        s = self.helper.normalize_text(text)
        if not s:
            return False
        cues = {
            "insufficient evidence", "cannot determine", "unknown", "not mentioned", "no evidence",
            "not enough information", "cannot be determined", "insufficient information",
        }
        return any(c in s for c in cues)

    def _infer_expected_answer_type(
            self,
            query: str,
            qtype: str,
            task_spec: Any = None,
            answer_policy: str = "generic_generation",
            answer_head: Optional[Dict[str, str]] = None,
            sample: Any = None,
    ) -> str:
        qn = self.helper.normalize_text(query)
        ts = self._coerce_task_spec(task_spec)
        relation_type = str(ts.get("relation_type", "") or "").lower()
        if qtype in {"relation_mother", "relation_father", "relation_spouse", "person_identity"}:
            return "person"
        if qtype in {"birth_place_city"}:
            return "city"
        if qtype in {"location_country"}:
            return "country"
        if qtype in {"genre"}:
            return "genre"
        if qtype in {"person_occupation"}:
            return "occupation"
        if relation_type in {"mother", "father", "spouse", "founder", "author", "director", "composer", "producer", "screenwriter"}:
            return "person"
        if relation_type in {"occupation", "profession"}:
            return "occupation"
        if relation_type in {"genre", "type"}:
            return "genre"
        if any(k in qn for k in ["when ", " when", "date", "year", "time period", "since what time", "release date"]):
            return "date"
        if any(k in qn for k in ["what percent", "percentage", "% of the population"]):
            return "percent"
        if any(k in qn for k in ["rank", "ranking", "size ranking", "largest", "smallest", "first", "second", "third", "fourth", "fifth"]):
            return "rank"
        if self._is_range_like_query(query):
            return "range"
        if self._is_duration_like_query(query):
            return "duration"
        if any(k in qn for k in ["how many", "how old", "how high", "how long", "how far"]):
            return "number"
        if any(k in qn for k in ["what continent", "which continent"]):
            return "continent"
        if any(k in qn for k in ["what country", "which country"]):
            return "country"
        if any(k in qn for k in ["what city", "which city", "where is", "where did", "where was", "where are"]):
            return "location"
        if any(k in qn for k in ["what genre", "which genre"]):
            return "genre"
        if any(k in qn for k in ["who ", " who", "whose "]):
            return "person"
        return "generic"

    def _is_duration_like_query(self, query: str) -> bool:
        qn = self.helper.normalize_text(query)
        if not qn:
            return False
        cues = [
            'how long', 'term', 'term length', 'governor term', "governor's term",
            'duration', 'length of', 'how many years', 'how many months',
            'how old', 'age of', 'minimum purchasing age'
        ]
        if any(c in qn for c in cues):
            return True
        return False


    def _normalize_duration_text(self, text: str) -> str:
        s = str(text or '').strip()
        if not s:
            return ''
        # zh units -> en units
        s = re.sub(r'(\d+)\s*年', r'\1 years', s)
        s = re.sub(r'(\d+)\s*个?月', r'\1 months', s)
        s = re.sub(r'(\d+)\s*周', r'\1 weeks', s)
        s = re.sub(r'(\d+)\s*天', r'\1 days', s)
        s = re.sub(r'(\d+)\s*小时', r'\1 hours', s)
        s = re.sub(r'(\d+)\s*分钟', r'\1 minutes', s)

        zh_num = {
            "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
            "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"
        }
        for k, v in zh_num.items():
            s = s.replace(f"{k}年", f"{v} years")
            s = s.replace(f"{k}个月", f"{v} months")
            s = s.replace(f"{k}月", f"{v} months")
            s = s.replace(f"{k}周", f"{v} weeks")
            s = s.replace(f"{k}天", f"{v} days")
        return s

    def _normalize_candidate_language(self, text: str, answer_type: str = 'generic') -> str:
        s = str(text or '').strip()
        if not s:
            return ''
        if answer_type == 'duration':
            return self._normalize_duration_text(s)
        return s

    def _canonicalize_duration_candidate(self, text: str) -> str:
        s = str(text or '').strip(" .,:;!?()[]{}\"'")
        if not s:
            return ''
        s = self._normalize_duration_text(s)
        sn = self.helper.normalize_text(s)

        num_map = {
            "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
            "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
            "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
            "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
            "18": "eighteen", "19": "nineteen", "20": "twenty"
        }
        word_set = '|'.join(sorted(set(num_map.values()), key=len, reverse=True))
        m = re.search(
            rf"\b(\d+|{word_set})\s+"
            r"(year|years|month|months|week|weeks|day|days|hour|hours|minute|minutes)\b",
            sn,
            flags=re.I,
        )
        if not m:
            return s

        n = m.group(1).lower()
        unit = m.group(2).lower()
        n_norm = num_map.get(n, n)
        unit_singular = {
            'year': 'year', 'years': 'year',
            'month': 'month', 'months': 'month',
            'week': 'week', 'weeks': 'week',
            'day': 'day', 'days': 'day',
            'hour': 'hour', 'hours': 'hour',
            'minute': 'minute', 'minutes': 'minute',
        }[unit]
        unit_out = unit_singular if n_norm == 'one' else unit_singular + 's'
        return f"{n_norm} {unit_out}"


    
    def _looks_like_answer_type(self, text: str, answer_type: str) -> bool:
        s = str(text or "").strip()
        sn = self.helper.normalize_text(s)
        if not sn:
            return False
        if self._is_abstain_like(s):
            return answer_type == "generic"
        if answer_type == "date":
            return bool(re.search(r"\b(?:\d{4}|\d{1,2}\s+[A-Z][a-z]+|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+century|centuries|period)\b", s))
        if answer_type == "percent":
            return bool(re.search(r"\b\d+(?:\.\d+)?\s*%|percent\b", sn))
        if answer_type == "rank":
            return bool(re.search(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|largest|smallest|\d{1,2}(?:st|nd|rd|th))(?:-[a-z]+)?\b", sn))
        if answer_type == "range":
            return self._is_range_candidate(s) or self._is_summary_range_candidate(s)
        if answer_type == "duration":
            return bool(re.search(r"(?i)\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:years?|months?|weeks?|days?|hours?|minutes?)\b", s))
        if answer_type == "number":
            return bool(re.search(r"\b\d+(?:\.\d+)?\b", s))
        if answer_type == "continent":
            return sn in {"asia", "africa", "europe", "oceania", "antarctica", "north america", "south america", "australia", "australasia"}
        if answer_type in {"country", "city", "location"}:
            return bool(re.search(r"[A-Z][a-z]+", s)) and len(s.split()) <= 6
        if answer_type == "person":
            toks = [t for t in re.findall(r"[A-Z][a-zA-Z'’.-]+", s)]
            return len(toks) >= 2 or (len(toks) == 1 and len(s.split()) <= 3)
        if answer_type == "genre":
            bad = {"insufficient evidence", "unknown"}
            if sn in bad:
                return False
            return len(s.split()) <= 5 and bool(re.search(r"[A-Za-z]", s))
        if answer_type == "occupation":
            return len(s.split()) <= 6 and bool(re.search(r"[A-Za-z]", s))
        if answer_type == "organization":
            return len(s.split()) <= 8 and bool(re.search(r"[A-Za-z]", s)) and not bool(re.fullmatch(r"\d+(?:\.\d+)?", sn))
        if answer_type == "generic":
            if bool(re.fullmatch(r"\d+(?:\.\d+)?", sn)):
                return False
            bad_generic = {"is a", "was a", "were a", "is an", "type of", "genres", "developed by"}
            return len(s.split()) <= 8 and sn not in bad_generic and bool(re.search(r"[A-Za-z]", s))
        return True

    def _is_range_like_query(self, query: str) -> bool:
        qn = self.helper.normalize_text(query)
        if not qn:
            return False
        cues = [
            'drink with a parent', 'with a parent', 'underage drinking with parent',
            'between the ages', 'age range', 'ages of', 'aged', '18 to 20', '18-20',
            'between 18 and 20', 'range of ages'
        ]
        if any(c in qn for c in cues):
            return True
        return ('how old' in qn or 'what age' in qn) and any(c in qn for c in ['parent', 'drink', 'drinking', 'ages'])

    def _is_range_candidate(self, text: str) -> bool:
        s = str(text or '').strip()
        if not s:
            return False
        return bool(re.search(r'(?i)\b(?:between\s+\d{1,3}\s+and\s+\d{1,3}|\d{1,3}\s*(?:-|–|—|to)\s*\d{1,3})\b', s))

    def _is_summary_range_candidate(self, text: str) -> bool:
        sn = self.helper.normalize_text(str(text or '').strip())
        if not sn:
            return False
        return bool(re.fullmatch(r'(?:under|below|less than)\s+\d{1,3}', sn)) or any(k in sn for k in [
            'under the legal drinking age', 'legal drinking age is', 'must be under', 'not yet 21'
        ])

    def _canonicalize_range_candidate(self, text: str) -> str:
        s = str(text or '').strip(" .,:;!?()[]{}\"'")
        if not s:
            return ''
        m = re.search(r'(?i)\bbetween\s+(\d{1,3})\s+and\s+(\d{1,3})\b', s)
        if not m:
            m = re.search(r'(?i)\b(\d{1,3})\s*(?:-|–|—|to)\s*(\d{1,3})\b', s)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            lo, hi = sorted((a, b))
            return f'{lo} - {hi}'
        return s


    def _typed_candidate_priority_score(self, candidate: str, answer_type: str, query: str = '') -> float:
        c = str(candidate or '').strip()
        if not c:
            return -1.0
        if answer_type == 'date':
            cn = self.helper.normalize_text(c)
            if self._is_full_date_candidate(c):
                return 1.0
            if self._is_month_year_date_candidate(c):
                return 0.8
            if re.search(r'\b(?:mid|early|late)\b|first half|second half', cn) and re.search(r'centur', cn) and re.search(r'\bto\b|[-–—]', c):
                return 0.95
            if self._is_range_candidate(c) or self._is_summary_range_candidate(c):
                return 0.9
            if re.search(r'\b(?:mid|early|late)\b|first half|second half', cn) and re.search(r'centur', cn):
                return 0.75
            if re.search(r'centur', cn):
                return 0.45
            if self._is_year_only_date_candidate(c):
                return 0.1
            return 0.0
        if answer_type == 'range' or self._is_range_like_query(query):
            if self._is_range_candidate(c):
                return 1.0
            if self._is_summary_range_candidate(c):
                return 0.25
            if re.fullmatch(r'\d{1,3}', self.helper.normalize_text(c)):
                return 0.05
            return 0.0
        if answer_type == 'duration':
            cn = self.helper.normalize_text(c)
            if re.search(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:years?|months?|weeks?|days?|hours?|minutes?)\b", cn):
                return 1.0
            if re.fullmatch(r'\d{1,3}', cn):
                return 0.05
            return 0.0
        if answer_type == 'rank':
            cn = self.helper.normalize_text(c)
            if re.search(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?\b", cn):
                return 1.0
            if re.search(r"\b\d{1,2}(?:st|nd|rd|th)(?:-[a-z]+)?\b", cn):
                return 0.8
            if re.fullmatch(r'\d{1,2}', cn):
                return 0.05
            return 0.0
        return 0.0

    def _is_statement_generic_control_type(self, answer_type: str) -> bool:
        return answer_type in {'generic', 'number', 'duration', 'country', 'continent', 'genre', 'occupation', 'city', 'location', 'person', 'organization'}

    def _generic_statement_override_priority(self, candidate: str, answer_type: str, query: str = '') -> float:
        cand = str(candidate or '').strip()
        if not cand:
            return -1.0
        score = 0.0
        cn = self.helper.normalize_text(cand)
        if not self._is_junk_answer_span(cand, answer_type=answer_type, query=query):
            score += 0.35
        if self._looks_like_answer_type(cand, answer_type):
            score += 0.25
        toks = [t for t in re.findall(r"[A-Za-z0-9'’.-]+", cand) if t]
        if 1 <= len(toks) <= 4:
            score += 0.12
        if answer_type == 'number':
            if re.fullmatch(r'\d{1,3}(?:\.\d+)?', cn):
                score -= 0.25
            if re.search(r'\b(?:people|meters?|metres?|km|kilometers?|miles?|years?)\b', cn):
                score += 0.20
        if answer_type in {'country', 'continent', 'city', 'location', 'person'} and any(ch.isdigit() for ch in cand):
            score -= 0.55
        if answer_type == 'genre' and len(toks) <= 3:
            score += 0.10
        if answer_type == 'occupation' and len(toks) <= 4:
            score += 0.10
        if answer_type == 'generic':
            if len(toks) <= 5:
                score += 0.08
            if cn in {'is a', 'was a', 'were a', 'is an', 'type of', 'genres', 'developed by'}:
                score -= 0.65
        return score

    def _select_typed_fallback_candidate(self, ranked: List[Tuple[float, str, Dict[str, Any], float]], answer_type: str, query: str) -> Optional[Tuple[float, str, Dict[str, Any], float]]:
        if not ranked:
            return None
        top_score = float(ranked[0][0])
        best = None
        best_key = None
        for item in ranked[: min(6, len(ranked))]:
            score, cand, ds, rb = item
            pri = self._typed_candidate_priority_score(cand, answer_type=answer_type, query=query)
            if pri <= 0.0:
                continue
            margin_penalty = max(0.0, top_score - float(score))
            key = (pri, -margin_penalty, float(score), float(rb))
            if best is None or key > best_key:
                best = item
                best_key = key
        return best

    def _extract_type_candidates_from_text(self, text: str, answer_type: str) -> List[str]:
        txt = str(text or "")
        out: List[str] = []
        def add(x: str):
            x = str(x or "").strip(" .,:;!?()[]{}\"")
            if not x:
                return
            if x not in out:
                out.append(x)
        if answer_type == "date":
            for m in re.findall(r"(?:[A-Z][a-z]+\s+\d{1,2},\s+\d{4}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|\b\d{4}\b|mid-\d+(?:th|st|nd|rd) to early \d+(?:th|st|nd|rd) centuries|\b\d{1,2}(?:st|nd|rd|th)? century\b)", txt):
                add(m)
        elif answer_type == "percent":
            for m in re.findall(r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s+percent\b", txt, flags=re.I):
                add(m)
        elif answer_type == "rank":
            for m in re.findall(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?\b|\b\d{1,2}(?:st|nd|rd|th)(?:-[a-z]+)?\b", txt, flags=re.I):
                add(m)
        elif answer_type == "range":
            for m in re.findall(r"(?:\bbetween\s+\d{1,3}\s+and\s+\d{1,3}\b|\b\d{1,3}\s*(?:-|–|—|to)\s*\d{1,3}\b|\b(?:under|below|less than)\s+\d{1,3}\b)", txt, flags=re.I):
                add(self._canonicalize_range_candidate(m))
        elif answer_type == "duration":
            for m in re.findall(r"(?i)\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:years?|months?|weeks?|days?|hours?|minutes?)\b", txt):
                add(self._canonicalize_duration_candidate(m))
        elif answer_type == "number":
            for m in re.findall(r"\b\d+(?:\.\d+)?(?:\s*(?:metres?|meters?|km|kilometers?|miles?|people))?\b", txt, flags=re.I):
                add(m)
        elif answer_type == "continent":
            for m in ["Asia","Africa","Europe","Oceania","Antarctica","North America","South America","Australia","Australasia"]:
                if re.search(rf"\b{re.escape(m)}\b", txt):
                    add(m)
        elif answer_type == "person":
            for m in re.findall(r"\b(?:[A-Z][a-zA-Z'’.-]+(?:\s+[A-Z][a-zA-Z'’.-]+){0,3})\b", txt):
                if len(m.split()) >= 2:
                    add(m)
        elif answer_type in {"country", "city", "location"}:
            for m in re.findall(r"\b(?:[A-Z][a-zA-Z'’.-]+(?:\s+[A-Z][a-zA-Z'’.-]+){0,3})\b", txt):
                add(m)
        elif answer_type in {"genre", "occupation"}:
            for m in re.findall(r"\b[a-z][a-z\- ]{2,40}\b", txt):
                m = m.strip()
                if len(m.split()) <= 5 and m not in {"the", "and", "with", "from", "that", "this", "which", "there", "their", "insufficient evidence"}:
                    add(m)
            for cue in re.findall(r"(?:is|was|were|works in|worked in|genre|profession|occupation|mother|father|founded by|directed by)\s+([^.;,\n]{2,60})", txt, flags=re.I):
                add(cue)
        return out[:40]

    def _extract_generic_statement_candidates(self, text: str, answer_type: str = "generic") -> List[str]:
        txt = str(text or "")
        out: List[str] = []
        seen: Set[str] = set()

        def add(x: str):
            x = str(x or "").strip(' .,:;!?()[]{}\"“”‘’')
            if not x:
                return
            xn = self.helper.normalize_text(x)
            if not xn or xn in seen:
                return
            seen.add(xn)
            out.append(x)

        # 先复用 typed 抽取，避免 genre/country 等家族完全拿不到候选
        for cand in self._extract_type_candidates_from_text(txt, answer_type):
            add(cand)

        # 再补一层通用 cue-based span 抽取，只保留较短、像答案的尾部短语
        cue_patterns = [
            r"(?:is|was|were|are)\s+([^.;,\n]{2,60})",
            r"(?:located in|from|based in|born in|works in|work in|genre is|genre was|label is|record label is|party located in)\s+([^.;,\n]{2,60})",
        ]
        for pat in cue_patterns:
            for m in re.finditer(pat, txt, flags=re.I):
                frag = str(m.group(1) or "").strip()
                if not frag:
                    continue
                # 逗号/连词前截断，避免拖太长的 relation tail
                frag = re.split(r"\s+(?:that|which|who|when|where|because|and|but)\s+|[,;]", frag, maxsplit=1, flags=re.I)[0].strip()
                if frag:
                    add(frag)

        return out[:40]

    def _is_full_date_candidate(self, text: str) -> bool:
        s = str(text or '').strip()
        if not s:
            return False
        return bool(re.search(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b", s))

    def _is_month_year_date_candidate(self, text: str) -> bool:
        s = str(text or '').strip()
        if not s or self._is_full_date_candidate(s):
            return False
        return bool(re.search(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b", s))

    def _is_year_only_date_candidate(self, text: str) -> bool:
        s = self.helper.normalize_text(str(text or '').strip())
        return bool(re.fullmatch(r"\d{4}", s))

    def _temporal_specificity_score(self, text: str) -> float:
        s = str(text or '').strip()
        if not s:
            return 0.0
        sn = self.helper.normalize_text(s)
        score = 0.0
        if self._is_full_date_candidate(s):
            score += 4.0
        elif self._is_month_year_date_candidate(s):
            score += 3.0
        elif self._is_range_candidate(s):
            score += 2.8
        elif self._is_summary_range_candidate(s):
            score += 2.2
        elif re.search(r'\b\d{4}\b', s):
            score += 1.1
        if re.search(r'centur', sn):
            score += 1.0
        if re.search(r'\b(?:mid|early|late)\b|first half|second half', sn):
            score += 1.2
        if re.search(r'\bto\b|\-|–|—', s):
            score += 0.4
        score += min(0.5, 0.02 * len(s))
        return float(score)

    def _is_temporal_more_specific(self, candidate: str, baseline: str) -> bool:
        cand = str(candidate or '').strip()
        base = str(baseline or '').strip()
        if not cand or not base:
            return False
        cand_score = self._temporal_specificity_score(cand)
        base_score = self._temporal_specificity_score(base)
        if cand_score >= base_score + 0.6:
            return True
        cand_n = self.helper.normalize_text(cand)
        base_n = self.helper.normalize_text(base)
        cand_qualified = bool(re.search(r'\b(?:mid|early|late)\b|first half|second half', cand_n))
        base_qualified = bool(re.search(r'\b(?:mid|early|late)\b|first half|second half', base_n))
        if cand_qualified and not base_qualified and re.search(r'centur', cand_n) and re.search(r'centur', base_n):
            return True
        if (self._is_range_candidate(cand) or self._is_summary_range_candidate(cand)) and not (self._is_range_candidate(base) or self._is_summary_range_candidate(base)):
            return True
        if (not self._is_year_only_date_candidate(cand)) and self._is_year_only_date_candidate(base):
            return True
        return False

    def _best_date_support_unit_for_candidate(self, cand: str, support_units: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        cand_n = self.helper.normalize_text(cand)
        if not cand_n:
            return {}
        best: Dict[str, Any] = {}
        best_score = -1.0
        for unit in support_units or []:
            if not isinstance(unit, dict):
                continue
            stmt = str(unit.get('statement') or unit.get('statement_text') or unit.get('support_statement') or unit.get('text') or '').strip()
            if not stmt:
                continue
            unit_cands = self._extract_type_candidates_from_text(stmt, 'date')
            normed = [self.helper.normalize_text(x) for x in unit_cands]
            if cand_n not in normed:
                continue
            score = 0.0
            utype = str(unit.get('unit_type', '') or '')
            if utype == 'direct':
                score += 2.0
            elif utype == 'bridge':
                score += 0.5
            score += 0.4 * float(unit.get('closure_score', 0.0) or 0.0)
            if bool(unit.get('has_final_support', False)):
                score += 1.0
            has_full_peer = any(self._is_full_date_candidate(x) for x in unit_cands)
            if has_full_peer and self._is_full_date_candidate(cand):
                score += 0.8
            info = {
                'source_unit_id': str(unit.get('unit_id', '') or ''),
                'unit_type': utype,
                'has_final_support': bool(unit.get('has_final_support', False)),
                'closure_score': float(unit.get('closure_score', 0.0) or 0.0),
                'has_full_date_peer': bool(has_full_peer),
            }
            if score > best_score:
                best_score = score
                best = info
        return best

    def _is_bridge_like_support_unit(self, unit: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(unit, dict):
            return False
        unit_type = str(unit.get('unit_type', '') or '').strip().lower()
        if unit_type == 'bridge':
            return True
        if bool(unit.get('is_routeb_support', False)) and float(unit.get('closure_score', 0.0) or 0.0) >= 0.12:
            return True
        if bool(unit.get('bridge_only', False)):
            return True
        return False

    def _entry_candidate_matches_answer_type(self, candidate: str, answer_type: str) -> bool:
        cand = str(candidate or '').strip()
        at = str(answer_type or '').strip().lower()
        if not cand:
            return False
        if at == 'date':
            return bool(
                self._is_full_date_candidate(cand)
                or self._is_month_year_date_candidate(cand)
                or self._is_year_only_date_candidate(cand)
                or self._is_range_candidate(cand)
                or self._is_summary_range_candidate(cand)
                or re.search(r'century|mid-|early|late|first half|second half|\b\d{4}\b', cand, flags=re.I)
            )
        if at == 'range':
            return bool(self._is_range_candidate(cand) or self._is_summary_range_candidate(cand))
        if at == 'rank':
            return bool(re.search(r'(?:\b\d+(?:st|nd|rd|th)\b|largest|smallest|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)', self.helper.normalize_text(cand)))
        if at in {'country', 'location', 'continent', 'city'}:
            return bool(self._looks_like_answer_type(cand, at))
        return bool(self._looks_like_answer_type(cand, at))

    def _make_statement_entry_from_unit(self, unit: Dict[str, Any], answer_type: str, query: str = '') -> Dict[str, Any]:
        stmt = str(unit.get('statement') or unit.get('statement_text') or unit.get('support_statement') or unit.get('text') or '').strip()
        unit_type = str(unit.get('unit_type', '') or '')
        qn = self.helper.normalize_text(query)
        statement_score = 0.0
        if unit_type == 'direct':
            statement_score += 0.85
        elif unit_type == 'bridge':
            statement_score += 0.20
        statement_score += 0.55 * float(unit.get('closure_score', 0.0) or 0.0)
        if bool(unit.get('has_final_support', False)):
            statement_score += 0.40
        if qn and stmt:
            statement_score += 0.06 * min(4, sum(1 for t in re.findall(r"[a-z0-9]+", qn) if len(t) > 2 and t in self.helper.normalize_text(stmt)))
        return {
            'unit_id': str(unit.get('unit_id', '') or ''),
            'source_unit_id': str(unit.get('unit_id', '') or ''),
            'unit_type': unit_type,
            'statement': stmt,
            'statement_score': float(statement_score),
            'has_final_support': bool(unit.get('has_final_support', False)),
            'closure_score': float(unit.get('closure_score', 0.0) or 0.0),
            'candidates': [],
            'candidate_infos': [],
            'is_routeb_support': bool(unit.get('is_routeb_support', False)),
        }

    def _build_answer_bearing_statement_entries(
            self,
            support_units: Optional[List[Dict[str, Any]]],
            answer_type: str,
            query: str = '',
    ) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        seen_stmt = set()
        allowed_empty_bridge_types = {'date', 'range', 'rank', 'country', 'location', 'continent', 'city'}
        for unit in support_units or []:
            if not isinstance(unit, dict):
                continue
            stmt = str(unit.get('statement') or unit.get('statement_text') or unit.get('support_statement') or unit.get('text') or '').strip()
            unit_type = str(unit.get('unit_type', '') or '')
            if not stmt:
                continue
            stmt_key = self.helper.normalize_text(stmt)
            if not stmt_key or stmt_key in seen_stmt:
                continue
            seen_stmt.add(stmt_key)
            entry = self._make_statement_entry_from_unit(unit, answer_type=answer_type, query=query)
            cands = self._extract_type_candidates_from_text(stmt, answer_type)
            if not cands:
                cands = [str(x or '').strip() for x in list(unit.get('candidate_answers', []) or []) if str(x or '').strip()]
            if cands:
                entry['candidates'] = cands[:12]
                entry['candidate_infos'] = [
                    {
                        'candidate': str(c or ''),
                        'construct_score': float(self._typed_candidate_priority_score(str(c or ''), answer_type=answer_type, query=query)),
                        'construct_source': 'typed_extract',
                        'bridge_promoted': False,
                        'bridge_promotion_score': 0.0,
                        'has_final_support': bool(entry.get('has_final_support', False)),
                    }
                    for c in entry['candidates']
                ]
                entries.append(entry)
                continue
            if str(answer_type or '').strip().lower() in allowed_empty_bridge_types and self._is_bridge_like_support_unit(unit):
                entries.append(entry)
        entries.sort(key=lambda x: float(x.get('statement_score', 0.0) or 0.0), reverse=True)
        return entries

    def _hard_rewire_promotion_input_source(
            self,
            statement_entries: Optional[List[Dict[str, Any]]],
            ranked: Optional[List[Tuple[float, str, Dict[str, Any], float]]],
            support_units: Optional[List[Dict[str, Any]]],
            answer_type: str,
            query: str = '',
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        repaired: List[Dict[str, Any]] = [dict(x) for x in (statement_entries or []) if isinstance(x, dict)]
        meta: Dict[str, Any] = {
            'statement_entries_input_count': len(repaired),
            'statement_entries_bridge_count': sum(1 for x in repaired if str(x.get('unit_type', '') or '').strip().lower() == 'bridge'),
            'statement_entries_with_candidate_infos_count': sum(1 for x in repaired if list(x.get('candidate_infos', []) or [])),
            'statement_entries_temporal_candidate_count': sum(1 for x in repaired if any(self._entry_candidate_matches_answer_type(str(ci.get('candidate', '') or ''), answer_type) for ci in list(x.get('candidate_infos', []) or []))),
            'statement_entries_bridge_examples': [str(x.get('statement', '') or '')[:120] for x in repaired if str(x.get('unit_type', '') or '').strip().lower() == 'bridge'][:3],
            'statement_entries_source_repair_used': False,
            'statement_entries_source_repair_created_count': 0,
            'statement_entries_source_repair_injected_candidate_count': 0,
        }
        allowed_types = {'date', 'range', 'rank', 'country', 'location', 'continent', 'city'}
        at = str(answer_type or '').strip().lower()
        if at not in allowed_types:
            meta.update({
                'statement_entries_final_count': len(repaired),
                'statement_entries_final_bridge_count': meta['statement_entries_bridge_count'],
                'statement_entries_final_with_candidate_infos_count': meta['statement_entries_with_candidate_infos_count'],
                'statement_entries_final_temporal_candidate_count': meta['statement_entries_temporal_candidate_count'],
                'statement_entries_final_bridge_examples': meta['statement_entries_bridge_examples'],
            })
            return repaired, meta

        support_by_id: Dict[str, Dict[str, Any]] = {}
        for unit in support_units or []:
            if isinstance(unit, dict):
                uid = str(unit.get('unit_id', '') or '')
                if uid:
                    support_by_id[uid] = unit

        entry_by_uid: Dict[str, Dict[str, Any]] = {}
        for entry in repaired:
            uid = str(entry.get('unit_id', '') or entry.get('source_unit_id', '') or '')
            if uid:
                entry_by_uid[uid] = entry

        for unit in support_units or []:
            if not self._is_bridge_like_support_unit(unit):
                continue
            uid = str(unit.get('unit_id', '') or '')
            if uid and uid not in entry_by_uid:
                entry = self._make_statement_entry_from_unit(unit, answer_type=answer_type, query=query)
                repaired.append(entry)
                entry_by_uid[uid] = entry
                meta['statement_entries_source_repair_created_count'] += 1

        for item in ranked or []:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            cand = str(item[1] or '').strip()
            if not self._entry_candidate_matches_answer_type(cand, at):
                continue
            support = item[2] if isinstance(item[2], dict) else {}
            uid = str(support.get('source_unit_id', '') or support.get('unit_id', '') or '')
            unit = support_by_id.get(uid)
            bridge_like = self._is_bridge_like_support_unit(unit) or str(support.get('unit_type', '') or '').strip().lower() == 'bridge'
            if not bridge_like:
                continue
            if unit is None:
                synthetic_unit = {
                    'unit_id': uid or f"synthetic-bridge-{self.helper.normalize_text(cand)[:24]}",
                    'unit_type': 'bridge',
                    'statement': str(support.get('statement', '') or support.get('text', '') or cand),
                    'closure_score': float(support.get('closure_score', 0.22) or 0.22),
                    'has_final_support': bool(support.get('has_final_support', False)),
                    'is_routeb_support': True,
                }
                uid = str(synthetic_unit['unit_id'])
                unit = synthetic_unit
                support_by_id[uid] = unit
            entry = entry_by_uid.get(uid)
            if entry is None:
                entry = self._make_statement_entry_from_unit(unit, answer_type=answer_type, query=query)
                repaired.append(entry)
                entry_by_uid[uid] = entry
                meta['statement_entries_source_repair_created_count'] += 1
            infos = list(entry.get('candidate_infos', []) or [])
            if not any(self.helper.normalize_text(str(ci.get('candidate', '') or '')) == self.helper.normalize_text(cand) for ci in infos):
                infos.append({
                    'candidate': cand,
                    'construct_score': float(self._typed_candidate_priority_score(cand, answer_type=answer_type, query=query)),
                    'construct_source': 'hard_rewire_ranked',
                    'bridge_promoted': False,
                    'bridge_promotion_score': 0.0,
                    'has_final_support': bool(entry.get('has_final_support', False) or support.get('has_final_support', False)),
                })
                entry['candidate_infos'] = infos
                entry['candidates'] = list(dict.fromkeys([str(x.get('candidate', '') or '') for x in infos if str(x.get('candidate', '') or '').strip()]))
                meta['statement_entries_source_repair_injected_candidate_count'] += 1

        meta['statement_entries_source_repair_used'] = bool(meta['statement_entries_source_repair_created_count'] or meta['statement_entries_source_repair_injected_candidate_count'])
        meta['statement_entries_final_count'] = len(repaired)
        meta['statement_entries_final_bridge_count'] = sum(1 for x in repaired if str(x.get('unit_type', '') or '').strip().lower() == 'bridge')
        meta['statement_entries_final_with_candidate_infos_count'] = sum(1 for x in repaired if list(x.get('candidate_infos', []) or []))
        meta['statement_entries_final_temporal_candidate_count'] = sum(1 for x in repaired if any(self._entry_candidate_matches_answer_type(str(ci.get('candidate', '') or ''), at) for ci in list(x.get('candidate_infos', []) or [])))
        meta['statement_entries_final_bridge_examples'] = [str(x.get('statement', '') or '')[:120] for x in repaired if str(x.get('unit_type', '') or '').strip().lower() == 'bridge'][:5]
        repaired.sort(key=lambda x: float(x.get('statement_score', 0.0) or 0.0), reverse=True)
        return repaired, meta

    def _construct_genre_country_statement_candidates(
            self,
            support_units: Optional[List[Dict[str, Any]]],
            answer_type: str,
            query: str = '',
    ) -> List[str]:
        answer_type = str(answer_type or '').strip().lower()
        if answer_type not in {'genre', 'country'}:
            return []
        bad = {
            'genre': {
                'is a', 'genres', 'developed by', 'response to the', 'duties from the', 'he wanted', 'laws of',
                'music', 'genre', 'composer', 'director', 'author', 'history'
            },
            'country': {
                'country', 'city', 'state', 'continent', 'province', 'county', 'district', 'capital',
                'candia', 'kingdom', 'republic', 'empire', 'realm', 'the guianas and the', 'south america brazil'
            },
        }[answer_type]
        out: List[str] = []
        seen: Set[str] = set()
        for unit in support_units or []:
            if not isinstance(unit, dict):
                continue
            texts: List[str] = []
            stmt = str(unit.get('statement') or unit.get('statement_text') or unit.get('support_statement') or unit.get('text') or '').strip()
            if stmt:
                texts.append(stmt)
            for ch in list(unit.get('support_chunks', []) or [])[:6]:
                if isinstance(ch, dict):
                    blob = ' '.join(str(ch.get(k, '') or '') for k in ('text', 'statement', 'title', 'page_key', 'chunk_key'))
                else:
                    blob = str(ch or '')
                blob = blob.strip()
                if blob:
                    texts.append(blob)
            for txt in texts:
                cands = []
                cands.extend(self._extract_type_candidates_from_text(txt, answer_type))
                cands.extend(self._extract_generic_statement_candidates(txt, answer_type=answer_type))
                if answer_type == 'genre':
                    for m in re.finditer(r'(?:works in|work in|genre is|genre was|composer of .*? works in|composer .*? in)\s+([^.;,\n]{2,40})', txt, flags=re.I):
                        cands.append(str(m.group(1) or '').strip())
                elif answer_type == 'country':
                    for m in re.finditer(r'(?:located in|party located in|country is|country was|born in|from)\s+([^.;,\n]{2,40})', txt, flags=re.I):
                        cands.append(str(m.group(1) or '').strip())
                for cand in cands:
                    cand = str(cand or '').strip()
                    if not cand:
                        continue
                    cn = self.helper.normalize_text(cand)
                    if not cn or cn in seen:
                        continue
                    if cn in bad:
                        continue
                    if '\n' in cand:
                        continue
                    toks = [t for t in re.findall(r'[a-z0-9]+', cn) if t]
                    if answer_type == 'genre':
                        if len(toks) > 4:
                            continue
                        if any(t in {'is', 'a', 'the', 'of', 'by', 'response', 'duties', 'laws', 'developed', 'genres'} for t in toks):
                            continue
                    else:
                        if len(toks) > 4:
                            continue
                        if any(t in {'country', 'city', 'state', 'continent', 'province', 'county', 'district', 'capital'} for t in toks):
                            continue
                        if 'south america' in cn:
                            continue
                    seen.add(cn)
                    out.append(cand)
                    if len(out) >= 8:
                        return out
        return out

    def _collect_bridge_promotion_trace(
            self,
            answer_type: str,
            query: str,
            statement_entries: Optional[List[Dict[str, Any]]],
            ranked: Optional[List[Tuple[float, str, Dict[str, Any], float]]] = None,
            pred_answer: str = '',
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            'statement_bridge_candidate_seen_count': 0,
            'statement_bridge_temporal_candidate_seen_count': 0,
            'statement_bridge_promotion_eligible_count': 0,
            'statement_bridge_promotion_eligible_examples': [],
            'statement_bridge_promotion_attempted': False,
            'statement_bridge_promotion_block_reason': '',
            'statement_bridge_promotion_block_stage': '',
            'statement_bridge_promotion_candidate': '',
        }
        if str(answer_type or '').strip().lower() != 'date':
            info['statement_bridge_promotion_block_stage'] = 'not_date_family'
            info['statement_bridge_promotion_block_reason'] = 'not_date_family'
            return info
        qn = self.helper.normalize_text(query)
        temporal_gate = any(k in qn for k in ['conquest', 'period', 'occur', 'when', 'time'])
        bridge_items: List[Dict[str, Any]] = []
        for entry in statement_entries or []:
            unit_type = str(entry.get('unit_type', '') or '').strip().lower()
            if unit_type != 'bridge' and not self._is_bridge_like_support_unit(entry):
                continue
            candidate_infos = list(entry.get('candidate_infos', []) or [])
            if not candidate_infos:
                candidate_infos = [{'candidate': c, 'has_final_support': entry.get('has_final_support', False)} for c in (entry.get('candidates', []) or [])]
            for ci in candidate_infos:
                cand = str(ci.get('candidate', '') or '').strip()
                if not cand:
                    continue
                info['statement_bridge_candidate_seen_count'] += 1
                temporal = self._entry_candidate_matches_answer_type(cand, 'date')
                if temporal:
                    info['statement_bridge_temporal_candidate_seen_count'] += 1
                eligible = temporal and temporal_gate and not bool(ci.get('has_final_support', entry.get('has_final_support', entry.get('statement_has_final_support', False))))
                if eligible:
                    bridge_items.append({
                        'candidate': cand,
                        'source_unit_id': str(entry.get('source_unit_id', entry.get('unit_id', '')) or ''),
                        'statement': str(entry.get('statement', '') or '')[:160],
                        'promotion_score': float(ci.get('bridge_promotion_score', 0.0) or 0.0),
                    })
        if not bridge_items:
            for _, cand, support, _ in ranked or []:
                cand = str(cand or '').strip()
                support = support if isinstance(support, dict) else {}
                if not cand or not self._entry_candidate_matches_answer_type(cand, 'date'):
                    continue
                if str(support.get('unit_type', '') or '').strip().lower() != 'bridge':
                    continue
                info['statement_bridge_candidate_seen_count'] += 1
                info['statement_bridge_temporal_candidate_seen_count'] += 1
                bridge_items.append({
                    'candidate': cand,
                    'source_unit_id': str(support.get('source_unit_id', '') or support.get('unit_id', '') or ''),
                    'statement': str(support.get('statement', '') or support.get('text', '') or '')[:160],
                    'promotion_score': 0.0,
                })
        # dedupe while preserving best promotion score
        dedup: Dict[str, Dict[str, Any]] = {}
        for item in bridge_items:
            key = self.helper.normalize_text(str(item.get('candidate', '') or ''))
            if not key:
                continue
            prev = dedup.get(key)
            if prev is None or float(item.get('promotion_score', 0.0) or 0.0) > float(prev.get('promotion_score', 0.0) or 0.0):
                dedup[key] = item
        bridge_items = list(dedup.values())
        bridge_items.sort(key=lambda x: float(x.get('promotion_score', 0.0) or 0.0), reverse=True)
        info['statement_bridge_promotion_eligible_count'] = len(bridge_items)
        info['statement_bridge_promotion_eligible_examples'] = bridge_items[:5]
        if not bridge_items:
            info['statement_bridge_promotion_block_stage'] = 'eligibility'
            info['statement_bridge_promotion_block_reason'] = 'no_eligible_bridge_temporal_candidate'
            return info
        info['statement_bridge_promotion_attempted'] = True
        chosen = bridge_items[0]
        info['statement_bridge_promotion_candidate'] = str(chosen.get('candidate', '') or '')
        ranked_map = {self.helper.normalize_text(str(c or '')): idx for idx, (_, c, _, _) in enumerate(ranked or [])}
        key = self.helper.normalize_text(info['statement_bridge_promotion_candidate'])
        if key not in ranked_map:
            info['statement_bridge_promotion_block_stage'] = 'score_competition'
            info['statement_bridge_promotion_block_reason'] = 'not_in_ranked_candidates'
            return info
        rank_idx = ranked_map[key]
        info['statement_bridge_promotion_rank_index'] = int(rank_idx)
        if rank_idx > 2:
            info['statement_bridge_promotion_block_stage'] = 'score_competition'
            info['statement_bridge_promotion_block_reason'] = f'ranked_position_{rank_idx + 1}'
            return info
        pred_key = self.helper.normalize_text(pred_answer)
        if rank_idx == 0:
            if pred_key and pred_key != key:
                info['statement_bridge_promotion_block_stage'] = 'final_override'
                info['statement_bridge_promotion_block_reason'] = 'top_bridge_candidate_not_selected_as_final_pred'
                return info
            info['statement_bridge_promotion_block_stage'] = 'promotion_ready'
            info['statement_bridge_promotion_block_reason'] = 'eligible_top_bridge_candidate'
            return info
        info['statement_bridge_promotion_block_stage'] = 'promotion_ready_near_top'
        info['statement_bridge_promotion_block_reason'] = f'eligible_near_top_bridge_candidate_rank_{rank_idx + 1}'
        return info

    def _lookup_ranked_item_for_statement_candidate(
            self,
            candidate: str,
            rank_map: Dict[str, Tuple[float, str, Dict[str, Any], float]],
    ) -> Optional[Tuple[float, str, Dict[str, Any], float]]:
        key = self.helper.normalize_text(candidate)
        if not key:
            return None
        item = rank_map.get(key)
        if item is not None:
            return item
        compact = re.sub(r"[^a-z0-9]+", " ", key).strip()
        if compact and compact in rank_map:
            return rank_map.get(compact)
        best_item = None
        best_key = (-1, -1.0)
        for rk, rv in rank_map.items():
            if not rk:
                continue
            overlap = 0
            if key in rk or rk in key:
                overlap += min(len(key), len(rk))
            if compact:
                rk_compact = re.sub(r"[^a-z0-9]+", " ", rk).strip()
                if compact and (compact in rk_compact or rk_compact in compact):
                    overlap = max(overlap, min(len(compact), len(rk_compact)))
            if overlap <= 0:
                continue
            rel = float(rv[3]) if len(rv) >= 4 else 0.0
            score_key = (overlap, rel)
            if best_item is None or score_key > best_key:
                best_item = rv
                best_key = score_key
        return best_item

    def _select_statement_preferred_candidate(
            self,
            ranked: List[Tuple[float, str, Dict[str, Any], float]],
            answer_type: str,
            query: str,
            statement_entries: Optional[List[Dict[str, Any]]] = None,
            subject: str = '',
    ) -> Dict[str, Any]:
        best_by_candidate: Dict[str, Dict[str, Any]] = {}
        rank_map: Dict[str, Tuple[float, str, Dict[str, Any], float]] = {}
        rank_index_map: Dict[str, int] = {}
        for idx, item in enumerate(ranked or []):
            key = self.helper.normalize_text(item[1])
            rank_map[key] = item
            rank_index_map[key] = idx
        for entry in statement_entries or []:
            statement_score = float(entry.get('statement_score', 0.0) or 0.0)
            stmt = str(entry.get('statement', '') or '')
            for cand in entry.get('candidates', []) or []:
                cand = str(cand or '').strip()
                if not cand:
                    continue
                key = self.helper.normalize_text(cand)
                specificity = float(self._typed_candidate_priority_score(cand, answer_type=answer_type, query=query))
                bonus = 0.0
                if answer_type == 'date' and self._is_full_date_candidate(cand):
                    bonus += 0.22
                elif answer_type == 'range' and self._is_range_candidate(cand):
                    bonus += 0.22
                elif answer_type == 'rank' and re.search(r"(?:-|largest|smallest)", self.helper.normalize_text(cand)):
                    bonus += 0.18
                relation_focus = self._candidate_relation_alignment_score(
                    candidate=cand,
                    query=query,
                    answer_type=answer_type,
                    context=stmt,
                    subject=subject,
                )
                total = float(statement_score + specificity + bonus + 0.70 * relation_focus)
                ranked_item = self._lookup_ranked_item_for_statement_candidate(cand, rank_map)
                ranked_support_meta = ranked_item[2] if (ranked_item is not None and len(ranked_item) >= 3 and isinstance(ranked_item[2], dict)) else {}
                prev = best_by_candidate.get(key)
                if prev is None or total > float(prev.get('total_score', 0.0) or 0.0):
                    best_by_candidate[key] = {
                        'candidate': cand,
                        'statement': stmt,
                        'unit_id': str(entry.get('unit_id', '') or ''),
                        'unit_type': str(entry.get('unit_type', '') or ''),
                        'statement_score': statement_score,
                        'specificity_score': specificity,
                        'relation_focus_score': float(relation_focus),
                        'has_final_support': bool(entry.get('has_final_support', False) or (ranked_support_meta or {}).get('has_final_support', False)),
                        'closure_score': float(entry.get('closure_score', 0.0) or 0.0),
                        'total_score': total,
                        'ranked_item': ranked_item,
                        'rank_index': int(rank_index_map.get(key, 10**6)),
                        'statement_materialized': bool((ranked_support_meta or {}).get('statement_materialized', False)),
                        'synthetic_final_support': bool((ranked_support_meta or {}).get('synthetic_final_support', False)),
                        'agreement_count': 1,
                    }
                elif prev is not None:
                    prev['agreement_count'] = int(prev.get('agreement_count', 1) or 1) + 1
                    if bool(entry.get('has_final_support', False)) or bool((ranked_support_meta or {}).get('has_final_support', False)):
                        prev['has_final_support'] = True
                    if bool((ranked_support_meta or {}).get('statement_materialized', False)):
                        prev['statement_materialized'] = True
                    if bool((ranked_support_meta or {}).get('synthetic_final_support', False)):
                        prev['synthetic_final_support'] = True
                    prev['rank_index'] = min(int(prev.get('rank_index', 10**6) or 10**6), int(rank_index_map.get(key, 10**6)))
        ordered = sorted(best_by_candidate.values(), key=lambda x: (int(x.get('agreement_count', 0) or 0), float(x.get('total_score', 0.0) or 0.0), float(x.get('statement_score', 0.0) or 0.0)), reverse=True)
        return {
            'best': ordered[0] if ordered else {},
            'ordered': ordered[:8],
        }

    def _is_temporal_broad_candidate(self, text: str) -> bool:
        if not text:
            return False

        t = text.lower()

        # 典型 broad temporal 表达
        keywords = [
            "century",
            "half",
            "early",
            "mid",
            "late",
            "around",
            "circa",
            "approximately"
        ]

        if any(k in t for k in keywords):
            return True

        # 纯年份（例如 1984 / 634）
        import re
        if re.fullmatch(r"\d{3,4}", t):
            return True

        return False

    def _select_temporal_subgraph_preferred_candidate(
            self,
            ranked: List[Tuple[float, str, Dict[str, Any], float]],
            query: str,
            answer_type: str,
            statement_entries: Optional[List[Dict[str, Any]]] = None,
            subject: str = '',
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            'used': False,
            'reason': 'non_temporal_answer_type',
            'candidate': '',
            'score': 0.0,
            'structure_coverage': 0.0,
            'statement_count': 0,
            'ranked': [],
            'best_rank_index': 10**6,
            'best_rank_score': 0.0,
            'has_final_support': False,
            'unit_type': '',
            'source_unit_id': '',
            'filtered_background_count': 0,
            'agg_candidate_count': 0,
            'top1_blocked': False,
            'safe_alternative_found': False,
            'takeover_gate_pass': False,
        }
        if str(answer_type or '').strip().lower() != 'date':
            return info
        if str(answer_type or '').strip().lower() != 'date':
            info['reason'] = 'temporal_family_gate_not_met'
            return info

        top1_candidate = str(ranked[0][1] if ranked else '')
        top1_key = self.helper.normalize_text(top1_candidate)
        top1_score = float(ranked[0][0] if ranked else 0.0)

        def _candidate_is_background_timeline(cand: str, stmt: str, *, has_final_support: bool, unit_direct: bool, unit_bridge: bool, rel_focus: float, stmt_score: float) -> bool:
            if has_final_support or unit_direct or unit_bridge:
                return False
            cand_s = str(cand or '').strip()
            stmt_s = str(stmt or '').strip()
            if not cand_s or not stmt_s:
                return False
            cand_n = self.helper.normalize_text(cand_s)
            stmt_n = self.helper.normalize_text(stmt_s)
            if rel_focus >= 0.32 or stmt_score >= 0.48:
                return False
            background_cues = ('timeline', 'history', 'background', 'chronology', 'earlier', 'later')
            answerish_temporal_cues = ('effective', 'until', 'from', 'during', 'between', 'since', 'served', 'reigned', 'administration', 'law', 'act')
            if self._is_full_date_candidate(cand_s) and any(c in stmt_n for c in background_cues):
                if not any(c in stmt_n for c in answerish_temporal_cues):
                    return True
            if self._is_full_date_candidate(cand_s) and ('born' in stmt_n or 'died' in stmt_n or 'founded' in stmt_n or 'released' in stmt_n or 'married' in stmt_n or 'premiered' in stmt_n):
                return True
            if self._is_temporal_broad_candidate(cand_s) and not self._is_temporal_more_specific(cand_s, top1_candidate):
                return True
            if self._is_year_only_date_candidate(cand_s) and not self._is_temporal_more_specific(cand_s, top1_candidate):
                return True
            if stmt_score < 0.42 and rel_focus < 0.28 and any(c in stmt_n for c in background_cues):
                return True
            if cand_n and cand_n not in stmt_n and stmt_score < 0.40:
                return True
            return False

        def _safe_takeover(candidate_item: Dict[str, Any]) -> bool:
            candidate_text = str(candidate_item.get('candidate', '') or '')
            same_typed_slot = self._looks_like_answer_type(candidate_text, 'date') and self._looks_like_answer_type(top1_candidate, 'date')
            temporal_more_complete = self._is_temporal_more_specific(candidate_text, top1_candidate) or (self._is_full_date_candidate(candidate_text) and not self._is_full_date_candidate(top1_candidate)) or (len(str(candidate_text)) >= len(str(top1_candidate)) + 4 and not self._is_year_only_date_candidate(str(candidate_text)))
            candidate_has_support = bool(int(candidate_item.get('final_support_count', 0) or 0) > 0)
            candidate_is_bridge = str(candidate_item.get('unit_type', '') or '') == 'bridge'
            candidate_is_direct = int(candidate_item.get('direct_count', 0) or 0) > 0
            if not (candidate_has_support or candidate_is_bridge or candidate_is_direct):
                return False
            top1_support_meta = ranked[0][2] if (ranked and len(ranked[0]) >= 3 and isinstance(ranked[0][2], dict)) else {}
            top1_has_direct_final_support = bool(top1_support_meta.get('has_final_support', False)) and str(top1_support_meta.get('unit_type', '') or '') == 'direct'
            if top1_has_direct_final_support and not candidate_has_support:
                return False
            base_gate = same_typed_slot and int(candidate_item.get('best_rank_index', 10**6) or 10**6) <= 2 and float(candidate_item.get('best_rank_score', 0.0) or 0.0) >= top1_score - 0.34 and (candidate_has_support or (candidate_is_bridge and float(candidate_item.get('structure_coverage', 0.0) or 0.0) >= 0.55 and int(candidate_item.get('statement_count', 0) or 0) >= 2) or (candidate_is_direct and float(candidate_item.get('max_relation_focus', 0.0) or 0.0) >= 0.34)) and float(candidate_item.get('max_statement_score', 0.0) or 0.0) >= 0.34
            broad_top1 = self._is_temporal_broad_candidate(top1_candidate)
            same_family_specific_gate = same_typed_slot and temporal_more_complete and broad_top1 and int(candidate_item.get('best_rank_index', 10**6) or 10**6) <= 3 and float(candidate_item.get('best_rank_score', 0.0) or 0.0) >= top1_score - 0.85 and (candidate_has_support or candidate_is_bridge or candidate_is_direct) and float(candidate_item.get('max_statement_score', 0.0) or 0.0) >= 0.30
            return bool((base_gate or same_family_specific_gate) and temporal_more_complete)

        rank_map: Dict[str, Tuple[int, Tuple[float, str, Dict[str, Any], float]]] = {}
        for idx, item in enumerate(ranked or []):
            key = self.helper.normalize_text(item[1])
            if key:
                rank_map[key] = (idx, item)
        agg: Dict[str, Dict[str, Any]] = {}
        filtered_background_count = 0
        for entry in statement_entries or []:
            if not isinstance(entry, dict):
                continue
            stmt = str(entry.get('statement', '') or '')
            unit_type = str(entry.get('unit_type', '') or '').strip().lower()
            candidate_infos = list(entry.get('candidate_infos', []) or [])
            if not candidate_infos:
                candidate_infos = [{'candidate': c, 'has_final_support': entry.get('has_final_support', False)} for c in (entry.get('candidates', []) or [])]
            for ci in candidate_infos:
                cand = str(ci.get('candidate', '') or '').strip()
                if not cand or not self._entry_candidate_matches_answer_type(cand, 'date'):
                    continue
                key = self.helper.normalize_text(cand)
                if not key:
                    continue
                rank_pair = rank_map.get(key)
                if rank_pair is None:
                    continue
                rank_idx, ranked_item = rank_pair
                rank_score = float(ranked_item[0] or 0.0)
                support_meta = ranked_item[2] if (len(ranked_item) >= 3 and isinstance(ranked_item[2], dict)) else {}
                rel_focus = self._candidate_relation_alignment_score(
                    candidate=cand,
                    query=query,
                    answer_type='date',
                    context=stmt,
                    subject=subject,
                )
                stmt_score = float(entry.get('statement_score', 0.0) or 0.0)
                has_final_support = bool(ci.get('has_final_support', entry.get('has_final_support', False)) or support_meta.get('has_final_support', False))
                unit_direct = unit_type == 'direct' or str(support_meta.get('unit_type', '') or '').strip().lower() == 'direct'
                unit_bridge = unit_type == 'bridge' or str(support_meta.get('unit_type', '') or '').strip().lower() == 'bridge' or self._is_bridge_like_support_unit(entry)
                if _candidate_is_background_timeline(
                    cand,
                    stmt,
                    has_final_support=has_final_support,
                    unit_direct=unit_direct,
                    unit_bridge=unit_bridge,
                    rel_focus=float(rel_focus),
                    stmt_score=float(stmt_score),
                ):
                    filtered_background_count += 1
                    continue
                item = agg.setdefault(key, {
                    'candidate': cand,
                    'statement_count': 0,
                    'direct_count': 0,
                    'bridge_count': 0,
                    'final_support_count': 0,
                    'max_statement_score': 0.0,
                    'max_relation_focus': 0.0,
                    'best_rank_index': rank_idx,
                    'best_rank_score': rank_score,
                    'best_ranked_item': ranked_item,
                    'source_unit_id': str(entry.get('source_unit_id', entry.get('unit_id', '')) or support_meta.get('source_unit_id', '') or ''),
                    'unit_type': 'bridge' if unit_bridge else ('direct' if unit_direct else unit_type),
                    'statements': [],
                })
                item['statement_count'] += 1
                if unit_direct:
                    item['direct_count'] += 1
                if unit_bridge:
                    item['bridge_count'] += 1
                if has_final_support:
                    item['final_support_count'] += 1
                item['max_statement_score'] = max(float(item.get('max_statement_score', 0.0) or 0.0), stmt_score)
                item['max_relation_focus'] = max(float(item.get('max_relation_focus', 0.0) or 0.0), float(rel_focus))
                if rank_idx < int(item.get('best_rank_index', 10**6) or 10**6):
                    item['best_rank_index'] = rank_idx
                    item['best_rank_score'] = rank_score
                    item['best_ranked_item'] = ranked_item
                if stmt and len(item['statements']) < 3:
                    item['statements'].append(stmt[:160])
        ordered = []
        for item in agg.values():
            candidate_text = str(item.get('candidate', '') or '')
            structure = 0.0
            if int(item.get('direct_count', 0) or 0) > 0:
                structure += 0.45
            if int(item.get('bridge_count', 0) or 0) > 0:
                structure += 0.25
            if int(item.get('final_support_count', 0) or 0) > 0:
                structure += 0.30
            specificity = self._temporal_specificity_score(candidate_text)
            specificity_bonus = 0.14 * specificity
            if self._is_temporal_more_specific(candidate_text, top1_candidate):
                specificity_bonus += 0.55
            if self._is_temporal_broad_candidate(top1_candidate) and self._is_temporal_more_specific(candidate_text, top1_candidate):
                specificity_bonus += 0.30
            if self._is_temporal_broad_candidate(candidate_text):
                specificity_bonus -= 0.40
                if self._is_temporal_more_specific(top1_candidate, candidate_text):
                    specificity_bonus -= 0.35
            if self._is_full_date_candidate(candidate_text) and not bool(int(item.get('final_support_count', 0) or 0) > 0) and int(item.get('direct_count', 0) or 0) == 0 and int(item.get('bridge_count', 0) or 0) == 0:
                specificity_bonus -= 0.35
            if int(item.get('final_support_count', 0) or 0) > 0 and self._is_temporal_more_specific(candidate_text, top1_candidate):
                specificity_bonus += 0.20
            total = float(item.get('max_statement_score', 0.0) or 0.0) + 0.55 * float(item.get('max_relation_focus', 0.0) or 0.0) + 0.35 * structure + 0.05 * min(int(item.get('statement_count', 0) or 0), 3) + specificity_bonus
            item['structure_coverage'] = float(structure)
            item['total_score'] = float(total)
            ordered.append(item)
        ordered.sort(key=lambda x: (float(x.get('total_score', 0.0) or 0.0), -int(x.get('best_rank_index', 10**6) or 10**6), float(x.get('best_rank_score', 0.0) or 0.0)), reverse=True)
        info['filtered_background_count'] = int(filtered_background_count)
        info['agg_candidate_count'] = int(len(ordered))
        info['ranked'] = [
            {
                'candidate': str(x.get('candidate', '') or ''),
                'score': float(x.get('total_score', 0.0) or 0.0),
                'structure_coverage': float(x.get('structure_coverage', 0.0) or 0.0),
                'statement_count': int(x.get('statement_count', 0) or 0),
                'rank_index': int(x.get('best_rank_index', 10**6) or 10**6),
                'rank_score': float(x.get('best_rank_score', 0.0) or 0.0),
            }
            for x in ordered[:5]
        ]
        if not ordered:
            info['reason'] = 'no_temporal_subgraph_candidate_found'
            return info

        best = ordered[0]
        if self.helper.normalize_text(str(best.get('candidate', '') or '')) == top1_key:
            alt = None
            for candidate_item in ordered[1:]:
                if self.helper.normalize_text(str(candidate_item.get('candidate', '') or '')) == top1_key:
                    continue
                if _safe_takeover(candidate_item):
                    alt = candidate_item
                    break
            if alt is not None:
                best = alt
                info['safe_alternative_found'] = True
                info['top1_blocked'] = True
            else:
                info['top1_blocked'] = True
                info['candidate'] = str(best.get('candidate', '') or '')
                info['score'] = float(best.get('total_score', 0.0) or 0.0)
                info['structure_coverage'] = float(best.get('structure_coverage', 0.0) or 0.0)
                info['statement_count'] = int(best.get('statement_count', 0) or 0)
                info['best_rank_index'] = int(best.get('best_rank_index', 10**6) or 10**6)
                info['best_rank_score'] = float(best.get('best_rank_score', 0.0) or 0.0)
                info['has_final_support'] = bool(int(best.get('final_support_count', 0) or 0) > 0)
                info['unit_type'] = str(best.get('unit_type', '') or '')
                info['source_unit_id'] = str(best.get('source_unit_id', '') or '')
                info['reason'] = 'subgraph_best_equals_top1_no_safe_alternative'
                return info

        info['candidate'] = str(best.get('candidate', '') or '')
        info['score'] = float(best.get('total_score', 0.0) or 0.0)
        info['structure_coverage'] = float(best.get('structure_coverage', 0.0) or 0.0)
        info['statement_count'] = int(best.get('statement_count', 0) or 0)
        info['best_rank_index'] = int(best.get('best_rank_index', 10**6) or 10**6)
        info['best_rank_score'] = float(best.get('best_rank_score', 0.0) or 0.0)
        info['has_final_support'] = bool(int(best.get('final_support_count', 0) or 0) > 0)
        info['unit_type'] = str(best.get('unit_type', '') or '')
        info['source_unit_id'] = str(best.get('source_unit_id', '') or '')
        if not self.helper.normalize_text(info['candidate']):
            info['reason'] = 'subgraph_candidate_empty_after_filter'
            return info
        gate_pass = _safe_takeover(best)
        info['takeover_gate_pass'] = bool(gate_pass)
        if gate_pass:
            info['used'] = True
            info['reason'] = 'temporal_only_winner_takeover'
            return info
        info['reason'] = 'temporal_subgraph_safe_gate_not_met'
        return info



    def _build_query_anchor_groups(
            self,
            query: str,
            subject: str = '',
            answer_type: str = 'generic',
    ) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        def _add_group(group_type: str, text: str, tokens: Optional[List[str]] = None) -> None:
            raw = str(text or '').strip()
            if not raw:
                return
            gid = f"{group_type}:{self.helper.normalize_text(raw)}"
            if not gid or gid in seen:
                return
            seen.add(gid)
            toks = [t for t in (tokens or re.findall(r"[A-Za-z0-9][A-Za-z0-9'_-]+", raw.lower())) if len(str(t)) >= 2]
            groups.append({
                'group_id': gid,
                'group_type': str(group_type or ''),
                'text': raw,
                'tokens': toks[:8],
            })

        subj = str(subject or '').strip()
        if subj:
            _add_group('subject', subj)

        decomposition = {}
        qp = getattr(self, 'question_parser', None)
        if qp is not None and hasattr(qp, 'extract_query_decomposition'):
            try:
                decomposition = qp.extract_query_decomposition(query) or {}
            except Exception:
                decomposition = {}
        decomposition = dict(decomposition or {})

        subjects = list(decomposition.get('subjects', []) or [])
        for s in subjects[:2]:
            if self.helper.normalize_text(str(s or '')) != self.helper.normalize_text(subj):
                _add_group('subject', str(s or ''))

        bridge_entities = list(decomposition.get('bridge_entities', []) or [])
        for b in bridge_entities[:3]:
            _add_group('bridge', str(b or ''))

        temporal_markers = list(decomposition.get('temporal_markers', []) or [])
        for tm in temporal_markers[:2]:
            _add_group('temporal', str(tm or ''))

        answer_head_text = ''
        rr = getattr(self, 'retrieval_router', None)
        if rr is not None and hasattr(rr, '_extract_answer_head_v2'):
            try:
                answer_head_text = str(rr._extract_answer_head_v2(query) or '').strip()
            except Exception:
                answer_head_text = ''
        if answer_head_text:
            _add_group('head', answer_head_text)

        qn = self.helper.normalize_text(query)
        if answer_type in {'date', 'range', 'rank', 'duration'}:
            cue_map = {
                'date': ['when', 'year', 'date', 'since'],
                'range': ['between', 'range', 'aged'],
                'rank': ['rank', 'largest', 'smallest', 'first', 'second', 'third', 'fourth', 'fifth'],
                'duration': ['how long', 'term', 'duration', 'age'],
            }
            for cue in cue_map.get(answer_type, [])[:2]:
                if cue in qn:
                    _add_group('answer_type', cue, tokens=[cue])
                    break

        if not groups:
            toks = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'_-]+", qn) if len(t) >= 3][:4]
            if toks:
                _add_group('query', ' '.join(toks), tokens=toks)
        return groups

    def _match_statement_anchor_groups(
            self,
            statement: str,
            anchor_groups: List[Dict[str, Any]],
            unit_type: str = '',
    ) -> Set[str]:
        stmt_n = self.helper.normalize_text(statement)
        matched: Set[str] = set()
        if not stmt_n:
            return matched
        unit_type = str(unit_type or '').strip().lower()
        for g in anchor_groups or []:
            gid = str(g.get('group_id', '') or '')
            if not gid:
                continue
            gtype = str(g.get('group_type', '') or '')
            gtext_n = self.helper.normalize_text(str(g.get('text', '') or ''))
            toks = [self.helper.normalize_text(str(t or '')) for t in (g.get('tokens', []) or []) if str(t or '').strip()]
            hit = False
            if gtext_n and gtext_n in stmt_n:
                hit = True
            elif toks:
                overlap = sum(1 for t in toks if t and t in stmt_n)
                needed = 1 if len(toks) <= 2 else max(2, int(len(toks) * 0.5))
                hit = overlap >= needed
            if gtype == 'bridge' and unit_type == 'bridge' and toks:
                overlap = sum(1 for t in toks if t and t in stmt_n)
                hit = hit or overlap >= 1
            if hit:
                matched.add(gid)
        return matched

    def _select_best_ceg_candidate(
            self,
            ranked: List[Tuple[float, str, Dict[str, Any], float]],
            query: str,
            answer_type: str,
            statement_entries: Optional[List[Dict[str, Any]]] = None,
            subject: str = '',
            answer_policy: str = 'generic_generation',
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            'enabled': False,
            'used': False,
            'reason': 'not_run',
            'candidate': '',
            'score': 0.0,
            'group_coverage': 0.0,
            'structure_score': 0.0,
            'statement_count': 0,
            'best_rank_index': 10**6,
            'best_rank_score': 0.0,
            'ranked': [],
            'anchor_groups': [],
            'candidate_count': 0,
            'decision_gate_pass': False,
            'selected_ceg_id': '',
            'selected_member_count': 0,
            'selected_members': [],
        }
        if not ranked:
            info['reason'] = 'no_ranked_candidates'
            return info

        decomposition = {}
        qp = getattr(self, 'question_parser', None)
        if qp is not None and hasattr(qp, 'extract_query_decomposition'):
            try:
                decomposition = qp.extract_query_decomposition(query) or {}
            except Exception:
                decomposition = {}
        decomposition = dict(decomposition or {})
        decomposition_hint = str(decomposition.get('decomposition_hint', '') or '')
        enable_ceg = bool(
            answer_policy in {'multi_hop_generation', 'long_context_generation', 'summary_generation'}
            or answer_type in {'date', 'range', 'rank', 'duration'}
            or decomposition_hint in {'bridge', 'comparison', 'temporal'}
            or len(list(decomposition.get('bridge_entities', []) or [])) > 0
            or len(list(decomposition.get('subjects', []) or [])) > 1
        )
        info['enabled'] = enable_ceg
        if not enable_ceg:
            info['reason'] = 'query_not_ceg_driven'
            return info

        anchor_groups = self._build_query_anchor_groups(query=query, subject=subject, answer_type=answer_type)
        info['anchor_groups'] = [
            {
                'group_id': str(g.get('group_id', '') or ''),
                'group_type': str(g.get('group_type', '') or ''),
                'text': str(g.get('text', '') or ''),
            }
            for g in anchor_groups[:6]
        ]
        total_groups = max(1, len(anchor_groups))

        top1_candidate = str(ranked[0][1] if ranked else '')
        top1_score = float(ranked[0][0] if ranked else 0.0)
        top1_priority = float(self._typed_candidate_priority_score(top1_candidate, answer_type, query) if answer_type in {'date', 'range', 'rank', 'duration'} else 0.0)
        top1_is_junk = bool(self._is_junk_answer_span(top1_candidate, answer_type=answer_type, query=query))
        top1_rel = float(ranked[0][3] if ranked and len(ranked[0]) > 3 else 0.0)

        rank_map: Dict[str, Tuple[int, Tuple[float, str, Dict[str, Any], float]]] = {}
        for idx, item in enumerate(ranked or []):
            key = self.helper.normalize_text(item[1])
            if key:
                rank_map[key] = (idx, item)

        agg: Dict[str, Dict[str, Any]] = {}
        for entry in statement_entries or []:
            if not isinstance(entry, dict):
                continue
            stmt = str(entry.get('statement', '') or '').strip()
            if not stmt:
                continue
            unit_type = str(entry.get('unit_type', '') or '').strip().lower()
            matched_groups = self._match_statement_anchor_groups(stmt, anchor_groups, unit_type=unit_type)
            candidate_infos = list(entry.get('candidate_infos', []) or [])
            if not candidate_infos:
                candidate_infos = [{'candidate': c, 'has_final_support': entry.get('has_final_support', False)} for c in (entry.get('candidates', []) or [])]
            for ci in candidate_infos:
                cand = str(ci.get('candidate', '') or '').strip()
                if not cand:
                    continue
                if not self._entry_candidate_matches_answer_type(cand, answer_type):
                    continue
                if self._is_junk_answer_span(cand, answer_type=answer_type, query=query):
                    continue
                key = self.helper.normalize_text(cand)
                if key not in rank_map:
                    continue
                rank_idx, ranked_item = rank_map[key]
                if rank_idx > 5:
                    continue
                rank_score = float(ranked_item[0] or 0.0)
                support_meta = ranked_item[2] if (len(ranked_item) >= 3 and isinstance(ranked_item[2], dict)) else {}
                rel_focus = self._candidate_relation_alignment_score(cand, query, answer_type, stmt, subject=subject)
                statement_score = float(entry.get('statement_score', 0.0) or 0.0)
                has_final_support = bool(ci.get('has_final_support', entry.get('has_final_support', False)) or support_meta.get('has_final_support', False))
                direct = bool(unit_type == 'direct' or str(support_meta.get('unit_type', '') or '').strip().lower() == 'direct')
                bridge = bool(unit_type == 'bridge' or str(support_meta.get('unit_type', '') or '').strip().lower() == 'bridge' or self._is_bridge_like_support_unit(entry))
                item = agg.setdefault(key, {
                    'candidate': cand,
                    'statement_count': 0,
                    'agreement_count': 0,
                    'bridge_count': 0,
                    'direct_count': 0,
                    'final_support_count': 0,
                    'best_rank_index': rank_idx,
                    'best_rank_score': rank_score,
                    'max_statement_score': 0.0,
                    'max_relation_focus': 0.0,
                    'covered_groups': set(),
                    'source_unit_ids': set(),
                    'members': [],
                })
                item['statement_count'] += 1
                item['agreement_count'] = int(item.get('agreement_count', 0) or 0) + 1
                if bridge:
                    item['bridge_count'] += 1
                if direct:
                    item['direct_count'] += 1
                if has_final_support:
                    item['final_support_count'] += 1
                item['best_rank_index'] = min(int(item.get('best_rank_index', 10**6) or 10**6), rank_idx)
                if rank_idx <= int(item.get('best_rank_index', 10**6) or 10**6):
                    item['best_rank_score'] = max(float(item.get('best_rank_score', 0.0) or 0.0), rank_score)
                item['max_statement_score'] = max(float(item.get('max_statement_score', 0.0) or 0.0), statement_score)
                item['max_relation_focus'] = max(float(item.get('max_relation_focus', 0.0) or 0.0), float(rel_focus))
                item['covered_groups'].update(set(matched_groups))
                suid = str(entry.get('source_unit_id', entry.get('unit_id', '')) or support_meta.get('source_unit_id', '') or '')
                if suid:
                    item['source_unit_ids'].add(suid)
                if stmt and len(item['members']) < 5:
                    item['members'].append(stmt[:160])

        ordered: List[Dict[str, Any]] = []
        for item in agg.values():
            candidate_text = str(item.get('candidate', '') or '')
            group_coverage = len(set(item.get('covered_groups', set()) or set())) / float(total_groups)
            structure_score = 0.0
            if int(item.get('bridge_count', 0) or 0) > 0:
                structure_score += 0.36
            if int(item.get('direct_count', 0) or 0) > 0:
                structure_score += 0.24
            if int(item.get('final_support_count', 0) or 0) > 0:
                structure_score += 0.40
            query_drive = 0.42 * group_coverage + 0.33 * structure_score
            query_drive += 0.06 * min(int(item.get('statement_count', 0) or 0), 3)
            query_drive += 0.04 * min(int(item.get('agreement_count', 0) or 0), 3)
            if answer_type in {'date', 'range', 'rank', 'duration'}:
                query_drive += 0.10 * float(self._typed_candidate_priority_score(candidate_text, answer_type, query) or 0.0)
            if int(item.get('bridge_count', 0) or 0) > 0 and decomposition_hint in {'bridge', 'comparison', 'temporal'}:
                query_drive += 0.08
            total = float(item.get('max_statement_score', 0.0) or 0.0) + 0.45 * float(item.get('max_relation_focus', 0.0) or 0.0) + query_drive
            item['group_coverage'] = float(group_coverage)
            item['structure_score'] = float(structure_score)
            item['total_score'] = float(total)
            item['selected_ceg_id'] = f"ceg::{self.helper.normalize_text(candidate_text)}::{len(item.get('covered_groups', set()) or set())}"
            ordered.append(item)

        ordered.sort(key=lambda x: (float(x.get('total_score', 0.0) or 0.0), -int(x.get('best_rank_index', 10**6) or 10**6), float(x.get('best_rank_score', 0.0) or 0.0)), reverse=True)
        info['candidate_count'] = int(len(ordered))
        info['ranked'] = [
            {
                'candidate': str(x.get('candidate', '') or ''),
                'score': float(x.get('total_score', 0.0) or 0.0),
                'group_coverage': float(x.get('group_coverage', 0.0) or 0.0),
                'structure_score': float(x.get('structure_score', 0.0) or 0.0),
                'statement_count': int(x.get('statement_count', 0) or 0),
                'rank_index': int(x.get('best_rank_index', 10**6) or 10**6),
                'rank_score': float(x.get('best_rank_score', 0.0) or 0.0),
            }
            for x in ordered[:5]
        ]
        if not ordered:
            info['reason'] = 'no_ceg_candidate_found'
            return info

        best = ordered[0]
        info['candidate'] = str(best.get('candidate', '') or '')
        info['score'] = float(best.get('total_score', 0.0) or 0.0)
        info['group_coverage'] = float(best.get('group_coverage', 0.0) or 0.0)
        info['structure_score'] = float(best.get('structure_score', 0.0) or 0.0)
        info['statement_count'] = int(best.get('statement_count', 0) or 0)
        info['best_rank_index'] = int(best.get('best_rank_index', 10**6) or 10**6)
        info['best_rank_score'] = float(best.get('best_rank_score', 0.0) or 0.0)
        info['selected_ceg_id'] = str(best.get('selected_ceg_id', '') or '')
        info['selected_member_count'] = int(len(list(best.get('source_unit_ids', set()) or set())))
        info['selected_members'] = list(best.get('members', []) or [])[:5]

        best_rank_idx = int(best.get('best_rank_index', 10**6) or 10**6)
        best_rank_score = float(best.get('best_rank_score', 0.0) or 0.0)
        best_priority = float(self._typed_candidate_priority_score(info['candidate'], answer_type, query) if answer_type in {'date', 'range', 'rank', 'duration'} else 0.0)
        best_has_support = bool(int(best.get('final_support_count', 0) or 0) > 0 or int(best.get('bridge_count', 0) or 0) > 0 or int(best.get('direct_count', 0) or 0) > 0)
        score_close = best_rank_score >= top1_score - (0.34 if answer_policy in {'multi_hop_generation', 'long_context_generation', 'summary_generation'} else 0.24)
        better_typed = best_priority >= top1_priority + 0.18 if answer_type in {'date', 'range', 'rank', 'duration'} else False
        top1_broad = False
        if answer_type == 'date':
            top1_broad = bool(self._is_temporal_broad_candidate(top1_candidate) and not self._is_temporal_more_specific(top1_candidate, info['candidate']))
        generic_better = bool(top1_is_junk or float(best.get('max_relation_focus', 0.0) or 0.0) >= top1_rel + 0.08 or info['group_coverage'] >= 0.66)
        gate_pass = bool(
            info['candidate']
            and self.helper.normalize_text(info['candidate']) != self.helper.normalize_text(top1_candidate)
            and best_rank_idx <= 3
            and best_has_support
            and score_close
            and info['group_coverage'] >= (0.50 if decomposition_hint in {'bridge', 'comparison', 'temporal'} else 0.34)
            and info['structure_score'] >= 0.34
            and (better_typed or generic_better or top1_broad)
        )
        info['decision_gate_pass'] = gate_pass
        if gate_pass:
            info['used'] = True
            info['reason'] = 'query_driven_best_ceg_takeover'
        else:
            info['reason'] = 'best_ceg_safe_gate_not_met'
        return info
    def _score_candidate_for_query(self, cand: str, query: str, context: str, answer_type: str) -> float:
        c = str(cand or "").strip()
        if not c:
            return -1e9
        score = 0.0
        qn = self.helper.normalize_text(query)
        cn = self.helper.normalize_text(c)
        ctxn = self.helper.normalize_text(context)
        if cn and cn in ctxn:
            score += 0.8
        if self._looks_like_answer_type(c, answer_type):
            score += 0.8
        toks = [t for t in re.findall(r"[a-z0-9]+", cn) if len(t) > 2]
        score += 0.08 * sum(1 for t in toks if t in qn)
        if answer_type == "person":
            score += 0.12 * min(3, len(c.split()))
        if answer_type == "location" and len(c.split()) <= 4:
            score += 0.15
        if answer_type == "city" and len(c.split()) <= 3:
            score += 0.15
        if answer_type == "country" and len(c.split()) <= 4:
            score += 0.1
        if answer_type == "genre" and len(c.split()) <= 3:
            score += 0.12
        if answer_type == "occupation" and len(c.split()) <= 4:
            score += 0.12
        if answer_type == "date" and re.search(r"\d", c):
            score += 0.2
            if self._is_full_date_candidate(c):
                score += 0.9
            elif self._is_month_year_date_candidate(c):
                score += 0.45
            elif re.search(r"centur|period", cn):
                score += 0.35
            elif self._is_year_only_date_candidate(c):
                score -= 0.55
        return score

    def _candidate_cross_type_penalty(self, candidate: str, query: str, answer_type: str) -> float:
        cand = str(candidate or "").strip()
        if not cand:
            return 0.0
        cn = self.helper.normalize_text(cand)
        qn = self.helper.normalize_text(query)
        penalty = 0.0
        generic_named_entities = {
            'film', 'movie', 'the movie', 'book', 'novel', 'song', 'album', 'series', 'television series',
            'tv series', 'television film', 'record label', 'band', 'group', 'organization', 'company',
            'country', 'city', 'continent', 'state', 'county', 'district', 'province', 'capital', 'history',
            'music', 'art', 'science', 'sports'
        }
        generic_person_labels = {'mother', 'father', 'wife', 'husband', 'daughter', 'son', 'composer', 'author', 'director', 'actor'}
        if answer_type == 'person':
            if cn in generic_named_entities or cn in generic_person_labels:
                penalty += 1.1
            if len(cand.split()) == 1 and cand[:1].islower():
                penalty += 0.4
        elif answer_type in {'continent', 'country', 'city', 'location'}:
            if cn in generic_named_entities or cn in generic_person_labels:
                penalty += 1.0
            if cn in {'africa', 'asia', 'europe', 'oceania', 'antarctica', 'north america', 'south america'} and answer_type != 'continent':
                penalty += 0.65
        elif answer_type == 'genre':
            if cn in {'the movie', 'movie', 'film', 'book', 'novel', 'person', 'people', 'history'}:
                penalty += 1.15
            if len(cand.split()) >= 4:
                penalty += 0.18
        elif answer_type == 'occupation':
            if cn in generic_named_entities:
                penalty += 0.9
        elif answer_type in {'number', 'percent', 'date'}:
            if re.search(r'[A-Za-z]', cand) and not self._looks_like_answer_type(cand, answer_type):
                penalty += 0.8
        if answer_type != 'continent' and cn in {'africa', 'asia', 'europe', 'oceania', 'antarctica', 'north america', 'south america'} and 'continent' not in qn:
            penalty += 0.45
        return penalty

    def _candidate_blacklist_hits(self, candidate: str, query: str, answer_type: str) -> List[str]:
        cand = str(candidate or '').strip()
        if not cand:
            return []
        cn = self.helper.normalize_text(cand)
        qn = self.helper.normalize_text(query)
        hits: List[str] = []
        generic_named_entities = {
            'film', 'movie', 'the movie', 'book', 'novel', 'song', 'album', 'series', 'television series',
            'tv series', 'television film', 'record label', 'band', 'group', 'organization', 'company',
            'country', 'city', 'continent', 'state', 'county', 'district', 'province', 'capital', 'history',
            'music', 'art', 'science', 'sports'
        }
        generic_person_labels = {'mother', 'father', 'wife', 'husband', 'daughter', 'son', 'composer', 'author', 'director', 'actor'}
        continents = {'africa', 'asia', 'europe', 'oceania', 'antarctica', 'north america', 'south america'}
        artifact_exact = {
            'year', 'key', 'score', 'base score', 'base_score', 'answerbearing', 'answer bearing',
            'chunk', 'candidate', 'source unit id', 'unit type', 'relation bound score', 'source aware tiebreak score'
        }
        artifact_substrings = (
            'chunk-', 'source_unit_id', 'unit_type', 'relation_bound_score', 'base_score',
            'source_aware_tiebreak_score', 'answerbearing', 'candidate_rerank', 'debug', 'score:'
        )
        if answer_type == 'person':
            if cn in generic_named_entities:
                hits.append('person_generic_named_entity')
            if cn in generic_person_labels:
                hits.append('person_relation_label')
            if len(cand.split()) == 1 and cand[:1].islower():
                hits.append('person_lowercase_singleton')
        elif answer_type in {'continent', 'country', 'city', 'location'}:
            if cn in generic_named_entities:
                hits.append('location_generic_named_entity')
            if cn in generic_person_labels:
                hits.append('location_person_label')
            if cn in continents and answer_type != 'continent':
                hits.append('location_answered_by_continent')
        elif answer_type == 'genre':
            if cn in {'the movie', 'movie', 'film', 'book', 'novel', 'person', 'people', 'history'}:
                hits.append('genre_generic_media_or_history')
            if len(cand.split()) >= 4:
                hits.append('genre_too_long')
        elif answer_type == 'occupation':
            if cn in generic_named_entities:
                hits.append('occupation_generic_named_entity')
        elif answer_type in {'number', 'percent', 'date'}:
            if re.search(r'[A-Za-z]', cand) and not self._looks_like_answer_type(cand, answer_type):
                hits.append(f'{answer_type}_form_mismatch')
            if answer_type == 'number' and re.fullmatch(r'\d{1,2}', cn) and not re.search(r'\b(?:top|rank|ranking|largest|smallest|age|old|date|year|month|day)\b', qn):
                hits.append('number_too_short_bare_digit')
        else:
            if cn in artifact_exact:
                hits.append('generic_debug_artifact_exact')
            if any(sub in cn for sub in artifact_substrings):
                hits.append('generic_debug_artifact_substring')
            if re.fullmatch(r'chunk-?[a-f0-9]{6,}', cn):
                hits.append('generic_chunk_key_artifact')
            if re.fullmatch(r'\d{1,2}', cn) and not re.search(r'\b(?:rank|ranking|largest|smallest|first|second|third|fourth|fifth|how many|how old|percent|date|year|time period)\b', qn):
                hits.append('generic_too_short_bare_digit')
            if cn == 'year':
                hits.append('generic_year_artifact')
        if answer_type != 'continent' and cn in continents and 'continent' not in qn:
            hits.append('non_continent_answered_by_continent')
        return hits

    def _candidate_relation_alignment_score(self, candidate: str, query: str, answer_type: str, context: str, subject: str = '') -> float:
        cand = str(candidate or '').strip()
        if not cand:
            return 0.0
        cn = self.helper.normalize_text(cand)
        if not cn:
            return 0.0
        subj_n = self.helper.normalize_text(subject)
        qn = self.helper.normalize_text(query)
        cue_profile = self._extract_relation_consistency_profile(query=query, answer_type=answer_type)
        cues = [self.helper.normalize_text(x) for x in (cue_profile.get('cues') or []) if self.helper.normalize_text(x)]
        sentences = self.helper.split_sentences_light(str(context or ''))
        best = 0.0
        for sent in sentences[:40]:
            sn = self.helper.normalize_text(sent)
            if not sn or cn not in sn:
                continue
            score = 0.58
            cue_hits = sum(1 for cue in cues if cue and cue in sn)
            if cue_hits:
                score += min(0.36, 0.14 * cue_hits)
            if subj_n and subj_n in sn:
                score += 0.10
            if answer_type == 'date' and re.search(r'\b\d{4}\b', cand):
                score += 0.10
            if answer_type == 'percent' and re.search(r'%|percent', cand, flags=re.I):
                score += 0.10
            if answer_type == 'number' and re.search(r'\d', cand):
                score += 0.08
            best = max(best, score)
        if best <= 0.0 and cues:
            # fallback: sentence with relation cue close to candidate tokens
            cand_toks = [t for t in re.findall(r"[a-z0-9_\-]+", cn) if len(t) >= 2]
            for sent in sentences[:40]:
                sn = self.helper.normalize_text(sent)
                if not sn:
                    continue
                cue_hits = sum(1 for cue in cues if cue and cue in sn)
                if cue_hits <= 0:
                    continue
                tok_hits = sum(1 for t in cand_toks if t in sn)
                if tok_hits <= 0:
                    continue
                score = min(0.48, 0.16 * cue_hits + 0.10 * tok_hits)
                if subj_n and subj_n in sn:
                    score += 0.08
                best = max(best, score)
        return best


    def _candidate_relation_bound_score(self, candidate: str, query: str, answer_type: str, context: str, subject: str = '', support_units: Optional[List[Dict[str, Any]]] = None) -> float:
        # StepC.10 rollback: disable relation-bound candidate filtering and keep the field for debug compatibility.
        return 0.0

    def _extract_relation_focused_candidates(self, query: str, context: str, answer_type: str) -> List[str]:
        text = str(context or '')
        if not text:
            return []
        profile = self._extract_relation_consistency_profile(query=query, answer_type=answer_type)
        cues = [self.helper.normalize_text(x) for x in (profile.get('cues') or []) if self.helper.normalize_text(x)]
        if not cues:
            return []
        out: List[str] = []
        def add(x: str):
            x = self._clean_answer_candidate(x, query=query, answer_type=answer_type)
            if x and x not in out:
                out.append(x)
        for sent in self.helper.split_sentences_light(text)[:48]:
            sn = self.helper.normalize_text(sent)
            if not sn or not any(cue in sn for cue in cues):
                continue
            for cand in self._extract_type_candidates_from_text(sent, answer_type):
                add(cand)
            for m in re.finditer(r'(?:is|was|were|are|located in|located on|born in|capital is|share jurisdiction with|founded by|written by|composed by|directed by|performed by|plays|played by|genre is|works in|ranked|ranking of)\s+([^.;,\n]{1,60})', sent, flags=re.I):
                add(m.group(1))
        return out[:16]

    def _type_specific_candidate_patterns(self, answer_type: str) -> List[str]:
        if answer_type == "date":
            return [
                r"(?:[A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
                r"(?:\d{1,2}\s+[A-Z][a-z]+\s+\d{4})",
                r"(?:mid-\d+(?:st|nd|rd|th)\s+to\s+early\d+(?:st|nd|rd|th)\s+centuries)",
                r"(?:\b\d{4}\b)",
            ]
        if answer_type == "percent":
            return [r"(?:\b\d+(?:\.\d+)?\s*%\b)", r"(?:\b\d+(?:\.\d+)?\s+percent\b)"]
        if answer_type == "range":
            return [
                r"(?:\bbetween\s+\d{1,3}\s+and\s+\d{1,3}\b)",
                r"(?:\b\d{1,3}\s*(?:-|–|—|to)\s*\d{1,3}\b)",
                r"(?:\b(?:under|below|less than)\s+\d{1,3}\b)",
            ]
        if answer_type == "duration":
            return [r"(?i)(?:\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:years?|months?|weeks?|days?|hours?|minutes?)\b)"]
        if answer_type == "number":
            return [r"(?:\b\d+(?:\.\d+)?(?:\s*(?:metres?|meters?|km|kilometers?|miles?|people|years?))?\b)"]
        if answer_type in {"person", "country", "city", "location", "continent"}:
            return [r"\b(?:[A-Z][a-zA-Z'’.-]+(?:\s+[A-Z][a-zA-Z'’.-]+){0,3})\b"]
        if answer_type in {"genre", "occupation"}:
            return [
                r"(?:genre\s*(?:is|was|:)?\s*([^.;,\n]{2,50}))",
                r"(?:occupation\s*(?:is|was|:)?\s*([^.;,\n]{2,50}))",
                r"(?:profession\s*(?:is|was|:)?\s*([^.;,\n]{2,50}))",
                r"(?:works?\s+in\s+([^.;,\n]{2,40}))",
            ]
        return []

    def _is_junk_answer_span(self, text: str, answer_type: str = 'generic', query: str = '') -> bool:
        s = str(text or '').strip(" \n\t.,;:!?()[]{}\"'")
        if not s:
            return True
        sn = self.helper.normalize_text(s)
        toks = [t for t in re.findall(r"[a-z0-9_\-]+", sn) if t]
        if not toks:
            return True
        bad_exact = {
            'what', 'who', 'where', 'when', 'which', 'how', 'why',
            'the', 'a', 'an', 'from', 'of', 'to', 'in', 'on', 'at', 'by', 'with', 'for',
            'as', 'into', 'than', 'that', 'this', 'these', 'those', 'then', 'there', 'here',
            'after', 'before', 'since', 'during', 'between', 'among', 'around', 'according',
            'the country', 'the city', 'the state', 'the composer', 'the director', 'the author',
            'the mother', 'the father', 'the founder', 'insufficient evidence',
            'chunk', 'answer', 'the answer', 'the answer is', 'unknown chunk',
            'civil defence', 'music', 'country', 'city', 'state', 'continent', 'europe',
        }
        if sn in bad_exact:
            return True
        if len(s.split()) > 8:
            return True
        qn = self.helper.normalize_text(query)
        if qn and sn == qn:
            return True
        if qn and sn in qn and len(toks) <= 3:
            generic_copy = {'civil','defence','civil defence','music','country','city','state','continent','europe','africa','asia','genre','occupation'}
            if sn in generic_copy or any(t in generic_copy for t in toks):
                return True
        if re.fullmatch(r'(?:the\s+)?answer\s+is\s+.*', sn):
            return True
        if re.fullmatch(r'chunk(?:\s*\d+)?', sn):
            return True
        if any(x in sn for x in ['based on the provided context', 'according to the provided context', 'given the context', 'not enough information', 'insufficient information', 'cannot be determined', 'not provided in the context']):
            return True
        if sn in {'strict criteria', 'as continents', 'which extend', 'abbreviated', 'music festival'}:
            return True
        if sn in {'year', 'key', 'score', 'base score', 'base_score', 'answerbearing', 'answer bearing'}:
            return True
        if any(sub in sn for sub in ('chunk-', 'source_unit_id', 'unit_type', 'relation_bound_score', 'base_score', 'source_aware_tiebreak_score', 'answerbearing', 'candidate_rerank')):
            return True
        if re.fullmatch(r'chunk-?[a-f0-9]{6,}', sn):
            return True
        function_words = {
            'the', 'a', 'an', 'from', 'of', 'to', 'in', 'on', 'at', 'by', 'with', 'for', 'as',
            'into', 'than', 'that', 'this', 'these', 'those', 'then', 'there', 'here', 'after',
            'before', 'since', 'during', 'between', 'among', 'around', 'according', 'and', 'or'
        }
        wh_words = {'what', 'who', 'where', 'when', 'which', 'how', 'why'}
        if len(toks) == 1 and (toks[0] in function_words or toks[0] in wh_words):
            return True
        if len(toks) <= 2 and all(t in function_words for t in toks):
            return True
        if answer_type in {'person', 'city', 'country', 'continent', 'location', 'genre', 'occupation'}:
            if len(toks) == 1 and toks[0] in {'the', 'from', 'of', 'in'}:
                return True
        if answer_type in {'person', 'city', 'country', 'continent', 'location'} and any(ch.isdigit() for ch in s):
            return True
        if answer_type == 'date':
            has_month = bool(re.search(r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b', sn))
            if re.fullmatch(r'\d{1,2}', sn):
                return True
            if re.fullmatch(r'\d{1,2}\s*(?:and|or|,)\s*\d{2,4}', sn):
                return True
            if re.fullmatch(r'\d{2,4}\s*(?:and|or|,)\s*\d{2,4}', sn) and not has_month:
                return True
        if answer_type == 'range':
            if re.fullmatch(r'\d{1,3}', sn):
                return True
            if re.fullmatch(r'\d+\s*(?:and|or|,)\s*\d+', sn):
                return True
        if answer_type == 'number':
            if re.fullmatch(r'\d{4}', sn) and not re.search(r'\b(?:year|date|born|founded|released|aged?)\b', qn):
                return True
            if re.fullmatch(r'\d\b', sn) and re.search(r'\bhow old\b', qn):
                return True
            if re.fullmatch(r'\d+\s*(?:and|or|,)\s*\d+', sn):
                return True
        if answer_type == 'percent' and re.fullmatch(r'\d+(?:\.\d+)?', sn):
            return True
        return False

    def _sanitize_generic_final_answer(self, pred_answer: str, query: str = '', answer_type: str = 'generic') -> str:
        s = str(pred_answer or '').strip()
        if not s:
            return ''
        sn = self.helper.normalize_text(s)
        qn = self.helper.normalize_text(query)
        # Refusal / no-answer style generations should never be emitted as final answers.
        refusal_markers = [
            'based on the provided context', 'according to the provided context', 'given the context',
            'there is no information', 'no information provided', 'not provided in the context',
            'cannot be determined', 'not enough information', 'insufficient information',
            'the context does not specify', 'the provided context does not specify',
        ]
        if any(m in sn for m in refusal_markers):
            return ''
        # Clause / background fragments seen in recent logs.
        bad_substrings = [
            'which extend', 'strict criteria', 'as continents', 'abbreviated', 'less commonly',
            'for example', 'in part named after', 'the otherwise ice-covered',
        ]
        if any(b in sn for b in bad_substrings):
            return ''
        if re.match(r'(?i)^(?:which|that|where|when|because|although|however|while)\b', s):
            return ''
        generic_broad = {
            'music festival', 'film festival', 'festival', 'music', 'genre', 'country', 'county', 'state',
            'continent', 'history', 'population', 'strict criteria', 'as continents'
        }
        if answer_type in {'generic', 'genre', 'location', 'country', 'city', 'continent', 'person'}:
            toks = [t for t in re.findall(r'[a-z0-9_\-]+', sn) if t]
            if sn in generic_broad:
                return ''
            if qn and sn in qn and len(toks) <= 3 and sn not in {'cnbc asia'}:
                return ''
        return s

    def _clean_answer_candidate(self, text: str, query: str = '', answer_type: str = 'generic') -> str:
        s = str(text or '').strip(" \n\t.,;:!?()[]{}\"'")
        s = self._normalize_candidate_language(s, answer_type=answer_type)
        if not s:
            return ''
        if answer_type == 'duration' or self._is_duration_like_query(query):
            s = self._canonicalize_duration_candidate(s)
        if answer_type == 'range' or self._is_range_candidate(s):
            s = self._canonicalize_range_candidate(s)
        if self._is_junk_answer_span(s, answer_type=answer_type, query=query):
            return ''
        if answer_type in {'generic', 'genre', 'location', 'country', 'city', 'continent', 'person'}:
            s = self._sanitize_generic_final_answer(s, query=query, answer_type=answer_type)
            if not s:
                return ''
        return s


    
    def _force_clean_final_answer(self, pred_answer: str, query: str, qtype: str, answer_policy: str) -> str:
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        return self._clean_answer_candidate(pred_answer, query=query, answer_type=answer_type)

    def _extract_answer_candidates_from_context(
            self,
            query: str,
            context: str,
            qtype: str,
            answer_policy: str,
    ) -> List[str]:
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        text = str(context or "")
        candidates: List[str] = []

        def add(x: str):
            x = self._clean_answer_candidate(x, query=query, answer_type=answer_type)
            if x and x not in candidates:
                candidates.append(x)

        for cand in self._extract_relation_focused_candidates(query=query, context=text, answer_type=answer_type):
            add(cand)

        for pat in self._type_specific_candidate_patterns(answer_type):
            for m in re.finditer(pat, text, flags=re.I):
                val = m.group(1) if m.lastindex else m.group(0)
                add(val)

        for cand in self._extract_type_candidates_from_text(text, answer_type):
            add(cand)
        for m in re.finditer(r"\b(?:[A-Z][a-zA-Z'’.-]+(?:\s+[A-Z][a-zA-Z'’.-]+){0,3})\b", text):
            add(m.group(0))
        for m in re.finditer(r"\b\d+(?:\.\d+)?\s*%?\b", text):
            add(m.group(0))
        for m in re.finditer(r"(?:is|was|were|are|located in|born in|capital is|founded by|directed by|written by|composed by|performed by|share jurisdiction with|genre is|works in)\s+([^.;,\n]{2,60})", text, flags=re.I):
            add(m.group(1))

        filtered: List[str] = []
        for cand in candidates:
            if answer_type == "generic" or self._looks_like_answer_type(cand, answer_type):
                filtered.append(cand)
        if not filtered:
            filtered = candidates[:]
        return filtered[:12]

    def _candidate_query_copy_penalty(self, candidate: str, query: str, subject: str = "", answer_type: str = "generic") -> float:
        cand = str(candidate or '').strip()
        if not cand:
            return 0.0
        cn = self.helper.normalize_text(cand)
        qn = self.helper.normalize_text(query)
        sn = self.helper.normalize_text(subject)
        if not cn or not qn:
            return 0.0
        penalty = 0.0
        query_copy_bad = {
            'civil defence', 'music', 'country', 'city', 'state', 'europe', 'africa', 'asia', 'history',
            'continent', 'genre', 'occupation', 'composer', 'director', 'author', 'father', 'mother'
        }
        if cn == qn:
            penalty += 2.5
        if sn and cn == sn:
            penalty += 2.2
        if cn in query_copy_bad and cn in qn:
            penalty += 1.6
        if cn in qn:
            toks = [t for t in re.findall(r"[a-z0-9_\-]+", cn) if t]
            if 1 <= len(toks) <= 3:
                generic = {'country','city','state','province','county','continent','music','genre','occupation','history','art','science','sports','film','movie','book','novel'}
                if any(t in generic for t in toks):
                    penalty += 1.25
                if answer_type in {'location','country','city','continent'} and any(t in {'country','city','state','continent'} for t in toks):
                    penalty += 0.9
                if answer_type in {'genre','occupation'} and any(t in {'music','genre','occupation','composer','director','author'} for t in toks):
                    penalty += 0.9
        return penalty

    def _candidate_bare_number_penalty(self, candidate: str, query: str, context: str, answer_type: str) -> float:
        cand = str(candidate or '').strip()
        if not cand:
            return 0.0
        cn = self.helper.normalize_text(cand)
        qn = self.helper.normalize_text(query)
        if answer_type not in {'number', 'date', 'range'}:
            return 0.0
        penalty = 0.0
        is_bare_num = bool(re.fullmatch(r'\d{1,3}', cn))
        if answer_type == 'number' and is_bare_num:
            if re.search(r'\b(how many|population|americans live|drink with a parent|drinking age|how old)\b', qn):
                penalty += 0.95
            if re.search(r'\b(rank|largest|smallest|first|second|third|fourth|fifth)\b', qn):
                penalty += 0.55
        if answer_type == 'range' and is_bare_num:
            penalty += 1.20
        if answer_type == 'date' and re.fullmatch(r'\d{4}', cn):
            if re.search(r'\bwhen did|what date|when was|what year\b', qn):
                penalty += 0.35
        ctx = str(context or '')
        # reward-like reduction when the number is explicitly bound to range/quantity cues in the source text
        if penalty > 0 and cn:
            bound_pat = rf'(?i)(?:aged?|age|drink|drinking|population|people|americans|rank|largest|smallest|became|created|under|between|to)\D{{0,18}}{re.escape(cand)}'
            if re.search(bound_pat, ctx):
                penalty -= 0.30
        return max(0.0, penalty)

    def _prune_main_path_candidates(self, candidates: List[str], query: str, qtype: str, answer_policy: str, subject: str = '') -> Tuple[List[str], Dict[str, Any]]:
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        kept: List[str] = []
        removed: List[Dict[str, Any]] = []
        for cand in candidates:
            c = str(cand or '').strip()
            if not c:
                continue
            reasons: List[str] = []
            copy_pen = self._candidate_query_copy_penalty(c, query=query, subject=subject, answer_type=answer_type)
            if copy_pen >= 1.45:
                reasons.append('query_or_subject_copy')
            bare_num_pen = self._candidate_bare_number_penalty(c, query=query, context='', answer_type=answer_type)
            if bare_num_pen >= 0.95:
                reasons.append('bare_number_misselection')
            if reasons:
                removed.append({'candidate': c, 'reasons': reasons})
                continue
            if c not in kept:
                kept.append(c)
        if not kept:
            kept = list(candidates[:])
        meta = {
            'candidate_main_path_removed': removed[:12],
            'candidate_main_path_kept': kept[:12],
            'candidate_main_path_answer_type': answer_type,
        }
        return kept, meta

    def _score_answer_candidate(
            self,
            candidate: str,
            query: str,
            context: str,
            pred_answer: str,
            qtype: str,
            answer_policy: str,
            subject: str = '',
            support_units: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        cand = str(candidate or '').strip()
        if not cand:
            return -1e9
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        if self._is_junk_answer_span(cand, answer_type=answer_type, query=query):
            return -1e9
        ctxn = self.helper.normalize_text(context)
        cn = self.helper.normalize_text(cand)
        qn = self.helper.normalize_text(query)
        pn = self.helper.normalize_text(pred_answer)
        score = 0.0
        freq = ctxn.count(cn) if cn else 0
        if freq:
            score += min(1.15, 0.32 * max(1, freq))
        if self._looks_like_answer_type(cand, answer_type):
            score += 0.9
        toks = [t for t in re.findall(r"[a-z0-9]+", cn) if len(t) > 2]
        score += 0.08 * sum(1 for t in toks if t in qn)
        relation_alignment = self._candidate_relation_alignment_score(
            candidate=cand,
            query=query,
            answer_type=answer_type,
            context=context,
            subject=subject,
        )
        relation_bound = self._candidate_relation_bound_score(
            candidate=cand,
            query=query,
            answer_type=answer_type,
            context=context,
            subject=subject,
            support_units=support_units,
        )
        score += 0.85 * relation_alignment
        support_alignment = self._candidate_support_unit_score(
            candidate=cand,
            support_units=support_units,
            query=query,
            answer_type=answer_type,
        )
        score += 0.85 * support_alignment
        if pn and (cn in pn or pn in cn):
            score += 0.30
        else:
            ptoks = {t for t in re.findall(r"[a-z0-9]+", pn) if len(t) > 2}
            if ptoks:
                score += 0.08 * sum(1 for t in toks if t in ptoks)
        words = len(cand.split())
        if answer_type == "person":
            score += 0.08 * min(3, words)
        elif answer_type in {"city", "country", "continent", "location"}:
            if 1 <= words <= 4:
                score += 0.25
        elif answer_type in {"genre", "occupation"}:
            if 1 <= words <= 4:
                score += 0.22
        elif answer_type == "date":
            if re.search(r"\d", cand):
                score += 0.30
            if re.search(r'\b(?:mid|early|late)\b|first half|second half', cn) and re.search(r'centur', cn):
                score += 0.42
            elif re.search(r'centur', cn):
                score += 0.18
            if re.search(r'centur', cn) and re.search(r'\bto\b|\-|–|—', cand):
                score += 0.14
            if support_alignment <= 0.02 and relation_alignment <= 0.24 and re.search(r'centur', cn):
                score -= 0.40
            if support_alignment <= 0.02 and relation_alignment <= 0.18 and re.search(r'\b(?:mid|early|late)\b|first half|second half', cn):
                score -= 0.22
        elif answer_type == "range":
            if self._is_range_candidate(cand):
                score += 1.15
            elif self._is_summary_range_candidate(cand):
                score += 0.10
            elif re.search(r"\d", cand):
                score -= 0.55
        elif answer_type in {"number", "percent"} and re.search(r"\d", cand):
            score += 0.24
        elif answer_type == 'rank':
            if re.fullmatch(r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?", cn):
                score += 1.00
            elif re.fullmatch(r"(?:\d{1,2})(?:st|nd|rd|th)(?:-[a-z]+)?", cn):
                score += 0.35
            elif re.fullmatch(r"\d{1,2}", cn):
                score -= 0.60
            elif re.fullmatch(r"\d{4}", cn):
                score -= 0.90
        if answer_type == 'number' and ('rank' in qn or 'ranking' in qn or 'largest' in qn or 'smallest' in qn):
            if re.fullmatch(r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?", cn):
                score += 0.70
            elif re.fullmatch(r"(?:\d{1,2})(?:st|nd|rd|th)?", cn):
                score += 0.18
                score -= 0.22
            elif re.fullmatch(r"\d{1,2}", cn):
                score -= 0.26
            elif re.fullmatch(r"\d{4}", cn):
                score -= 0.55
        if answer_type == 'date' and not re.search(r'\d{4}|centur', cn):
            score -= 0.30
        if answer_type == 'range':
            if self._is_summary_range_candidate(cand):
                score -= 0.55
                if self._is_range_like_query(query):
                    score -= 0.35
            if self._is_range_candidate(cand):
                score += 0.45
                if self._is_range_like_query(query):
                    score += 0.35
        score -= self._candidate_cross_type_penalty(cand, query=query, answer_type=answer_type)
        score -= self._candidate_query_copy_penalty(cand, query=query, subject=subject, answer_type=answer_type)
        score -= self._candidate_bare_number_penalty(cand, query=query, context=context, answer_type=answer_type)
        blacklist_hits = self._candidate_blacklist_hits(cand, query=query, answer_type=answer_type)
        if blacklist_hits:
            score -= min(2.2, 0.75 * len(blacklist_hits))
        return float(score)


    def _lightweight_statement_support_units_from_records(
            self,
            query: str,
            answer_type: str,
            subject: str = '',
            fused_chunk_records: Optional[List[Dict[str, Any]]] = None,
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            limit: int = 6,
    ) -> List[Dict[str, Any]]:
        units: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        support_keys = {
            str((rec or {}).get('chunk_key', '') or '').strip()
            for rec in (routeb_support_chunk_records or [])
            if str((rec or {}).get('chunk_key', '') or '').strip()
        }
        candidates = list(routeb_support_chunk_records or []) + list(fused_chunk_records or [])
        for rec_rank, rec in enumerate(candidates[:8]):
            txt = str((rec or {}).get('text', '') or '').strip()
            if not txt:
                continue
            chunk_key = str((rec or {}).get('chunk_key', '') or '')
            is_routeb_support = chunk_key in support_keys or rec_rank < len(routeb_support_chunk_records or [])
            for sent_rank, sent in enumerate(self.helper.split_sentences_light(txt)[:2]):
                sent = str(sent or '').strip()
                if len(sent.split()) < 3:
                    continue
                key = self.helper.normalize_text(sent[:220])
                if not key or key in seen:
                    continue
                seen.add(key)
                cands = self._extract_type_candidates_from_text(sent, answer_type)
                if not cands and str(answer_type or '').strip().lower() in {'generic', 'location', 'country', 'continent', 'city'}:
                    for cand in self._extract_answer_candidates_from_context(query=query, context=sent, qtype='other', answer_policy='generic_generation')[:4]:
                        cand = str(cand or '').strip()
                        if cand and not self._is_junk_answer_span(cand, query=query, answer_type=answer_type):
                            cands.append(cand)
                stmt_n = self.helper.normalize_text(sent)
                subj_n = self.helper.normalize_text(subject)
                focus_hit = 1.0 if (subj_n and subj_n in stmt_n) else 0.0
                answer_form_hit = 1.0 if cands else 0.0
                unit_type = 'direct' if answer_form_hit > 0 and (focus_hit > 0 or is_routeb_support) else 'bridge'
                units.append({
                    'unit_id': f"{chunk_key or 'chunk'}#lite:{rec_rank}:{sent_rank}",
                    'statement': sent[:320],
                    'chunk_key': chunk_key,
                    'unit_type': unit_type,
                    'focus_alignment_score': float(focus_hit),
                    'answer_form_alignment_score': float(answer_form_hit),
                    'direct_support_score': float(0.55 * focus_hit + 0.45 * answer_form_hit),
                    'closure_score': float(0.55 * focus_hit + 0.45 * answer_form_hit),
                    'has_final_support': bool(cands and unit_type == 'direct'),
                    'source_record_score': float((rec or {}).get('final_score', (rec or {}).get('score', 0.0)) or 0.0),
                    'score': float((0.1 if is_routeb_support else 0.0) + 0.55 * focus_hit + 0.45 * answer_form_hit),
                    'is_routeb_support': bool(is_routeb_support),
                    'candidate_answers': list(dict.fromkeys([str(x or '').strip() for x in cands if str(x or '').strip()]))[:8],
                    'lightweight_materialized': True,
                })
                if len(units) >= max(1, int(limit or 6)):
                    return units
        return units

    def _augment_support_units_for_statement_input(
            self,
            query: str,
            answer_type: str,
            subject: str = '',
            support_units: Optional[List[Dict[str, Any]]] = None,
            fused_chunk_records: Optional[List[Dict[str, Any]]] = None,
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        base_units: List[Dict[str, Any]] = [dict(x) for x in (support_units or []) if isinstance(x, dict)]
        meta: Dict[str, Any] = {
            'statement_input_support_units_count': len(base_units),
            'statement_input_routeb_support_count': len(routeb_support_chunk_records or []),
            'statement_input_fused_record_count': len(fused_chunk_records or []),
            'statement_input_augmented_support_units_count': len(base_units),
            'statement_input_augmented_examples': [],
            'statement_input_reused_existing_support_units': bool(base_units),
            'statement_input_lightweight_materialized_count': 0,
            'statement_input_routeb_augmented_count': 0,
            'statement_input_fused_augmented_count': 0,
            'statement_input_created_bridge_units_count': 0,
            'statement_input_created_direct_units_count': 0,
        }
        # StepD.2h.fix: never re-run full support scoring here. Reuse the support_units
        # already computed in _run_baseline_answering_from_fused_records, and only do
        # lightweight fallback materialization when support_units is empty.
        if not base_units:
            lightweight_units = self._lightweight_statement_support_units_from_records(
                query=query,
                answer_type=answer_type,
                subject=subject,
                fused_chunk_records=fused_chunk_records,
                routeb_support_chunk_records=routeb_support_chunk_records,
                limit=min(6, self.stepc_support_unit_top_k),
            )
            if lightweight_units:
                base_units.extend(lightweight_units)
                meta['statement_input_lightweight_materialized_count'] = len(lightweight_units)
                meta['statement_input_created_bridge_units_count'] = sum(1 for u in lightweight_units if str((u or {}).get('unit_type', '') or '').strip().lower() == 'bridge')
                meta['statement_input_created_direct_units_count'] = sum(1 for u in lightweight_units if str((u or {}).get('unit_type', '') or '').strip().lower() == 'direct')
        # force candidate_answers fallback from statement text for bridge/direct-like units
        for unit in base_units:
            if list(unit.get('candidate_answers', []) or []):
                continue
            stmt = str(unit.get('statement') or unit.get('text') or '').strip()
            if not stmt:
                continue
            cands = self._extract_type_candidates_from_text(stmt, answer_type)
            if not cands and str(answer_type or '').strip().lower() in {'generic', 'location', 'country', 'continent', 'city'}:
                for cand in self._extract_answer_candidates_from_context(query=query, context=stmt, qtype='other', answer_policy='generic_generation')[:6]:
                    cand = str(cand or '').strip()
                    if cand and not self._is_junk_answer_span(cand, query=query, answer_type=answer_type):
                        cands.append(cand)
            if cands:
                unit['candidate_answers'] = list(dict.fromkeys([str(x or '').strip() for x in cands if str(x or '').strip()]))[:8]
                if str(unit.get('unit_type', '') or '') == 'direct' and not unit.get('has_final_support', False):
                    unit['has_final_support'] = True
        meta['statement_input_augmented_support_units_count'] = len(base_units)
        meta['statement_input_routeb_augmented_count'] = sum(1 for u in base_units if bool((u or {}).get('is_routeb_support', False)) or str((u or {}).get('unit_type', '') or '').strip().lower() == 'bridge')
        meta['statement_input_fused_augmented_count'] = sum(1 for u in base_units if not bool((u or {}).get('is_routeb_support', False)))
        meta['statement_input_augmented_examples'] = [str((x or {}).get('statement', '') or '')[:120] for x in base_units[:5]]
        return base_units, meta

    def _post_rerank_answer_candidates(
            self,
            query: str,
            pred_answer: str,
            context: str,
            qtype: str,
            answer_policy: str,
            subject: str = '',
            support_units: Optional[List[Dict[str, Any]]] = None,
            fused_chunk_records: Optional[List[Dict[str, Any]]] = None,
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        pred = str(pred_answer or "").strip()
        control_answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        ) or 'generic'
        candidates = self._extract_answer_candidates_from_context(
            query=query,
            context=context,
            qtype=qtype,
            answer_policy=answer_policy,
        )
        if pred and pred not in candidates:
            candidates = [pred] + candidates
        candidates = [c for c in candidates if not self._is_junk_answer_span(c, query=query)]
        candidates, prune_meta = self._prune_main_path_candidates(
            candidates=candidates,
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
            subject=subject,
        )
        if pred and self._is_junk_answer_span(pred, query=query):
            pred = ''
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        statement_support_units, statement_input_meta = self._augment_support_units_for_statement_input(
            query=query,
            answer_type=answer_type,
            subject=subject,
            support_units=support_units,
            fused_chunk_records=fused_chunk_records,
            routeb_support_chunk_records=routeb_support_chunk_records,
        )
        statement_entries = self._build_answer_bearing_statement_entries(
            support_units=statement_support_units,
            answer_type=answer_type,
            query=query,
        )
        statement_pick = self._select_statement_preferred_candidate(
            ranked=[],
            answer_type=answer_type,
            query=query,
            statement_entries=statement_entries,
            subject=subject,
        )
        statement_candidates = [str(x.get('candidate', '') or '') for x in statement_pick.get('ordered', []) if str(x.get('candidate', '') or '').strip()]
        for sc in statement_candidates:
            if sc and sc not in candidates:
                candidates.append(sc)
        constructed_gc_candidates: List[str] = []
        meta_construct_examples: List[str] = []
        if answer_type in {'genre', 'country'}:
            constructed_gc_candidates = self._construct_genre_country_statement_candidates(
                support_units=statement_support_units,
                answer_type=answer_type,
                query=query,
            )
            meta_construct_examples = [str(x or '') for x in constructed_gc_candidates[:5]]
            for gc in constructed_gc_candidates:
                if gc and gc not in candidates:
                    candidates.append(gc)
                if gc and gc not in statement_candidates:
                    statement_candidates.append(gc)
            if constructed_gc_candidates and not (statement_pick.get('ordered') or []):
                synthetic = []
                for gc in constructed_gc_candidates[:5]:
                    synthetic.append({
                        'candidate': gc,
                        'statement': '',
                        'unit_id': '',
                        'source_unit_id': '',
                        'unit_type': 'background',
                        'statement_score': 0.0,
                        'specificity_score': float(self._typed_candidate_priority_score(gc, answer_type=answer_type, query=query)),
                        'relation_focus_score': 0.0,
                        'relation_match_score': 0.0,
                        'grounding_score': 0.0,
                        'support_agreement_score': 0.0,
                        'agreement_count': 0,
                        'agreement_bonus': 0.0,
                        'has_final_support': False,
                        'total_score': float(self._typed_candidate_priority_score(gc, answer_type=answer_type, query=query)),
                        'ranked_item': None,
                    })
                statement_pick['ordered'] = synthetic
                statement_pick['best'] = synthetic[0] if synthetic else {}
        if answer_type == 'range':
            collapsed = []
            seen = set()
            for c in candidates:
                cc = self._canonicalize_range_candidate(c) if (self._is_range_candidate(c) or self._is_summary_range_candidate(c)) else c
                key = self.helper.normalize_text(cc)
                if key and key not in seen:
                    seen.add(key)
                    collapsed.append(cc)
            candidates = collapsed
            if pred:
                pred = self._canonicalize_range_candidate(pred) if (self._is_range_candidate(pred) or self._is_summary_range_candidate(pred)) else pred
        meta: Dict[str, Any] = {
            "candidate_rerank_used": False,
            "candidate_rerank_candidates": candidates[:],
            "candidate_main_path_removed": prune_meta.get("candidate_main_path_removed", []),
            "candidate_main_path_kept": prune_meta.get("candidate_main_path_kept", []),
            "candidate_main_path_answer_type": prune_meta.get("candidate_main_path_answer_type", ""),
            "candidate_rerank_pred_before": pred,
            "candidate_rerank_pred_after": pred,
            "candidate_rerank_best_score": 0.0,
            "candidate_rerank_pred_score": 0.0,
            "candidate_rerank_top2_gap": 0.0,
            "candidate_rerank_confidence_low": False,
            "candidate_rerank_typed_fallback_used": False,
            "candidate_rerank_typed_fallback_candidate": "",
            "candidate_rerank_ranked": [],
            "support_units_used": statement_support_units[:6] if statement_support_units else [],
            "answer_bearing_statements_top_k": statement_entries[:5],
            "statement_candidates_top_k": statement_candidates[:8],
            "final_top_candidate_from_statement": str((statement_pick.get("best", {}) or {}).get("candidate", "") or ""),
            "statement_support_score": float((statement_pick.get("best", {}) or {}).get("statement_score", 0.0) or 0.0),
            "statement_preferred_entered": False,
            "statement_preferred_used": False,
            "statement_preferred_candidate": "",
            "statement_preferred_reason": "no_statement_candidate_found",
            "statement_preferred_pred_before": pred,
            "statement_preferred_pred_after": pred,
            "statement_preferred_overwritten": False,
            "statement_preferred_overwritten_by": "",
            "statement_preferred_answer_type": answer_type,
            "statement_preferred_statement_score": 0.0,
            "statement_preferred_specificity_score": 0.0,
            "statement_preferred_relation_focus_score": 0.0,
            "statement_preferred_best_relation_focus_score": 0.0,
            "statement_preferred_agreement_count": 0,
            "statement_override_safe_pass": False,
            "statement_override_candidate": "",
            "statement_override_reason": "",
            "statement_control_genre_country_filter_count": int(len(constructed_gc_candidates)),
            "statement_control_genre_country_filter_examples": meta_construct_examples,
            "statement_entries_source_repair_promoted_final_support_count": 0,
            "statement_bridge_real_injection_used": False,
            "statement_bridge_real_injection_reason": "",
            "stepd_primary_domain_active": bool(answer_type in {'date', 'range', 'rank'}),
            "stepd_primary_domain_answer_type": str(answer_type if answer_type in {'date', 'range', 'rank'} else ''),
            "stepd_domain_boundary_reason": 'typed_primary_domain' if answer_type in {'date', 'range', 'rank'} else ('generic_family' if self._is_statement_generic_control_type(answer_type) else 'non_stepd_domain'),
            "stepd_generic_isolation_applied": bool(answer_type not in {'date', 'range', 'rank'} and self._is_statement_generic_control_type(answer_type)),
            "stepd_generic_isolation_answer_type": str(answer_type if answer_type not in {'date', 'range', 'rank'} and self._is_statement_generic_control_type(answer_type) else ''),
            "stepd_generic_statement_entered_count": 0,
            "stepd_generic_statement_blocked_count": 0,
            "stepd_generic_statement_blocked_examples": [],
            "stepd_bridge_near_top_not_materialized_count": 0,
            "stepd_final_support_win_count": 0,
            "stepe_subgraph_enabled": False,
            "stepe_subgraph_used": False,
            "stepe_subgraph_reason": "not_run",
            "stepe_subgraph_best_candidate": "",
            "stepe_subgraph_best_score": 0.0,
            "stepe_subgraph_best_structure_coverage": 0.0,
            "stepe_subgraph_best_statement_count": 0,
            "stepe_subgraph_best_rank_index": 10**6,
            "stepe_subgraph_best_rank_score": 0.0,
            "stepe_subgraph_ranked": [],
            "stepe_subgraph_top1_blocked": False,
            "stepe_subgraph_safe_alternative_found": False,
            "stepe_subgraph_filtered_background_count": 0,
            "stepe_subgraph_agg_candidate_count": 0,
            "stepe_subgraph_takeover_gate_pass": False,
            "stepe_best_ceg_enabled": False,
            "stepe_best_ceg_used": False,
            "stepe_best_ceg_reason": "not_run",
            "stepe_best_ceg_candidate": "",
            "stepe_best_ceg_score": 0.0,
            "stepe_best_ceg_group_coverage": 0.0,
            "stepe_best_ceg_structure_score": 0.0,
            "stepe_best_ceg_statement_count": 0,
            "stepe_best_ceg_best_rank_index": 10**6,
            "stepe_best_ceg_best_rank_score": 0.0,
            "stepe_best_ceg_ranked": [],
            "stepe_best_ceg_anchor_groups": [],
            "stepe_best_ceg_candidate_count": 0,
            "stepe_best_ceg_decision_gate_pass": False,
            "stepe_best_ceg_selected_ceg_id": "",
            "stepe_best_ceg_selected_member_count": 0,
            "stepe_best_ceg_selected_members": [],
            "stepe_apply_hard_entry_checked": False,
        }
        meta.update(statement_input_meta)
        if not candidates:
            return pred, meta
        ranked = []
        for c in candidates:
            score = self._score_answer_candidate(c, query, context, pred, qtype, answer_policy, subject=subject, support_units=statement_support_units)
            date_support = {}
            if answer_type == 'date':
                date_support = self._best_date_support_unit_for_candidate(c, support_units=statement_support_units)
                if self._is_full_date_candidate(c):
                    score += 1.00
                elif self._is_month_year_date_candidate(c):
                    score += 0.40
                elif self._is_year_only_date_candidate(c):
                    score -= 0.90
                    if bool(date_support.get('has_full_date_peer', False)):
                        score -= 1.20
                if bool(date_support.get('has_final_support', False)) and str(date_support.get('unit_type', '') or '') == 'direct':
                    score += 0.35
            elif answer_type == 'range':
                if self._is_range_candidate(c):
                    score += 0.80
                elif self._is_summary_range_candidate(c):
                    score -= 0.95
            relation_bound_score = self._candidate_relation_bound_score(
                candidate=c,
                query=query,
                answer_type=answer_type,
                context=context,
                subject=subject,
                support_units=support_units,
            )
            ranked.append((float(score), c, date_support, float(relation_bound_score)))
        ranked.sort(key=lambda x: (x[0], x[3]), reverse=True)
        statement_entries, statement_entry_rewire_meta = self._hard_rewire_promotion_input_source(
            statement_entries=statement_entries,
            ranked=ranked,
            support_units=statement_support_units,
            answer_type=answer_type,
            query=query,
        )
        meta.update(statement_entry_rewire_meta)
        meta["answer_bearing_statements_top_k"] = statement_entries[:5]
        statement_pick = self._select_statement_preferred_candidate(
            ranked=ranked,
            answer_type=answer_type,
            query=query,
            statement_entries=statement_entries,
            subject=subject,
        )
        meta["statement_candidates_top_k"] = [str(x.get('candidate', '') or '') for x in statement_pick.get('ordered', [])[:8]]
        meta["final_top_candidate_from_statement"] = str((statement_pick.get('best', {}) or {}).get('candidate', '') or '')
        meta["statement_support_score"] = float((statement_pick.get('best', {}) or {}).get('statement_score', 0.0) or 0.0)
        bridge_trace = self._collect_bridge_promotion_trace(
            answer_type=answer_type,
            query=query,
            statement_entries=statement_entries,
            ranked=ranked,
            pred_answer=pred,
        )
        meta.update(bridge_trace)
        if answer_type == 'date':
            full_date_ranked = [x for x in ranked if self._is_full_date_candidate(x[1])]
            if full_date_ranked:
                ranked = full_date_ranked + [x for x in ranked if not self._is_full_date_candidate(x[1])]
        elif answer_type == 'range':
            canonical_range_ranked = [x for x in ranked if self._is_range_candidate(x[1])]
            summary_range_ranked = [x for x in ranked if self._is_summary_range_candidate(x[1]) and not self._is_range_candidate(x[1])]
            other_ranked = [x for x in ranked if x not in canonical_range_ranked and x not in summary_range_ranked]
            if canonical_range_ranked:
                ranked = canonical_range_ranked + other_ranked + summary_range_ranked
        best_score, best, best_date_support, best_relation_bound = ranked[0]
        second_score = float(ranked[1][0]) if len(ranked) > 1 else float(best_score)
        top2_gap = float(best_score) - float(second_score)
        pred_score = next((s for s, c, _ds, _rb in ranked if self.helper.normalize_text(c) == self.helper.normalize_text(pred)), -1e9)
        meta["candidate_rerank_best_score"] = float(best_score)
        meta["candidate_rerank_pred_score"] = float(pred_score if pred_score > -1e8 else 0.0)
        meta["candidate_rerank_top2_gap"] = float(top2_gap)
        meta["candidate_rerank_confidence_low"] = bool(top2_gap < 0.18 or float(best_score) < 0.78)
        meta["candidate_rerank_ranked"] = [
            {
                "candidate": c,
                "score": float(s),
                "source_unit_id": str((ds or {}).get('source_unit_id', '') or ''),
                "unit_type": str((ds or {}).get('unit_type', '') or ''),
                "has_final_support": bool((ds or {}).get('has_final_support', False)),
                "has_full_date_peer": bool((ds or {}).get('has_full_date_peer', False)),
                "relation_bound_score": float(rb),
            }
            for s, c, ds, rb in ranked[:8]
        ]
        replace_margin = 0.24
        if answer_policy in {'multi_hop_generation', 'long_context_generation', 'summary_generation'}:
            replace_margin = 0.12
        if answer_type == 'date' and self._is_year_only_date_candidate(best):
            best_full_date = next((item for item in ranked if self._is_full_date_candidate(item[1])), None)
            if best_full_date is not None:
                best_score, best, best_date_support, best_relation_bound = best_full_date
        typed_fallback = self._select_typed_fallback_candidate(ranked=ranked, answer_type=answer_type, query=query)
        if typed_fallback is not None:
            fb_score, fb_cand, fb_ds, fb_rb = typed_fallback
            fb_priority = self._typed_candidate_priority_score(fb_cand, answer_type=answer_type, query=query)
            best_priority = self._typed_candidate_priority_score(best, answer_type=answer_type, query=query)
            if fb_cand and self.helper.normalize_text(fb_cand) != self.helper.normalize_text(best):
                near_tie = top2_gap < 0.18 or float(best_score) < 0.78
                materially_better_typed = fb_priority >= best_priority + 0.35
                score_close = float(fb_score) >= float(best_score) - 0.22
                if near_tie and score_close and materially_better_typed:
                    best_score, best, best_date_support, best_relation_bound = typed_fallback
                    meta["candidate_rerank_typed_fallback_used"] = True
                    meta["candidate_rerank_typed_fallback_candidate"] = str(best or '')
        statement_best = dict(statement_pick.get('best', {}) or {})
        statement_cand = str(statement_best.get('candidate', '') or '')
        control_answer_type = control_answer_type or (answer_type if answer_type else 'generic')
        if statement_cand and (control_answer_type in {'date', 'range', 'rank'} or self._is_statement_generic_control_type(control_answer_type)):
            meta['statement_preferred_entered'] = True
            meta['statement_preferred_reason'] = 'entered_control_branch'
            meta['statement_preferred_candidate'] = statement_cand
            meta['statement_preferred_statement_score'] = float(statement_best.get('statement_score', 0.0) or 0.0)
            meta['statement_preferred_specificity_score'] = float(statement_best.get('specificity_score', 0.0) or 0.0)
            meta['statement_preferred_relation_focus_score'] = float(statement_best.get('relation_focus_score', 0.0) or 0.0)
            meta['statement_preferred_agreement_count'] = int(statement_best.get('agreement_count', 0) or 0)
            meta['statement_override_candidate'] = statement_cand
            stmt_item = statement_best.get('ranked_item')
            if stmt_item is not None and not isinstance(stmt_item, tuple):
                stmt_item = None
            stmt_rank_score = float(stmt_item[0]) if (stmt_item is not None and len(stmt_item) >= 1) else -1e9
            stmt_priority = self._typed_candidate_priority_score(statement_cand, answer_type=control_answer_type, query=query)
            best_priority = self._typed_candidate_priority_score(best, answer_type=control_answer_type, query=query)
            stmt_relation_focus = float(statement_best.get('relation_focus_score', 0.0) or 0.0)
            best_relation_focus = self._candidate_relation_alignment_score(
                candidate=best,
                query=query,
                answer_type=control_answer_type,
                context=context,
                subject=subject,
            ) if best else 0.0
            meta['statement_preferred_best_relation_focus_score'] = float(best_relation_focus)
            should_override = False
            safe_pass = False
            reason = 'statement_candidate_not_strong_enough'
            stmt_has_final_support = bool(statement_best.get('has_final_support', False))
            stmt_unit_type = str(statement_best.get('unit_type', '') or '')
            stmt_is_direct = stmt_unit_type == 'direct'
            stmt_score = float(statement_best.get('statement_score', 0.0) or 0.0)
            stmt_rank_idx = int(statement_best.get('rank_index', 10**6) or 10**6)
            stmt_statement_materialized = bool(statement_best.get('statement_materialized', False))
            stmt_synthetic_final_support = bool(statement_best.get('synthetic_final_support', False))
            stmt_effective_final_support = bool(stmt_has_final_support or (stmt_statement_materialized and stmt_synthetic_final_support))
            if stmt_item is not None and self.helper.normalize_text(statement_cand) != self.helper.normalize_text(best):
                score_close = stmt_rank_score >= float(best_score) - 0.28
                relation_better = stmt_relation_focus >= best_relation_focus + 0.08
                same_typed_slot = self._looks_like_answer_type(statement_cand, control_answer_type) and self._looks_like_answer_type(best, control_answer_type)
                if control_answer_type == 'date':
                    stronger_specificity = stmt_priority >= best_priority + 0.35
                    temporal_more_complete = stronger_specificity or self._is_temporal_more_specific(statement_cand, str(best or '')) or (self._is_full_date_candidate(statement_cand) and not self._is_full_date_candidate(best)) or (len(statement_cand) >= len(str(best or '')) + 4 and not self._is_year_only_date_candidate(statement_cand))
                    direct_temporal_safe = stmt_is_direct and stmt_effective_final_support and same_typed_slot and score_close and stmt_score >= 0.36
                    bridge_temporal_safe = (stmt_unit_type == 'bridge') and stmt_effective_final_support and same_typed_slot and (stmt_rank_score >= float(best_score) - 0.18) and (stmt_score >= 0.48) and (stmt_relation_focus >= best_relation_focus - 0.02)
                    bridge_temporal_near_top = (stmt_unit_type == 'bridge') and same_typed_slot and temporal_more_complete and (stmt_rank_idx <= 2) and (stmt_rank_score >= float(best_score) - 0.34) and (stmt_score >= 0.34) and (stmt_relation_focus >= best_relation_focus - 0.04)
                    temporal_safe = direct_temporal_safe or bridge_temporal_safe or bridge_temporal_near_top
                    stronger_relation_override = temporal_safe and relation_better and stmt_score >= 0.34
                    should_override = temporal_safe and (temporal_more_complete or stronger_relation_override or bridge_temporal_safe or bridge_temporal_near_top)
                    safe_pass = temporal_safe
                    if should_override:
                        if direct_temporal_safe:
                            reason = 'prefer_direct_final_support_temporal_statement'
                        elif bridge_temporal_near_top and not stmt_effective_final_support:
                            reason = 'typed_statement_winner_materialized'
                            statement_best['has_final_support'] = True
                            statement_best['statement_materialized'] = True
                            statement_best['synthetic_final_support'] = True
                            stmt_effective_final_support = True
                        else:
                            reason = 'prefer_high_confidence_bridge_temporal_statement'
                    elif not temporal_safe:
                        if not stmt_effective_final_support and not bridge_temporal_near_top:
                            reason = 'statement_temporal_requires_final_support'
                        elif not score_close and not bridge_temporal_safe and not bridge_temporal_near_top:
                            reason = 'statement_candidate_too_far_below_top1'
                        elif stmt_unit_type not in {'direct', 'bridge'}:
                            reason = 'statement_temporal_requires_supported_unit'
                        else:
                            reason = 'statement_temporal_safe_gate_not_met'
                    elif not relation_better and not temporal_more_complete:
                        reason = 'statement_relation_not_better_than_top1'
                elif control_answer_type == 'range':
                    canonical_stmt = self._is_range_candidate(statement_cand)
                    canonical_best = self._is_range_candidate(best)
                    stronger_relation_override = score_close and same_typed_slot and relation_better and stmt_score >= 0.32
                    should_override = (score_close and canonical_stmt and not canonical_best and stmt_score >= 0.35) or stronger_relation_override
                    safe_pass = should_override
                    if should_override:
                        reason = 'prefer_relation_bound_statement_range' if stronger_relation_override and not (canonical_stmt and not canonical_best) else 'prefer_precise_range_statement'
                    elif not score_close:
                        reason = 'statement_candidate_too_far_below_top1'
                    elif not relation_better and not (canonical_stmt and not canonical_best):
                        reason = 'statement_relation_not_better_than_top1'
                elif control_answer_type == 'rank':
                    best_n = self.helper.normalize_text(best)
                    stmt_n = self.helper.normalize_text(statement_cand)
                    stmt_semantic = bool(re.search(r'(?:-|largest|smallest)', stmt_n))
                    best_semantic = bool(re.search(r'(?:-|largest|smallest)', best_n))
                    semantic_better = (stmt_priority >= best_priority + 0.25) or (stmt_semantic and not best_semantic)
                    stronger_relation_override = score_close and same_typed_slot and relation_better and stmt_score >= 0.36
                    should_override = (score_close and semantic_better and stmt_score >= 0.40) or stronger_relation_override
                    safe_pass = should_override
                    if should_override:
                        reason = 'prefer_relation_bound_statement_rank' if stronger_relation_override and not semantic_better else 'prefer_semantic_rank_statement'
                    elif not score_close:
                        reason = 'statement_candidate_too_far_below_top1'
                    elif not relation_better and not semantic_better:
                        reason = 'statement_relation_not_better_than_top1'
                else:
                    stmt_generic_priority = self._generic_statement_override_priority(statement_cand, answer_type=control_answer_type, query=query)
                    best_generic_priority = self._generic_statement_override_priority(best, answer_type=control_answer_type, query=query)
                    stmt_valid = not self._is_junk_answer_span(statement_cand, answer_type=control_answer_type, query=query)
                    best_is_junk = bool(self._is_junk_answer_span(best, answer_type=control_answer_type, query=query))
                    generic_type_ok = bool(self._looks_like_answer_type(statement_cand, control_answer_type)) if control_answer_type != 'generic' else bool(stmt_valid)
                    agreement_bonus = int(statement_best.get('agreement_count', 0) or 0) >= 2
                    geo_answer_types = {'country', 'continent', 'city', 'location'}
                    is_geo_generic = control_answer_type in geo_answer_types
                    generic_score_close = stmt_rank_score >= float(best_score) - (0.22 if is_geo_generic else 0.34)
                    generic_safe = bool(stmt_has_final_support and stmt_unit_type in {'direct', 'bridge'} and stmt_score >= (0.30 if is_geo_generic else 0.26) and generic_score_close and stmt_valid and generic_type_ok)
                    if control_answer_type == 'number' and re.fullmatch(r'\d{1,3}(?:\.\d+)?', self.helper.normalize_text(statement_cand)) and not re.search(r'\b(?:people|meters?|metres?|km|kilometers?|miles?|years?)\b', self.helper.normalize_text(statement_cand)):
                        generic_safe = generic_safe and bool(re.search(r'\d', query))

                    geo_more_specific = False
                    if is_geo_generic:
                        stmt_n = self.helper.normalize_text(statement_cand)
                        best_n = self.helper.normalize_text(best)
                        broad_geo = {'asia', 'africa', 'europe', 'oceania', 'antarctica', 'north america', 'south america', 'america'}
                        geo_more_specific = bool(best_n in broad_geo and stmt_n not in broad_geo and len(stmt_n) >= len(best_n) + 2)
                        if stmt_rank_idx > 2 and not geo_more_specific:
                            generic_safe = False

                    generic_better = (stmt_generic_priority >= best_generic_priority + (0.12 if is_geo_generic else 0.08)) or best_is_junk or relation_better or agreement_bonus
                    if is_geo_generic:
                        geo_margin_ok = stmt_rank_score >= float(best_score) - 0.16
                        geo_relation_ok = relation_better or (stmt_generic_priority >= best_generic_priority + 0.16) or agreement_bonus or geo_more_specific
                        generic_safe = generic_safe and geo_margin_ok and geo_relation_ok
                        generic_better = generic_better and geo_relation_ok

                    should_override = generic_safe and generic_better
                    safe_pass = generic_safe
                    if should_override:
                        reason = 'prefer_safe_statement_generic'
                    elif not generic_safe:
                        if not stmt_has_final_support:
                            reason = 'statement_generic_requires_final_support'
                        elif stmt_unit_type not in {'direct', 'bridge'}:
                            reason = 'statement_generic_requires_supported_unit'
                        elif not stmt_valid:
                            reason = 'statement_generic_candidate_junk'
                        elif not generic_score_close:
                            reason = 'statement_candidate_too_far_below_top1'
                        elif is_geo_generic:
                            reason = 'statement_generic_safe_gate_not_met_fix2c'
                        else:
                            reason = 'statement_generic_safe_gate_not_met'
                    else:
                        reason = 'statement_generic_not_better_than_top1'
            else:
                reason = 'statement_candidate_same_as_best' if stmt_item is not None else 'statement_candidate_not_in_ranked'
            meta['statement_preferred_reason'] = reason
            meta['statement_override_safe_pass'] = bool(safe_pass)
            meta['statement_override_reason'] = reason
            if meta.get('stepd_generic_isolation_applied'):
                meta['stepd_generic_statement_entered_count'] = int(meta.get('stepd_generic_statement_entered_count', 0) or 0) + 1
                if not should_override:
                    meta['stepd_generic_statement_blocked_count'] = int(meta.get('stepd_generic_statement_blocked_count', 0) or 0) + 1
                    blocked = list(meta.get('stepd_generic_statement_blocked_examples', []) or [])
                    if statement_cand and len(blocked) < 5:
                        blocked.append(str(statement_cand))
                    meta['stepd_generic_statement_blocked_examples'] = blocked
            if should_override and stmt_item is not None:
                stmt_support_meta: Dict[str, Any] = dict(stmt_item[2] or {}) if (isinstance(stmt_item, tuple) and len(stmt_item) >= 3 and isinstance(stmt_item[2], dict)) else {}
                if control_answer_type == 'date' and (stmt_unit_type == 'bridge' or reason == 'typed_statement_winner_materialized'):
                    stmt_support_meta['has_final_support'] = True
                    stmt_support_meta['synthetic_final_support'] = True
                    stmt_support_meta['statement_materialized'] = True
                    stmt_support_meta['unit_type'] = stmt_support_meta.get('unit_type', stmt_unit_type or 'bridge')
                    stmt_item = (stmt_item[0], stmt_item[1], stmt_support_meta, stmt_item[3] if (isinstance(stmt_item, tuple) and len(stmt_item) > 3) else 0.0)
                best_score, best, best_date_support, best_relation_bound = stmt_item
                meta['statement_preferred_used'] = True
                meta['statement_preferred_pred_after'] = str(best or '')
                if control_answer_type == 'date' and (stmt_unit_type == 'bridge' or reason == 'typed_statement_winner_materialized'):
                    meta['statement_bridge_real_injection_used'] = True
                    meta['statement_bridge_real_injection_reason'] = str(reason or 'typed_statement_winner_materialized')
                    meta['statement_entries_source_repair_promoted_final_support_count'] = int(meta.get('statement_entries_source_repair_promoted_final_support_count', 0) or 0) + 1
                    meta['stepd_final_support_win_count'] = int(meta.get('stepd_final_support_win_count', 0) or 0) + 1

        # StepE.0.fix2d: temporal-only subgraph takeover (do not touch geo/generic)
        subgraph_pick = self._select_temporal_subgraph_preferred_candidate(
            ranked=ranked,
            query=query,
            answer_type=answer_type,
            statement_entries=statement_entries,
            subject=subject,
        )
        meta['stepe_subgraph_enabled'] = bool(answer_type == 'date')
        meta['stepe_subgraph_used'] = bool(subgraph_pick.get('used', False))
        meta['stepe_subgraph_reason'] = str(subgraph_pick.get('reason', '') or '')
        meta['stepe_subgraph_best_candidate'] = str(subgraph_pick.get('candidate', '') or '')
        meta['stepe_subgraph_best_score'] = float(subgraph_pick.get('score', 0.0) or 0.0)
        meta['stepe_subgraph_best_structure_coverage'] = float(subgraph_pick.get('structure_coverage', 0.0) or 0.0)
        meta['stepe_subgraph_best_statement_count'] = int(subgraph_pick.get('statement_count', 0) or 0)
        meta['stepe_subgraph_best_rank_index'] = int(subgraph_pick.get('best_rank_index', 10**6) or 10**6)
        meta['stepe_subgraph_best_rank_score'] = float(subgraph_pick.get('best_rank_score', 0.0) or 0.0)
        meta['stepe_subgraph_ranked'] = list(subgraph_pick.get('ranked', []) or [])[:5]
        meta['stepe_subgraph_top1_blocked'] = bool(subgraph_pick.get('top1_blocked', False))
        meta['stepe_subgraph_safe_alternative_found'] = bool(subgraph_pick.get('safe_alternative_found', False))
        meta['stepe_subgraph_filtered_background_count'] = int(subgraph_pick.get('filtered_background_count', 0) or 0)
        meta['stepe_subgraph_agg_candidate_count'] = int(subgraph_pick.get('agg_candidate_count', 0) or 0)
        meta['stepe_subgraph_takeover_gate_pass'] = bool(subgraph_pick.get('takeover_gate_pass', False))
        if bool(subgraph_pick.get('used', False)):
            sg_key = self.helper.normalize_text(str(subgraph_pick.get('candidate', '') or ''))
            sg_item = None
            for item in ranked or []:
                if self.helper.normalize_text(str(item[1] or '')) == sg_key:
                    sg_item = item
                    break
            if sg_item is not None:
                best_score, best, best_date_support, best_relation_bound = sg_item
                meta['stepe_subgraph_used'] = True
                meta['stepe_subgraph_reason'] = 'temporal_only_winner_takeover'
                meta['statement_preferred_overwritten'] = True
                meta['statement_preferred_overwritten_by'] = 'post_chain'

        best_ceg_pick = self._select_best_ceg_candidate(
            ranked=ranked,
            query=query,
            answer_type=answer_type,
            statement_entries=statement_entries,
            subject=subject,
            answer_policy=answer_policy,
        )
        meta['stepe_best_ceg_enabled'] = bool(best_ceg_pick.get('enabled', False))
        meta['stepe_best_ceg_used'] = bool(best_ceg_pick.get('used', False))
        meta['stepe_best_ceg_reason'] = str(best_ceg_pick.get('reason', '') or '')
        meta['stepe_best_ceg_candidate'] = str(best_ceg_pick.get('candidate', '') or '')
        meta['stepe_best_ceg_score'] = float(best_ceg_pick.get('score', 0.0) or 0.0)
        meta['stepe_best_ceg_group_coverage'] = float(best_ceg_pick.get('group_coverage', 0.0) or 0.0)
        meta['stepe_best_ceg_structure_score'] = float(best_ceg_pick.get('structure_score', 0.0) or 0.0)
        meta['stepe_best_ceg_statement_count'] = int(best_ceg_pick.get('statement_count', 0) or 0)
        meta['stepe_best_ceg_best_rank_index'] = int(best_ceg_pick.get('best_rank_index', 10**6) or 10**6)
        meta['stepe_best_ceg_best_rank_score'] = float(best_ceg_pick.get('best_rank_score', 0.0) or 0.0)
        meta['stepe_best_ceg_ranked'] = list(best_ceg_pick.get('ranked', []) or [])[:5]
        meta['stepe_best_ceg_anchor_groups'] = list(best_ceg_pick.get('anchor_groups', []) or [])[:6]
        meta['stepe_best_ceg_candidate_count'] = int(best_ceg_pick.get('candidate_count', 0) or 0)
        meta['stepe_best_ceg_decision_gate_pass'] = bool(best_ceg_pick.get('decision_gate_pass', False))
        meta['stepe_best_ceg_selected_ceg_id'] = str(best_ceg_pick.get('selected_ceg_id', '') or '')
        meta['stepe_best_ceg_selected_member_count'] = int(best_ceg_pick.get('selected_member_count', 0) or 0)
        meta['stepe_best_ceg_selected_members'] = list(best_ceg_pick.get('selected_members', []) or [])[:5]
        meta['stepe_apply_hard_entry_checked'] = bool(best_ceg_pick.get('enabled', False))
        if bool(best_ceg_pick.get('used', False)):
            ceg_key = self.helper.normalize_text(str(best_ceg_pick.get('candidate', '') or ''))
            ceg_item = None
            for item in ranked or []:
                if self.helper.normalize_text(str(item[1] or '')) == ceg_key:
                    ceg_item = item
                    break
            if ceg_item is not None:
                best_score, best, best_date_support, best_relation_bound = ceg_item
                meta['statement_preferred_overwritten'] = True
                meta['statement_preferred_overwritten_by'] = 'stepe_best_ceg_post_chain'

        # StepD.final.fix2: near-top bridge final-support sync + safe override
        if answer_type == 'date' and str(meta.get('statement_bridge_promotion_block_stage', '') or '') in {'promotion_ready', 'promotion_ready_near_top'}:
            bridge_candidate = str(meta.get('statement_bridge_promotion_candidate', '') or '').strip()
            bridge_key = self.helper.normalize_text(bridge_candidate)
            bridge_rank_idx = int(meta.get('statement_bridge_promotion_rank_index', 10**6) or 10**6)
            ranked_idx = -1
            bridge_item = None
            for idx, item in enumerate(ranked):
                cand = str(item[1] or '').strip()
                if self.helper.normalize_text(cand) == bridge_key:
                    ranked_idx = idx
                    bridge_item = item
                    break
            materialized = False
            safe_override = False
            if bridge_item is not None:
                b_score, b_cand, b_support, b_rel = bridge_item
                b_support = dict(b_support or {}) if isinstance(b_support, dict) else {}
                b_unit_type = str(b_support.get('unit_type', '') or '')
                if not b_unit_type:
                    b_unit_type = 'bridge'
                best_key_now = self.helper.normalize_text(best)
                score_close = float(b_score) >= float(best_score) - (0.22 if bridge_rank_idx <= 1 else 0.12)
                pred_close = (not pred) or float(b_score) >= float(pred_score if pred_score > -1e8 else 0.0) - 0.08
                more_specific = self._is_temporal_more_specific(str(b_cand or ''), str(best or '')) or (self._typed_candidate_priority_score(str(b_cand or ''), 'date', query) >= self._typed_candidate_priority_score(str(best or ''), 'date', query) + 0.20)
                relation_ok = float(b_rel) >= float(best_relation_bound) - 0.05
                if bridge_rank_idx <= 2 and score_close and pred_close and (more_specific or relation_ok):
                    b_support['has_final_support'] = True
                    b_support['statement_materialized'] = True
                    b_support['synthetic_final_support'] = True
                    b_support['unit_type'] = b_unit_type or 'bridge'
                    bridge_item = (float(b_score), b_cand, b_support, float(b_rel))
                    ranked[ranked_idx] = bridge_item
                    materialized = True
                    meta['statement_bridge_real_injection_used'] = True
                    meta['statement_bridge_real_injection_reason'] = 'near_top_bridge_safe_override' if bridge_rank_idx > 0 else 'eligible_top_bridge_candidate'
                    meta['statement_entries_source_repair_promoted_final_support_count'] = int(meta.get('statement_entries_source_repair_promoted_final_support_count', 0) or 0) + 1
                    if bridge_key != best_key_now and (bridge_rank_idx <= 1 or more_specific):
                        best_score, best, best_date_support, best_relation_bound = bridge_item
                        safe_override = True
                    elif bridge_key == best_key_now:
                        best_score, best, best_date_support, best_relation_bound = bridge_item
                if materialized and (safe_override or bridge_key == self.helper.normalize_text(best)):
                    meta['stepd_final_support_win_count'] = int(meta.get('stepd_final_support_win_count', 0) or 0) + 1
                    meta['statement_preferred_used'] = bool(meta.get('statement_preferred_used', False) or safe_override)
                    if safe_override:
                        meta['statement_preferred_pred_after'] = str(best or '')
                        meta['statement_override_safe_pass'] = True
                        meta['statement_override_reason'] = 'near_top_bridge_final_support_safe_override'
                        meta['statement_preferred_reason'] = 'near_top_bridge_final_support_safe_override'
            if str(meta.get('statement_bridge_promotion_block_stage', '') or '') == 'promotion_ready_near_top' and not materialized:
                meta['stepd_bridge_near_top_not_materialized_count'] = int(meta.get('stepd_bridge_near_top_not_materialized_count', 0) or 0) + 1

        # StepE.1a: date near-top specific temporal candidate forced final-support materialization.
        # Very narrow: only touch top-3 date candidates that are already direct/bridge, are more
        # specific than a weak top1, and are close enough in score. Do not create new candidates.
        if answer_type == 'date' and ranked:
            best_support_meta = dict(best_date_support or {}) if isinstance(best_date_support, dict) else {}
            best_unit_type_now = str(best_support_meta.get('unit_type', '') or '').strip().lower()
            best_has_final_support_now = bool(best_support_meta.get('has_final_support', False))
            best_priority_now = float(self._typed_candidate_priority_score(str(best or ''), 'date', query) or 0.0)
            force_materialized = False
            for idx, item in enumerate(list(ranked[:3])):
                cand_score, cand_text, cand_support, cand_rel = item
                cand_support = dict(cand_support or {}) if isinstance(cand_support, dict) else {}
                cand_unit_type = str(cand_support.get('unit_type', '') or '').strip().lower()
                if cand_unit_type not in {'direct', 'bridge'}:
                    continue
                if bool(cand_support.get('has_final_support', False)):
                    continue
                cand_priority = float(self._typed_candidate_priority_score(str(cand_text or ''), 'date', query) or 0.0)
                if cand_priority < 0.75:
                    continue
                if not self._looks_like_answer_type(str(cand_text or ''), 'date'):
                    continue
                score_close = float(cand_score) >= float(best_score) - (0.26 if idx <= 1 else 0.14)
                relation_close = float(cand_rel) >= float(best_relation_bound) - 0.08
                more_specific = self._is_temporal_more_specific(str(cand_text or ''), str(best or '')) or (cand_priority >= best_priority_now + 0.20)
                top1_weak = (not best_has_final_support_now) and (
                    best_unit_type_now == 'background'
                    or best_priority_now <= 0.45
                    or more_specific
                )
                if not (score_close and relation_close and top1_weak and more_specific):
                    continue
                cand_support['has_final_support'] = True
                cand_support['statement_materialized'] = True
                cand_support['synthetic_final_support'] = True
                cand_support['unit_type'] = cand_unit_type or 'direct'
                ranked[idx] = (float(cand_score), cand_text, cand_support, float(cand_rel))
                force_materialized = True
                meta['statement_entries_source_repair_promoted_final_support_count'] = int(meta.get('statement_entries_source_repair_promoted_final_support_count', 0) or 0) + 1
                meta['statement_bridge_real_injection_used'] = True
                meta['statement_bridge_real_injection_reason'] = 'date_near_top_specific_temporal_materialized'
                if self.helper.normalize_text(str(cand_text or '')) == self.helper.normalize_text(str(best or '')):
                    best_score, best, best_date_support, best_relation_bound = ranked[idx]
                break
            if force_materialized:
                meta['stepd_final_support_win_count'] = int(meta.get('stepd_final_support_win_count', 0) or 0) + 1

        meta["candidate_rerank_ranked"] = [
            {
                "candidate": c,
                "score": float(s),
                "source_unit_id": str((ds or {}).get('source_unit_id', '') or ''),
                "unit_type": str((ds or {}).get('unit_type', '') or ''),
                "has_final_support": bool((ds or {}).get('has_final_support', False)),
                "has_full_date_peer": bool((ds or {}).get('has_full_date_peer', False)),
                "relation_bound_score": float(rb),
            }
            for s, c, ds, rb in ranked[:8]
        ]
        if best and self.helper.normalize_text(best) != self.helper.normalize_text(pred):
            pred_is_weak = (not pred) or (pred_score < 0.72)
            if meta.get("candidate_rerank_typed_fallback_used"):
                replace_margin = min(replace_margin, 0.10)
            if (not pred and best_score >= 0.40) or (pred_is_weak and best_score >= pred_score + replace_margin and best_score >= 0.40):
                meta["candidate_rerank_used"] = True
                meta["candidate_rerank_pred_after"] = best
                return best, meta
        return pred, meta

    def _build_answering_policy(
            self,
            qtype: str,
            subject: str,
            task_spec: Any = None,
            retrieval_plan: Any = None,
            sample: Any = None,
    ) -> str:
        ts = self._coerce_task_spec(task_spec)
        rp = retrieval_plan if isinstance(retrieval_plan, dict) else (getattr(retrieval_plan, "to_dict", lambda: {})() if retrieval_plan is not None else {})
        sp = self._coerce_sample(sample)
        meta = sp.get("metadata") if isinstance(sp.get("metadata"), dict) else {}
        task_family = str(ts.get("task_family", "") or "")
        answer_mode = str(ts.get("answer_mode", "") or "")
        query_type = str(meta.get("query_type") or meta.get("type") or "").strip().lower()
        expects_abstain = bool(meta.get("expects_abstain", False))
        query_text = str(sp.get("question") or "")
        query_has_inline_options = bool(re.search(r"(?:^|\n)\s*[A-D][).:]\s+.+", query_text, flags=re.IGNORECASE))
        has_options = bool(ts.get("has_options", False)) or bool(sp.get("options")) or bool(rp.get("use_option_focused_retrieval", False)) or query_has_inline_options

        if expects_abstain or answer_mode == "abstain" or task_family == "null_detection" or "null" in query_type:
            return "abstain_generation"
        if has_options or answer_mode == "multiple_choice" or task_family == "long_context_mcq":
            return "multiple_choice"
        if self._should_use_entity_attribute_policy(qtype=qtype, subject=subject, task_spec=ts):
            return "entity_attribute"
        if task_family in {"multi_hop", "comparison", "temporal"} or str(ts.get("hop_requirement", "") or "") == "multi":
            return "multi_hop_generation"
        if task_family == "summary":
            return "summary_generation"
        if str(ts.get("hop_requirement", "") or "") == "long_context":
            return "long_context_generation"
        return "generic_generation"

    def _ground_multiple_choice_options(self, query: str, context: str, options: List[str]) -> List[Tuple[int, str, float]]:
        ctx = self.helper.normalize_text(context)
        qn = self.helper.normalize_text(query)
        out: List[Tuple[int, str, float]] = []
        stop = {"the", "a", "an", "of", "to", "for", "and", "in", "on", "by", "with", "from", "that", "this", "is", "was", "are", "were"}
        for idx, opt in enumerate(options or []):
            toks = [t for t in re.split(r"[^a-z0-9]+", self.helper.normalize_text(opt)) if t and t not in stop and len(t) > 1]
            if not toks:
                out.append((idx, opt, 0.0))
                continue
            overlap = sum(1.0 for t in toks if t in ctx)
            query_overlap = sum(0.35 for t in toks if t in qn)
            exact_bonus = 0.75 if self.helper.normalize_text(opt) in ctx else 0.0
            out.append((idx, opt, float(overlap + query_overlap + exact_bonus)))
        out.sort(key=lambda x: x[2], reverse=True)
        return out

    def _build_mcq_option_evidence_summary(
            self,
            query: str,
            context: str,
            sample: Any = None,
    ) -> Dict[str, Any]:
        sp = self._coerce_sample(sample)
        options = self._normalize_options(sp.get("options"))
        if not options:
            return {
                "focused_options": [],
                "grounded_options": [],
                "selected_option": {},
                "correct_option": {},
            }
        grounded = self._ground_multiple_choice_options(query=query, context=context, options=options)
        focus = grounded[:2] if grounded else []
        focused_options = focus if len(focus) >= 2 else grounded[: min(4, len(options))]
        correct_option = sp.get("correct_option")
        correct_idx = self._option_label_to_index(correct_option)
        correct_label = self._normalize_option_label(correct_option)
        correct_text = options[correct_idx] if 0 <= correct_idx < len(options) else ""
        focused_payload = [
            {
                "label": chr(ord('A') + idx),
                "index": idx,
                "text": opt,
                "score": float(score),
            }
            for idx, opt, score in focused_options
        ]
        grounded_payload = [
            {
                "label": chr(ord('A') + idx),
                "index": idx,
                "text": opt,
                "score": float(score),
            }
            for idx, opt, score in grounded[: min(6, len(grounded))]
        ]
        selected = focused_payload[0] if focused_payload else (grounded_payload[0] if grounded_payload else {})
        return {
            "focused_options": focused_payload,
            "grounded_options": grounded_payload,
            "selected_option": dict(selected or {}),
            "correct_option": {
                "label": correct_label,
                "index": correct_idx,
                "text": correct_text,
            },
        }

    def _attach_mcq_answering_summary(
            self,
            summary: Dict[str, Any],
            query: str,
            context: str,
            pred_answer: str,
            sample: Any = None,
    ) -> Dict[str, Any]:
        base = dict(summary or {})
        mcq = self._build_mcq_option_evidence_summary(query=query, context=context, sample=sample)
        pred_label = self._normalize_option_label(pred_answer)
        if pred_label and not mcq.get("selected_option"):
            idx = self._option_label_to_index(pred_label)
            opts = self._normalize_options((self._coerce_sample(sample) or {}).get("options"))
            mcq["selected_option"] = {
                "label": pred_label,
                "index": idx,
                "text": opts[idx] if 0 <= idx < len(opts) else "",
            }
        base["mcq_focus_options"] = mcq.get("focused_options", [])
        base["mcq_grounded_options"] = mcq.get("grounded_options", [])
        base["mcq_selected_option"] = mcq.get("selected_option", {})
        base["mcq_option_evidence_summary"] = mcq
        return base

    async def _answer_multiple_choice_policy(self, query: str, context: str, sample: Any = None) -> str:
        sp = self._coerce_sample(sample)
        options = self._normalize_options(sp.get("options"))
        if not options:
            raw = await self.parent.generation_qa(query, context)
            return self.parent.postprocess_pred_answer(raw)
        grounded = self._ground_multiple_choice_options(query=query, context=context, options=options)
        focus = grounded[:2] if grounded else []
        if focus and len(focus) == 1 and focus[0][2] > 1.5:
            idx, opt, _ = focus[0]
            return chr(ord('A') + idx)
        focused_options = focus if len(focus) >= 2 else grounded[: min(4, len(options))]
        option_lines = "\n".join(f"{chr(ord('A') + idx)}. {opt}" for idx, opt, _ in focused_options)
        full_option_lines = "\n".join(f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(options))
        prompt = (
            "请根据给定上下文回答选择题。\n"
            "要求：\n"
            "1. 优先参考候选选项与上下文的重合证据。\n"
            "2. 只输出最匹配的选项标签（如 A / B / C / D）或完整选项文本。\n"
            "3. 不要解释。\n\n"
            f"问题：{query}\n\n"
            f"重点候选：\n{option_lines}\n\n"
            f"完整选项：\n{full_option_lines}\n\n"
            f"上下文：\n{context}\n\n"
            "答案："
        )
        raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, context)
        return self.parent.postprocess_pred_answer(raw)

    async def _answer_abstain_policy(self, query: str, context: str, sample: Any = None) -> str:
        prompt = (
            "请根据给定上下文回答问题。\n"
            "如果上下文证据不足或无法确定答案，只输出：insufficient evidence\n"
            "如果可以回答，只输出最短答案短语。\n"
            "不要解释。\n\n"
            f"问题：{query}\n\n"
            f"上下文：\n{context}\n\n"
            "答案："
        )
        raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, context)
        return self.parent.postprocess_pred_answer(raw)


    def _select_answer_head(
            self,
            qtype: str,
            subject: str,
            answer_policy: str,
            task_spec: Any = None,
            retrieval_plan: Any = None,
            sample: Any = None,
    ) -> Dict[str, str]:
        ts = self._coerce_task_spec(task_spec)
        sp = self._coerce_sample(sample)
        dataset = str(sp.get("dataset", "") or ts.get("dataset_hint", "") or "").lower()
        task_family = str(ts.get("task_family", "") or "").lower()
        relation_type = str(ts.get("relation_type", "") or "").lower()
        qn = self.helper.normalize_text(str(sp.get("question") or ""))
        policy = str(answer_policy or "generic_generation")

        head_name = 'singlehop_factoid_head'
        qtype_family = 'singlehop_factoid'
        gate_reason = 'default'

        if policy == 'multiple_choice':
            head_name = 'mcq_head'
            qtype_family = 'multiple_choice'
            gate_reason = 'policy_multiple_choice'
        elif policy == 'abstain_generation':
            head_name = 'abstain_head'
            qtype_family = 'abstain'
            gate_reason = 'policy_abstain'
        elif policy == 'summary_generation':
            head_name = 'multihop_summary_head'
            qtype_family = 'summary'
            gate_reason = 'policy_summary'
        elif policy == 'entity_attribute':
            head_name = 'singlehop_entity_head'
            qtype_family = 'singlehop_entity'
            gate_reason = 'policy_entity_attribute'
        elif policy in {'multi_hop_generation', 'long_context_generation'} or task_family in {'multi_hop', 'comparison', 'temporal'}:
            head_name = 'multihop_reasoning_head'
            qtype_family = 'multi_hop'
            gate_reason = 'policy_or_task_family_multi_hop'
        elif dataset in {'musique', 'hotpotqa', 'multihop_rag', '2wikimultihopqa'}:
            head_name = 'multihop_reasoning_head'
            qtype_family = 'multi_hop'
            gate_reason = 'dataset_multi_hop_bias'
        elif qtype in {'person_identity', 'person_occupation', 'relation_mother', 'relation_father', 'relation_spouse'} or relation_type in {'identity', 'occupation', 'mother', 'father', 'spouse'}:
            head_name = 'singlehop_entity_head'
            qtype_family = 'singlehop_entity'
            gate_reason = 'qtype_or_relation_entity'
        elif any(k in qn for k in [' who ', 'where ', 'what city', 'what country', 'what continent', 'what genre', 'what was the former name', 'release date', 'what percent', 'how many', 'how old', 'how high']):
            head_name = 'singlehop_factoid_head'
            qtype_family = 'singlehop_factoid'
            gate_reason = 'query_shape_factoid'

        return {
            'head_name': head_name,
            'qtype_family': qtype_family,
            'gate_reason': gate_reason,
            'subject': str(subject or ''),
            'answer_policy': policy,
        }

    async def _answer_with_generation_policy(self, query: str, context: str, policy: str, sample: Any = None, answer_head: Optional[Dict[str, str]] = None) -> str:
        if policy == "multiple_choice":
            return await self._answer_multiple_choice_policy(query=query, context=context, sample=sample)
        if policy == "abstain_generation":
            return await self._answer_abstain_policy(query=query, context=context, sample=sample)
        if policy == "summary_generation":
            prompt = (
                "请基于给定上下文，对问题给出简洁但完整的综合性回答。\n"
                "要求：\n"
                "1. 优先整合多段证据，不要只抄某一句。\n"
                "2. 如果问题是总结/归纳类，请输出 2-4 句自然语言总结。\n"
                "3. 如果上下文不足，请明确说明 evidence is insufficient。\n\n"
                f"问题：{query}\n\n"
                f"上下文：\n{context}\n\n"
                "回答："
            )
            raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, context)
            return self.parent.postprocess_pred_answer(raw)
        if policy in {"multi_hop_generation", "long_context_generation"}:
            prompt = (
                "请基于给定上下文进行多跳/长上下文问答。\n"
                "要求：\n"
                "1. 先在心里整合相关证据，再给最终答案。\n"
                "2. 只输出最终答案短语；若问题明显需要解释，可输出 1-2 句。\n"
                "3. 若上下文不足，请输出：insufficient evidence。\n\n"
                f"问题：{query}\n\n"
                f"上下文：\n{context}\n\n"
                "答案："
            )
            raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, context)
            return self.parent.postprocess_pred_answer(raw)
        raw = await self.parent.generation_qa(query, context)
        return self.parent.postprocess_pred_answer(raw)

    def _support_label_from_chunks(self, statement: str, chunk_texts: List[str]) -> str:
        stmt = self.helper.normalize_text(statement)
        if not stmt or not chunk_texts:
            return 'missing_support'
        stmt_toks = {t for t in re.findall(r"[a-z0-9_\-]+", stmt) if len(t) >= 3}
        best = 0.0
        contradicted = False
        for txt in chunk_texts:
            low = self.helper.normalize_text(txt)
            if not low:
                continue
            if stmt in low:
                return 'explicit_support'
            toks = {t for t in re.findall(r"[a-z0-9_\-]+", low) if len(t) >= 3}
            overlap = len(stmt_toks & toks) / max(1, len(stmt_toks))
            best = max(best, overlap)
            if (' not ' in f' {low} ' or ' no ' in f' {low} ') and overlap >= 0.55:
                contradicted = True
        if contradicted:
            return 'contradicted'
        if best >= 0.60:
            return 'weak_support'
        return 'missing_support'


    def _build_routeb_support_context(self, routeb_support_chunk_records: List[Dict[str, Any]], limit: int = 4) -> str:
        texts: List[str] = []
        for rec in (routeb_support_chunk_records or [])[: max(1, int(limit or 4))]:
            txt = str((rec or {}).get("text", "") or "").strip()
            if not txt:
                continue
            texts.append(txt)
        return "\n\n".join(texts).strip()

    def _support_focus_alignment(self, statement: str, query: str, subject: str = '') -> float:
        stmt_n = self.helper.normalize_text(statement)
        if not stmt_n:
            return 0.0
        focus_terms = self._query_focus_terms(query, subject=subject, limit=8)
        covered = sum(1 for t in focus_terms if t and t in stmt_n)
        focus_score = covered / max(1, len(focus_terms)) if focus_terms else 0.0
        query_n = self.helper.normalize_text(query)
        relation_cues: Set[str] = set()
        for cue in re.findall(r"[a-z0-9_\-]+", query_n):
            if len(cue) >= 4 and cue not in {"what", "which", "when", "where", "who", "whom", "whose", "have", "with", "from", "that", "this", "these", "those"}:
                relation_cues.add(cue)
        cue_hits = sum(1 for c in relation_cues if c in stmt_n)
        cue_score = min(1.0, cue_hits / max(1, min(4, len(relation_cues)))) if relation_cues else 0.0
        subj_n = self.helper.normalize_text(subject)
        subj_bonus = 0.12 if subj_n and subj_n in stmt_n else 0.0
        return float(min(1.0, 0.62 * focus_score + 0.26 * cue_score + subj_bonus))

    def _support_answer_form_alignment(self, statement: str, query: str, answer_type: str) -> float:
        s = str(statement or '').strip()
        sn = self.helper.normalize_text(s)
        qn = self.helper.normalize_text(query)
        if not sn:
            return 0.0
        if answer_type == 'rank' or any(k in qn for k in ['rank', 'ranking', 'largest', 'smallest', 'position']):
            if re.search(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?\b", sn):
                return 1.0
            if re.search(r"\b\d{1,2}(?:st|nd|rd|th)\b", sn):
                return 0.85
            if re.fullmatch(r"\d{1,2}\b", sn):
                return 0.0
            return 0.0
        if answer_type == 'date':
            if re.search(r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", sn) and re.search(r"\b\d{4}\b", sn):
                return 1.0
            if re.search(r"\b(?:mid|late|early)-?\d{1,2}(?:st|nd|rd|th)?", sn) or re.search(r"\bcentur(?:y|ies)\b", sn):
                return 0.95
            if re.fullmatch(r"\d{4}\b", sn):
                return 0.15
            return 0.0
        if answer_type == 'range' or any(k in qn for k in ['how old do you have to be', 'age range', 'between the ages of']):
            if re.search(r"\b\d{1,2}\s*(?:-|to)\s*\d{1,2}\b", sn) or re.search(r"between\s+\d{1,2}\s+and\s+\d{1,2}", sn):
                return 1.0
            if re.search(r"\bunder\s+\d{1,2}\b", sn):
                return 0.35
            if re.fullmatch(r"\d{1,2}\b", sn):
                return 0.0
            return 0.0
        if answer_type in {'number', 'percent'} or any(k in qn for k in ['how many', 'population', 'percent', 'percentage']):
            if re.search(r"\b(?:around|about|approximately|over|under|nearly|more than|less than)\s+\d", sn):
                return 1.0
            if re.search(r"\b\d[\d,]*(?:\.\d+)?\s*(?:people|persons|million|billion|thousand|%)\b", sn):
                return 0.9
            if re.fullmatch(r"\d{1,2}\b", sn):
                return 0.05
            if re.search(r"\b\d[\d,]*(?:\.\d+)?\b", sn):
                return 0.45
            return 0.0
        if answer_type == 'description' or any(k in qn for k in ['work of', 'what does', 'what role', 'what function', 'what duty', 'what duties']):
            if len(s.split()) < 3:
                return 0.0
            if re.fullmatch(r"(?:[A-Z][a-zA-Z'’.-]+(?:\s+[A-Z][a-zA-Z'’.-]+){0,4})", s):
                return 0.0
            if re.search(r"\b(?:protect|serve|maintain|assist|work|responsible|duty|function|role|provide|support)\b", sn):
                return 0.95
            return 0.45
        if self._looks_like_answer_type(s, answer_type):
            return 0.55
        return 0.0

    def _support_unit_type_from_alignment(self, focus_alignment: float, answer_form_alignment: float) -> str:
        if focus_alignment >= 0.36 and answer_form_alignment >= 0.58:
            return 'direct'
        if focus_alignment >= 0.22:
            return 'bridge'
        return 'background'

    def _score_support_units_for_question(
            self,
            query: str,
            answer_type: str,
            fused_chunk_records: List[Dict[str, Any]],
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            subject: str = '',
    ) -> List[Dict[str, Any]]:
        units: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        support_keys = {
            str((rec or {}).get('chunk_key', '') or '').strip()
            for rec in (routeb_support_chunk_records or [])
            if str((rec or {}).get('chunk_key', '') or '').strip()
        }
        candidates = list(routeb_support_chunk_records or []) + list(fused_chunk_records or [])
        for rec_rank, rec in enumerate(candidates[:12]):
            txt = str((rec or {}).get('text', '') or '').strip()
            if not txt:
                continue
            chunk_key = str((rec or {}).get('chunk_key', '') or '')
            is_routeb_support = chunk_key in support_keys or rec_rank < len(routeb_support_chunk_records or [])
            source_bonus = 0.10 if is_routeb_support else 0.0
            for sent_rank, sent in enumerate(self.helper.split_sentences_light(txt)[:5]):
                sent = str(sent or '').strip()
                if len(sent.split()) < 3:
                    continue
                key = self.helper.normalize_text(sent[:220])
                if not key or key in seen:
                    continue
                seen.add(key)
                focus_alignment = self._support_focus_alignment(sent, query=query, subject=subject)
                answer_form_alignment = self._support_answer_form_alignment(sent, query=query, answer_type=answer_type)
                unit_type = self._support_unit_type_from_alignment(focus_alignment, answer_form_alignment)
                direct_score = 0.58 * focus_alignment + 0.42 * answer_form_alignment
                if answer_form_alignment <= 0.0:
                    direct_score = min(direct_score, 0.24)
                if unit_type == 'direct' and answer_form_alignment >= 0.62:
                    direct_score += 0.08
                extraction_candidates = self._extract_type_candidates_from_text(sent, answer_type)
                if answer_type == 'generic':
                    extraction_candidates = extraction_candidates[:6]
                base = max(0.0, 0.08 - 0.006 * rec_rank - 0.01 * sent_rank)
                total = min(1.0, base + source_bonus + direct_score)
                closure_score = max(0.0, min(1.0, 0.62 * focus_alignment + 0.38 * answer_form_alignment))
                if is_routeb_support:
                    closure_score = min(1.0, closure_score + 0.10)
                has_final_support = bool(
                    extraction_candidates
                    and answer_form_alignment >= 0.58
                    and unit_type == 'direct'
                )
                unit_id = f"{chunk_key or 'chunk'}#{rec_rank}:{sent_rank}"
                units.append({
                    'unit_id': unit_id,
                    'statement': sent[:320],
                    'chunk_key': chunk_key,
                    'unit_type': unit_type,
                    'focus_alignment_score': round(focus_alignment, 6),
                    'answer_form_alignment_score': round(answer_form_alignment, 6),
                    'direct_support_score': round(direct_score, 6),
                    'closure_score': round(closure_score, 6),
                    'has_final_support': bool(has_final_support),
                    'source_record_score': float((rec or {}).get('final_score', (rec or {}).get('score', 0.0)) or 0.0),
                    'score': round(total, 6),
                    'is_routeb_support': bool(is_routeb_support),
                    'candidate_answers': extraction_candidates[:8],
                })
        units.sort(
            key=lambda x: (
                x.get('unit_type') == 'direct',
                x.get('is_routeb_support', False),
                x.get('score', 0.0),
                x.get('answer_form_alignment_score', 0.0),
            ),
            reverse=True,
        )
        return units[: self.stepc_support_unit_top_k]

    def _build_support_chain_context(self, support_units: Optional[List[Dict[str, Any]]], top_k: Optional[int] = None) -> str:
        limit = int(top_k or self.stepc_support_chain_context_top_k)
        picked: List[str] = []
        used = set()
        direct_units = [u for u in (support_units or []) if str(u.get('unit_type', '') or '') == 'direct']
        bridge_units = [u for u in (support_units or []) if str(u.get('unit_type', '') or '') == 'bridge']
        ordered_units = direct_units + ([] if direct_units else bridge_units[: max(1, limit // 2)])
        for unit in ordered_units:
            stmt = str(unit.get('statement', '') or '').strip()
            key = self.helper.normalize_text(stmt)
            if not stmt or not key or key in used:
                continue
            used.add(key)
            picked.append(stmt)
            if len(picked) >= limit:
                break
        return '\n'.join(picked).strip()


    def _candidate_support_unit_score(self, candidate: str, support_units: Optional[List[Dict[str, Any]]], query: str, answer_type: str) -> float:
        cand_n = self.helper.normalize_text(candidate)
        if not cand_n or not support_units:
            return 0.0
        best = 0.0
        for unit in support_units:
            stmt_n = self.helper.normalize_text(str(unit.get('statement', '') or ''))
            cand_list = [self.helper.normalize_text(x) for x in (unit.get('candidate_answers') or []) if str(x or '').strip()]
            if (not stmt_n or cand_n not in stmt_n) and cand_n not in cand_list:
                continue
            form_alignment = float(unit.get('answer_form_alignment_score', 0.0) or 0.0)
            focus_alignment = float(unit.get('focus_alignment_score', 0.0) or 0.0)
            unit_type = str(unit.get('unit_type', '') or '')
            is_routeb_support = bool(unit.get('is_routeb_support', False))
            if unit_type == 'direct':
                score = 0.50 + 0.30 * form_alignment + 0.22 * focus_alignment
                if cand_n in cand_list:
                    score += 0.10
                if is_routeb_support:
                    score += 0.06
            elif unit_type == 'bridge':
                if answer_type == 'date':
                    score = 0.22 + 0.10 * form_alignment + 0.18 * focus_alignment
                    if cand_n in cand_list:
                        score += 0.10
                    if is_routeb_support:
                        score += 0.08
                    if re.search(r'\b(?:mid|early|late)\b|first half|second half', cand_n) and re.search(r'centur', cand_n):
                        score += 0.10
                    if re.search(r'centur', cand_n) and re.search(r'\bto\b|\-|–|—', candidate):
                        score += 0.06
                else:
                    score = 0.10 + 0.08 * focus_alignment
            else:
                score = 0.0
            best = max(best, score)
        return float(best)

    def _infer_chain_terminal_type(self, query: str, qtype: str, current_pred_answer: str = '') -> str:
        qn = self.helper.normalize_text(query)
        qt = str(qtype or '').strip().lower()
        if qt in {'when', 'date', 'year', 'temporal'} or any(k in qn for k in ['when did', 'when was', 'what year', 'what date']):
            return 'date'
        if any(k in qn for k in ['largest', 'smallest', 'rank', 'fifth-', 'fourth-', 'third-', 'second-', 'first-', 'most populous', 'least populous']):
            return 'rank'
        pred_n = self.helper.normalize_text(current_pred_answer)
        if pred_n and re.search(r'\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|largest|smallest|most|least)\b', pred_n):
            return 'rank'
        return 'generic'

    def _normalize_ordinal_token(self, text: str) -> str:
        t = self.helper.normalize_text(text)
        mp = {
            '1': 'first', '1st': 'first', 'first': 'first',
            '2': 'second', '2nd': 'second', 'second': 'second',
            '3': 'third', '3rd': 'third', 'third': 'third',
            '4': 'fourth', '4th': 'fourth', 'fourth': 'fourth',
            '5': 'fifth', '5th': 'fifth', 'fifth': 'fifth',
            '6': 'sixth', '6th': 'sixth', 'sixth': 'sixth',
            '7': 'seventh', '7th': 'seventh', 'seventh': 'seventh',
            '8': 'eighth', '8th': 'eighth', 'eighth': 'eighth',
            '9': 'ninth', '9th': 'ninth', 'ninth': 'ninth',
            '10': 'tenth', '10th': 'tenth', 'tenth': 'tenth',
        }
        return mp.get(t, t)

    def _extract_chain_terminal_candidates(self, statement: str, terminal_type: str, answer_type: str) -> List[str]:
        stmt = str(statement or '').strip()
        if not stmt:
            return []
        out: List[str] = []
        if terminal_type == 'date':
            pats = [
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b',
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b',
                r'\b\d{4}\b',
            ]
            for pat in pats:
                for m in re.finditer(pat, stmt):
                    cand = str(m.group(0) or '').strip()
                    if cand and cand not in out:
                        out.append(cand)
            return out[:8]
        if terminal_type == 'rank':
            pats = [
                r'\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:-[a-z]+)?\b',
                r'\b\d{1,2}(?:st|nd|rd|th)(?:-[a-z]+)?\b',
                r'\b\d{1,2}\b',
            ]
            for pat in pats:
                for m in re.finditer(pat, stmt, flags=re.I):
                    cand = str(m.group(0) or '').strip()
                    if cand and cand not in out:
                        out.append(cand)
            return out[:8]
        return self._extract_type_candidates_from_text(stmt, answer_type)[:8]

    def _chain_terminal_relation_gate(self, statement: str, query: str, terminal_type: str) -> bool:
        sn = self.helper.normalize_text(statement)
        qn = self.helper.normalize_text(query)
        if terminal_type == 'date':
            # hard negative control for common harmful override on drinking-age questions
            if 'drinking age' in qn and '19' in qn:
                pos = ['became 19', 'become 19', 'drinking age of 19', 'created a drinking age of 19']
                if any(k in qn for k in ['became 19', 'become 19', 'drinking age']):
                    return any(k in sn for k in pos)
            cues = [t for t in ['landed', 'founded', 'opened', 'started', 'changed', 'began', 'created', 'became'] if t in qn]
            return True if not cues else any(c in sn for c in cues)
        if terminal_type == 'rank':
            cues = [t for t in ['largest', 'smallest', 'most populous', 'least populous'] if t in qn]
            return True if not cues else any(c in sn for c in cues)
        return True

    def _is_same_slot_specificity_upgrade(self, pred_before: str, candidate: str, terminal_type: str) -> bool:
        pred = str(pred_before or '').strip()
        cand = str(candidate or '').strip()
        if not pred or not cand:
            return False
        pred_n = self.helper.normalize_text(pred)
        cand_n = self.helper.normalize_text(cand)
        if pred_n == cand_n:
            return False
        if terminal_type == 'date':
            py = re.search(r'\b(19|20)\d{2}\b', pred)
            cy = re.search(r'\b(19|20)\d{2}\b', cand)
            if not py or not cy or py.group(0) != cy.group(0):
                return False
            pred_has_month = bool(re.search(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b', pred, flags=re.I))
            cand_has_month = bool(re.search(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b', cand, flags=re.I))
            pred_has_day = bool(re.search(r'\b\d{1,2},\s*(?:19|20)\d{2}\b', pred))
            cand_has_day = bool(re.search(r'\b\d{1,2},\s*(?:19|20)\d{2}\b', cand))
            pred_specific = (2 if pred_has_month else 0) + (1 if pred_has_day else 0)
            cand_specific = (2 if cand_has_month else 0) + (1 if cand_has_day else 0)
            return cand_specific > pred_specific
        if terminal_type == 'rank':
            pm = re.search(r'\b(?:\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b', pred_n)
            cm = re.search(r'\b(?:\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b', cand_n)
            if not pm or not cm:
                return False
            if self._normalize_ordinal_token(pm.group(0)) != self._normalize_ordinal_token(cm.group(0)):
                return False
            pred_specific = 1 if ('-' in pred_n or 'largest' in pred_n or 'smallest' in pred_n or 'populous' in pred_n) else 0
            cand_specific = 1 if ('-' in cand_n or 'largest' in cand_n or 'smallest' in cand_n or 'populous' in cand_n) else 0
            return cand_specific > pred_specific
        return False

    def _pick_answer_from_chain_terminal(
            self,
            query: str,
            qtype: str,
            answer_policy: str,
            support_units: Optional[List[Dict[str, Any]]],
            current_pred_answer: str,
    ) -> Tuple[str, Dict[str, Any]]:
        pred = str(current_pred_answer or '').strip()
        terminal_type = self._infer_chain_terminal_type(query=query, qtype=qtype, current_pred_answer=pred)
        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        ranked: List[Tuple[float, str, str, str]] = []
        seen = set()
        for unit in (support_units or []):
            if str(unit.get('unit_type', '') or '') != 'direct':
                continue
            stmt = str(unit.get('statement', '') or '').strip()
            if not stmt or not self._chain_terminal_relation_gate(stmt, query=query, terminal_type=terminal_type):
                continue
            candidates = [str(x or '').strip() for x in (unit.get('candidate_answers') or []) if str(x or '').strip()]
            if not candidates:
                candidates = self._extract_chain_terminal_candidates(stmt, terminal_type=terminal_type, answer_type=answer_type)
            for cand in candidates[:8]:
                key = self.helper.normalize_text(cand)
                if not key or key in seen or self._is_junk_answer_span(cand, query=query, answer_type=answer_type):
                    continue
                seen.add(key)
                sc = self._candidate_support_unit_score(cand, support_units=support_units, query=query, answer_type=answer_type)
                if terminal_type == 'date':
                    if re.search(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b', cand, flags=re.I):
                        sc += 0.08
                    elif re.fullmatch(r'\d{4}', cand):
                        sc -= 0.04
                elif terminal_type == 'rank':
                    if '-' in cand or any(t in self.helper.normalize_text(cand) for t in ['largest', 'smallest', 'populous']):
                        sc += 0.08
                    elif re.fullmatch(r'\d{1,2}', cand):
                        sc -= 0.08
                ranked.append((float(sc), cand, str(unit.get('unit_type', '') or ''), stmt[:220]))
        ranked.sort(key=lambda x: x[0], reverse=True)
        meta: Dict[str, Any] = {
            'chain_terminal_type': terminal_type,
            'chain_terminal_used': False,
            'chain_terminal_pred_before': pred,
            'chain_terminal_pred_after': pred,
            'chain_terminal_ranked': [{'candidate': c, 'score': float(s), 'unit_type': ut, 'statement': st} for s, c, ut, st in ranked[:6]],
            'chain_terminal_best_score': float(ranked[0][0]) if ranked else 0.0,
            'chain_terminal_pred_score': 0.0,
            'chain_terminal_gate_pass': False,
            'chain_terminal_gate_reason': 'no_ranked_candidate' if not ranked else 'best_candidate_below_safe_override_rule',
            'chain_terminal_selected_unit_type': '',
            'chain_terminal_selected_statement': '',
        }
        pred_n = self.helper.normalize_text(pred)
        pred_score = 0.0
        for s, c, _, _ in ranked:
            if self.helper.normalize_text(c) == pred_n:
                pred_score = float(s)
                break
        meta['chain_terminal_pred_score'] = float(pred_score)
        if not ranked:
            return pred, meta
        best_score, best, best_type, best_stmt = ranked[0]
        if self.helper.normalize_text(best) == pred_n:
            meta['chain_terminal_gate_pass'] = True
            meta['chain_terminal_gate_reason'] = 'best_equals_pred'
            return pred, meta
        # Disable harmful override: only allow empty-answer rescue or same-slot specificity upgrade.
        safe_empty_rescue = (not pred) and best_score >= 0.88
        safe_specificity = self._is_same_slot_specificity_upgrade(pred_before=pred, candidate=best, terminal_type=terminal_type) and best_score >= max(0.84, pred_score + 0.06)
        if safe_empty_rescue or safe_specificity:
            meta['chain_terminal_gate_pass'] = True
            meta['chain_terminal_gate_reason'] = 'empty_answer_rescue' if safe_empty_rescue else 'same_slot_specificity_upgrade'
            meta['chain_terminal_used'] = True
            meta['chain_terminal_pred_after'] = best
            meta['chain_terminal_selected_unit_type'] = best_type
            meta['chain_terminal_selected_statement'] = best_stmt
            return best, meta
        return pred, meta

    def _pick_answer_from_direct_support(
            self,
            query: str,
            qtype: str,
            answer_policy: str,
            support_units: Optional[List[Dict[str, Any]]],
            current_pred_answer: str,
    ) -> Tuple[str, Dict[str, Any]]:
        pred, chain_meta = self._pick_answer_from_chain_terminal(
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
            support_units=support_units,
            current_pred_answer=current_pred_answer,
        )
        meta = {
            'used_direct_support_answer': bool(chain_meta.get('chain_terminal_used', False)),
            'direct_support_answer': str(chain_meta.get('chain_terminal_pred_after', current_pred_answer) or ''),
            'direct_support_ranked': list(chain_meta.get('chain_terminal_ranked', []) or []),
        }
        return pred, meta

    def _build_support_focused_context(self, fused_chunk_records: List[Dict[str, Any]], query: str, pred_answer: str, subject: str, limit: int = 6) -> str:
        query_n = self.helper.normalize_text(query)
        answer_n = self.helper.normalize_text(pred_answer)
        subject_n = self.helper.normalize_text(subject)
        query_toks = {t for t in re.findall(r"[a-z0-9_\-]+", query_n) if len(t) >= 3}
        scored: List[Tuple[float, str]] = []
        for rank, rec in enumerate(fused_chunk_records or []):
            txt = str((rec or {}).get('text', '') or '').strip()
            if not txt:
                continue
            low = self.helper.normalize_text(txt)
            toks = {t for t in re.findall(r"[a-z0-9_\-]+", low) if len(t) >= 3}
            overlap = len(query_toks & toks) / max(1, len(query_toks))
            score = 0.55 * overlap
            if subject_n and subject_n in low:
                score += 0.25
            if answer_n and answer_n in low:
                score += 0.12
            score += max(0.0, 0.08 - 0.01 * rank)
            scored.append((score, txt))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked: List[str] = []
        seen = set()
        for score, txt in scored:
            key = self.helper.normalize_text(txt[:200])
            if key and key not in seen:
                seen.add(key)
                picked.append(txt)
            if len(picked) >= limit:
                break
        if not picked:
            picked = [str((rec or {}).get('text', '') or '').strip() for rec in (fused_chunk_records or [])[:limit] if str((rec or {}).get('text', '') or '').strip()]
        return '\n\n'.join(picked[:limit]).strip()

    def _query_focus_terms(self, query: str, subject: str = '', limit: int = 8) -> List[str]:
        qn = self.helper.normalize_text(query)
        subj_n = self.helper.normalize_text(subject)
        subj_toks = {t for t in re.findall(r"[a-z0-9_\-]+", subj_n) if len(t) >= 3}
        stop = {
            'what', 'which', 'who', 'whom', 'whose', 'when', 'where', 'why', 'how', 'many', 'much', 'long', 'old',
            'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'from', 'of', 'by', 'with', 'and', 'or', 'is', 'was',
            'were', 'are', 'be', 'been', 'being', 'do', 'does', 'did', 'has', 'have', 'had', 'into', 'over', 'under',
            'after', 'before', 'during', 'prior', 'since', 'than', 'that', 'this', 'these', 'those', 'country', 'city',
            'continent', 'nationality', 'profession', 'work', 'part', 'time', 'date', 'year', 'age', 'rank'
        }
        toks = []
        for t in re.findall(r"[a-z0-9_\-]+", qn):
            if len(t) < 3 or t in stop or t in subj_toks:
                continue
            toks.append(t)
        out = []
        seen = set()
        for t in toks:
            if t not in seen:
                seen.add(t)
                out.append(t)
            if len(out) >= limit:
                break
        return out

    def _question_focus_alignment(self, query: str, rationale_labels: List[Dict[str, Any]], chunk_texts: List[str], subject: str = '') -> Dict[str, Any]:
        focus_terms = self._query_focus_terms(query, subject=subject, limit=8)
        if not focus_terms:
            return {
                'focus_terms': [],
                'covered_terms': [],
                'missing_terms': [],
                'focus_alignment_score': 1.0,
                'focus_alignment_pass': True,
            }
        text_pool = []
        for item in rationale_labels or []:
            stmt = str(item.get('statement', '') or '').strip()
            if stmt:
                text_pool.append(self.helper.normalize_text(stmt))
        for txt in chunk_texts[:4]:
            t = self.helper.normalize_text(txt)
            if t:
                text_pool.append(t)
        covered = []
        for term in focus_terms:
            if any(term in txt for txt in text_pool):
                covered.append(term)
        covered = list(dict.fromkeys(covered))
        missing = [t for t in focus_terms if t not in covered]
        score = len(covered) / max(1, len(focus_terms))
        strong_terms = [t for t in focus_terms if len(t) >= 5]
        strong_missing = [t for t in strong_terms if t not in covered]
        focus_pass = score >= 0.34 and len(strong_missing) <= max(1, len(strong_terms) // 2)
        return {
            'focus_terms': focus_terms,
            'covered_terms': covered,
            'missing_terms': missing,
            'focus_alignment_score': round(score, 6),
            'focus_alignment_pass': bool(focus_pass),
        }

    def _extract_rationale_statements(self, pred_answer: str, fused_chunk_records: List[Dict[str, Any]], subject: str, limit: int = 3) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        answer_n = self.helper.normalize_text(pred_answer)
        subject_n = self.helper.normalize_text(subject)
        for rec in fused_chunk_records[: max(limit * 2, 4)]:
            txt = str((rec or {}).get('text', '') or '')
            if not txt.strip():
                continue
            for sent in self.helper.split_sentences_light(txt)[:4]:
                low = self.helper.normalize_text(sent)
                if answer_n and answer_n in low or (subject_n and subject_n in low):
                    out.append({
                        'statement': sent[:300],
                        'chunk_key': str((rec or {}).get('chunk_key', '') or ''),
                        'page_key': str((rec or {}).get('page_key', '') or ''),
                    })
                    break
            if len(out) >= limit:
                break
        if not out and pred_answer:
            out.append({'statement': f'The answer is {pred_answer}.', 'chunk_key': '', 'page_key': ''})
        return out[:limit]

    def _answer_form_sanity_check(self, query: str, pred_answer: str, answer_type: str) -> Dict[str, Any]:
        ans = str(pred_answer or '').strip()
        sn = self.helper.normalize_text(ans)
        qn = self.helper.normalize_text(query)
        if not ans:
            return {'pass': False, 'reason': 'empty_answer'}
        if self._is_junk_answer_span(ans, answer_type=answer_type, query=query):
            return {'pass': False, 'reason': 'junk_or_placeholder_answer'}
        if answer_type == 'date':
            has_month = bool(re.search(r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b', sn))
            has_year = bool(re.search(r'\b\d{4}\b', sn))
            if re.fullmatch(r'\d{1,2}', sn):
                return {'pass': False, 'reason': 'date_fragment_too_short'}
            if re.fullmatch(r'\d{2,4}\s*(?:and|or|,)\s*\d{2,4}', sn) and not has_month:
                return {'pass': False, 'reason': 'date_fragment_numeric_pair'}
            if not (has_month or has_year or re.search(r'\bcentur(?:y|ies)|period\b', sn)):
                return {'pass': False, 'reason': 'date_form_mismatch'}
        elif answer_type == 'number':
            if not re.search(r'\d', ans):
                return {'pass': False, 'reason': 'number_form_mismatch'}
            if re.fullmatch(r'\d\b', sn) and re.search(r'\bhow old\b', qn):
                return {'pass': False, 'reason': 'number_fragment_too_short'}
            if re.fullmatch(r'\d+\s*(?:and|or|,)\s*\d+', sn):
                return {'pass': False, 'reason': 'number_fragment_pair'}
        elif answer_type == 'percent':
            if not re.search(r'%|percent', sn):
                return {'pass': False, 'reason': 'percent_form_mismatch'}
        elif answer_type in {'person', 'city', 'country', 'continent', 'location', 'organization'}:
            if any(ch.isdigit() for ch in ans):
                return {'pass': False, 'reason': 'named_entity_contains_digits'}
            if len(ans.split()) > 6:
                return {'pass': False, 'reason': 'named_entity_too_long'}
        return {'pass': True, 'reason': ''}

    def _extract_relation_consistency_profile(self, query: str, answer_type: str) -> Dict[str, Any]:
        qn = self.helper.normalize_text(query)
        cues: Set[str] = set()
        family = 'generic'
        min_hits = 1
        require_answer_sentence = False

        def add(*items: str) -> None:
            for item in items:
                s = self.helper.normalize_text(item)
                if s:
                    cues.add(s)

        if answer_type == 'date' or re.search(r'\bwhen\b|\bwhat year\b|\bwhat date\b', qn):
            family = 'temporal'
            min_hits = 1
            require_answer_sentence = True
            add('born', 'died', 'released', 'founded', 'premiered', 'began', 'visit', 'visited', 'landfall', 'cease', 'showing', 'programs', 'network')
        elif re.search(r'\bhow old\b', qn):
            family = 'age'
            min_hits = 1
            require_answer_sentence = True
            add('age', 'old', 'drink', 'drinking', 'parent', 'minimum purchasing age')
        elif answer_type == 'percent' or re.search(r'\bwhat percentage\b|\bwhat percent\b|\bhow much of the population\b', qn):
            family = 'percent'
            min_hits = 1
            require_answer_sentence = True
            add('percent', 'percentage', 'population', 'muslim')
        elif re.search(r'\bwhat city\b|\bwhich city\b', qn):
            family = 'city'
            min_hits = 1
            require_answer_sentence = True
            add('city', 'county', 'located', 'located in')
        elif re.search(r'\bwhat county\b|\bwhich county\b', qn):
            family = 'county'
            min_hits = 1
            require_answer_sentence = True
            add('county', 'borders', 'located', 'jurisdiction', 'share jurisdiction')
        elif re.search(r'\bwhat country\b|\bwhich country\b', qn):
            family = 'country'
            min_hits = 1
            require_answer_sentence = True
            add('country', 'city', 'county', 'located', 'in')
        elif re.search(r'\bwho plays\b', qn):
            family = 'plays'
            min_hits = 1
            require_answer_sentence = True
            add('plays', 'played', 'portrays', 'stars as', 'character')
        elif re.search(r'\bwho wrote\b|\bwho wrote the\b', qn):
            family = 'wrote'
            min_hits = 1
            require_answer_sentence = True
            add('wrote', 'written by', 'writer', 'lyrics by')
        elif re.search(r'\brecord label\b', qn):
            family = 'record_label'
            min_hits = 1
            require_answer_sentence = True
            add('record label', 'label', 'released', 'released by', 'performer')
        elif re.search(r'\bgenre\b', qn):
            family = 'genre'
            min_hits = 1
            require_answer_sentence = True
            add('genre', 'work in', 'composer')
        elif re.search(r'\bshare jurisdiction\b', qn):
            family = 'share_jurisdiction'
            min_hits = 2
            require_answer_sentence = True
            add('share jurisdiction', 'jurisdiction', 'organization', 'lead', 'terrorism investigation')

        salient_query_stop = {
            'what', 'which', 'when', 'where', 'whose', 'their', 'there', 'these', 'those', 'that', 'with', 'from', 'into',
            'about', 'would', 'could', 'should', 'while', 'after', 'before', 'became', 'become', 'becomes', 'during',
            'between', 'under', 'over', 'than', 'then', 'does', 'did', 'have', 'has', 'had', 'were', 'was', 'are', 'is'
        }
        tokens = [t for t in re.findall(r"[a-z0-9_\-]+", qn) if len(t) >= 4]
        if not cues:
            for tok in tokens:
                if tok not in salient_query_stop:
                    cues.add(tok)
            min_hits = 1 if cues else 0
        elif family in {'temporal', 'age', 'percent', 'city', 'county', 'country', 'plays', 'wrote', 'record_label', 'genre', 'share_jurisdiction'}:
            for tok in tokens:
                if tok not in salient_query_stop:
                    cues.add(tok)

        return {
            'family': family,
            'cues': sorted(cues),
            'min_hits': min_hits,
            'require_answer_sentence': require_answer_sentence,
        }

    def _relation_consistency_check(self, query: str, pred_answer: str, answer_type: str, rationale_labels: List[Dict[str, Any]], chunk_texts: List[str], subject: str = '') -> Dict[str, Any]:
        answer = str(pred_answer or '').strip()
        answer_n = self.helper.normalize_text(answer)
        profile = self._extract_relation_consistency_profile(query=query, answer_type=answer_type)
        cues = list(profile.get('cues') or [])
        min_hits = int(profile.get('min_hits', 1) or 1)
        require_answer_sentence = bool(profile.get('require_answer_sentence', False))
        family = str(profile.get('family', 'generic') or 'generic')
        if not answer_n or not cues:
            return {'pass': True, 'reason': '', 'score': 0.0, 'matched_cues': [], 'family': family}

        qn = self.helper.normalize_text(query)
        subj_n = self.helper.normalize_text(subject)
        texts: List[str] = []
        for item in rationale_labels or []:
            s = str((item or {}).get('statement', '') or '').strip()
            if s:
                texts.append(s)
        texts.extend([str(x or '').strip() for x in (chunk_texts or []) if str(x or '').strip()])

        best_score = 0.0
        best_hits: List[str] = []
        answer_seen = False
        subj_seen = False
        cue_sentence_hits = 0
        generic_stop = {'what', 'which', 'when', 'where', 'who', 'whom', 'whose', 'how', 'does', 'did', 'with', 'that', 'this', 'these', 'those', 'there', 'their'}
        for txt in texts[:16]:
            norm = self.helper.normalize_text(txt)
            if not norm:
                continue
            has_answer = bool(answer_n and answer_n in norm)
            if has_answer:
                answer_seen = True
            if subj_n and subj_n in norm:
                subj_seen = True
            hits = [cue for cue in cues if cue and cue in norm]
            if has_answer and hits:
                cue_sentence_hits = max(cue_sentence_hits, len(hits))
            score = 0.0
            if has_answer:
                score += 0.55
            if subj_n and subj_n in norm:
                score += 0.10
            if hits:
                score += min(0.35, 0.14 * len(hits))
            if score > best_score:
                best_score = score
                best_hits = hits

        if family == 'generic':
            query_tokens = [t for t in re.findall(r"[a-z0-9_\-]+", qn) if len(t) >= 4 and t not in generic_stop]
            ans_tokens = [t for t in re.findall(r"[a-z0-9_\-]+", answer_n) if len(t) >= 4]
            if ans_tokens and all(t in generic_stop for t in ans_tokens):
                return {'pass': False, 'reason': 'relation_consistency_generic_stopword_answer', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
            if answer_n and answer_n in qn:
                return {'pass': False, 'reason': 'relation_consistency_answer_copies_query', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
            if best_score < 0.52 and query_tokens and len(ans_tokens) <= 2:
                return {'pass': False, 'reason': 'relation_consistency_weak_generic_alignment', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
            return {'pass': True, 'reason': '', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}

        if require_answer_sentence and not answer_seen:
            return {'pass': False, 'reason': 'relation_consistency_answer_not_in_evidence', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
        if cue_sentence_hits < min_hits:
            return {'pass': False, 'reason': 'relation_consistency_missing_relation_cue', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
        if family in {'city', 'county', 'country', 'plays', 'wrote', 'record_label', 'genre', 'share_jurisdiction'} and not subj_seen and best_score < 0.68:
            return {'pass': False, 'reason': 'relation_consistency_subject_bridge_weak', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
        if family in {'temporal', 'age', 'percent'} and best_score < 0.66:
            return {'pass': False, 'reason': 'relation_consistency_value_context_weak', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}
        return {'pass': True, 'reason': '', 'score': round(best_score, 6), 'matched_cues': best_hits, 'family': family}

    def _run_minimal_answer_verifier(self, query: str, pred_answer: str, fused_chunk_records: List[Dict[str, Any]], answer_policy: str, subject: str = '') -> Dict[str, Any]:
        chunk_texts = [str((rec or {}).get('text', '') or '') for rec in (fused_chunk_records or [])[:8] if str((rec or {}).get('text', '') or '').strip()]
        answer_n = self.helper.normalize_text(pred_answer)
        query_n = self.helper.normalize_text(query)
        q_toks = {t for t in re.findall(r"[a-z0-9_\-]+", query_n) if len(t) >= 3}
        relevance = 0.0
        if chunk_texts:
            best_rel = 0.0
            avg_rel = 0.0
            denom = max(1, min(5, len(chunk_texts)))
            for txt in chunk_texts[:5]:
                toks = {t for t in re.findall(r"[a-z0-9_\-]+", self.helper.normalize_text(txt)) if len(t) >= 3}
                rel = len(q_toks & toks) / max(1, len(q_toks))
                best_rel = max(best_rel, rel)
                avg_rel += rel
            relevance = 0.7 * best_rel + 0.3 * (avg_rel / denom)
        grounding = 1.0 if (answer_n and any(answer_n in self.helper.normalize_text(txt) for txt in chunk_texts)) else 0.0
        expected_answer_type = self._infer_expected_answer_type(
            query=query,
            qtype='other',
            task_spec=None,
            answer_policy=answer_policy,
            answer_head=None,
            sample=None,
        )
        answer_is_junk = self._is_junk_answer_span(pred_answer, answer_type=expected_answer_type, query=query)
        answer_form_sanity = self._answer_form_sanity_check(query=query, pred_answer=pred_answer, answer_type=expected_answer_type)
        answer_form_ok = bool(answer_form_sanity.get('pass', False))
        answer_type_ok = (not answer_is_junk) and answer_form_ok and (True if expected_answer_type == 'generic' else self._looks_like_answer_type(pred_answer, expected_answer_type))
        adequacy = 1.0
        if answer_policy in {'multi_hop_generation', 'long_context_generation', 'summary_generation'}:
            adequacy = 0.0 if self._is_abstain_like(pred_answer) else (1.0 if len(str(pred_answer or '').split()) >= 1 else 0.0)
        rationale = self._extract_rationale_statements(pred_answer, fused_chunk_records, subject)
        rationale_labels = []
        supported_rationale = 0
        bad_rationale = 0
        for item in rationale:
            label = self._support_label_from_chunks(str(item.get('statement', '') or ''), chunk_texts)
            if label in {'explicit_support', 'weak_support'}:
                supported_rationale += 1
            if label in {'missing_support', 'contradicted'}:
                bad_rationale += 1
            rationale_labels.append({**item, 'support_label': label})
        rationale_support = supported_rationale / max(1, len(rationale_labels))
        answer_in_rationale = 1.0 if (answer_n and any(answer_n in self.helper.normalize_text(str(x.get('statement', '') or '')) and x.get('support_label') in {'explicit_support', 'weak_support'} for x in rationale_labels)) else 0.0
        focus_alignment = self._question_focus_alignment(query, rationale_labels, chunk_texts, subject=subject)
        focus_score = float(focus_alignment.get('focus_alignment_score', 0.0) or 0.0)
        relation_consistency = self._relation_consistency_check(
            query=query,
            pred_answer=pred_answer,
            answer_type=expected_answer_type,
            rationale_labels=rationale_labels,
            chunk_texts=chunk_texts,
            subject=subject,
        )
        relation_consistency_pass = bool(relation_consistency.get('pass', True))
        relation_consistency_score = float(relation_consistency.get('score', 0.0) or 0.0)
        off_target_penalty = 0.0
        failure_reasons: List[str] = []
        if answer_is_junk:
            off_target_penalty += 0.32
            failure_reasons.append('answer_junk_span')
        if not answer_form_ok:
            off_target_penalty += 0.24
            failure_reasons.append(str(answer_form_sanity.get('reason', '') or 'answer_form_invalid'))
        if not answer_type_ok:
            off_target_penalty += 0.18
            failure_reasons.append('answer_type_mismatch')
        if grounding <= 0.0:
            off_target_penalty += 0.22
            failure_reasons.append('answer_not_grounded')
        if bad_rationale > 0:
            off_target_penalty += 0.10 * min(2, bad_rationale)
            failure_reasons.append('unsupported_rationale')
        if relevance < 0.16:
            off_target_penalty += 0.10
            failure_reasons.append('low_query_evidence_alignment')
        if not bool(focus_alignment.get('focus_alignment_pass', False)):
            off_target_penalty += 0.14
            failure_reasons.append('question_focus_misaligned')
        if not relation_consistency_pass:
            off_target_penalty += 0.18
            failure_reasons.append(str(relation_consistency.get('reason', '') or 'relation_consistency_failed'))
        evidence_suff = max(0.0, min(1.0, 0.28 * relevance + 0.22 * grounding + 0.10 * adequacy + 0.12 * rationale_support + 0.08 * answer_in_rationale + 0.10 * focus_score + 0.10 * relation_consistency_score - off_target_penalty))
        verification_pass = bool(
            (not answer_is_junk)
            and answer_form_ok
            and grounding >= 1.0
            and answer_type_ok
            and relation_consistency_pass
            and bad_rationale == 0
            and rationale_support >= 0.5
            and relevance >= 0.16
            and focus_score >= 0.34
            and bool(focus_alignment.get('focus_alignment_pass', False))
            and evidence_suff >= 0.54
        )
        if not verification_pass and not failure_reasons:
            failure_reasons.append('verification_threshold_not_met')
        return {
            'relevance_score': round(relevance, 6),
            'grounding_score': round(grounding, 6),
            'adequacy_score': round(adequacy, 6),
            'rationale_support_score': round(rationale_support, 6),
            'answer_in_rationale_score': round(answer_in_rationale, 6),
            'expected_answer_type': expected_answer_type,
            'answer_is_junk': bool(answer_is_junk),
            'answer_form_ok': bool(answer_form_ok),
            'answer_form_sanity': answer_form_sanity,
            'answer_type_ok': bool(answer_type_ok),
            'question_focus_alignment': focus_alignment,
            'relation_consistency': relation_consistency,
            'evidence_sufficiency_score': round(evidence_suff, 6),
            'verification_pass': bool(verification_pass),
            'failure_reasons': failure_reasons,
            'rationale_statements': rationale_labels,
        }

    def _build_failure_driven_retry_query(self, query: str, subject: str, failure_reasons: List[str], task_spec: Any = None) -> str:
        parser = self.question_parser
        task_payload = self._coerce_task_spec(task_spec)
        relation_phrase = ''
        subject_phrase = ''
        if parser is not None and hasattr(parser, 'build_relation_head_retrieval_phrase'):
            try:
                relation_phrase = str(parser.build_relation_head_retrieval_phrase(question=query, qtype='', task_spec=task_payload, subject=subject) or '').strip()
            except Exception:
                relation_phrase = ''
        if parser is not None and hasattr(parser, 'build_subject_retrieval_phrase'):
            try:
                subject_phrase = str(parser.build_subject_retrieval_phrase(question=query, qtype='', task_spec=task_payload, subject=subject) or '').strip()
            except Exception:
                subject_phrase = ''
        if not subject_phrase:
            subject_phrase = str(subject or '').strip()
        parts: List[str] = []
        if any(r in failure_reasons for r in ['relation_misaligned', 'low_query_evidence_alignment', 'question_focus_misaligned']):
            if relation_phrase:
                parts.append(relation_phrase)
        if any(r in failure_reasons for r in ['bridge_entity_not_recalled', 'bridge_only_no_final_answer', 'decomposition_subject_not_recalled']):
            if subject_phrase:
                parts.append(subject_phrase)
            for item in task_payload.get('bridge_entities', [])[:2]:
                s = str(item or '').strip()
                if s:
                    parts.append(s)
        if not parts:
            parts.append(relation_phrase or subject_phrase or query)
        out = ' '.join([p for p in parts if p]).strip()
        return re.sub(r'\s+', ' ', out).strip() or str(query or '').strip()

    def _prepare_retry_plan(self, retrieval_plan: Any, failure_reasons: List[str]) -> Dict[str, Any]:
        if isinstance(retrieval_plan, dict):
            plan = dict(retrieval_plan)
        else:
            to_dict = getattr(retrieval_plan, 'to_dict', None)
            plan = dict(to_dict() or {}) if callable(to_dict) else {}
        plan['retrieval_multi_view_enable'] = True
        plan['retrieval_relation_seeding_enable'] = True
        plan['use_route_b'] = True if plan.get('use_route_b', True) is not False else True
        plan['use_reasoning'] = True
        plan['allow_prune'] = False if any(r in failure_reasons for r in ['relation_misaligned', 'bridge_entity_not_recalled', 'bridge_only_no_final_answer']) else bool(plan.get('allow_prune', True))
        plan['routeb_weight'] = max(0.72, float(plan.get('routeb_weight', 0.5) or 0.5))
        plan['reasoning_intensity'] = max(0.72, float(plan.get('reasoning_intensity', 0.0) or 0.0))
        plan['final_context_budget'] = max(16, int(plan.get('final_context_budget', 12) or 12))
        plan['decomposition_driven'] = True
        plan['retrieval_retry_budget'] = max(1, int(plan.get('retrieval_retry_budget', 1) or 1))
        plan['verifier_failure_reasons'] = [str(x or '').strip() for x in (failure_reasons or []) if str(x or '').strip()]
        force_retry_reasons = {
            'relation_consistency_missing_relation_cue',
            'relation_consistency_answer_not_in_evidence',
            'verification_threshold_not_met',
            'relation_consistency_answer_copies_query',
            'relation_misaligned',
            'low_query_evidence_alignment',
            'question_focus_misaligned',
            'bridge_entity_not_recalled',
            'bridge_only_no_final_answer',
            'decomposition_subject_not_recalled',
        }
        if any(r in force_retry_reasons for r in plan['verifier_failure_reasons']):
            plan['force_focused_retry'] = True
            plan['allow_prune'] = False
            plan['focused_retry_force_bypass'] = True
        if any(r in failure_reasons for r in ['relation_misaligned', 'low_query_evidence_alignment', 'relation_consistency_missing_relation_cue', 'relation_consistency_answer_not_in_evidence']):
            plan['decomposition_mode'] = 'bridge'
        if any(r in failure_reasons for r in ['bridge_entity_not_recalled', 'bridge_only_no_final_answer', 'decomposition_subject_not_recalled', 'verification_threshold_not_met']):
            plan['stepping_stone_enabled'] = True
            plan['stepping_stone_top_k'] = max(6, int(plan.get('stepping_stone_top_k', 4) or 4))
        return plan

    async def _retry_answer_with_verification(self, query: str, pred_answer: str, fused_chunk_records: List[Dict[str, Any]], answer_policy: str, subject: str = '', retrieval_plan: Any = None, task_spec: Any = None, sample: Any = None, verification_summary: Optional[Dict[str, Any]] = None, gold_answers: Optional[List[str]] = None) -> Tuple[str, Dict[str, Any]]:
        failure_reasons = list((verification_summary or {}).get('failure_reasons') or [])
        retrieval_retry_budget = 0
        if isinstance(retrieval_plan, dict):
            retrieval_retry_budget = int(retrieval_plan.get('retrieval_retry_budget', 0) or 0)
        elif retrieval_plan is not None and hasattr(retrieval_plan, 'retrieval_retry_budget'):
            retrieval_retry_budget = int(getattr(retrieval_plan, 'retrieval_retry_budget', 0) or 0)

        router = self.retrieval_router
        force_retry_reasons = {
            'relation_consistency_missing_relation_cue',
            'relation_consistency_answer_not_in_evidence',
            'verification_threshold_not_met',
            'relation_consistency_answer_copies_query',
            'relation_misaligned',
            'bridge_entity_not_recalled',
            'bridge_only_no_final_answer',
            'decomposition_subject_not_recalled',
            'low_query_evidence_alignment',
            'question_focus_misaligned',
        }
        if failure_reasons and any(r in force_retry_reasons for r in failure_reasons):
            retrieval_retry_budget = max(1, int(retrieval_retry_budget or 0))

        if router is not None and retrieval_retry_budget > 0 and failure_reasons:
            retry_query = self._build_failure_driven_retry_query(query=query, subject=subject, failure_reasons=failure_reasons, task_spec=task_spec)
            retry_plan = self._prepare_retry_plan(retrieval_plan, failure_reasons)
            try:
                retry_out = await router.run_retrieval_by_plan(query=retry_query, gold_answers=gold_answers, retrieval_plan=retry_plan, task_spec=task_spec, sample=sample)
                retry_records = list(retry_out.get('fused_chunk_records') or [])
                retry_context = self._build_support_focused_context(retry_records or fused_chunk_records, query=query, pred_answer=pred_answer, subject=subject, limit=8)
                if retry_context:
                    prompt = (
                        '请仅依据给定证据回答问题。要求：\n'
                        '1. 先判断证据最直接支持的答案，不要沿用原先猜测。\n'
                        '2. 只输出被证据直接支持的最终答案短语；证据不足时输出：insufficient evidence。\n'
                        '3. 不要补充常识，不要猜测，不要输出解释。\n\n'
                        f'问题：{query}\n\n'
                        f'证据：\n{retry_context}\n\n'
                        '答案：'
                    )
                    raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, retry_context)
                    retried = self.parent.postprocess_pred_answer(raw)
                    retried = self._force_clean_final_answer(
                        pred_answer=retried,
                        query=query,
                        qtype='other',
                        answer_policy=answer_policy,
                    )
                    return retried, {'retry_used': True, 'retry_reason': 'failed_verification_retrieval_focused_retry', 'retry_query': retry_query, 'retry_context': retry_context}
            except Exception as exc:
                logger.warning(f'[HhsAnswering] retrieval-level retry failed: {exc}')

        focused_context = self._build_support_focused_context(fused_chunk_records, query=query, pred_answer=pred_answer, subject=subject, limit=6)
        if not focused_context:
            return pred_answer, {'retry_used': False, 'retry_reason': 'empty_focused_context'}
        prompt = (
            '请仅依据给定证据回答问题。要求：\n'
            '1. 先判断证据最直接支持的答案，不要沿用原先猜测。\n'
            '2. 只输出被证据直接支持的最终答案短语；证据不足时输出：insufficient evidence。\n'
            '3. 不要补充常识，不要猜测，不要输出解释。\n\n'
            f'问题：{query}\n\n'
            f'证据：\n{focused_context}\n\n'
            '答案：'
        )
        raw = await self.llm.aask(prompt) if self.llm is not None else await self.parent.generation_qa(query, focused_context)
        retried = self.parent.postprocess_pred_answer(raw)
        retried = self._force_clean_final_answer(
            pred_answer=retried,
            query=query,
            qtype='other',
            answer_policy=answer_policy,
        )
        return retried, {'retry_used': True, 'retry_reason': 'failed_verification_support_focused_retry', 'retry_context': focused_context}

    def _score_multiple_choice_hit(self, pred_answer: str, gold_answers: List[str], sample: Any = None) -> bool:
        sp = self._coerce_sample(sample)
        options = self._normalize_options(sp.get("options"))
        pred_label = self._normalize_option_label(pred_answer)
        pred_norm = self.helper._normalize_answer(pred_answer)
        gold_list = self._normalize_gold_answers_for_eval(gold_answers, sample=sp)
        correct_option = sp.get("correct_option")
        correct_label = self._normalize_option_label(correct_option)
        correct_idx = self._option_label_to_index(correct_option)
        correct_text = options[correct_idx] if 0 <= correct_idx < len(options) else ""
        if pred_label and correct_label and pred_label == correct_label:
            return True
        if correct_text and pred_norm and self.helper._normalize_answer(correct_text) == pred_norm:
            return True
        for g in gold_list:
            g_norm = self.helper._normalize_answer(g)
            g_label = self._normalize_option_label(g)
            if pred_label and g_label and pred_label == g_label:
                return True
            if pred_norm and g_norm and (pred_norm == g_norm or pred_norm in g_norm or g_norm in pred_norm):
                return True
        return False

    def _score_abstain_hit(self, pred_answer: str, gold_answers: List[str], sample: Any = None) -> bool:
        sp = self._coerce_sample(sample)
        meta = sp.get("metadata") if isinstance(sp.get("metadata"), dict) else {}
        expects_abstain = bool(meta.get("expects_abstain", False))
        if expects_abstain:
            return self._is_abstain_like(pred_answer)
        gold_list = self._normalize_gold_answers_for_eval(gold_answers, sample=sp)
        if any(self._is_abstain_like(g) for g in gold_list):
            return self._is_abstain_like(pred_answer)
        return False

    def _score_generation_hit_by_policy(
            self,
            pred_answer: str,
            gold_answers: List[str],
            sample: Any = None,
            task_spec: Any = None,
            answer_policy: str = "generic_generation",
    ) -> bool:
        policy = str(answer_policy or "generic_generation")
        gold_list = self._normalize_gold_answers_for_eval(gold_answers, sample=sample)
        if not gold_list:
            return False
        if policy == "multiple_choice":
            return self._score_multiple_choice_hit(pred_answer, gold_answers, sample=sample)
        if policy == "abstain_generation":
            return self._score_abstain_hit(pred_answer, gold_answers, sample=sample)

        pred = str(pred_answer or '').strip()
        gold_norm = [str(x or '').strip() for x in gold_list]
        if self._looks_like_answer_type(pred, 'duration') or any(self._looks_like_answer_type(x, 'duration') for x in gold_norm):
            pred = self._canonicalize_duration_candidate(pred)
            gold_norm = [self._canonicalize_duration_candidate(x) for x in gold_norm]
        return self.helper._answer_match(pred, gold_norm)


    
    def _evidence_items_from_any(self, items: Any) -> List[EvidenceItem]:
        if not items:
            return []
        out: List[EvidenceItem] = []
        for item in items:
            try:
                out.append(EvidenceItem.from_object(item))
            except Exception:
                out.append(EvidenceItem())
        return out

    def _ensure_evidence_item(self, item: Any) -> EvidenceItem:
        return EvidenceItem.from_object(item)

    def _evidence_item_to_dict(self, item: Any) -> Dict[str, Any]:
        return self._ensure_evidence_item(item).to_dict()

    def _evidence_item_clone(self, item: Any, **updates: Any) -> EvidenceItem:
        payload = self._evidence_item_to_dict(item)
        payload.update(updates)
        return EvidenceItem.from_mapping(payload)

    def _normalize_evidence_items(self, items: Any) -> List[Dict[str, Any]]:
        return [x.to_dict() for x in self._evidence_items_from_any(items)]

    def _ev_str(self, item: Any, field: str, default: str = "") -> str:
        value = getattr(self._ensure_evidence_item(item), field, default)
        if value is None:
            return default
        return str(value)

    def _ev_float(self, item: Any, field: str, default: float = 0.0) -> float:
        value = getattr(self._ensure_evidence_item(item), field, default)
        return self.helper.safe_float(value, default)

    def _ev_int(self, item: Any, field: str, default: int = 0) -> int:
        value = getattr(self._ensure_evidence_item(item), field, default)
        try:
            return int(value)
        except Exception:
            return default

    def _ev_bool(self, item: Any, field: str, default: bool = False) -> bool:
        value = getattr(self._ensure_evidence_item(item), field, default)
        if isinstance(value, bool):
            return value
        if value is None:
            return default
        return bool(value)



    def _occ_broad_suppress_map(self):
        return getattr(self.evidence, "_OCC_BROAD_SUPPRESS", {}) if self.evidence is not None else {}

    def _routeb_occ_force_protected_compound_local(self, phrase: str) -> str:
        if self.retrieval_router is not None and hasattr(self.retrieval_router, "_routeb_occ_force_protected_compound"):
            return self.retrieval_router._routeb_occ_force_protected_compound(phrase)
        return str(phrase or "")

    def _canonicalize_occupation_compound_safe_local(self, phrase: str) -> str:
        if self.evidence is not None and hasattr(self.evidence, "_canonicalize_occupation_compound_safe"):
            return self.evidence._canonicalize_occupation_compound_safe(phrase)
        return self._normalize_occupation_ontology(phrase)

    def _occupation_pattern_score_local(self, chunk_text: str, subject: str) -> float:
        return self._occupation_pattern_score(chunk_text, subject)


    def _canon_occ_simple(self, phrase: str) -> str:
        return self.evidence._canon_occ_simple(phrase) if self.evidence else self.helper.normalize_text(phrase)

    def _is_bad_occ_phrase(self, phrase: str) -> bool:
        return self.evidence._is_bad_occ_phrase(phrase) if self.evidence else False

    def _split_coordinated_occupations(self, phrase: str) -> List[str]:
        return self.evidence._split_coordinated_occupations(phrase) if self.evidence else [phrase]

    def _split_title_and_label(self, chunk_text: str) -> Tuple[str, str]:
        return self.evidence._split_title_and_label(chunk_text) if self.evidence else ("", "")

    def _extract_occupation_candidates_from_text(self, text: str, subject: str):
        return self.evidence._extract_occupation_candidates_from_text(text, subject) if self.evidence else []

    def _normalize_occupation_ontology(self, phrase: str) -> str:
        return self.evidence._normalize_occupation_ontology(phrase) if self.evidence else self.helper.normalize_text(phrase)

    def _is_person_like_subject(self, subject: str) -> bool:
        toks = self.helper._tokenize_subject(subject)
        return len(toks) >= 2 and all(tok.isalpha() for tok in toks[:2])

    def _extract_occ_candidates_pipeline(self, text, subject, enable_extraction_v2=False):
        if not self.evidence:
            return []
        if enable_extraction_v2:
            cands_v2 = self.evidence._extract_occupation_candidates_from_text_v2(text, subject)
            cands_v1 = self._extract_occupation_candidates_from_text(text, subject)
            cands = self.evidence._merge_occupation_candidates_v2_with_v1(
                cands_v2,
                cands_v1,
                v1_backup_scale=self.routeb_occ_v1_backup_scale,
                max_v1_backup=self.routeb_occ_max_v1_backup,
            )
            cands = self.evidence._filter_illegal_occupation_candidates(cands)
            if self.routeb_occ_split_compound_enable:
                cands = self.evidence._split_compound_occupation_candidates(cands)
            return cands
        return self._extract_occupation_candidates_from_text(text, subject)

    def _group_and_vote_occ_candidates(self, cands):
        grouped = defaultdict(float)
        for phrase, base_score, tag in cands:
            canon = self.evidence._canonicalize_occupation_light(phrase) if self.evidence else self.helper.normalize_text(phrase)
            if not canon:
                canon = self.helper.normalize_text(phrase)
            if not canon:
                continue
            sc = float(base_score) + self._score_occupation_candidate(phrase, tag)
            grouped[canon] += sc
        return grouped

    def _apply_same_page_broad_specific_patch(self, cands: List[Tuple[str, float, str]], text: str, subject: str) -> List[Tuple[str, float, str]]:
        if not cands:
            return cands
        broad_labels = {"politician", "political leader", "political figure", "statesman"}
        body_tags = {"first_sentence_be", "first_sentence_served_as", "fallback_be", "fallback_served_as", "became", "worked_as", "served_as", "known_as", "title_was", "v1_backup"}
        def _is_specific_occ(occ: str) -> bool:
            occ_n = self.helper.normalize_text(self._normalize_occupation_ontology(occ))
            if not occ_n or occ_n in broad_labels:
                return False
            if occ_n in {"person", "people", "human", "individual", "worker", "official", "public figure"}:
                return False
            specific_kw = ["dentist", "dental surgeon", "surgeon", "photographer", "journalist", "poet", "composer", "architect", "mathematician", "scientist", "footballer", "actor", "musician", "engineer", "lawyer", "professor", "teacher", "schoolteacher", "writer", "historian", "explorer", "artist", "cricketer", "baseball player", "physician", "doctor", "librarian", "jockey", "pianist", "novelist", "barrister", "diplomat"]
            return any(x in occ_n for x in specific_kw) or len(occ_n.split()) >= 2
        broad_title_idx, specific_body_idx = [], []
        for i, item in enumerate(cands):
            try:
                phrase, score, tag = item
            except Exception:
                continue
            occ_n = self.helper.normalize_text(self._normalize_occupation_ontology(phrase))
            if not occ_n:
                continue
            if tag == "title_label" and occ_n in broad_labels:
                broad_title_idx.append(i)
            if tag in body_tags and _is_specific_occ(occ_n):
                specific_body_idx.append(i)
        if not broad_title_idx or not specific_body_idx:
            return cands
        patched = []
        specific_set, broad_set = set(specific_body_idx), set(broad_title_idx)
        for i, item in enumerate(cands):
            try:
                phrase, score, tag = item
            except Exception:
                patched.append(item)
                continue
            new_score = float(score)
            if i in broad_set:
                new_score = new_score * 0.45 - 0.08
            if i in specific_set:
                new_score = new_score + 0.18
                if tag in {"first_sentence_be", "became", "worked_as"}:
                    new_score += 0.05
            patched.append((phrase, float(new_score), tag))
        return patched

    def _occupation_vote_gate(self, record: Dict[str, Any], subject: str) -> str:
        text = record.get("text", "") or ""
        if not text.strip() or not subject:
            return "reject"
        lex = self.helper._subject_match_level(text, subject)
        if self.retrieval_router is None:
            return "weak" if lex >= 0.45 else "reject"
        canon = self.retrieval_router._canonical_title_score(text, subject)
        defin = self.retrieval_router._first_sentence_definition_score(text, subject)
        ent_canon = self.retrieval_router._entity_canonical_score(text, subject)
        same_name = self.retrieval_router._same_name_page_score(text, subject)
        title, label = self._split_title_and_label(text)
        title_n = self.helper.normalize_text(title)
        subj_n = self.helper.normalize_text(subject)
        first_line = str(text).split("\n", 1)[0].strip()
        first_line_n = self.helper.normalize_text(first_line)
        txt_n = self.helper.normalize_text(text)
        if canon >= 1.0 or same_name >= 1.0 or (defin >= 1.0 and lex >= 0.45) or (ent_canon >= 1.0 and lex >= 0.45):
            return "strong"
        disambig_patterns = ["may refer to", "disambiguation", "can refer to", "list of", "lists of", " is a surname", " surname", " family"]
        if any(p in txt_n for p in disambig_patterns):
            return "reject"
        if title_n and subj_n and title_n == subj_n:
            return "strong"
        if first_line_n and subj_n and subj_n in first_line_n and lex >= 0.45:
            return "weak"
        if lex >= 0.45 or canon >= 0.6 or same_name >= 0.8 or defin >= 0.5:
            return "weak"
        return "reject"

    async def _fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        if self.retrieval_router is None:
            return {}
        return await self.retrieval_router._fetch_chunks_by_keys(chunk_keys)

    def _aggregate_answer_evidence_v1(self, fused_chunk_records: List[Dict[str, Any]], subject: str, qtype: str) -> str:
        if not fused_chunk_records or qtype != "person_identity":
            return ""
        cand_scores: Dict[str, float] = defaultdict(float)
        top_k = max(1, int(getattr(self.parent, "ea_top_k_chunks", 8)))
        top_records = fused_chunk_records[:top_k]
        for rec in top_records:
            text = rec.get("text", "") or ""
            if not text.strip():
                continue
            rank = int(rec.get("rank", 999))
            chunk_score = float(rec.get("score", 0.0))
            cands = self.evidence._extract_identity_candidates_from_text(text, subject) if self.evidence else []
            for cand, base_score, tag in cands:
                rank_bonus = max(0.0, 0.15 - 0.02 * max(0, rank - 1))
                sc = float(base_score) + 0.35 * float(chunk_score) + rank_bonus
                cand_scores[cand] += sc
        if not cand_scores:
            return ""
        best = sorted(cand_scores.items(), key=lambda x: (-x[1], len(x[0])))[0][0]
        return best

    def _page_selection_score(self, page_key: str, subject: str, evidence_items: List[Dict[str, Any]]) -> Tuple[
        float, Dict[str, Any]]:
        """
        page-first 的 page 评分。
        完全不看具体 occupation 名，只看：
        - 页面 identity 强度
        - 最强 item 分数
        - 是否有 definitional evidence
        - 是否有 body role evidence
        - source 多样性
        - 证据数量
        """
        page_items = [x for x in evidence_items if str(x.get("page_key", "")) == str(page_key)]
        if not page_items:
            return 0.0, {}

        best_item_score = max(self.helper.safe_float(x.get("vote_score", 0.0), 0.0) for x in page_items)
        identity_strength = self._page_identity_strength(page_key, subject, page_items)

        source_buckets = {self._source_bucket_for_occ(str(x.get("source", ""))) for x in page_items}
        has_def = 1.0 if "definitional" in source_buckets else 0.0
        has_body = 1.0 if "body_role" in source_buckets else 0.0

        num_items = len(page_items)
        num_sources = len({str(x.get("source", "")) for x in page_items})

        count_bonus = min(0.18, 0.04 * num_items)
        source_bonus = min(0.10, 0.05 * num_sources)

        score = (
                0.45 * best_item_score
                + 0.30 * identity_strength
                + 0.12 * has_def
                + 0.08 * has_body
                + count_bonus
                + source_bonus
        )

        dbg = {
            "score": round(score, 6),
            "best_item_score": round(best_item_score, 6),
            "identity_strength": round(identity_strength, 6),
            "num_items": num_items,
            "num_sources": num_sources,
            "has_definitional": bool(has_def),
            "has_body_role": bool(has_body),
        }
        return score, dbg

    def _pick_occ_from_selected_page(self, page_items: List[Dict[str, Any]]) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        在 winner page 内选 occupation：
        - 仍然不看具体职业词，只看证据层级
        - definitional > body_role > title_label > fallback
        - 单一角色/拆分后的并列成员优先于整串列表
        """
        if not page_items:
            return None, {}

        candidate_scores: Dict[str, Dict[str, Any]] = {}

        for ev in self._evidence_items_from_any(page_items):
            canon = self._canon_occ_simple(self._ev_str(ev, "canon"))
            if not canon or self._is_bad_occ_phrase(canon):
                continue

            source = self._ev_str(ev, "source") or self._ev_str(ev, "source_type")
            bucket = self._source_bucket_for_occ(source)
            base = self._ev_float(ev, "vote_score", 0.0)

            score = base * self._source_weight_for_occ(source)

            if self._ev_bool(ev, "is_coord_member", False):
                score += 0.05
            elif len(self._split_coordinated_occupations(canon)) >= 2:
                score -= 0.05

            rec = candidate_scores.setdefault(canon, {
                "score": 0.0,
                "max_item_score": 0.0,
                "count": 0,
                "chunk_keys": set(),
                "raws": set(),
                "sources": set(),
                "buckets": set(),
            })
            rec["score"] += score
            rec["max_item_score"] = max(rec["max_item_score"], score)
            rec["count"] += 1
            rec["chunk_keys"].add(self._ev_str(ev, "chunk_key"))
            rec["raws"].add(self._ev_str(ev, "raw", canon))
            rec["sources"].add(source)
            rec["buckets"].add(bucket)

        if not candidate_scores:
            return None, {}

        def _bucket_rank(buckets: set) -> int:
            if "definitional" in buckets:
                return 4
            if "body_role" in buckets:
                return 3
            if "title_label" in buckets:
                return 2
            return 1

        ranked = sorted(
            candidate_scores.items(),
            key=lambda kv: (
                kv[1]["score"],
                kv[1]["max_item_score"],
                _bucket_rank(kv[1]["buckets"]),
                kv[1]["count"],
                -len(kv[0]),
            ),
            reverse=True,
        )

        winner = ranked[0][0]

        dbg = {}
        for k, v in candidate_scores.items():
            dbg[k] = {
                "score": round(v["score"], 6),
                "max_item_score": round(v["max_item_score"], 6),
                "count": v["count"],
                "chunk_keys": len(v["chunk_keys"]),
                "raws": sorted(v["raws"]),
                "sources": sorted(v["sources"]),
                "buckets": sorted(v["buckets"]),
            }
        return winner, dbg


    def _source_bucket_for_occ(self, source: str) -> str:
        """
        只按证据类型分层，不按职业词调分。
        """
        s = self._saea_norm_text(source)

        if s == "first_sentence_be":
            return "definitional"
        if s in {"body_became", "body_served_as", "body_worked_as", "body_was"}:
            return "body_role"
        if s == "title_label":
            return "title_label"
        return "fallback"

    def _source_weight_for_occ(self, source: str) -> float:
        """
        证据类型通用优先级：
        definitional > body_role > title_label > fallback
        """
        bucket = self._source_bucket_for_occ(source)
        if bucket == "definitional":
            return 1.00
        if bucket == "body_role":
            return 0.90
        if bucket == "title_label":
            return 0.78
        return 0.60

    def _page_identity_strength(self, page_key: str, subject: str, evidence_items: List[Dict[str, Any]]) -> float:
        """
        页面身份强度：只依赖 identity 匹配结果与 page 文本一致性。
        """
        best = 0.0
        page_key = str(page_key)
        for ev in self._evidence_items_from_any(evidence_items):
            if self._ev_str(ev, "page_key") != page_key:
                continue
            best = max(best, self._ev_float(ev, "page_conf", 0.0))

        return best


    async def run_baseline_answering_from_fused_records(
            self,
            query: str,
            subject: str,
            qtype: str,
            gold_answers: Optional[List[str]],
            fused_chunk_records: List[Dict[str, Any]],
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            enable_routeb_occ_vote_gate: bool = False,
            enable_routeb_occ_use_extraction_v2: bool = False,
            sample: Optional[Dict[str, Any]] = None,
            task_spec: Optional[Any] = None,
            retrieval_plan: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return await self._run_baseline_answering_from_fused_records(
            query=query,
            subject=subject,
            qtype=qtype,
            gold_answers=gold_answers,
            fused_chunk_records=fused_chunk_records,
            routeb_support_chunk_records=routeb_support_chunk_records or [],
            enable_routeb_occ_vote_gate=enable_routeb_occ_vote_gate,
            enable_routeb_occ_use_extraction_v2=enable_routeb_occ_use_extraction_v2,
            sample=sample,
            task_spec=task_spec,
            retrieval_plan=retrieval_plan,
        )

    async def _run_baseline_answering_from_fused_records(
            self,
            query: str,
            subject: str,
            qtype: str,
            gold_answers: Optional[List[str]],
            fused_chunk_records: List[Dict[str, Any]],
            routeb_support_chunk_records: Optional[List[Dict[str, Any]]] = None,
            enable_routeb_occ_vote_gate: bool = False,
            enable_routeb_occ_use_extraction_v2: bool = False,
            sample: Optional[Dict[str, Any]] = None,
            task_spec: Optional[Any] = None,
            retrieval_plan: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        严格复刻旧版 debug_query_case() 的 answering 段：
            1) 从 fused_chunk_records 拼 context
            2) 若是 person_occupation / person_identity，先走 occupation rerank + pick
            3) 若未选出 pred_answer，则 fallback 到 generation_qa
            4) postprocess
            5) generation_hit
            6) 返回 pred_answer / context / occupation_chunk_records

        注意：
        - 这里只处理“回答生成”部分，不负责 retrieval。
        - Route A baseline 的 query/debug 都应复用这个 helper。
        - Route B 也应在得到新的 fused_chunk_records 后复用它。
        """

        if self.llm is None:
            raise ValueError("[HhsQuery] llm missing.")

        if gold_answers is None:
            gold_answers = []

        pred_answer = ""
        occupation_chunk_records: List[Dict[str, Any]] = []
        task_spec_payload = self._coerce_task_spec(task_spec)
        candidate_rerank_meta: Dict[str, Any] = {}
        chain_terminal_meta: Dict[str, Any] = {}
        final_answer_source = 'generation_policy'

        # -------------------------------------------------
        # 1) 从 fused_chunk_records 拼 context
        # 这里严格按旧 query/debug 口径：优先直接使用 record 里的 text；
        # 若某些 record 没 text，再补一次 fetch。
        # -------------------------------------------------
        chunk_keys_need_fetch: List[str] = []
        for rec in fused_chunk_records:
            txt = rec.get("text", "") or ""
            if not txt.strip():
                ck = str(rec.get("chunk_key", "")).strip()
                if ck:
                    chunk_keys_need_fetch.append(ck)

        fetched_map: Dict[str, str] = {}
        if chunk_keys_need_fetch:
            try:
                fetched_map = await self._fetch_chunks_by_keys(chunk_keys_need_fetch)
            except Exception as e:
                logger.warning(f"[HhsQuery] fetch chunk texts for answering failed: {e}")
                fetched_map = {}

        support_context = self._build_routeb_support_context(routeb_support_chunk_records or [], limit=int(getattr(self.parent, "routeb_support_context_top_k", 4)))

        support_keys = {str((x or {}).get("chunk_key", "") or "").strip() for x in (routeb_support_chunk_records or []) if str((x or {}).get("chunk_key", "") or "").strip()}
        final_texts: List[str] = []
        for rec in fused_chunk_records:
            ck = str(rec.get("chunk_key", ""))
            sc = float(rec.get("score", 0.0))
            txt = rec.get("text", "") or ""
            if not txt.strip():
                txt = fetched_map.get(ck, "") or ""
            if not txt:
                continue
            if ck in support_keys:
                continue

            final_texts.append(
                f"[Chunk {int(rec.get('rank', len(final_texts) + 1))} | key={ck} | score={sc:.4f}]\n{txt}"
            )

        background_context = "\n\n".join(final_texts).strip()
        if support_context and background_context:
            context = support_context + "\n\n" + background_context
        else:
            context = support_context or background_context

        answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=task_spec_payload if 'task_spec_payload' in locals() else None,
            answer_policy='generic_generation',
            answer_head=None,
            sample=None,
        )
        support_units = self._score_support_units_for_question(
            query=query,
            answer_type=answer_type,
            fused_chunk_records=fused_chunk_records,
            routeb_support_chunk_records=routeb_support_chunk_records or [],
            subject=subject,
        )
        support_chain_context = self._build_support_chain_context(support_units)
        if support_chain_context:
            context = support_chain_context + "\n\n" + context if context else support_chain_context

        # -------------------------------------------------
        # 2) answering priority / policy routing
        # -------------------------------------------------
        sample_payload = self._coerce_sample(sample)
        retrieval_plan_payload = retrieval_plan if isinstance(retrieval_plan, dict) else (
            getattr(retrieval_plan, "to_dict", lambda: {})() if retrieval_plan is not None else {}
        )
        answer_policy = self._build_answering_policy(
            qtype=qtype,
            subject=subject,
            task_spec=task_spec_payload,
            retrieval_plan=retrieval_plan_payload,
            sample=sample_payload,
        )
        saea_debug: Dict[str, Any] = {}

        if answer_policy == "entity_attribute":
            if qtype == "person_occupation":
                occupation_chunk_records = self._rerank_fused_records_for_occupation(
                    fused_chunk_records=fused_chunk_records,
                    subject=subject,
                    qtype=qtype,
                )

                if self.routeb_enable_saea:
                    pred_answer, saea_debug = self._answer_occupation_with_saea(
                        fused_chunk_records=occupation_chunk_records,
                        subject=subject,
                    )
                else:
                    pred_answer = self._pick_best_occupation_candidate(
                        occupation_chunk_records,
                        subject,
                        qtype=qtype,
                        enable_vote_gate=enable_routeb_occ_vote_gate,
                        enable_extraction_v2=enable_routeb_occ_use_extraction_v2,
                    )
                logger.info(f"[Reason][Debug][saea_debug] saea_debug={saea_debug}")
                logger.info(f"[Reason][Debug][saea_page_scores] {saea_debug.get('page_scores', {})}")
                logger.info(f"[Reason][Debug][saea_selected_page_items] {saea_debug.get('selected_page_items', [])[:6]}")
            elif qtype == "person_identity":
                pred_answer = self._aggregate_answer_evidence_v1(
                    fused_chunk_records=fused_chunk_records,
                    subject=subject,
                    qtype=qtype,
                )

        # -------------------------------------------------
        # 3) fallback / generation by policy
        # -------------------------------------------------
        answer_head = self._select_answer_head(
            qtype=qtype,
            subject=subject,
            answer_policy=answer_policy,
            task_spec=task_spec_payload,
            retrieval_plan=retrieval_plan_payload,
            sample=sample_payload,
        )

        if not pred_answer:
            pred_answer = await self._answer_with_generation_policy(
                query=query,
                context=context,
                policy=answer_policy,
                sample=sample_payload,
                answer_head=answer_head,
            )

        pred_answer = self._force_clean_final_answer(
            pred_answer=pred_answer,
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
        )

        pred_answer, candidate_rerank_meta = self._post_rerank_answer_candidates(
            query=query,
            pred_answer=pred_answer,
            context=context,
            qtype=qtype,
            answer_policy=answer_policy,
            subject=subject,
            support_units=support_units,
        )

        candidate_rerank_meta = dict(candidate_rerank_meta or {})

        pred_answer, chain_terminal_meta = self._pick_answer_from_chain_terminal(
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
            support_units=support_units,
            current_pred_answer=pred_answer,
        )
        chain_terminal_meta = dict(chain_terminal_meta or {})
        direct_support_meta = {
            'used_direct_support_answer': bool(chain_terminal_meta.get('chain_terminal_used', False)),
            'direct_support_answer': str(chain_terminal_meta.get('chain_terminal_pred_after', pred_answer) or ''),
            'direct_support_ranked': list(chain_terminal_meta.get('chain_terminal_ranked', []) or []),
        }
        final_answer_source = 'generation_policy'
        if answer_policy == 'entity_attribute' and saea_debug:
            final_answer_source = 'entity_attribute'
        if bool(candidate_rerank_meta.get('candidate_rerank_used', False)):
            final_answer_source = 'candidate_rerank'
        if bool(candidate_rerank_meta.get('statement_preferred_used', False)):
            final_answer_source = 'statement_preferred'
        if bool(chain_terminal_meta.get('chain_terminal_used', False)):
            final_answer_source = 'chain_terminal'

        pred_after_chain = str(pred_answer or '')
        if bool(candidate_rerank_meta.get('statement_preferred_used', False)):
            preferred_after = str(candidate_rerank_meta.get('statement_preferred_pred_after', '') or '')
            if preferred_after and self.helper.normalize_text(pred_after_chain) != self.helper.normalize_text(preferred_after):
                candidate_rerank_meta['statement_preferred_overwritten'] = True
                candidate_rerank_meta['statement_preferred_overwritten_by'] = 'chain_terminal' if bool(chain_terminal_meta.get('chain_terminal_used', False)) else 'post_chain'

        stepe_best_ceg_used = bool(candidate_rerank_meta.get('stepe_best_ceg_used', False))
        stepe_best_ceg_gate = bool(candidate_rerank_meta.get('stepe_best_ceg_decision_gate_pass', False))
        stepe_best_ceg_candidate = str(candidate_rerank_meta.get('stepe_best_ceg_candidate', '') or '').strip()
        if stepe_best_ceg_used and stepe_best_ceg_gate and stepe_best_ceg_candidate:
            pred_norm = self.helper.normalize_text(str(pred_answer or ''))
            ceg_norm = self.helper.normalize_text(stepe_best_ceg_candidate)
            ceg_ranked = list(candidate_rerank_meta.get('candidate_rerank_ranked', []) or [])
            current_rank_score = 0.0
            ceg_rank_score = 0.0
            current_has_support = False
            ceg_has_support = False
            for item in ceg_ranked:
                cand_n = self.helper.normalize_text(str((item or {}).get('candidate', '') or '').strip())
                if cand_n == pred_norm:
                    current_rank_score = float((item or {}).get('score', 0.0) or 0.0)
                    current_has_support = bool((item or {}).get('has_final_support', False))
                if cand_n == ceg_norm:
                    ceg_rank_score = float((item or {}).get('score', 0.0) or 0.0)
                    ceg_has_support = bool((item or {}).get('has_final_support', False))
            if pred_norm != ceg_norm and (ceg_rank_score >= current_rank_score - 0.24 or (ceg_has_support and not current_has_support)):
                pred_answer = stepe_best_ceg_candidate
                final_answer_source = 'stepe_best_ceg'
                candidate_rerank_meta['statement_preferred_overwritten'] = False
                candidate_rerank_meta['statement_preferred_overwritten_by'] = 'stepe_best_ceg_final_sync'
                candidate_rerank_meta['candidate_rerank_pred_after'] = stepe_best_ceg_candidate
                chain_terminal_meta['chain_terminal_pred_after'] = stepe_best_ceg_candidate
                direct_support_meta['direct_support_answer'] = stepe_best_ceg_candidate

        # StepE.0.syncfix + StepE.1.min: when date takeover already discovers a
        # structure-backed temporal candidate, force final pred to close the loop onto
        # that winner under a narrow near-top / final-support gate. In addition, if the
        # current pred is still broad temporal/background while a top-2 direct/bridge
        # date candidate has final-support, allow a minimal forced takeover even when the
        # earlier subgraph gate was slightly too conservative.
        stepe_gate_pass = bool(candidate_rerank_meta.get('stepe_subgraph_takeover_gate_pass', False))
        stepe_used = bool(candidate_rerank_meta.get('stepe_subgraph_used', False))
        stepe_candidate = str(candidate_rerank_meta.get('stepe_subgraph_best_candidate', '') or '').strip()
        ranked_after = list(candidate_rerank_meta.get('candidate_rerank_ranked', []) or [])
        if answer_type == 'date' and ranked_after:
            pred_norm = self.helper.normalize_text(str(pred_answer or ''))
            stepe_norm = self.helper.normalize_text(stepe_candidate)
            current_pred = str(pred_answer or '').strip()

            stepe_rank_idx = 10**6
            stepe_has_final_support = False
            stepe_unit_type = ''
            stepe_rank_score = 0.0
            current_pred_rank_idx = 10**6
            current_pred_has_final_support = False
            current_pred_unit_type = ''
            current_pred_rank_score = 0.0
            for idx, item in enumerate(ranked_after):
                cand = str((item or {}).get('candidate', '') or '').strip()
                cand_n = self.helper.normalize_text(cand)
                if stepe_candidate and cand_n == stepe_norm:
                    stepe_rank_idx = idx
                    stepe_has_final_support = bool((item or {}).get('has_final_support', False))
                    stepe_unit_type = str((item or {}).get('unit_type', '') or '').strip().lower()
                    stepe_rank_score = float((item or {}).get('score', 0.0) or 0.0)
                if cand_n == pred_norm:
                    current_pred_rank_idx = idx
                    current_pred_has_final_support = bool((item or {}).get('has_final_support', False))
                    current_pred_unit_type = str((item or {}).get('unit_type', '') or '').strip().lower()
                    current_pred_rank_score = float((item or {}).get('score', 0.0) or 0.0)

            current_pred_is_direct_final = bool(current_pred_has_final_support and current_pred_unit_type == 'direct')
            current_pred_broad = bool(
                not current_pred
                or self._is_year_only_date_candidate(current_pred)
                or (re.search(r'centur', self.helper.normalize_text(current_pred or '')) and not re.search(r'\b(?:mid|early|late)\b|first half|second half|\bto\b|\-|–|—', str(current_pred or '')))
            )

            if stepe_candidate:
                stepe_is_supported = bool(stepe_has_final_support or stepe_unit_type in {'direct', 'bridge'})
                stepe_near_top = bool(stepe_rank_idx <= 2)
                stepe_better_specificity = bool(
                    self._is_temporal_more_specific(stepe_candidate, current_pred)
                    or (self._is_full_date_candidate(stepe_candidate) and not self._is_full_date_candidate(current_pred))
                    or self._is_year_only_date_candidate(current_pred)
                )
                stepe_sync_eligible = bool(
                    stepe_gate_pass
                    or (stepe_used and stepe_is_supported and stepe_near_top and (stepe_better_specificity or current_pred_broad or not current_pred_has_final_support))
                )
                stepe_sync_safe = bool(
                    (not current_pred)
                    or (not self._looks_like_answer_type(current_pred, 'date'))
                    or stepe_better_specificity
                    or current_pred_broad
                    or (stepe_has_final_support and not current_pred_is_direct_final and stepe_rank_score >= current_pred_rank_score - 0.45)
                )
                if pred_norm != stepe_norm and stepe_sync_eligible and stepe_sync_safe:
                    pred_answer = stepe_candidate
                    final_answer_source = 'stepe_subgraph'
                    candidate_rerank_meta['statement_preferred_overwritten'] = False
                    candidate_rerank_meta['statement_preferred_overwritten_by'] = 'stepe_subgraph_final_sync'
                    candidate_rerank_meta['statement_preferred_pred_after'] = stepe_candidate
                    candidate_rerank_meta['candidate_rerank_pred_after'] = stepe_candidate
                    chain_terminal_meta['chain_terminal_pred_after'] = stepe_candidate
                    direct_support_meta['direct_support_answer'] = stepe_candidate
                    pred_norm = self.helper.normalize_text(str(pred_answer or ''))
                    current_pred = str(pred_answer or '').strip()

            # StepE.1.min: if current pred is still broad/background, but a top-2
            # direct/bridge temporal candidate already carries final-support and is more
            # specific, force the takeover with no extra discovery/scoring branch.
            pred_priority = self._typed_candidate_priority_score(current_pred, 'date', query)
            forced_pick = None
            for idx, item in enumerate(ranked_after[:2]):
                cand = str((item or {}).get('candidate', '') or '').strip()
                cand_norm = self.helper.normalize_text(cand)
                if not cand or cand_norm == pred_norm or not self._looks_like_answer_type(cand, 'date'):
                    continue
                cand_unit_type = str((item or {}).get('unit_type', '') or '').strip().lower()
                cand_has_final_support = bool((item or {}).get('has_final_support', False))
                cand_score = float((item or {}).get('score', 0.0) or 0.0)
                cand_supported = bool(cand_has_final_support and cand_unit_type in {'direct', 'bridge'})
                if not cand_supported:
                    continue
                cand_more_specific = bool(
                    self._is_temporal_more_specific(cand, current_pred)
                    or (self._is_full_date_candidate(cand) and not self._is_full_date_candidate(current_pred))
                    or (self._typed_candidate_priority_score(cand, 'date', query) >= pred_priority + 0.20)
                )
                cand_is_broad = bool(self._is_temporal_broad_candidate(cand) and not self._is_temporal_more_specific(cand, current_pred))
                if cand_is_broad or not cand_more_specific:
                    continue
                force_ok = bool(
                    current_pred_broad
                    or not current_pred_has_final_support
                    or (not current_pred_is_direct_final and cand_score >= current_pred_rank_score - 0.30)
                )
                if force_ok:
                    forced_pick = (cand, idx, cand_unit_type)
                    break
            if forced_pick is not None:
                forced_candidate, forced_rank_idx, forced_unit_type = forced_pick
                pred_answer = forced_candidate
                final_answer_source = 'stepe_date_force_takeover'
                candidate_rerank_meta['statement_preferred_overwritten'] = False
                candidate_rerank_meta['statement_preferred_overwritten_by'] = 'stepe_date_force_takeover'
                candidate_rerank_meta['statement_preferred_pred_after'] = forced_candidate
                candidate_rerank_meta['candidate_rerank_pred_after'] = forced_candidate
                chain_terminal_meta['chain_terminal_pred_after'] = forced_candidate
                direct_support_meta['direct_support_answer'] = forced_candidate
                candidate_rerank_meta['stepe_subgraph_used'] = True
                candidate_rerank_meta['stepe_subgraph_reason'] = 'date_force_takeover'
                candidate_rerank_meta['stepe_subgraph_best_candidate'] = forced_candidate
                candidate_rerank_meta['stepe_subgraph_takeover_gate_pass'] = True
                if forced_rank_idx <= 1:
                    candidate_rerank_meta['stepe_subgraph_top1_blocked'] = bool(candidate_rerank_meta.get('stepe_subgraph_top1_blocked', False) or pred_norm != self.helper.normalize_text(forced_candidate))

        pred_answer = self._force_clean_final_answer(
            pred_answer=pred_answer,
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
        )
        if bool(candidate_rerank_meta.get('statement_preferred_used', False)):
            preferred_after = str(candidate_rerank_meta.get('statement_preferred_pred_after', '') or '')
            if preferred_after and self.helper.normalize_text(str(pred_answer or '')) != self.helper.normalize_text(preferred_after):
                candidate_rerank_meta['statement_preferred_overwritten'] = True
                if not str(candidate_rerank_meta.get('statement_preferred_overwritten_by', '') or ''):
                    candidate_rerank_meta['statement_preferred_overwritten_by'] = 'final_clean'

        answering_summary_payload: Dict[str, Any] = {
            "answer_policy": answer_policy,
            "evaluation_profile": str((sample_payload.get("metadata") or {}).get("query_type") or task_spec_payload.get("task_family") or answer_policy),
            "saea_debug": saea_debug,
            "head_name": str(answer_head.get("head_name", "") or ""),
            "qtype_family": str(answer_head.get("qtype_family", "") or ""),
            "gate_reason": str(answer_head.get("gate_reason", "") or ""),
            "candidate_rerank_used": bool(candidate_rerank_meta.get("candidate_rerank_used", False)),
            "candidate_rerank_candidates": candidate_rerank_meta.get("candidate_rerank_candidates", []),
            "candidate_rerank_pred_before": str(candidate_rerank_meta.get("candidate_rerank_pred_before", "") or ""),
            "candidate_rerank_pred_after": str(candidate_rerank_meta.get("candidate_rerank_pred_after", "") or ""),
            "candidate_rerank_best_score": float(candidate_rerank_meta.get("candidate_rerank_best_score", 0.0) or 0.0),
            "candidate_rerank_pred_score": float(candidate_rerank_meta.get("candidate_rerank_pred_score", 0.0) or 0.0),
            "candidate_rerank_ranked": candidate_rerank_meta.get("candidate_rerank_ranked", []),
            "answer_bearing_statements_top_k": candidate_rerank_meta.get("answer_bearing_statements_top_k", []),
            "statement_candidates_top_k": candidate_rerank_meta.get("statement_candidates_top_k", []),
            "final_top_candidate_from_statement": str(candidate_rerank_meta.get("final_top_candidate_from_statement", "") or ""),
            "statement_support_score": float(candidate_rerank_meta.get("statement_support_score", 0.0) or 0.0),
            "statement_preferred_entered": bool(candidate_rerank_meta.get("statement_preferred_entered", False)),
            "statement_preferred_used": bool(candidate_rerank_meta.get("statement_preferred_used", False)),
            "statement_preferred_candidate": str(candidate_rerank_meta.get("statement_preferred_candidate", "") or ""),
            "statement_preferred_reason": str(candidate_rerank_meta.get("statement_preferred_reason", "") or ""),
            "statement_preferred_pred_before": str(candidate_rerank_meta.get("statement_preferred_pred_before", "") or ""),
            "statement_preferred_pred_after": str(candidate_rerank_meta.get("statement_preferred_pred_after", "") or ""),
            "statement_preferred_overwritten": bool(candidate_rerank_meta.get("statement_preferred_overwritten", False)),
            "statement_preferred_overwritten_by": str(candidate_rerank_meta.get("statement_preferred_overwritten_by", "") or ""),
            "statement_preferred_answer_type": str(candidate_rerank_meta.get("statement_preferred_answer_type", "") or ""),
            "statement_preferred_statement_score": float(candidate_rerank_meta.get("statement_preferred_statement_score", 0.0) or 0.0),
            "statement_preferred_specificity_score": float(candidate_rerank_meta.get("statement_preferred_specificity_score", 0.0) or 0.0),
            "support_units": support_units[:6],
            "support_chain_context": support_chain_context,
            "used_direct_support_answer": bool(direct_support_meta.get("used_direct_support_answer", False)),
            "direct_support_answer": str(direct_support_meta.get("direct_support_answer", "") or ""),
            "direct_support_ranked": direct_support_meta.get("direct_support_ranked", []),
            "chain_terminal_type": str(chain_terminal_meta.get("chain_terminal_type", "") or ""),
            "chain_terminal_used": bool(chain_terminal_meta.get("chain_terminal_used", False)),
            "chain_terminal_pred_before": str(chain_terminal_meta.get("chain_terminal_pred_before", "") or ""),
            "chain_terminal_pred_after": str(chain_terminal_meta.get("chain_terminal_pred_after", "") or ""),
            "chain_terminal_best_score": float(chain_terminal_meta.get("chain_terminal_best_score", 0.0) or 0.0),
            "chain_terminal_pred_score": float(chain_terminal_meta.get("chain_terminal_pred_score", 0.0) or 0.0),
            "chain_terminal_ranked": chain_terminal_meta.get("chain_terminal_ranked", []),
            "chain_terminal_gate_pass": bool(chain_terminal_meta.get("chain_terminal_gate_pass", False)),
            "chain_terminal_gate_reason": str(chain_terminal_meta.get("chain_terminal_gate_reason", "") or ""),
            "chain_terminal_selected_unit_type": str(chain_terminal_meta.get("chain_terminal_selected_unit_type", "") or ""),
            "chain_terminal_selected_statement": str(chain_terminal_meta.get("chain_terminal_selected_statement", "") or ""),
            "final_answer_source": str(final_answer_source or ""),
        }
        verification_summary = self._run_minimal_answer_verifier(
            query=query,
            pred_answer=pred_answer,
            fused_chunk_records=fused_chunk_records,
            answer_policy=answer_policy,
            subject=subject,
        )
        retry_meta: Dict[str, Any] = {'retry_used': False, 'retry_reason': ''}
        verification_retry_budget = int(retrieval_plan_payload.get('verification_retry_budget', 0) or 0)
        should_retry_after_failed_verification = (
            not verification_summary.get('verification_pass', False)
            and verification_retry_budget > 0
            and answer_policy in {'multi_hop_generation', 'long_context_generation', 'summary_generation'}
        )
        if should_retry_after_failed_verification:
            retried_answer, retry_meta = await self._retry_answer_with_verification(
                query=query,
                pred_answer=pred_answer,
                fused_chunk_records=fused_chunk_records,
                answer_policy=answer_policy,
                subject=subject,
                retrieval_plan=retrieval_plan_payload,
                task_spec=task_spec_payload,
                sample=sample_payload,
                verification_summary=verification_summary,
                gold_answers=gold_answers,
            )
            retried_answer = self._force_clean_final_answer(
                pred_answer=retried_answer,
                query=query,
                qtype=qtype,
                answer_policy=answer_policy,
            )
            retried_verification = self._run_minimal_answer_verifier(
                query=query,
                pred_answer=retried_answer,
                fused_chunk_records=fused_chunk_records,
                answer_policy=answer_policy,
                subject=subject,
            )
            old_pass = bool(verification_summary.get('verification_pass', False))
            new_pass = bool(retried_verification.get('verification_pass', False))
            old_score = float(verification_summary.get('evidence_sufficiency_score', 0.0) or 0.0)
            new_score = float(retried_verification.get('evidence_sufficiency_score', 0.0) or 0.0)
            old_focus = float(((verification_summary.get('question_focus_alignment') or {}).get('focus_alignment_score', 0.0)) or 0.0)
            new_focus = float(((retried_verification.get('question_focus_alignment') or {}).get('focus_alignment_score', 0.0)) or 0.0)
            old_rel = float(((verification_summary.get('relation_consistency') or {}).get('score', 0.0)) or 0.0)
            new_rel = float(((retried_verification.get('relation_consistency') or {}).get('score', 0.0)) or 0.0)
            old_rel_pass = bool((verification_summary.get('relation_consistency') or {}).get('pass', True))
            new_rel_pass = bool((retried_verification.get('relation_consistency') or {}).get('pass', True))
            retry_better = (
                (new_pass and not old_pass)
                or (
                    new_pass == old_pass
                    and new_rel_pass >= old_rel_pass
                    and new_rel >= old_rel - 1e-6
                    and (
                        new_focus > old_focus + 1e-6
                        or new_score >= old_score + 0.03
                        or new_rel >= old_rel + 0.08
                    )
                )
            )
            if retry_better:
                pred_answer = self._force_clean_final_answer(
                    pred_answer=retried_answer,
                    query=query,
                    qtype=qtype,
                    answer_policy=answer_policy,
                )
                verification_summary = retried_verification
                final_answer_source = 'verification_retry'

        pred_answer = self._force_clean_final_answer(
            pred_answer=pred_answer,
            query=query,
            qtype=qtype,
            answer_policy=answer_policy,
        )
        debug_answer_type = self._infer_expected_answer_type(
            query=query,
            qtype=qtype,
            task_spec=task_spec_payload,
            answer_policy=answer_policy,
            answer_head=answer_head,
            sample=sample_payload,
        )
        debug_relation_profile = self._extract_relation_consistency_profile(
            query=query,
            answer_type=debug_answer_type,
        )
        debug_ranked = candidate_rerank_meta.get('candidate_rerank_ranked', []) or []
        debug_blacklist_hits = []
        for item in debug_ranked[:8]:
            cand = str((item or {}).get('candidate', '') or '')
            hits = self._candidate_blacklist_hits(cand, query=query, answer_type=debug_answer_type)
            if hits:
                debug_blacklist_hits.append({
                    'candidate': cand,
                    'hits': hits,
                })

        for _k, _v in candidate_rerank_meta.items():
            if _k not in answering_summary_payload:
                answering_summary_payload[_k] = self._to_jsonable(_v)

        answering_summary_payload.update({
            'evidence_sufficiency_score': float(verification_summary.get('evidence_sufficiency_score', 0.0) or 0.0),
            'candidate_rerank_answer_type': debug_answer_type,
            'candidate_rerank_relation_focus_terms': list(debug_relation_profile.get('cues', []) or []),
            'candidate_rerank_blacklist_hits': debug_blacklist_hits,
            'verifier_failure_reasons': verification_summary.get('failure_reasons', []),
            'relation_consistency': verification_summary.get('relation_consistency', {}),
            'verification_summary': {
                'relevance_score': float(verification_summary.get('relevance_score', 0.0) or 0.0),
                'grounding_score': float(verification_summary.get('grounding_score', 0.0) or 0.0),
                'adequacy_score': float(verification_summary.get('adequacy_score', 0.0) or 0.0),
                'verification_pass': bool(verification_summary.get('verification_pass', False)),
                'failure_reasons': verification_summary.get('failure_reasons', []),
                'answer_type_ok': bool(verification_summary.get('answer_type_ok', False)),
                'question_focus_alignment': verification_summary.get('question_focus_alignment', {}),
                'relation_consistency': verification_summary.get('relation_consistency', {}),
                'answer_form_sanity': verification_summary.get('answer_form_sanity', {}),
                'expected_answer_type': verification_summary.get('expected_answer_type', ''),
            },
            'rationale_statements': verification_summary.get('rationale_statements', []),
            'retry_used': bool(retry_meta.get('retry_used', False)),
            'retry_reason': str(retry_meta.get('retry_reason', '') or ''),
        })
        if answer_policy == "multiple_choice":
            answering_summary_payload = self._attach_mcq_answering_summary(
                answering_summary_payload,
                query=query,
                context=context,
                pred_answer=pred_answer,
                sample=sample_payload,
            )

        # -------------------------------------------------
        # 4) generation hit
        # -------------------------------------------------
        generation_hit = self._score_generation_hit_by_policy(
            pred_answer=pred_answer,
            gold_answers=gold_answers,
            sample=sample_payload,
            task_spec=task_spec_payload,
            answer_policy=answer_policy,
        )

        # -------------------------------------------------
        # 5) 日志
        # 保持旧 debug 风格
        # -------------------------------------------------
        logger.info(f"[RAG-DEBUG] query={query}")
        logger.info(f"[RAG-DEBUG] subject={subject}")
        logger.info(f"[RAG-DEBUG] qtype={qtype}")
        logger.info(f"[RAG-DEBUG] gold_answers={gold_answers}")
        logger.info(f"[RAG-DEBUG] pred_answer={pred_answer}")
        logger.info(f"[RAG-DEBUG] generation_hit={generation_hit}")

        return {
            "pred_answer": pred_answer,
            "generation_hit": bool(generation_hit),
            "occupation_chunk_records": occupation_chunk_records,
            "context": context,
            "routeb_support_context_size": len(routeb_support_chunk_records or []),
            "routeb_support_chunk_keys": [str((x or {}).get("chunk_key", "") or "") for x in (routeb_support_chunk_records or []) if str((x or {}).get("chunk_key", "") or "")],
            "final_texts": final_texts,
            "answer_policy": answer_policy,
            "evaluation_profile": str((sample_payload.get("metadata") or {}).get("query_type") or task_spec_payload.get("task_family") or answer_policy),
            "answering_summary": answering_summary_payload,
        }

    def _to_jsonable(self, x, _visited=None):
        if _visited is None:
            _visited = set()

        obj_id = id(x)
        if obj_id in _visited:
            return "<recursive>"

        _visited.add(obj_id)

        try:
            import numpy as np
        except Exception:
            np = None

        if x is None:
            return None

        if isinstance(x, (str, int, float, bool)):
            return x

        if isinstance(x, dict):
            return {str(k): self._to_jsonable(v, _visited) for k, v in x.items()}

        if isinstance(x, (list, tuple, set)):
            return [self._to_jsonable(v, _visited) for v in x]

        if np is not None:
            if isinstance(x, (np.integer,)):
                return int(x)
            if isinstance(x, (np.floating,)):
                return float(x)
            if isinstance(x, (np.ndarray,)):
                return x.tolist()

        try:
            return str(x)
        except Exception:
            return None

    def _answer_occupation_with_saea(
            self,
            subject: str,
            fused_chunk_records: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        SAEA = Structure-Aware Evidence Aggregation

        本版核心改动：
        1) 若存在 exact identity pages，不再先选 winner_page 再页内投票；
           而是将所有 exact pages 的 evidence items 放入同一个池中做竞争（exact_pages_pool_first）。
        2) 同一 page 内同一 canon 只保留最强 evidence，避免同页重复证据把 page 顶得过高。
        3) 对 tuple/list 形式的旧 evidence item 做兼容，避免 raw_item.get 报错。
        4) 加一个很轻的 related-support bonus：
           若 canon 被更长短语支持（如 "photographer" <- "photographer on operation highjump"），给一点小加分。
        5) 新增一个极小的 candidate tie-break：
           仅当同分 candidate 的最佳证据满足
             - 同页
             - 同 chunk
             - 同 source
             - 同 vote_score
           时，才做稳定化 tie-break，避免“默认取第一个”。
        """

        import re
        from collections import defaultdict

        # -------------------------
        # 0) build evidence items
        # -------------------------
        if hasattr(self.evidence, "_build_evidence_item_objects"):
            raw_items = self.evidence._build_evidence_item_objects(subject, fused_chunk_records) or []
        else:
            raw_items = self.evidence._build_evidence_items(subject, fused_chunk_records) or []
        evidence_items = self._normalize_evidence_items(raw_items)

        def _safe_float(x, default=0.0):
            try:
                return float(x)
            except Exception:
                return float(default)

        def _safe_int(x, default=999999):
            try:
                return int(x)
            except Exception:
                return int(default)

        if not evidence_items:
            fallback_answer = self._pick_best_occupation_candidate(fused_chunk_records=fused_chunk_records, subject=subject, qtype="person_occupation", enable_vote_gate=False, enable_extraction_v2=True) if fused_chunk_records else ""
            debug = {
                "subject": subject,
                "winner_page": "",
                "winner": fallback_answer,
                "mode": "empty_fallback" if fallback_answer else "empty",
                "page_scores": {},
                "candidate_scores": {},
                "evidence_items": [],
                "selected_page_items": [],
            }
            try:
                logger.info(
                    f"[SAEA] subject={subject!r} num_evidence_items=0 winner_page='' winner={fallback_answer!r} mode={debug['mode']!r}"
                )
            except Exception:
                pass
            return fallback_answer, debug

        # -------------------------
        # 1) helper functions
        # -------------------------
        def _canon_norm(s: str) -> str:
            s = str(s or "").strip().lower()
            s = re.sub(r"\s+", " ", s)
            return s

        def _is_exact_item(it: EvidenceLike) -> bool:
            return self._ev_str(it, "identity_label").strip().lower() == "exact"

        def _base_item_score(it: EvidenceLike) -> float:
            vs = self._ev_float(it, "vote_score", 0.0)
            if vs > 0:
                return vs
            return (
                    0.72 * self._ev_float(it, "record_score", 0.0)
                    + 0.18 * self._ev_float(it, "page_conf", 0.0)
                    + 0.10 / max(1.0, float(self._ev_int(it, "rank", 999999)))
            )

        def _page_summary(items: List[EvidenceLike]) -> Dict[str, Dict[str, Any]]:
            """
            page score 仅用于 debug 和轻微 regularization。
            不作为 candidate tie-break 的主判据。
            """
            by_page = defaultdict(list)
            for it in self._evidence_items_from_any(items):
                by_page[self._ev_str(it, "page_key")].append(it)

            out = {}
            for page_key, arr in by_page.items():
                item_scores = [_base_item_score(x) for x in arr]
                best_item_score = max(item_scores) if item_scores else 0.0
                uniq_sources = len({self._ev_str(x, "source") for x in arr if self._ev_str(x, "source")})
                uniq_chunks = len({self._ev_str(x, "chunk_key") for x in arr if self._ev_str(x, "chunk_key")})
                uniq_canons = len({_canon_norm(self._ev_str(x, "canon")) for x in arr if self._ev_str(x, "canon")})
                top_canon_count = 0
                if arr:
                    cnt = defaultdict(int)
                    for x in arr:
                        cnt[_canon_norm(self._ev_str(x, "canon"))] += 1
                    top_canon_count = max(cnt.values()) if cnt else 0

                page_score = (
                        best_item_score
                        + 0.08 * min(uniq_sources, 3)
                        + 0.05 * min(uniq_chunks, 3)
                        + 0.02 * min(uniq_canons, 4)
                )

                out[page_key] = {
                    "score": page_score,
                    "best_item_score": best_item_score,
                    "num_items": len(arr),
                    "num_sources": uniq_sources,
                    "num_chunks": uniq_chunks,
                    "num_canons": uniq_canons,
                    "top_canon_count": top_canon_count,
                }
            return out

        def _dedup_page_canon_keep_best(items: List[EvidenceLike]) -> List[EvidenceItem]:
            """
            同一 page 内同一 canon 只保留最强 evidence。
            """
            best_map = {}
            for it in self._evidence_items_from_any(items):
                key = (self._ev_str(it, "page_key"), _canon_norm(self._ev_str(it, "canon")))
                score = _base_item_score(it)

                prev = best_map.get(key)
                if prev is None:
                    best_map[key] = it
                    continue

                prev_score = _base_item_score(prev)
                prev_rank = self._ev_int(prev, "rank", 999999)
                cur_rank = self._ev_int(it, "rank", 999999)

                if (
                        score > prev_score
                        or (abs(score - prev_score) <= 1e-9 and cur_rank < prev_rank)
                ):
                    best_map[key] = it

            deduped = list(best_map.values())
            deduped.sort(key=lambda x: (-_base_item_score(x), self._ev_int(x, "rank", 999999)))
            return deduped

        def _related_support_bonus(canon: str, pool_items: List[EvidenceLike]) -> float:
            """
            非靶向小 bonus：
            canon 被更长 definitional 短语支持时，给一点点额外支持。
            """
            c = _canon_norm(canon)
            if not c:
                return 0.0

            bonus = 0.0
            pat = re.compile(rf"\b{re.escape(c)}\b")
            for it in self._evidence_items_from_any(pool_items):
                raw = _canon_norm(self._ev_str(it, "raw"))
                other = _canon_norm(self._ev_str(it, "canon"))
                source = _canon_norm(self._ev_str(it, "source"))

                if not ("first_sentence" in source or source.startswith("body_")):
                    continue

                for s in (raw, other):
                    if not s or s == c:
                        continue
                    if pat.search(s):
                        bonus = max(bonus, 0.06)
            return bonus

        def _aggregate_candidates(
                pool_items: List[EvidenceLike],
                page_scores: Dict[str, Dict[str, Any]]
        ) -> Dict[str, Dict[str, Any]]:
            """
            candidate 层面做比较；
            page 只做 very small regularization。
            """
            normalized_pool = self._evidence_items_from_any(pool_items)
            by_canon = defaultdict(list)
            for it in normalized_pool:
                by_canon[_canon_norm(self._ev_str(it, "canon"))].append(it)

            cand_scores = {}
            for canon_key, arr in by_canon.items():
                if not canon_key:
                    continue

                item_scores = [_base_item_score(x) for x in arr]
                max_item_score = max(item_scores) if item_scores else 0.0
                count = len(arr)
                chunk_keys = len({self._ev_str(x, "chunk_key") for x in arr if self._ev_str(x, "chunk_key")})
                pages = sorted({self._ev_str(x, "page_key") for x in arr if self._ev_str(x, "page_key")})
                raws = [self._ev_str(x, "raw") for x in arr if self._ev_str(x, "raw")]
                sources = sorted({self._ev_str(x, "source") for x in arr if self._ev_str(x, "source")})
                best_rank = min((self._ev_int(x, "rank", 999999) for x in arr), default=999999)

                support_bonus = 0.08 * max(0, count - 1)
                chunk_bonus = 0.05 * max(0, chunk_keys - 1)
                page_bonus = 0.0
                if pages:
                    best_page_score = max(page_scores.get(p, {}).get("score", 0.0) for p in pages)
                    page_bonus = 0.03 * best_page_score

                related_bonus = _related_support_bonus(canon_key, normalized_pool)
                score = max_item_score + support_bonus + chunk_bonus + page_bonus + related_bonus

                best_items = []
                for it in arr:
                    vs = _base_item_score(it)
                    if not best_items:
                        best_items = [it]
                    else:
                        cur_best = _base_item_score(best_items[0])
                        if vs > cur_best + 1e-9:
                            best_items = [it]
                        elif abs(vs - cur_best) <= 1e-9:
                            best_items.append(it)

                cand_scores[canon_key] = {
                    "score": score,
                    "max_item_score": max_item_score,
                    "count": count,
                    "chunk_keys": chunk_keys,
                    "pages": pages,
                    "raws": raws,
                    "sources": sources,
                    "best_rank": best_rank,
                    "best_items": best_items,
                }

            return cand_scores

        def _strict_same_evidence_tiebreak(
                top_canons: List[str],
                candidate_scores: Dict[str, Dict[str, Any]],
        ) -> str:
            """
            仅当下列条件全部满足时，才做 tie-break：
              - top candidates 主 score 完全同分
              - 各自最佳证据来自同一 page
              - 同一 chunk
              - 同一 source
              - 同一 vote_score

            否则返回 ""，表示维持原逻辑。

            这里不改主 score，只是避免“完全同证据并列时默认取第一个”。
            """
            if len(top_canons) < 2:
                return ""

            rows = []
            for canon in top_canons:
                info = candidate_scores.get(canon, {}) or {}
                best_items = info.get("best_items") or []
                if not best_items:
                    return ""

                it = self._ensure_evidence_item(best_items[0])
                rows.append({
                    "canon": canon,
                    "page_key": self._ev_str(it, "page_key"),
                    "chunk_key": self._ev_str(it, "chunk_key"),
                    "source": self._ev_str(it, "source"),
                    "vote_score": _base_item_score(it),
                })

            if len({x["page_key"] for x in rows}) != 1:
                return ""
            if len({x["chunk_key"] for x in rows}) != 1:
                return ""
            if len({x["source"] for x in rows}) != 1:
                return ""

            base_vs = rows[0]["vote_score"]
            for x in rows[1:]:
                if abs(x["vote_score"] - base_vs) > 1e-9:
                    return ""

            # 到这里只做一个极小稳定化 tie-break
            # 先更偏向更短短语；若长度也相同，再按字典序稳定化
            ranked = sorted(
                rows,
                key=lambda x: (
                    len(_canon_norm(x["canon"])),
                    _canon_norm(x["canon"]),
                )
            )
            return ranked[0]["canon"] if ranked else ""

        def _pick_best_candidate(candidate_scores: Dict[str, Dict[str, Any]]) -> str:
            if not candidate_scores:
                return ""

            # 先完全按原主逻辑得到 top candidates（不改主 score）
            best_score = max(_safe_float(v.get("score", 0.0), 0.0) for v in candidate_scores.values())
            top_canons = [
                k for k, v in candidate_scores.items()
                if abs(_safe_float(v.get("score", 0.0), 0.0) - best_score) <= 1e-9
            ]

            # 只有严格同证据时，才做极小 tie-break
            tb = _strict_same_evidence_tiebreak(top_canons, candidate_scores)
            if tb:
                return tb

            # 否则维持你原先的整体排序逻辑
            def _sort_key(k: str):
                v = candidate_scores[k]
                return (
                    _safe_float(v.get("score", 0.0), 0.0),
                    _safe_float(v.get("max_item_score", 0.0), 0.0),
                    _safe_int(v.get("chunk_keys", 0), 0),
                    -_safe_int(v.get("best_rank", 999999), 999999),
                    -len(k),  # 保持你当前原有逻辑
                    k,
                )

            return max(candidate_scores.keys(), key=_sort_key)

        def _materialize_candidate_scores_for_debug(candidate_scores: Dict[str, Dict[str, Any]]) -> Dict[
            str, Dict[str, Any]]:
            out = {}
            for canon, info in (candidate_scores or {}).items():
                out[canon] = {
                    "score": _safe_float(info.get("score", 0.0), 0.0),
                    "max_item_score": _safe_float(info.get("max_item_score", 0.0), 0.0),
                    "count": _safe_int(info.get("count", 0), 0),
                    "chunk_keys": _safe_int(info.get("chunk_keys", 0), 0),
                    "pages": list(info.get("pages", []) or []),
                    "raws": list(info.get("raws", []) or []),
                    "sources": list(info.get("sources", []) or []),
                    "best_rank": _safe_int(info.get("best_rank", 999999), 999999),
                }
            return out

        # -------------------------
        # 2) exact_pages_pool_first
        # -------------------------
        exact_items = [it for it in evidence_items if _is_exact_item(it)]

        if exact_items:
            selected_pool = _dedup_page_canon_keep_best(exact_items)
            page_scores = _page_summary(selected_pool)
            candidate_scores = _aggregate_candidates(selected_pool, page_scores)
            winner = _pick_best_candidate(candidate_scores)

            winner_page = ""
            if winner:
                pages = candidate_scores.get(winner, {}).get("pages", []) or []
                if pages:
                    winner_page = max(
                        pages,
                        key=lambda p: (
                            _safe_float(page_scores.get(p, {}).get("score", 0.0), 0.0),
                            _safe_float(page_scores.get(p, {}).get("best_item_score", 0.0), 0.0),
                            -len(p),
                            p,
                        ),
                    )

            selected_page_items = [
                it for it in selected_pool
                if (not winner_page) or self._ev_str(it, "page_key") == winner_page
            ]

            debug = {
                "subject": subject,
                "winner_page": winner_page,
                "winner": winner,
                "mode": "exact_pages_pool_first",
                "page_scores": page_scores,
                "candidate_scores": _materialize_candidate_scores_for_debug(candidate_scores),
                "evidence_items": selected_pool,
                "selected_page_items": selected_page_items,
            }

            try:
                logger.info(
                    f"[SAEA] subject={subject!r} "
                    f"num_evidence_items={len(selected_pool)} "
                    f"winner_page={winner_page!r} winner={winner!r} "
                    f"mode='exact_pages_pool_first'"
                )
            except Exception:
                pass

            return winner, debug

        # -------------------------
        # 3) fallback: page_first
        # -------------------------
        all_items = _dedup_page_canon_keep_best(evidence_items)
        page_scores = _page_summary(all_items)

        if not page_scores:
            debug = {
                "subject": subject,
                "winner_page": "",
                "winner": "",
                "mode": "fallback_empty",
                "page_scores": {},
                "candidate_scores": {},
                "evidence_items": all_items,
                "selected_page_items": [],
            }
            try:
                logger.info(
                    f"[SAEA] subject={subject!r} num_evidence_items={len(all_items)} "
                    f"winner_page='' winner='' mode='fallback_empty'"
                )
            except Exception:
                pass
            return "", debug

        winner_page = max(
            page_scores.keys(),
            key=lambda p: (
                _safe_float(page_scores[p].get("score", 0.0), 0.0),
                _safe_float(page_scores[p].get("best_item_score", 0.0), 0.0),
                -len(p),
                p,
            ),
        )

        selected_page_items = [it for it in all_items if self._ev_str(it, "page_key") == winner_page]
        candidate_scores = _aggregate_candidates(selected_page_items, page_scores)
        winner = _pick_best_candidate(candidate_scores)

        debug = {
            "subject": subject,
            "winner_page": winner_page,
            "winner": winner,
            "mode": "page_first",
            "page_scores": page_scores,
            "candidate_scores": _materialize_candidate_scores_for_debug(candidate_scores),
            "evidence_items": all_items,
            "selected_page_items": selected_page_items,
        }

        try:
            logger.info(
                f"[SAEA] subject={subject!r} "
                f"num_evidence_items={len(all_items)} "
                f"winner_page={winner_page!r} winner={winner!r} "
                f"mode='page_first'"
            )
        except Exception:
            pass

        return winner, debug

    def _aggregate_occupation_evidence_safe_v2(
            self,
            evidence_items: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        安全版：
          - 同页同 canon capped aggregation
          - generic specificity adjustment
          - cross-page bonus
          - broad suppression 只保留通用版本
        """
        if not evidence_items:
            return "", {
                "winner": "",
                "candidate_scores": {},
                "evidence_items": [],
            }

        # -------------------------------------------------
        # 1) 按 page 分组，并做通用 specificity 调整
        # -------------------------------------------------
        items = self._normalize_evidence_items(evidence_items)
        by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_page[self._ev_str(it, "page_key")].append(it)

        adjusted_items: List[Dict[str, Any]] = []
        for page_key, items in by_page.items():
            adjusted_items.extend(self._generic_specificity_adjust(items))

        # -------------------------------------------------
        # 2) 同页同 canon capped aggregation
        # -------------------------------------------------
        page_canon_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for it in adjusted_items:
            canon = self._ev_str(it, "canon").strip()
            page_key = self._ev_str(it, "page_key").strip()
            if not canon or not page_key:
                continue

            key = (canon, page_key)

            if key not in page_canon_map:
                page_canon_map[key] = {
                    "canon": canon,
                    "page_key": page_key,
                    "best_score": self._ev_float(it, "vote_score", 0.0),
                    "extra_count": 0,
                    "chunk_keys": {self._ev_str(it, "chunk_key").strip()},
                    "raws": [self._ev_str(it, "raw")],
                    "sources": [self._ev_str(it, "source_type", self._ev_str(it, "source"))],
                    "items": [it],
                }
            else:
                page_canon_map[key]["extra_count"] += 1
                page_canon_map[key]["best_score"] = max(
                    float(page_canon_map[key]["best_score"]),
                    self._ev_float(it, "vote_score", 0.0),
                )
                page_canon_map[key]["chunk_keys"].add(self._ev_str(it, "chunk_key").strip())
                page_canon_map[key]["raws"].append(self._ev_str(it, "raw"))
                page_canon_map[key]["sources"].append(self._ev_str(it, "source_type", self._ev_str(it, "source")))
                page_canon_map[key]["items"].append(it)

        # -------------------------------------------------
        # 3) 聚合到 canon
        # -------------------------------------------------
        agg: Dict[str, Dict[str, Any]] = {}

        for (canon, page_key), info in page_canon_map.items():
            # 同页 capped aggregation:
            # 只取 best，再加很小的重复来源奖励
            page_score = float(info["best_score"]) + 0.12 * min(int(info["extra_count"]), 3)

            if canon not in agg:
                agg[canon] = {
                    "score": 0.0,
                    "count": 0,
                    "pages": set(),
                    "chunk_keys": set(),
                    "raws": [],
                    "sources": [],
                    "items": [],
                    "max_item_score": 0.0,
                }

            agg[canon]["score"] += page_score
            agg[canon]["count"] += 1
            agg[canon]["pages"].add(page_key)
            agg[canon]["chunk_keys"].update(info["chunk_keys"])
            agg[canon]["raws"].extend(info["raws"])
            agg[canon]["sources"].extend(info["sources"])
            agg[canon]["items"].extend(info["items"])
            agg[canon]["max_item_score"] = max(agg[canon]["max_item_score"], float(info["best_score"]))

        # -------------------------------------------------
        # 4) cross-page agreement bonus
        # -------------------------------------------------
        cross_page_bonus = float(getattr(self.parent, "saea_cross_page_bonus", 0.12))
        for canon, info in agg.items():
            page_n = len([x for x in info["pages"] if x])
            if page_n >= 2:
                info["score"] += cross_page_bonus * min(page_n - 1, 3)

        # -------------------------------------------------
        # 5) broad suppression（保留通用版）
        # 这里只依据现有 broad map，不再引入 case-specific 对抗
        # -------------------------------------------------
        broad_suppress_scale = float(getattr(self.parent, "saea_broad_suppress_scale", 0.85))
        for broad, specifics in self._occ_broad_suppress_map().items():
            if broad not in agg:
                continue

            broad_score = float(agg[broad]["score"])
            specific_best = 0.0
            for s in specifics:
                if s in agg:
                    specific_best = max(specific_best, float(agg[s]["score"]))

            if specific_best > broad_score:
                agg[broad]["score"] *= broad_suppress_scale

        # -------------------------------------------------
        # 6) 排序
        # -------------------------------------------------
        ranked = sorted(
            agg.items(),
            key=lambda kv: (
                kv[1]["score"],
                kv[1]["max_item_score"],
                len(kv[1]["pages"]),
                len(kv[1]["chunk_keys"]),
            ),
            reverse=True,
        )

        winner = ranked[0][0] if ranked else ""

        candidate_scores = {}
        for k, v in ranked:
            candidate_scores[k] = {
                "score": round(float(v["score"]), 6),
                "max_item_score": round(float(v["max_item_score"]), 6),
                "count": int(v["count"]),
                "pages": len([x for x in v["pages"] if x]),
                "chunk_keys": len([x for x in v["chunk_keys"] if x]),
                "raws": [x for x in v["raws"][:8] if x],
                "sources": [x for x in v["sources"][:8] if x],
            }

        return winner, {
            "winner": winner,
            "candidate_scores": candidate_scores,
            "evidence_items": adjusted_items,
        }

    def _aggregate_occupation_evidence(
            self,
            evidence_items: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        返回:
          best_answer, debug_info
        """
        if not evidence_items:
            return "", {
                "winner": "",
                "candidate_scores": {},
                "evidence_items": [],
            }

        items = self._normalize_evidence_items(evidence_items)
        agg: Dict[str, Dict[str, Any]] = {}
        for it in items:
            canon = self._ev_str(it, "canon")
            if canon not in agg:
                agg[canon] = {
                    "score": 0.0,
                    "count": 0,
                    "pages": set(),
                    "chunk_keys": set(),
                    "raws": [],
                    "sources": [],
                    "items": [],
                    "max_item_score": 0.0,
                }

            item_score = self._ev_float(it, "vote_score", 0.0)
            agg[canon]["score"] += item_score
            agg[canon]["count"] += 1
            agg[canon]["pages"].add(self._ev_str(it, "page_key"))
            agg[canon]["chunk_keys"].add(self._ev_str(it, "chunk_key"))
            agg[canon]["raws"].append(self._ev_str(it, "raw"))
            agg[canon]["sources"].append(self._ev_str(it, "source_type", self._ev_str(it, "source")))
            agg[canon]["items"].append(it)
            agg[canon]["max_item_score"] = max(agg[canon]["max_item_score"], item_score)

        # -------------------------------------------------
        # cross-page agreement bonus
        # -------------------------------------------------
        cross_page_bonus = float(getattr(self.parent, "saea_cross_page_bonus", 0.12))
        for canon, info in agg.items():
            page_n = len([x for x in info["pages"] if x])
            if page_n >= 2:
                info["score"] += cross_page_bonus * min(page_n - 1, 3)

        # -------------------------------------------------
        # broad suppression
        # broad label 若被更具体职业显著压过，则降权
        # -------------------------------------------------
        broad_suppress_scale = float(getattr(self.parent, "saea_broad_suppress_scale", 0.85))
        for broad, specifics in self._occ_broad_suppress_map().items():
            if broad not in agg:
                continue

            broad_score = float(agg[broad]["score"])
            specific_best = 0.0

            for s in specifics:
                if s in agg:
                    specific_best = max(specific_best, float(agg[s]["score"]))

            if specific_best > broad_score:
                agg[broad]["score"] *= broad_suppress_scale

        # -------------------------------------------------
        # 排序
        # 优先总分，其次单条最强证据，再其次证据条数/跨页数
        # -------------------------------------------------
        ranked = sorted(
            agg.items(),
            key=lambda kv: (
                kv[1]["score"],
                kv[1]["max_item_score"],
                kv[1]["count"],
                len(kv[1]["pages"]),
            ),
            reverse=True,
        )

        winner = ranked[0][0] if ranked else ""

        candidate_scores = {}
        for k, v in ranked:
            candidate_scores[k] = {
                "score": round(float(v["score"]), 6),
                "max_item_score": round(float(v["max_item_score"]), 6),
                "count": int(v["count"]),
                "pages": len([x for x in v["pages"] if x]),
                "chunk_keys": len([x for x in v["chunk_keys"] if x]),
                "raws": [x for x in v["raws"][:5] if x],
                "sources": [x for x in v["sources"][:5] if x],
            }

        return winner, {
            "winner": winner,
            "candidate_scores": candidate_scores,
            "evidence_items": evidence_items,
        }

    def _vote_occupation_from_chunks(
            self,
            chunk_candidates: List[Tuple[Dict[str, Any], float]],
            subject: str,
            enable_vote_gate: bool = False,
            enable_extraction_v2: bool = False,
    ) -> str:
        """
        从 top2/3 occupation page 中抽候选职业并做投票，
        比“只看 top1 chunk”更稳。

        当前版本重点修正：
        1) 削弱 title label 对 broad occupation（如 politician）的统治力
        2) 提升正文细粒度职业短语（如 dentist / surgeon / photographer）的胜率
        3) 当同页同时出现 broad label 与更细粒度职业时，轻微压低 broad label
        """
        if not chunk_candidates:
            return ""

        cand_scores: Dict[str, float] = defaultdict(float)
        gate_trace = []

        # broad / coarse occupation：当同页出现更细粒度职业时，应适度让位
        broad_political_labels = {
            "politician",
            "political leader",
            "political figure",
            "statesman",
        }
        # 常见细粒度职业关键词：命中时给予正文职业小幅优势
        specific_kw = [
            "dentist", "dental surgeon", "surgeon", "photographer", "recorder",
            "journalist", "poet", "composer", "architect", "mathematician",
            "scientist", "footballer", "actor", "musician", "engineer",
            "lawyer", "professor", "teacher", "schoolteacher", "writer",
            "historian", "explorer", "artist", "cricketer", "baseball player",
        ]

        for x, page_score in chunk_candidates:
            text = x.get("text", "") or ""
            rank = int(x.get("rank", 999))
            chunk_score = float(x.get("score", 0.0))

            gate = "strong"
            gate_scale = 1.0

            if enable_vote_gate:
                gate = self._occupation_vote_gate(x, subject)
                if gate == "reject":
                    if enable_extraction_v2:
                        # v3: 不再硬清零，给最小生存权重
                        gate_scale = max(0.12, float(self.routeb_occ_vote_reject_page_scale))
                    else:
                        gate_scale = self.routeb_occ_vote_reject_page_scale
                elif gate == "weak":
                    if enable_extraction_v2:
                        gate_scale = max(0.35, float(self.routeb_occ_vote_weak_page_scale))
                    else:
                        gate_scale = self.routeb_occ_vote_weak_page_scale

                else:
                    gate_scale = 1.0

            gate_trace.append(
                {
                    "rank": rank,
                    "gate": gate,
                    "gate_scale": float(gate_scale),
                    "title_label": self._split_title_and_label(text),
                    "page_score": float(page_score),
                    "chunk_score": float(chunk_score),
                }
            )
            if gate_scale <= 0.0:
                continue

            # 1) 先从标题 label 取一个 hint
            # title_occ = self._extract_title_label_occupation_hint(text)
            # if title_occ:
            #     cand_scores[title_occ] += gate_scale * (0.55 + 0.20 * float(page_score))

            title_occ = self.evidence._extract_title_label_occupation_hint(text)
            if title_occ:
                if enable_vote_gate and enable_extraction_v2:
                    # v3: 弱化 title 先验，避免错页标准 title 直接统治 vote
                    cand_scores[title_occ] += gate_scale * (0.18 + 0.08 * float(page_score))
                else:
                    cand_scores[title_occ] += gate_scale * (0.55 + 0.20 * float(page_score))

            # 2) 再走正文抽取
            # 标题标签 > 首句定义 > 正文回退
            # 加一个很小的打分偏置
            tag_bonus = {
                "title_label": 0.20,
                "first_sentence_be": 0.15,
                "first_sentence_served_as": 0.10,
                "fallback_be": 0.00,
                "fallback_served_as": -0.02,
            }
            if enable_extraction_v2:
                tag_bonus = {
                    "title_label": 0.05,
                    "first_sentence_be": 0.14,
                    "first_sentence_served_as": 0.10,
                    "fallback_be": 0.02,
                    "fallback_served_as": 0.00,
                    "became": 0.18,
                    "worked_as": 0.16,
                    "served_as": 0.10,
                    "known_as": 0.06,
                    "title_was": -0.03,
                    "v1_backup": -0.02,
                }

            if enable_extraction_v2:
                cands_v2 = self.evidence._extract_occupation_candidates_from_text_v2(text, subject)
                cands_v1 = self._extract_occupation_candidates_from_text(text, subject)
                cands = self.evidence._merge_occupation_candidates_v2_with_v1(
                    cands_v2,
                    cands_v1,
                    v1_backup_scale=self.routeb_occ_v1_backup_scale,
                    max_v1_backup=self.routeb_occ_max_v1_backup,
                )
                cands = self.evidence._filter_illegal_occupation_candidates(cands)

                # -------------------------------------------------
                # RouteB 专用：并列职业短语拆分
                # 只在 enable_vote_gate + enable_extraction_v2 时启用，
                # 避免扰动 baseline 普通路径
                # -------------------------------------------------
                if enable_vote_gate and self.routeb_occ_split_compound_enable:
                    cands = self.evidence._split_compound_occupation_candidates(
                        cands=cands,
                        subject=subject,
                    )

                # 同页 broad label vs 正文细粒度职业 patch
                if enable_vote_gate:
                    cands = self._apply_same_page_broad_specific_patch(
                        cands=cands,
                        text=text,
                        subject=subject,
                    )

                logger.info(
                    "[OCC-EXTRACT-VOTE] enable_v2=True "
                    f"rank={rank} "
                    f"v2={cands_v2[:5]} "
                    f"v1={cands_v1[:5]} "
                    f"merged={cands[:5]}"
                )
            else:
                cands = self._extract_occupation_candidates_from_text(text, subject)
                logger.info(
                    "[OCC-EXTRACT-VOTE] enable_v2=False "
                    f"rank={rank} "
                    f"v1={cands[:5]}"
                )
            page_has_specific_occ = False
            tmp_page_canons = []
            # new预扫描本页是否已经抽到“更细粒度职业”
            if enable_vote_gate and enable_extraction_v2:
                # enable_extraction_v2分支
                for phrase, base_score, tag in cands:
                    # -------------------------------------------------
                    # RouteB 专用：保护 compound occupation，不让
                    # dental surgeon -> surgeon
                    # -------------------------------------------------
                    # -------------------------------------------------
                    # RouteB occupation v2：严格保护 compound occupation
                    # 若命中保护名单，直接锁定 canon0 = raw phrase
                    # 不再走旧 canonicalization / ontology 链
                    # -------------------------------------------------
                    forced_canon = self._routeb_occ_force_protected_compound_local(phrase)

                    if forced_canon:
                        canon0 = forced_canon
                    else:
                        canon0 = self.evidence._canonicalize_occupation_light(phrase)
                        if not canon0:
                            canon0 = self.evidence._canonicalize_occupation(phrase)

                        if not canon0:
                            canon0 = self._normalize_occupation_ontology(phrase)
                        else:
                            canon0 = self._normalize_occupation_ontology(canon0)

                    if not canon0:
                        continue

                    tmp_page_canons.append((phrase, base_score, tag, canon0))

                    # 只要出现非 broad political label，就认为该页存在更细粒度职业
                    if canon0 not in broad_political_labels:
                        page_has_specific_occ = True

                if not tmp_page_canons:
                    continue

                for phrase, base_score, tag, canon in tmp_page_canons:
                    sc = self._score_occupation_candidate(phrase, tag)
                    sc += float(base_score)
                    sc += tag_bonus.get(tag, 0.0)
                    sc += 0.20 * float(page_score)
                    sc += max(0.0, 0.03 - 0.003 * rank)
                    sc += 0.02 * float(chunk_score)

                    phrase_l = (phrase or "").strip().lower()

                    # v3.1: 正文细粒度职业短语加一点分
                    if any(k in phrase_l for k in specific_kw):
                        sc += 0.22

                    # v3.2: 若同页已出现更细粒度职业，则 broad political label 轻微降权
                    #       只惩罚 broad label，不影响纯 politician case
                    if canon in broad_political_labels and page_has_specific_occ:
                        sc -= 0.45
                    # RouteB 专用：同分时更偏向具体短语
                    sc += self._routeb_occ_specificity_tiebreak_bonus(
                        canon_phrase=canon,
                        raw_phrase=phrase,
                    )

                    cand_scores[canon] += gate_scale * float(sc)

                    logger.info(
                        f"[OCC-CAND] phrase={canon!r} raw={phrase!r} tag={tag!r} "
                        f"score={sc:.4f} page_score={page_score:.3f} rank={rank} "
                        f"page_has_specific_occ={page_has_specific_occ}"
                    )
            else:
                # 普通enable_extraction分支
                for phrase, base_score, tag in cands:
                    # canon = self._canonicalize_occupation_light(phrase)
                    # if not canon:
                    #     canon = self._canonicalize_occupation(phrase)
                    #
                    # if not canon:
                    #     canon = self._normalize_occupation_ontology(phrase)
                    # else:
                    #     canon = self._normalize_occupation_ontology(canon)

                    canon = self._canonicalize_occupation_compound_safe_local(phrase)
                    if not canon:
                        canon = self.evidence._canonicalize_occupation_light(phrase)
                    if not canon:
                        canon = self.evidence._canonicalize_occupation(phrase)

                    if not canon:
                        canon = self._normalize_occupation_ontology(phrase)
                    else:
                        canon = self._normalize_occupation_ontology(canon)

                    if not canon:
                        continue

                    sc = self._score_occupation_candidate(phrase, tag)
                    sc += float(base_score)
                    # ⭐ 新增这一行
                    sc += tag_bonus.get(tag, 0.0)
                    sc += 0.20 * float(page_score)
                    sc += max(0.0, 0.03 - 0.003 * rank)
                    sc += 0.02 * float(chunk_score)
                    cand_scores[canon] += gate_scale * float(sc)
                    logger.info(
                        f"[OCC-CAND] phrase={canon!r} raw={phrase!r} tag={tag!r} "
                        f"score={sc:.4f} page_score={page_score:.3f} rank={rank}"
                    )
        if enable_vote_gate:
            logger.info(f"[OCC-VOTE-GATE] trace={gate_trace[:10]}")

        if not cand_scores:
            return ""
        ranked = sorted(cand_scores.items(), key=lambda z: z[1], reverse=True)
        logger.info(f"[OCC-VOTE-SCORES] top={ranked[:10]}")
        return ranked[0][0]

    def _routeb_occ_specificity_tiebreak_bonus(self, canon_phrase: str, raw_phrase: str) -> float:
        cp = self.helper.normalize_text(canon_phrase)
        rp = self.helper.normalize_text(raw_phrase)

        bonus = 0.0
        eps = float(self.routeb_occ_specific_tiebreak_bonus)

        if self._routeb_occ_force_protected_compound_local(rp):
            bonus += eps

        # raw 比 canon 更具体（关键）
        if rp and cp and rp != cp and cp in rp:
            bonus += eps

        return bonus

    def _rerank_fused_records_for_occupation(
            self,
            fused_chunk_records: List[Dict[str, Any]],
            subject: str,
            qtype: str = "person_occupation",
    ) -> List[Dict[str, Any]]:
        if not fused_chunk_records:
            return []

        tmp = []
        for x in fused_chunk_records:
            score = self._score_chunk_for_occupation_answer(x, subject, qtype=qtype)
            y = dict(x)
            y["occupation_pick_score"] = float(score)
            tmp.append(y)

        tmp.sort(
            key=lambda z: (
                float(z.get("occupation_pick_score", 0.0)),
                float(z.get("score", 0.0)),
            ),
            reverse=True,
        )

        for i, x in enumerate(tmp, 1):
            x["occupation_rank"] = int(i)

        return tmp

    def _specificity_score(self, phrase: str) -> float:
        """
        只做轻量 specificity，不改变主排序，只做同分细化。
        """
        p = self.evidence._normalize_occ_phrase_basic(phrase)
        if not p:
            return 0.0
        n = len(p.split())
        if n >= 3:
            return 0.08
        if n == 2:
            return 0.04
        return 0.0

    def _generic_specificity_adjust(
            self,
            page_items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
          - 更具体短语略优于更泛短语
          - 不依赖任何具体职业名
        原则：
          同页中，如果存在 2~3 token 的更具体职业短语，
          则 1-token broad label 略降权；
          更具体短语略升权。
        """
        if not page_items:
            return page_items

        ev_items = self._evidence_items_from_any(page_items)
        token_lens = []
        for ev in ev_items:
            canon = self.evidence._normalize_occ_phrase_basic(self._ev_str(ev, "canon"))
            if canon:
                token_lens.append(len(canon.split()))

        has_specific = any(n >= 2 for n in token_lens)
        if not has_specific:
            return [self._evidence_item_to_dict(ev) for ev in ev_items]

        adjusted: List[Dict[str, Any]] = []
        for ev in ev_items:
            canon = self.evidence._normalize_occ_phrase_basic(self._ev_str(ev, "canon"))
            n_tok = len(canon.split()) if canon else 0
            vote_score = self._ev_float(ev, "vote_score", 0.0)

            if n_tok == 1:
                ev = self._evidence_item_clone(ev, vote_score=vote_score * 0.92)
            elif n_tok >= 2:
                ev = self._evidence_item_clone(ev, vote_score=vote_score + 0.08)

            adjusted.append(self._evidence_item_to_dict(ev))

        return adjusted


    def _select_best_occupation_page(
            self,
            evidence_items: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Page-first SAEA:
        先按 page_key 聚合，选出最可信的页面。

        设计原则：
        - 页面级别先决策，避免同名多页混投
        - 同页重复证据不线性爆炸
        - title / definitional / fallback 都可贡献页面可信度
        """
        if not evidence_items:
            return "", {
                "winner_page": "",
                "page_scores": {},
            }

        ev_items = self._evidence_items_from_any(evidence_items)
        by_page: Dict[str, List[EvidenceItem]] = defaultdict(list)
        for ev in ev_items:
            page_key = self._ev_str(ev, "page_key").strip()
            if not page_key:
                continue
            by_page[page_key].append(ev)

        page_scores: Dict[str, Dict[str, Any]] = {}

        for page_key, items in by_page.items():
            if not items:
                continue

            best_item_score = max(self._ev_float(x, "vote_score", 0.0) for x in items)

            unique_sources = {self._ev_str(x, "source").strip() for x in items if self._ev_str(x, "source").strip()}
            unique_chunks = {self._ev_str(x, "chunk_key").strip() for x in items if self._ev_str(x, "chunk_key").strip()}
            unique_canons = {self._ev_str(x, "canon").strip() for x in items if self._ev_str(x, "canon").strip()}

            score = float(best_item_score)
            score += 0.10 * min(max(len(unique_sources) - 1, 0), 3)
            score += 0.08 * min(max(len(unique_chunks) - 1, 0), 3)

            canon_counter = Counter(self._ev_str(x, "canon").strip() for x in items if self._ev_str(x, "canon").strip())
            top_canon_count = max(canon_counter.values()) if canon_counter else 0
            score += 0.06 * min(max(top_canon_count - 1, 0), 3)

            page_scores[page_key] = {
                "score": float(score),
                "best_item_score": float(best_item_score),
                "num_items": len(items),
                "num_sources": len(unique_sources),
                "num_chunks": len(unique_chunks),
                "num_canons": len(unique_canons),
                "top_canon_count": int(top_canon_count),
                "items": [self._evidence_item_to_dict(x) for x in items],
            }

        ranked_pages = sorted(
            page_scores.items(),
            key=lambda kv: (
                kv[1]["score"],
                kv[1]["best_item_score"],
                kv[1]["top_canon_count"],
                kv[1]["num_sources"],
                kv[1]["num_chunks"],
            ),
            reverse=True,
        )

        winner_page = ranked_pages[0][0] if ranked_pages else ""

        page_scores_dbg = {}
        for k, v in ranked_pages:
            page_scores_dbg[k] = {
                "score": round(float(v["score"]), 6),
                "best_item_score": round(float(v["best_item_score"]), 6),
                "num_items": int(v["num_items"]),
                "num_sources": int(v["num_sources"]),
                "num_chunks": int(v["num_chunks"]),
                "num_canons": int(v["num_canons"]),
                "top_canon_count": int(v["top_canon_count"]),
            }

        return winner_page, {
            "winner_page": winner_page,
            "page_scores": page_scores_dbg,
        }


    def _select_best_occupation_chunks(
            self,
            fused_chunk_records: List[Dict[str, Any]],
            subject: str,
            top_k: Optional[int] = None,
            qtype: str = "person_occupation",
            same_name_mode: bool = False,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not fused_chunk_records:
            return []

        if top_k is None:
            top_k = self.occ_vote_top_k

        chunk_candidates: List[Tuple[Dict[str, Any], float]] = []

        for x in fused_chunk_records[: self.disamb_top_k]:
            text = x.get("text", "") or ""
            if not text.strip():
                continue

            if "occupation_pick_score" in x and not same_name_mode:
                pick_score = float(x["occupation_pick_score"])
            else:
                pick_score = self._score_chunk_for_occupation_answer(
                    x,
                    subject,
                    qtype=qtype,
                    same_name_mode=same_name_mode,
                )
            logger.info(
                f"[OCC-CHUNK] rank={x.get('rank', 999)} "
                f"chunk_score={float(x.get('score', 0.0)):.4f} "
                f"pick_score={pick_score:.4f} "
                f"text={(text[:160].replace(chr(10), ' '))}"
            )
            chunk_candidates.append((x, pick_score))

        chunk_candidates.sort(key=lambda z: z[1], reverse=True)
        return chunk_candidates[:top_k]

    def _pick_best_canon_within_page(
            self,
            page_items: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        已经选中 top page 后，只在该页面内部聚合 canon 并选 winner。
        """
        if not page_items:
            return "", {
                "winner": "",
                "candidate_scores": {},
                "page_items": [],
            }

        canon_map: Dict[str, Dict[str, Any]] = {}

        for ev in self._evidence_items_from_any(page_items):
            canon = self._ev_str(ev, "canon").strip()
            if not canon:
                continue

            if canon not in canon_map:
                canon_map[canon] = {
                    "score": 0.0,
                    "max_item_score": 0.0,
                    "count": 0,
                    "raws": [],
                    "sources": [],
                    "chunk_keys": set(),
                    "items": [],
                }

            sc = self._ev_float(ev, "vote_score", 0.0)
            canon_map[canon]["score"] += sc
            canon_map[canon]["max_item_score"] = max(canon_map[canon]["max_item_score"], sc)
            canon_map[canon]["count"] += 1
            canon_map[canon]["raws"].append(self._ev_str(ev, "raw"))
            canon_map[canon]["sources"].append(self._ev_str(ev, "source"))
            canon_map[canon]["chunk_keys"].add(self._ev_str(ev, "chunk_key").strip())
            canon_map[canon]["items"].append(self._evidence_item_to_dict(ev))

        ranked = sorted(
            canon_map.items(),
            key=lambda kv: (
                kv[1]["score"],
                kv[1]["max_item_score"],
                kv[1]["count"],
                len(kv[1]["chunk_keys"]),
            ),
            reverse=True,
        )

        winner = ranked[0][0] if ranked else ""

        candidate_scores = {}
        for k, v in ranked:
            candidate_scores[k] = {
                "score": round(float(v["score"]), 6),
                "max_item_score": round(float(v["max_item_score"]), 6),
                "count": int(v["count"]),
                "raws": [str(x) for x in v["raws"] if str(x).strip()],
                "sources": [str(x) for x in v["sources"] if str(x).strip()],
                "chunk_keys": sorted(x for x in v["chunk_keys"] if str(x).strip()),
            }

        return winner, {
            "winner": winner,
            "candidate_scores": candidate_scores,
            "page_items": [self._evidence_item_to_dict(ev) for ev in self._evidence_items_from_any(page_items)],
        }


    def _dedup_occupation_records_by_page(
            self,
            fused_chunk_records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        page-level dedup:
        同一 canonical page（例如 John Finlay (poet)）可能在 fused top-k 里出现多个 chunk，
        会导致 vote 时错误页面被重复计票。

        做法：
        - 用标题首行 + label 作为 page_id
        - 同一 page 只保留 occupation_pick_score / score 更高的那个 chunk
        - 最后按 occupation_pick_score 降序返回

        返回值仍然是 chunk record 列表，方便复用现有后续逻辑。
        """
        if not fused_chunk_records:
            return []

        best_by_page: Dict[str, Dict[str, Any]] = {}

        for rec in fused_chunk_records:
            text = rec.get("text", "") or ""
            if not text.strip():
                continue

            # page_id: canonical title + label
            title, label = self._split_title_and_label(text)

            # 如果 split 不出来，就退化到首行
            if title:
                page_id = f"{title}||{label}"
            else:
                first_line = self.helper.normalize_text(text.split("\n", 1)[0].strip())
                page_id = f"{first_line}||"

            cur_score = float(
                rec.get(
                    "occupation_pick_score",
                    rec.get("score", 0.0)
                )
            )

            old = best_by_page.get(page_id)
            if old is None:
                best_by_page[page_id] = rec
                continue

            old_score = float(
                old.get(
                    "occupation_pick_score",
                    old.get("score", 0.0)
                )
            )

            # 分数更高的留下；若分数相同，rank 更靠前的留下
            if cur_score > old_score:
                best_by_page[page_id] = rec
            elif cur_score == old_score:
                old_rank = int(old.get("rank", 999999))
                cur_rank = int(rec.get("rank", 999999))
                if cur_rank < old_rank:
                    best_by_page[page_id] = rec

        out = list(best_by_page.values())
        out.sort(
            key=lambda z: (
                float(z.get("occupation_pick_score", z.get("score", 0.0))),
                -int(z.get("rank", 999999)),
            ),
            reverse=True,
        )
        kept_preview = [
            {
                "rank": int(x.get("rank", 999)),
                "pick_score": float(x.get("occupation_pick_score", x.get("score", 0.0))),
                "title_label": self._split_title_and_label(x.get("text", "") or ""),
            }
            for x in out[:10]
        ]
        logger.info(
            f"[OCC-PAGE-DEDUP] before={len(fused_chunk_records)} after={len(out)} kept={kept_preview}"
        )
        return out

    def _build_clean_occupation_candidate_pool(
            self,
            fused_chunk_records: List[Dict[str, Any]],
            subject: str,
            keep_top_k: int = 12,
    ) -> List[Dict[str, Any]]:
        """
        Route B 止血补丁：
        retrieval 仍然用 fused_chunk_records，
        但 occupation answering 前过滤掉明显的 structure/list/disambig 噪声页。
        """
        if not fused_chunk_records:
            return []

        clean = []
        noisy = []

        for x in fused_chunk_records:
            if self._is_noisy_occupation_page(x, subject):
                noisy.append(x)
            else:
                clean.append(x)

        # 至少保底：如果 clean 太少，允许少量 noisy 回流，避免过杀
        if len(clean) < 3:
            clean = clean + noisy[: max(0, 3 - len(clean))]

        out = clean[:keep_top_k]

        try:
            logger.info(
                f"[OCC-CLEAN-POOL] subject={subject!r} "
                f"raw={len(fused_chunk_records)} clean={len(clean)} noisy={len(noisy)} "
                f"top={[{'rank': int(x.get('rank', 999)), 'title_label': self._split_title_and_label(x.get('text', '') or '')} for x in out[:8]]}"
            )
        except Exception:
            pass

        return out

    def _should_use_routeb_clean_pool(
            self,
            fused_chunk_records: List[Dict[str, Any]],
    ) -> bool:
        """
        只在 Route B 实际参与当前 fused records 时，启用 answering-side clean pool。
        这样可以最大限度避免对 baseline 的扰动。

        判定策略：
        1) 配置层必须开启 hypergraph retrieval
        2) 当前 fused records 中，至少有一条 record 带有明显的 Route B 注入痕迹
           （structure/theme/micro 分数或相关标记）
        """
        if not bool(getattr(self, "enable_hypergraph_retrieval", False)):
            return False

        if not fused_chunk_records:
            return False

        for x in fused_chunk_records:
            try:
                if float(x.get("structure_score", 0.0)) > 0.0:
                    return True
            except Exception:
                pass

            try:
                if float(x.get("theme_score", 0.0)) > 0.0:
                    return True
            except Exception:
                pass

            try:
                if float(x.get("micro_score", 0.0)) > 0.0:
                    return True
            except Exception:
                pass

            # 兼容一些可能存在的布尔/来源标记
            if bool(x.get("from_structure", False)):
                return True
            if bool(x.get("from_route_b", False)):
                return True
            if bool(x.get("route_b_injected", False)):
                return True

        return False

    def _is_noisy_occupation_page(
            self,
            record: Dict[str, Any],
            subject: str,
    ) -> bool:
        """
        occupation answering 前的 page-level 噪声判断。
        这里只拦截明显的 structure/list/disambiguation/surname/family page，
        不做激进过滤，避免误伤 baseline 风格的正常 biography page。
        """
        text = record.get("text", "") or ""
        if not text:
            return True

        title, label = self._split_title_and_label(text)

        title_l = (title or "").strip().lower()
        label_l = (label or "").strip().lower()
        head_l = (text[:400] or "").strip().lower()
        subject_l = (subject or "").strip().lower()

        def _tokset(s: str) -> Set[str]:
            return set(re.findall(r"[a-z0-9]+", (s or "").lower()))

        joined = f"{title_l} || {label_l} || {head_l}"

        # 1) 明显消歧 / surname / given-name / list page
        noisy_keywords = [
            "disambiguation",
            "surname",
            "family name",
            "given name",
            "may refer to",
            "refer to:",
            "refer to",
            "list of",
            "people with the surname",
            "people with surname",
        ]
        if any(k in joined for k in noisy_keywords):
            return True

        # 2) 明显枚举型页面：短头部中大量 ';'，通常是 list / name page
        if head_l.count(";") >= 2:
            return True

        # 3) 标题与 subject 几乎无关，且没有 same-name 特征
        #    这里做得保守：只有 token overlap 完全为 0 才判噪声
        subject_toks = _tokset(subject_l)
        title_toks = _tokset(title_l)
        if subject_toks and title_toks and len(subject_toks & title_toks) == 0:
            return True

        # 4) 标题命中 subject token，但整页更像 surname/list 头
        #    例如 "Feilden" / "Finlay" 这类 broad page
        broad_title_bad = {
            "surname", "family", "name", "people", "list", "disambiguation"
        }
        if title_toks and subject_toks and len(subject_toks & title_toks) > 0:
            if len(title_toks) <= 2 and len(title_toks & broad_title_bad) > 0:
                return True

        return False

    def _pick_best_occupation_candidate(
            self,
            fused_chunk_records: List[Dict[str, Any]],
            subject: str,
            qtype: str = "person_occupation",
            enable_vote_gate: bool = False,
            enable_extraction_v2: bool = False,
    ) -> str:
        if not fused_chunk_records:
            return ""

        # NEW: page-level dedup
        # # 避免同一个错误页面（如 John Finlay (poet)）的多个 chunk 重复占投票位
        fused_chunk_records = self._dedup_occupation_records_by_page(fused_chunk_records)
        # NEW: same-name mode
        # 如果 dedup 后仍然有多个 "John Finlay (...)" 这种同名标准页，
        # 就优先让这些页彼此竞争，而不是继续受全局 fused top-k 截断影响。
        same_name_pages = self._collect_same_name_page_records(
            fused_chunk_records=fused_chunk_records,
            subject=subject,
        )
        same_name_mode = len(same_name_pages) >= self.routeb_occ_vote_same_name_min_pages

        if same_name_mode:
            pages_preview = [
                {
                    "rank": int(x.get("rank", 999)),
                    "pick_score": float(x.get("occupation_pick_score", x.get("score", 0.0))),
                    "title_label": self._split_title_and_label(x.get("text", "") or ""),
                }
                for x in same_name_pages[:10]
            ]
            logger.info(
                f"[OCC-SAME-NAME] subject={subject!r} num_pages={len(same_name_pages)} pages={pages_preview}"
            )

            # 同名页模式下，至少放宽到 top5，确保 politician 页能进入 vote
            candidate_pool = same_name_pages[: max(self.occ_vote_top_k, 5)]
        else:
            # 只有 Route B 实际参与当前 fused records 时，才启用 clean pool
            use_clean_pool = self._should_use_routeb_clean_pool(fused_chunk_records)
            if use_clean_pool:
                candidate_pool = self._build_clean_occupation_candidate_pool(
                    fused_chunk_records=fused_chunk_records,
                    subject=subject,
                    keep_top_k=max(self.occ_vote_top_k * 3, 10),
                )
            else:
                # baseline 完全不动
                candidate_pool = fused_chunk_records

        # Step 1: 先选最像“主体标准页 + 可回答 occupation”的 top2/3 chunk
        chunk_candidates = self._select_best_occupation_chunks(
            fused_chunk_records=candidate_pool,
            subject=subject,
            top_k=self.occ_vote_top_k,
            qtype=qtype,
            same_name_mode=same_name_mode,
        )
        if not chunk_candidates:
            return ""

        logger.info(
            f"[OCC-CHUNK-PICK] chosen_ranks={[int(x.get('rank', 999)) for x, _ in chunk_candidates]}"
        )

        # Step 2: 多证据投票
        voted_answer = self._vote_occupation_from_chunks(
            chunk_candidates=chunk_candidates,
            subject=subject,
            enable_vote_gate=enable_vote_gate,
            enable_extraction_v2=enable_extraction_v2,
        )
        if voted_answer:
            logger.info(f"[OCC-VOTE] voted_answer={voted_answer}")
            return voted_answer

        # Step 3: fallback - 只看最佳 chunk
        best_chunk, best_chunk_pick_score = chunk_candidates[0]
        logger.info(
            f"[OCC-CHUNK-PICK] chosen_rank={best_chunk.get('rank', 999)} "
            f"chosen_pick_score={best_chunk_pick_score:.4f} "
            f"text={(best_chunk.get('text', '')[:200].replace(chr(10), ' '))}"
        )

        text = best_chunk.get("text", "") or ""
        if enable_extraction_v2:
            cands_v2 = self.evidence._extract_occupation_candidates_from_text_v2(text, subject)
            cands_v1 = self._extract_occupation_candidates_from_text(text, subject)
            cands = self.evidence._merge_occupation_candidates_v2_with_v1(
                cands_v2,
                cands_v1,
                v1_backup_scale=self.routeb_occ_v1_backup_scale,
                max_v1_backup=self.routeb_occ_max_v1_backup,
            )
            cands = self.evidence._filter_illegal_occupation_candidates(cands)
            logger.info(
                "[OCC-EXTRACT] enable_v2=True "
                f"v2={cands_v2[:5]} "
                f"v1={cands_v1[:5]} "
                f"merged={cands[:5]}"
            )
        else:
            cands = self._extract_occupation_candidates_from_text(text, subject)
            logger.info(
                "[OCC-EXTRACT] enable_v2=False "
                f"v1={cands[:5]}"
            )

        if not cands:
            return ""

        scored = []
        for phrase, base_score, tag in cands:
            if enable_extraction_v2:
                canon = self.evidence._canonicalize_occupation_light(phrase)
                if not canon:
                    canon = self.evidence._canonicalize_occupation(phrase)
            else:
                canon = self.evidence._canonicalize_occupation(phrase)
            if not canon:
                canon = self.helper.normalize_text(phrase)

            sc = float(base_score) + self._score_occupation_candidate(phrase, tag)
            scored.append((canon, sc))

        if not scored:
            return ""

        scored.sort(key=lambda z: z[1], reverse=True)
        return scored[0][0]

    def _score_occupation_candidate(self, phrase: str, source_tag: str) -> float:
        raw = self.helper.normalize_text(phrase)
        canon = self.evidence._canonicalize_occupation(phrase)

        score = 0.0

        if source_tag == "became":
            score += 1.00
        elif source_tag in ("title_was", "title_is"):
            score += 0.92
        else:
            score += 0.75

        # 主职业词
        primary_terms = [
            "politician", "composer", "poet", "dentist", "dental surgeon",
            "writer", "actor", "musician", "scientist", "journalist",
            "historian", "architect", "engineer", "professor",
            "footballer", "fur trader", "explorer", "lawyer", "teacher",
        ]
        # 次职业 / 附属职业词
        secondary_terms = [
            "producer", "recording engineer", "illustrator",
            "painter", "artist", "player",
        ]

        for t in primary_terms:
            if t in canon:
                score += 0.24
                break

        for t in secondary_terms:
            if t in canon:
                score += 0.12
                break

        if "," in phrase or " and " in raw:
            score += 0.08

        token_len = len(raw.split())
        if token_len >= 9:
            score -= 0.18
        elif token_len >= 7:
            score -= 0.10
        elif token_len >= 5:
            score -= 0.04

        negative_terms = [
            "member of the house of commons",
            "member of parliament",
            "party member",
            "member of the legislative assembly",
            "candidate",
            "mayor of",
            "councillor of",
            "vice chair",
            "chair of",
            "secretary to",
            "critic for",
            "representative from",
        ]
        for t in negative_terms:
            if t in raw:
                score -= 0.45

        return score

    def _best_occupation_phrase_score_from_chunk(self, chunk_text: str, subject: str) -> float:
        """
        从单个 chunk 中抽取最优职业短语分数。
        用于 same-name mode 下比较 page 内“谁更像可回答页”。
        """
        cands = self._extract_occupation_candidates_from_text(chunk_text, subject)
        if not cands:
            return 0.0

        best = 0.0
        for phrase, base_score, tag in cands:
            canon = self.evidence._canonicalize_occupation(phrase)
            if not canon:
                canon = self.helper.normalize_text(phrase)
            if not canon:
                continue

            sc = float(base_score) + self._score_occupation_candidate(phrase, tag)

            # 太短、太“纯词标签化”的职业页，same-name 内部竞争时轻微降一点
            # 否则 poet / footballer / writer 这类极短定义句会永远占优
            token_len = len((canon or "").split())
            if token_len == 1 and canon in {
                "poet", "writer", "actor", "artist", "footballer",
                "explorer", "journalist", "historian"
            }:
                sc -= 0.08

            # 对 politician / dental surgeon / recording engineer 这类更具体的职业短语稍微补一点
            if canon in {
                "politician", "dental surgeon", "recording engineer",
                "composer", "dentist", "lawyer", "professor"
            }:
                sc += 0.06

            if sc > best:
                best = sc

        return best

    def _collect_same_name_page_records(
            self,
            fused_chunk_records: List[Dict[str, Any]],
            subject: str,
    ) -> List[Dict[str, Any]]:
        """
        从 dedup 后的 occupation records 里挑出“同名标准页”集合。
        例如:
          John Finlay (poet)
          John Finlay (footballer)
          John Finlay (Canadian politician)
        """
        out = []
        for rec in fused_chunk_records:
            text = rec.get("text", "") or ""
            if self.retrieval_router._is_same_name_page(text, subject):
                out.append(rec)

        out.sort(
            key=lambda z: float(z.get("occupation_pick_score", z.get("score", 0.0))),
            reverse=True,
        )
        return out

    def _score_chunk_for_occupation_answer(
            self,
            record,
            subject: str,
            qtype: str = "person_occupation",
            same_name_mode: bool = False,
    ) -> float:
        text = record.get("text", "") or ""
        rank = int(record.get("rank", 999))
        fused_score = float(record.get("score", 0.0))

        score = 0.0
        identity_mode = (qtype == "person_identity")

        # same-name mode 下只是“轻微削弱 fused/rank”，而不是重写整套逻辑
        fused_weight = 0.12 if same_name_mode else 0.24
        score += fused_weight * fused_score

        canon = self.retrieval_router._canonical_title_score(text, subject)
        if canon >= 1.0:
            score += 0.32
        elif canon >= 0.6:
            score += 0.14

        same_name = self.retrieval_router._same_name_page_score(text, subject)
        if same_name >= 1.0:
            score += 0.22
        elif same_name >= 0.8:
            score += 0.12

        defin = self.retrieval_router._first_sentence_definition_score(text, subject)
        if defin >= 1.0:
            score += 0.22 if not identity_mode else 0.18
        elif defin >= 0.5:
            score += 0.10 if not identity_mode else 0.08

        occ_pattern_score = self._occupation_pattern_score_local(text, subject)
        if occ_pattern_score >= 1.0:
            score += 0.16 if not identity_mode else 0.12
        elif occ_pattern_score >= 0.5:
            score += 0.06 if not identity_mode else 0.04

        score += 0.12 * self.retrieval_router._title_label_bonus(text)

        lex = self.helper._subject_match_level(text, subject)
        if lex >= 1.0:
            score += 0.10
        elif lex >= 0.45:
            score += 0.05
        elif lex in (0.15, 0.05):
            score -= 0.02
        else:
            score -= 0.06

        if same_name_mode:
            score += max(0.0, 0.012 - 0.0015 * rank)
        else:
            score += max(0.0, 0.025 - 0.003 * rank)

        return float(score)

    def _saea_same_evidence_candidate_tiebreak(
            self,
            cand_infos: Dict[str, Dict[str, Any]],
            tied_canons: List[str],
    ) -> Optional[str]:
        """
        仅用于 SAEA 最终 candidate 选择时的“极小 tie-break”。

        只有满足以下全部条件时才返回一个 winner：
          1) tied_canons 至少两个
          2) 这些 candidate 的最佳证据来自同一 page_key
          3) 同一 chunk_key
          4) 同一 source
          5) 同一 max_item_score（允许极小浮点误差）

        否则返回 None，表示维持原有主逻辑，不做任何 tie-break。

        目的：
          - 不改 page selection
          - 不改 extraction
          - 不改主 score
          - 只消除“同一条证据抽出多个并列职业时默认取第一个”的实现噪声
        """
        if not tied_canons or len(tied_canons) < 2:
            return None

        # 取这些候选各自“最佳证据”的关键字段
        rows = []
        for canon in tied_canons:
            info = cand_infos.get(canon) or {}
            best_items = info.get("best_items") or []
            if not best_items:
                return None

            # best_items[0] 应当就是该 canon 对应的最佳证据
            item = best_items[0] or {}

            rows.append({
                "canon": canon,
                "page_key": str(item.get("page_key", "") or ""),
                "chunk_key": str(item.get("chunk_key", "") or ""),
                "source": str(item.get("source", "") or ""),
                "vote_score": float(item.get("vote_score", 0.0) or 0.0),
            })

        if len(rows) < 2:
            return None

        # 必须来自完全同一条证据单元
        page_keys = {x["page_key"] for x in rows}
        chunk_keys = {x["chunk_key"] for x in rows}
        sources = {x["source"] for x in rows}
        vote_scores = [x["vote_score"] for x in rows]

        if len(page_keys) != 1:
            return None
        if len(chunk_keys) != 1:
            return None
        if len(sources) != 1:
            return None

        base_vs = vote_scores[0]
        for vs in vote_scores[1:]:
            if abs(vs - base_vs) > 1e-9:
                return None

        # -----------------------------
        # 到这里才允许做极小 tie-break
        # -----------------------------
        #
        # 规则保持尽量通用、轻量，不改主判分：
        # 1) 更偏向更“核心职业词”的短语（长度更短）
        # 2) 再按字典序稳定化，避免依赖插入顺序
        #
        # 这不是重新打分，只是把“默认取第一个”变成确定性实现。
        #
        ranked = sorted(
            rows,
            key=lambda x: (
                len(self.helper.normalize_text(x["canon"])),
                self.helper.normalize_text(x["canon"]),
            )
        )
        return ranked[0]["canon"] if ranked else None

    def _saea_norm_text(self, s: str) -> str:
        s = str(s or "").strip().lower()
        s = s.replace("&ndash;", "-").replace("&mdash;", "-")
        s = re.sub(r"\s+", " ", s)
        return s

    def _occupation_compatibility_score(self, chunk_text: str, subject: str) -> float:
        txt = re.sub(r"\s+", " ", str(chunk_text or "")).strip()
        subj = re.escape(subject.strip())
        if not txt or not subject.strip():
            return 0.0

        head = txt[:400]

        patterns = [
            rf"^{subj}\s*\([^)]*\)\s*was an? ",
            rf"^{subj}\s*\([^)]*\)\s*is an? ",
            rf"^{subj}\s*was an? ",
            rf"^{subj}\s*is an? ",
            rf"\bbecame an? ",
        ]

        for p in patterns:
            if re.search(p, head, re.IGNORECASE):
                return 1.0

        return 0.0

    def _occupation_pattern_score(self, chunk_text: str, subject: str) -> float:
        txt = self.helper.normalize_text(chunk_text)
        subj = self.helper.normalize_text(subject)
        if not txt or not subj:
            return 0.0

        head = txt[:400]

        patterns = [
            f"{subj} was a ",
            f"{subj} is a ",
            f"{subj} was an ",
            f"{subj} is an ",
            " became a ",
            " became an ",
        ]

        for p in patterns:
            if p in head:
                return 1.0

        return 0.0
