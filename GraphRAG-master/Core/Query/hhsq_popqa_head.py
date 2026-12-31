# PopQA 专用 head：统一处理 occupation / identity / relation / attribute 题型。
import re
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

from Core.Query.hhs_helper import HhsHelper


class HhsPopQAHead:
    def __init__(
        self,
        *,
        parent=None,
        helper=None,
        question_parser=None,
        rerank_for_occupation=None,
        answer_occupation_with_saea=None,
        pick_best_occupation_candidate=None,
        aggregate_identity=None,
        routeb_enable_saea: bool = True,
        ea_top_k_chunks: int = 8,
    ):
        self.parent = parent
        self.helper = helper or HhsHelper()
        self.question_parser = question_parser
        self.rerank_for_occupation = rerank_for_occupation
        self.answer_occupation_with_saea = answer_occupation_with_saea
        self.pick_best_occupation_candidate = pick_best_occupation_candidate
        self.aggregate_identity = aggregate_identity
        self.routeb_enable_saea = bool(routeb_enable_saea)
        self.ea_top_k_chunks = int(ea_top_k_chunks or 8)

    def supported_qtypes(self) -> Set[str]:
        return {
            'person_occupation', 'person_identity', 'birth_place_city', 'location_country',
            'genre', 'sport', 'religion', 'nationality', 'language', 'notable_for',
            'capital', 'capital_of_reverse', 'type',
            'relation_author', 'relation_director', 'relation_composer',
            'relation_screenwriter', 'relation_producer', 'relation_father',
            'relation_mother', 'relation_spouse',
        }

    def qtype_family(self, qtype: str) -> str:
        q = self.helper.normalize_text(qtype)
        if q in {'person_occupation', 'person_identity'}:
            return 'person_core'
        if q.startswith('relation_'):
            return 'person_relation' if q in {'relation_father', 'relation_mother', 'relation_spouse'} else 'work_relation'
        if q in {'birth_place_city', 'location_country', 'capital', 'capital_of_reverse'}:
            return 'location_attr'
        if q in {'genre', 'sport', 'religion', 'nationality', 'language', 'notable_for', 'type'}:
            return 'label_attr'
        return 'other'

    def relation_specs(self) -> Dict[str, Dict[str, Any]]:
        return {
            'relation_author': {
                'kind': 'person_name',
                'keywords': ['author', 'written by', 'writer'],
                'patterns': [
                    (r'author\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                    (r'written by\s+([^.;\n]{2,120})', 1.05),
                    (r'([^.;\n]{2,120})\s+is the author of', 0.95),
                ],
            },
            'relation_director': {
                'kind': 'person_name',
                'keywords': ['director', 'directed by', 'film by'],
                'patterns': [
                    (r'directed by\s+([^.;\n]{2,120})', 1.10),
                    (r'director(?:s)?\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.08),
                    (r'([^.;\n]{2,120})\s+directed\s+', 0.92),
                ],
            },
            'relation_composer': {
                'kind': 'person_name',
                'keywords': ['composer', 'composed by', 'music by'],
                'patterns': [
                    (r'music by\s+([^.;\n]{2,120})', 1.10),
                    (r'composed by\s+([^.;\n]{2,120})', 1.05),
                    (r'composer(?:s)?\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.05),
                ],
            },
            'relation_screenwriter': {
                'kind': 'person_name',
                'keywords': ['screenwriter', 'screenplay by', 'script by', 'written by'],
                'patterns': [
                    (r'screenplay by\s+([^.;\n]{2,120})', 1.10),
                    (r'screenwriter(?:s)?\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.08),
                    (r'script by\s+([^.;\n]{2,120})', 1.02),
                    (r'written by\s+([^.;\n]{2,120})', 0.88),
                ],
            },
            'relation_producer': {
                'kind': 'person_name',
                'keywords': ['producer', 'produced by'],
                'patterns': [
                    (r'produced by\s+([^.;\n]{2,120})', 1.10),
                    (r'producer(?:s)?\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.08),
                ],
            },
            'relation_father': {
                'kind': 'person_name',
                'keywords': ['father', 'son of', 'daughter of'],
                'patterns': [
                    (r'father\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                    (r'son of\s+([^.;\n]{2,120})', 0.95),
                    (r'daughter of\s+([^.;\n]{2,120})', 0.95),
                ],
            },
            'relation_mother': {
                'kind': 'person_name',
                'keywords': ['mother', 'son of', 'daughter of'],
                'patterns': [
                    (r'mother\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                ],
            },
            'relation_spouse': {
                'kind': 'person_name',
                'keywords': ['spouse', 'married to', 'wife', 'husband'],
                'patterns': [
                    (r'spouse\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                    (r'married to\s+([^.;\n]{2,120})', 1.00),
                    (r'wife\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 0.98),
                    (r'husband\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 0.98),
                ],
            },
            'birth_place_city': {
                'kind': 'place_city',
                'keywords': ['born in', 'birth place', 'born at', 'native of'],
                'patterns': [
                    (r'born in\s+([^.;\n]{2,120})', 1.10),
                    (r'birth place\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.05),
                    (r'native of\s+([^.;\n]{2,120})', 0.92),
                    (r'hails? from\s+([^.;\n]{2,120})', 0.90),
                ],
            },
            'location_country': {
                'kind': 'place_country',
                'keywords': ['country', 'located in', 'is in', 'country of location'],
                'patterns': [
                    (r'country\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                    (r'country of (?:origin|location)\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.06),
                    (r'located in\s+([^.;\n]{2,120})', 0.98),
                    (r'is in\s+([^.;\n]{2,120})', 0.90),
                ],
            },
            'genre': {
                'kind': 'label',
                'keywords': ['genre'],
                'patterns': [(r'genre\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.12)],
            },
            'sport': {
                'kind': 'label',
                'keywords': ['sport', 'plays', 'player'],
                'patterns': [
                    (r'sport\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.10),
                    (r'plays?\s+([^.;\n]{2,80})', 0.82),
                ],
            },
            'religion': {
                'kind': 'label',
                'keywords': ['religion'],
                'patterns': [(r'religion\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.12)],
            },
            'nationality': {
                'kind': 'label',
                'keywords': ['nationality', 'citizenship', 'national'],
                'patterns': [
                    (r'nationality\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.12),
                    (r'citizenship\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.08),
                    (r'is\s+an?\s+([^.;\n]{2,80})', 0.58),
                ],
            },
            'language': {
                'kind': 'label',
                'keywords': ['language', 'spoken in', 'language of'],
                'patterns': [
                    (r'language\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.12),
                    (r'official language\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.08),
                    (r'spoken in\s+([^.;\n]{2,120})', 0.72),
                ],
            },
            'notable_for': {
                'kind': 'label',
                'keywords': ['known for', 'notable for', 'best known for'],
                'patterns': [
                    (r'(?:best\s+)?known for\s+([^.;\n]{2,160})', 1.14),
                    (r'notable for\s+([^.;\n]{2,160})', 1.10),
                    (r'is noted for\s+([^.;\n]{2,160})', 1.00),
                ],
            },
            'capital': {
                'kind': 'place_city',
                'keywords': ['capital', 'capital city', 'administrative center', 'county seat', 'chef-lieu', 'seat'],
                'patterns': [
                    (r'capital(?: city)?\s+of\s+[^.;\n]{1,80}?\s+is\s+([^.;\n]{2,120})', 1.10),
                    (r'(?:administrative centre|administrative center|county seat|seat|chef[- ]lieu)\s+of\s+[^.;\n]{1,80}?\s+is\s+([^.;\n]{2,120})', 1.08),
                    (r'capital\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.00),
                ],
            },
            'capital_of_reverse': {
                'kind': 'place_admin',
                'keywords': ['capital of', 'seat of', 'county seat of', 'chef-lieu of'],
                'patterns': [
                    (r'is the capital(?: city)? of\s+([^.;\n]{2,120})', 1.10),
                    (r'is the (?:administrative centre|administrative center|county seat|seat|chef[- ]lieu) of\s+([^.;\n]{2,120})', 1.08),
                    (r'capital of\s+([^.;\n]{2,120})', 0.96),
                ],
            },
            'type': {
                'kind': 'label',
                'keywords': ['type', 'kind of', 'class of'],
                'patterns': [
                    (r'(?:type|kind)\s+of\s+[^.;\n]{1,80}?\s+is\s+([^.;\n]{2,120})', 1.06),
                    (r'(?:type|kind)\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})', 1.00),
                ],
            },
        }

    def _cleanup_person_candidate(self, s: str) -> str:
        s = str(s or '').strip()
        if not s:
            return ''
        s = re.sub(r'\s+\((?:writer|director|composer|screenwriter|producer|father|mother|spouse|husband|wife)[^)]*\)$', '', s, flags=re.I)
        s = re.sub(r',\s*(?:who|which|that)\b.*$', '', s, flags=re.I)
        s = re.sub(r'\b(?:is|was)\s+(?:an?|the)\s+(?:author|director|composer|screenwriter|producer|father|mother|spouse|husband|wife)\b.*$', '', s, flags=re.I)
        s = re.sub(r'\b(?:author|director|composer|screenwriter|producer|father|mother|spouse|husband|wife)\s+of\b.*$', '', s, flags=re.I)
        s = re.sub(r'\s+(?:Jr\.?|Sr\.?|II|III|IV)$', '', s)
        return s.strip(' ,;:.-')

    def _trim_place_candidate(self, s: str, qtype: str) -> str:
        s = str(s or '').strip()
        if not s:
            return ''
        s = re.sub(r'\s*\[[^\]]+\]', '', s)
        s = re.sub(r'\s*\([^)]*\)', '', s)
        s = re.sub(r',\s*(?:which|that|where)\b.*$', '', s, flags=re.I)
        s = re.sub(r'\b(?:is|was)\s+(?:a|an|the)\b.*$', '', s, flags=re.I)
        s = s.strip(' ,;:.-')
        if qtype == 'location_country' and ',' in s:
            s = s.rsplit(',', 1)[-1].strip()
        elif qtype in {'birth_place_city', 'capital'} and ',' in s:
            s = s.split(',', 1)[0].strip()
        return s

    def normalize_candidate(self, raw: Any, qtype: str) -> str:
        s = str(raw or '').strip()
        if not s:
            return ''
        s = re.sub(r'\[[^\]]+\]', '', s)
        s = re.sub(r'<[^>]+>', '', s)
        s = s.strip(" \t\n\r\"'“”‘’()[]{}")
        s = re.sub(r'\s+', ' ', s).strip(' ,;:.-')
        q = self.helper.normalize_text(qtype)
        s = s.split(';', 1)[0].strip()
        if q.startswith('relation_'):
            s = self._cleanup_person_candidate(s)
        elif q in {'birth_place_city', 'capital', 'location_country', 'capital_of_reverse'}:
            s = self._trim_place_candidate(s, q)
        s = re.sub(r'^(?:the|a|an)\s+', '', s, flags=re.I).strip()
        bad = {'', 'unknown', 'n/a', 'none', 'yes', 'no', 'his', 'her', 'their', 'its'}
        if self.helper.normalize_text(s) in bad:
            return ''
        if len(s) > 96:
            return ''
        return s

    def split_candidate(self, raw: str, qtype: str) -> List[str]:
        s = str(raw or '').strip()
        if not s:
            return []
        if qtype.startswith('relation_'):
            parts = re.split(r'\s+and\s+|\s*&\s*|\s*/\s*|\s*,\s*(?=[A-Z])|\s+with\s+', s)
        elif qtype in {'genre', 'sport', 'religion', 'nationality', 'language', 'notable_for', 'type'}:
            parts = re.split(r'\s+or\s+|\s*/\s*|\s*,\s*', s)
        else:
            parts = [s]
        out = []
        for p in parts:
            p = self.normalize_candidate(p, qtype)
            if p:
                out.append(p)
        return out

    def canonicalize_candidate(self, cand: str, qtype: str) -> str:
        s = self.normalize_candidate(cand, qtype)
        if not s:
            return ''
        n = self.helper.normalize_text(s)
        if qtype == 'location_country':
            country_alias = {
                'usa': 'United States of America', 'us': 'United States of America',
                'u s a': 'United States of America', 'u s': 'United States of America',
                'united states': 'United States of America', 'republic of indonesia': 'Indonesia',
                'uk': 'United Kingdom', 'u k': 'United Kingdom', 'england': 'England',
            }
            return country_alias.get(n, s)
        if qtype == 'religion':
            religion_alias = {
                'christian': 'Christianity', 'catholic': 'Catholicism', 'muslim': 'Islam',
                'islamic': 'Islam', 'buddhist': 'Buddhism', 'hindu': 'Hinduism',
                'jewish': 'Judaism',
            }
            return religion_alias.get(n, s)
        if qtype == 'genre':
            genre_alias = {
                'jpop': 'J-pop', 'j pop': 'J-pop', 'jpops': 'J-pop',
                'cantopop': 'Cantopop', 'canto pop': 'Cantopop',
                'mandapop': 'Mandopop', 'mandopop': 'Mandopop',
                'scifi': 'science fiction', 'sci fi': 'science fiction', 'science-fiction': 'science fiction',
            }
            return genre_alias.get(n, s)
        if qtype == 'sport':
            sport_alias = {'soccer': 'football', 'association football': 'football'}
            return sport_alias.get(n, s)
        if qtype == 'nationality':
            nationality_alias = {
                'american': 'American', 'british': 'British', 'english': 'English',
                'french': 'French', 'german': 'German', 'italian': 'Italian',
                'canadian': 'Canadian', 'australian': 'Australian', 'chinese': 'Chinese',
                'japanese': 'Japanese', 'indian': 'Indian', 'russian': 'Russian',
            }
            return nationality_alias.get(n, s)
        if qtype == 'language':
            language_alias = {
                'english language': 'English', 'french language': 'French', 'spanish language': 'Spanish',
                'mandarin chinese': 'Mandarin', 'standard chinese': 'Mandarin',
            }
            return language_alias.get(n, s)
        if qtype == 'notable_for':
            notable_alias = {
                'his acting': 'acting', 'her acting': 'acting', 'their acting': 'acting',
            }
            return notable_alias.get(n, s)
        if qtype == 'type':
            type_alias = {
                'movie': 'film', 'motion picture': 'film', 'tv series': 'television series',
                'television show': 'television series', 'tv show': 'television series',
            }
            return type_alias.get(n, s)
        if qtype.startswith('relation_'):
            s = self._cleanup_person_candidate(s)
        return s

    def is_valid_candidate(self, cand: str, qtype: str, subject: str = '') -> bool:
        s = str(cand or '').strip()
        if not s:
            return False
        sn = self.helper.normalize_text(s)
        subj_n = self.helper.normalize_text(subject)
        if subj_n and sn == subj_n and qtype not in {'capital'}:
            return False
        if len(s) < 2:
            return False
        if qtype.startswith('relation_'):
            if len(s.split()) > 6:
                return False
            if re.search(r'\b(?:author|director|composer|screenwriter|producer|father|mother|spouse|wife|husband|capital|religion|genre)\b', s, flags=re.I):
                return False
        elif qtype in {'birth_place_city', 'capital', 'capital_of_reverse', 'location_country'}:
            if len(s.split()) > 8:
                return False
        elif qtype in {'genre', 'sport', 'religion', 'nationality', 'language', 'notable_for', 'type'}:
            if len(s.split()) > 6:
                return False
        return True

    def choose_best_surface(self, surfaces: List[str], qtype: str) -> str:
        vals = [str(x).strip() for x in surfaces if str(x).strip()]
        if not vals:
            return ''
        vals = sorted(vals, key=lambda x: (len(x), x.lower()))
        if qtype.startswith('relation_'):
            vals = sorted(vals, key=lambda x: (-sum(1 for t in x.split() if t[:1].isupper()), len(x), x.lower()))
        return vals[0]

    def _person_name_bonus(self, cand: str) -> float:
        toks = [t for t in cand.split() if t]
        if not toks:
            return 0.0
        titled = sum(1 for t in toks if t[:1].isupper())
        bonus = 0.0
        if 2 <= len(toks) <= 4:
            bonus += 0.06
        elif len(toks) == 1:
            bonus -= 0.03
        bonus += min(0.05, 0.015 * titled)
        if re.search(r'\b(?:the|a|an|of|for|with)\b', cand, flags=re.I):
            bonus -= 0.04
        return bonus

    def _place_bonus(self, cand: str, qtype: str) -> float:
        toks = [t for t in cand.split() if t]
        bonus = 0.0
        if qtype == 'location_country':
            if len(toks) <= 4:
                bonus += 0.04
            if any(t[:1].isupper() for t in toks):
                bonus += 0.02
        elif qtype in {'birth_place_city', 'capital'}:
            if 1 <= len(toks) <= 4:
                bonus += 0.05
            if ',' in cand:
                bonus -= 0.03
        elif qtype == 'capital_of_reverse':
            if 1 <= len(toks) <= 6:
                bonus += 0.04
        if re.search(r'\b(?:district|county|province|municipality|canton|arrondissement)\b', cand, flags=re.I) and qtype == 'capital':
            bonus -= 0.05
        return bonus

    def _label_bonus(self, cand: str, qtype: str) -> float:
        toks = cand.split()
        bonus = 0.0
        if 1 <= len(toks) <= 4:
            bonus += 0.04
        if qtype == 'genre' and re.search(r'\b(?:film|movie|music|television|tv|game|fiction|punk|pop|rock|j-pop|cantopop|mandopop)\b', cand, flags=re.I):
            bonus += 0.03
        if qtype == 'type' and re.search(r'\b(?:film|novel|book|album|song|television|series|organization|company|university|city|country)\b', cand, flags=re.I):
            bonus += 0.04
        if qtype == 'nationality' and re.search(r'\b(?:american|british|english|french|german|italian|canadian|australian|chinese|japanese|indian|russian)\b', cand, flags=re.I):
            bonus += 0.03
        if qtype == 'language' and re.search(r'\b(?:english|french|spanish|german|italian|mandarin|arabic|hindi|japanese|chinese)\b', cand, flags=re.I):
            bonus += 0.03
        if qtype == 'notable_for' and 1 <= len(toks) <= 6:
            bonus += 0.02
        return bonus

    def score_candidate(self, cand: str, qtype: str, base: float, chunk_score: float, rank: int, text: str, subject: str, source_tag: str = '') -> float:
        sc = float(base) + 0.34 * float(chunk_score)
        sc += max(0.0, 0.14 - 0.02 * max(0, rank - 1))
        src_n = self.helper.normalize_text(source_tag)
        if src_n == 'field_line':
            sc += 0.08
        elif src_n == 'subject_line':
            sc += 0.06
        elif src_n == 'first_line':
            sc += 0.05
        fam = self.qtype_family(qtype)
        if fam in {'person_relation', 'work_relation'}:
            sc += self._person_name_bonus(cand)
        elif fam == 'location_attr':
            sc += self._place_bonus(cand, qtype)
        elif fam == 'label_attr':
            sc += self._label_bonus(cand, qtype)
        text_n = self.helper.normalize_text(text)
        cand_n = self.helper.normalize_text(cand)
        subj_n = self.helper.normalize_text(subject)
        if subj_n and subj_n in text_n:
            sc += 0.03
        if cand_n and cand_n in text_n:
            sc += 0.03
        return sc

    def _field_aliases(self) -> Dict[str, List[str]]:
        return {
            'relation_author': ['author', 'writer', 'written by'],
            'relation_director': ['director', 'directed by'],
            'relation_composer': ['composer', 'music by', 'composed by'],
            'relation_screenwriter': ['screenwriter', 'screenplay by', 'script by', 'written by'],
            'relation_producer': ['producer', 'produced by'],
            'relation_father': ['father'],
            'relation_mother': ['mother'],
            'relation_spouse': ['spouse', 'wife', 'husband'],
            'birth_place_city': ['birth place', 'born in', 'place of birth', 'native of', 'hails from'],
            'location_country': ['country', 'located in', 'country of location'],
            'genre': ['genre'],
            'sport': ['sport'],
            'religion': ['religion'],
            'nationality': ['nationality', 'citizenship'],
            'language': ['language', 'official language'],
            'notable_for': ['known for', 'notable for', 'best known for'],
            'capital': ['capital', 'administrative center', 'administrative centre', 'county seat', 'seat', 'chef-lieu'],
            'capital_of_reverse': ['capital of', 'seat of', 'county seat of', 'chef-lieu of'],
            'type': ['type', 'kind'],
        }

    def extract_candidates_from_text(self, text: str, subject: str, qtype: str) -> List[Tuple[str, float, str]]:
        spec = self.relation_specs().get(qtype)
        if spec is None:
            return []
        out: List[Tuple[str, float, str]] = []
        lines = [ln.strip() for ln in str(text or '').splitlines() if ln.strip()]
        first_line = lines[0] if lines else ''
        first_line_n = self.helper.normalize_text(first_line)
        subj_n = self.helper.normalize_text(subject)

        for pat, base in spec.get('patterns', []):
            for m in re.finditer(pat, text, flags=re.I):
                groups = [g for g in m.groups() if g]
                if not groups:
                    continue
                raw_cand = groups[0].strip()
                for cand in self.split_candidate(raw_cand, qtype):
                    out.append((cand, float(base), 'pattern'))

        for line in lines[:20]:
            ln = self.helper.normalize_text(line)
            if not ln:
                continue
            if ':' in line:
                left, right = line.split(':', 1)
                left_n = self.helper.normalize_text(left)
                right = right.strip()
                for alias in self._field_aliases().get(qtype, []):
                    if alias in left_n:
                        bonus = 1.06 if qtype.startswith('relation_') else 1.02
                        out.extend((cand, bonus, 'field_line') for cand in self.split_candidate(right, qtype))
                        break
            if qtype == 'capital' and subj_n and subj_n in ln:
                m = re.search(rf'{re.escape(subject)}[^.\n]{{0,80}}?capital(?: city)?\s+(?:of\s+[^.\n]{{1,80}}?\s+)?is\s+([^.;\n]{{2,120}})', line, flags=re.I)
                if m:
                    out.extend((cand, 1.08, 'subject_line') for cand in self.split_candidate(m.group(1), qtype))
            if qtype == 'location_country' and subj_n and subj_n in ln:
                m = re.search(rf'{re.escape(subject)}[^.\n]{{0,80}}?(?:is|was)\s+in\s+([^.;\n]{{2,120}})', line, flags=re.I)
                if m:
                    out.extend((cand, 0.96, 'subject_line') for cand in self.split_candidate(m.group(1), qtype))
            if qtype.startswith('relation_') and subj_n and subj_n in ln:
                rel_patterns = {
                    'relation_author': r'written by\s+([^.;\n]{2,120})',
                    'relation_director': r'directed by\s+([^.;\n]{2,120})',
                    'relation_composer': r'music by\s+([^.;\n]{2,120})|composed by\s+([^.;\n]{2,120})',
                    'relation_screenwriter': r'screenplay by\s+([^.;\n]{2,120})|script by\s+([^.;\n]{2,120})',
                    'relation_producer': r'produced by\s+([^.;\n]{2,120})',
                }
                rp = rel_patterns.get(qtype)
                if rp:
                    for m in re.finditer(rp, line, flags=re.I):
                        raw_cand = next((g for g in m.groups() if g), '').strip()
                        out.extend((cand, 1.06, 'subject_line') for cand in self.split_candidate(raw_cand, qtype))
        if subj_n and subj_n in first_line_n:
            if qtype == 'capital_of_reverse':
                m = re.search(r'is the capital(?: city)? of\s+([^.;\n]{2,120})', first_line, flags=re.I)
                if m:
                    out.extend((cand, 1.08, 'first_line') for cand in self.split_candidate(m.group(1), qtype))
            elif qtype == 'birth_place_city':
                m = re.search(r'born in\s+([^.;\n]{2,120})', first_line, flags=re.I)
                if m:
                    out.extend((cand, 1.04, 'first_line') for cand in self.split_candidate(m.group(1), qtype))
            elif qtype == 'location_country':
                m = re.search(r'(?:located in|is in|was in)\s+([^.;\n]{2,120})', first_line, flags=re.I)
                if m:
                    out.extend((cand, 0.98, 'first_line') for cand in self.split_candidate(m.group(1), qtype))
            elif qtype in {'genre', 'sport', 'religion', 'nationality', 'language', 'notable_for', 'type'}:
                alias_map = {
                    'genre': r'genre\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})',
                    'sport': r'sport\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})',
                    'religion': r'religion\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})',
                    'type': r'(?:type|kind)\s*(?:[:\-]|is|was)?\s*([^.;\n]{2,120})',
                }
                pat = alias_map.get(qtype)
                if pat:
                    m = re.search(pat, first_line, flags=re.I)
                    if m:
                        out.extend((cand, 1.00, 'first_line') for cand in self.split_candidate(m.group(1), qtype))
        return out

    def _family_specific_rescore(self, qtype: str, support: Dict[str, Any], surface: str) -> float:
        fam = self.qtype_family(qtype)
        bonus = 0.0
        source_counts = support.get('sources', {}) or {}
        if source_counts.get('field_line', 0) > 0:
            bonus += 0.06
        if source_counts.get('subject_line', 0) > 0:
            bonus += 0.04
        if source_counts.get('first_line', 0) > 0:
            bonus += 0.03
        if fam in {'person_relation', 'work_relation'}:
            bonus += self._person_name_bonus(surface)
        elif fam == 'location_attr':
            bonus += self._place_bonus(surface, qtype)
            if qtype == 'location_country' and source_counts.get('field_line', 0) > 0:
                bonus += 0.03
            if qtype == 'capital_of_reverse' and source_counts.get('first_line', 0) > 0:
                bonus += 0.04
        elif fam == 'label_attr':
            bonus += self._label_bonus(surface, qtype)
        return bonus

    def _final_sort_key(self, canon: str, final_score: float, qtype: str, support: Dict[str, Any], surface: str) -> Tuple[Any, ...]:
        fam = self.qtype_family(qtype)
        toks = surface.split()
        proper = sum(1 for t in toks if t[:1].isupper())
        source_counts = support.get('sources', {}) or {}
        return (
            -final_score,
            -len(support.get('pages', set())),
            -len(support.get('chunks', set())),
            -float(support.get('best_score', 0.0)),
            -source_counts.get('field_line', 0),
            -source_counts.get('subject_line', 0),
            -source_counts.get('first_line', 0),
            -(proper if fam in {'person_relation', 'work_relation'} else 0),
            len(surface),
            canon,
        )


    def _confidence_requirements(self, qtype: str) -> Dict[str, float]:
        fam = self.qtype_family(qtype)
        cfg = {
            'min_score': 1.18,
            'min_margin': 0.10,
            'min_support': 1.0,
            'min_pages': 1.0,
        }
        if fam in {'person_relation', 'work_relation'}:
            cfg.update({'min_score': 1.22, 'min_margin': 0.10, 'min_support': 1.0})
        elif fam == 'location_attr':
            cfg.update({'min_score': 1.12, 'min_margin': 0.08, 'min_support': 1.0})
        elif fam == 'label_attr':
            cfg.update({'min_score': 1.08, 'min_margin': 0.06, 'min_support': 1.0})
        if qtype in {'capital', 'capital_of_reverse'}:
            cfg['min_margin'] = 0.05
        return cfg

    def _should_accept_best_candidate(
        self,
        qtype: str,
        ranked_items: List[Tuple[str, float]],
        candidate_supports: Dict[str, Dict[str, Any]],
        resolved_surface: Dict[str, str],
    ) -> Tuple[bool, Dict[str, Any]]:
        if not ranked_items:
            return False, {'accepted': False, 'reason': 'empty_ranked_items'}
        best_canon, best_score = ranked_items[0]
        second_score = float(ranked_items[1][1]) if len(ranked_items) > 1 else 0.0
        best_support = candidate_supports.get(best_canon, {}) or {}
        support_count = int(best_support.get('support_count', 0))
        page_count = len(best_support.get('pages', set()))
        req = self._confidence_requirements(qtype)
        margin = float(best_score) - float(second_score)
        accepted = (
            float(best_score) >= float(req['min_score'])
            and support_count >= int(req['min_support'])
            and page_count >= int(req['min_pages'])
            and (margin >= float(req['min_margin']) or support_count >= 2 or page_count >= 2)
        )
        payload = {
            'accepted': bool(accepted),
            'best_surface': resolved_surface.get(best_canon, best_canon),
            'best_score': round(float(best_score), 6),
            'second_score': round(float(second_score), 6),
            'margin': round(float(margin), 6),
            'support_count': support_count,
            'page_count': page_count,
            'requirements': dict(req),
        }
        if not accepted:
            payload['reason'] = 'low_confidence_popqa_head'
        return accepted, payload

    def analyze_dataset_file(self, json_path: str) -> Dict[str, Any]:
        import json
        from collections import Counter
        from pathlib import Path

        path = Path(str(json_path or '').strip())
        if not path.exists():
            return {'error': f'file_not_found: {path}'}
        data = json.loads(path.read_text(encoding='utf-8'))
        questions = [str(item.get('question') or '').strip() for item in (data if isinstance(data, list) else []) if isinstance(item, dict) and str(item.get('question') or '').strip()]
        base = self.analyze_question_set(questions)
        qp = self.question_parser
        qtype_counts = Counter()
        family_counts = Counter()
        for q in questions:
            qt = str(qp.question_type(q)) if qp is not None else 'other'
            fam = self.qtype_family(qt)
            qtype_counts[qt] += 1
            family_counts[fam] += 1
        base.update({
            'dataset_path': str(path),
            'total_questions': len(questions),
            'qtype_counts': dict(sorted(qtype_counts.items(), key=lambda x: (-x[1], x[0]))),
            'family_counts': dict(sorted(family_counts.items(), key=lambda x: (-x[1], x[0]))),
            'priority_qtypes': [k for k, _ in sorted(qtype_counts.items(), key=lambda x: (-x[1], x[0]))],
        })
        return base

    def suggest_priority_fixes_from_report(self, report: Dict[str, Any]) -> List[str]:
        qtype_counts = dict(report.get('qtype_counts') or {})
        unsupported = list(report.get('unsupported_qtypes') or [])
        suggestions: List[str] = []
        if unsupported:
            suggestions.append('先补 unsupported_qtypes 的 parser/head 入口。')
        hot = [k for k, _ in sorted(qtype_counts.items(), key=lambda x: (-x[1], x[0]))[:5]]
        for qtype in hot:
            fam = self.qtype_family(qtype)
            if qtype in {'capital', 'capital_of_reverse', 'birth_place_city', 'location_country'}:
                suggestions.append(f'{qtype}: 继续强化 infobox/seat/admin-centre 模式与地点清洗。')
            elif qtype.startswith('relation_'):
                suggestions.append(f'{qtype}: 继续强化 written by / directed by / screenplay by / produced by 别写法和人名清洗。')
            elif fam == 'label_attr':
                suggestions.append(f'{qtype}: 继续强化标签归一化、别名映射与低置信拦截。')
        return suggestions[:10]

    def analyze_question_set(self, questions: List[str]) -> Dict[str, Any]:
        counts: Dict[str, int] = defaultdict(int)
        for q in questions or []:
            qtype = ''
            try:
                qp = self.question_parser
                if qp is not None:
                    qtype = str(qp.question_type(q))
            except Exception:
                qtype = ''
            counts[qtype or 'other'] += 1
        return {
            'head_name': 'popqa_head',
            'total_questions': int(len(questions or [])),
            'qtype_counts': dict(sorted(counts.items(), key=lambda x: (-x[1], x[0]))),
        }

    def answer_relation_or_attribute(self, fused_chunk_records: List[Dict[str, Any]], subject: str, qtype: str) -> Tuple[str, Dict[str, Any]]:
        if not fused_chunk_records or qtype not in self.supported_qtypes():
            return '', {'head_name': 'popqa_head', 'candidate_scores': {}, 'evidence_items': []}
        candidate_scores: Dict[str, float] = defaultdict(float)
        candidate_supports: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            'surfaces': [], 'pages': set(), 'chunks': set(), 'best_score': 0.0,
            'support_count': 0, 'sources': defaultdict(int),
        })
        evidence_items: List[Dict[str, Any]] = []
        top_k = max(1, int(self.ea_top_k_chunks or getattr(self.parent, 'ea_top_k_chunks', 8)))
        for rec in fused_chunk_records[:top_k]:
            text = rec.get('text', '') or ''
            if not text.strip():
                continue
            rank = int(rec.get('rank', 999))
            chunk_score = float(rec.get('score', 0.0))
            page_key = str(rec.get('page_key', '') or '')
            chunk_key = str(rec.get('chunk_key', '') or '')
            for cand, base_score, source_tag in self.extract_candidates_from_text(text=text, subject=subject, qtype=qtype):
                canon_surface = self.canonicalize_candidate(cand, qtype)
                if not self.is_valid_candidate(canon_surface, qtype, subject=subject):
                    continue
                cand_n = self.helper._normalize_answer(canon_surface)
                if not cand_n:
                    continue
                sc = self.score_candidate(canon_surface, qtype, base_score, chunk_score, rank, text, subject, source_tag=source_tag)
                candidate_scores[cand_n] += sc
                support = candidate_supports[cand_n]
                support['surfaces'].append(canon_surface)
                if page_key:
                    support['pages'].add(page_key)
                if chunk_key:
                    support['chunks'].add(chunk_key)
                support['support_count'] += 1
                support['best_score'] = max(float(support['best_score']), float(sc))
                support['sources'][source_tag] += 1
                evidence_items.append({
                    'raw': cand,
                    'canon': cand_n,
                    'vote_score': float(sc),
                    'chunk_score': float(chunk_score),
                    'rank': rank,
                    'source': source_tag,
                    'page_key': page_key,
                    'chunk_key': chunk_key,
                })
        if not candidate_scores:
            return '', {'head_name': 'popqa_head', 'candidate_scores': {}, 'evidence_items': evidence_items}

        resolved_scores: Dict[str, float] = {}
        resolved_surface: Dict[str, str] = {}
        for canon, score in candidate_scores.items():
            support = candidate_supports.get(canon, {})
            page_bonus = min(0.14, 0.05 * len(support.get('pages', set())))
            chunk_bonus = min(0.10, 0.03 * len(support.get('chunks', set())))
            support_bonus = min(0.12, 0.02 * int(support.get('support_count', 0)))
            surface = self.choose_best_surface(list(support.get('surfaces', [])), qtype)
            family_bonus = self._family_specific_rescore(qtype, support, surface)
            final_score = float(score) + page_bonus + chunk_bonus + support_bonus + family_bonus
            resolved_scores[canon] = final_score
            resolved_surface[canon] = surface

        ranked_items = sorted(
            resolved_scores.items(),
            key=lambda x: self._final_sort_key(x[0], x[1], qtype, candidate_supports.get(x[0], {}), resolved_surface.get(x[0], x[0])),
        )
        best_canon, _ = ranked_items[0]
        best = resolved_surface.get(best_canon, best_canon)
        score_payload = {
            resolved_surface.get(k, k): {
                'score': round(v, 6),
                'pages': len(candidate_supports.get(k, {}).get('pages', set())),
                'chunks': len(candidate_supports.get(k, {}).get('chunks', set())),
                'support_count': int(candidate_supports.get(k, {}).get('support_count', 0)),
                'sources': dict(candidate_supports.get(k, {}).get('sources', {})),
            }
            for k, v in ranked_items[:12]
        }
        accepted, confidence_payload = self._should_accept_best_candidate(
            qtype=qtype,
            ranked_items=ranked_items,
            candidate_supports=candidate_supports,
            resolved_surface=resolved_surface,
        )
        debug_payload = {
            'head_name': 'popqa_head',
            'candidate_scores': score_payload,
            'evidence_items': evidence_items[:24],
            'confidence': confidence_payload,
        }
        if not accepted:
            return '', debug_payload
        return best, debug_payload

    def answer(self, fused_chunk_records: List[Dict[str, Any]], subject: str, qtype: str, enable_vote_gate: bool = False, enable_extraction_v2: bool = False) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        debug: Dict[str, Any] = {'head_name': 'popqa_head', 'qtype': qtype, 'qtype_family': self.qtype_family(qtype)}
        occupation_chunk_records: List[Dict[str, Any]] = []
        if qtype == 'person_occupation':
            if not callable(self.rerank_for_occupation):
                return '', occupation_chunk_records, {**debug, 'error': 'missing_rerank_for_occupation'}
            occupation_chunk_records = self.rerank_for_occupation(
                fused_chunk_records=fused_chunk_records,
                subject=subject,
                qtype=qtype,
            )
            if self.routeb_enable_saea and callable(self.answer_occupation_with_saea):
                pred_answer, saea_debug = self.answer_occupation_with_saea(
                    fused_chunk_records=occupation_chunk_records,
                    subject=subject,
                )
            else:
                if not callable(self.pick_best_occupation_candidate):
                    return '', occupation_chunk_records, {**debug, 'error': 'missing_pick_best_occupation_candidate'}
                pred_answer = self.pick_best_occupation_candidate(
                    occupation_chunk_records,
                    subject,
                    qtype=qtype,
                    enable_vote_gate=enable_vote_gate,
                    enable_extraction_v2=enable_extraction_v2,
                )
                saea_debug = {}
            debug.update({'sub_head': 'occupation', 'saea_debug': saea_debug})
            return pred_answer, occupation_chunk_records, debug
        if qtype == 'person_identity':
            if not callable(self.aggregate_identity):
                return '', occupation_chunk_records, {**debug, 'error': 'missing_aggregate_identity'}
            pred_answer = self.aggregate_identity(
                fused_chunk_records=fused_chunk_records,
                subject=subject,
                qtype=qtype,
            )
            debug.update({'sub_head': 'identity'})
            return pred_answer, occupation_chunk_records, debug
        pred_answer, attr_debug = self.answer_relation_or_attribute(
            fused_chunk_records=fused_chunk_records,
            subject=subject,
            qtype=qtype,
        )
        debug.update(attr_debug)
        debug.setdefault('sub_head', qtype)
        return pred_answer, occupation_chunk_records, debug
