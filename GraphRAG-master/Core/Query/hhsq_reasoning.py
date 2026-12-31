#负责 Hypergraph reasoning path 相关的一切。
import re
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Union
from typing import Set

from Core.Common.Logger import logger
from Core.Query.hhs_helper import HhsHelper


class HhsReasoning:
    def __init__(self, parent):
        self.parent = parent
        self.helper = HhsHelper()
        self.graph = getattr(parent, 'graph', None)
        self.doc_chunk = getattr(parent, 'doc_chunk', None)


    @property
    def retrieval_router(self):
        return getattr(self.parent, "retrieval_router", None)

    def _normalize_hyperedge_id(self, raw: Any, prefix: str) -> str:
        import re
        s = str(raw or '').strip()
        if not s:
            return ''
        low = s.lower()
        pref = f"{prefix}_"
        if low.startswith(pref):
            tail = s[len(pref):].strip()
            return f"{prefix}_{tail}" if tail else ''
        if s.isdigit():
            return f"{prefix}_{s}"
        m = re.search(r'(\d+)$', s)
        if m:
            return f"{prefix}_{m.group(1)}"
        return s

    def _normalize_micro_id(self, raw: Any) -> str:
        return self._normalize_hyperedge_id(raw, 'micro')

    def _normalize_theme_id(self, raw: Any) -> str:
        return self._normalize_hyperedge_id(raw, 'theme')

    def _canonicalize_micro_store(
            self,
            chunk_to_micro_he_ids: Dict[str, Any],
            micro_he_to_chunks: Dict[str, Any],
            micro_score_map: Dict[str, float],
    ) -> tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, float]]:
        canonical_chunk_to_micro: Dict[str, List[str]] = {}
        for ck, mids in (chunk_to_micro_he_ids or {}).items():
            cks = str(ck).strip()
            out: List[str] = []
            seen = set()
            for mid in (mids or []):
                cmid = self._normalize_micro_id(mid)
                if cmid and cmid not in seen:
                    seen.add(cmid)
                    out.append(cmid)
            canonical_chunk_to_micro[cks] = out

        canonical_micro_to_chunks: Dict[str, List[str]] = {}
        for mid, chunks in (micro_he_to_chunks or {}).items():
            cmid = self._normalize_micro_id(mid)
            if not cmid:
                continue
            bucket = canonical_micro_to_chunks.setdefault(cmid, [])
            seen = set(bucket)
            for ck in (chunks or []):
                cks = str(ck).strip()
                if cks and cks not in seen:
                    seen.add(cks)
                    bucket.append(cks)

        for ck, mids in canonical_chunk_to_micro.items():
            for cmid in mids:
                bucket = canonical_micro_to_chunks.setdefault(cmid, [])
                if ck not in bucket:
                    bucket.append(ck)

        canonical_micro_score_map: Dict[str, float] = {}
        for mid, sc in (canonical_micro_score_map or {}).items():
            cmid = self._normalize_micro_id(mid)
            if not cmid:
                continue
            canonical_micro_score_map[cmid] = max(
                float(canonical_micro_score_map.get(cmid, 0.0) or 0.0),
                float(sc or 0.0),
            )
        return canonical_chunk_to_micro, canonical_micro_to_chunks, canonical_micro_score_map

    async def _fetch_chunks_by_keys(self, chunk_keys: List[str]) -> Dict[str, str]:
        if self.doc_chunk is None:
            return {}
        if self.retrieval_router is not None:
            return await self.retrieval_router._fetch_chunks_by_keys(chunk_keys)
        return await self.parent._fetch_chunks_by_keys(chunk_keys)

    async def _run_routeb_reasoning_retrieval_pipeline(
            self,
            query: str,
            subject: str,
            qtype: str,
    ) -> Dict[str, Any]:
        """
        Week 2 RouteB reasoning 主入口（兼容旧版与新版 payload 的过渡版）

        目标：
          - 兼容旧版 _routeb_aggregate_paths_to_chunks() -> List[Dict]
          - 兼容新版 _routeb_aggregate_paths_to_chunks() -> Dict[str, Dict]
          - 输出字段保持旧调用方兼容

        返回:
          {
            "reasoning_chunk_records": List[Dict[str, Any]],
            "top_reasoning_paths": List[Dict[str, Any]],
            "seed_entities": List[Dict[str, Any]],
            "matched_entity_keys": List[str],
            "theme_hits": List[Dict[str, Any]],
            "micro_hits": List[Dict[str, Any]],
            "top_reasoning_paths_debug": List[Dict[str, Any]],
            # 新增兼容字段
            "reasoning_chunk_payload": Dict[str, Dict[str, Any]],
          }
        """
        store = self._routeb_get_store()

        entity_to_micro_he_ids = self.helper.safe_dict(store.get("entity_to_micro_he_ids"))
        theme_to_chunks = self.helper.safe_dict(store.get("theme_to_chunks"))
        chunk_to_theme_ids = self.helper.safe_dict(store.get("chunk_to_theme_ids"))
        chunk_to_entities = self.helper.safe_dict(store.get("chunk_to_entities"))

        logger.info(
            f"[RouteB-Reason][STORE] "
            f"entity_to_micro_he_ids={len(entity_to_micro_he_ids)} "
            f"theme_to_chunks={len(theme_to_chunks)} "
            f"chunk_to_theme_ids={len(chunk_to_theme_ids)} "
            f"chunk_to_entities={len(chunk_to_entities)}"
        )

        if not entity_to_micro_he_ids:
            logger.warning("[RouteB-Reason] empty entity_to_micro_he_ids, skip reasoning retrieval.")
            return {
                "reasoning_chunk_records": [],
                "top_reasoning_paths": [],
                "seed_entities": [],
                "matched_entity_keys": [],
                "theme_hits": [],
                "micro_hits": [],
                "top_reasoning_paths_debug": [],
                "reasoning_chunk_payload": {},
            }

        # -------------------------------------------------
        # 1) seed entities
        # -------------------------------------------------
        seed_entities = self._routeb_extract_query_entities(
            query=query,
            subject=subject,
            qtype=qtype,
        )
        if not seed_entities:
            return {
                "reasoning_chunk_records": [],
                "top_reasoning_paths": [],
                "seed_entities": [],
                "matched_entity_keys": [],
                "theme_hits": [],
                "micro_hits": [],
                "top_reasoning_paths_debug": [],
                "reasoning_chunk_payload": {},
            }

        # -------------------------------------------------
        # 2) match entity keys into store
        # -------------------------------------------------
        matched_entity_keys: List[str] = []
        for s in seed_entities:
            keys = self._routeb_match_entity_keys(
                s["entity"],
                entity_to_micro_he_ids=entity_to_micro_he_ids,
            )
            for k in keys:
                kk = str(k).strip()
                if kk and kk not in matched_entity_keys:
                    matched_entity_keys.append(kk)

        if not matched_entity_keys:
            logger.warning("[RouteB-Reason] no matched entity keys.")
            return {
                "reasoning_chunk_records": [],
                "top_reasoning_paths": [],
                "seed_entities": seed_entities,
                "matched_entity_keys": [],
                "theme_hits": [],
                "micro_hits": [],
                "top_reasoning_paths_debug": [],
                "reasoning_chunk_payload": {},
            }

        # -------------------------------------------------
        # 3) theme hits
        # -------------------------------------------------
        theme_hits = self._routeb_collect_theme_hits(
            matched_entity_keys=matched_entity_keys,
            store=store,
            subject=subject,
            qtype=qtype,
        ) or []

        # -------------------------------------------------
        # 4) micro hits
        # -------------------------------------------------
        micro_hits = self._routeb_collect_micro_hits(
            matched_entity_keys=matched_entity_keys,
            store=store,
            subject=subject,
            qtype=qtype,
        ) or []

        # -------------------------------------------------
        # 5) 准备 chunk_text_map（给 build_reasoning_paths / attach_texts 用）
        # -------------------------------------------------
        candidate_chunk_keys: List[str] = []

        for th in theme_hits:
            for ck in (th.get("chunks", []) or []):
                cks = str(ck).strip()
                if cks:
                    candidate_chunk_keys.append(cks)

        for mh in micro_hits:
            for ck in (mh.get("chunks", []) or []):
                cks = str(ck).strip()
                if cks:
                    candidate_chunk_keys.append(cks)

        # 去重保序
        seen_ck = set()
        candidate_chunk_keys = [
            ck for ck in candidate_chunk_keys
            if not (ck in seen_ck or seen_ck.add(ck))
        ]

        chunk_text_map: Dict[str, str] = {}
        if candidate_chunk_keys:
            try:
                chunk_text_map = await self._fetch_chunks_by_keys(candidate_chunk_keys)
            except Exception as e:
                logger.warning(f"[RouteB-Reason] fetch chunk texts for reasoning failed: {e}")
                chunk_text_map = {}

        # -------------------------------------------------
        # 6) build reasoning paths
        #    这里沿用你旧版 helper 的调用形式
        # -------------------------------------------------
        top_paths = self._routeb_build_reasoning_paths(
            seed_entities=seed_entities,
            theme_hits=theme_hits,
            micro_hits=micro_hits,
            store=store,
            subject=subject,
            chunk_text_map=chunk_text_map,
        ) or []

        # 安全排序 + 裁剪
        try:
            top_paths = sorted(
                top_paths,
                key=lambda x: float(x.get("path_score", 0.0) or 0.0),
                reverse=True,
            )
        except Exception:
            pass

        top_paths = top_paths[: int(getattr(self.parent, "routeb_reason_path_top_k", 50))]

        # -------------------------------------------------
        # 7) aggregate to chunk records / payload
        #    兼容旧版 list 与新版 dict
        # -------------------------------------------------
        aggregated = self._routeb_aggregate_paths_to_chunks(top_paths)

        reasoning_chunk_payload: Dict[str, Dict[str, Any]] = {}
        reasoning_chunk_records: List[Dict[str, Any]] = []

        # ===== 新版 payload: Dict[str, Dict[str, Any]] =====
        if isinstance(aggregated, dict):
            reasoning_chunk_payload = aggregated

            # 用兼容版 attach 函数直接补 text，并转成 list records
            reasoning_chunk_records = await self._routeb_attach_chunk_texts(reasoning_chunk_payload)

            # 统一补一下常用字段
            tmp_records = []
            for rec in reasoning_chunk_records:
                rr = dict(rec or {})
                ck = str(rr.get("chunk_key", "")).strip()
                payload = reasoning_chunk_payload.get(ck, {}) or {}

                if "score" not in rr and "reasoning_chunk_score" in rr:
                    rr["score"] = float(rr.get("reasoning_chunk_score", 0.0) or 0.0)
                if "final_score" not in rr:
                    rr["final_score"] = float(rr.get("score", 0.0) or 0.0)

                rr["reasoning_paths"] = payload.get("reasoning_paths", rr.get("reasoning_paths", []) or [])
                rr["support_seed_entities"] = payload.get("support_seed_entities",
                                                          rr.get("support_seed_entities", []) or [])
                rr["support_theme_ids"] = payload.get("support_theme_ids", rr.get("support_theme_ids", []) or [])
                rr["support_micro_ids"] = payload.get("support_micro_ids", rr.get("support_micro_ids", []) or [])
                rr["path_count"] = int(payload.get("path_count", rr.get("path_count", 0) or 0))
                rr["reasoning_chunk_score"] = float(
                    payload.get("reasoning_chunk_score", rr.get("reasoning_chunk_score", rr.get("score", 0.0),0.0) or 0.0)
                )

                tmp_records.append(rr)
            reasoning_chunk_records = tmp_records

        # ===== 旧版 records: List[Dict[str, Any]] =====
        else:
            reasoning_chunk_records = aggregated or []
            reasoning_chunk_records = await self._routeb_attach_chunk_texts(reasoning_chunk_records)

            # 顺手构一个 payload，方便新主链也能复用
            for rec in reasoning_chunk_records:
                ck = str(rec.get("chunk_key", "")).strip()
                if not ck:
                    continue
                reasoning_chunk_payload[ck] = {
                    "chunk_key": ck,
                    "reasoning_chunk_score": float(
                        rec.get("final_score", rec.get("score", 0.0)) or 0.0
                    ),
                    "reasoning_paths": rec.get("reasoning_paths", []) or [],
                    "support_seed_entities": rec.get("support_seed_entities", []) or [],
                    "support_theme_ids": rec.get("support_theme_ids", []) or [],
                    "support_micro_ids": rec.get("support_micro_ids", []) or [],
                    "path_count": int(rec.get("path_count", 0) or 0),
                }

        # -------------------------------------------------
        # 8) 最终排序（统一）
        # -------------------------------------------------
        try:
            reasoning_chunk_records.sort(
                key=lambda x: float(x.get("final_score", x.get("score", 0.0)) or 0.0),
                reverse=True,
            )
        except Exception:
            pass

        # 只保留 top reasoning chunks
        reasoning_chunk_records = reasoning_chunk_records[: int(getattr(self.parent, "routeb_reason_chunk_top_k", 20))]

        logger.info(
            f"[RouteB-Reason] subject={subject!r} "
            f"seed_entities={len(seed_entities)} "
            f"matched_entity_keys={len(matched_entity_keys)} "
            f"theme_hits={len(theme_hits)} "
            f"micro_hits={len(micro_hits)} "
            f"paths={len(top_paths)} "
            f"chunks={len(reasoning_chunk_records)}"
        )

        return {
            "reasoning_chunk_records": reasoning_chunk_records,
            "top_reasoning_paths": top_paths,
            "seed_entities": seed_entities,
            "matched_entity_keys": matched_entity_keys,
            "theme_hits": theme_hits,
            "micro_hits": micro_hits,
            "top_reasoning_paths_debug": self._routeb_summarize_paths_for_debug(top_paths),
            # 新增兼容字段
            "reasoning_chunk_payload": reasoning_chunk_payload,
        }



    def _routeb_collect_focus_terms(
            self,
            query: str,
            subject: str,
            relation_terms: List[str],
            bridge_terms: List[str],
            answer_head: str,
    ) -> List[str]:
        """
        为 StepB.2 提供 question-focus terms。
        目标：让 RouteB 不只围绕 subject，还能吸收 relation / bridge / answer-type 线索。
        """
        query_l = str(query or "").strip().lower()
        subject_l = str(subject or "").strip().lower()
        answer_head_l = str(answer_head or "").strip().lower()
        subject_tokens = {t for t in self.helper.normalize_text(subject_l).split() if t}
        stop = {
            "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
            "did", "does", "do", "is", "was", "were", "are", "the", "a", "an", "of",
            "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "that",
            "this", "these", "those", "it", "its", "their", "his", "her", "than",
            "then", "into", "about", "after", "before", "during", "visit", "visited",
        }

        out: List[str] = []

        def _push(x: Any):
            s = str(x or "").strip().lower()
            if not s:
                return
            s = re.sub(r"\s+", " ", s)
            if s == subject_l:
                return
            if s in out:
                return
            out.append(s)

        for item in relation_terms or []:
            _push(item)
        for item in bridge_terms or []:
            _push(item)
        if answer_head_l:
            _push(answer_head_l)

        raw_tokens = re.findall(r"[a-z0-9][a-z0-9\-']+", query_l)
        token_counts: Dict[str, int] = defaultdict(int)
        for tok in raw_tokens:
            token_counts[tok] += 1
        for tok in raw_tokens:
            if tok in stop or tok in subject_tokens:
                continue
            if len(tok) < 4 and tok != answer_head_l:
                continue
            _push(tok)

        return out[:8]

    def _routeb_compute_focus_alignment(
            self,
            text_l: str,
            title_l: str,
            focus_terms: List[str],
    ) -> Tuple[float, float, int]:
        matched = 0
        score = 0.0
        hay = f"{title_l}\n{text_l}"
        for term in focus_terms or []:
            t = str(term or "").strip().lower()
            if not t:
                continue
            hit = False
            if " " in t:
                if t in hay:
                    score += 0.14
                    hit = True
            else:
                if t in title_l:
                    score += 0.12
                    hit = True
                elif t in text_l:
                    score += 0.08
                    hit = True
            if hit:
                matched += 1
        coverage = (float(matched) / float(len(focus_terms))) if focus_terms else 0.0
        return min(0.42, score), coverage, matched

    def _routeb_filter_reasoning_paths(
            self,
            paths: List[Dict[str, Any]],
            subject: str,
            qtype: str,
    ) -> List[Dict[str, Any]]:
        """
        对 raw/scored paths 做去噪与限流。
        """

        min_path_score = float(getattr(self.parent, "routeb_reason_min_path_score", 0.15))
        max_paths_per_seed = int(getattr(self.parent, "routeb_reason_max_paths_per_seed", 8))
        max_paths_per_chunk = int(getattr(self.parent, "routeb_reason_max_paths_per_chunk", 4))
        path_top_k = int(getattr(self.parent, "routeb_reason_path_top_k", 50))

        subject_l = str(subject or "").strip().lower()

        def _is_bad_title_like(x: str) -> bool:
            xl = str(x or "").strip().lower()
            if not xl:
                return False
            bad_markers = [
                "disambiguation",
                "surname",
                "family",
                "given name",
                "list of",
                "may refer to",
            ]
            return any(m in xl for m in bad_markers)

        # 1) 基础过滤
        tmp = []
        for p in paths or []:
            if not p.get("theme_id"):
                continue
            if not p.get("micro_id"):
                continue
            if not p.get("chunk_key"):
                continue

            ps = float(p.get("path_score", 0.0) or 0.0)
            relation_hit_score = float(p.get("relation_hit_score", 0.0) or 0.0)
            bridge_hit_score = float(p.get("bridge_hit_score", 0.0) or 0.0)
            dynamic_min_score = min_path_score
            if relation_hit_score >= 0.30:
                dynamic_min_score = max(0.05, dynamic_min_score - 0.05)
            if bridge_hit_score >= 0.25:
                dynamic_min_score = max(0.05, dynamic_min_score - 0.03)
            if ps < dynamic_min_score:
                continue

            # 如果 path 带 title，可做弱过滤；没有也不强依赖
            ck = str(p.get("chunk_key", "") or "")
            if _is_bad_title_like(ck):
                # chunk_key 如果本身就像 bad title，直接过滤
                continue

            # 人物类 query 时，弱 identity path 更严格
            if qtype in {"person_occupation", "person_identity"}:
                seed_l = str(p.get("seed_entity", "") or "").lower()
                if subject_l and seed_l and seed_l != subject_l:
                    # 非主体 seed 允许，但 relation/bridge 命中时适度放宽
                    tighten_score = min_path_score + 0.05
                    if relation_hit_score >= 0.30 or bridge_hit_score >= 0.25:
                        tighten_score -= 0.04
                    if ps < tighten_score:
                        continue

            tmp.append(p)

        # 2) 去重：(seed, theme, micro, chunk) 保留最高分
        best_map: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        for p in tmp:
            key = (
                str(p.get("seed_entity", "") or "").lower(),
                str(p.get("theme_id", "") or ""),
                str(p.get("micro_id", "") or ""),
                str(p.get("chunk_key", "") or ""),
            )
            old = best_map.get(key)
            if old is None or float(p.get("path_score", 0.0)) > float(old.get("path_score", 0.0)):
                best_map[key] = p

        tmp = list(best_map.values())
        tmp.sort(key=lambda x: float(x.get("path_score", 0.0)), reverse=True)

        # 3) 每个 seed 限流
        seed_counter = defaultdict(int)
        tmp2 = []
        for p in tmp:
            seed_key = str(p.get("seed_entity", "") or "").lower()
            if seed_counter[seed_key] >= max_paths_per_seed:
                continue
            seed_counter[seed_key] += 1
            tmp2.append(p)

        # 4) 每个 chunk 限流
        chunk_counter = defaultdict(int)
        tmp3 = []
        for p in tmp2:
            ck = str(p.get("chunk_key", "") or "")
            if chunk_counter[ck] >= max_paths_per_chunk:
                continue
            chunk_counter[ck] += 1
            tmp3.append(p)

        # 5) 全局 top-k
        kept = tmp3[:path_top_k]

        logger.info(
            f"[RouteB][Reason] filter paths: raw={len(paths or [])} kept={len(kept)} "
            f"min_score={min_path_score:.4f}"
        )
        return kept

    def _routeb_score_reasoning_path(
            self,
            path: Dict[str, Any],
            query: str,
            subject: str,
            qtype: str,
            record_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        给单条 path 打可解释分数。
        """

        chunk_key = str(path.get("chunk_key", "") or "")
        rec = record_map.get(chunk_key, {}) or {}

        seed_entity = str(path.get("seed_entity", "") or "")
        seed_entity_l = seed_entity.lower()
        subject_l = str(subject or "").strip().lower()

        chunk_text = str(rec.get("text", "") or "")
        chunk_title = str(rec.get("title", "") or rec.get("page_title", "") or "")
        title_l = chunk_title.lower()
        text_l = chunk_text.lower()
        relation_terms = [str(x).strip().lower() for x in (path.get("relation_terms", []) or []) if str(x).strip()]
        bridge_terms = [str(x).strip().lower() for x in (path.get("bridge_terms", []) or []) if str(x).strip()]
        answer_head = str(path.get("answer_head", "") or "").strip().lower()
        focus_terms = [str(x).strip().lower() for x in (path.get("focus_terms", []) or []) if str(x).strip()]

        # -------------------------------------------------
        # 1) entity score
        # -------------------------------------------------
        entity_score = 0.0
        if path.get("seed_hit_in_chunk_entities", False):
            entity_score += 1.0
        elif seed_entity_l and seed_entity_l in title_l:
            entity_score += 0.8
        elif seed_entity_l and seed_entity_l in text_l:
            entity_score += 0.5

        if subject_l and seed_entity_l == subject_l:
            entity_score += 0.2

        # -------------------------------------------------
        # 2) theme / micro / chunk score
        # -------------------------------------------------
        theme_score = float(path.get("theme_score", 0.0) or 0.0)
        micro_score = float(path.get("micro_score", 0.0) or 0.0)

        # chunk_score 尽量综合 record 里的 final_score / score / rank
        chunk_score = float(path.get("chunk_score", 0.0) or 0.0)
        record_score = rec.get("final_score", rec.get("score", 0.0))
        try:
            record_score = float(record_score or 0.0)
        except Exception:
            record_score = 0.0
        chunk_score = max(chunk_score, record_score)

        # -------------------------------------------------
        # 3) bonuses
        # -------------------------------------------------
        cross_gran_bonus = 0.0
        micro_bridge_bonus = 0.0
        # theme + micro 同时支持同一 chunk，给一个固定 bonus
        if path.get("theme_id") and path.get("micro_id") and chunk_key:
            cross_gran_bonus += float(getattr(self.parent, "routeb_reason_cross_gran_bonus", 0.10))
            # 让 entity→theme→micro→chunk 比 entity→theme→chunk 更占优一些
            if micro_score > 0:
                micro_bridge_bonus += float(getattr(self.parent, "routeb_reason_micro_bridge_bonus", 0.08)) * min(1.0, micro_score)

        subject_bonus = 0.0
        if subject_l and seed_entity_l == subject_l:
            subject_bonus += float(getattr(self.parent, "routeb_reason_subject_bonus", 0.10))

        identity_bonus = 0.0
        # 主体页/标题强命中
        if subject_l and subject_l in title_l:
            identity_bonus += float(getattr(self.parent, "routeb_reason_identity_coef", 0.35))
        elif subject_l and subject_l in text_l:
            identity_bonus += 0.5 * float(getattr(self.parent, "routeb_reason_identity_coef", 0.35))

        relation_hit_score = 0.0
        if relation_terms:
            rel_hit = sum(1 for t in relation_terms[:4] if t and t in text_l)
            if rel_hit > 0:
                relation_hit_score += min(0.30, 0.12 * rel_hit)
        bridge_hit_score = 0.0
        if bridge_terms:
            bridge_hit = sum(1 for t in bridge_terms[:3] if t and t in text_l)
            if bridge_hit > 0:
                bridge_hit_score += min(0.25, 0.10 * bridge_hit)
        answer_head_bonus = 0.0
        if answer_head and answer_head in text_l:
            answer_head_bonus += 0.10

        focus_hit_score, focus_coverage, focus_hit_count = self._routeb_compute_focus_alignment(
            text_l=text_l,
            title_l=title_l,
            focus_terms=focus_terms,
        )
        focus_gate_bonus = 0.0
        if focus_coverage >= 0.50:
            focus_gate_bonus += float(getattr(self.parent, "routeb_reason_focus_gate_bonus", 0.08))
        if relation_hit_score > 0.0 and answer_head_bonus > 0.0:
            focus_gate_bonus += 0.05
        if bridge_hit_score > 0.0 and focus_coverage >= 0.25:
            focus_gate_bonus += 0.04

        # -------------------------------------------------
        # 4) total
        # -------------------------------------------------
        path_score = (
                float(getattr(self.parent, "routeb_reason_alpha", 0.20)) * entity_score
                + float(getattr(self.parent, "routeb_reason_beta", 0.30)) * theme_score
                + float(getattr(self.parent, "routeb_reason_gamma", 0.30)) * micro_score
                + float(getattr(self.parent, "routeb_reason_delta", 0.20)) * chunk_score
                + cross_gran_bonus
                + micro_bridge_bonus
                + subject_bonus
                + identity_bonus
                + relation_hit_score
                + bridge_hit_score
                + answer_head_bonus
                + focus_hit_score
                + focus_gate_bonus
        )

        path["entity_score"] = float(entity_score)
        path["theme_score"] = float(theme_score)
        path["micro_score"] = float(micro_score)
        path["chunk_score"] = float(chunk_score)

        path["cross_gran_bonus"] = float(cross_gran_bonus)
        path["micro_bridge_bonus"] = float(micro_bridge_bonus)
        path["subject_bonus"] = float(subject_bonus)
        path["identity_bonus"] = float(identity_bonus)
        path["relation_hit_score"] = float(relation_hit_score)
        path["bridge_hit_score"] = float(bridge_hit_score)
        path["answer_head_bonus"] = float(answer_head_bonus)
        path["focus_hit_score"] = float(focus_hit_score)
        path["focus_gate_bonus"] = float(focus_gate_bonus)
        path["focus_coverage"] = float(focus_coverage)
        path["focus_hit_count"] = int(focus_hit_count)

        path["path_score"] = float(path_score)
        return path
    def _routeb_aggregate_paths_to_chunks(
            self,
            paths: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """
        将多条 reasoning path 聚合到 chunk 级别。
        """

        top_m = int(getattr(self.parent, "routeb_reason_top_m_paths_per_chunk", 2))
        diversity_bonus_scale = float(getattr(self.parent, "routeb_reason_diversity_bonus", 0.03))
        multi_path_bonus_scale = float(getattr(self.parent, "routeb_reason_multi_path_bonus", 0.08))

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in paths or []:
            ck = str(p.get("chunk_key", "") or "")
            if ck:
                grouped[ck].append(p)

        payload: Dict[str, Dict[str, Any]] = {}

        for chunk_key, chunk_paths in grouped.items():
            chunk_paths = sorted(
                chunk_paths,
                key=lambda x: float(x.get("path_score", 0.0)),
                reverse=True,
            )

            top_paths = chunk_paths[:top_m]
            top_path_scores = [float(x.get("path_score", 0.0) or 0.0) for x in top_paths]
            base_score = float(sum(top_path_scores))

            seed_set = sorted({str(x.get("seed_entity", "") or "") for x in chunk_paths if x.get("seed_entity")})
            theme_set = sorted({str(x.get("theme_id", "") or "") for x in chunk_paths if x.get("theme_id")})
            micro_set = sorted({str(x.get("micro_id", "") or "") for x in chunk_paths if x.get("micro_id")})

            diversity_bonus = diversity_bonus_scale * (
                    max(0, len(seed_set) - 1)
                    + max(0, len(theme_set) - 1)
                    + max(0, len(micro_set) - 1)
            )

            multi_path_bonus = 0.0
            if len(chunk_paths) >= 2:
                multi_path_bonus = multi_path_bonus_scale * min(len(chunk_paths) - 1, 3)

            relation_focus_bonus = min(0.18, sum(float(x.get("relation_hit_score", 0.0) or 0.0) for x in top_paths))
            bridge_focus_bonus = min(0.14, sum(float(x.get("bridge_hit_score", 0.0) or 0.0) for x in top_paths))
            focus_bonus = min(0.24, sum(float(x.get("focus_hit_score", 0.0) or 0.0) for x in top_paths))
            focus_cov = max((float(x.get("focus_coverage", 0.0) or 0.0) for x in top_paths), default=0.0)
            focus_consensus_bonus = 0.0
            if focus_cov >= 0.50 and len(top_paths) >= 1:
                focus_consensus_bonus += float(getattr(self.parent, "routeb_reason_focus_consensus_bonus", 0.08))
            if relation_focus_bonus > 0.0 and bridge_focus_bonus > 0.0:
                focus_consensus_bonus += 0.05

            reasoning_chunk_score = (
                base_score + diversity_bonus + multi_path_bonus
                + relation_focus_bonus + bridge_focus_bonus + focus_bonus + focus_consensus_bonus
            )

            payload[chunk_key] = {
                "chunk_key": chunk_key,
                "reasoning_chunk_score": float(reasoning_chunk_score),
                "reasoning_paths": chunk_paths,  # 保留全部，展示时再截断
                "support_seed_entities": seed_set,
                "support_theme_ids": theme_set,
                "support_micro_ids": micro_set,
                "path_count": int(len(chunk_paths)),
                "top_path_score": float(top_path_scores[0] if top_path_scores else 0.0),
                "diversity_bonus": float(diversity_bonus),
                "multi_path_bonus": float(multi_path_bonus),
                "relation_focus_bonus": float(relation_focus_bonus),
                "bridge_focus_bonus": float(bridge_focus_bonus),
                "focus_bonus": float(focus_bonus),
                "focus_consensus_bonus": float(focus_consensus_bonus),
                "focus_coverage": float(focus_cov),
            }

        logger.info(
            f"[RouteB][Reason] aggregate paths->chunks: n_chunks={len(payload)}"
        )
        return payload
    #-------------------------------------------------------------
    #第三轮
    def _routeb_get_store(self) -> Dict[str, Any]:
        """
        统一从 self 上读取 RouteB / hypergraph 元数据。
        优先兼容当前工程里真实存在的 hhs_* 字段名。
        """
        # 1) 如果你后面主动挂了一个总 store，优先用它
        candidates = [
            getattr(self.parent, "routeb_store", None),
            getattr(self.parent, "routeb_reasoning_store", None),
            getattr(self.parent, "hypergraph_store", None),
            getattr(self.parent, "hypergraph_metadata", None),
            getattr(self.parent, "routeb_metadata", None),
            getattr(self.parent, "_hhs_hg_data", None),  # GraphRAG 里确实缓存了 hg
        ]
        for c in candidates:
            if isinstance(c, dict) and c:
                return c

        # 2) 兼容 HyperGraphData 对象
        hg = getattr(self.parent, "_hhs_hg_data", None)
        if hg is not None:
            out = {
                "chunk_to_micro_he_ids": getattr(hg, "chunk_to_micro_he_ids", {}) or {},
                "micro_he_to_chunks": getattr(hg, "micro_he_to_chunks", {}) or {},
                "entity_to_micro_he_ids": getattr(hg, "entity_to_micro_he_ids", {}) or {},
                "theme_hyperedges": getattr(hg, "theme_hyperedges", {}) or {},
                "theme_to_chunks": getattr(hg, "theme_to_chunks", {}) or {},
                "chunk_to_theme_ids": getattr(hg, "chunk_to_theme_ids", {}) or {},
                "chunk_to_entities": getattr(hg, "chunk_to_entities", {}) or {},
                "micro_he_to_entities": getattr(hg, "micro_he_to_entities", {}) or {},
            }
            if any(bool(v) for v in out.values()):
                return out

        # 3) 最重要：读取当前 HhsQuery 已经从 retriever_context 中拿到的 hhs_* 字段
        out = {
            "chunk_to_micro_he_ids": getattr(self.parent, "hhs_chunk_to_micro_he_ids", {}) or {},
            "micro_he_to_chunks": getattr(self.parent, "hhs_micro_he_to_chunks", {}) or {},
            "entity_to_micro_he_ids": getattr(self.parent, "hhs_entity_to_micro_he_ids", {}) or {},
            "theme_hyperedges": getattr(self.parent, "hhs_theme_hyperedges", {}) or {},
            "theme_to_chunks": getattr(self.parent, "hhs_theme_to_chunks", {}) or {},
            "chunk_to_theme_ids": getattr(self.parent, "hhs_chunk_to_theme_ids", {}) or {},
            "chunk_to_entities": getattr(self.parent, "hhs_chunk_to_entities", {}) or {},
            # 可选字段，没有也没关系
            "micro_he_to_entities": getattr(self.parent, "hhs_micro_he_to_entities", {}) or {},
        }
        return out

    def _routeb_extract_query_entities(
            self,
            query: str,
            subject: str,
            qtype: str,
    ) -> List[Dict[str, Any]]:
        """
        RouteB 的 seed entity 提取。
        当前先走保守策略：
        1) subject 本身优先
        2) query 中与 chunk/entity 字符串重叠的短语可后续再补
        Week2 先把 subject 稳定接进去即可。
        """
        seeds: List[Dict[str, Any]] = []

        subj = str(subject or "").strip()
        if subj:
            seeds.append({
                "entity": subj,
                "norm": self.helper.normalize_text(subj),
                "seed_score": 1.0,
                "seed_type": "subject",
            })

        # 可选：后续扩展 query 里的其他实体
        # Week2 第一版先不激进扩展，避免噪声进入 reasoning path。
        return seeds

    def _routeb_match_entity_keys(
            self,
            seed_entity: str,
            entity_to_micro_he_ids: Dict[str, Any],
    ) -> List[str]:
        """
        把 seed_entity 对齐到 store 里的 entity key。
        先做 normalize 后的严格匹配 + 包含匹配。
        """
        seed_norm = self.helper.normalize_text(seed_entity)
        if not seed_norm:
            return []

        exact = []
        fuzzy = []

        for ek in entity_to_micro_he_ids.keys():
            ek_str = str(ek)
            ek_norm = self.helper.normalize_text(ek_str)
            if not ek_norm:
                continue
            if ek_norm == seed_norm:
                exact.append(ek_str)
            elif seed_norm in ek_norm or ek_norm in seed_norm:
                fuzzy.append(ek_str)

        return exact if exact else fuzzy[:5]

    def _routeb_collect_theme_hits(
            self,
            entity_keys: List[str],
            store: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        从 entity 出发，收集关联 theme hyperedge。
        优先通过 chunk bridge:
            entity -> micro -> chunk -> theme
        """
        entity_to_micro_he_ids = self.helper.safe_dict(store.get("entity_to_micro_he_ids"))
        micro_he_to_chunks = self.helper.safe_dict(store.get("micro_he_to_chunks"))
        chunk_to_theme_ids = self.helper.safe_dict(store.get("chunk_to_theme_ids"))
        theme_hyperedges = self.helper.safe_dict(store.get("theme_hyperedges"))

        theme_score_map: Dict[str, Dict[str, Any]] = {}

        for ek in entity_keys:
            micro_ids = self.helper.safe_list(entity_to_micro_he_ids.get(ek, []))
            for mid in micro_ids:
                chunk_keys = self.helper.safe_list(micro_he_to_chunks.get(mid, []))
                for ck in chunk_keys:
                    theme_ids = self.helper.safe_list(chunk_to_theme_ids.get(ck, []))
                    for tid in theme_ids:
                        if tid not in theme_score_map:
                            meta = self.helper.safe_dict(theme_hyperedges.get(tid))
                            theme_score_map[tid] = {
                                "theme_id": tid,
                                "theme_score": 0.0,
                                "support_chunks": set(),
                                "support_micro_ids": set(),
                                "meta": meta,
                            }
                        theme_score_map[tid]["theme_score"] += 1.0
                        theme_score_map[tid]["support_chunks"].add(ck)
                        theme_score_map[tid]["support_micro_ids"].add(mid)

        hits = []
        for tid, info in theme_score_map.items():
            info["theme_score"] += 0.10 * min(len(info["support_chunks"]), 5)
            info["theme_score"] += 0.08 * min(len(info["support_micro_ids"]), 5)
            info["support_chunks"] = list(info["support_chunks"])
            info["support_micro_ids"] = list(info["support_micro_ids"])
            hits.append(info)

        hits.sort(key=lambda x: x["theme_score"], reverse=True)
        top_k = int(getattr(self, "routeb_reason_theme_top_k", 8))
        return hits[:top_k]

    def _routeb_collect_micro_hits(
            self,
            entity_keys: List[str],
            theme_hits: List[Dict[str, Any]],
            store: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        收集 micro hyperedge：
          entity -> micro
        然后用 theme support 做 cross-granularity boost
        """
        entity_to_micro_he_ids = self.helper.safe_dict(store.get("entity_to_micro_he_ids"))
        micro_he_to_chunks = self.helper.safe_dict(store.get("micro_he_to_chunks"))
        micro_he_to_entities = self.helper.safe_dict(store.get("micro_he_to_entities"))

        theme_chunk_union = set()
        theme_id_set = set()
        for th in theme_hits:
            theme_chunk_union.update(self.helper.safe_list(th.get("support_chunks", [])))
            theme_id_set.add(th.get("theme_id"))

        micro_score_map: Dict[str, Dict[str, Any]] = {}

        for ek in entity_keys:
            micro_ids = self.helper.safe_list(entity_to_micro_he_ids.get(ek, []))
            for mid in micro_ids:
                if mid not in micro_score_map:
                    micro_score_map[mid] = {
                        "micro_he_id": mid,
                        "micro_score": 0.0,
                        "support_entities": set(),
                        "support_chunks": set(),
                        "theme_overlap_chunks": 0,
                    }

                micro_score_map[mid]["support_entities"].add(ek)

                chunk_keys = self.helper.safe_list(micro_he_to_chunks.get(mid, []))
                micro_score_map[mid]["support_chunks"].update(chunk_keys)

                overlap = len(set(chunk_keys) & theme_chunk_union)
                micro_score_map[mid]["theme_overlap_chunks"] += overlap

                # 基础分
                micro_score_map[mid]["micro_score"] += 1.0
                micro_score_map[mid]["micro_score"] += 0.15 * min(len(chunk_keys), 5)
                micro_score_map[mid]["micro_score"] += 0.20 * min(overlap, 5)

                ents = self.helper.safe_list(micro_he_to_entities.get(mid, []))
                if ents:
                    micro_score_map[mid]["micro_score"] += 0.05 * min(len(ents), 5)

        hits = []
        for mid, info in micro_score_map.items():
            info["support_entities"] = list(info["support_entities"])
            info["support_chunks"] = list(info["support_chunks"])
            hits.append(info)

        hits.sort(key=lambda x: x["micro_score"], reverse=True)
        top_k = int(getattr(self, "routeb_reason_micro_top_k", 12))
        return hits[:top_k]

    def _routeb_score_path(
            self,
            seed_score: float,
            theme_score: float,
            micro_score: float,
            chunk_support_score: float,
            consistency_bonus: float,
    ) -> float:
        """
        reasoning path 主打分。
        """
        alpha = float(getattr(self, "routeb_reason_alpha", 0.20))
        beta = float(getattr(self, "routeb_reason_beta", 0.30))
        gamma = float(getattr(self, "routeb_reason_gamma", 0.30))
        delta = float(getattr(self, "routeb_reason_delta", 0.20))

        score = (
                alpha * max(seed_score, 0.0)
                + beta * max(theme_score, 0.0)
                + gamma * max(micro_score, 0.0)
                + delta * max(chunk_support_score, 0.0)
                + consistency_bonus
        )
        return float(score)

    def _routeb_build_reasoning_paths(
            self,
            query: str,
            subject: str,
            qtype: str,
            seed_info: Dict[str, Any],
            theme_score_map: Dict[str, float],
            micro_score_map: Dict[str, float],
            candidate_chunk_score_map: Dict[str, float],
            fused_chunk_records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        构建 RouteB reasoning raw paths:
            seed entity -> theme hyperedge -> micro hyperedge -> chunk

        这版加入了详细定位日志，用于排查：
            - theme id / micro id 是否语义一致
            - candidate_micro_ids 是否为空
            - joint_chunks 是否为空
            - chunk candidate 是否被 candidate_chunk_score_map 截空
        """

        # -------------------------
        # 0) 取元数据（尽量兼容）
        # -------------------------
        theme_to_chunks = getattr(self.parent, "hhs_theme_to_chunks", {}) or {}
        chunk_to_theme_ids = getattr(self.parent, "hhs_chunk_to_theme_ids", {}) or {}
        chunk_to_micro_he_ids = getattr(self.parent, "hhs_chunk_to_micro_he_ids", {}) or {}
        micro_he_to_chunks = getattr(self.parent, "hhs_micro_he_to_chunks", {}) or {}
        chunk_to_entities = getattr(self.parent, "hhs_chunk_to_entities", {}) or {}
        subject = str(subject or "")
        subject_l = subject.lower()

        record_map: Dict[str, Dict[str, Any]] = {}
        for r in fused_chunk_records or []:
            ck = str(r.get("chunk_key", "") or "")
            if ck:
                record_map[ck] = r

        canonical_chunk_to_micro_he_ids, canonical_micro_he_to_chunks, canonical_micro_score_map = self._canonicalize_micro_store(
            chunk_to_micro_he_ids=chunk_to_micro_he_ids,
            micro_he_to_chunks=micro_he_to_chunks,
            micro_score_map=micro_score_map,
        )

        logger.warning(
            f"[RouteB][Reason][BUILD][STORE] "
            f"theme_to_chunks={len(theme_to_chunks)} "
            f"chunk_to_theme_ids={len(chunk_to_theme_ids)} "
            f"chunk_to_micro_he_ids={len(canonical_chunk_to_micro_he_ids)} "
            f"micro_he_to_chunks={len(canonical_micro_he_to_chunks)} "
            f"chunk_to_entities={len(chunk_to_entities)} "
            f"candidate_chunk_score_map={len(candidate_chunk_score_map or {})} "
            f"record_map={len(record_map)}"
        )

        # -------------------------
        # 1) 整理 seed items
        # -------------------------
        seed_items: List[Dict[str, str]] = []
        relation_terms = [str(x).strip() for x in (seed_info.get("relation_terms", []) or []) if str(x).strip()]
        bridge_terms = [str(x).strip() for x in (seed_info.get("bridge_terms", []) or []) if str(x).strip()]
        answer_head = ""
        router = self.retrieval_router
        if router is not None and hasattr(router, "_extract_answer_head_v2"):
            try:
                answer_head = str(router._extract_answer_head_v2(query) or "").strip()
            except Exception:
                answer_head = ""

        def _add_seed(x: Any, seed_type: str):
            s = str(x or "").strip()
            if s:
                seed_items.append({"seed_entity": s, "seed_type": seed_type})

        _add_seed(subject, "subject")

        for x in (seed_info.get("entity_terms", []) or []):
            _add_seed(x, "entity_term")

        for x in (seed_info.get("theme_terms", []) or []):
            _add_seed(x, "theme_term")

        seen_seed = set()
        dedup_seed_items = []
        for x in seed_items:
            key = (x["seed_entity"].lower(), x["seed_type"])
            if key in seen_seed:
                continue
            seen_seed.add(key)
            dedup_seed_items.append(x)
        seed_items = dedup_seed_items

        focus_terms = self._routeb_collect_focus_terms(
            query=query,
            subject=subject,
            relation_terms=relation_terms,
            bridge_terms=bridge_terms,
            answer_head=answer_head,
        )

        logger.warning(
            f"[RouteB][Reason][BUILD][SEEDS] "
            f"n={len(seed_items)} "
            f"sample={seed_items[:10]} "
            f"focus_terms={focus_terms[:8]}"
        )

        # -------------------------
        # 2) top-k theme / micro
        # -------------------------
        ranked_themes = sorted(
            (theme_score_map or {}).items(),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )[: int(getattr(self.parent, "routeb_reason_theme_top_k", 8))]

        ranked_micros = sorted(
            (micro_score_map or {}).items(),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )[: int(getattr(self.parent, "routeb_reason_micro_top_k", 12))]

        top_theme_ids: Set[str] = set(str(k) for k, _ in ranked_themes)
        top_micro_ids: Set[str] = set(str(k) for k, _ in ranked_micros)

        theme_rank_map = {str(k): i + 1 for i, (k, _) in enumerate(ranked_themes)}
        micro_rank_map = {str(k): i + 1 for i, (k, _) in enumerate(ranked_micros)}

        logger.warning(
            f"[RouteB][Reason][BUILD][THEMES] "
            f"n={len(ranked_themes)} "
            f"top={ranked_themes[:10]}"
        )
        logger.warning(
            f"[RouteB][Reason][BUILD][MICROS] "
            f"n={len(ranked_micros)} "
            f"top={ranked_micros[:10]}"
        )

        # 这里是最关键的定位点：看 micro_score_map 的 key 到底像不像 micro_id
        sample_micro_keys = [str(k) for k, _ in ranked_micros[:10]]
        sample_micro_key_overlap_with_chunk = sum(1 for mids in canonical_chunk_to_micro_he_ids.values() if any(k in mids for k in sample_micro_keys))
        sample_micro_key_overlap_with_micro = sum(1 for k in sample_micro_keys if k in canonical_micro_he_to_chunks)

        logger.warning(
            f"[RouteB][Reason][BUILD][MICRO-KEY-CHECK] "
            f"sample_micro_keys={sample_micro_keys} "
            f"overlap_with_chunk_to_micro_he_ids_keys={sample_micro_key_overlap_with_chunk} "
            f"overlap_with_micro_he_to_chunks_keys={sample_micro_key_overlap_with_micro}"
        )

        # -------------------------
        # 3) 构建 raw paths
        # -------------------------
        paths: List[Dict[str, Any]] = []

        debug_theme_empty = 0
        debug_candidate_micro_empty = 0
        debug_joint_empty = 0
        debug_ranked_chunk_empty = 0
        debug_paths_per_seed = defaultdict(int)
        answer_head = str(answer_head or "")
        answer_head_l = answer_head.lower()

        def _micro_fallback_gate(chunk_key: str) -> bool:
            rec = record_map.get(str(chunk_key), {}) or {}
            text_l = str(rec.get("text", "") or "").lower()
            title_l = str(rec.get("title", "") or rec.get("page_title", "") or "").lower()

            if subject_l and (subject_l in text_l or subject_l in title_l):
                return True

            if answer_head_l and answer_head_l in text_l:
                return True

            if any(t and t in text_l for t in relation_terms[:4]):
                return True

            if any(t and t in text_l for t in bridge_terms[:3]):
                return True

            return float(candidate_chunk_score_map.get(str(chunk_key), 0.0) or 0.0) > 0.0

        for seed_item in seed_items:
            seed_entity = seed_item["seed_entity"]
            seed_type = seed_item["seed_type"]
            seed_entity_l = seed_entity.lower()

            logger.warning(
                f"[RouteB][Reason][BUILD][SEED-START] "
                f"seed_entity={seed_entity!r} seed_type={seed_type}"
            )

            theme_candidates = list(ranked_themes) if ranked_themes else [("__micro_fallback__", 0.0)]

            for theme_id, theme_sc in theme_candidates:
                theme_id = str(theme_id)
                using_theme_fallback = theme_id == "__micro_fallback__"
                theme_chunks = set(map(str, theme_to_chunks.get(theme_id, []) or [])) if not using_theme_fallback else set()

                if not using_theme_fallback and not theme_chunks:
                    debug_theme_empty += 1
                    logger.warning(
                        f"[RouteB][Reason][BUILD][THEME-EMPTY] "
                        f"seed={seed_entity!r} theme_id={theme_id!r} "
                        f"theme_score={float(theme_sc):.4f}"
                    )
                    continue

                # -------------------------------------------------
                # 从当前 theme 的 chunks 中收集所有 local micros
                # 再按 micro_score_map 排序，而不是硬要求命中 global top_micro_ids
                # -------------------------------------------------
                theme_local_micro_ids: Set[str] = set()
                for ck in theme_chunks:
                    for mid in (canonical_chunk_to_micro_he_ids.get(ck, []) or []):
                        mid = str(mid).strip()
                        if mid:
                            theme_local_micro_ids.add(mid)

                if using_theme_fallback:
                    candidate_micro_pairs = list(ranked_micros[: int(getattr(self.parent, "routeb_reason_micro_top_k", 12))])
                else:
                    candidate_micro_pairs = sorted(
                        [(mid, float(canonical_micro_score_map.get(mid, 0.0))) for mid in theme_local_micro_ids],
                        key=lambda x: x[1],
                        reverse=True,
                    )

                candidate_micro_ids: Set[str] = {
                    mid for mid, _ in
                    candidate_micro_pairs[: int(getattr(self.parent, "routeb_reason_micro_top_k", 12))]
                }

                if not candidate_micro_ids:
                    debug_candidate_micro_empty += 1

                    chunks_with_micro = 0
                    sample_theme_chunks = list(theme_chunks)[:8]
                    sample_theme_chunk_micro = {}
                    for ck in sample_theme_chunks:
                        mids = [str(x) for x in (canonical_chunk_to_micro_he_ids.get(ck, []) or [])]
                        if mids:
                            chunks_with_micro += 1
                        sample_theme_chunk_micro[ck] = mids[:5]

                    logger.warning(
                        f"[RouteB][Reason][BUILD][NO-CANDIDATE-MICRO] "
                        f"seed={seed_entity!r} theme_id={theme_id!r} "
                        f"theme_chunks={len(theme_chunks)} "
                        f"chunks_with_micro={chunks_with_micro} "
                        f"theme_local_micro_ids_n={len(theme_local_micro_ids)} "
                        f"candidate_micro_pairs_top={candidate_micro_pairs[:10]} "
                        f"sample_theme_chunks={sample_theme_chunks} "
                        f"sample_theme_chunk_micro={sample_theme_chunk_micro}"
                    )
                    continue

                for micro_id in candidate_micro_ids:
                    micro_sc = float(canonical_micro_score_map.get(micro_id, 0.0))
                    micro_chunks = set(map(str, canonical_micro_he_to_chunks.get(micro_id, []) or []))

                    if not micro_chunks:
                        logger.warning(
                            f"[RouteB][Reason][BUILD][MICRO-EMPTY] "
                            f"seed={seed_entity!r} theme_id={theme_id!r} micro_id={micro_id!r} "
                            f"micro_score={micro_sc:.4f}"
                        )
                        continue

                    joint_chunks = set(micro_chunks) if using_theme_fallback else (theme_chunks & micro_chunks)
                    if not joint_chunks:
                        debug_joint_empty += 1
                        logger.warning(
                            f"[RouteB][Reason][BUILD][JOINT-EMPTY] "
                            f"seed={seed_entity!r} theme_id={theme_id!r} micro_id={micro_id!r} "
                            f"theme_chunks={len(theme_chunks)} micro_chunks={len(micro_chunks)} "
                            f"theme_sample={list(theme_chunks)[:8]} "
                            f"micro_sample={list(micro_chunks)[:8]}"
                        )
                        continue

                    if using_theme_fallback:
                        joint_chunks = {ck for ck in joint_chunks if _micro_fallback_gate(ck)}
                        if not joint_chunks:
                            debug_joint_empty += 1
                            continue

                    # -------------------------------------------------
                    # 对 joint_chunks 打分：
                    # 1) 优先用 candidate_chunk_score_map 里的已有分数
                    # 2) 若为 0，则给一个很小的 reasoning prior，避免被直接截空
                    # -------------------------------------------------
                    reason_chunk_zero_prior = float(getattr(self.parent, "routeb_reason_chunk_zero_prior", 0.05))

                    ranked_chunk_candidates = []
                    for ck in joint_chunks:
                        base_chunk_sc = float(candidate_chunk_score_map.get(ck, 0.0) or 0.0)

                        # 如果当前 chunk 不在 candidate pool 或分数为 0，
                        # 但它确实位于 theme ∩ micro joint 中，则给一个弱先验分
                        if base_chunk_sc <= 0.0:
                            base_chunk_sc = reason_chunk_zero_prior

                        ranked_chunk_candidates.append((ck, base_chunk_sc))

                    ranked_chunk_candidates = sorted(
                        ranked_chunk_candidates,
                        key=lambda kv: kv[1],
                        reverse=True,
                    )[: int(getattr(self.parent, "routeb_reason_chunk_top_k", 20))]

                    if not ranked_chunk_candidates:
                        debug_ranked_chunk_empty += 1
                        sample_joint = list(joint_chunks)[:10]
                        sample_joint_scores = {ck: float(candidate_chunk_score_map.get(ck, 0.0) or 0.0) for ck in
                                               sample_joint}
                        logger.warning(
                            f"[RouteB][Reason][BUILD][NO-RANKED-CHUNK] "
                            f"seed={seed_entity!r} theme_id={theme_id!r} micro_id={micro_id!r} "
                            f"joint_chunks={len(joint_chunks)} "
                            f"sample_joint={sample_joint} "
                            f"sample_joint_scores={sample_joint_scores} "
                            f"zero_prior={reason_chunk_zero_prior}"
                        )
                        continue

                    # 统计一下：有多少 chunk 原始是 0 分，被 prior 托起来了
                    num_zero_promoted = sum(
                        1 for ck, _sc in ranked_chunk_candidates
                        if float(candidate_chunk_score_map.get(ck, 0.0) or 0.0) <= 0.0
                    )


                    for chunk_rank, (chunk_key, chunk_sc) in enumerate(ranked_chunk_candidates, 1):
                        ents = [str(x) for x in (chunk_to_entities.get(chunk_key, []) or [])]
                        ent_l_set = {x.lower() for x in ents}

                        path = {
                            "seed_entity": seed_entity,
                            "seed_type": seed_type,
                            "theme_id": theme_id,
                            "micro_id": str(micro_id),
                            "chunk_key": str(chunk_key),

                            "entity_score": 0.0,
                            "theme_score": float(theme_sc),
                            "micro_score": float(micro_sc),
                            "chunk_score": float(chunk_sc),

                            "cross_gran_bonus": 0.0,
                            "subject_bonus": 0.0,
                            "identity_bonus": 0.0,

                            "path_score": 0.0,

                            "theme_rank": int(theme_rank_map.get(theme_id, 9999)),
                            "micro_rank": int(micro_rank_map.get(str(micro_id), 9999)),
                            "chunk_rank": int(chunk_rank),

                            "chunk_entities": ents,
                            "seed_hit_in_chunk_entities": seed_entity_l in ent_l_set,

                            # 新增：标记这个 chunk 是否来自 zero prior
                            "chunk_score_from_prior": bool(
                                float(candidate_chunk_score_map.get(chunk_key, 0.0) or 0.0) <= 0.0),
                            "relation_terms": list(relation_terms),
                            "bridge_terms": list(bridge_terms),
                            "answer_head": answer_head,
                            "focus_terms": list(focus_terms),
                        }
                        paths.append(path)
                        debug_paths_per_seed[seed_entity] += 1

            logger.warning(
                f"[RouteB][Reason][BUILD][SEED-END] "
                f"seed_entity={seed_entity!r} paths_built={debug_paths_per_seed[seed_entity]}"
            )

        logger.warning(
            f"[RouteB][Reason][BUILD][SUMMARY] "
            f"raw_paths={len(paths)} "
            f"theme_empty={debug_theme_empty} "
            f"candidate_micro_empty={debug_candidate_micro_empty} "
            f"joint_empty={debug_joint_empty} "
            f"ranked_chunk_empty={debug_ranked_chunk_empty} "
            f"paths_per_seed={dict(debug_paths_per_seed)}"
        )

        logger.info(
            f"[RouteB][Reason] build raw paths: n={len(paths)} "
            f"seeds={len(seed_items)} themes={len(ranked_themes)} micros={len(ranked_micros)}"
        )
        return paths

    def _routeb_merge_structure_and_reasoning(
            self,
            structure_chunk_score_map: Dict[str, float],
            reasoning_chunk_payload: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        合并 structure branch 与 reasoning branch。
        """

        structure_chunk_score_map = structure_chunk_score_map or {}
        reasoning_chunk_payload = reasoning_chunk_payload or {}

        reasoning_chunk_score_map = {
            ck: float(v.get("reasoning_chunk_score", 0.0) or 0.0)
            for ck, v in reasoning_chunk_payload.items()
        }

        ranked_chunks_structure = sorted(
            structure_chunk_score_map.items(),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )

        ranked_chunks_reasoning = sorted(
            reasoning_chunk_score_map.items(),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )

        merge_weight = float(getattr(self.parent, "routeb_reason_merge_weight", 0.25))
        top_reason_bonus = float(getattr(self.parent, "routeb_reason_top_reason_bonus", 0.12))
        focus_penetration_scale = float(getattr(self.parent, "routeb_reason_focus_penetration_scale", 0.18))

        reason_rank_map = {str(ck): idx + 1 for idx, (ck, _sc) in enumerate(ranked_chunks_reasoning)}
        all_chunk_keys = set(structure_chunk_score_map.keys()) | set(reasoning_chunk_score_map.keys())
        merged_chunk_score_map: Dict[str, float] = {}

        for ck in all_chunk_keys:
            s_sc = float(structure_chunk_score_map.get(ck, 0.0) or 0.0)
            r_sc = float(reasoning_chunk_score_map.get(ck, 0.0) or 0.0)
            reason_payload = reasoning_chunk_payload.get(ck, {}) or {}
            focus_cov = float(reason_payload.get("focus_coverage", 0.0) or 0.0)
            reason_rank = reason_rank_map.get(str(ck))
            penetration_bonus = 0.0
            if reason_rank is not None and reason_rank <= 3:
                penetration_bonus += top_reason_bonus / float(reason_rank)
            if focus_cov > 0.0:
                penetration_bonus += focus_penetration_scale * min(1.0, focus_cov)
            if s_sc <= 0.0 and r_sc > 0.0 and focus_cov >= 0.34:
                penetration_bonus += 0.08
            merged_sc = s_sc + merge_weight * r_sc + penetration_bonus
            merged_chunk_score_map[ck] = float(merged_sc)

        ranked_chunks_merged = sorted(
            merged_chunk_score_map.items(),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )

        logger.info(
            f"[RouteB][Reason] merge structure+reasoning: "
            f"structure={len(ranked_chunks_structure)} "
            f"reason={len(ranked_chunks_reasoning)} "
            f"merged={len(ranked_chunks_merged)} "
            f"lambda={merge_weight:.4f}"
        )

        return {
            "merged_chunk_score_map": merged_chunk_score_map,
            "reasoning_chunk_score_map": reasoning_chunk_score_map,
            "ranked_chunks_structure": ranked_chunks_structure,
            "ranked_chunks_reasoning": ranked_chunks_reasoning,
            "ranked_chunks_merged": ranked_chunks_merged,
        }

    def _routeb_build_reasoning_debug_payload(
            self,
            paths_raw: List[Dict[str, Any]],
            paths_kept: List[Dict[str, Any]],
            reasoning_chunk_payload: Dict[str, Dict[str, Any]],
            merge_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        统一 RouteB reasoning debug 输出。
        """

        def _trim_path(p: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "seed_entity": p.get("seed_entity", ""),
                "seed_type": p.get("seed_type", ""),
                "theme_id": p.get("theme_id", ""),
                "micro_id": p.get("micro_id", ""),
                "chunk_key": p.get("chunk_key", ""),
                "entity_score": float(p.get("entity_score", 0.0) or 0.0),
                "theme_score": float(p.get("theme_score", 0.0) or 0.0),
                "micro_score": float(p.get("micro_score", 0.0) or 0.0),
                "chunk_score": float(p.get("chunk_score", 0.0) or 0.0),
                "cross_gran_bonus": float(p.get("cross_gran_bonus", 0.0) or 0.0),
                "subject_bonus": float(p.get("subject_bonus", 0.0) or 0.0),
                "identity_bonus": float(p.get("identity_bonus", 0.0) or 0.0),
                "path_score": float(p.get("path_score", 0.0) or 0.0),
            }

        def _trim_chunk(x: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "chunk_key": x.get("chunk_key", ""),
                "reasoning_chunk_score": float(x.get("reasoning_chunk_score", 0.0) or 0.0),
                "path_count": int(x.get("path_count", 0) or 0),
                "top_path_score": float(x.get("top_path_score", 0.0) or 0.0),
                "support_seed_entities": list(x.get("support_seed_entities", []) or []),
                "support_theme_ids": list(x.get("support_theme_ids", []) or []),
                "support_micro_ids": list(x.get("support_micro_ids", []) or []),
            }

        top_paths = sorted(
            paths_kept or [],
            key=lambda x: float(x.get("path_score", 0.0)),
            reverse=True,
        )[:10]

        top_reason_chunks = sorted(
            reasoning_chunk_payload.values(),
            key=lambda x: float(x.get("reasoning_chunk_score", 0.0)),
            reverse=True,
        )[:10]

        top_merged = (merge_result or {}).get("ranked_chunks_merged", [])[:10]

        debug_payload = {
            "enabled": bool(getattr(self, "routeb_enable_reasoning", False)),
            "num_paths_raw": int(len(paths_raw or [])),
            "num_paths_kept": int(len(paths_kept or [])),
            "num_reasoning_chunks": int(len(reasoning_chunk_payload or {})),

            "alpha": float(getattr(self, "routeb_reason_alpha", 0.20)),
            "beta": float(getattr(self, "routeb_reason_beta", 0.30)),
            "gamma": float(getattr(self, "routeb_reason_gamma", 0.30)),
            "delta": float(getattr(self, "routeb_reason_delta", 0.20)),
            "merge_weight": float(getattr(self, "routeb_reason_merge_weight", 0.25)),

            "top_paths": [_trim_path(x) for x in top_paths],
            "top_chunks_reasoning": [_trim_chunk(x) for x in top_reason_chunks],
            "top_chunks_merged": [
                {"chunk_key": str(k), "merged_score": float(v or 0.0)}
                for k, v in top_merged
            ],
        }
        return debug_payload

    async def _routeb_attach_chunk_texts(
            self,
            chunk_records: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """
        给 RouteB reasoning / structure 的 chunk records 补 text。

        兼容两种输入：
        1) 旧版：
            List[Dict[str, Any]]
            例如：
            [
                {"chunk_key": "...", "score": 0.8, ...},
                ...
            ]

        2) 新版：
            Dict[str, Dict[str, Any]]
            例如：
            {
                "chunk_key_1": {
                    "chunk_key": "chunk_key_1",
                    "reasoning_chunk_score": 0.9,
                    "reasoning_paths": [...],
                    ...
                },
                ...
            }

        统一输出：
            List[Dict[str, Any]]
        """
        if not chunk_records:
            return []

        # -------------------------------------------------
        # 1) 统一转成 list[dict]
        # -------------------------------------------------
        normalized_records: List[Dict[str, Any]] = []

        if isinstance(chunk_records, dict):
            for ck, payload in chunk_records.items():
                rr = dict(payload or {})
                rr["chunk_key"] = str(rr.get("chunk_key", "") or ck).strip()

                # 兼容新版 reasoning payload 的字段
                if "score" not in rr and "reasoning_chunk_score" in rr:
                    try:
                        rr["score"] = float(rr.get("reasoning_chunk_score", 0.0) or 0.0)
                    except Exception:
                        rr["score"] = 0.0

                if "final_score" not in rr and "score" in rr:
                    try:
                        rr["final_score"] = float(rr.get("score", 0.0) or 0.0)
                    except Exception:
                        rr["final_score"] = 0.0

                normalized_records.append(rr)
        else:
            normalized_records = [dict(x or {}) for x in chunk_records]

        if not normalized_records:
            return []

        # -------------------------------------------------
        # 2) 提取 chunk keys
        # -------------------------------------------------
        keys = [
            str(x.get("chunk_key", "")).strip()
            for x in normalized_records
            if str(x.get("chunk_key", "")).strip()
        ]

        fetched_map: Dict[str, str] = {}
        if keys:
            try:
                fetched_map = await self._fetch_chunks_by_keys(keys)
            except Exception as e:
                logger.warning(f"[RouteB-Reason] fetch chunk texts failed: {e}")
                fetched_map = {}

        # -------------------------------------------------
        # 3) 回填 text
        # -------------------------------------------------
        out: List[Dict[str, Any]] = []
        for rec in normalized_records:
            rr = dict(rec)
            ck = str(rr.get("chunk_key", "")).strip()

            text = fetched_map.get(ck, "") or rr.get("text", "") or ""
            rr["text"] = text

            # 可选：顺手补一个 title，方便 debug / 后续显示
            if "title" not in rr or not rr.get("title"):
                rr["title"] = text.split("\n", 1)[0].strip() if text else ""

            out.append(rr)

        return out

    def _routeb_summarize_paths_for_debug(
            self,
            top_paths: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        out = []
        for p in top_paths[:10]:
            out.append({
                "seed_entity": p.get("seed_entity", ""),
                "theme_id": p.get("theme_id", ""),
                "micro_he_id": p.get("micro_he_id", ""),
                "chunk_key": p.get("chunk_key", ""),
                "theme_score": round(float(p.get("theme_score", 0.0)), 4),
                "micro_score": round(float(p.get("micro_score", 0.0)), 4),
                "path_score": round(float(p.get("path_score", 0.0)), 4),
            })
        return out

