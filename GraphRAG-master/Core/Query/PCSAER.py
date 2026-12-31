from typing import List, Dict, Optional, Any


def _compute_path_level_metrics(self, query: str, subject: str, gold_answers: List[str], retrieval_out: Dict[str, Any],
                                sample: Optional[Dict[str, Any]], task_spec: Dict[str, Any]) -> Dict[str, Any]:
    sample_payload = self._coerce_sample_payload(sample=sample, dataset_hint=str(
        (task_spec or {}).get("dataset_hint", "auto") or "auto"), query=query)
    dataset = self._resolve_dataset_name(sample=sample_payload,
                                         dataset_hint=str((task_spec or {}).get("dataset_hint", "auto") or "auto"))
    task_family = str((task_spec or {}).get("task_family", "") or "")
    applicable = dataset in {"hotpotqa", "musique", "multihop_rag", "multihop_rag_summary"} or task_family in {
        "multi_hop", "comparison", "temporal"}
    if not applicable:
        return {
            "path_triple_recall": None,
            "answer_entity_recall": None,
            "path_completeness_score": None,
            "path_metric_applicable": False,
        }

    support_payload = self._supporting_fact_strings(sample_payload)
    support_titles = self._normalize_string_list(support_payload.get("titles") or [])
    support_texts = self._normalize_string_list(support_payload.get("texts") or [])

    bridge_nodes: List[str] = []
    for key in ("bridge_entities", "decomposition_subjects", "comparison_pair"):
        vals = (task_spec or {}).get(key, []) or []
        if isinstance(vals, (list, tuple)):
            bridge_nodes.extend([str(x).strip() for x in vals if str(x).strip()])
    bridge_nodes = self._unique_surfaces(bridge_nodes, max_n=6)

    answer_entities = self._normalize_string_list(gold_answers or sample_payload.get("answers") or [])
    bad_answers = {"yes", "no", "true", "false", "unknown", "insufficient information"}
    answer_entities = [x for x in self._unique_surfaces(answer_entities, max_n=6) if
                       self._normalize_path_metric_surface(x) not in bad_answers]

    nodes: List[str] = []
    if str(subject or "").strip():
        nodes.append(str(subject).strip())
    nodes.extend(support_titles[:4])
    nodes.extend(bridge_nodes[:4])
    if answer_entities:
        nodes.append(answer_entities[0])
    nodes = self._unique_surfaces(nodes, max_n=8)
    gold_triples = []
    if len(nodes) >= 3:
        for i in range(len(nodes) - 2):
            gold_triples.append((nodes[i], nodes[i + 1], nodes[i + 2]))
    elif len(nodes) == 2 and support_texts:
        gold_triples.append((nodes[0], support_texts[0], nodes[1]))
    gold_triples = gold_triples[:6]

    blobs = self._retrieval_text_blobs_for_path_metric(retrieval_out, top_k=10)
    matched_triples = 0
    for triple in gold_triples:
        if all(any(self._surface_in_blob(blob, node) for blob in blobs) for node in triple):
            matched_triples += 1
    ptr = (matched_triples / len(gold_triples)) if gold_triples else None

    matched_answers = 0
    for ans in answer_entities:
        if any(self._surface_in_blob(blob, ans) for blob in blobs):
            matched_answers += 1
    aer = (matched_answers / len(answer_entities)) if answer_entities else None

    subject_hit = bool(str(subject or "").strip()) and any(self._surface_in_blob(blob, subject) for blob in blobs)
    title_hit = any(
        any(self._surface_in_blob(blob, title) for blob in blobs) for title in support_titles[:4] if str(title).strip())
    bridge_hit = any(
        any(self._surface_in_blob(blob, node) for blob in blobs) for node in bridge_nodes if str(node).strip())
    answer_hit = matched_answers > 0
    bridge_comp = 1 if bridge_hit else 0
    title_comp = 1 if title_hit else 0
    subject_comp = 1 if subject_hit else 0
    answer_comp = 1 if answer_hit else 0
    pcs_cfg = self._resolve_pcs_metric_config()
    pcs = None
    if bool(pcs_cfg.get("enable_pcs", True)):
        pcs = (
                float(pcs_cfg.get("pcs_bridge_weight", 0.4) or 0.4) * bridge_comp
                + float(pcs_cfg.get("pcs_title_weight", 0.2) or 0.2) * title_comp
                + float(pcs_cfg.get("pcs_subject_weight", 0.2) or 0.2) * subject_comp
                + float(pcs_cfg.get("pcs_answer_weight", 0.2) or 0.2) * answer_comp
        )
    return {
        "path_triple_recall": round(float(ptr), 6) if ptr is not None else None,
        "answer_entity_recall": round(float(aer), 6) if aer is not None else None,
        "path_completeness_score": round(float(pcs), 6) if pcs is not None else None,
        "path_metric_applicable": True,
        "gold_path_triple_count": len(gold_triples),
        "matched_path_triple_count": matched_triples,
        "gold_answer_entity_count": len(answer_entities),
        "matched_answer_entity_count": matched_answers,
        "path_bridge_component_hit": int(bridge_comp),
        "path_title_component_hit": int(title_comp),
        "path_subject_component_hit": int(subject_comp),
        "path_answer_component_hit": int(answer_comp),
        "path_component_hit_count": int(bridge_comp + title_comp + subject_comp + answer_comp),
        "pcs_weights": pcs_cfg,
    }
