import html
import re
from typing import Any, Dict, List, Tuple

import streamlit as st
import streamlit.components.v1 as components


# =====================================================
# Common helpers
# =====================================================

def _safe_str(value: Any) -> str:
    return str(value or "").strip()


def _clean_unit_text(text: Any) -> str:
    """
    APP-FIX-2.1: front-end display normalization.
    Handles both real line breaks and literal escaped sequences, including
    repeated escaping such as "\\\\n".
    """
    s = str(text or "")

    # Decode common escaped whitespace conservatively, without decoding arbitrary unicode.
    for _ in range(4):
        s2 = re.sub(r"\\+[nrt]", " ", s)
        s2 = s2.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
        if s2 == s:
            break
        s = s2

    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()

    m = re.search(r"\bUnit:\s*\d+\s*(.*)$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m = re.search(r"\bUnit\s+\d+\s*(.*)$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    return s


def _shorten(text: Any, max_chars: int = 90) -> str:
    s = _clean_unit_text(text)
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "..."


def _dot_escape(text: Any) -> str:
    s = _clean_unit_text(text)
    s = s.replace("\\", " ")
    s = s.replace('"', "'")
    return s


def _svg_escape(value: Any) -> str:
    return html.escape(_clean_unit_text(value), quote=True)


def _node_label(node: Dict[str, Any]) -> str:
    ntype = _safe_str(node.get("type"))
    label = _safe_str(node.get("label"))
    preview = _safe_str(node.get("preview"))
    text = _safe_str(node.get("text"))
    node_id = _safe_str(node.get("id"))

    if ntype == "chunk":
        return _clean_unit_text(preview or text or label or node_id)
    if ntype == "query":
        return label or "Question"
    if ntype == "answer":
        return label or "Answer"
    return _clean_unit_text(label or preview or text or node_id)


def _wrap_words(label: Any, max_chars_per_line: int = 24, max_lines: int = 2) -> List[str]:
    text = _clean_unit_text(label)
    if not text:
        return [""]

    # For short labels, keep one line.
    if len(text) <= max_chars_per_line:
        return [text]

    words = text.split()
    lines: List[str] = []
    cur = ""
    for word in words:
        if len(cur) + len(word) + (1 if cur else 0) <= max_chars_per_line:
            cur = f"{cur} {word}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = word
        if len(lines) >= max_lines:
            break
    if cur and len(lines) < max_lines:
        lines.append(cur)

    if not lines:
        lines = [text[:max_chars_per_line]]

    # Add ellipsis to last line if content was truncated.
    joined = " ".join(lines)
    if len(joined) < len(text) and not lines[-1].endswith("..."):
        lines[-1] = lines[-1].rstrip(" .") + "..."
    return lines[:max_lines]


def _svg_multiline_text(x: float, y: float, label: Any, *, font_size: int = 12, max_chars_per_line: int = 24, max_lines: int = 2, fill: str = "#222") -> str:
    lines = _wrap_words(label, max_chars_per_line=max_chars_per_line, max_lines=max_lines)
    if len(lines) == 1:
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" '
            f'font-size="{font_size}" font-family="Arial, Microsoft YaHei" fill="{fill}">{_svg_escape(lines[0])}</text>'
        )
    start_y = y - (len(lines) - 1) * font_size * 0.55
    parts = [
        f'<text x="{x:.1f}" y="{start_y:.1f}" text-anchor="middle" '
        f'font-size="{font_size}" font-family="Arial, Microsoft YaHei" fill="{fill}">'
    ]
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else font_size * 1.15
        parts.append(f'<tspan x="{x:.1f}" dy="{dy:.1f}">{_svg_escape(line)}</tspan>')
    parts.append('</text>')
    return "".join(parts)


# =====================================================
# Path rendering
# =====================================================

def _path_to_nodes(path_item: Any) -> List[str]:
    if isinstance(path_item, dict):
        path_nodes = path_item.get("path_nodes", []) or []
        if isinstance(path_nodes, list) and path_nodes:
            return [_shorten(x, 80) for x in path_nodes if _clean_unit_text(x)]

        raw_path = path_item.get("raw_path", {}) or {}
        selected_evidence = raw_path.get("selected_evidence", []) or []
        if isinstance(selected_evidence, list) and selected_evidence:
            nodes: List[str] = []
            seed_entities = path_item.get("seed_entities", []) or []
            if seed_entities:
                nodes.append(_shorten(seed_entities[0], 50))
            for ev in selected_evidence:
                if isinstance(ev, dict):
                    preview = ev.get("preview") or ev.get("text") or ev.get("chunk_key")
                    if preview:
                        nodes.append(_shorten(preview, 80))
            terminal_answer = raw_path.get("terminal_answer")
            if terminal_answer:
                ans = f"Answer: {_clean_unit_text(terminal_answer)}"
                if not nodes or _clean_unit_text(terminal_answer).lower() not in nodes[-1].lower():
                    nodes.append(ans)
            if nodes:
                return nodes

        preview = _safe_str(path_item.get("preview"))
        if preview:
            if "→" in preview or "->" in preview:
                parts = [p.strip() for p in re.split(r"\s*(?:→|->)\s*", preview) if p.strip()]
                if parts:
                    return [_shorten(p, 80) for p in parts]
            return [_shorten(preview, 90)]

    if isinstance(path_item, (list, tuple)):
        return [_shorten(x, 80) for x in path_item if _clean_unit_text(x)]

    text = _clean_unit_text(path_item)
    if text:
        return [_shorten(text, 90)]
    return []


def _render_path_graph(path_items: List[Dict[str, Any]]) -> None:
    if not path_items:
        st.info("暂无结构化推理路径。")
        return

    nodes = path_items and _path_to_nodes(path_items[0]) or []
    if len(nodes) == 1:
        st.info(nodes[0])
        return

    dot = "digraph G {\n"
    dot += '  graph [rankdir=LR, splines=ortho, overlap=false, nodesep=0.30, ranksep=0.45, margin=0.03];\n'
    dot += '  node [shape=box, style="rounded,filled", fontname="Microsoft YaHei", fontsize=10, margin="0.08,0.05"];\n'
    dot += '  edge [fontname="Microsoft YaHei", fontsize=8, arrowsize=0.7];\n'

    for idx, node_text in enumerate(nodes):
        node_id = f"n{idx}"
        label = _shorten(node_text, 46)
        fillcolor = "#E8F0FE"
        if idx == 0:
            fillcolor = "#FFF3CD"
        elif idx == len(nodes) - 1:
            fillcolor = "#D1E7DD"

        dot += f'  "{node_id}" [label="{_dot_escape(label)}", fillcolor="{fillcolor}"];\n'
        if idx > 0:
            prev_id = f"n{idx - 1}"
            edge_label = "supports" if idx < len(nodes) - 1 else "leads to"
            dot += f'  "{prev_id}" -> "{node_id}" [label="{edge_label}"];\n'

    dot += "}"
    st.graphviz_chart(dot, use_container_width=True)

    st.markdown("#### 路径节点")
    st.dataframe(
        [{"step": i + 1, "node": _clean_unit_text(node)} for i, node in enumerate(nodes)],
        use_container_width=True,
    )


# =====================================================
# True hypergraph rendering: hyperedges enclose node sets
# =====================================================

def _fallback_hypergraph(result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    subject = _clean_unit_text(result.get("subject", "")) or "Question subject"
    answer = _clean_unit_text(result.get("answer") or result.get("pred_answer") or "Answer")

    nodes = [
        {"id": "entity_subject", "label": subject, "type": "entity"},
        {"id": "answer", "label": f"Answer: {answer}", "type": "answer"},
    ]

    buckets: Dict[str, List[Dict[str, Any]]] = {"subject_anchor": [], "bridge_evidence": [], "answer_evidence": []}
    for ev in evidence or []:
        if isinstance(ev, dict) and ev.get("evidence_role") in buckets:
            buckets[ev.get("evidence_role")].append(ev)

    subject_id = None
    bridge_ids: List[str] = []
    answer_id = None

    if buckets["subject_anchor"]:
        subject_id = "chunk_subject_1"
        ev = buckets["subject_anchor"][0]
        nodes.append({"id": subject_id, "label": _shorten(ev.get("preview") or ev.get("text"), 80), "type": "chunk", "evidence_role": "subject_anchor"})
    for i, ev in enumerate(buckets["bridge_evidence"][:2], start=1):
        nid = f"chunk_bridge_{i}"
        bridge_ids.append(nid)
        nodes.append({"id": nid, "label": _shorten(ev.get("preview") or ev.get("text"), 80), "type": "chunk", "evidence_role": "bridge_evidence"})
    if buckets["answer_evidence"]:
        answer_id = "chunk_answer_1"
        ev = buckets["answer_evidence"][0]
        nodes.append({"id": answer_id, "label": _shorten(ev.get("preview") or ev.get("text"), 80), "type": "chunk", "evidence_role": "answer_evidence"})

    hyperedges = []
    if subject_id:
        hyperedges.append({"id": "he_subject", "label": "Micro hyperedge: subject anchor", "type": "micro_hyperedge", "members": ["entity_subject", subject_id], "color": "#8ecae6"})
    if subject_id and bridge_ids:
        hyperedges.append({"id": "he_bridge", "label": "Theme hyperedge: bridge support", "type": "theme_hyperedge", "members": [subject_id, *bridge_ids], "color": "#cdb4db"})
    if answer_id:
        members = bridge_ids[:1] + [answer_id, "answer"]
        if len(members) >= 2:
            hyperedges.append({"id": "he_answer", "label": "Micro hyperedge: answer evidence", "type": "micro_hyperedge", "members": members, "color": "#90e0ef"})

    return {"graph_type": "frontend_true_evidence_hypergraph", "nodes": nodes, "hyperedges": hyperedges}


def _normalize_hypergraph_payload(graph: Dict[str, Any], result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(graph, dict):
        return _fallback_hypergraph(result, evidence)
    nodes = [n for n in (graph.get("nodes", []) or []) if isinstance(n, dict)]
    hyperedges = [h for h in (graph.get("hyperedges", []) or []) if isinstance(h, dict)]
    if nodes and hyperedges:
        return {
            "graph_type": graph.get("graph_type", "application_true_evidence_hypergraph"),
            "nodes": nodes,
            "hyperedges": hyperedges,
            "counts": graph.get("counts", {}) or {},
        }
    return _fallback_hypergraph(result, evidence)


def _node_category(node: Dict[str, Any]) -> str:
    ntype = _safe_str(node.get("type"))
    role = _safe_str(node.get("evidence_role"))
    if ntype == "entity":
        return "entity"
    if ntype == "answer":
        return "answer"
    if role == "subject_anchor":
        return "subject"
    if role == "bridge_evidence":
        return "bridge"
    if role == "answer_evidence":
        return "answer_chunk"
    return ntype or "node"


def _build_display_maps(nodes: List[Dict[str, Any]], hyperedges: List[Dict[str, Any]]) -> Tuple[Dict[str, str], Dict[str, str]]:
    node_map: Dict[str, str] = {}
    he_map: Dict[str, str] = {}
    for i, n in enumerate(nodes, start=1):
        nid = _safe_str(n.get("id"))
        if nid:
            node_map[nid] = f"N{i}"
    for i, h in enumerate(hyperedges, start=1):
        hid = _safe_str(h.get("id"))
        if hid:
            he_map[hid] = f"H{i}"
    return node_map, he_map


def _compute_hypergraph_layout(nodes: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {"entity": [], "subject": [], "bridge": [], "answer_chunk": [], "answer": [], "other": []}
    for n in nodes:
        cat = _node_category(n)
        by_cat.setdefault(cat if cat in by_cat else "other", []).append(n)

    layout: Dict[str, Dict[str, Any]] = {}

    def place(n: Dict[str, Any], cx: float, cy: float, r: float = 21) -> None:
        nid = _safe_str(n.get("id"))
        if not nid:
            return
        layout[nid] = {
            "cx": cx,
            "cy": cy,
            "r": r,
            "label": _shorten(_node_label(n), 100),
            "type": _safe_str(n.get("type")),
            "role": _safe_str(n.get("evidence_role")),
        }

    # More compact placement with stronger overlap between shared-member hyperedges.
    if by_cat["entity"]:
        place(by_cat["entity"][0], 140, 200, 24)
    if by_cat["subject"]:
        place(by_cat["subject"][0], 305, 208, 24)
    bridge_positions = [(495, 155), (495, 245), (610, 200)]
    for i, n in enumerate(by_cat["bridge"][:3]):
        x, y = bridge_positions[i]
        place(n, x, y, 23)
    if by_cat["answer_chunk"]:
        place(by_cat["answer_chunk"][0], 745, 210, 24)
    if by_cat["answer"]:
        place(by_cat["answer"][0], 935, 208, 25)

    rest = []
    for cat in ["subject", "bridge", "answer_chunk", "other"]:
        rest.extend(by_cat.get(cat, [])[1 if cat != "bridge" else 3:])
    for i, n in enumerate(rest[:5]):
        place(n, 255 + (i % 4) * 165, 330 + (i // 4) * 52, 21)

    return layout


def _irregular_blob_path(left: float, top: float, right: float, bottom: float, variant: int = 0) -> str:
    w = right - left
    h = bottom - top
    if variant % 3 == 0:
        return (
            f"M {left + 0.18*w:.1f},{top + 0.10*h:.1f} "
            f"C {left - 0.06*w:.1f},{top + 0.24*h:.1f} {left + 0.00*w:.1f},{top + 0.86*h:.1f} {left + 0.22*w:.1f},{bottom - 0.04*h:.1f} "
            f"C {left + 0.53*w:.1f},{bottom + 0.07*h:.1f} {right + 0.07*w:.1f},{bottom - 0.10*h:.1f} {right - 0.04*w:.1f},{top + 0.52*h:.1f} "
            f"C {right + 0.03*w:.1f},{top + 0.16*h:.1f} {left + 0.56*w:.1f},{top - 0.08*h:.1f} {left + 0.18*w:.1f},{top + 0.10*h:.1f} Z"
        )
    if variant % 3 == 1:
        return (
            f"M {left + 0.12*w:.1f},{top + 0.34*h:.1f} "
            f"C {left + 0.06*w:.1f},{top - 0.02*h:.1f} {left + 0.60*w:.1f},{top - 0.10*h:.1f} {right - 0.10*w:.1f},{top + 0.12*h:.1f} "
            f"C {right + 0.08*w:.1f},{top + 0.38*h:.1f} {right + 0.00*w:.1f},{bottom - 0.06*h:.1f} {right - 0.22*w:.1f},{bottom + 0.02*h:.1f} "
            f"C {left + 0.38*w:.1f},{bottom + 0.04*h:.1f} {left - 0.04*w:.1f},{bottom - 0.10*h:.1f} {left + 0.12*w:.1f},{top + 0.34*h:.1f} Z"
        )
    return (
        f"M {left + 0.26*w:.1f},{top + 0.04*h:.1f} "
        f"C {left + 0.00*w:.1f},{top + 0.16*h:.1f} {left - 0.05*w:.1f},{bottom - 0.28*h:.1f} {left + 0.18*w:.1f},{bottom - 0.02*h:.1f} "
        f"C {left + 0.46*w:.1f},{bottom + 0.08*h:.1f} {right + 0.03*w:.1f},{bottom - 0.02*h:.1f} {right - 0.02*w:.1f},{top + 0.32*h:.1f} "
        f"C {right - 0.02*w:.1f},{top - 0.03*h:.1f} {left + 0.62*w:.1f},{top - 0.08*h:.1f} {left + 0.26*w:.1f},{top + 0.04*h:.1f} Z"
    )


def _render_true_hypergraph(graph: Dict[str, Any], result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> None:
    hg = _normalize_hypergraph_payload(graph, result, evidence)
    nodes = hg.get("nodes", []) or []
    hyperedges = hg.get("hyperedges", []) or []
    if not nodes or not hyperedges:
        st.info("暂无可视化证据子超图。")
        return

    layout = _compute_hypergraph_layout(nodes)
    if not layout:
        st.info("暂无可视化证据子超图。")
        return

    node_map, he_map = _build_display_maps(nodes, hyperedges)

    svg_w, svg_h = 1120, 420
    parts: List[str] = []
    parts.append(f'<svg width="100%" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">')
    parts.append('<defs><filter id="shadow" x="-15%" y="-15%" width="130%" height="130%"><feDropShadow dx="0" dy="1.5" stdDeviation="1.4" flood-color="#777" flood-opacity="0.25"/></filter></defs>')
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')

    # Draw hyperedges as larger enclosing irregular regions.
    for idx, he in enumerate(hyperedges):
        members = [m for m in (he.get("members", []) or []) if m in layout]
        if len(members) < 2:
            continue
        centers_x = [layout[m]["cx"] for m in members]
        centers_y = [layout[m]["cy"] for m in members]
        radii = [layout[m]["r"] for m in members]
        left = min(cx - r for cx, r in zip(centers_x, radii)) - 72
        top = min(cy - r for cy, r in zip(centers_y, radii)) - 58
        right = max(cx + r for cx, r in zip(centers_x, radii)) + 72
        bottom = max(cy + r for cy, r in zip(centers_y, radii)) + 58
        color = he.get("color") or ("#cdb4db" if he.get("type") == "theme_hyperedge" else "#8ecae6")
        stroke = "#5f6368"
        path = _irregular_blob_path(left, top, right, bottom, idx)
        parts.append(f'<path d="{path}" fill="{html.escape(str(color), quote=True)}" fill-opacity="0.22" stroke="{stroke}" stroke-width="2.2"/>')
        label_x = (left + right) / 2
        label_y = max(28, top - 9)
        he_tag = he_map.get(_safe_str(he.get("id")), _safe_str(he.get("id")))
        label = f"{he_tag}: {he.get('label', he.get('id', 'hyperedge'))}"
        parts.append(_svg_multiline_text(label_x, label_y, label, font_size=13, max_chars_per_line=36, max_lines=1, fill="#333"))

    node_fill = {
        "entity": "#dbeafe",
        "chunk": "#fce7f3",
        "answer": "#dcfce7",
    }
    node_stroke = {
        "entity": "#1d4ed8",
        "chunk": "#9d174d",
        "answer": "#15803d",
    }

    # Draw small circular nodes with number labels.
    for n in nodes:
        nid = _safe_str(n.get("id"))
        if nid not in layout:
            continue
        item = layout[nid]
        cx, cy, r = item["cx"], item["cy"], item["r"]
        ntype = item.get("type", "node")
        fill = node_fill.get(ntype, "#f3f4f6")
        stroke = node_stroke.get(ntype, "#374151")
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.8" filter="url(#shadow)"/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" font-family="Arial, Microsoft YaHei" fill="#111">{html.escape(node_map.get(nid, nid))}</text>')
    parts.append('</svg>')
    svg_html = '<div style="width:100%; overflow-x:auto; padding: 6px 0 2px 0;">' + ''.join(parts) + '</div>'
    components.html(svg_html, height=420, scrolling=False)


def _render_core_summary(graph: Dict[str, Any]) -> None:
    hg = graph if isinstance(graph, dict) else {}
    nodes = [n for n in (hg.get("nodes", []) or []) if isinstance(n, dict)]
    hyperedges = [h for h in (hg.get("hyperedges", []) or []) if isinstance(h, dict)]

    if not nodes and not hyperedges:
        st.info("暂无核心摘要。")
        return

    node_map, he_map = _build_display_maps(nodes, hyperedges)

    st.subheader("核心节点摘要")
    if nodes:
        table = []
        for n in nodes:
            nid = _safe_str(n.get("id"))
            table.append({
                "node_no": node_map.get(nid, nid),
                "type": n.get("type", ""),
                "role": n.get("evidence_role", ""),
                "label": _shorten(_node_label(n), 160),
                "chunk_key": n.get("chunk_key", ""),
            })
        st.dataframe(table, use_container_width=True)

    st.subheader("超边摘要")
    if hyperedges:
        he_table = []
        for he in hyperedges:
            hid = _safe_str(he.get("id"))
            member_ids = [node_map.get(str(x), str(x)) for x in (he.get("members", []) or [])]
            he_table.append({
                "hyperedge_no": he_map.get(hid, hid),
                "type": he.get("type", ""),
                "label": he.get("label", ""),
                "member_count": len(member_ids),
                "member_nodes": ", ".join(member_ids),
            })
        st.dataframe(he_table, use_container_width=True)


# =====================================================
# Main page
# =====================================================
# =====================================================
# Main page
# =====================================================

def render(paths):
    st.title("检索路径展示")
    st.caption("展示支持证据、桥接实体、证据诱导子超图与核心摘要")

    result = st.session_state.get("last_query_result", {})
    if not result:
        st.info("当前暂无问答结果。请先进入“智能问答”页面提交问题。")
        return

    evidence = result.get("evidence", []) or []
    path_items = result.get("path", []) or []
    subgraph = result.get("subgraph", {}) or {}

    tab1, tab2, tab3, tab4 = st.tabs(["证据列表", "推理路径", "证据子超图", "核心摘要"])

    with tab1:
        st.subheader("证据列表")
        if not evidence:
            st.info("暂无标准化证据。")
        else:
            table = []
            for idx, ev in enumerate(evidence, start=1):
                if not isinstance(ev, dict):
                    continue
                table.append({
                    "rank": idx,
                    "role": ev.get("evidence_role", ""),
                    "reason": ev.get("match_reason", ""),
                    "source": ev.get("source_view", ev.get("source", "")),
                    "chunk_key": ev.get("chunk_key", ev.get("chunk_id", "")),
                    "evidence_score": ev.get("evidence_score", ev.get("display_score", "")),
                    "raw_score": ev.get("raw_score", ev.get("score", 0.0)),
                    "dynamic": ev.get("is_dynamic", False),
                    "preview": _shorten(ev.get("preview", ev.get("text", "")), 180),
                })
            st.dataframe(table, use_container_width=True)

            st.markdown("#### 证据详情")
            for idx, ev in enumerate(evidence[:8], start=1):
                title = f"[{idx}] {ev.get('evidence_role', ev.get('source_view', ''))} | {_shorten(ev.get('preview') or ev.get('chunk_key') or ev.get('id'), 90)}"
                with st.expander(title):
                    st.write("role:", ev.get("evidence_role", ""))
                    st.write("reason:", ev.get("match_reason", ""))
                    st.write("evidence_score:", ev.get("evidence_score", ev.get("display_score", "")))
                    st.write("raw_score:", ev.get("raw_score", ev.get("score", 0.0)))
                    st.write("source_views:", ev.get("source_views", []))
                    st.write("is_dynamic:", ev.get("is_dynamic", False))
                    st.text(_clean_unit_text(ev.get("text", "") or ev.get("preview", "")))

    with tab2:
        st.subheader("答案支持推理路径")
        if not path_items:
            st.info("暂无结构化推理路径。")
        else:
            _render_path_graph(path_items)

            st.markdown("#### 路径详情")
            for p in path_items[:5]:
                title = f"{p.get('path_id', '') or 'path'} | {p.get('path_type', '') or 'unknown'}"
                with st.expander(title):
                    st.write("source:", p.get("source", ""))
                    st.write("path_type:", p.get("path_type", ""))
                    st.write("score:", p.get("score", 0.0))
                    path_nodes = _path_to_nodes(p)
                    st.write("path_nodes:", path_nodes)
                    raw_path = p.get("raw_path", {}) or {}
                    selected = raw_path.get("selected_evidence", []) or []
                    if selected:
                        st.markdown("##### 选中的证据链")
                        st.dataframe([
                            {
                                "chunk_key": item.get("chunk_key", ""),
                                "role": item.get("role", ""),
                                "reason": item.get("reason", ""),
                                "preview": _shorten(item.get("preview", ""), 160),
                            }
                            for item in selected
                            if isinstance(item, dict)
                        ], use_container_width=True)
                    if p.get("preview"):
                        st.text(_clean_unit_text(p.get("preview")))

    with tab3:
        st.subheader("证据诱导子超图")
        graph = subgraph.get("graph", {}) if isinstance(subgraph, dict) else {}
        _render_true_hypergraph(graph, result, evidence)

    with tab4:
        graph = subgraph.get("graph", {}) if isinstance(subgraph, dict) else {}
        if not graph or not graph.get("nodes") or not graph.get("hyperedges"):
            graph = _fallback_hypergraph(result, evidence)
        _render_core_summary(graph)
