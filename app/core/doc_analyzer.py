"""
Document & Report Analyzer — generates an Abstract, Structured Summary,
Flowchart (Mermaid), and Architecture/Overview Diagram (Mermaid) for any
uploaded PDF, DOCX, or TXT file.

Works with a live LLM (Ollama / Groq / Gemini / OpenAI) when configured,
and falls back cleanly to a deterministic offline analyzer in `demo` mode
(never fabricates fake facts or leaks API keys).
"""
from __future__ import annotations

import html
import json
import logging
import re
from collections import deque
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.document_processor import extract_text
from app.core.extractive_qa import split_sentences
from app.core.llm_provider import DemoLLM, get_llm, get_provider_status

logger = logging.getLogger(__name__)

ANALYZER_SYSTEM = """You are an expert technical writer and systems analyst.
Read the provided document excerpt and return ONLY valid JSON with these exact keys:

{
  "title": "<short document title>",
  "abstract": "<concise 3-5 sentence academic/executive abstract grounded strictly in the text>",
  "summary_points": ["<key takeaway 1>", "<key takeaway 2>", "... up to 8 points"],
  "flowchart_mermaid": "flowchart TD\\n    A[\\"Start\\"] --> B[\\"Step\\"]",
  "diagram_mermaid": "flowchart LR\\n    A[\\"Input\\"] --> B[\\"Process\\"] --> C[\\"Output\\"]"
}

Rules:
- Base EVERY claim strictly on the provided document text. Do not invent facts or statistics.
- For Mermaid diagrams:
  - Use ONLY `flowchart TD` or `flowchart LR`.
  - Put EVERY node label in double quotes, e.g. A["Step Name"], and avoid raw parentheses/HTML/semicolons inside quotes.
  - Keep each diagram clean with 5 to 9 nodes.
- Return raw JSON only (no markdown explanation outside JSON).
"""

_SECTION_RE = re.compile(
    r"^(?:##\s+(.+)|(?:chapter|section)?\s*(\d+(?:\.\d+){0,2})\s*[.:)\-]?\s+([A-Z][A-Za-z0-9 ,/&\-]{2,65}))$"
)


def _clean_mermaid_label(text: str, max_len: int = 38) -> str:
    """Make any text safe inside a Mermaid double-quoted node label."""
    s = re.sub(r"[\"'“”‘’`<>()\[\]{};|\\#]", " ", str(text or ""))
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s or "Section"


def _validate_mermaid(code: str, default_dir: str = "TD") -> str:
    """Strip code fences and ensure a valid Mermaid flowchart header."""
    raw = str(code or "").strip()
    raw = re.sub(r"^```(?:mermaid)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()
    raw = raw.replace("\\n", "\n")
    if not re.match(r"^(?:flowchart|graph)\s+(?:TD|TB|LR|RL|BT)\b", raw):
        return ""
    # Reject lines that look truncated or empty
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) < 3:
        return ""
    return "\n".join(lines)


_COVER_NOISE = (
    "certificate", "declaration", "acknowledgement", "acknowledgment",
    "table of contents", "visvesvaraya", "institute of technology",
    "a project report", "submitted in partial", "bonafide", "degree of",
)


def _extract_headings(text: str, max_headings: int = 8) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    for raw_ln in (text or "").splitlines():
        ln = raw_ln.strip()
        if not ln or len(ln) > 85:
            continue
        low_raw = ln.lower()
        if any(noise in low_raw for noise in _COVER_NOISE):
            continue
        m = _SECTION_RE.match(ln)
        if m:
            label = (m.group(1) or f"{m.group(2)} {m.group(3)}").strip()
            low = label.lower()
            if low not in seen and len(label) >= 4 and not any(n in low for n in _COVER_NOISE):
                seen.add(low)
                headings.append(label)
        elif ln.isupper() and 5 <= len(ln) <= 45 and any(c.isalpha() for c in ln):
            title = ln.title()
            low = title.lower()
            if low not in seen:
                seen.add(low)
                headings.append(title)
        if len(headings) >= max_headings:
            break
    return headings


def _build_offline_flowchart(headings: list[str], title: str) -> str:
    nodes = headings[:6] if len(headings) >= 3 else [
        f"Start: {title}",
        "Document Content",
        "Key Sections & Rules",
        "Analysis / Findings",
        "Summary & Outcome",
    ]
    lines = ["flowchart TD"]
    for i, label in enumerate(nodes):
        nid = f"N{i}"
        lines.append(f'    {nid}["{_clean_mermaid_label(label)}"]')
        if i > 0:
            lines.append(f"    N{i - 1} --> {nid}")
    return "\n".join(lines)


def _build_offline_diagram(headings: list[str], key_terms: list[str], title: str) -> str:
    items = (headings[:4] if headings else []) + [t.title() for t in key_terms[:4]]
    unique: list[str] = []
    for it in items:
        low = it.lower()
        if low not in {u.lower() for u in unique}:
            unique.append(it)
        if len(unique) >= 5:
            break
    if not unique:
        unique = ["Document Sections", "Key Concepts", "Metrics & Details", "Conclusions"]

    root = _clean_mermaid_label(title, max_len=32)
    lines = ["flowchart LR", f'    ROOT["{root}"]']
    for i, label in enumerate(unique):
        nid = f"B{i}"
        lines.append(f'    ROOT --> {nid}["{_clean_mermaid_label(label, max_len=32)}"]')
    return "\n".join(lines)


def _top_keywords(text: str, n: int = 8) -> list[str]:
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "will", "have", "has", "had", "not", "but", "can", "into", "more", "also",
        "their", "there", "which", "when", "where", "what", "who", "how", "been",
        "being", "each", "such", "than", "then", "them", "they", "over", "under",
        "about", "after", "before", "between", "through", "during", "within",
        "using", "used", "based", "page", "figure", "table", "section", "chapter",
        "students", "student", "system", "college", "university", "project",
    }
    counts: dict[str, int] = {}
    for tok in re.findall(r"\b[a-z]{4,}\b", (text or "").lower()):
        if tok in stop:
            continue
        counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:n]]


def _offline_analyze(doc_name: str, full_text: str, stats: dict[str, Any]) -> dict[str, Any]:
    title = Path(doc_name).stem.replace("_", " ").strip() or doc_name
    sentences = split_sentences(full_text)
    headings = _extract_headings(full_text)
    keywords = _top_keywords(full_text)

    # Pick informative body sentences for abstract (skip cover-page boilerplate)
    abs_sents = [
        s for s in sentences
        if len(s) >= 45 and not any(noise in s.lower() for noise in _COVER_NOISE)
    ][:4]
    if not abs_sents:
        abs_sents = [s for s in sentences if len(s) >= 45][:4] or sentences[:3]
    abstract = " ".join(abs_sents).strip() or (
        f"This document ('{title}') contains {stats['word_count']} words across "
        f"{stats['page_count']} page(s)."
    )

    # Spread summary points across the document so early, middle, and late sections appear
    summary_points: list[str] = []
    if len(sentences) <= 8:
        summary_points = list(sentences)
    else:
        step = max(1, len(sentences) // 8)
        for idx in range(0, len(sentences), step):
            sent = sentences[idx]
            if sent not in summary_points:
                summary_points.append(sent)
            if len(summary_points) >= 8:
                break

    return {
        "title": title,
        "abstract": abstract,
        "summary_points": summary_points,
        "flowchart_mermaid": _build_offline_flowchart(headings, title),
        "diagram_mermaid": _build_offline_diagram(headings, keywords, title),
        "headings": headings,
        "keywords": keywords,
        "stats": stats,
        "mode": "offline_extractive",
        "provider": "demo/extractive-offline",
    }


def _parse_json_payload(raw: str) -> Optional[dict[str, Any]]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def analyze_document_text(
    doc_name: str,
    full_text: str,
    *,
    page_count: int = 1,
    use_llm: bool = True,
    max_prompt_chars: int = 12000,
) -> dict[str, Any]:
    """
    Analyze extracted text and return title, abstract, summary_points,
    flowchart_mermaid, diagram_mermaid, headings, keywords, stats, and mode.
    """
    text = (full_text or "").strip()
    headings = _extract_headings(text)
    keywords = _top_keywords(text)
    stats = {
        "doc_name": doc_name,
        "page_count": page_count,
        "word_count": len(text.split()),
        "char_count": len(text),
        "heading_count": len(headings),
    }

    if not text:
        return {
            "title": Path(doc_name).stem.replace("_", " "),
            "abstract": "No readable text could be extracted from this file.",
            "summary_points": [],
            "flowchart_mermaid": "",
            "diagram_mermaid": "",
            "headings": [],
            "keywords": [],
            "stats": stats,
            "mode": "empty",
            "provider": "none",
        }

    # Always prepare safe offline fallback assets in case a live LLM omits valid Mermaid
    offline = _offline_analyze(doc_name, text, stats)
    if not use_llm:
        return offline

    pstat = get_provider_status()
    if pstat["provider"] == "demo":
        return offline

    # Build representative excerpt covering beginning, middle, and end of long documents
    if len(text) > max_prompt_chars:
        head_n = int(max_prompt_chars * 0.55)
        mid_n = int(max_prompt_chars * 0.25)
        tail_n = max_prompt_chars - head_n - mid_n
        mid_start = max(0, (len(text) // 2) - (mid_n // 2))
        excerpt = (
            text[:head_n]
            + "\n\n[...middle section...]\n\n"
            + text[mid_start : mid_start + mid_n]
            + "\n\n[...final section...]\n\n"
            + text[-tail_n:]
        )
    else:
        excerpt = text

    try:
        llm = get_llm(temperature=0.2)
        if isinstance(llm, DemoLLM):
            return offline
        resp = llm.invoke([
            SystemMessage(content=ANALYZER_SYSTEM),
            HumanMessage(content=f"Document filename: {doc_name}\n\nDocument text:\n{excerpt}"),
        ])
        parsed = _parse_json_payload(str(getattr(resp, "content", resp) or ""))
    except Exception as exc:
        logger.warning("LLM document analysis failed (%s); using offline analyzer.", exc)
        offline["llm_warning"] = str(exc)
        return offline

    if not parsed:
        # Live LLM returned non-JSON text — still preserve it as the abstract/summary cleanly
        raw_txt = str(getattr(resp, "content", resp) or "").strip()
        offline["abstract"] = raw_txt[:900] if raw_txt else offline["abstract"]
        offline["mode"] = "llm_partial"
        offline["provider"] = f"{pstat['provider']}/{pstat['model']}"
        return offline

    fc = _validate_mermaid(parsed.get("flowchart_mermaid", ""), "TD") or offline["flowchart_mermaid"]
    dg = _validate_mermaid(parsed.get("diagram_mermaid", ""), "LR") or offline["diagram_mermaid"]
    pts = [str(p).strip() for p in (parsed.get("summary_points") or []) if str(p).strip()]

    return {
        "title": str(parsed.get("title") or offline["title"]).strip(),
        "abstract": str(parsed.get("abstract") or offline["abstract"]).strip(),
        "summary_points": pts[:10] if pts else offline["summary_points"],
        "flowchart_mermaid": fc,
        "diagram_mermaid": dg,
        "headings": headings,
        "keywords": keywords,
        "stats": stats,
        "mode": "live_llm",
        "provider": f"{pstat['provider']}/{pstat['model']}",
    }


def analyze_document_file(path: Path, *, use_llm: bool = True) -> dict[str, Any]:
    """Extract text from a PDF, DOCX, or TXT file and run analyze_document_text()."""
    pages = extract_text(path)
    full_text = "\n\n".join(str(p.get("text") or "") for p in pages if p.get("text"))
    return analyze_document_text(
        path.name,
        full_text,
        page_count=len(pages),
        use_llm=use_llm,
    )


def format_analysis_markdown(result: dict[str, Any]) -> str:
    """Export the full analysis (abstract, summary, Mermaid diagrams) as Markdown."""
    stats = result.get("stats") or {}
    lines = [
        f"# {result.get('title', 'Document Analysis')}",
        "",
        f"- **Source file:** `{stats.get('doc_name', '')}`",
        f"- **Pages:** {stats.get('page_count', 0)} · **Words:** {stats.get('word_count', 0)} · **Headings detected:** {stats.get('heading_count', 0)}",
        f"- **Mode:** `{result.get('mode', '')}` (`{result.get('provider', '')}`)",
        "",
        "## Abstract",
        "",
        result.get("abstract", ""),
        "",
        "## Key Summary Points",
        "",
    ]
    for pt in result.get("summary_points") or []:
        lines.append(f"- {pt}")
    if result.get("flowchart_mermaid"):
        lines.extend(["", "## Process Flowchart", "", "```mermaid", result["flowchart_mermaid"], "```"])
    if result.get("diagram_mermaid"):
        lines.extend(["", "## Concept / Architecture Diagram", "", "```mermaid", result["diagram_mermaid"], "```"])
    if result.get("keywords"):
        lines.extend(["", f"**Key terms:** {', '.join(result['keywords'])}"])
    return "\n".join(lines).strip() + "\n"


# ─── Native offline SVG diagram renderer (zero CDN / works everywhere) ────────

_NODE_TOKEN_RE = re.compile(
    r'([A-Za-z0-9_]+)\s*(?:\[\s*"([^"]*)"\s*\]|\(\s*"([^"]*)"\s*\)|\[\s*([^\]]+)\s*\])?'
)
_EDGE_RE = re.compile(
    r'([A-Za-z0-9_]+(?:\s*(?:\[\s*"[^"]*"\s*\]|\(\s*"[^"]*"\s*\)|\[\s*[^\]]+\s*\]))?)'
    r'\s*-->\s*(?:\|\s*"?([^"|]+)"?\s*\|\s*)?'
    r'([A-Za-z0-9_]+(?:\s*(?:\[\s*"[^"]*"\s*\]|\(\s*"[^"]*"\s*\)|\[\s*[^\]]+\s*\]))?)'
)


def _parse_mermaid_graph(code: str) -> tuple[str, dict[str, str], list[tuple[str, str, str]]]:
    direction = "TD"
    m_dir = re.search(r"^(?:flowchart|graph)\s+(TD|TB|LR|RL|BT)\b", (code or "").strip(), re.M | re.I)
    if m_dir:
        d = m_dir.group(1).upper()
        direction = "LR" if d in ("LR", "RL") else "TD"

    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _register_node(token: str) -> str:
        m = _NODE_TOKEN_RE.match(token.strip())
        if not m:
            return token.strip()
        nid = m.group(1)
        label = m.group(2) or m.group(3) or m.group(4)
        if label is not None:
            nodes[nid] = _clean_mermaid_label(label, max_len=44)
        elif nid not in nodes:
            nodes[nid] = _clean_mermaid_label(nid, max_len=44)
        return nid

    for raw_ln in (code or "").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith(("flowchart", "graph", "%%")):
            continue
        if "-->" in ln:
            pos = 0
            while pos < len(ln):
                m = _EDGE_RE.search(ln, pos)
                if not m:
                    break
                src = _register_node(m.group(1))
                elbl = (m.group(2) or "").strip()
                dst = _register_node(m.group(3))
                ekey = (src, dst, elbl)
                if ekey not in seen_edges:
                    seen_edges.add(ekey)
                    edges.append(ekey)
                # Continue from end of dst node? Actually allow chained `A --> B --> C`
                next_arrow = ln.find("-->", m.end(3))
                if next_arrow != -1:
                    pos = m.start(3)
                else:
                    break
        else:
            _register_node(ln)
    return direction, nodes, edges


def _wrap_label(text: str, max_chars: int = 20, max_lines: int = 2) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines - 1:
                break
    remaining_idx = len(" ".join(lines + [cur]).split())
    lines.append(cur)
    if remaining_idx < len(words):
        tail = lines[-1]
        if len(tail) > max_chars - 1:
            tail = tail[: max_chars - 1]
        lines[-1] = tail.rstrip() + "…"
    return lines[:max_lines]


def render_mermaid_svg(code: str, *, dark: bool = False, force_direction: Optional[str] = None) -> str:
    """
    Render a Mermaid `flowchart TD` or `flowchart LR` into a crisp, self-contained
    vector SVG (no internet / CDN required; works in Streamlit & downloadable as .svg).
    """
    direction, nodes, edges = _parse_mermaid_graph(code)
    if not nodes:
        return ""
    if force_direction in ("TD", "LR"):
        direction = force_direction

    # Assign BFS layers from root nodes (nodes with in-degree 0)
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for s, d, _ in edges:
        if s in adj and d in indeg:
            adj[s].append(d)
            indeg[d] += 1

    roots = [n for n in nodes if indeg[n] == 0] or [next(iter(nodes))]
    layer: dict[str, int] = {r: 0 for r in roots}
    q = deque(roots)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            cand = layer[u] + 1
            if v not in layer or (cand > layer[v] and cand <= len(nodes)):
                layer[v] = cand
                q.append(v)
    for n in nodes:
        layer.setdefault(n, 0)

    grouped: dict[int, list[str]] = {}
    for n, lv in layer.items():
        grouped.setdefault(lv, []).append(n)
    max_layer = max(grouped.keys())
    max_breadth = max(len(vs) for vs in grouped.values())

    # Auto-stack long horizontal chains vertically so labels stay large & readable
    if force_direction is None and direction == "LR" and max_layer >= 3:
        direction = "TD"

    # Theme palette
    bg = "#0f172a" if dark else "#f8fafc"
    card_bg = "#1e293b" if dark else "#ffffff"
    card_border = "#475569" if dark else "#cbd5e1"
    root_fill = "#4f46e5" if dark else "#1e40af"
    root_text = "#ffffff"
    end_fill = "#065f46" if dark else "#ecfdf5"
    end_border = "#10b981" if dark else "#10b981"
    end_text = "#ecfdf5" if dark else "#065f46"
    txt_col = "#f1f5f9" if dark else "#0f172a"
    edge_col = "#94a3b8" if dark else "#475569"
    lbl_bg = "#334155" if dark else "#e2e8f0"

    node_w = 290 if direction == "TD" else 220
    node_h = 78
    gap_main = 64 if direction == "LR" else 52
    gap_cross = 30
    pad = 30

    if direction == "LR":
        total_w = pad * 2 + (max_layer + 1) * node_w + max_layer * gap_main
        total_h = max(140, pad * 2 + max_breadth * node_h + (max_breadth - 1) * gap_cross)
    else:
        total_w = max(320, pad * 2 + max_breadth * node_w + (max_breadth - 1) * gap_cross)
        total_h = pad * 2 + (max_layer + 1) * node_h + max_layer * gap_main

    coords: dict[str, tuple[float, float]] = {}
    for lv, vs in grouped.items():
        cnt = len(vs)
        if direction == "LR":
            col_x = pad + lv * (node_w + gap_main)
            span = cnt * node_h + (cnt - 1) * gap_cross
            start_y = (total_h - span) / 2.0
            for i, nid in enumerate(vs):
                coords[nid] = (col_x, start_y + i * (node_h + gap_cross))
        else:
            row_y = pad + lv * (node_h + gap_main)
            span = cnt * node_w + (cnt - 1) * gap_cross
            start_x = (total_w - span) / 2.0
            for i, nid in enumerate(vs):
                coords[nid] = (start_x + i * (node_w + gap_cross), row_y)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'width="100%" style="max-width:{max(total_w, 720):.0f}px;height:auto;display:block;margin:0 auto;'
        f'background:{bg};border-radius:14px;border:1px solid {card_border};font-family:Inter,Segoe UI,system-ui,sans-serif;">',
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{edge_col}"/></marker>',
        '<filter id="sh" x="-10%" y="-10%" width="120%" height="130%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#000" flood-opacity="0.09"/></filter>',
        "</defs>",
    ]

    # Edges drawn beneath nodes
    for s, d, elbl in edges:
        if s not in coords or d not in coords:
            continue
        sx, sy = coords[s]
        dx, dy = coords[d]
        is_back = layer.get(d, 0) <= layer.get(s, 0) and s != d
        dash = ' stroke-dasharray="5,4"' if is_back else ""

        if direction == "LR":
            if is_back:
                x1, y1 = sx + node_w / 2, sy + node_h
                x2, y2 = dx + node_w / 2, dy + node_h
                bend_y = max(y1, y2) + 26
                d_path = f"M {x1:.1f} {y1:.1f} Q {(x1 + x2) / 2:.1f} {bend_y:.1f} {x2:.1f} {y2:.1f}"
                lx, ly = (x1 + x2) / 2, bend_y - 4
            else:
                x1, y1 = sx + node_w, sy + node_h / 2
                x2, y2 = dx, dy + node_h / 2
                mx = (x1 + x2) / 2
                d_path = f"M {x1:.1f} {y1:.1f} C {mx:.1f} {y1:.1f}, {mx:.1f} {y2:.1f}, {x2 - 2:.1f} {y2:.1f}"
                lx, ly = mx, (y1 + y2) / 2 - 8
        else:
            if is_back:
                x1, y1 = sx + node_w, sy + node_h / 2
                x2, y2 = dx + node_w, dy + node_h / 2
                bend_x = max(x1, x2) + 26
                d_path = f"M {x1:.1f} {y1:.1f} Q {bend_x:.1f} {(y1 + y2) / 2:.1f} {x2:.1f} {y2:.1f}"
                lx, ly = bend_x - 2, (y1 + y2) / 2
            else:
                x1, y1 = sx + node_w / 2, sy + node_h
                x2, y2 = dx + node_w / 2, dy
                my = (y1 + y2) / 2
                d_path = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {my:.1f}, {x2:.1f} {my:.1f}, {x2:.1f} {y2 - 2:.1f}"
                lx, ly = (x1 + x2) / 2, my - 4

        parts.append(f'<path d="{d_path}" fill="none" stroke="{edge_col}" stroke-width="2"{dash} marker-end="url(#arrow)"/>')
        if elbl:
            short = html.escape(elbl[:22])
            pw = max(38, len(short) * 6.2 + 12)
            parts.append(
                f'<rect x="{lx - pw / 2:.1f}" y="{ly - 10:.1f}" width="{pw:.1f}" height="18" rx="9" fill="{lbl_bg}"/>'
                f'<text x="{lx:.1f}" y="{ly + 2:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{txt_col}">{short}</text>'
            )

    # Nodes
    out_deg = {n: len(adj.get(n, [])) for n in nodes}
    for nid, (x, y) in coords.items():
        if indeg[nid] == 0:
            fill, stroke, tcol = root_fill, root_fill, root_text
        elif out_deg[nid] == 0 and len(nodes) > 1:
            fill, stroke, tcol = end_fill, end_border, end_text
        else:
            fill, stroke, tcol = card_bg, card_border, txt_col

        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="14" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2" filter="url(#sh)"/>'
        )
        lines = _wrap_label(nodes[nid], max_chars=24, max_lines=3)
        if len(lines) == 1:
            parts.append(
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 + 6:.1f}" text-anchor="middle" '
                f'font-size="16" font-weight="700" fill="{tcol}">{html.escape(lines[0])}</text>'
            )
        elif len(lines) == 2:
            parts.append(
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 - 4:.1f}" text-anchor="middle" '
                f'font-size="15" font-weight="700" fill="{tcol}">{html.escape(lines[0])}</text>'
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 + 16:.1f}" text-anchor="middle" '
                f'font-size="15" font-weight="700" fill="{tcol}">{html.escape(lines[1])}</text>'
            )
        else:
            parts.append(
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 - 14:.1f}" text-anchor="middle" '
                f'font-size="13.5" font-weight="700" fill="{tcol}">{html.escape(lines[0])}</text>'
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 + 5:.1f}" text-anchor="middle" '
                f'font-size="13.5" font-weight="700" fill="{tcol}">{html.escape(lines[1])}</text>'
                f'<text x="{x + node_w / 2:.1f}" y="{y + node_h / 2 + 24:.1f}" text-anchor="middle" '
                f'font-size="13.5" font-weight="700" fill="{tcol}">{html.escape(lines[2])}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)
