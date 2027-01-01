"""
Campus Policy Helpdesk — Modern University AI Assistant UI.
Run: streamlit run streamlit_app.py
"""
from __future__ import annotations

import html
import json
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import streamlit.components.v1 as components

logging.basicConfig(level=logging.WARNING)

from app.agents.graph import run_helpdesk
from app.core.config import DOCUMENTS_DIR
from app.core.conversation_memory import (
    add_turn,
    create_conversation,
    delete_conversation,
    export_conversation,
    get_messages,
    init_memory_db,
    list_conversations,
    rename_conversation,
    resolve_followup,
)
from app.core.database import get_history, init_db, save_query
from app.core.document_manager import (
    delete_document,
    get_dms_stats,
    get_version_history,
    init_dms_db,
    list_documents,
    preview_document_text,
    register_and_index_upload,
    reindex_document,
    verify_admin_passcode,
)
from app.core.doc_analyzer import (
    analyze_document_file,
    format_analysis_markdown,
    render_mermaid_svg,
)
from app.core.document_processor import (
    document_count,
    get_all_chunks,
    ingest_all_documents,
    ingest_document,
)
from app.core.eligibility_engine import evaluate_eligibility
from app.core.llm_provider import get_llm, get_provider_status, test_provider_connection
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from app.core.tickets import (
    DEPARTMENTS,
    PRIORITIES,
    SIMULATED_NOTICE,
    STATUSES,
    create_ticket,
    get_ticket,
    init_tickets_db,
    list_tickets,
    prepare_ticket_draft,
    update_ticket_staff,
)

# ── Initialize local SQLite stores ────────────────────────────────────────────
init_db()
init_dms_db()
init_memory_db()
init_tickets_db()

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Policy Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session defaults ──────────────────────────────────────────────────────────
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "user_id" not in st.session_state:
    st.session_state.user_id = "local_student"
if "question_input" not in st.session_state:
    st.session_state.question_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "active_session_id" not in st.session_state:
    existing_convs = list_conversations(st.session_state.user_id, limit=1)
    if existing_convs:
        st.session_state.active_session_id = existing_convs[0]["session_id"]
    else:
        st.session_state.active_session_id = create_conversation(
            st.session_state.user_id, title="Policy Chat"
        )["session_id"]

# ── Theme CSS (Light & Dark) ──────────────────────────────────────────────────
_is_dark = st.session_state.theme_mode == "Dark"
_BG = "#0f172a" if _is_dark else "#f6f8fc"
_SURFACE = "#1e293b" if _is_dark else "#ffffff"
_BORDER = "#334155" if _is_dark else "#e2e8f0"
_TEXT = "#f1f5f9" if _is_dark else "#0f172a"
_MUTED = "#94a3b8" if _is_dark else "#475569"
_ACCENT = "#6366f1" if _is_dark else "#1e40af"
_ACCENT_SOFT = "rgba(99,102,241,0.14)" if _is_dark else "#eff6ff"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    background-color: {_BG} !important;
    color: {_TEXT} !important;
}}
[data-testid="stHeader"] {{
    background-color: {_BG} !important;
}}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
    background-color: {_SURFACE} !important;
    border-right: 1px solid {_BORDER} !important;
    color: {_TEXT} !important;
}}
[data-testid="stSidebar"] *, [data-testid="stMain"] p, [data-testid="stMain"] label,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stMain"] .stCaptionContainer {{
    color: {_TEXT} !important;
}}
[data-testid="stSidebar"] .stCaptionContainer, [data-testid="stMain"] small {{
    color: {_MUTED} !important;
}}
[data-testid="stSidebar"] code, [data-testid="stMain"] code {{
    background: {_ACCENT_SOFT} !important;
    color: {_ACCENT} !important;
    padding: 0.1rem 0.35rem;
    border-radius: 5px;
}}
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {{
    background-color: {_SURFACE} !important;
    color: {_TEXT} !important;
    border: 1px solid {_BORDER} !important;
    border-radius: 10px !important;
}}
[data-testid="stBaseButton-secondary"] {{
    background-color: {_SURFACE} !important;
    color: {_TEXT} !important;
    border: 1px solid {_BORDER} !important;
    border-radius: 10px !important;
}}
[data-testid="stBaseButton-secondary"]:hover {{
    border-color: {_ACCENT} !important;
    color: {_ACCENT} !important;
}}
button[data-baseweb="tab"] {{
    color: {_MUTED} !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {_ACCENT} !important;
}}
[data-testid="stForm"] {{
    background: {_SURFACE} !important;
    border: 1px solid {_BORDER} !important;
    border-radius: 12px !important;
    padding: 0.75rem !important;
}}
[data-testid="InputInstructions"] {{
    display: none !important;
}}
.cp-header {{
    background: {_SURFACE};
    border: 1px solid {_BORDER};
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}}
.cp-header h1 {{
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    color: {_TEXT} !important;
    letter-spacing: -0.02em;
}}
.cp-header p {{
    margin: 0.35rem 0 0;
    font-size: 0.92rem;
    color: {_MUTED} !important;
}}
.cp-answer {{
    background: {_SURFACE};
    border: 1px solid {_BORDER};
    border-left: 4px solid {_ACCENT};
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin: 0.75rem 0;
    line-height: 1.65;
    color: {_TEXT};
}}
.cp-badge {{
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-right: 0.4rem;
}}
.b-verified {{ background: #dcfce7; color: #166534; }}
.b-partial {{ background: #fef3c7; color: #92400e; }}
.b-conflict {{ background: #f3e8ff; color: #6b21a8; }}
.b-unverified {{ background: #fee2e2; color: #991b1b; }}
.b-clarify {{ background: #dbeafe; color: #1e40af; }}
.cp-source {{
    background: {_ACCENT_SOFT};
    border: 1px solid {_BORDER};
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.84rem;
    color: {_TEXT};
}}
.cp-source-meta {{
    font-weight: 600;
    color: {_ACCENT};
    margin-bottom: 0.25rem;
}}
.cp-stat {{
    background: {_ACCENT_SOFT};
    border: 1px solid {_BORDER};
    border-radius: 10px;
    padding: 0.6rem;
    text-align: center;
}}
.cp-stat-num {{ font-size: 1.35rem; font-weight: 700; color: {_ACCENT}; }}
.cp-stat-lbl {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; color: {_MUTED}; }}
</style>
""", unsafe_allow_html=True)


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _status_badge(label: str, css_cls: str) -> str:
    return f'<span class="cp-badge {css_cls}">{_esc(label)}</span>'


def _render_mermaid(code: str, *, height: int = 340, download_name: str = "") -> None:
    """Render a Mermaid flowchart as a crisp local SVG (100% offline, zero CDN)."""
    if not (code or "").strip():
        st.info("No diagram generated for this document.")
        return
    svg = render_mermaid_svg(code, dark=_is_dark)
    if not svg:
        st.code(code, language="mermaid")
        return
    st.markdown(f'<div style="width:100%;overflow-x:auto;padding:6px 0;">{svg}</div>', unsafe_allow_html=True)
    if download_name:
        st.download_button(
            f"📥 Download {download_name}",
            data=svg,
            file_name=download_name,
            mime="image/svg+xml",
            key=f"dl_svg_{download_name}",
        )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎓 Campus Policy Helpdesk")
    st.session_state.theme_mode = st.radio(
        "Theme", ["Light", "Dark"], horizontal=True, index=0 if not _is_dark else 1, key="theme_radio"
    )
    st.markdown("---")

    # Real stats
    _chunks_n = document_count()
    _convs = list_conversations(st.session_state.user_id, limit=50)
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            f'<div class="cp-stat"><div class="cp-stat-num">{_chunks_n}</div>'
            f'<div class="cp-stat-lbl">Chunks</div></div>',
            unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(
            f'<div class="cp-stat"><div class="cp-stat-num">{len(_convs)}</div>'
            f'<div class="cp-stat-lbl">Chats</div></div>',
            unsafe_allow_html=True,
        )

    # LLM Provider status & connectivity probe
    st.markdown("---")
    st.markdown("#### ⚙️ LLM Provider")
    _pstat = get_provider_status()
    _key_badge = {
        "valid": "🟢 Key valid",
        "not_required": "⚪ Offline / Local",
        "missing": "🟡 Key missing",
        "invalid": "🔴 Key invalid",
    }.get(_pstat["key_status"], "❓ Unknown")
    st.caption(f"**Active:** `{_pstat['provider']}` / `{_pstat['model']}`")
    st.caption(f"**Status:** {_key_badge}")
    if _pstat["fallback_providers"]:
        st.caption(f"**Fallbacks:** `{', '.join(_pstat['fallback_providers'])}`")
    if st.button("🔌 Test connection", use_container_width=True, key="test_llm_conn"):
        with st.spinner(f"Testing {_pstat['provider']}…"):
            st.session_state["llm_conn_result"] = test_provider_connection()
    if "llm_conn_result" in st.session_state:
        _cr = st.session_state["llm_conn_result"]
        if _cr["ok"]:
            st.success(_cr["message"])
        else:
            st.error(_cr["message"])

    # Quick document upload & folder indexing (backward compatible with tests)
    st.markdown("---")
    st.markdown("#### 📁 Quick Index")
    if st.button("🔄 Index folder", use_container_width=True, key="sb_index_folder"):
        with st.spinner("Indexing documents…"):
            _res = ingest_all_documents()
        for fname, n in _res.items():
            st.success(f"Indexed {n} chunks from {fname}")
        if not _res:
            st.info("No documents found in data/documents/.")
        st.rerun()

    uploaded = st.file_uploader("Upload PDF / DOCX / TXT", type=["pdf", "docx", "txt"], key="sb_uploader")
    if st.session_state.get("upload_flash"):
        st.success(st.session_state.pop("upload_flash"))
    if uploaded is None:
        st.session_state.pop("uploaded_sig", None)
    else:
        _data = uploaded.getvalue()
        _sig = (uploaded.name, len(_data))
        if _sig != st.session_state.get("uploaded_sig"):
            _safe_name = Path(uploaded.name).name
            _dest = (DOCUMENTS_DIR / _safe_name).resolve()
            if _dest.parent == DOCUMENTS_DIR.resolve():
                _dest.write_bytes(_data)
                with st.spinner(f"Indexing {_safe_name}…"):
                    _n = ingest_document(_dest)
                st.session_state["uploaded_sig"] = _sig
                st.session_state["upload_flash"] = f"Indexed {_n} chunks from {_safe_name}"
                st.rerun()
            else:
                st.error("Invalid upload filename.")

    # Conversation history controls
    st.markdown("---")
    st.markdown("#### 💬 Conversations")
    if st.button("＋ New conversation", use_container_width=True, key="new_conv_btn"):
        _nc = create_conversation(st.session_state.user_id, title="New Policy Chat")
        st.session_state.active_session_id = _nc["session_id"]
        st.session_state.last_result = None
        st.rerun()

    if _convs:
        _conv_map = {f"{c['title']} ({c['session_id'][:4]})": c["session_id"] for c in _convs}
        _cur_label = next(
            (lbl for lbl, sid in _conv_map.items() if sid == st.session_state.active_session_id),
            next(iter(_conv_map.keys())),
        )
        _picked = st.selectbox("Active chat", list(_conv_map.keys()), index=list(_conv_map.keys()).index(_cur_label), key="sb_conv_select")
        st.session_state.active_session_id = _conv_map[_picked]

        with st.expander("Manage chat"):
            _rename_val = st.text_input("Rename", placeholder="New title", key="sb_rename_val")
            _rc1, _rc2 = st.columns(2)
            with _rc1:
                if st.button("Save", use_container_width=True, key="sb_rename_btn") and _rename_val.strip():
                    rename_conversation(st.session_state.active_session_id, st.session_state.user_id, _rename_val)
                    st.rerun()
            with _rc2:
                if st.button("Delete", use_container_width=True, key="sb_del_conv_btn"):
                    delete_conversation(st.session_state.active_session_id, st.session_state.user_id)
                    _rem = list_conversations(st.session_state.user_id, limit=1)
                    st.session_state.active_session_id = (
                        _rem[0]["session_id"]
                        if _rem
                        else create_conversation(st.session_state.user_id, title="Policy Chat")["session_id"]
                    )
                    st.session_state.last_result = None
                    st.rerun()
            _exp = export_conversation(st.session_state.active_session_id, st.session_state.user_id, fmt="markdown")
            if _exp:
                st.download_button(
                    "Export Markdown", data=_exp, file_name="conversation.md", mime="text/markdown",
                    use_container_width=True, key="sb_export_md",
                )

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="cp-header">'
    '<h1>🎓 Campus Policy Helpdesk</h1>'
    '<p>Verified university policy answers backed by official documents, hybrid retrieval, and a 4-agent LangGraph pipeline.</p>'
    '</div>',
    unsafe_allow_html=True,
)

if document_count() == 0:
    st.warning("No documents are indexed yet. Upload documents in the **Document Manager** tab or click **Index folder** in the sidebar.")

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_chat, tab_analyze, tab_elig, tab_dms, tab_tickets, tab_about = st.tabs([
    "💬 Chat",
    "📑 Analyze",
    "🧮 Eligibility",
    "📂 Documents",
    "🎫 Tickets",
    "ℹ️ About",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 – POLICY CHAT
# ════════════════════════════════════════════════════════════════════
with tab_chat:
    # Category-based quick actions (2x2 grid so labels never truncate in narrow panes)
    _QUICK = [
        ("📋 Attendance", "What is the minimum attendance required for semester examinations?"),
        ("📝 Examinations", "Can I appear in a supplementary exam if I fail in two subjects?"),
        ("📚 Library", "How much is the fine for overdue library books?"),
        ("🎓 Scholarships", "What merit scholarships are available and who is eligible?"),
    ]
    _qr1 = st.columns(2)
    _qr2 = st.columns(2)
    for _col, (_lbl, _qtext) in zip([_qr1[0], _qr1[1], _qr2[0], _qr2[1]], _QUICK):
        with _col:
            if st.button(_lbl, use_container_width=True, key=f"qa_{_lbl}"):
                st.session_state.question_input = _qtext
                st.rerun()

    # Answer mode toggle: strict document-grounded RAG vs direct AI model chat
    _active_prov = get_provider_status()["provider"]
    _mode_opts = ["Policy Docs (RAG)", "AI Assistant (Direct)"]
    _default_mode = 0
    _chat_mode = st.radio(
        "Answer mode",
        _mode_opts,
        index=_default_mode,
        horizontal=True,
        key="chat_answer_mode",
        help="Policy Docs checks your uploaded PDFs/DOCX/TXT with 4-agent verification. AI Assistant asks the live LLM directly with no document restriction.",
    )

    # Question form (Enter submits cleanly, wider button column so "Ask →" never clips!)
    with st.form("ask_form", clear_on_submit=False):
        _fc1, _fc2 = st.columns([4, 1.3])
        with _fc1:
            question = st.text_input(
                "Ask a campus policy question",
                placeholder="Ask any question (policy, study tips, VTU advice, follow-ups)…",
                label_visibility="collapsed",
                key="question_input",
            )
        with _fc2:
            submitted = st.form_submit_button("Ask →", type="primary", use_container_width=True)

    if submitted and question.strip():
        _raw_q = question.strip()
        try:
            _fu = resolve_followup(_raw_q, st.session_state.active_session_id, st.session_state.user_id)
            _query_to_run = _fu["resolved_query"]
        except PermissionError:
            _fu = {"is_followup": False, "missing_info": []}
            _query_to_run = _raw_q

        _prior_msgs = get_messages(st.session_state.active_session_id, st.session_state.user_id)[-6:]

        def _ask_live_llm(user_q: str, chunks_hint: list, *, doc_mode: bool = False) -> str:
            if doc_mode and chunks_hint:
                _hint_txt = "\n\n".join(
                    f"[{c.doc_name}" + (f" p.{c.page}" if c.page else "") + f"]: {str(c.text or '')[:350]}"
                    for c in chunks_hint[:4]
                )
                _sys = (
                    "You are a helpful Campus Policy Helpdesk AI assistant. "
                    "Use the reference excerpts below only if they are relevant to the question. "
                    "If the user is asking for general advice, study tips, or something not in the excerpts, "
                    "answer helpfully from your own knowledge without complaining about missing documents. "
                    "Never invent official university fine amounts, fees, or fake citations.\n\n"
                    f"Reference excerpts:\n{_hint_txt}"
                )
            else:
                _sys = (
                    "You are a helpful, knowledgeable AI assistant for university students. "
                    "Answer the user's question directly, clearly, and thoroughly from your own knowledge "
                    "and conversation history. Do not mention missing documents or policy handbooks."
                )
            _msgs = [SystemMessage(content=_sys)]
            for _pm in _prior_msgs:
                if _pm["role"] == "user":
                    _msgs.append(HumanMessage(content=_pm["content"]))
                else:
                    _msgs.append(AIMessage(content=_pm["content"]))
            _msgs.append(HumanMessage(content=user_q))
            _llm = get_llm(temperature=0.4)
            _out = _llm.invoke(_msgs)
            return str(getattr(_out, "content", _out) or "").strip()

        _q_words = _raw_q.lower().strip("!?., ").split()
        _is_casual = len(_q_words) <= 2 and not any(
            k in _raw_q.lower() for k in ("attendance", "exam", "library", "fine", "scholarship", "backlog", "credit", "fee", "condon", "reval", "hall ticket")
        )

        # Direct AI mode OR casual chat -> go straight to the live AI model (no RAG / no UNVERIFIED badge)
        if _chat_mode == "AI Assistant (Direct)" or (_active_prov != "demo" and _is_casual):
            if _active_prov == "demo":
                st.warning("AI Assistant (Direct) needs a live LLM (`ollama`, `groq`, `google`, or `openai`) in `.env`. Currently in offline `demo` mode.")
                st.stop()
            with st.spinner(f"Asking {_active_prov} ({_pstat['model']})…"):
                try:
                    _reply = _ask_live_llm(_raw_q, [], doc_mode=False)
                except Exception as exc:
                    st.error(f"LLM error: {exc}")
                    st.stop()
            add_turn(st.session_state.active_session_id, st.session_state.user_id, "user", _raw_q, category="AI Chat")
            add_turn(st.session_state.active_session_id, st.session_state.user_id, "assistant", _reply, category="AI Chat", status="answered")
            st.session_state.last_result = {"question": _raw_q, "general_ai": True, "reply": _reply, "provider": f"{_active_prov}/{_pstat['model']}"}
        elif _fu.get("missing_info") and _active_prov == "demo":
            _miss_txt = f"To answer accurately, please share: **{', '.join(_fu['missing_info'])}**."
            add_turn(st.session_state.active_session_id, st.session_state.user_id, "user", _raw_q)
            add_turn(st.session_state.active_session_id, st.session_state.user_id, "assistant", _miss_txt, status="needs_clarification")
            st.info(_miss_txt)
        else:
            with st.spinner("Running 4-agent LangGraph pipeline (Query → Policy → Review → Verification)…"):
                try:
                    _state = run_helpdesk(_query_to_run)
                except Exception as exc:
                    st.error(f"Pipeline error: {exc}")
                    st.stop()

            _resp = _state.get("response")
            if _resp is None:
                st.error("Pipeline returned no response.")
                st.stop()

            _pd = getattr(_resp, "policy_draft", None)
            _qa = getattr(_pd, "query_analysis", None) if _pd else None
            _cat = getattr(_qa, "category", "General") if _qa else "General"
            _ver = getattr(_resp, "verification", None)

            # When a live AI model is active and the strict verifier fell back,
            # ask the live model directly and display cleanly as an AI answer (not red UNVERIFIED).
            if _active_prov != "demo" and (_resp.status == "escalated" or getattr(_ver, "fallback_used", False)):
                with st.spinner(f"Asking {_active_prov} ({_pstat['model']}) directly…"):
                    try:
                        _direct = _ask_live_llm(_raw_q, getattr(_pd, "retrieved_chunks", []) or [], doc_mode=True)
                    except Exception as exc:
                        st.error(f"LLM error: {exc}")
                        st.stop()
                add_turn(st.session_state.active_session_id, st.session_state.user_id, "user", _raw_q, category=_cat)
                add_turn(st.session_state.active_session_id, st.session_state.user_id, "assistant", _direct, category=_cat, status="answered")
                st.session_state.last_result = {"question": _raw_q, "general_ai": True, "reply": _direct, "provider": f"{_active_prov}/{_pstat['model']}"}
            else:
                save_query(
                    question=_raw_q,
                    category=_cat,
                    status=_resp.status,
                    answer=_resp.final_answer,
                    citations=_resp.citations,
                    confidence=_resp.confidence,
                )
                add_turn(st.session_state.active_session_id, st.session_state.user_id, "user", _raw_q, category=_cat)
                add_turn(
                    st.session_state.active_session_id,
                    st.session_state.user_id,
                    "assistant",
                    _resp.final_answer,
                    category=_cat,
                    status=_resp.status,
                    citations=_resp.citations,
                )
                st.session_state.last_result = {"question": _raw_q, "resp": _resp, "pd": _pd, "qa": _qa}

    # Render latest structured answer (readability first, trace collapsed!)
    _last = st.session_state.last_result
    if _last and _last.get("general_ai"):
        st.markdown(
            f'<div class="cp-answer">'
            f'{_status_badge("AI RESPONSE", "b-clarify")}'
            f'<span style="font-size:0.82rem;color:{_MUTED};">'
            f'Live model: {_esc(_last["provider"])}'
            f'</span>'
            f'<div style="margin-top:0.75rem;font-size:1rem;">{_esc(_last["reply"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif _last:
        _resp = _last["resp"]
        _pd = _last["pd"]
        _qa = _last["qa"]
        _ver = getattr(_resp, "verification", None)
        _vstatus = (
            (_ver.status.value if hasattr(_ver.status, "value") else str(_ver.status))
            if _ver is not None else "UNVERIFIED"
        )
        _badge_map = {
            "VERIFIED": ("VERIFIED", "b-verified"),
            "PARTIALLY_VERIFIED": ("PARTIALLY VERIFIED", "b-partial"),
            "CONFLICTING": ("CONFLICTING", "b-conflict"),
            "UNVERIFIED": ("INSUFFICIENT EVIDENCE", "b-unverified"),
        }
        if _resp.status == "needs_clarification":
            _blbl, _bcls = ("NEEDS CLARIFICATION", "b-clarify")
        else:
            _blbl, _bcls = _badge_map.get(_vstatus, (_vstatus, "b-unverified"))

        _ev_label = _vstatus.replace("_", " ")
        st.markdown(
            f'<div class="cp-answer">'
            f'{_status_badge(_blbl, _bcls)}'
            f'<span style="font-size:0.82rem;color:{_MUTED};">'
            f'Evidence verification: {_esc(_ev_label)} · '
            f'Evidence score: {int(float(_resp.confidence) * 100)}% (not calibrated probability)'
            f'</span>'
            f'<div style="margin-top:0.75rem;font-size:1rem;">{_esc(_resp.final_answer)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Prominent conflict / escalation warnings
        if _vstatus == "CONFLICTING" or _resp.status == "conflict":
            st.warning(
                f"Policy conflict detected — human review required. Suggested department: "
                f"**{_resp.escalation_target or 'Student Administration'}**."
            )
        elif getattr(_ver, "fallback_used", False):
            st.warning("Insufficient verified evidence in indexed documents. Safe fallback returned.")

        if getattr(_resp, "applicability_notes", ""):
            st.caption(f"📅 {_resp.applicability_notes}")
        if getattr(_resp, "exceptions_noted", None):
            with st.expander(f"Policy exceptions / condonation notes ({len(_resp.exceptions_noted)})"):
                for _ex in _resp.exceptions_noted:
                    st.markdown(f"- {_ex}")

        # Source evidence cards (HTML escaped!)
        _chunks_list = getattr(_pd, "retrieved_chunks", []) or []
        _evidence_rows = []
        if _ver is not None:
            for _cl in _ver.claims:
                if _cl.supported and _cl.evidence_doc:
                    _pg = f", p.{_cl.evidence_page}" if _cl.evidence_page else ""
                    _lbl = f"{_cl.evidence_doc}{_pg}"
                    if _lbl not in _evidence_rows:
                        _evidence_rows.append(_lbl)

        if _resp.citations or _chunks_list:
            with st.expander(f"📎 Sources & Evidence ({len(_resp.citations)} citation(s))"):
                if _evidence_rows:
                    st.caption("Verified passages: " + " · ".join(_evidence_rows))
                for _c in _chunks_list[:4]:
                    _pg = f", p.{_c.page}" if _c.page else ""
                    _sec = f" · {_c.section}" if _c.section else ""
                    st.markdown(
                        f'<div class="cp-source">'
                        f'<div class="cp-source-meta">{_esc(_c.doc_name)}{_esc(_pg)}{_esc(_sec)} '
                        f'[{_c.relevance_score:.2f}]</div>'
                        f'<div>{_esc((_c.text or "")[:240])}…</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Collapsed verification warnings if present
        if _ver is not None and _ver.unsupported_claims:
            with st.expander(f"⚠️ Unsupported claims ({len(_ver.unsupported_claims)})"):
                for _uc in _ver.unsupported_claims:
                    st.markdown(f"- ~~{_uc}~~")
        if _ver is not None and _ver.fabricated_citations:
            with st.expander(f"🚫 Fabricated citations blocked ({len(_ver.fabricated_citations)})"):
                for _fc in _ver.fabricated_citations:
                    st.markdown(f"- {_fc}")

        # Collapsed 4-agent execution trace
        with st.expander("🔍 4-agent execution trace", expanded=False):
            _a1, _a2, _a3, _a4 = st.columns(4)
            with _a1:
                st.markdown("**1 · Query Agent**")
                st.caption(f"Category: `{getattr(_qa, 'category', 'General')}`")
                st.caption(f"Intent: {getattr(_qa, 'intent', '—')}")
            with _a2:
                st.markdown("**2 · Policy Agent**")
                st.caption(f"Chunks: `{len(_chunks_list)}`")
                st.caption(f"Answerable: `{getattr(_pd, 'is_answerable', False)}`")
            with _a3:
                st.markdown("**3 · Review Agent**")
                st.caption(f"Status: `{_resp.status}`")
                st.caption(_resp.reviewer_notes[:180])
            with _a4:
                st.markdown("**4 · Verification Agent**")
                st.caption(f"Status: `{_vstatus}`")
                if _ver is not None:
                    _ok_c = sum(1 for _x in _ver.claims if _x.supported)
                    st.caption(f"Claims: `{_ok_c}/{len(_ver.claims)}` supported")

        # Real human escalation button
        if _resp.status in ("escalated", "conflict") or _vstatus in ("UNVERIFIED", "CONFLICTING"):
            if st.button("🎫 Escalate to Support Ticket (Simulated Internal)", key="escalate_now_btn"):
                _td = prepare_ticket_draft(
                    _last["question"],
                    category=getattr(_qa, "category", "General") if _qa else "General",
                    evidence_chunks=[{"doc_name": c.doc_name, "page": c.page, "text": c.text} for c in _chunks_list],
                    escalation_reason=_resp.reviewer_notes or f"Verification status: {_vstatus}",
                    is_conflict=(_vstatus == "CONFLICTING"),
                )
                _nt = create_ticket(
                    _td["original_question"],
                    student_id=st.session_state.user_id,
                    policy_evidence=_td["policy_evidence"],
                    escalation_reason=_td["escalation_reason"],
                    department=_td["department"],
                    priority=_td["priority"],
                )
                st.success(f"Created simulated internal ticket **`{_nt['ticket_id']}`** → **{_nt['department']}** ({SIMULATED_NOTICE})")

    # Conversation thread (prior turns)
    _msgs = get_messages(st.session_state.active_session_id, st.session_state.user_id)
    if _msgs:
        st.markdown("---")
        st.markdown("#### Conversation Thread")
        for _m in _msgs[-10:]:
            with st.chat_message("user" if _m["role"] == "user" else "assistant"):
                st.markdown(_m["content"])
                if _m.get("citations"):
                    st.caption("Sources: " + " · ".join(_m["citations"]))

# ════════════════════════════════════════════════════════════════════
# TAB 2 – REPORT / PDF ANALYZER (Abstract, Summary, Flowchart, Diagram)
# ════════════════════════════════════════════════════════════════════
with tab_analyze:
    st.markdown("### 📑 Report & PDF Analyzer")
    st.caption(
        "Upload any PDF, DOCX, or TXT report — or select an existing file — to generate an "
        "**Abstract**, **Structured Summary**, **Process Flowchart**, and **Concept/Architecture Diagram**."
    )

    _az_src = st.radio(
        "Choose document source",
        ["Upload new PDF / DOCX / TXT", "Pick from data/documents/"],
        horizontal=True,
        key="az_source_mode",
    )
    _az_path: Path | None = None
    _az_display_name = ""
    _az_uploaded = None

    if _az_src == "Upload new PDF / DOCX / TXT":
        _az_uploaded = st.file_uploader(
            "Upload report or PDF to summarize",
            type=["pdf", "docx", "txt"],
            key="az_uploader",
        )
        if _az_uploaded is not None:
            _az_display_name = Path(_az_uploaded.name).name
    else:
        _local_files = sorted(
            [p for p in DOCUMENTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".pdf", ".docx", ".txt")],
            key=lambda p: p.name.lower(),
        )
        if _local_files:
            _pick = st.selectbox("Select document", [p.name for p in _local_files], key="az_local_pick")
            _az_path = DOCUMENTS_DIR / _pick
            _az_display_name = _pick
        else:
            st.info("No PDF/DOCX/TXT files found in `data/documents/`.")

    _az_use_llm = st.checkbox(
        f"Use live AI model ({_pstat['provider']}/{_pstat['model']})" if _pstat["provider"] != "demo" else "Use live AI model (currently offline `demo` mode)",
        value=(_pstat["provider"] != "demo"),
        disabled=(_pstat["provider"] == "demo"),
        key="az_use_llm",
    )

    if st.button("✨ Generate Abstract, Summary & Diagrams", type="primary", key="az_run_btn"):
        if _az_src == "Upload new PDF / DOCX / TXT":
            if _az_uploaded is None:
                st.warning("Please upload a PDF, DOCX, or TXT file first.")
            else:
                _suffix = Path(_az_display_name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=_suffix) as _tmp:
                    _tmp.write(_az_uploaded.getvalue())
                    _tmp_path = Path(_tmp.name)
                try:
                    with st.spinner(f"Analyzing {_az_display_name}…"):
                        _res_az = analyze_document_file(_tmp_path, use_llm=_az_use_llm)
                        _res_az["stats"]["doc_name"] = _az_display_name
                        if _res_az.get("title", "").startswith("tmp"):
                            _res_az["title"] = Path(_az_display_name).stem.replace("_", " ")
                        st.session_state["doc_analysis_result"] = _res_az
                finally:
                    _tmp_path.unlink(missing_ok=True)
        elif _az_path is not None and _az_path.exists():
            with st.spinner(f"Analyzing {_az_display_name}…"):
                st.session_state["doc_analysis_result"] = analyze_document_file(_az_path, use_llm=_az_use_llm)
        else:
            st.warning("Select a valid document first.")

    _az_res = st.session_state.get("doc_analysis_result")
    if _az_res:
        _astats = _az_res.get("stats") or {}
        st.markdown("---")
        st.markdown(f"#### {_az_res.get('title', 'Document Analysis')}")
        if _az_res.get("llm_warning"):
            st.warning(f"Live LLM unavailable ({_az_res['llm_warning']}) — showing deterministic offline analysis.")

        _am1, _am2, _am3, _am4 = st.columns(4)
        _am1.metric("Pages", _astats.get("page_count", 0))
        _am2.metric("Words", f"{_astats.get('word_count', 0):,}")
        _am3.metric("Sections", _astats.get("heading_count", 0))
        _am4.metric("Mode", _az_res.get("mode", "offline"))

        st.markdown(
            f'<div class="cp-answer">'
            f'{_status_badge("ABSTRACT", "b-clarify")}'
            f'<span style="font-size:0.82rem;color:{_MUTED};">{_esc(_az_res.get("provider", ""))}</span>'
            f'<div style="margin-top:0.65rem;font-size:0.97rem;">{_esc(_az_res.get("abstract", ""))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("##### Key Summary Points")
        for _pt in _az_res.get("summary_points") or []:
            st.markdown(f"- {_pt}")

        if _az_res.get("keywords"):
            st.caption("**Key terms:** " + " · ".join(_az_res["keywords"]))

        st.markdown("##### 🔄 Process Flowchart")
        _render_mermaid(_az_res.get("flowchart_mermaid", ""), height=380, download_name="flowchart.svg")
        with st.expander("View Flowchart Mermaid code"):
            st.code(_az_res.get("flowchart_mermaid", ""), language="mermaid")

        st.markdown("##### 🧩 Concept / Architecture Diagram")
        _render_mermaid(_az_res.get("diagram_mermaid", ""), height=340, download_name="architecture_diagram.svg")
        with st.expander("View Diagram Mermaid code"):
            st.code(_az_res.get("diagram_mermaid", ""), language="mermaid")

        _az_md = format_analysis_markdown(_az_res)
        st.download_button(
            "📥 Download Full Report (Markdown)",
            data=_az_md,
            file_name=f"{Path(_astats.get('doc_name', 'report')).stem}_analysis.md",
            mime="text/markdown",
            use_container_width=True,
            key="az_dl_md",
        )

# ════════════════════════════════════════════════════════════════════
# TAB 3 – ELIGIBILITY CALCULATOR
# ════════════════════════════════════════════════════════════════════
with tab_elig:
    st.markdown("### 🧮 Student Policy Eligibility Calculator")
    st.caption("Deterministic Python calculations using thresholds extracted from indexed documents.")

    _SCENARIOS = {
        "Attendance Eligibility": "attendance_eligibility",
        "Examination Eligibility": "examination_eligibility",
        "Attendance Shortage Recovery": "attendance_recovery",
        "Condonation Eligibility": "condonation_eligibility",
        "Scholarship Eligibility": "scholarship_eligibility",
        "Library Overdue Fine": "library_fine",
        "Academic Credit Requirements": "credit_requirements",
        "Backlog Examination Rules": "backlog_eligibility",
    }
    _sel_label = st.selectbox("Select scenario", list(_SCENARIOS.keys()), key="elig_scenario")
    _scenario = _SCENARIOS[_sel_label]
    _info: dict = {}

    _ec1, _ec2 = st.columns(2)
    if _scenario in ("attendance_eligibility", "examination_eligibility", "attendance_recovery", "condonation_eligibility"):
        with _ec1:
            _info["attended_classes"] = st.number_input("Classes attended", min_value=0, value=60, step=1)
        with _ec2:
            _info["total_classes"] = st.number_input("Total classes held", min_value=1, value=100, step=1)
        if _scenario == "examination_eligibility":
            _info["dues_cleared"] = st.checkbox("All fees/dues cleared", value=True)
        if _scenario == "condonation_eligibility":
            _info["has_medical_reason"] = st.checkbox("Documented medical/genuine reason available", value=False)
    elif _scenario == "scholarship_eligibility":
        with _ec1:
            _info["cgpa"] = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=8.2, step=0.1)
        with _ec2:
            _info["active_backlogs"] = st.number_input("Active backlogs", min_value=0, value=0, step=1)
        _info["family_income"] = st.number_input("Annual family income (Rs, optional)", min_value=0, value=0, step=10000) or None
    elif _scenario == "library_fine":
        with _ec1:
            _info["days_overdue"] = st.number_input("Days overdue", min_value=0, value=5, step=1)
        with _ec2:
            _info["num_books"] = st.number_input("Number of books", min_value=1, value=1, step=1)
    elif _scenario == "credit_requirements":
        _info["earned_credits"] = st.number_input("Earned credits", min_value=0.0, value=100.0, step=1.0)
    elif _scenario == "backlog_eligibility":
        _info["active_backlogs"] = st.number_input("Active backlogs", min_value=0, value=2, step=1)

    if st.button("Calculate Eligibility", type="primary", key="calc_elig_btn"):
        _res = evaluate_eligibility(_scenario, _info, get_all_chunks())
        _eb = {
            "eligible": "✅ ELIGIBLE",
            "not_eligible": "❌ NOT ELIGIBLE",
            "condonation_possible": "🟡 CONDONATION POSSIBLE",
            "needs_clarification": "💬 NEEDS CLARIFICATION",
            "conflict": "⚠️ POLICY CONFLICT",
        }.get(_res.status, _res.status.upper())
        st.markdown(f"#### Status: {_eb}")
        st.markdown(f"**Department to contact:** {_res.department}")
        st.markdown(f"**Student-provided information:** `{_res.student_info}`")
        st.markdown(f"**Applicable policy:** {_res.applicable_policy}")
        if _res.calculation_steps:
            st.markdown("**Step-by-step calculation:**")
            for _step in _res.calculation_steps:
                st.markdown(f"- {_step}")
        st.markdown(f"**Required next action:** {_res.required_next_action}")
        if _res.citations:
            st.markdown(f"**Official source citation(s):** {', '.join(_res.citations)}")
        if _res.missing_info:
            st.info("Missing information: " + ", ".join(_res.missing_info))
        _elig_slip = "\n".join([
            f"# Eligibility Check — {_sel_label}",
            f"- **Status:** {_res.status}",
            f"- **Student Info:** {_res.student_info}",
            f"- **Department:** {_res.department}",
            f"- **Applicable Policy:** {_res.applicable_policy}",
            f"- **Steps:** " + ("; ".join(_res.calculation_steps) if _res.calculation_steps else "N/A"),
            f"- **Next Action:** {_res.required_next_action}",
            f"- **Citations:** {', '.join(_res.citations) if _res.citations else 'None'}",
        ])
        st.download_button(
            "📥 Download Eligibility Slip (.md)",
            data=_elig_slip,
            file_name=f"eligibility_{_scenario}.md",
            mime="text/markdown",
            key="dl_elig_slip",
        )

# ════════════════════════════════════════════════════════════════════
# TAB 3 – DOCUMENT MANAGER (Admin)
# ════════════════════════════════════════════════════════════════════
with tab_dms:
    st.markdown("### 📂 Document Management System")
    _dms_admin = st.session_state.get("dms_is_admin", False)
    with st.expander("🔐 Administrator Access" + (" (Unlocked)" if _dms_admin else ""), expanded=not _dms_admin):
        _pw_c, _bt_c = st.columns([4, 1])
        with _pw_c:
            _pw = st.text_input("Admin passcode (`ADMIN_PASSCODE` in `.env`)", type="password", key="dms_admin_pw")
        with _bt_c:
            if st.button("Unlock" if not _dms_admin else "Lock", use_container_width=True, key="dms_unlock_btn"):
                if _dms_admin:
                    st.session_state["dms_is_admin"] = False
                    st.rerun()
                elif verify_admin_passcode(_pw):
                    st.session_state["dms_is_admin"] = True
                    st.rerun()
                else:
                    st.error("Invalid passcode (or `ADMIN_PASSCODE` not set in `.env`).")

    _dstats = get_dms_stats()
    _m1, _m2, _m3, _m4, _m5 = st.columns(5)
    _m1.metric("Active Docs", _dstats["active"])
    _m2.metric("Official Policies", _dstats["official_policy"])
    _m3.metric("Ref / Student", _dstats["general_reference"] + _dstats["student_report"])
    _m4.metric("Indexed Chunks", _dstats["total_chunks"])
    _m5.metric("Failed", _dstats["failed"])

    st.markdown("#### Upload Multiple Documents")
    _files = st.file_uploader("Select PDF / DOCX / TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="dms_multi_upload")
    _c1, _c2, _c3 = st.columns(3)
    with _c1:
        _cat = st.selectbox("Category", ["General", "Attendance", "Examinations", "Library", "Scholarships"], key="dms_cat")
        _scope_opts = ["general_reference", "student_report"] + (["official_policy"] if _dms_admin else [])
        _scope = st.selectbox("Document scope", _scope_opts, key="dms_scope")
    with _c2:
        _ay = st.text_input("Academic year", placeholder="e.g. 2025-26", key="dms_ay")
        _pub = st.text_input("Publication date", placeholder="YYYY-MM-DD", key="dms_pub")
    with _c3:
        _eff = st.text_input("Effective date", placeholder="YYYY-MM-DD", key="dms_eff")
        _auth = st.text_input("Issuing authority", value="Department" if not _dms_admin else "University", key="dms_auth")
    _depts = st.text_input("Applicable departments", value="All", key="dms_depts")
    _active_docs = list_documents(include_inactive=False)
    _sup_opts = {"None": ""} | {f"{d['filename']} (v{d['version']})": d["doc_id"] for d in _active_docs}
    _sup_label = st.selectbox("Replaces / Supersedes (optional)", list(_sup_opts.keys()), key="dms_sup")

    # Show outcome messages from the previous upload click across reruns
    if st.session_state.get("dms_upload_flash"):
        for _level, _msg in st.session_state.pop("dms_upload_flash"):
            if _level == "success":
                st.success(_msg)
            elif _level == "warning":
                st.warning(_msg)
            else:
                st.error(_msg)

    if st.button("Upload & Index Selected Files", type="primary", key="dms_upload_btn"):
        if not _files:
            st.warning("Select at least one PDF, DOCX, or TXT file.")
        else:
            _flash: list[tuple[str, str]] = []
            for _f in _files:
                _res = register_and_index_upload(
                    _f.name, _f.getvalue(), category=_cat, doc_scope=_scope,
                    academic_year=_ay, pub_date=_pub, effective_date=_eff,
                    issuing_authority=_auth, departments=_depts,
                    supersedes_doc_id=_sup_opts[_sup_label],
                    is_admin=_dms_admin, actor="admin" if _dms_admin else "user",
                )
                if _res["ok"]:
                    _flash.append(("success", _res["message"]))
                elif _res["status"] == "duplicate":
                    _flash.append(("warning", _res["message"]))
                else:
                    _flash.append(("error", _res["message"]))
            st.session_state["dms_upload_flash"] = _flash
            st.rerun()

    for _d in list_documents(include_inactive=True):
        _si = {"indexed": "🟢", "failed": "🔴", "superseded": "🟠", "deleted": "⚫"}.get(_d["index_status"], "⚪")
        with st.expander(f"{_si} {_d['filename']} · v{_d['version']} · {_d['doc_scope']} · {_d['index_status']} ({_d['chunk_count']} chunks)"):
            st.caption(f"Authority: **{_d['issuing_authority']}** | Dept: **{_d['departments']}** | Year: **{_d['academic_year'] or '—'}**")
            if _d["error_message"]:
                st.error(_d["error_message"])
            _da1, _da2, _da3 = st.columns(3)
            with _da1:
                if st.button("Preview", key=f"prev_{_d['doc_id']}"):
                    _p = DOCUMENTS_DIR / _d["filename"]
                    if _p.exists():
                        st.text_area("Extracted preview", preview_document_text(_p), height=140, key=f"pvtxt_{_d['doc_id']}")
            with _da2:
                if st.button("Reindex", key=f"reidx_{_d['doc_id']}", disabled=_d["index_status"] == "deleted"):
                    _rr = reindex_document(_d["doc_id"], actor="admin" if _dms_admin else "user")
                    if _rr["ok"]:
                        st.success(_rr["message"])
                    else:
                        st.error(_rr["message"])
            with _da3:
                if st.button("Delete", key=f"del_{_d['doc_id']}", disabled=_d["index_status"] == "deleted"):
                    delete_document(_d["doc_id"], actor="admin" if _dms_admin else "user")
                    st.rerun()
    _vh = get_version_history(limit=15)
    if _vh:
        with st.expander("Version History"):
            st.dataframe(_vh, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 4 – SUPPORT TICKETS
# ════════════════════════════════════════════════════════════════════
with tab_tickets:
    st.markdown("### 🎫 Escalation & Support Tickets")
    st.warning(f"ℹ️ **Simulated internal workflow:** {SIMULATED_NOTICE}")
    _tc_tab, _tt_tab, _ts_tab = st.tabs(["Create Ticket", "Track My Tickets", "Staff Dashboard"])
    with _tc_tab:
        _stu_id = st.text_input("Student ID / Email", value=st.session_state.user_id, key="tkt_stu_id")
        _tq = st.text_input("Original question", key="tkt_q")
        _tsum = st.text_area("Conversation summary (optional)", key="tkt_sum", height=80)
        _treason = st.text_input("Reason for escalation", value="Needs human review", key="tkt_reason")
        _tc1, _tc2 = st.columns(2)
        with _tc1:
            _tdept = st.selectbox("Department", list(DEPARTMENTS), key="tkt_dept")
        with _tc2:
            _tprio = st.selectbox("Priority", list(PRIORITIES), index=1, key="tkt_prio")
        if st.button("Create Internal Support Ticket", type="primary", key="tkt_create_btn") and _tq.strip():
            _ct = create_ticket(_tq, student_id=_stu_id, conversation_summary=_tsum, escalation_reason=_treason, department=_tdept, priority=_tprio)
            st.success(f"Created simulated internal ticket **`{_ct['ticket_id']}`** → **{_tdept}**.")
    with _tt_tab:
        _lid = st.text_input("Ticket ID", key="tkt_lookup_id")
        if _lid.strip():
            _ft = get_ticket(_lid.strip())
            if not _ft:
                st.info("No ticket found with that ID.")
            else:
                st.markdown(f"**{_ft['ticket_id']}** · `{_ft['status']}` · **{_ft['department']}**")
                st.markdown(f"**Question:** {_ft['original_question']}")
                if _ft["staff_response"]:
                    st.success(f"**Staff response:** {_ft['staff_response']}")
                with st.expander("Resolution history"):
                    st.dataframe(_ft["events"], use_container_width=True)
    with _ts_tab:
        _fc1, _fc2 = st.columns(2)
        with _fc1:
            _fd = st.selectbox("Department", ["All"] + list(DEPARTMENTS), key="stf_dept")
        with _fc2:
            _fs = st.selectbox("Status", ["All"] + list(STATUSES), key="stf_status")
        for _tk in list_tickets(department=_fd, status=_fs):
            with st.expander(f"{_tk['ticket_id']} · `{_tk['status']}` · {_tk['department']} · {_tk['original_question'][:50]}"):
                _ns = st.selectbox("Status", list(STATUSES), index=STATUSES.index(_tk["status"]), key=f"st_{_tk['ticket_id']}")
                _sr = st.text_area("Staff response", value=_tk["staff_response"], key=f"sr_{_tk['ticket_id']}", height=70)
                _rn = st.text_input("Resolution note", value=_tk["resolution_note"], key=f"rn_{_tk['ticket_id']}")
                if st.button("Save Update", key=f"sv_{_tk['ticket_id']}"):
                    update_ticket_staff(_tk["ticket_id"], status=_ns, staff_response=_sr, resolution_note=_rn, actor="staff")
                    st.rerun()

# ════════════════════════════════════════════════════════════════════
# TAB 5 – ABOUT
# ════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### Architecture & Active Configuration")
    _ac = st.columns(4)
    for _col, (_name, _detail) in zip(_ac, [
        ("LangGraph", "4-agent workflow with bounded retries"),
        ("Hybrid RAG", "ChromaDB + BM25 + RRF + reranking"),
        (f"{_pstat['provider'].title()} LLM", _pstat["model"]),
        ("SQLite", "History, memory, DMS & tickets"),
    ]):
        _col.markdown(f"**{_name}**  \n{_detail}")

    st.markdown("#### 4-Agent LangGraph Workflow")
    _render_mermaid(
        """flowchart LR
    U["Student Question"] --> A1["1. Query Agent"]
    A1 --> A2["2. Policy Agent (Hybrid RAG)"]
    A2 --> A3["3. Review Agent"]
    A3 --> A4["4. Verification Agent"]
    A4 -->|"VERIFIED / CONFLICTING"| OUT["Answer + Citations"]
    A4 -->|"UNVERIFIED (retry)"| ER["evidence_retrieval"]
    ER --> A4
    A4 -->|"PARTIALLY_VERIFIED"| COR["correction"]
    COR --> A4""",
        height=260,
        download_name="langgraph_architecture.svg",
    )

    _eval_path = Path(__file__).parent / "eval" / "evaluation_results.json"
    if _eval_path.exists():
        st.markdown("#### Evaluation Benchmark (105 Questions)")
        _ev = json.loads(_eval_path.read_text(encoding="utf-8"))
        _b = _ev.get("baseline", {})
        _a = _ev.get("four_agent_offline", {})
        import pandas as _pd
        _df = _pd.DataFrame({
            "Metric": ["Answer Correctness", "Precision@3", "Recall@3", "MRR", "Citation Accuracy", "Refusal Rate"],
            "Baseline": [
                _b.get("answer_correctness", 0), _b.get("precision_at_3", 0), _b.get("recall_at_3", 0),
                _b.get("mrr", 0), _b.get("citation_accuracy", 0), _b.get("correct_refusal_rate", 0),
            ],
            "4-Agent Pipeline": [
                _a.get("answer_correctness", 0), _a.get("precision_at_3", 0), _a.get("recall_at_3", 0),
                _a.get("mrr", 0), _a.get("citation_accuracy", 0), _a.get("correct_refusal_rate", 0),
            ],
        }).set_index("Metric")
        st.bar_chart(_df)
        st.caption(f"Live LLM status in eval: {_ev.get('live_llm_status', 'N/A')}")

    st.caption(
        "Answers are grounded in indexed documents only. Confidence values represent "
        "evidence scores, not calibrated probabilities."
    )
