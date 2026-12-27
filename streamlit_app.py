"""
Campus Policy Helpdesk – Streamlit UI  (interactive rebuild)
Run: streamlit run streamlit_app.py
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import logging
logging.basicConfig(level=logging.WARNING)

from app.agents.graph import run_helpdesk
from app.core.document_processor import ingest_document, ingest_all_documents, document_count
from app.core.database import init_db, save_query, get_history
from app.core.config import DOCUMENTS_DIR

init_db()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Policy Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', system-ui, sans-serif;
    background: #f4f6fb;
}

/* ── hero banner ── */
.hero {
    background: linear-gradient(135deg,#1a237e 0%,#1565c0 60%,#0288d1 100%);
    color:#fff;
    padding:2rem 2.5rem 1.6rem;
    border-radius:16px;
    margin-bottom:1.5rem;
    box-shadow:0 8px 32px rgba(21,101,192,.25);
    position:relative;
    overflow:hidden;
}
.hero::after {
    content:'';
    position:absolute;
    right:-60px;top:-60px;
    width:220px;height:220px;
    background:rgba(255,255,255,.06);
    border-radius:50%;
}
.hero h1{margin:0;font-size:2rem;font-weight:800;letter-spacing:-.02em;}
.hero p {margin:.5rem 0 0;opacity:.85;font-size:.95rem;max-width:580px;}
.hero-badges{display:flex;gap:.5rem;margin-top:1rem;flex-wrap:wrap;}
.hbadge{background:rgba(255,255,255,.18);color:#fff;border-radius:20px;
        padding:3px 12px;font-size:.75rem;font-weight:600;letter-spacing:.04em;}

/* ── chat bubble input area ── */
.chat-wrap{background:#fff;border-radius:14px;padding:1.1rem 1.3rem;
           box-shadow:0 2px 12px rgba(0,0,0,.07);margin-bottom:1.2rem;}

/* ── quick-question chips ── */
.chip-row{display:flex;gap:.5rem;flex-wrap:wrap;margin:0 0 1rem;}
.chip{display:inline-block;padding:5px 14px;border-radius:20px;font-size:.8rem;
      font-weight:600;cursor:pointer;border:1.5px solid #1565c0;color:#1565c0;
      background:#fff;transition:all .15s;}
.chip:hover{background:#1565c0;color:#fff;}

/* ── agent pipeline cards ── */
.agent-card{background:#fff;border-radius:12px;padding:1.1rem 1.2rem;
            box-shadow:0 2px 10px rgba(0,0,0,.06);height:100%;}
.agent-card h4{margin:0 0 .7rem;font-size:.85rem;font-weight:700;
               text-transform:uppercase;letter-spacing:.07em;color:#546e7a;}
.agent-step{display:flex;align-items:center;gap:.5rem;margin-bottom:.45rem;
            font-size:.85rem;}
.step-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;}
.dot-blue{background:#1565c0;}
.dot-green{background:#2e7d32;}
.dot-orange{background:#e65100;}
.dot-red{background:#c62828;}

/* ── chunk pill ── */
.chunk-pill{background:#f1f5ff;border:1px solid #c5cae9;border-radius:8px;
            padding:.6rem .8rem;margin-bottom:.45rem;font-size:.78rem;line-height:1.4;}
.chunk-title{font-weight:700;color:#1a237e;}
.chunk-score{color:#1565c0;font-weight:600;}

/* ── status badge ── */
.sbadge{display:inline-flex;align-items:center;gap:.35rem;padding:4px 14px;
        border-radius:20px;font-size:.8rem;font-weight:700;}
.sb-answered{background:#e8f5e9;color:#1b5e20;}
.sb-conflict{background:#fff8e1;color:#f57f17;}
.sb-escalated{background:#fce4ec;color:#b71c1c;}
.sb-needs_clarification{background:#e3f2fd;color:#0d47a1;}

/* ── verification badges ── */
.sb-verified{background:#e8f5e9;color:#1b5e20;}
.sb-partially_verified{background:#fff8e1;color:#f57f17;}
.sb-unverified{background:#fce4ec;color:#b71c1c;}
.sb-conflicting{background:#f3e5f5;color:#6a1b9a;}

/* ── confidence ring ── */
.conf-row{display:flex;align-items:center;gap:.7rem;margin-top:.5rem;}
.conf-bar-bg{background:#e0e0e0;border-radius:6px;height:8px;flex:1;}
.conf-bar{border-radius:6px;height:8px;}
.conf-pct{font-size:.85rem;font-weight:700;min-width:36px;}

/* ── answer card ── */
.ans-card{border-radius:12px;padding:1.4rem 1.6rem;margin:1rem 0;
          border-left:5px solid;line-height:1.7;}
.ans-answered{background:#f0f7ff;border-color:#1565c0;}
.ans-conflict{background:#fffde7;border-color:#f9a825;}
.ans-escalated{background:#fce4ec;border-color:#c62828;}
.ans-needs_clarification{background:#e8f5e9;border-color:#2e7d32;}

/* ── history card ── */
.hist-card{background:#fff;border-radius:10px;padding:.8rem 1rem;
           margin-bottom:.5rem;box-shadow:0 1px 6px rgba(0,0,0,.06);
           border-left:3px solid #90caf9;font-size:.83rem;}
.hist-card b{font-size:.88rem;}

/* ── stat card ── */
.stat-box{background:#fff;border-radius:12px;padding:1rem;text-align:center;
          box-shadow:0 2px 10px rgba(0,0,0,.06);}
.stat-box .num{font-size:1.8rem;font-weight:800;color:#1565c0;}
.stat-box .lbl{font-size:.75rem;color:#78909c;text-transform:uppercase;letter-spacing:.06em;}

/* ── pipeline flow ── */
.flow-wrap{display:flex;align-items:center;gap:.4rem;margin-bottom:1rem;flex-wrap:wrap;}
.flow-node{background:#1565c0;color:#fff;border-radius:8px;
           padding:5px 14px;font-size:.78rem;font-weight:700;}
.flow-arrow{color:#90a4ae;font-size:1.1rem;}
.flow-node.active{background:#43a047;box-shadow:0 0 0 3px #c8e6c9;}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"]{gap:.5rem;}
.stTabs [data-baseweb="tab"]{border-radius:8px;padding:6px 18px;
    font-weight:600;font-size:.85rem;}

/* sidebar */
[data-testid="stSidebar"]{background:#fff;}
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "question_input" not in st.session_state:
    st.session_state.question_input = ""
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "ask"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Campus Helpdesk")
    st.markdown("---")

    # Stats row
    total_q = len(get_history(1000))
    chunks  = document_count()
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(f'<div class="stat-box"><div class="num">{chunks}</div>'
                    f'<div class="lbl">Chunks</div></div>', unsafe_allow_html=True)
    with sc2:
        st.markdown(f'<div class="stat-box"><div class="num">{total_q}</div>'
                    f'<div class="lbl">Queries</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📁 Documents")

    if st.button("🔄 Index folder", use_container_width=True):
        with st.spinner("Indexing…"):
            results = ingest_all_documents()
        for fname, n in results.items():
            st.success(f"✅ {fname}: {n} chunks")
        if not results:
            st.info("No new documents found.")
        st.rerun()

    uploaded = st.file_uploader("Upload PDF / DOCX / TXT", type=["pdf","docx","txt"])

    # Show the outcome of the index run that triggered the last rerun.
    if st.session_state.get("upload_flash"):
        st.success(st.session_state.pop("upload_flash"))

    if uploaded is None:
        # File cleared from the uploader -> allow the same file to be indexed again.
        st.session_state.pop("uploaded_sig", None)
    else:
        data = uploaded.getvalue()  # re-readable; .read() is at EOF on later reruns
        sig = (uploaded.name, len(data))
        if sig != st.session_state.get("uploaded_sig"):
            dest = DOCUMENTS_DIR / uploaded.name
            dest.write_bytes(data)
            with st.spinner(f"Indexing {uploaded.name}…"):
                n = ingest_document(dest)
            st.session_state["uploaded_sig"] = sig
            st.session_state["upload_flash"] = f"Indexed {n} chunks from {uploaded.name}"
            st.rerun()

    st.markdown("---")
    st.markdown("#### 🧪 Try a demo question")
    DEMOS = [
        ("📋 Attendance", "What is the minimum attendance required for semester examinations?"),
        ("📚 Library fine", "How much is the fine for returning library books late?"),
        ("🎓 Scholarship", "What merit scholarships are available and who is eligible?"),
        ("📝 Supplementary", "Can I appear in a supplementary exam if I fail in two subjects?"),
        ("🔴 Escalation", "What is the procedure to get a duplicate identity card?"),
    ]
    for label, q in DEMOS:
        if st.button(label, use_container_width=True, key=f"demo_{label}"):
            st.session_state.question_input = q
            st.rerun()

    st.markdown("---")
    st.markdown("#### 🕑 Recent")
    for h in get_history(5):
        icon = {"answered":"✅","conflict":"⚠️","escalated":"🔴"}.get(h["status"],"❓")
        st.markdown(
            f'<div class="hist-card">{icon} <b>{h["question"][:48]}…</b><br>'
            f'<span style="color:#78909c">{h["category"]} · {h["status"]}</span></div>',
            unsafe_allow_html=True,
        )

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🎓 Campus Policy Helpdesk</h1>
  <p>Ask any question about college policies. Answers come directly from official handbooks and circulars.</p>
  <div class="hero-badges">
    <span class="hbadge">📋 Attendance</span>
    <span class="hbadge">📝 Examinations</span>
    <span class="hbadge">📚 Library</span>
    <span class="hbadge">🎓 Scholarships</span>
  </div>
</div>
""", unsafe_allow_html=True)

if document_count() == 0:
    st.warning("⚠️ No documents indexed yet. Use **Index folder** in the sidebar.", icon="📄")

# ── Quick-question chips ───────────────────────────────────────────────────────
st.markdown("**Quick questions:**")
chip_cols = st.columns(5)
CHIPS = [
    ("Min. attendance?",    "What is the minimum attendance required for semester examinations?"),
    ("Library fine?",       "How much is the fine for overdue library books?"),
    ("Scholarship rules?",  "What merit scholarships are available and who qualifies?"),
    ("Supplementary exam?", "Can I appear in a supplementary exam if I fail in two subjects?"),
    ("Exam eligibility?",   "What are the conditions to receive a hall ticket for examinations?"),
]
for col, (chip_label, chip_q) in zip(chip_cols, CHIPS):
    with col:
        if st.button(chip_label, use_container_width=True, key=f"chip_{chip_label}"):
            st.session_state.question_input = chip_q
            st.rerun()

st.markdown("---")

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_ask, tab_history, tab_about = st.tabs(["💬 Ask a Question", "🕑 Query History", "ℹ️ About"])

# ════════════════════════════════════════════════════════════════════
# TAB 1 – ASK
# ════════════════════════════════════════════════════════════════════
with tab_ask:

    with st.container():
        st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
        col_q, col_btn = st.columns([6, 1])
        with col_q:
            question = st.text_input(
                "question",
                placeholder="✏️  Type your policy question here…",
                label_visibility="collapsed",
                key="question_input",
            )
        with col_btn:
            ask = st.button("Ask →", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Run pipeline ──────────────────────────────────────────────────
    if ask and question.strip():        # Animated pipeline progress
        prog_placeholder = st.empty()
        with prog_placeholder.container():
            st.markdown(
                '<div class="flow-wrap">'
                '<span class="flow-node active">🔍 Query Agent</span>'
                '<span class="flow-arrow">→</span>'
                '<span class="flow-node">📚 Policy Agent</span>'
                '<span class="flow-arrow">→</span>'
                '<span class="flow-node">✅ Review Agent</span>'
                '<span class="flow-arrow">→</span>'
                '<span class="flow-node">🛡️ Verification Agent</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        bar = st.progress(0, text="Query Agent classifying…")

        try:
            # Step 1 indicator
            time.sleep(0.3)
            bar.progress(33, text="Policy Agent retrieving documents…")
            time.sleep(0.2)
            bar.progress(66, text="Review Agent drafting answer…")
            bar.progress(80, text="Verification Agent checking claims & citations…")

            state = run_helpdesk(question.strip())

            bar.progress(100, text="Done ✅")
            time.sleep(0.3)
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            bar.empty()
            prog_placeholder.empty()
            st.stop()

        bar.empty()
        prog_placeholder.empty()

        resp = state.get("response")
        if resp is None:
            st.error("No response from pipeline.")
            st.stop()

        # Unpack nested objects
        pd  = getattr(resp, "policy_draft", None)
        qa  = getattr(pd,  "query_analysis", None) if pd else None

        # Save
        save_query(
            question=question,
            category=getattr(qa, "category", "Unknown"),
            status=resp.status,
            answer=resp.final_answer,
            citations=resp.citations,
            confidence=resp.confidence,
        )

        # Store in session chat history
        st.session_state.chat_history.insert(0, {
            "question": question,
            "resp": resp, "qa": qa, "pd": pd,
        })

        # ── Agent pipeline trace ──────────────────────────────────────
        st.markdown("### 🔁 Agent Pipeline Trace")
        a1, a2, a3, a4 = st.columns(4)

        with a1:
            cat = getattr(qa, "category", "General")
            cat_color = {
                "Attendance":"#1565c0","Examinations":"#6a1b9a",
                "Library":"#2e7d32","Scholarships":"#e65100","General":"#546e7a",
            }.get(cat,"#546e7a")
            st.markdown(f"""
            <div class="agent-card">
              <h4>🔍 Agent 1 · Query Agent</h4>
              <div style="margin-bottom:.6rem">
                <span style="background:{cat_color}22;color:{cat_color};
                  border-radius:20px;padding:3px 12px;font-size:.75rem;font-weight:700;">
                  {cat}
                </span>
              </div>
            """, unsafe_allow_html=True)
            if qa:
                st.markdown(f'<div class="agent-step"><div class="step-dot dot-blue"></div>'
                            f'<b>Intent:</b>&nbsp;{qa.intent}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="agent-step"><div class="step-dot dot-blue"></div>'
                            f'<b>Search query:</b>&nbsp;<i>{qa.normalized_query[:70]}</i></div>',
                            unsafe_allow_html=True)
                if qa.entities.attendance_percentage:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-orange"></div>'
                                f'Detected: <b>{qa.entities.attendance_percentage}% attendance</b></div>',
                                unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with a2:
            chunks_list = getattr(pd, "retrieved_chunks", []) or []
            conflicts   = getattr(pd, "conflicts", []) or []
            unresolved_conflicts = [c for c in conflicts if not getattr(c, "resolved", False)]
            resolved_conflicts = [c for c in conflicts if getattr(c, "resolved", False)]
            answerable  = getattr(pd, "is_answerable", True)
            st.markdown(f"""
            <div class="agent-card">
              <h4>📚 Agent 2 · Policy Agent</h4>
              <div class="agent-step"><div class="step-dot dot-blue"></div>
                <b>{len(chunks_list)}</b>&nbsp;chunks retrieved</div>
              <div class="agent-step">
                <div class="step-dot {'dot-green' if answerable else 'dot-red'}"></div>
                {'Answerable ✅' if answerable else 'Not answerable 🔴'}
              </div>
            """, unsafe_allow_html=True)
            if unresolved_conflicts:
                st.markdown(f'<div class="agent-step"><div class="step-dot dot-orange"></div>'
                            f'⚠️ <b>{len(unresolved_conflicts)} unresolved conflict(s)</b></div>',
                            unsafe_allow_html=True)
            elif resolved_conflicts:
                st.markdown(f'<div class="agent-step"><div class="step-dot dot-green"></div>'
                            f'🔁 <b>{len(resolved_conflicts)} superseded rule(s) resolved by date</b></div>',
                            unsafe_allow_html=True)
            for c in chunks_list[:3]:
                page = f" p.{c.page}" if c.page else ""
                st.markdown(
                    f'<div class="chunk-pill">'
                    f'<span class="chunk-title">{c.doc_name}{page}</span>'
                    f'<span class="chunk-score"> [{c.relevance_score:.2f}]</span><br>'
                    f'{c.text[:160]}…</div>',
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)

        with a3:
            pct    = int(resp.confidence * 100)
            bar_c  = "#43a047" if pct>=70 else "#f9a825" if pct>=40 else "#e53935"
            s_icon = {"answered":"✅","conflict":"⚠️","escalated":"🔴","needs_clarification":"💬"}.get(resp.status,"❓")
            st.markdown(f"""
            <div class="agent-card">
              <h4>✅ Agent 3 · Review Agent</h4>
              <span class="sbadge sb-{resp.status}">{s_icon} {resp.status.replace('_',' ').upper()}</span>
              <div class="conf-row">
                <div class="conf-bar-bg">
                  <div class="conf-bar" style="width:{pct}%;background:{bar_c}"></div>
                </div>
                <span class="conf-pct" style="color:{bar_c}">{pct}%</span>
              </div>
            """, unsafe_allow_html=True)
            if resp.reviewer_notes:
                st.markdown(f'<div class="agent-step" style="margin-top:.5rem">'
                            f'<div class="step-dot dot-blue"></div>'
                            f'<small>{resp.reviewer_notes[:160]}</small></div>',
                            unsafe_allow_html=True)
            if resp.escalation_target:
                st.markdown(f'<div class="agent-step">'
                            f'<div class="step-dot dot-orange"></div>'
                            f'📩 Escalate to: <b>{resp.escalation_target}</b></div>',
                            unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        ver = getattr(resp, "verification", None)
        with a4:
            if ver is not None:
                vstatus = ver.status.value if hasattr(ver.status, "value") else str(ver.status)
                v_icon = {
                    "VERIFIED": "✅", "PARTIALLY_VERIFIED": "🟡",
                    "UNVERIFIED": "🔴", "CONFLICTING": "⚠️",
                }.get(vstatus, "❓")
                n_claims = len(ver.claims)
                n_ok = sum(1 for c in ver.claims if c.supported)
                st.markdown(f"""
                <div class="agent-card">
                  <h4>🛡️ Agent 4 · Verification Agent</h4>
                  <span class="sbadge sb-{vstatus.lower()}">{v_icon} {vstatus.replace('_',' ')}</span>
                """, unsafe_allow_html=True)
                if n_claims:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-blue"></div>'
                                f'<b>{n_ok}/{n_claims}</b>&nbsp;claims supported</div>',
                                unsafe_allow_html=True)
                if ver.fabricated_citations:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-red"></div>'
                                f'🚫 <b>{len(ver.fabricated_citations)}</b> fabricated citation(s)</div>',
                                unsafe_allow_html=True)
                if ver.unsupported_claims:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-orange"></div>'
                                f'⚠️ <b>{len(ver.unsupported_claims)}</b> unsupported claim(s)</div>',
                                unsafe_allow_html=True)
                if ver.conflicts:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-orange"></div>'
                                f'⚠️ <b>{len(ver.conflicts)}</b> conflicting provision(s)</div>',
                                unsafe_allow_html=True)
                if ver.requires_human_review:
                    st.markdown('<div class="agent-step"><div class="step-dot dot-red"></div>'
                                '👤 Human review required</div>', unsafe_allow_html=True)
                if getattr(ver, "attempts", 1) > 1:
                    st.markdown(f'<div class="agent-step"><div class="step-dot dot-blue"></div>'
                                f'Correction round {ver.attempts - 1}</div>', unsafe_allow_html=True)
                if getattr(ver, "fallback_used", False):
                    st.markdown('<div class="agent-step"><div class="step-dot dot-red"></div>'
                                'Safe fallback shown</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="agent-card">
                  <h4>🛡️ Agent 4 · Verification Agent</h4>
                  <span class="sbadge sb-needs_clarification">NOT RUN</span>
                </div>
                """, unsafe_allow_html=True)

        # ── Final answer ──────────────────────────────────────────────
        st.markdown("---")
        ans_cls = {
            "answered":"ans-answered","conflict":"ans-conflict",
            "escalated":"ans-escalated","needs_clarification":"ans-needs_clarification",
        }.get(resp.status,"ans-answered")
        st.markdown(f'<div class="ans-card {ans_cls}">', unsafe_allow_html=True)
        st.markdown(f"**{s_icon} Answer**")
        st.markdown(resp.final_answer)
        if ver is not None:
            vstatus = ver.status.value if hasattr(ver.status, "value") else str(ver.status)
            v_icon = {
                "VERIFIED": "✅", "PARTIALLY_VERIFIED": "🟡",
                "UNVERIFIED": "🔴", "CONFLICTING": "⚠️",
            }.get(vstatus, "❓")
            st.markdown(
                f'<span class="sbadge sb-{vstatus.lower()}">'
                f'{v_icon} Evidence verification: {vstatus.replace("_", " ")}</span>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Verification warnings & human review ──────────────────────
        if ver is not None:
            if getattr(ver, "fallback_used", False):
                st.warning(
                    "🛡️ The generated answer could not be verified against the "
                    "official documents, so a safe fallback was returned instead."
                )
            if getattr(resp, "human_review_required", False) or getattr(ver, "requires_human_review", False):
                tgt = getattr(resp, "escalation_target", "") or "the concerned department"
                st.warning(
                    f"👤 **Human review required** — this query has been escalated to **{tgt}** "
                    "because the official documents do not give a single consistent answer."
                )
            if ver.unsupported_claims:
                with st.expander(f"⚠️ Unsupported claims removed ({len(ver.unsupported_claims)})"):
                    for uc in ver.unsupported_claims:
                        st.markdown(f"- ~~{uc}~~")
            if ver.fabricated_citations:
                with st.expander(f"🚫 Fabricated citations blocked ({len(ver.fabricated_citations)})"):
                    for fc in ver.fabricated_citations:
                        st.markdown(f"- {fc} — not present in the retrieved documents")
            if ver.conflicts:
                with st.expander(f"⚠️ Conflicting information ({len(ver.conflicts)})"):
                    for cf in ver.conflicts:
                        st.markdown(f"- {cf}")
            resolved_ver = getattr(ver, "resolved_conflicts", []) or []
            if resolved_ver:
                with st.expander(f"🔁 Superseded rule resolved by date ({len(resolved_ver)})"):
                    for rc in resolved_ver:
                        st.markdown(f"- {rc}")

        # ── Citations & conflicts expandable ──────────────────────────
        col_cit, col_con = st.columns(2)
        with col_cit:
            evidence_rows = []
            if ver is not None:
                for c in ver.claims:
                    if c.supported and c.evidence_doc:
                        page = f", p.{c.evidence_page}" if c.evidence_page else ""
                        label = f"{c.evidence_doc}{page}"
                        if label not in evidence_rows:
                            evidence_rows.append(label)
            if resp.citations or evidence_rows:
                with st.expander(f"📎 Citations ({len(resp.citations)})"):
                    for c in resp.citations:
                        st.markdown(f"- {c}")
                    if evidence_rows:
                        st.caption("Verified source passages:")
                        for row in evidence_rows:
                            st.markdown(f"- {row}")
        with col_con:
            if resp.conflict_resolution:
                with st.expander("🧭 Conflict Resolution"):
                    st.markdown(resp.conflict_resolution)

        # ── Feedback buttons ──────────────────────────────────────────
        st.markdown("**Was this helpful?**")
        fb1, fb2, fb3 = st.columns([1,1,8])
        with fb1:
            if st.button("👍 Yes", key="fb_yes"):
                st.toast("Thanks for your feedback!", icon="🎉")
        with fb2:
            if st.button("👎 No", key="fb_no"):
                st.toast("We'll work on improving this.", icon="🔧")

    elif ask:
        st.warning("Please type a question first.")

    # ── Previous answers in this session ──────────────────────────────
    if len(st.session_state.chat_history) > 1:
        st.markdown("---")
        st.markdown("#### 💬 Earlier in this session")
        for item in st.session_state.chat_history[1:4]:
            prev_resp = item["resp"]
            prev_icon = {"answered":"✅","conflict":"⚠️","escalated":"🔴"}.get(prev_resp.status,"❓")
            with st.expander(f"{prev_icon} {item['question'][:70]}"):
                st.markdown(prev_resp.final_answer)
                if prev_resp.citations:
                    st.caption("Sources: " + " · ".join(prev_resp.citations))

# ════════════════════════════════════════════════════════════════════
# TAB 2 – HISTORY
# ════════════════════════════════════════════════════════════════════
with tab_history:
    history = get_history(50)
    if not history:
        st.info("No queries yet. Ask something in the **Ask a Question** tab.")
    else:
        # Summary stats
        cats  = {}
        stats = {"answered":0,"conflict":0,"escalated":0}
        for h in history:
            cats[h["category"]] = cats.get(h["category"],0)+1
            if h["status"] in stats:
                stats[h["status"]] += 1

        sc1,sc2,sc3,sc4 = st.columns(4)
        sc1.metric("Total queries",   len(history))
        sc2.metric("✅ Answered",     stats["answered"])
        sc3.metric("⚠️ Conflicts",    stats["conflict"])
        sc4.metric("🔴 Escalated",    stats["escalated"])

        st.markdown("---")

        # Category filter
        all_cats = ["All"] + sorted(cats.keys())
        sel_cat  = st.selectbox("Filter by category", all_cats)

        filtered = [h for h in history if sel_cat=="All" or h["category"]==sel_cat]
        st.caption(f"Showing {len(filtered)} queries")

        for h in filtered:
            icon = {"answered":"✅","conflict":"⚠️","escalated":"🔴"}.get(h["status"],"❓")
            conf = h.get("confidence") or 0
            with st.expander(f"{icon} {h['question'][:72]}"):
                c1, c2 = st.columns([3,1])
                with c1:
                    st.markdown(f"**Category:** {h['category']}  |  **Status:** {h['status']}")
                    st.markdown(h["answer"])
                with c2:
                    st.metric("Confidence", f"{float(conf):.0%}")
                    try:
                        cits = json.loads(h["citations"]) if isinstance(h["citations"],str) else h["citations"]
                        if cits:
                            st.caption("Sources: " + ", ".join(cits))
                    except Exception:
                        pass

# ════════════════════════════════════════════════════════════════════
# TAB 3 – ABOUT
# ════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("## How it works")
    st.markdown("""
The **Campus Policy Helpdesk** uses a four-agent AI pipeline built on **LangGraph**.
Each question passes through four independent agents in sequence.
""")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
**🔍 Agent 1 — Query Agent**
- Reads the student's question
- Decides the topic (Attendance / Library / Exam / Scholarship)
- Pulls out key facts (percentages, semester, exam type)
- Writes a clean search query
""")
    with col2:
        st.markdown("""
**📚 Agent 2 — Policy Agent**
- Searches the vector database (ChromaDB) with several query variants
- Retrieves the most relevant handbook chunks
- Drafts an answer with citations
- Resolves dated supersessions; flags unresolved disagreements
""")
    with col3:
        st.markdown("""
**✅ Agent 3 — Review Agent**
- Checks every claim against sources
- Resolves conflicts (newer doc wins)
- Assigns a confidence score
- Escalates if no policy covers it
""")
    with col4:
        st.markdown("""
**🛡️ Agent 4 — Verification Agent**
- Independently verifies every claim
- Checks citations (document + page)
- Retries retrieval on evidence gaps
- Removes unsupported claims or blocks the answer
- Escalates unresolved conflicts for human review
""")

    st.markdown("---")
    st.markdown("### Tech Stack")
    tc = st.columns(4)
    for col, (name, detail) in zip(tc, [
        ("LangGraph","Four-agent orchestration"),
        ("ChromaDB","Vector search & RAG"),
        ("Groq LLM","Fast inference"),
        ("Streamlit","This UI"),
    ]):
        col.markdown(f"**{name}**  \n{detail}")

    st.markdown("---")
    st.caption(
        "Campus Policy Helpdesk · Answers sourced from official policy documents only. "
        "Always verify critical information with the relevant college office."
    )
