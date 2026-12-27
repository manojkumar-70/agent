"""Regression tests for the Streamlit uploader and deployment config."""
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from streamlit.testing.v1 import AppTest  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
APP = str(REPO_ROOT / "streamlit_app.py")

FILE_BYTES = b"Library fine is Rs 5 per day.\n"


def _patch_side_effects(monkeypatch, tmp_path, calls):
    """Keep the AppTest run off the real vectorstore, sqlite db and documents dir."""
    import app.core.config as config
    import app.core.database as database
    import app.core.document_processor as dp

    monkeypatch.setattr(config, "DOCUMENTS_DIR", tmp_path)

    def fake_ingest(path, *args, **kwargs):
        calls.append(Path(path).name)
        return 3

    monkeypatch.setattr(dp, "ingest_document", fake_ingest)
    monkeypatch.setattr(dp, "ingest_all_documents", lambda: {})
    monkeypatch.setattr(dp, "document_count", lambda: 3)
    monkeypatch.setattr(database, "init_db", lambda: None)
    monkeypatch.setattr(database, "get_history", lambda *a, **k: [])
    monkeypatch.setattr(database, "save_query", lambda *a, **k: None)


def test_upload_indexes_once_shows_success_and_keeps_file(monkeypatch, tmp_path):
    calls = []
    _patch_side_effects(monkeypatch, tmp_path, calls)

    at = AppTest.from_file(APP, default_timeout=10)
    at.run()
    assert not at.exception

    at.sidebar.file_uploader[0].upload("policy.txt", FILE_BYTES, "text/plain")
    at.run()
    assert not at.exception

    assert calls == ["policy.txt"], f"expected one ingest, got {calls}"
    assert (tmp_path / "policy.txt").read_bytes() == FILE_BYTES
    assert any("Indexed" in s.value for s in at.success), [s.value for s in at.success]


def test_config_toml_is_valid_without_bom():
    raw = (REPO_ROOT / ".streamlit" / "config.toml").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "config.toml starts with a UTF-8 BOM"
    cfg = tomllib.loads(raw.decode("utf-8"))
    assert cfg["theme"]["primaryColor"] == "#4353d8"


def test_verification_result_is_rendered(monkeypatch, tmp_path):
    import app.agents.graph as graph
    from app.core.models import (
        CitationCheck,
        ClaimResult,
        DocumentChunk,
        PolicyDraft,
        QueryAnalysis,
        QueryEntities,
        ReviewedResponse,
        VerificationResult,
        VerificationStatus,
    )

    calls = []
    _patch_side_effects(monkeypatch, tmp_path, calls)

    qa = QueryAnalysis(
        original_query="What is the minimum attendance?",
        category="Attendance", intent="Check eligibility",
        entities=QueryEntities(), normalized_query="minimum attendance",
    )
    chunk = DocumentChunk(
        doc_id="d1", doc_name="CMRIT_Handbook_2024_25.pdf", page=48,
        text="A minimum of 75% attendance is mandatory.", relevance_score=0.8,
    )
    draft = PolicyDraft(
        query_analysis=qa, retrieved_chunks=[chunk],
        draft_answer="Good claim.", citations=["CMRIT_Handbook_2024_25.pdf"],
        is_answerable=True,
    )
    verification = VerificationResult(
        status=VerificationStatus.PARTIALLY_VERIFIED,
        confidence=0.5,
        claims=[
            ClaimResult(claim="Good claim.", supported=True,
                        evidence_doc="CMRIT_Handbook_2024_25.pdf", evidence_page=48),
            ClaimResult(claim="Bad claim.", supported=False),
        ],
        unsupported_claims=["Bad claim."],
        fabricated_citations=["Ghost_Policy.pdf"],
        citation_checks=[CitationCheck(citation="Ghost_Policy.pdf", valid=False)],
        attempts=2,
    )
    resp = ReviewedResponse(
        policy_draft=draft, final_answer="Good claim.", status="answered",
        confidence=0.5, reviewer_notes="notes",
        citations=["CMRIT_Handbook_2024_25.pdf"], verification=verification,
    )
    monkeypatch.setattr(
        graph, "run_helpdesk",
        lambda q: {
            "response": resp, "query_analysis": qa, "policy_draft": draft,
            "verification": verification, "verification_attempts": 2,
        },
    )

    at = AppTest.from_file(APP, default_timeout=15)
    at.run()
    at.text_input[0].set_value("What is the minimum attendance?")
    ask = next(b for b in at.button if b.label.strip() == "Ask →")
    ask.click()
    at.run()
    assert not at.exception

    md = " ".join(m.value for m in at.markdown)
    assert "Evidence verification: PARTIALLY VERIFIED" in md
    assert "Good claim." in md
    assert "p.48" in md  # verified source page is shown
    assert "4 · Verification Agent" in md

    labels = [e.label for e in at.expander]
    assert any("Unsupported claims" in lbl for lbl in labels), labels
    assert any("Fabricated citations" in lbl for lbl in labels), labels
