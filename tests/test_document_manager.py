"""Unit tests for the Document Management System (DMS)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from app.core import document_manager as dm


def _setup_isolated_dms(monkeypatch, tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "dms_test.db"

    monkeypatch.setattr(dm, "DOCUMENTS_DIR", docs_dir)
    monkeypatch.setattr(dm, "DB_PATH", db_path)
    monkeypatch.setattr(dm, "ADMIN_PASSCODE", "secret-admin-123")
    deleted_ids = []
    monkeypatch.setattr(dm, "delete_embeddings_for_doc", lambda doc_id: deleted_ids.append(doc_id))
    monkeypatch.setattr(dm, "ingest_document", lambda path, **kw: 4)
    dm.init_dms_db()
    return docs_dir, deleted_ids


def test_path_traversal_is_sanitized_and_bad_ext_rejected(tmp_path):
    safe = dm.sanitize_upload_path("../../evil.txt", base_dir=tmp_path)
    assert safe.parent == tmp_path.resolve()
    assert safe.name == "evil.txt"

    with pytest.raises(ValueError):
        dm.sanitize_upload_path("malware.py", base_dir=tmp_path)


def test_admin_gating_for_official_policy(monkeypatch, tmp_path):
    _setup_isolated_dms(monkeypatch, tmp_path)
    assert dm.verify_admin_passcode("wrong") is False
    assert dm.verify_admin_passcode("secret-admin-123") is True

    denied = dm.register_and_index_upload(
        "rule.txt", b"Attendance 75%", doc_scope="official_policy", is_admin=False
    )
    assert denied["ok"] is False
    assert denied["status"] == "unauthorized"

    allowed = dm.register_and_index_upload(
        "rule.txt", b"Attendance 75%", doc_scope="official_policy", is_admin=True, actor="admin"
    )
    assert allowed["ok"] is True
    assert allowed["chunk_count"] == 4


def test_duplicate_detection_and_replace_version_history(monkeypatch, tmp_path):
    _, deleted_ids = _setup_isolated_dms(monkeypatch, tmp_path)

    first = dm.register_and_index_upload("policy_v1.txt", b"Library fine is Rs 5 per day.")
    assert first["ok"] is True

    dup = dm.register_and_index_upload("copy.txt", b"Library fine is Rs 5 per day.")
    assert dup["ok"] is False
    assert dup["status"] == "duplicate"

    second = dm.register_and_index_upload(
        "policy_v2.txt",
        b"Library fine is Rs 10 per day.",
        supersedes_doc_id=first["doc_id"],
        is_admin=True,
        doc_scope="official_policy",
    )
    assert second["ok"] is True
    assert first["doc_id"] in deleted_ids
    active_ids = dm.get_active_doc_ids()
    assert second["doc_id"] in active_ids
    assert first["doc_id"] not in active_ids

    hist = dm.get_version_history()
    assert any(h["action"] == "superseded" for h in hist)


def test_delete_removes_file_and_embeddings(monkeypatch, tmp_path):
    docs_dir, deleted_ids = _setup_isolated_dms(monkeypatch, tmp_path)
    up = dm.register_and_index_upload("temp.txt", b"Temporary policy note.")
    assert (docs_dir / "temp.txt").exists()

    res = dm.delete_document(up["doc_id"])
    assert res["ok"] is True
    assert up["doc_id"] in deleted_ids
    assert not (docs_dir / "temp.txt").exists()
    assert up["doc_id"] not in dm.get_active_doc_ids()


def test_reindex_recovers_failed_document(monkeypatch, tmp_path):
    _setup_isolated_dms(monkeypatch, tmp_path)

    def fail_ingest(*a, **kw):
        raise RuntimeError("transient embedding failure")

    monkeypatch.setattr(dm, "ingest_document", fail_ingest)
    up = dm.register_and_index_upload("flaky.txt", b"Flaky content.")
    assert up["ok"] is False
    assert up["status"] == "failed"

    monkeypatch.setattr(dm, "ingest_document", lambda *a, **kw: 7)
    re = dm.reindex_document(up["doc_id"])
    assert re["ok"] is True
    assert re["chunk_count"] == 7
    assert dm.get_dms_stats()["failed"] == 0


def test_precedence_respects_authority_scope_and_supersession():
    # Newer low-authority notice must NOT override older higher-authority university regulation
    univ_reg = {
        "doc_id": "u1",
        "filename": "University_Reg_2024.pdf",
        "doc_scope": "official_policy",
        "issuing_authority": "University",
        "effective_date": "2024-06-01",
    }
    dept_notice = {
        "doc_id": "d1",
        "filename": "Dept_Notice_2026.txt",
        "doc_scope": "official_policy",
        "issuing_authority": "Department",
        "effective_date": "2026-01-01",
    }
    res = dm.resolve_policy_precedence(univ_reg, dept_notice)
    assert res["winner"]["doc_id"] == "u1"
    assert "authority" in res["reason"].lower()

    # Student report must NEVER beat official policy
    report = {
        "doc_id": "r1",
        "filename": "Student_Report_2026.docx",
        "doc_scope": "student_report",
        "issuing_authority": "University",
        "effective_date": "2026-09-01",
    }
    res2 = dm.resolve_policy_precedence(univ_reg, report)
    assert res2["winner"]["doc_id"] == "u1"
    assert "scope" in res2["reason"].lower()

    # Explicit supersession wins even if older date
    explicit = {
        "doc_id": "e1",
        "filename": "Override_Order.pdf",
        "doc_scope": "official_policy",
        "issuing_authority": "Department",
        "effective_date": "2023-01-01",
        "supersedes_doc_id": "u1",
    }
    res3 = dm.resolve_policy_precedence(univ_reg, explicit)
    assert res3["winner"]["doc_id"] == "e1"
    assert "supersedes" in res3["reason"].lower()
