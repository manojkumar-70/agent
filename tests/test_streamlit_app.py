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
