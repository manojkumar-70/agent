"""Unit tests for the Document & Report Analyzer (abstract, summary, Mermaid diagrams)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import doc_analyzer as da


SAMPLE_REPORT = """
1. Introduction
This project implements a Campus Policy Helpdesk using Retrieval-Augmented Generation and LangGraph orchestration.

2. Methodology
Documents are parsed from PDF, DOCX, and TXT formats into overlapping chunks and indexed inside ChromaDB.
Queries pass through Query Understanding, Policy Research, Policy Review, and Independent Verification agents.

3. Results
Evaluation on 105 benchmark questions achieved 100% Recall@3 and 54.89% Precision@3 with deterministic citation checks.

4. Conclusion
Combining hybrid retrieval with bounded verification loops prevents fabricated citations and supports offline execution.
"""


def test_offline_analysis_generates_abstract_summary_and_valid_mermaid():
    res = da.analyze_document_text("Sample_Report.txt", SAMPLE_REPORT, page_count=4, use_llm=False)
    assert res["mode"] == "offline_extractive"
    assert res["stats"]["page_count"] == 4
    assert res["stats"]["word_count"] > 50
    assert len(res["abstract"]) > 40
    assert len(res["summary_points"]) >= 3
    assert res["flowchart_mermaid"].startswith("flowchart TD")
    assert res["diagram_mermaid"].startswith("flowchart LR")
    assert "-->" in res["flowchart_mermaid"]
    assert "-->" in res["diagram_mermaid"]


def test_live_llm_json_parsing_and_markdown_export(monkeypatch):
    class FakeLLM:
        def invoke(self, messages):
            class R:
                content = (
                    '{"title":"Smart Helpdesk Report",'
                    '"abstract":"A four-agent RAG helpdesk verified over 105 questions.",'
                    '"summary_points":["Uses LangGraph","Uses ChromaDB","Achieves 100% Recall@3"],'
                    '"flowchart_mermaid":"flowchart TD\\n    A[\\"Upload\\"] --> B[\\"Index\\"]\\n    B --> C[\\"Verify\\"]",'
                    '"diagram_mermaid":"flowchart LR\\n    U[\\"User\\"] --> G[\\"Graph\\"] --> D[\\"DB\\"]"}'
                )
            return R()

    monkeypatch.setattr(da, "get_provider_status", lambda: {"provider": "ollama", "model": "llama3.2:3b"})
    monkeypatch.setattr(da, "get_llm", lambda temperature=0.2: FakeLLM())

    res = da.analyze_document_text("Smart_Report.pdf", SAMPLE_REPORT, page_count=10, use_llm=True)
    assert res["mode"] == "live_llm"
    assert res["title"] == "Smart Helpdesk Report"
    assert res["flowchart_mermaid"].startswith("flowchart TD")
    assert res["diagram_mermaid"].startswith("flowchart LR")

    md = da.format_analysis_markdown(res)
    assert "# Smart Helpdesk Report" in md
    assert "## Abstract" in md
    assert "```mermaid" in md


def test_empty_text_handled_gracefully():
    res = da.analyze_document_text("Empty.pdf", "   ", page_count=0, use_llm=False)
    assert res["mode"] == "empty"
    assert res["summary_points"] == []
    assert res["flowchart_mermaid"] == ""


def test_render_mermaid_svg_produces_valid_offline_svg():
    code = (
        'flowchart LR\n'
        '    A["India"] --> B["Trademark Law"]\n'
        '    B --> C["Industrial Design Law"]\n'
        '    C --> D["Geographical Indication Law"]\n'
        '    D --> E["End"]'
    )
    svg = da.render_mermaid_svg(code, dark=False)
    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")
    assert "India" in svg
    assert "Trademark Law" in svg
    assert "Geographical Indication" in svg
    assert "Law" in svg
    assert 'marker-end="url(#arrow)"' in svg

    # Also handle labeled edges & cycles (e.g. 4-agent LangGraph diagram)
    td = (
        'flowchart TD\n'
        '    A["Query"] -->|"ok"| B["Policy"]\n'
        '    B --> A'
    )
    svg_dark = da.render_mermaid_svg(td, dark=True)
    assert "ok" in svg_dark
    assert 'stroke-dasharray="5,4"' in svg_dark
