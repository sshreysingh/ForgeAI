"""Tests for document ingestion, PDF/CSV parsing, chunking, and hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from forgeai.ingestion import build_inventory, chunk_documents, load_documents
from forgeai.retrieval import HybridRetriever
from forgeai.schemas import RetrievalConfig


def _make_sample_pdf(path: Path, lines: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()


def test_pdf_and_csv_ingestion_and_retrieval(tmp_path: Path) -> None:
    _make_sample_pdf(
        tmp_path / "leave_policy.pdf",
        [
            "SHORE STAFF LEAVE POLICY",
            "Section 1. Annual Leave",
            "Shore staff receive 24 days of paid annual leave per calendar year.",
            "Unused annual leave up to 5 days may carry forward until March 31.",
        ],
    )
    (tmp_path / "spares.csv").write_text(
        "part_id,name,unit_price_usd,stock\n"
        "SP-101,Fuel Injector Valve,420.00,12\n"
        "SP-202,Bilge Pump Seal Kit,85.50,30\n",
        encoding="utf-8",
    )

    docs = load_documents(tmp_path)
    assert len(docs) == 2
    inv = build_inventory(tmp_path, docs=docs)
    assert inv.total_files == 2

    chunks = chunk_documents(docs, chunk_size=220, chunk_overlap=40)
    assert any(c.filename == "leave_policy.pdf" for c in chunks)
    csv_chunks = [c for c in chunks if c.filename == "spares.csv"]
    assert csv_chunks
    assert any("SP-101" in c.text for c in csv_chunks)
    assert any("SP-202" in c.text for c in csv_chunks)

    retriever = HybridRetriever(docs, RetrievalConfig(top_k=3, min_score=0.01, enable_query_expansion=True))
    res = retriever.retrieve("How many PTO vacation days can carry forward?")
    assert res
    assert res[0].chunk.filename == "leave_policy.pdf"
    assert "24 days" in res[0].chunk.text
