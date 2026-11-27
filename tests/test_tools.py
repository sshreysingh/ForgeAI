"""Tests for tool execution and selective tool attachment guards."""

from __future__ import annotations

from pathlib import Path

from forgeai.schemas import DocumentInventory, DocumentSummary, RequirementsDoc, SelectedTool
from forgeai.tools import run_calculator, run_csv_lookup, run_current_date, validate_tool_selection


def test_calculator_safe_and_accurate() -> None:
    assert run_calculator("(145.50 * 4) + 85")["result"] == 667
    assert "error" in run_calculator("__import__('os').system('ls')")
    assert "error" in run_calculator("2 ** 999")


def test_csv_lookup_and_current_date(tmp_path: Path) -> None:
    (tmp_path / "catalogue.csv").write_text(
        "part_id,description,unit_price\n"
        "SP-104,Turbocharger Gasket,110\n"
        "SP-205,Cooling Water Valve,290\n",
        encoding="utf-8",
    )
    res = run_csv_lookup(tmp_path, query="SP-104")
    assert res["match_count"] == 1
    assert res["matches"][0]["description"] == "Turbocharger Gasket"

    res_eq = run_csv_lookup(tmp_path, query="part_id=SP-205")
    assert res_eq["match_count"] == 1

    dt = run_current_date(add_days=10)
    assert "today" in dt and "projected_date" in dt


def test_selective_tool_guard_rejects_unneeded_tools() -> None:
    hr_req = RequirementsDoc(
        brief="I need an assistant that answers HR policy questions for shore staff.",
        agent_name="Shore HR Assistant",
        scope="Answer shore staff leave, remote work, and travel policy questions.",
        audience="Shore staff",
        tone="Professional",
        must_answer_topics=["annual leave", "sick leave", "travel expenses"],
        must_refuse_topics=["weather forecasts"],
        requested_capabilities=["HR policy Q&A"],
    )
    hr_inv = DocumentInventory(
        docs_dir="/tmp/hr",
        total_files=2,
        documents=[
            DocumentSummary(filename="leave.pdf", file_type="pdf", char_count=1000, page_or_row_count=2, preview="leave"),
            DocumentSummary(filename="travel.pdf", file_type="pdf", char_count=1000, page_or_row_count=2, preview="travel"),
        ],
    )
    proposed = [
        SelectedTool(name="open_meteo", justification_quote="maybe useful for travel"),
        SelectedTool(name="csv_lookup", justification_quote="search files"),
        SelectedTool(name="calculator", justification_quote="compute anything"),
    ]
    accepted, rejected = validate_tool_selection(proposed, hr_req, hr_inv)
    assert accepted == []
    assert "open_meteo" in rejected
    assert "csv_lookup" in rejected
    assert "calculator" in rejected


def test_selective_tool_guard_accepts_needed_procurement_tools() -> None:
    proc_req = RequirementsDoc(
        brief="Need a ship-spares procurement assistant to look up parts in the catalogue CSV, calculate total landed cost, and check delivery date from today.",
        agent_name="Spares Procurement Assistant",
        scope="Catalogue lookup, supplier terms, total cost calculation, and delivery ETA.",
        audience="Procurement officers",
        tone="Concise",
        must_answer_topics=["part lookup", "total cost calculation", "delivery lead time from today"],
        requested_capabilities=["CSV lookup", "cost calculator", "delivery date ETA"],
    )
    proc_inv = DocumentInventory(
        docs_dir="/tmp/proc",
        total_files=2,
        documents=[
            DocumentSummary(filename="spares.csv", file_type="csv", char_count=1000, page_or_row_count=20, preview="parts"),
            DocumentSummary(filename="supplier.pdf", file_type="pdf", char_count=1200, page_or_row_count=3, preview="lead time"),
        ],
    )
    proposed = [
        SelectedTool(name="csv_lookup", justification_quote="look up parts in the catalogue CSV"),
        SelectedTool(name="calculator", justification_quote="calculate total landed cost"),
        SelectedTool(name="current_date", justification_quote="check delivery date from today"),
        SelectedTool(name="open_meteo", justification_quote="shipping weather"),
    ]
    accepted, rejected = validate_tool_selection(proposed, proc_req, proc_inv)
    names = {t.name for t in accepted}
    assert names == {"csv_lookup", "calculator", "current_date"}
    assert "open_meteo" in rejected
