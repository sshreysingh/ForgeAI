"""Tests for the Groundability Guard during intake/requirements."""

from __future__ import annotations

from pathlib import Path

from forgeai.ingestion import build_inventory, load_documents
from forgeai.intake import _apply_deterministic_groundability_guard
from forgeai.schemas import (
    DocumentInventory,
    DocumentSummary,
    GroundabilityReport,
    GroundedClaim,
    RequirementsDoc,
    UnsupportedGap,
)


def test_groundability_guard_flags_unverified_sources_and_pushes_to_must_refuse() -> None:
    inv = DocumentInventory(
        docs_dir="/tmp/docs",
        total_files=1,
        documents=[
            DocumentSummary(filename="leave_policy.pdf", file_type="pdf", char_count=900, page_or_row_count=2, preview="Leave rules")
        ],
    )
    req = RequirementsDoc(
        brief="Answer HR leave questions and live salary band bonuses.",
        agent_name="HR Assistant",
        scope="Leave policy",
        audience="Shore staff",
        tone="Helpful",
        must_answer_topics=["Annual leave"],
        must_refuse_topics=[],
        groundability=GroundabilityReport(
            severity="clear",
            supported_claims=[
                GroundedClaim(claim="Annual leave policy", evidence_source="leave_policy.pdf"),
                GroundedClaim(claim="Salary bands", evidence_source="compensation_secret.pdf"),  # does not exist!
            ],
            unsupported_gaps=[
                UnsupportedGap(claim="Live bonus payout", reason="No payroll system connected."),
            ],
        ),
    )

    guarded = _apply_deterministic_groundability_guard(req, inv)
    assert guarded.groundability.severity == "partial_gap"
    assert len(guarded.groundability.supported_claims) == 1
    assert len(guarded.groundability.unsupported_gaps) == 2
    refusal_blob = " ".join(guarded.must_refuse_topics).lower()
    assert "salary bands" in refusal_blob
    assert "live bonus payout" in refusal_blob


def test_groundability_guard_marks_completely_unsupported_brief_ungroundable() -> None:
    inv = DocumentInventory(
        docs_dir="/tmp/docs",
        total_files=1,
        documents=[
            DocumentSummary(filename="menu.txt", file_type="txt", char_count=300, page_or_row_count=10, preview="Cafeteria menu")
        ],
    )
    req = RequirementsDoc(
        brief="Diagnose main engine cylinder pressure faults.",
        agent_name="Engine Bot",
        scope="Engine diagnostics",
        audience="Engineers",
        tone="Technical",
        groundability=GroundabilityReport(
            severity="ungroundable",
            supported_claims=[],
            unsupported_gaps=[UnsupportedGap(claim="Engine diagnostics", reason="Only cafeteria menu provided.")],
        ),
    )
    guarded = _apply_deterministic_groundability_guard(req, inv)
    assert guarded.groundability.severity == "ungroundable"


def test_brief_corpus_scan_catches_omitted_bonus_tiers_in_demo1() -> None:
    demo1_docs_dir = Path(__file__).resolve().parent.parent / "demos" / "demo1_hr_policy" / "docs"
    if not demo1_docs_dir.exists():
        return
    docs = load_documents(demo1_docs_dir)
    inv = build_inventory(demo1_docs_dir, docs=docs)
    req = RequirementsDoc(
        brief=(
            "I need an assistant that answers HR policy questions for our shore staff — "
            "including leave entitlements, hybrid and remote work eligibility, business travel "
            "expense limits, and annual performance bonus tiers — strictly based on our official HR handbook PDFs."
        ),
        agent_name="HR Policy Assistant",
        scope="Leave, hybrid work, travel",
        audience="Shore staff",
        tone="Professional",
        groundability=GroundabilityReport(
            severity="clear",
            supported_claims=[
                GroundedClaim(claim="Leave & travel", evidence_source="shore_leave_policy.pdf"),
            ],
            unsupported_gaps=[],
        ),
    )
    guarded = _apply_deterministic_groundability_guard(req, inv, docs=docs)
    assert guarded.groundability.severity == "partial_gap"
    assert any("bonus" in g.claim.lower() for g in guarded.groundability.unsupported_gaps)
    assert any("bonus" in t.lower() for t in guarded.must_refuse_topics)

