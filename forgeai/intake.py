"""Stage 1 & 2: Intake Interviewer and Groundability Guard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from forgeai.config import load_prompt_template
from forgeai.ingestion import RawDocument
from forgeai.llm import LLMClient
from forgeai.schemas import (
    ClarifyingQA,
    DocumentInventory,
    GroundabilityReport,
    RequirementsDoc,
    UnsupportedGap,
)
from forgeai.tools import TOOL_SPECS, format_tool_catalog

GENERIC_BRIEF_WORDS = {
    "need", "assistant", "answers", "answer", "policy", "policies", "questions", "question",
    "staff", "shore", "vessel", "official", "handbook", "handbooks", "documents", "document",
    "pdfs", "files", "strictly", "based", "including", "using", "about", "their", "them",
    "that", "which", "when", "where", "from", "with", "into", "your", "must", "should",
    "provide", "provides", "help", "helps", "user", "users", "looks", "look", "combines",
    "checks", "check", "assessing", "terms", "limits", "eligibility", "work", "live",
    "today", "dates", "date", "numbers", "quantities", "orders", "order",
    "annual", "monthly", "weekly", "daily", "tier", "tiers", "level", "levels",
}

TOOL_KEYWORD_MAP = {
    "csv_lookup": {"csv", "catalogue", "catalog", "lookup", "table", "spreadsheet"},
    "calculator": {"calculate", "calculates", "calculated", "calculation", "total", "cost", "costs", "price", "prices", "landed"},
    "current_date": {"today", "current", "estimated", "delivery", "eta", "deadline", "expiry"},
    "open_meteo": {"weather", "forecast", "wind", "port", "rain", "precipitation", "temperature"},
}


def generate_clarifying_questions(
    llm: LLMClient,
    brief: str,
    inventory: DocumentInventory,
    max_questions: int = 5,
) -> list[str]:
    """Generate at most 5 clarifying questions from the brief and document inventory."""
    cap = max(1, min(max_questions, 5))
    tmpl = load_prompt_template("intake_questions.txt")
    prompt = (
        tmpl.replace("{max_questions}", str(cap))
        .replace("{brief}", brief.strip())
        .replace("{doc_inventory}", inventory.to_prompt_text())
        .replace("{tool_catalog}", format_tool_catalog())
    )
    data = llm.chat_json(
        [{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=320,
    )
    raw_qs = data.get("questions", []) if isinstance(data, dict) else []
    questions = [str(q).strip() for q in raw_qs if str(q).strip()]
    return questions[:cap]


def conduct_intake_dialogue(
    questions: list[str],
    *,
    unattended: bool = False,
    provided_answers: list[str] | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> list[ClarifyingQA]:
    """Collect requester answers via CLI or conservative unattended defaults."""
    qa_list: list[ClarifyingQA] = []
    ask = input_fn or input
    for idx, q in enumerate(questions[:5]):
        if provided_answers and idx < len(provided_answers):
            ans = provided_answers[idx].strip()
        elif unattended:
            ans = (
                "Unattended mode: strictly follow what is explicitly supported in the provided "
                "documents, keep tone concise and professional, and refuse unsupported requests."
            )
        else:
            ans = ask(f"\n[Intake Q{idx + 1}] {q}\n> ").strip()
            if not ans:
                ans = "Use strict document-grounded defaults and refuse if unsupported."
        qa_list.append(ClarifyingQA(question=q, answer=ans))
    return qa_list


def _scan_brief_gaps_against_corpus(
    brief: str,
    inventory: DocumentInventory,
    docs: list[RawDocument] | None,
) -> list[UnsupportedGap]:
    """Deterministic audit catching brief sub-topics omitted by a small model's groundability check."""
    if not docs:
        return []

    full_corpus = "\n".join(d.full_text.lower() for d in docs)
    # Build set of tool keywords eligible for this corpus
    has_csv = any(d.file_type == "csv" for d in inventory.documents)
    active_tool_words: set[str] = set(TOOL_KEYWORD_MAP["calculator"] | TOOL_KEYWORD_MAP["current_date"] | TOOL_KEYWORD_MAP["open_meteo"])
    if has_csv:
        active_tool_words |= TOOL_KEYWORD_MAP["csv_lookup"]

    # Split brief into candidate topic clauses (prefer explicit list introducers first)
    m_list = re.search(r"\b(?:including|covering|such as)\b(.*)$", brief, flags=re.IGNORECASE)
    cleaned_brief = m_list.group(1) if m_list else brief
    clauses = re.split(r"[,;—–]|\band\b|\bplus\b", cleaned_brief)
    detected_gaps: list[UnsupportedGap] = []

    for clause in clauses:
        clause_s = clause.strip(" .:-")
        if len(clause_s) < 8:
            continue
        # Skip trailing framing phrases like "strictly based on our official HR handbook PDFs"
        if re.search(r"\b(?:strictly based on|from our|based on our|provided documents)\b", clause_s.lower()):
            continue
        tokens = [
            t for t in re.findall(r"[a-z]{4,}", clause_s.lower())
            if t not in GENERIC_BRIEF_WORDS
        ]
        if len(tokens) < 2:
            continue
        # Require at least half of distinctive tokens in the clause to appear in corpus or tool words
        hits = sum(
            1
            for t in tokens
            if (t in full_corpus or t.rstrip("s") in full_corpus or t in active_tool_words)
        )
        if hits == 0 or (hits / len(tokens)) < 0.4:
            detected_gaps.append(
                UnsupportedGap(
                    claim=clause_s,
                    reason=(
                        f"Deterministic corpus scan found insufficient matches ({hits}/{len(tokens)}) for brief terms "
                        f"({', '.join(tokens)}) across all {len(docs)} document(s)."
                    ),
                )
            )
    return detected_gaps


def _apply_deterministic_groundability_guard(
    req: RequirementsDoc,
    inventory: DocumentInventory,
    docs: list[RawDocument] | None = None,
) -> RequirementsDoc:
    """Verify groundability claims against actual files/tools and enforce must-refuse rules."""
    valid_filenames = {d.filename.lower(): d.filename for d in inventory.documents}
    valid_tools = set(TOOL_SPECS.keys())

    verified_supported = []
    demoted_gaps = list(req.groundability.unsupported_gaps)

    for item in req.groundability.supported_claims:
        src = item.evidence_source.strip().lower()
        matched_file = any(fn in src or src in fn for fn in valid_filenames)
        matched_tool = any(t in src for t in valid_tools)
        if matched_file or matched_tool:
            verified_supported.append(item)
        else:
            demoted_gaps.append(
                UnsupportedGap(
                    claim=item.claim,
                    reason=(
                        f"Groundability guard could not verify cited source {item.evidence_source!r} "
                        "in the document inventory or tool registry."
                    ),
                )
            )

    # Run deterministic brief-clause scan against full document text
    demoted_gaps.extend(_scan_brief_gaps_against_corpus(req.brief, inventory, docs))

    # Deduplicate gaps and push every gap into must_refuse_topics
    seen_gaps: set[str] = set()
    final_gaps = []
    for gap in demoted_gaps:
        key = gap.claim.strip().lower()
        if key and key not in seen_gaps:
            seen_gaps.add(key)
            final_gaps.append(gap)

    must_refuse = list(req.must_refuse_topics)
    existing_refuse = {t.strip().lower() for t in must_refuse}
    for gap in final_gaps:
        refusal_entry = f"Unsupported request ({gap.claim}): {gap.reason}"
        if gap.claim.strip().lower() not in existing_refuse and refusal_entry.lower() not in existing_refuse:
            must_refuse.append(refusal_entry)
            existing_refuse.add(gap.claim.strip().lower())

    if not verified_supported and final_gaps:
        severity = "ungroundable"
    elif final_gaps:
        severity = "partial_gap"
    else:
        severity = req.groundability.severity
        if severity == "ungroundable" and verified_supported:
            severity = "partial_gap"

    guard_notes = req.groundability.guard_notes.strip()
    if final_gaps and "must_refuse" not in guard_notes.lower():
        guard_notes = (
            f"{guard_notes} Flagged {len(final_gaps)} unsupported gap(s) and added them to must_refuse_topics."
        ).strip()

    req.must_refuse_topics = must_refuse
    req.groundability = GroundabilityReport(
        severity=severity,
        supported_claims=verified_supported,
        unsupported_gaps=final_gaps,
        guard_notes=guard_notes or "All requested topics verified against provided documents.",
    )
    return req


def _validate_requirements_dict(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"Requirements output must be a JSON object, got {type(payload).__name__}.")


def synthesize_requirements(
    llm: LLMClient,
    brief: str,
    inventory: DocumentInventory,
    qa_list: list[ClarifyingQA],
    docs: list[RawDocument] | None = None,
) -> RequirementsDoc:
    """Produce structured requirements and run the groundability guard."""
    tmpl = load_prompt_template("requirements_synthesis.txt")
    qa_text = "\n".join(f"Q: {qa.question}\nA: {qa.answer}" for qa in qa_list) or "None"
    prompt = (
        tmpl.replace("{brief}", brief.strip())
        .replace("{qa_transcript}", qa_text)
        .replace("{doc_inventory}", inventory.to_prompt_text())
        .replace("{tool_catalog}", format_tool_catalog())
    )
    raw = llm.chat_json(
        [{"role": "user", "content": prompt}],
        validator=_validate_requirements_dict,
        temperature=0.1,
        max_tokens=1000,
    )
    if not isinstance(raw, dict):
        raise ValueError("Requirements output was not a JSON object.")

    raw["brief"] = brief.strip()
    raw["clarifying_qa"] = [qa.model_dump() for qa in qa_list]
    req = RequirementsDoc.model_validate(raw)
    return _apply_deterministic_groundability_guard(req, inventory, docs=docs)


def run_human_checkpoint(
    req: RequirementsDoc,
    checkpoint_path: str | Path,
    input_fn: Callable[[str], str] | None = None,
) -> RequirementsDoc:
    """Optional stretch goal: save requirements for human review/edit before agent generation."""
    path = Path(checkpoint_path)
    path.write_text(req.model_dump_json(indent=2), encoding="utf-8")
    ask = input_fn or input
    resp = ask(
        f"\n[Human Checkpoint] Requirements written to {path}.\n"
        "Press Enter to approve, edit the JSON file first then type 'reload', or type 'abort' to stop: "
    ).strip().lower()
    if resp == "abort":
        raise RuntimeError("Build aborted by requester at human checkpoint.")
    if resp == "reload":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return RequirementsDoc.model_validate(loaded)
    return req
