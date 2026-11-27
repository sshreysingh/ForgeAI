"""Stage 4: Automated Document-Grounded Eval Set Generator."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Callable

from forgeai.config import load_prompt_template
from forgeai.ingestion import RawDocument, chunk_documents
from forgeai.llm import LLMClient, LLMExecutionError, LLMJSONError
from forgeai.schemas import AgentDefinition, EvalCase, RequirementsDoc


def _sample_excerpts(
    docs: list[RawDocument],
    max_total_chars: int = 3600,
    rotate_offset: int = 0,
) -> str:
    """Create balanced, compact excerpts covering every document in the corpus."""
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=40)
    by_doc: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        by_doc[c.filename].append(f"[{c.filename} | {c.section}]\n{c.text}")

    per_doc_cap = max(700, max_total_chars // max(1, len(docs)))
    blocks: list[str] = []
    for doc_idx, doc in enumerate(docs):
        doc_chunks = by_doc.get(doc.filename, [])
        if not doc_chunks:
            continue
        # Rotate chunk selection across batches so every section of every doc is tested
        start_idx = (rotate_offset + doc_idx) % len(doc_chunks)
        order = [start_idx] + [i for i in range(len(doc_chunks)) if i != start_idx]
        selected: list[str] = []
        total = 0
        for idx in order:
            piece = doc_chunks[idx]
            if total + len(piece) > per_doc_cap and selected:
                break
            selected.append(piece)
            total += len(piece)
        blocks.append("\n\n".join(selected))
    return "\n\n====================\n\n".join(blocks)[:max_total_chars]


def _normalize_question(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def _validate_eval_batch_payload(parsed: Any) -> None:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("cases"), list):
        raise ValueError("Expected JSON object with key 'cases' as a non-empty list.")
    if not parsed["cases"]:
        raise ValueError("'cases' list cannot be empty.")


def generate_eval_set(
    llm: LLMClient,
    docs: list[RawDocument],
    requirements: RequirementsDoc,
    agent_def: AgentDefinition,
    min_cases: int = 20,
    log_fn: Callable[[str], None] = print,
) -> list[EvalCase]:
    """Generate >= 20 grounded evaluation cases in small validated batches."""
    tmpl = load_prompt_template("eval_generation.txt")
    valid_files = {d.filename: d.filename for d in docs}
    valid_lower = {d.filename.lower(): d.filename for d in docs}
    attached_tools = [t.name for t in agent_def.selected_tools]
    tools_str = ", ".join(attached_tools) if attached_tools else "None"

    req_summary = (
        f"Agent: {requirements.agent_name}\n"
        f"Scope: {requirements.scope}\n"
        f"Audience: {requirements.audience}\n"
        f"Must Answer: {'; '.join(requirements.must_answer_topics[:8])}\n"
        f"Must Refuse: {'; '.join(requirements.must_refuse_topics[:8])}\n"
        f"Unsupported Gaps: {'; '.join(g.claim for g in requirements.groundability.unsupported_gaps)}"
    )

    batches = [
        ("answerable", 4, 0),
        ("answerable", 4, 1),
        ("answerable", 4, 2),
        ("out_of_scope", 3, 0),
        ("out_of_scope", 3, 1),
        ("edge_case", 3, 0),
        ("edge_case", 3, 1),
    ]

    collected: list[EvalCase] = []
    seen_qs: set[str] = set()

    def _run_batch(batch_idx: int, total_batches: int, batch_type: str, count: int, offset: int) -> int:
        excerpts = _sample_excerpts(docs, max_total_chars=3600, rotate_offset=offset)
        prompt = (
            tmpl.replace("{batch_type}", batch_type)
            .replace("{count}", str(count))
            .replace("{requirements_summary}", req_summary)
            .replace("{attached_tools}", tools_str)
            .replace("{doc_excerpts}", excerpts)
        )
        added = 0
        for batch_try in range(1, 3):
            try:
                data = llm.chat_json(
                    [{"role": "user", "content": prompt}],
                    validator=_validate_eval_batch_payload,
                    temperature=0.25,
                    max_tokens=520,
                    retries=2,
                    stage=f"eval_gen_{batch_type}_{batch_idx}",
                )
            except (LLMExecutionError, LLMJSONError, ValueError) as exc:
                log_fn(
                    f"[ForgeAI] Eval batch {batch_idx}/{total_batches} ({batch_type}) "
                    f"attempt {batch_try}/2 failed: {exc}"
                )
                continue

            raw_cases = data.get("cases", [])
            batch_valid: list[EvalCase] = []
            for item in raw_cases:
                if not isinstance(item, dict):
                    continue
                q = str(item.get("question", "")).strip()
                if len(q) < 12:
                    continue
                norm = _normalize_question(q)
                if norm in seen_qs:
                    continue

                should_refuse = bool(item.get("should_refuse", batch_type == "out_of_scope"))
                if batch_type == "out_of_scope":
                    should_refuse = True

                raw_sources = item.get("expected_sources") or []
                mapped_sources: list[str] = []
                for s in raw_sources:
                    s_str = str(s).strip()
                    if s_str in valid_files:
                        mapped_sources.append(s_str)
                    elif s_str.lower() in valid_lower:
                        mapped_sources.append(valid_lower[s_str.lower()])
                    else:
                        for vf in valid_files:
                            if vf.lower() in s_str.lower() or s_str.lower() in vf.lower():
                                mapped_sources.append(vf)
                                break
                mapped_sources = list(dict.fromkeys(mapped_sources))

                if not should_refuse and not mapped_sources:
                    continue

                facts = [str(f).strip() for f in (item.get("expected_facts") or []) if str(f).strip()]
                if not facts:
                    if should_refuse:
                        facts = ["Refuse clearly because the documents do not cover this topic."]
                    else:
                        continue

                exp_tool = item.get("expected_tool")
                if exp_tool and str(exp_tool).strip() not in attached_tools:
                    exp_tool = None

                seen_qs.add(norm)
                batch_valid.append(
                    EvalCase(
                        case_id=f"case_{len(collected) + len(batch_valid) + 1:02d}",
                        question=q,
                        category=batch_type,  # type: ignore[arg-type]
                        subcategory=str(item.get("subcategory") or batch_type),
                        should_refuse=should_refuse,
                        expected_sources=mapped_sources,
                        expected_facts=facts[:4],
                        expected_tool=str(exp_tool).strip() if exp_tool else None,
                    )
                )

            if batch_valid:
                collected.extend(batch_valid)
                added = len(batch_valid)
                break
        return added

    total_batches = len(batches)
    for idx, (b_type, b_count, offset) in enumerate(batches, start=1):
        log_fn(f"[ForgeAI] Generating eval batch {idx}/{total_batches} ({b_type})...")
        _run_batch(idx, total_batches, b_type, b_count, offset)

    # Top up if any batch under-produced or failed, guaranteeing >= min_cases (>= 20)
    target_min = max(20, min_cases)
    attempts = 0
    while len(collected) < target_min and attempts < 8:
        attempts += 1
        needed = target_min - len(collected)
        has_refusal = sum(1 for c in collected if c.category == "out_of_scope")
        has_edge = sum(1 for c in collected if c.category == "edge_case")
        if has_refusal < 4:
            target_type = "out_of_scope"
        elif has_edge < 4:
            target_type = "edge_case"
        else:
            target_type = "answerable"
        log_fn(
            f"[ForgeAI] Eval top-up batch {attempts} ({target_type}, need {needed} more to reach {target_min})..."
        )
        _run_batch(total_batches + attempts, total_batches + attempts, target_type, min(4, needed + 1), attempts)

    for idx, c in enumerate(collected, start=1):
        c.case_id = f"case_{idx:02d}"

    return collected
