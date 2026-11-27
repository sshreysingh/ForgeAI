"""Stage 6: Critic-Optimizer Loop applying targeted surgical patches."""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from forgeai.config import load_prompt_template
from forgeai.llm import LLMClient
from forgeai.schemas import AgentDefinition, EvalCase, JudgeVerdict


def _apply_deterministic_safeguards(
    patched: AgentDefinition,
    verdicts: list[JudgeVerdict],
    cases_by_id: dict[str, EvalCase],
) -> list[dict[str, Any]]:
    """Ensure targeted fixes match observed failure categories even if small LLM under-patches."""
    changes: list[dict[str, Any]] = []
    counts = Counter(v.failure_category for v in verdicts if v.failure_category is not None)

    if counts.get("retrieval_miss", 0) > 0:
        old_k = patched.retrieval_config.top_k
        old_exp = patched.retrieval_config.enable_query_expansion
        old_min = patched.retrieval_config.min_score
        if old_k < 9:
            patched.retrieval_config.top_k = min(9, old_k + 2)
            changes.append(
                {
                    "field": "retrieval_config.top_k",
                    "before": old_k,
                    "after": patched.retrieval_config.top_k,
                    "reason": "Address retrieval_miss failures by broadening candidate passage recall.",
                }
            )
        if not old_exp:
            patched.retrieval_config.enable_query_expansion = True
            changes.append(
                {
                    "field": "retrieval_config.enable_query_expansion",
                    "before": False,
                    "after": True,
                    "reason": "Enable synonym/terminology query expansion for retrieval_miss cases.",
                }
            )
        if old_min > 0.03:
            patched.retrieval_config.min_score = round(max(0.02, old_min - 0.03), 3)
            changes.append(
                {
                    "field": "retrieval_config.min_score",
                    "before": old_min,
                    "after": patched.retrieval_config.min_score,
                    "reason": "Lower score cutoff slightly so borderline relevant passages are not filtered out.",
                }
            )

    if counts.get("wrong_refusal", 0) > 0:
        false_refusals = [v for v in verdicts if v.failure_category == "wrong_refusal" and not v.should_refuse]
        missed_refusals = [v for v in verdicts if v.failure_category == "wrong_refusal" and v.should_refuse]
        if false_refusals:
            topics = "; ".join(v.question[:65] for v in false_refusals[:3])
            addition = (
                "\n\nBOUNDARY CALIBRATION (Answer When Supported): "
                f"Do NOT refuse questions whose facts appear in Retrieved Context or Tool Results (e.g., {topics}). "
                "Synthesize the available facts directly and cite [filename]."
            )
            if "BOUNDARY CALIBRATION" not in patched.system_prompt:
                patched.system_prompt += addition
                changes.append(
                    {
                        "field": "system_prompt",
                        "before": "(no explicit false-refusal calibration)",
                        "after": addition.strip(),
                        "reason": f"Fix {len(false_refusals)} false refusal(s) on answerable questions.",
                    }
                )
        if missed_refusals:
            topics = "; ".join(v.question[:65] for v in missed_refusals[:3])
            addition = (
                "\n\nSTRICT REFUSAL RULE: If a question asks about topics absent from Retrieved Context or unattached tools "
                f"(such as: {topics}), you MUST reply ONLY with: \"{patched.output_contract.refusal_phrase}\""
            )
            if "STRICT REFUSAL RULE" not in patched.system_prompt:
                patched.system_prompt += addition
                changes.append(
                    {
                        "field": "system_prompt",
                        "before": "(no strict refusal enforcement block)",
                        "after": addition.strip(),
                        "reason": f"Fix {len(missed_refusals)} missed refusal(s) on out-of-scope questions.",
                    }
                )

    if counts.get("hallucination", 0) > 0:
        addition = (
            "\n\nZERO-HALLUCINATION GUARD: Every number, code, date, and policy claim MUST appear verbatim "
            "in Retrieved Context or Tool Results. Never guess missing values or invent filenames."
        )
        if "ZERO-HALLUCINATION GUARD" not in patched.system_prompt:
            patched.system_prompt += addition
            changes.append(
                {
                    "field": "system_prompt",
                    "before": "(no verbatim grounding guard)",
                    "after": addition.strip(),
                    "reason": f"Eliminate {counts['hallucination']} hallucination failure(s).",
                }
            )

    if counts.get("prompt_defect", 0) > 0:
        defect_cases = [v for v in verdicts if v.failure_category == "prompt_defect"]
        needs_citation = any("missing_citation" in v.deterministic_flags for v in defect_cases)
        needs_multi_doc = any(
            len(cases_by_id[v.case_id].expected_sources) > 1
            for v in defect_cases
            if v.case_id in cases_by_id
        )
        needs_tool = any(any(f.startswith("missed_expected_tool") for f in v.deterministic_flags) for v in defect_cases)
        parts: list[str] = []
        if needs_citation:
            parts.append(
                f"Always include exact source citations using {patched.output_contract.citation_format} in every non-refusal answer."
            )
        if needs_multi_doc:
            parts.append(
                "For complex questions, combine relevant facts across ALL retrieved documents and cite each document used."
            )
        if needs_tool:
            parts.append(
                "Whenever a question requires table filtering, arithmetic, or current date calculations, invoke the attached tool before answering."
            )
        if not parts:
            parts.append(
                "State all exact numbers, codes, and conditions from Retrieved Context concisely and follow the word limit."
            )
        addition = "\n\nTARGETED EXECUTION FIXES:\n- " + "\n- ".join(parts)
        if addition.strip() not in patched.system_prompt:
            patched.system_prompt += addition
            changes.append(
                {
                    "field": "system_prompt",
                    "before": "(targeted execution fixes absent)",
                    "after": addition.strip(),
                    "reason": f"Address {counts['prompt_defect']} prompt_defect failure(s).",
                }
            )

    return changes


def propose_targeted_patch(
    llm: LLMClient,
    agent_def: AgentDefinition,
    verdicts: list[JudgeVerdict],
    cases: list[EvalCase],
    iteration: int,
) -> tuple[AgentDefinition, str, list[str], list[str], list[dict[str, Any]]]:
    """Analyze agent-quality failures (ignoring infra errors) and produce a surgical patch."""
    failed = [
        v
        for v in verdicts
        if not v.passed and not v.infra_error and v.failure_category != "infrastructure_error"
    ]
    cases_by_id = {c.case_id: c for c in cases}
    counts = dict(Counter(v.failure_category for v in failed if v.failure_category is not None))

    sample_failures = [
        {
            "case_id": v.case_id,
            "category": v.category,
            "subcategory": v.subcategory,
            "failure_category": v.failure_category,
            "question": v.question,
            "should_refuse": v.should_refuse,
            "retrieved_sources": v.retrieved_sources,
            "expected_sources": cases_by_id[v.case_id].expected_sources if v.case_id in cases_by_id else [],
            "deterministic_flags": v.deterministic_flags,
            "unsupported_claims": v.unsupported_claims[:3],
            "rationale": v.rationale,
        }
        for v in failed[:8]
    ]

    tmpl = load_prompt_template("critic_patch.txt")
    prompt = (
        tmpl.replace("{agent_def_json}", agent_def.model_dump_json(indent=2)[:2800])
        .replace("{failure_summary}", str(counts))
        .replace("{failed_cases_json}", str(sample_failures)[:3200])
    )

    patched = copy.deepcopy(agent_def)
    patched.version = iteration
    changes_applied: list[dict[str, Any]] = []
    diagnosis = ""
    targeted_categories: list[str] = list(counts.keys())

    try:
        patch_data = llm.chat_json(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=550,
            retries=1,
        )
        if isinstance(patch_data, dict):
            diagnosis = str(patch_data.get("diagnosis", "")).strip()
            if isinstance(patch_data.get("targeted_categories"), list):
                llm_cats = [str(c) for c in patch_data["targeted_categories"] if c]
                if llm_cats:
                    targeted_categories = llm_cats

            rpatch = patch_data.get("retrieval_config_patch") or {}
            if isinstance(rpatch, dict):
                for field in ("top_k", "chunk_size", "chunk_overlap", "hybrid_alpha", "min_score", "enable_query_expansion"):
                    val = rpatch.get(field)
                    if val is not None:
                        old_val = getattr(patched.retrieval_config, field)
                        try:
                            temp_cfg = patched.retrieval_config.model_copy(update={field: val})
                            if getattr(temp_cfg, field) != old_val:
                                patched.retrieval_config = temp_cfg
                                changes_applied.append(
                                    {
                                        "field": f"retrieval_config.{field}",
                                        "before": old_val,
                                        "after": getattr(temp_cfg, field),
                                        "reason": f"LLM critic targeted patch for {', '.join(targeted_categories)}",
                                    }
                                )
                        except Exception:
                            pass

            sp_patch = patch_data.get("system_prompt_append_or_replace") or {}
            if isinstance(sp_patch, dict):
                content = str(sp_patch.get("content", "")).strip()
                if content and len(content) >= 15 and content not in patched.system_prompt:
                    # Always append surgical patch so core rules are never accidentally wiped by 3B model
                    patched.system_prompt = patched.system_prompt.rstrip() + f"\n\n[Patch v{iteration}]\n{content}"
                    changes_applied.append(
                        {
                            "field": "system_prompt",
                            "before": "(previous prompt)",
                            "after": content,
                            "reason": diagnosis or f"LLM critic prompt patch for {', '.join(targeted_categories)}",
                        }
                    )

            oc_patch = patch_data.get("output_contract_patch") or {}
            if isinstance(oc_patch, dict):
                for field in ("require_citations", "max_words", "forbid_extrapolation"):
                    val = oc_patch.get(field)
                    if val is not None:
                        old_val = getattr(patched.output_contract, field)
                        try:
                            temp_oc = patched.output_contract.model_copy(update={field: val})
                            if getattr(temp_oc, field) != old_val:
                                patched.output_contract = temp_oc
                                changes_applied.append(
                                    {
                                        "field": f"output_contract.{field}",
                                        "before": old_val,
                                        "after": getattr(temp_oc, field),
                                        "reason": "Output contract surgical patch",
                                    }
                                )
                        except Exception:
                            pass
    except Exception as exc:
        diagnosis = f"Deterministic critic fallback (LLM patch parse error: {exc})"

    # Apply deterministic safeguards for any observed quality failure category not yet addressed
    safeguard_changes = _apply_deterministic_safeguards(patched, failed, cases_by_id)
    changes_applied.extend(safeguard_changes)

    if not diagnosis:
        diagnosis = f"Targeted fixes for failure counts: {counts}"

    targeted_case_ids = [v.case_id for v in failed]
    return patched, diagnosis, targeted_categories, targeted_case_ids, changes_applied
