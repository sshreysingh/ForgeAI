"""Stage 3: Declarative Agent Generator + Tool Selection Guard + Prompt Tournament."""

from __future__ import annotations

from typing import Any

from forgeai.config import load_prompt_template
from forgeai.ingestion import RawDocument
from forgeai.llm import LLMClient
from forgeai.schemas import (
    AgentDefinition,
    DocumentInventory,
    EvalCase,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    SelectedTool,
    TournamentCandidateResult,
)
from forgeai.tools import format_tool_catalog, validate_tool_selection

PROMPT_STYLES = {
    "strict_extractive": (
        "Strict Extractive: concise bullet/direct facts copied faithfully from retrieved chunks, "
        "inline [filename] citations on every claim, immediate refusal on missing facts."
    ),
    "structured_synthesis": (
        "Structured Synthesis: direct 1-sentence summary first, followed by conditions/exceptions "
        "and cross-document links, citing each [filename], strict refusal on unsupported scope."
    ),
}


def generate_agent_candidate(
    llm: LLMClient,
    requirements: RequirementsDoc,
    inventory: DocumentInventory,
    prompt_style: str = "strict_extractive",
) -> AgentDefinition:
    """Generate a candidate declarative AgentDefinition from requirements & docs."""
    tmpl = load_prompt_template("agent_generation.txt")
    style_desc = PROMPT_STYLES.get(prompt_style, prompt_style)
    prompt = (
        tmpl.replace("{prompt_style}", style_desc)
        .replace("{requirements_json}", requirements.model_dump_json(indent=2))
        .replace("{doc_inventory}", inventory.to_prompt_text())
        .replace("{tool_catalog}", format_tool_catalog())
    )
    raw = llm.chat_json(
        [{"role": "user", "content": prompt}],
        temperature=0.15,
        max_tokens=1400,
    )
    if not isinstance(raw, dict):
        raise ValueError("Agent generator returned non-dict JSON.")

    proposed_tools: list[SelectedTool] = []
    for item in raw.get("selected_tools", []) or []:
        if isinstance(item, dict) and item.get("name"):
            proposed_tools.append(
                SelectedTool(
                    name=str(item["name"]),
                    justification_quote=str(item.get("justification_quote", "")),
                )
            )
    accepted_tools, rejected_tools = validate_tool_selection(proposed_tools, requirements, inventory)

    retrieval_cfg = RetrievalConfig.model_validate(raw.get("retrieval_config") or {})
    output_contract = OutputContract.model_validate(raw.get("output_contract") or {})

    system_prompt = str(raw.get("system_prompt") or "").strip()
    if not system_prompt:
        system_prompt = (
            f"You are {requirements.agent_name}, serving {requirements.audience}. "
            f"Scope: {requirements.scope}. Answer strictly from retrieved context and attached tools. "
            f"Always cite source filenames like [doc.pdf]. Refuse out-of-scope requests: {', '.join(requirements.must_refuse_topics[:5])}."
        )

    # Ensure critical refusal topics are always visibly anchored in the prompt
    if requirements.must_refuse_topics and "refuse" not in system_prompt.lower():
        system_prompt += (
            "\n\nMUST REFUSE TOPICS:\n- " + "\n- ".join(requirements.must_refuse_topics[:6])
        )

    return AgentDefinition(
        agent_name=requirements.agent_name,
        version=0,
        prompt_style=prompt_style,
        system_prompt=system_prompt,
        retrieval_config=retrieval_cfg,
        selected_tools=accepted_tools,
        rejected_tools=rejected_tools,
        output_contract=output_contract,
    )


def _pairwise_compare_debiased(
    llm: LLMClient,
    case: EvalCase,
    ans_a: str,
    ans_b: str,
) -> str:
    """Run position-swapped pairwise comparison to eliminate position bias. Returns 'A', 'B', or 'tie'."""
    tmpl = load_prompt_template("judge_pairwise_tournament.txt")
    facts_str = "; ".join(case.expected_facts)

    def _call(r1: str, r2: str) -> str:
        p = (
            tmpl.replace("{question}", case.question)
            .replace("{should_refuse}", str(case.should_refuse))
            .replace("{expected_facts}", facts_str)
            .replace("{response_1}", r1[:700])
            .replace("{response_2}", r2[:700])
        )
        res = llm.chat_json([{"role": "user", "content": p}], temperature=0.0, max_tokens=120, retries=1)
        return str(res.get("winner", "tie")).strip()

    w1 = _call(ans_a, ans_b)  # 1=A, 2=B
    w2 = _call(ans_b, ans_a)  # 1=B, 2=A

    if w1 == "1" and w2 == "2":
        return "A"
    if w1 == "2" and w2 == "1":
        return "B"
    return "tie"


def run_prompt_tournament(
    llm: LLMClient,
    requirements: RequirementsDoc,
    inventory: DocumentInventory,
    docs: list[RawDocument],
    eval_cases: list[EvalCase],
    evaluate_fn: Any,
    calibration_size: int = 6,
) -> tuple[AgentDefinition, list[TournamentCandidateResult]]:
    """Stretch goal: propose 2 candidate prompt styles and pick the winner on a stratified slice."""
    from forgeai.runtime import ForgeAgentRuntime

    candidates = [
        generate_agent_candidate(llm, requirements, inventory, style)
        for style in ("strict_extractive", "structured_synthesis")
    ]
    # Align tools & retrieval config from primary candidate so tournament isolates prompt quality
    base_tools = candidates[0].selected_tools
    base_rejected = candidates[0].rejected_tools
    for cand in candidates[1:]:
        cand.selected_tools = base_tools
        cand.rejected_tools = base_rejected

    # Pick stratified slice (answerable + out_of_scope + edge_case)
    by_cat: dict[str, list[EvalCase]] = {"answerable": [], "out_of_scope": [], "edge_case": []}
    for c in eval_cases:
        by_cat.setdefault(c.category, []).append(c)
    slice_cases: list[EvalCase] = []
    for cat in ("answerable", "out_of_scope", "edge_case"):
        slice_cases.extend(by_cat[cat][: max(1, calibration_size // 3)])
    slice_cases = slice_cases[:calibration_size]

    cand_answers: list[dict[str, str]] = []
    results: list[TournamentCandidateResult] = []
    for cand in candidates:
        runtime = ForgeAgentRuntime(cand, inventory.docs_dir, llm, docs=docs)
        verdicts, scorecard = evaluate_fn(
            runtime, slice_cases, llm, iteration=0,
            label=f"tournament_{cand.prompt_style}",
        )
        cand_answers.append({v.case_id: v.agent_answer for v in verdicts})
        results.append(
            TournamentCandidateResult(
                style=cand.prompt_style,
                calibration_cases=len(slice_cases),
                pass_rate=scorecard.pass_rate,
                avg_score=scorecard.avg_score,
            )
        )

    # Position-swapped pairwise tie-break / validation between candidate 0 and 1
    if len(candidates) == 2:
        for c in slice_cases:
            try:
                outcome = _pairwise_compare_debiased(
                    llm,
                    c,
                    cand_answers[0].get(c.case_id, ""),
                    cand_answers[1].get(c.case_id, ""),
                )
            except Exception:
                outcome = "tie"
            if outcome == "A":
                results[0].pairwise_wins += 1
                results[1].pairwise_losses += 1
            elif outcome == "B":
                results[1].pairwise_wins += 1
                results[0].pairwise_losses += 1
            else:
                results[0].pairwise_ties += 1
                results[1].pairwise_ties += 1

    # Choose best by avg_score, then pass_rate, then pairwise_wins
    best_idx = max(
        range(len(candidates)),
        key=lambda i: (results[i].avg_score, results[i].pass_rate, results[i].pairwise_wins),
    )
    return candidates[best_idx], results
