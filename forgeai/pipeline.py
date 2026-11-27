"""End-to-end ForgeAI Factory Pipeline and Regression Mode."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.critic import propose_targeted_patch
from forgeai.eval_gen import generate_eval_set
from forgeai.generator import generate_agent_candidate, run_prompt_tournament
from forgeai.ingestion import build_inventory, load_documents
from forgeai.intake import (
    conduct_intake_dialogue,
    generate_clarifying_questions,
    run_human_checkpoint,
    synthesize_requirements,
)
from forgeai.judge import evaluate_agent
from forgeai.llm import BudgetExceededError, LLMClient, LLMExecutionError, LLMJSONError
from forgeai.reporter import build_honest_report
from forgeai.runtime import ForgeAgentRuntime
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    FactoryReport,
    IterationLog,
    IterationScorecard,
    JudgeVerdict,
    RequirementsDoc,
    TournamentCandidateResult,
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _render_requirements_md(req: RequirementsDoc) -> str:
    lines = [
        f"# Requirements Document — {req.agent_name}",
        "",
        f"**Brief:** {req.brief}",
        f"**Scope:** {req.scope}",
        f"**Audience:** {req.audience}",
        f"**Tone:** {req.tone}",
        "",
        "## Clarifying Q&A",
    ]
    for i, qa in enumerate(req.clarifying_qa, 1):
        lines.append(f"{i}. **Q:** {qa.question}\n   **A:** {qa.answer}")
    lines.extend(["", "## Must-Answer Topics"])
    for t in req.must_answer_topics:
        lines.append(f"- {t}")
    lines.extend(["", "## Must-Refuse Topics"])
    for t in req.must_refuse_topics:
        lines.append(f"- {t}")
    lines.extend(
        [
            "",
            f"## Groundability Guard (`{req.groundability.severity}`)",
            req.groundability.guard_notes,
            "",
            "### Unsupported Gaps Flagged",
        ]
    )
    if req.groundability.unsupported_gaps:
        for g in req.groundability.unsupported_gaps:
            lines.append(f"- **{g.claim}**: {g.reason}")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


def run_factory(
    *,
    brief: str,
    docs_dir: str | Path,
    output_dir: str | Path,
    llm_config: LLMConfig | None = None,
    budget_config: BudgetConfig | None = None,
    unattended: bool = True,
    provided_answers: list[str] | None = None,
    human_checkpoint: bool = False,
    enable_tournament: bool = True,
    min_eval_cases: int = 22,
    input_fn: Callable[[str], str] | None = None,
    log_fn: Callable[[str], None] = print,
) -> FactoryReport:
    """Run the full autonomous ForgeAI pipeline and persist all artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    llm_cfg = llm_config or LLMConfig()
    budget_cfg = budget_config or BudgetConfig()
    llm = LLMClient(config=llm_cfg, budget=budget_cfg, log_fn=log_fn)

    log_fn("[ForgeAI] Stage 0: Inspecting documents...")
    docs = load_documents(docs_dir)
    inventory = build_inventory(docs_dir, docs=docs)
    _write_json(out / "inventory.json", inventory.model_dump())

    log_fn("[ForgeAI] Stage 1: Intake Interviewer (<= 5 clarifying questions)...")
    llm.current_stage = "intake_questions"
    questions = generate_clarifying_questions(llm, brief, inventory, max_questions=5)
    qa_list = conduct_intake_dialogue(
        questions,
        unattended=unattended,
        provided_answers=provided_answers,
        input_fn=input_fn,
    )

    log_fn("[ForgeAI] Stage 2: Requirements Synthesis & Groundability Guard...")
    llm.current_stage = "requirements_synthesis"
    requirements = synthesize_requirements(llm, brief, inventory, qa_list, docs=docs)
    if human_checkpoint and not unattended:
        requirements = run_human_checkpoint(requirements, out / "requirements.json", input_fn=input_fn)
    _write_json(out / "requirements.json", requirements.model_dump())
    (out / "requirements.md").write_text(_render_requirements_md(requirements), encoding="utf-8")
    log_fn("[ForgeAI] Intake complete")

    log_fn(
        f"[ForgeAI] Groundability severity={requirements.groundability.severity} "
        f"(supported={len(requirements.groundability.supported_claims)}, "
        f"gaps={len(requirements.groundability.unsupported_gaps)})"
    )

    if requirements.groundability.severity == "ungroundable":
        log_fn("[ForgeAI] WARNING: Brief is ungroundable against the provided documents. Aborting agent generation to prevent hallucination.")
        empty_agent = AgentDefinition(
            agent_name=requirements.agent_name,
            version=0,
            system_prompt=(
                f"You are {requirements.agent_name}. The provided documents do not support the requested brief. "
                "Refuse all unsupported requests."
            ),
            rejected_tools={t: "Aborted due to ungroundable brief." for t in ["csv_lookup", "calculator", "open_meteo", "current_date"]},
        )
        _write_json(out / "agent_definition.json", empty_agent.model_dump())
        sc = IterationScorecard(
            iteration=0,
            label="ungroundable_aborted",
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            avg_score=0.0,
            grounded_rate=1.0,
            correct_rate=0.0,
            refusal_accuracy=1.0,
            contract_rate=1.0,
        )
        report, md = build_honest_report(
            requirements=requirements,
            agent_def=empty_agent,
            model_used=llm_cfg.model,
            scorecards=[sc],
            iteration_logs=[],
            final_verdicts=[],
            tournament_results=[],
            budget_summary={"aborted": "ungroundable", "total_tokens": llm.usage.total_tokens},
        )
        _write_json(out / "report.json", report.model_dump())
        (out / "report.md").write_text(md, encoding="utf-8")
        return report

    log_fn("[ForgeAI] Stage 3: Generating initial agent candidate...")
    llm.current_stage = "agent_generation"
    initial_agent = generate_agent_candidate(llm, requirements, inventory, prompt_style="strict_extractive")
    _write_json(out / "agent_v0_initial.json", initial_agent.model_dump())

    log_fn(f"[ForgeAI] Stage 4: Generating grounded eval set (>= {min_eval_cases} cases)...")
    llm.current_stage = "eval_generation"
    eval_cases = generate_eval_set(
        llm, docs, requirements, initial_agent, min_cases=min_eval_cases, log_fn=log_fn
    )
    _write_json(out / "eval_set.json", [c.model_dump() for c in eval_cases])
    log_fn(f"[ForgeAI] Generated {len(eval_cases)} eval cases.")

    tournament_results: list[TournamentCandidateResult] = []
    current_agent = initial_agent
    if enable_tournament and llm.remaining_budget_fraction() > 0.35:
        log_fn("[ForgeAI] Stretch Goal: Running Prompt Tournament on calibration slice...")
        llm.current_stage = "prompt_tournament"
        try:
            current_agent, tournament_results = run_prompt_tournament(
                llm=llm,
                requirements=requirements,
                inventory=inventory,
                docs=docs,
                eval_cases=eval_cases,
                evaluate_fn=evaluate_agent,
                calibration_size=6,
            )
            log_fn(f"[ForgeAI] Tournament winner: {current_agent.prompt_style}")
        except (BudgetExceededError, LLMExecutionError, LLMJSONError) as exc:
            log_fn(f"[ForgeAI] Skipping prompt tournament ({exc}); using initial candidate.")

    _write_json(out / "agent_v0.json", current_agent.model_dump())

    log_fn("[ForgeAI] Stage 5: Running baseline evaluation (Iteration 0)...")
    llm.current_stage = "eval_iter_0"
    runtime = ForgeAgentRuntime(current_agent, docs_dir, llm, docs=docs)
    best_agent = copy.deepcopy(current_agent)
    best_verdicts, baseline_sc = evaluate_agent(
        runtime, eval_cases, llm, iteration=0, label="baseline", log_fn=log_fn
    )
    scorecards: list[IterationScorecard] = [baseline_sc]
    _write_json(out / "verdicts_iter_0.json", [v.model_dump() for v in best_verdicts])
    log_fn(
        f"[ForgeAI] Iter 0 (baseline): pass={baseline_sc.passed_cases}/{baseline_sc.total_cases} "
        f"({baseline_sc.pass_rate:.1%}), avg_score={baseline_sc.avg_score:.3f}, failures={baseline_sc.failure_counts}"
    )

    iteration_logs: list[IterationLog] = []
    best_scorecard = baseline_sc

    log_fn("[ForgeAI] Stage 6: Starting Critic–Optimizer Loop (max 3 iterations)...")
    for it in range(1, budget_cfg.max_iterations + 1):
        if best_scorecard.pass_rate >= budget_cfg.target_pass_rate and best_scorecard.passed_cases == best_scorecard.total_cases:
            log_fn("[ForgeAI] Target pass rate achieved; stopping early.")
            break
        quality_failed = [
            v
            for v in best_verdicts
            if not v.passed and not v.infra_error and v.failure_category != "infrastructure_error"
        ]
        if not quality_failed:
            log_fn("[ForgeAI] No agent-quality failures remaining; stopping optimizer loop.")
            break
        if llm.remaining_budget_fraction() < 0.10:
            log_fn("[ForgeAI] Budget threshold reached; stopping optimization early.")
            break

        log_fn(f"[ForgeAI] Optimizer iteration {it}/{budget_cfg.max_iterations}...")
        llm.current_stage = f"critic_iter_{it}"
        try:
            patched_agent, diagnosis, targeted_cats, targeted_ids, changes = propose_targeted_patch(
                llm=llm,
                agent_def=best_agent,
                verdicts=best_verdicts,
                cases=eval_cases,
                iteration=it,
            )
            if not changes:
                log_fn(f"[ForgeAI] Iter {it}: No actionable patch changes proposed; stopping.")
                break

            _write_json(out / f"agent_v{it}.json", patched_agent.model_dump())
            runtime.rebuild_retriever(patched_agent)
            llm.current_stage = f"eval_iter_{it}"
            new_verdicts, new_sc = evaluate_agent(
                runtime, eval_cases, llm, iteration=it, label=f"patch_v{it}", log_fn=log_fn
            )
            scorecards.append(new_sc)
            _write_json(out / f"verdicts_iter_{it}.json", [v.model_dump() for v in new_verdicts])

            improved = (
                new_sc.pass_rate > best_scorecard.pass_rate
                or (
                    new_sc.pass_rate == best_scorecard.pass_rate
                    and new_sc.avg_score >= best_scorecard.avg_score + budget_cfg.min_improvement_delta
                )
            )

            log_entry = IterationLog(
                iteration=it,
                score_before=best_scorecard.avg_score,
                score_after=new_sc.avg_score,
                pass_rate_before=best_scorecard.pass_rate,
                pass_rate_after=new_sc.pass_rate,
                targeted_categories=targeted_cats,
                targeted_case_ids=targeted_ids,
                diagnosis=diagnosis,
                changes_applied=changes,
                kept_patch=improved,
                notes="" if improved else "Patch did not improve over best version; retained previous best agent.",
            )
            iteration_logs.append(log_entry)

            log_fn(
                f"[ForgeAI] Iter {it}: pass={new_sc.passed_cases}/{new_sc.total_cases} "
                f"({new_sc.pass_rate:.1%}), avg_score={new_sc.avg_score:.3f}, kept={improved}"
            )

            if improved:
                best_agent = patched_agent
                best_verdicts = new_verdicts
                best_scorecard = new_sc
            elif it >= 2 and all(not lg.kept_patch for lg in iteration_logs[-2:]):
                log_fn("[ForgeAI] Early stopping: two consecutive patches failed to pay off.")
                break

        except (BudgetExceededError, LLMExecutionError, LLMJSONError) as exc:
            log_fn(f"[ForgeAI] Stopping optimizer iteration {it}: {exc}")
            break

    # Persist final artifacts
    _write_json(out / "agent_definition.json", best_agent.model_dump())
    _write_json(out / "scorecards.json", [s.model_dump() for s in scorecards])
    _write_json(out / "iterations.json", [l.model_dump() for l in iteration_logs])

    budget_summary = {
        "total_tokens": llm.usage.total_tokens,
        "prompt_tokens": llm.usage.prompt_tokens,
        "completion_tokens": llm.usage.completion_tokens,
        "total_llm_calls": llm.usage.total_calls,
        "wall_seconds": round(llm.usage.wall_seconds, 2),
        "max_total_tokens": budget_cfg.max_total_tokens,
        "max_wall_seconds": budget_cfg.max_wall_seconds,
    }

    report, report_md = build_honest_report(
        requirements=requirements,
        agent_def=best_agent,
        model_used=llm_cfg.model,
        scorecards=scorecards,
        iteration_logs=iteration_logs,
        final_verdicts=best_verdicts,
        tournament_results=tournament_results,
        budget_summary=budget_summary,
    )
    _write_json(out / "report.json", report.model_dump())
    (out / "report.md").write_text(report_md, encoding="utf-8")
    log_fn(f"[ForgeAI] Done! Artifacts saved to {out}")
    return report


def run_regression_check(
    *,
    agent_path: str | Path,
    new_docs_dir: str | Path,
    eval_set_path: str | Path,
    baseline_verdicts_path: str | Path | None = None,
    llm_config: LLMConfig | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stretch Goal: Re-run an existing eval set after documents change and report regressions."""
    agent_def = AgentDefinition.model_validate_json(Path(agent_path).read_text(encoding="utf-8"))
    eval_raw = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in eval_raw]
    llm = LLMClient(config=llm_config or LLMConfig())
    runtime = ForgeAgentRuntime(agent_def, new_docs_dir, llm)
    new_verdicts, new_sc = evaluate_agent(runtime, cases, llm, iteration=0, label="regression")

    regressed: list[dict[str, Any]] = []
    improved: list[dict[str, Any]] = []
    if baseline_verdicts_path and Path(baseline_verdicts_path).exists():
        old_raw = json.loads(Path(baseline_verdicts_path).read_text(encoding="utf-8"))
        old_by_id = {v["case_id"]: JudgeVerdict.model_validate(v) for v in old_raw}
        for nv in new_verdicts:
            ov = old_by_id.get(nv.case_id)
            if ov and ov.passed and not nv.passed:
                regressed.append(
                    {
                        "case_id": nv.case_id,
                        "question": nv.question,
                        "new_failure_category": nv.failure_category,
                        "rationale": nv.rationale,
                    }
                )
            elif ov and not ov.passed and nv.passed:
                improved.append({"case_id": nv.case_id, "question": nv.question})

    summary = {
        "scorecard": new_sc.model_dump(),
        "regressed_cases": regressed,
        "improved_cases": improved,
        "still_failing": [v.case_id for v in new_verdicts if not v.passed],
    }
    if output_path:
        _write_json(Path(output_path), summary)
    return summary
