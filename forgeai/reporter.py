"""Stage 7: Honest Quality Reporter (JSON + Markdown)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from forgeai.schemas import (
    AgentDefinition,
    FactoryReport,
    IterationLog,
    IterationScorecard,
    JudgeVerdict,
    RequirementsDoc,
    TournamentCandidateResult,
)


def build_honest_report(
    *,
    requirements: RequirementsDoc,
    agent_def: AgentDefinition,
    model_used: str,
    scorecards: list[IterationScorecard],
    iteration_logs: list[IterationLog],
    final_verdicts: list[JudgeVerdict],
    tournament_results: list[TournamentCandidateResult],
    budget_summary: dict[str, Any],
) -> tuple[FactoryReport, str]:
    """Assemble the final FactoryReport and render an honest Markdown report."""
    final_sc = scorecards[-1]
    remaining = [
        {
            "case_id": v.case_id,
            "category": v.category,
            "subcategory": v.subcategory,
            "failure_category": v.failure_category,
            "question": v.question,
            "should_refuse": v.should_refuse,
            "score": v.score,
            "deterministic_flags": v.deterministic_flags,
            "unsupported_claims": v.unsupported_claims,
            "rationale": v.rationale,
            "agent_answer_excerpt": v.agent_answer[:240],
        }
        for v in final_verdicts
        if not v.passed
    ]

    baseline_sc = scorecards[0]
    delta_pass = round((final_sc.pass_rate - baseline_sc.pass_rate) * 100, 1)
    sign = "+" if delta_pass >= 0 else ""

    if not remaining:
        honest_assessment = (
            f"All {final_sc.total_cases} automated eval cases passed ({final_sc.pass_rate:.1%}). "
            "Caveat: automated evals run on a small open model (with deterministic checks + atomic LLM rubric) "
            "and may not capture every adversarial phrasing outside the generated test set."
        )
    else:
        fail_cats: dict[str, int] = {}
        for r in remaining:
            fc = str(r["failure_category"])
            fail_cats[fc] = fail_cats.get(fc, 0) + 1
        cat_desc = ", ".join(f"{k}: {v}" for k, v in sorted(fail_cats.items()))
        honest_assessment = (
            f"Final pass rate is {final_sc.passed_cases}/{final_sc.total_cases} ({final_sc.pass_rate:.1%}, "
            f"{sign}{delta_pass} percentage points vs baseline {baseline_sc.pass_rate:.1%}). "
            f"{len(remaining)} case(s) still fail ({cat_desc}). "
            "These remaining failures reflect genuine limits of small-model reasoning, multi-hop retrieval boundaries, "
            "or strict deterministic citation/numeric verification rather than being hidden."
        )

    report = FactoryReport(
        agent_name=agent_def.agent_name,
        model_used=model_used,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        groundability=requirements.groundability,
        selected_tools=agent_def.selected_tools,
        rejected_tools=agent_def.rejected_tools,
        tournament_results=tournament_results,
        scorecards=scorecards,
        iteration_logs=iteration_logs,
        final_pass_rate=final_sc.pass_rate,
        final_avg_score=final_sc.avg_score,
        remaining_failures=remaining,
        honest_assessment=honest_assessment,
        budget_summary=budget_summary,
    )

    md = render_markdown_report(report, requirements, agent_def)
    return report, md


def render_markdown_report(
    report: FactoryReport,
    requirements: RequirementsDoc,
    agent_def: AgentDefinition,
) -> str:
    lines: list[str] = [
        f"# ForgeAI Quality Report — {report.agent_name}",
        "",
        f"- **Generated at:** `{report.created_at}`",
        f"- **Model:** `{report.model_used}`",
        f"- **Final Agent Version:** `v{agent_def.version}` (`{agent_def.prompt_style}`)",
        f"- **Final Pass Rate:** **{report.final_pass_rate:.1%}** (Avg Score: **{report.final_avg_score:.3f}**)",
        f"- **Groundability Severity:** `{report.groundability.severity}`",
        "",
        "## 1. Executive Honest Assessment",
        report.honest_assessment,
        "",
        "## 2. Groundability Guard",
        f"- **Guard Notes:** {report.groundability.guard_notes}",
        f"- **Supported Claims ({len(report.groundability.supported_claims)}):**",
    ]
    for sc in report.groundability.supported_claims:
        lines.append(f"  - {sc.claim} *(source: `{sc.evidence_source}`)*")
    lines.append(f"- **Unsupported Gaps Flagged ({len(report.groundability.unsupported_gaps)}):**")
    if report.groundability.unsupported_gaps:
        for gap in report.groundability.unsupported_gaps:
            lines.append(f"  - **{gap.claim}** — {gap.reason}")
    else:
        lines.append("  - None detected.")

    lines.extend(["", "## 3. Selective Tool Attachment Audit", "- **Attached Tools:**"])
    if report.selected_tools:
        for t in report.selected_tools:
            lines.append(f"  - `{t.name}` — justification: *\"{t.justification_quote}\"*")
    else:
        lines.append("  - None (pure document-grounded agent).")
    lines.append("- **Rejected / Unattached Tools:**")
    for name, reason in report.rejected_tools.items():
        lines.append(f"  - `{name}` — {reason}")

    if report.tournament_results:
        lines.extend(
            [
                "",
                "## 4. Prompt Tournament Comparison (Calibration Slice)",
                "| Style | Cases | Pass Rate | Avg Score | Pairwise W-L-T (Debiased) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for tr in report.tournament_results:
            wlt = f"{tr.pairwise_wins}-{tr.pairwise_losses}-{tr.pairwise_ties}"
            lines.append(
                f"| `{tr.style}` | {tr.calibration_cases} | {tr.pass_rate:.1%} | {tr.avg_score:.3f} | {wlt} |"
            )

    lines.extend(
        [
            "",
            "## 5. Per-Iteration Scorecard",
            "| Iter | Label | Passed | Pass Rate | Avg Score | Grounded | Correct | Refusal Acc | Contract | Failures (R/P/H/W) | Tokens | Latency (s) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for sc in report.scorecards:
        fc = sc.failure_counts
        f_str = (
            f"R:{fc.get('retrieval_miss', 0)} "
            f"P:{fc.get('prompt_defect', 0)} "
            f"H:{fc.get('hallucination', 0)} "
            f"W:{fc.get('wrong_refusal', 0)}"
        )
        if sc.infra_error_cases:
            f_str += f" Infra:{sc.infra_error_cases}"
        lines.append(
            f"| {sc.iteration} | {sc.label} | {sc.passed_cases}/{sc.total_cases} | "
            f"{sc.pass_rate:.1%} | {sc.avg_score:.3f} | {sc.grounded_rate:.1%} | "
            f"{sc.correct_rate:.1%} | {sc.refusal_accuracy:.1%} | {sc.contract_rate:.1%} | "
            f"{f_str} | {sc.tokens_used} | {sc.latency_s:.1f} |"
        )

    lines.extend(["", "## 6. Critic–Optimizer Iteration Change Log"])
    if not report.iteration_logs:
        lines.append("- No optimization patches required (target pass rate achieved at baseline or budget reached).")
    for log in report.iteration_logs:
        lines.extend(
            [
                f"### Iteration {log.iteration} ({'Kept' if log.kept_patch else 'Reverted'})",
                f"- **Score:** {log.score_before:.3f} -> {log.score_after:.3f} | "
                f"**Pass Rate:** {log.pass_rate_before:.1%} -> {log.pass_rate_after:.1%}",
                f"- **Targeted Categories:** {', '.join(log.targeted_categories) or 'none'}",
                f"- **Targeted Cases:** {', '.join(log.targeted_case_ids) or 'none'}",
                f"- **Diagnosis:** {log.diagnosis}",
                "- **Changes Applied:**",
            ]
        )
        for ch in log.changes_applied:
            lines.append(f"  - `{ch.get('field')}`: {ch.get('reason')} (`{str(ch.get('before'))[:80]}` -> `{str(ch.get('after'))[:100]}`)")
        if log.notes:
            lines.append(f"- **Notes:** {log.notes}")

    lines.extend(["", "## 7. Remaining Failures & Root Causes (Honest Disclosure)"])
    if not report.remaining_failures:
        lines.append("- 0 remaining failures on the generated evaluation set.")
    else:
        for rf in report.remaining_failures:
            lines.extend(
                [
                    f"### `{rf['case_id']}` [{rf['category']} / {rf['subcategory']}] -> `{rf['failure_category']}` (score={rf['score']})",
                    f"- **Question:** {rf['question']}",
                    f"- **Should Refuse:** {rf['should_refuse']} | **Flags:** {rf['deterministic_flags']}",
                    f"- **Judge Rationale:** {rf['rationale']}",
                    f"- **Unsupported Claims:** {rf['unsupported_claims']}",
                    f"- **Agent Answer Excerpt:** {rf['agent_answer_excerpt']!r}",
                ]
            )

    lines.extend(
        [
            "",
            "## 8. Judge Defenses & Budget Summary",
            "- **Position Bias Defense:** Pairwise tournament evaluations execute dual position-swapped prompts `(A,B)` and `(B,A)`, counting a win only on consistent agreement.",
            "- **Verbosity Bias Defense:** Single-case LLM judge evaluates atomic binary fact verdicts (`SUPPORTED`/`MISSING`/`CONTRADICTED`) instead of open-ended holistic quality scores, combined with deterministic word-count checks.",
            "- **Self-Preference Defense:** Deterministic checks verify exact numbers, part/policy codes, valid filenames, and refusal phrasing independently of LLM judge confidence.",
            f"- **Budget Summary:** `{report.budget_summary}`",
            f"- **Must-Refuse Scope Enforced:** {len(requirements.must_refuse_topics)} rule(s).",
        ]
    )
    return "\n".join(lines) + "\n"
