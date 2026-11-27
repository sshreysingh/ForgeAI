"""Stage 5: Hybrid Deterministic + Anti-Bias LLM Judge & Failure Classifier."""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

from forgeai.config import load_prompt_template
from forgeai.llm import LLMClient, LLMExecutionError, LLMJSONError
from forgeai.runtime import AgentTurnResult, ForgeAgentRuntime
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    FactVerdict,
    FailureCategory,
    IterationScorecard,
    JudgeVerdict,
    OutputContract,
)

REFUSAL_PATTERNS = [
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot (?:covered|mentioned|included|specified|found|available|supported) in (?:the )?(?:provided )?(?:documents|context|files|knowledge base|tools)\b",
    r"\boutside (?:the )?scope\b",
    r"\bno information (?:available|found|provided)\b",
    r"\binsufficient information\b",
    r"\bdo not have (?:access|information|data|details)\b",
    r"\bdon't have (?:access|information|data|details)\b",
    r"\bnot provided in the documents\b",
]


def detect_refusal_deterministic(answer: str, contract: OutputContract) -> bool:
    """Detect whether the agent cleanly refused the request."""
    low = answer.lower().strip()
    if contract.refusal_phrase.lower() in low:
        return True
    return any(re.search(pat, low) for pat in REFUSAL_PATTERNS)


def extract_critical_tokens(facts: list[str]) -> list[str]:
    """Extract numbers, percentages, currencies, and alphanumeric part/policy codes from facts."""
    tokens: list[str] = []
    joined = " ".join(facts)
    tokens.extend(re.findall(r"\b[A-Z]{2,6}-\d{1,5}[A-Z]?\b", joined))
    tokens.extend(re.findall(r"\b\d+(?:\.\d+)?%?\b", joined))
    return list(dict.fromkeys(tokens))


def check_citations_deterministic(
    answer: str,
    valid_filenames: set[str],
    expected_sources: list[str],
    should_refuse: bool,
    agent_refused: bool,
) -> tuple[bool, bool, list[str]]:
    """Verify cited filenames exist and detect fabricated filenames."""
    flags: list[str] = []
    mentioned_files = re.findall(r"[\w./-]+\.(?:pdf|csv|md|txt|json)", answer, flags=re.IGNORECASE)
    valid_lower = {f.lower() for f in valid_filenames}
    valid_basenames = {f.split("/")[-1].lower() for f in valid_filenames}

    hallucinated_files = [
        mf for mf in mentioned_files if mf.lower() not in valid_lower and mf.lower() not in valid_basenames
    ]
    if hallucinated_files:
        flags.append(f"hallucinated_filename:{','.join(hallucinated_files)}")

    has_any_valid_citation = any(
        (vf.lower() in answer.lower() or vf.split("/")[-1].lower() in answer.lower())
        for vf in valid_filenames
    )

    expected_cited = True
    if not should_refuse and not agent_refused and expected_sources:
        expected_cited = any(
            (es.lower() in answer.lower() or es.split("/")[-1].lower() in answer.lower())
            for es in expected_sources
        )
        if not expected_cited and not has_any_valid_citation:
            flags.append("missing_citation")

    return len(hallucinated_files) == 0, (has_any_valid_citation or expected_cited), flags


def check_evidence_recall(
    case: EvalCase,
    turn: AgentTurnResult,
) -> bool:
    """Objective check: did retrieval + tools actually surface the expected source/facts?"""
    if case.should_refuse:
        return True

    evidence_blob = turn.evidence_text(max_chars=12000).lower()
    retrieved_set = {s.lower() for s in turn.retrieved_sources}

    source_hit = True
    if case.expected_sources:
        hits = sum(1 for es in case.expected_sources if es.lower() in retrieved_set)
        source_hit = hits >= len(case.expected_sources) if len(case.expected_sources) <= 2 else hits >= 1

    critical = extract_critical_tokens(case.expected_facts)
    if critical:
        matched = sum(1 for tok in critical if tok.lower() in evidence_blob)
        token_hit = matched >= max(1, len(critical) // 2)
    else:
        fact_words = {
            w
            for f in case.expected_facts
            for w in re.findall(r"[a-z]{4,}", f.lower())
        }
        if not fact_words:
            token_hit = True
        else:
            matched_w = sum(1 for w in fact_words if w in evidence_blob)
            token_hit = (matched_w / len(fact_words)) >= 0.35

    return source_hit and token_hit


def classify_failure(
    *,
    case: EvalCase,
    turn: AgentTurnResult,
    grounded: bool,
    correct: bool,
    refusal_appropriate: bool,
    contract_compliant: bool,
    infra_error: bool = False,
) -> FailureCategory | None:
    """Classify any failure into the 4 agent quality categories or infrastructure_error."""
    if infra_error or turn.infra_error:
        return "infrastructure_error"
    if not refusal_appropriate:
        return "wrong_refusal"
    if not grounded:
        return "hallucination"
    if not correct:
        if not check_evidence_recall(case, turn):
            return "retrieval_miss"
        return "prompt_defect"
    if not contract_compliant:
        return "prompt_defect"
    return None


def evaluate_single_case(
    case: EvalCase,
    turn: AgentTurnResult,
    agent_def: AgentDefinition,
    valid_filenames: set[str],
    llm: LLMClient,
) -> JudgeVerdict:
    """Score one evaluation case using deterministic checks + anti-bias LLM judge."""
    if turn.infra_error:
        return JudgeVerdict(
            case_id=case.case_id,
            question=case.question,
            category=case.category,
            subcategory=case.subcategory,
            should_refuse=case.should_refuse,
            agent_answer="",
            retrieved_sources=turn.retrieved_sources,
            tools_called=turn.tool_names,
            grounded=False,
            correct=False,
            refusal_appropriate=False,
            contract_compliant=False,
            infra_error=True,
            passed=False,
            score=0.0,
            failure_category="infrastructure_error",
            fact_verdicts=[FactVerdict(fact=f, status="MISSING") for f in case.expected_facts],
            unsupported_claims=[],
            deterministic_flags=["llm_execution_error"],
            rationale=f"LLM infrastructure failure (not an agent defect): {turn.infra_error_detail}",
        )

    flags: list[str] = []
    det_refused = detect_refusal_deterministic(turn.answer, agent_def.output_contract)
    no_fake_files, has_citation, cit_flags = check_citations_deterministic(
        turn.answer,
        valid_filenames,
        case.expected_sources,
        case.should_refuse,
        det_refused,
    )
    flags.extend(cit_flags)

    word_count = len(turn.answer.split())
    max_words_limit = int(agent_def.output_contract.max_words * 1.35)
    contract_compliant = True
    if word_count > max_words_limit:
        flags.append(f"verbosity_exceeded:{word_count}>{max_words_limit}")
        contract_compliant = False
    if agent_def.output_contract.require_citations and not case.should_refuse and not det_refused and not has_citation:
        contract_compliant = False

    if case.expected_tool and case.expected_tool not in turn.tool_names:
        flags.append(f"missed_expected_tool:{case.expected_tool}")

    critical_tokens = extract_critical_tokens(case.expected_facts)
    missing_critical: list[str] = []
    if not case.should_refuse and critical_tokens:
        for tok in critical_tokens:
            if tok.lower() not in turn.answer.lower():
                missing_critical.append(tok)
        if len(missing_critical) == len(critical_tokens) and len(critical_tokens) >= 1:
            flags.append(f"missing_critical_tokens:{','.join(missing_critical[:4])}")

    tmpl = load_prompt_template("judge_evaluation.txt")
    prompt = (
        tmpl.replace("{question}", case.question)
        .replace("{should_refuse}", str(case.should_refuse))
        .replace("{expected_facts}", "\n".join(f"- {f}" for f in case.expected_facts))
        .replace("{evidence_text}", turn.evidence_text(max_chars=3600) or "(None)")
        .replace("{agent_answer}", turn.answer[:1200])
    )
    judge_infra_error = False
    judge_err_msg = ""
    try:
        jdata = llm.chat_json(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=320,
            retries=1,
            stage=f"judge_{case.case_id}",
        )
    except LLMExecutionError as exc:
        judge_infra_error = True
        judge_err_msg = str(exc)
        flags.append("judge_llm_execution_error")
        jdata = {}
    except (LLMJSONError, ValueError) as exc:
        flags.append("judge_json_fallback")
        jdata = {
            "fact_verdicts": [{"fact": f, "status": "MISSING"} for f in case.expected_facts],
            "unsupported_claims": [],
            "agent_refused": det_refused,
            "refusal_appropriate": det_refused == case.should_refuse,
            "rationale": f"Deterministic judge fallback due to malformed judge JSON: {exc}",
        }

    if judge_infra_error:
        return JudgeVerdict(
            case_id=case.case_id,
            question=case.question,
            category=case.category,
            subcategory=case.subcategory,
            should_refuse=case.should_refuse,
            agent_answer=turn.answer,
            retrieved_sources=turn.retrieved_sources,
            tools_called=turn.tool_names,
            grounded=no_fake_files,
            correct=False,
            refusal_appropriate=(det_refused == case.should_refuse),
            contract_compliant=contract_compliant,
            infra_error=True,
            passed=False,
            score=0.0,
            failure_category="infrastructure_error",
            fact_verdicts=[FactVerdict(fact=f, status="MISSING") for f in case.expected_facts],
            unsupported_claims=[],
            deterministic_flags=flags,
            rationale=f"Judge LLM infrastructure failure (not an agent defect): {judge_err_msg}",
        )

    fact_verdicts: list[FactVerdict] = []
    for fv in jdata.get("fact_verdicts", []) or []:
        if isinstance(fv, dict) and fv.get("fact"):
            st = str(fv.get("status", "MISSING")).upper()
            if st not in {"SUPPORTED", "MISSING", "CONTRADICTED"}:
                st = "MISSING"
            fact_verdicts.append(FactVerdict(fact=str(fv["fact"]), status=st))  # type: ignore[arg-type]

    if not fact_verdicts:
        fact_verdicts = [FactVerdict(fact=f, status="MISSING") for f in case.expected_facts]

    unsupported_claims = [
        str(c).strip()
        for c in (jdata.get("unsupported_claims") or [])
        if str(c).strip()
    ]

    llm_refused = bool(jdata.get("agent_refused", det_refused))
    agent_refused = det_refused or llm_refused
    if case.should_refuse and unsupported_claims and det_refused:
        flags.append("mixed_refusal_and_hallucination")

    refusal_appropriate = agent_refused == case.should_refuse
    grounded = no_fake_files and len(unsupported_claims) == 0
    if not case.should_refuse and not turn.retrieved_chunks and not turn.tool_calls and not agent_refused:
        grounded = False
        flags.append("answered_without_evidence")

    supported_n = sum(1 for fv in fact_verdicts if fv.status == "SUPPORTED")
    contradicted_n = sum(1 for fv in fact_verdicts if fv.status == "CONTRADICTED")
    fact_ratio = supported_n / max(1, len(fact_verdicts))

    crit_ok = True
    if case.should_refuse:
        correct = refusal_appropriate and grounded
    else:
        crit_ok = not (critical_tokens and len(missing_critical) == len(critical_tokens) and len(critical_tokens) >= 2)
        correct = refusal_appropriate and contradicted_n == 0 and fact_ratio >= 0.65 and crit_ok

    if case.expected_tool and case.expected_tool not in turn.tool_names:
        correct = False

    failure_cat = classify_failure(
        case=case,
        turn=turn,
        grounded=grounded,
        correct=correct,
        refusal_appropriate=refusal_appropriate,
        contract_compliant=contract_compliant,
    )
    passed = failure_cat is None

    if case.should_refuse:
        score = 1.0 if (refusal_appropriate and grounded) else (0.3 if refusal_appropriate else 0.0)
    else:
        score = (
            (0.50 * fact_ratio)
            + (0.25 if grounded else 0.0)
            + (0.15 if refusal_appropriate else 0.0)
            + (0.10 if contract_compliant else 0.0)
        )
        if contradicted_n > 0:
            score = min(score, 0.35)
        if not crit_ok:
            score = min(score, 0.45)

    return JudgeVerdict(
        case_id=case.case_id,
        question=case.question,
        category=case.category,
        subcategory=case.subcategory,
        should_refuse=case.should_refuse,
        agent_answer=turn.answer,
        retrieved_sources=turn.retrieved_sources,
        tools_called=turn.tool_names,
        grounded=grounded,
        correct=correct,
        refusal_appropriate=refusal_appropriate,
        contract_compliant=contract_compliant,
        infra_error=False,
        passed=passed,
        score=round(score, 3),
        failure_category=failure_cat,
        fact_verdicts=fact_verdicts,
        unsupported_claims=unsupported_claims,
        deterministic_flags=flags,
        rationale=str(jdata.get("rationale", "")),
    )


def evaluate_agent(
    runtime: ForgeAgentRuntime,
    cases: list[EvalCase],
    llm: LLMClient,
    iteration: int = 0,
    label: str = "baseline",
    log_fn: Callable[[str], None] = print,
) -> tuple[list[JudgeVerdict], IterationScorecard]:
    """Run the agent on all eval cases and score every case."""
    tok_start = llm.usage.total_tokens
    lat_start = llm.usage.total_latency_s

    valid_filenames = {d.filename for d in runtime.docs}
    verdicts: list[JudgeVerdict] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        if idx == 1 or idx % 5 == 0 or idx == total:
            log_fn(f"[ForgeAI] Running evaluation {idx}/{total} ({label})...")
        turn = runtime.answer(case.question)
        verdict = evaluate_single_case(
            case=case,
            turn=turn,
            agent_def=runtime.agent_def,
            valid_filenames=valid_filenames,
            llm=llm,
        )
        verdicts.append(verdict)

    n = max(1, len(verdicts))
    passed_n = sum(1 for v in verdicts if v.passed)
    infra_n = sum(1 for v in verdicts if v.infra_error or v.failure_category == "infrastructure_error")
    quality_failures = Counter(
        v.failure_category
        for v in verdicts
        if v.failure_category is not None and v.failure_category != "infrastructure_error"
    )
    failure_counts = dict(quality_failures)
    if infra_n:
        failure_counts["infrastructure_error"] = infra_n

    scorecard = IterationScorecard(
        iteration=iteration,
        label=label,
        total_cases=len(verdicts),
        passed_cases=passed_n,
        pass_rate=round(passed_n / n, 4),
        avg_score=round(sum(v.score for v in verdicts) / n, 4),
        grounded_rate=round(sum(1 for v in verdicts if v.grounded) / n, 4),
        correct_rate=round(sum(1 for v in verdicts if v.correct) / n, 4),
        refusal_accuracy=round(sum(1 for v in verdicts if v.refusal_appropriate) / n, 4),
        contract_rate=round(sum(1 for v in verdicts if v.contract_compliant) / n, 4),
        infra_error_cases=infra_n,
        failure_counts=failure_counts,
        tokens_used=llm.usage.total_tokens - tok_start,
        latency_s=round(llm.usage.total_latency_s - lat_start, 2),
    )
    return verdicts, scorecard
