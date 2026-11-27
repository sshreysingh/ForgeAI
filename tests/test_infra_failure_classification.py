"""Tests for infrastructure failure classification (not counted as agent defects)."""

from __future__ import annotations

from forgeai.ingestion import TextChunk
from forgeai.judge import evaluate_single_case
from forgeai.retrieval import RetrievedChunk
from forgeai.runtime import AgentTurnResult
from forgeai.schemas import AgentDefinition, EvalCase, OutputContract


class _PerfectJudgeLLM:
    """LLM that returns a perfect judge verdict (should not be reached for infra errors)."""

    def chat_json(self, messages, **_kwargs):
        return {
            "fact_verdicts": [{"fact": "foo", "status": "SUPPORTED"}],
            "unsupported_claims": [],
            "agent_refused": False,
            "refusal_appropriate": True,
            "rationale": "Should not be called",
        }


def _make_infra_turn() -> AgentTurnResult:
    return AgentTurnResult(
        answer="",
        retrieved_chunks=[],
        tool_calls=[],
        infra_error=True,
        infra_error_detail="httpx.ReadTimeout: timed out during stage runtime_answer",
    )


def test_infra_error_in_agent_turn_classified_as_infrastructure_error():
    agent_def = AgentDefinition(
        agent_name="Test",
        system_prompt="Be grounded.",
        output_contract=OutputContract(require_citations=True, max_words=60),
    )
    case = EvalCase(
        case_id="inf_01",
        question="How many annual leave days?",
        category="answerable",
        expected_sources=["policy.pdf"],
        expected_facts=["22 days"],
    )
    verdict = evaluate_single_case(
        case=case,
        turn=_make_infra_turn(),
        agent_def=agent_def,
        valid_filenames={"policy.pdf"},
        llm=_PerfectJudgeLLM(),  # type: ignore[arg-type]
    )
    assert verdict.infra_error is True
    assert verdict.failure_category == "infrastructure_error"
    assert not verdict.passed
    # Key: not classified as hallucination, retrieval_miss, etc.
    assert verdict.failure_category not in {"hallucination", "retrieval_miss", "prompt_defect", "wrong_refusal"}
    # Score should be 0 since we can't evaluate a failed turn
    assert verdict.score == 0.0


def test_infra_error_does_not_count_as_quality_failure_in_scorecard():
    from forgeai.judge import evaluate_agent
    from forgeai.runtime import ForgeAgentRuntime
    from forgeai.schemas import AgentDefinition, RetrievalConfig
    from pathlib import Path
    import tempfile, os

    class _InfraErrorRuntime:
        docs = []
        agent_def = AgentDefinition(
            agent_name="Infra Err Agent",
            system_prompt="Grounded.",
            output_contract=OutputContract(require_citations=False, max_words=200),
        )

        def answer(self, question, history=None):
            return AgentTurnResult(answer="", infra_error=True, infra_error_detail="Timeout")

    class _NopLLM:
        def __init__(self):
            self.usage = type("U", (), {"total_tokens": 0, "total_latency_s": 0.0, "infra_retries": 0, "infra_failures": 0})()
        def chat_json(self, *a, **kw):
            return {}

    cases = [
        EvalCase(case_id="i1", question="Q1?", category="answerable", expected_sources=["f.pdf"], expected_facts=["fact"]),
    ]
    runtime = _InfraErrorRuntime()
    nop_llm = _NopLLM()
    verdicts, sc = evaluate_agent(runtime, cases, nop_llm, iteration=0, label="infra_test")  # type: ignore[arg-type]

    assert sc.infra_error_cases == 1
    # Infrastructure failures MUST NOT appear in quality failure categories
    assert "hallucination" not in sc.failure_counts
    assert "retrieval_miss" not in sc.failure_counts
    assert "prompt_defect" not in sc.failure_counts
    assert "wrong_refusal" not in sc.failure_counts
    assert sc.failure_counts.get("infrastructure_error", 0) == 1


def test_eval_batch_infra_failure_retries(monkeypatch):
    """If an eval batch fails with LLMExecutionError, it retries and uses the second attempt."""
    from forgeai.eval_gen import generate_eval_set
    from forgeai.llm import LLMExecutionError
    from forgeai.schemas import AgentDefinition, RequirementsDoc, GroundabilityReport
    from forgeai.ingestion import RawDocument
    from pathlib import Path

    class _BatchRetryLLM:
        def __init__(self):
            self.usage = type("U", (), {"total_tokens": 0, "total_latency_s": 0.0, "infra_retries": 0, "infra_failures": 0})()
            self._call = 0

        @property
        def current_stage(self): return "eval_gen"
        @current_stage.setter
        def current_stage(self, v): pass

        def chat_json(self, messages, **kwargs):
            self._call += 1
            # Fail on first eval gen call, succeed on second
            if self._call == 1:
                raise LLMExecutionError("Simulated timeout", stage="eval_gen", model="fake")
            return {
                "cases": [
                    {
                        "question": f"How many leave days? ({self._call})",
                        "category": "answerable",
                        "subcategory": "single_doc",
                        "should_refuse": False,
                        "expected_sources": ["policy.txt"],
                        "expected_facts": ["22 days"],
                    }
                ]
            }

    docs = [
        RawDocument(
            filename="policy.txt",
            path=Path("/tmp/policy.txt"),
            file_type="txt",
            pages=[("full", "Shore staff receive 22 days annual leave per year.")],
            headings_or_columns=[],
            page_or_row_count=1,
        )
    ]
    agent_def = AgentDefinition(agent_name="HR Bot", system_prompt="Be grounded.")
    req = RequirementsDoc(
        brief="HR policy questions",
        agent_name="HR Bot",
        scope="Leave policy",
        audience="Shore staff",
        tone="Professional",
        must_answer_topics=["annual leave"],
        groundability=GroundabilityReport(severity="clear"),
    )

    logged = []
    llm = _BatchRetryLLM()
    # Should survive the first batch failure and produce at least some cases from subsequent batches
    cases = generate_eval_set(llm, docs, req, agent_def, min_cases=3, log_fn=logged.append)
    assert any("failed" in m for m in logged), "Expected retry log message"
    # As long as some batches succeed we get cases
    assert len(cases) >= 1
