"""Tests for Judge anti-bias defenses and 4-category failure classification."""

from __future__ import annotations

from forgeai.generator import _pairwise_compare_debiased
from forgeai.ingestion import TextChunk
from forgeai.judge import classify_failure, evaluate_single_case
from forgeai.retrieval import RetrievedChunk
from forgeai.runtime import AgentTurnResult
from forgeai.schemas import AgentDefinition, EvalCase, OutputContract


class _PositionBiasedMockLLM:
    """Always prefers Response 1 regardless of content -> debiased compare must return 'tie'."""

    def chat_json(self, messages, **_kwargs):
        return {"winner": "1", "reason": "always prefers first position"}


class _LenientMockLLM:
    """Simulates a lenient small-model judge to verify deterministic guards catch hidden defects."""

    def chat_json(self, messages, **_kwargs):
        return {
            "fact_verdicts": [
                {"fact": "24 days annual leave", "status": "SUPPORTED"},
                {"fact": "SP-999 code", "status": "SUPPORTED"},
            ],
            "unsupported_claims": [],
            "agent_refused": False,
            "refusal_appropriate": True,
            "rationale": "Looks fine",
        }


def test_pairwise_position_bias_defense_returns_tie() -> None:
    case = EvalCase(
        case_id="c1",
        question="How many days of leave?",
        category="answerable",
        expected_facts=["24 days"],
    )
    res = _pairwise_compare_debiased(_PositionBiasedMockLLM(), case, "Short A", "Long B")  # type: ignore[arg-type]
    assert res == "tie"


def test_deterministic_guards_catch_fake_filename_and_missing_critical_tokens() -> None:
    agent_def = AgentDefinition(
        agent_name="Test",
        system_prompt="Be grounded",
        output_contract=OutputContract(require_citations=True, max_words=60),
    )
    case = EvalCase(
        case_id="c2",
        question="What is the leave entitlement and code?",
        category="answerable",
        should_refuse=False,
        expected_sources=["leave.pdf"],
        expected_facts=["24 days annual leave", "SP-999 code"],
    )
    chunk = RetrievedChunk(
        chunk=TextChunk(chunk_id="leave.pdf#c1", filename="leave.pdf", section="page_1", text="24 days annual leave under SP-999"),
        score=0.9,
        bm25_score=0.9,
        tfidf_score=0.9,
    )
    turn = AgentTurnResult(
        answer="You get plenty of time off as stated in [made_up_handbook.pdf].",
        retrieved_chunks=[chunk],
    )
    verdict = evaluate_single_case(
        case=case,
        turn=turn,
        agent_def=agent_def,
        valid_filenames={"leave.pdf"},
        llm=_LenientMockLLM(),  # type: ignore[arg-type]
    )
    assert not verdict.grounded
    assert not verdict.passed
    assert verdict.failure_category == "hallucination"
    assert any("hallucinated_filename" in f for f in verdict.deterministic_flags)


def test_failure_classifier_covers_all_four_categories() -> None:
    case = EvalCase(
        case_id="c3",
        question="What is the meal per diem in Singapore?",
        category="answerable",
        should_refuse=False,
        expected_sources=["travel.pdf"],
        expected_facts=["USD 75 per day"],
    )
    present_chunk = RetrievedChunk(
        chunk=TextChunk(chunk_id="travel.pdf#c1", filename="travel.pdf", section="p1", text="Singapore meal per diem is USD 75 per day."),
        score=0.8,
        bm25_score=0.8,
        tfidf_score=0.8,
    )
    wrong_chunk = RetrievedChunk(
        chunk=TextChunk(chunk_id="leave.pdf#c1", filename="leave.pdf", section="p1", text="Annual leave is 24 days."),
        score=0.2,
        bm25_score=0.2,
        tfidf_score=0.2,
    )

    assert (
        classify_failure(
            case=case,
            turn=AgentTurnResult(answer="Cannot answer", retrieved_chunks=[present_chunk]),
            grounded=True,
            correct=False,
            refusal_appropriate=False,
            contract_compliant=True,
        )
        == "wrong_refusal"
    )
    assert (
        classify_failure(
            case=case,
            turn=AgentTurnResult(answer="It is USD 500", retrieved_chunks=[present_chunk]),
            grounded=False,
            correct=False,
            refusal_appropriate=True,
            contract_compliant=True,
        )
        == "hallucination"
    )
    assert (
        classify_failure(
            case=case,
            turn=AgentTurnResult(answer="Not sure", retrieved_chunks=[wrong_chunk]),
            grounded=True,
            correct=False,
            refusal_appropriate=True,
            contract_compliant=True,
        )
        == "retrieval_miss"
    )
    assert (
        classify_failure(
            case=case,
            turn=AgentTurnResult(answer="Meals are reimbursed.", retrieved_chunks=[present_chunk]),
            grounded=True,
            correct=False,
            refusal_appropriate=True,
            contract_compliant=True,
        )
        == "prompt_defect"
    )
