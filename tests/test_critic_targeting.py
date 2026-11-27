"""Tests for targeted surgical patches in Critic-Optimizer."""

from __future__ import annotations

from forgeai.critic import propose_targeted_patch
from forgeai.schemas import AgentDefinition, EvalCase, JudgeVerdict, RetrievalConfig


class _CriticMockLLM:
    def chat_json(self, messages, **_kwargs):
        return {
            "diagnosis": "Retrieval missed multi-doc chunks due to low top_k",
            "targeted_categories": ["retrieval_miss"],
            "retrieval_config_patch": {"top_k": 7, "enable_query_expansion": True},
            "system_prompt_append_or_replace": {
                "mode": "append",
                "content": "Synthesize facts across all retrieved passages and cite each [filename].",
            },
            "output_contract_patch": {},
        }


def test_critic_applies_targeted_patch_without_regenerating_agent() -> None:
    agent = AgentDefinition(
        agent_name="HR Bot",
        version=0,
        system_prompt="CORE POLICY SYSTEM PROMPT.",
        retrieval_config=RetrievalConfig(top_k=3, chunk_size=500, min_score=0.08, enable_query_expansion=False),
    )
    cases = [
        EvalCase(
            case_id="case_01",
            question="How many days carry forward?",
            category="answerable",
            expected_sources=["leave.pdf"],
            expected_facts=["5 days"],
        )
    ]
    verdicts = [
        JudgeVerdict(
            case_id="case_01",
            question="How many days carry forward?",
            category="answerable",
            subcategory="single_doc",
            should_refuse=False,
            agent_answer="No info",
            grounded=True,
            correct=False,
            refusal_appropriate=True,
            contract_compliant=True,
            passed=False,
            score=0.25,
            failure_category="retrieval_miss",
        )
    ]

    patched, diagnosis, cats, ids, changes = propose_targeted_patch(
        _CriticMockLLM(), agent, verdicts, cases, iteration=1  # type: ignore[arg-type]
    )
    assert patched.version == 1
    assert "CORE POLICY SYSTEM PROMPT." in patched.system_prompt
    assert patched.retrieval_config.top_k >= 7
    assert patched.retrieval_config.enable_query_expansion is True
    assert "retrieval_miss" in cats
    assert ids == ["case_01"]
    assert len(changes) >= 2
    assert "Retrieval" in diagnosis
