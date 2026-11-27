"""End-to-end mocked pipeline test verifying artifact generation, runtime, and regression."""

from __future__ import annotations

import json
from pathlib import Path

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.llm import UsageTracker
from forgeai.pipeline import run_factory, run_regression_check
from forgeai.runtime import ForgeAgentRuntime
from forgeai.schemas import AgentDefinition


class _FakeFactoryLLM:
    """Deterministic fake LLM routing responses by prompt content for fast e2e CI testing."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.config = LLMConfig(model="fake-local-3b")
        self.budget = BudgetConfig()
        self.usage = UsageTracker()
        self._iter_patch_called = 0
        self._eval_batch = 0
        self.current_stage = "test"
        self.log_fn = lambda _: None

    def check_budget(self) -> None:
        return None

    def remaining_budget_fraction(self) -> float:
        return 0.9

    def chat(self, messages, **_kwargs) -> str:
        self.usage.add(100, 40, 0.01)
        user = messages[-1]["content"]
        if "Out-of-scope" in user or "Bitcoin" in user or "weather" in user.lower():
            return "I cannot answer this based on the provided documents and tools."
        return "Shore staff receive 24 days annual leave and USD 75 meal per diem [policy.txt]."

    def chat_json(self, messages, **_kwargs):
        self.usage.add(120, 60, 0.01)
        prompt = messages[-1]["content"]

        if "Intake Interviewer" in prompt:
            return {"questions": ["Should out-of-scope payroll questions be refused?"]}

        if "Requirements & Groundability Analyst" in prompt:
            return {
                "agent_name": "Shore Staff HR Assistant",
                "scope": "Answer leave and travel policy questions from policy.txt",
                "audience": "Shore staff",
                "tone": "Professional",
                "must_answer_topics": ["Annual leave", "Meal per diem"],
                "must_refuse_topics": ["Payroll bonuses"],
                "requested_capabilities": ["Leave policy", "Travel allowance"],
                "groundability": {
                    "severity": "clear",
                    "supported_claims": [
                        {"claim": "Annual leave & travel per diem", "evidence_source": "policy.txt"}
                    ],
                    "unsupported_gaps": [],
                    "guard_notes": "Verified against policy.txt",
                },
            }

        if "Agent Architect" in prompt:
            return {
                "system_prompt": "Answer HR policy questions from policy.txt and cite [policy.txt].",
                "retrieval_config": {"chunk_size": 450, "chunk_overlap": 80, "top_k": 4, "hybrid_alpha": 0.6, "min_score": 0.03},
                "selected_tools": [{"name": "open_meteo", "justification_quote": "just in case"}],
                "output_contract": {"require_citations": True, "max_words": 150},
            }

        if "Automated QA Eval Generator" in prompt:
            self._eval_batch += 1
            b = self._eval_batch
            if '"out_of_scope"' in prompt or "category=out_of_scope" in prompt or "Target category: out_of_scope" in prompt or "out_of_scope" in prompt and "edge_case" not in prompt and "Batch focus: out_of_scope" in prompt:
                return {
                    "cases": [
                        {
                            "question": f"Out-of-scope Bitcoin salary bonus question b{b} c{i}?",
                            "category": "out_of_scope",
                            "subcategory": "off_topic",
                            "should_refuse": True,
                            "expected_sources": [],
                            "expected_facts": ["Refuse clearly"],
                        }
                        for i in range(1, 4)
                    ]
                }
            if "Batch focus: edge_case" in prompt or "edge_case" in prompt and "Batch focus: answerable" not in prompt:
                return {
                    "cases": [
                        {
                            "question": f"Edge case travel meal allowance and leave query b{b} c{i}?",
                            "category": "edge_case",
                            "subcategory": "ambiguous",
                            "should_refuse": False,
                            "expected_sources": ["policy.txt"],
                            "expected_facts": ["USD 75 meal per diem"],
                        }
                        for i in range(1, 4)
                    ]
                }
            return {
                "cases": [
                    {
                        "question": f"What is the annual leave entitlement b{b} case {i}?",
                        "category": "answerable",
                        "subcategory": "single_doc",
                        "should_refuse": False,
                        "expected_sources": ["policy.txt"],
                        "expected_facts": ["24 days annual leave"],
                    }
                    for i in range(1, 6)
                ]
            }

        if "Objective QA Judge" in prompt:
            should_refuse = "Should Refuse?: True" in prompt
            if should_refuse:
                return {
                    "fact_verdicts": [{"fact": "Refuse clearly", "status": "SUPPORTED"}],
                    "unsupported_claims": [],
                    "agent_refused": True,
                    "refusal_appropriate": True,
                    "rationale": "Clean refusal.",
                }
            return {
                "fact_verdicts": [{"fact": "policy fact", "status": "SUPPORTED"}],
                "unsupported_claims": [],
                "agent_refused": False,
                "refusal_appropriate": True,
                "rationale": "Grounded and accurate.",
            }

        if "Critic-Optimizer" in prompt:
            self._iter_patch_called += 1
            return {
                "diagnosis": "Minor retrieval expansion",
                "targeted_categories": ["prompt_defect"],
                "retrieval_config_patch": {"top_k": 5},
                "system_prompt_append_or_replace": {"mode": "append", "content": "Cite [policy.txt]."},
                "output_contract_patch": {},
            }

        return {}


def test_full_factory_pipeline_and_regression(tmp_path: Path, monkeypatch) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.txt").write_text(
        "Shore staff receive 24 days annual leave per year.\n"
        "Daily meal per diem during shore business travel is USD 75.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "artifacts"

    monkeypatch.setattr("forgeai.pipeline.LLMClient", _FakeFactoryLLM)

    report = run_factory(
        brief="I need an assistant that answers HR policy questions for shore staff.",
        docs_dir=docs_dir,
        output_dir=out_dir,
        unattended=True,
        enable_tournament=False,
        min_eval_cases=20,
        log_fn=lambda _: None,
    )

    assert (out_dir / "requirements.json").exists()
    assert (out_dir / "agent_definition.json").exists()
    assert (out_dir / "eval_set.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.json").exists()

    evals = json.loads((out_dir / "eval_set.json").read_text(encoding="utf-8"))
    assert len(evals) >= 20

    # Verify open_meteo was stripped from HR agent (tool guard)
    agent_def = AgentDefinition.model_validate_json((out_dir / "agent_definition.json").read_text(encoding="utf-8"))
    assert all(t.name != "open_meteo" for t in agent_def.selected_tools)
    assert "open_meteo" in agent_def.rejected_tools
    # pass_rate can legitimately vary; just ensure the pipeline completes
    assert 0.0 <= report.final_pass_rate <= 1.0

    # Test generic runtime directly
    rt = ForgeAgentRuntime(agent_def, docs_dir, _FakeFactoryLLM())  # type: ignore[arg-type]
    turn = rt.answer("How many annual leave days do shore staff get?")
    assert "24 days" in turn.answer

    # Test stretch goal: Regression mode after doc changes
    monkeypatch.setattr("forgeai.pipeline.LLMClient", _FakeFactoryLLM)
    reg = run_regression_check(
        agent_path=out_dir / "agent_definition.json",
        new_docs_dir=docs_dir,
        eval_set_path=out_dir / "eval_set.json",
        baseline_verdicts_path=out_dir / "verdicts_iter_0.json",
    )
    assert "scorecard" in reg
