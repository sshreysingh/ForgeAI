"""Stage 8: Generic Runnable Agent Runtime loading any AgentDefinition + documents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgeai.ingestion import RawDocument, load_documents
from forgeai.llm import LLMClient, LLMExecutionError, LLMJSONError, extract_json_payload
from forgeai.retrieval import HybridRetriever, RetrievedChunk
from forgeai.schemas import AgentDefinition
from forgeai.tools import TOOL_SPECS, execute_tool


@dataclass
class AgentTurnResult:
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    infra_error: bool = False
    infra_error_detail: str = ""

    @property
    def retrieved_sources(self) -> list[str]:
        seen: list[str] = []
        for rc in self.retrieved_chunks:
            if rc.chunk.filename not in seen:
                seen.append(rc.chunk.filename)
        return seen

    @property
    def tool_names(self) -> list[str]:
        return [tc["tool"] for tc in self.tool_calls]

    def evidence_text(self, max_chars: int = 3600) -> str:
        parts: list[str] = []
        for idx, rc in enumerate(self.retrieved_chunks, start=1):
            parts.append(
                f"[Chunk {idx} | source={rc.chunk.filename} | section={rc.chunk.section} | score={rc.score}]\n"
                f"{rc.chunk.text}"
            )
        for tc in self.tool_calls:
            parts.append(
                f"[Tool {tc['tool']} args={json.dumps(tc['args'])}]\n"
                f"{json.dumps(tc['result'], ensure_ascii=False)}"
            )
        joined = "\n\n".join(parts)
        return joined[:max_chars]


class ForgeAgentRuntime:
    """Generic runtime executing any generated declarative AgentDefinition."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        docs_dir: str | Path,
        llm: LLMClient,
        docs: list[RawDocument] | None = None,
    ) -> None:
        self.agent_def = agent_def
        self.docs_dir = Path(docs_dir)
        self.llm = llm
        self.docs = docs if docs is not None else load_documents(self.docs_dir)
        self.retriever = HybridRetriever(self.docs, agent_def.retrieval_config)
        self.allowed_tools = {
            t.name: TOOL_SPECS[t.name]
            for t in agent_def.selected_tools
            if t.name in TOOL_SPECS
        }

    def rebuild_retriever(self, agent_def: AgentDefinition) -> None:
        self.agent_def = agent_def
        self.retriever = HybridRetriever(self.docs, agent_def.retrieval_config)
        self.allowed_tools = {
            t.name: TOOL_SPECS[t.name]
            for t in agent_def.selected_tools
            if t.name in TOOL_SPECS
        }

    def _plan_tool_calls(
        self,
        question: str,
        context_text: str,
    ) -> list[dict[str, Any]]:
        """Ask the small model if any attached tool should be called before answering."""
        if not self.allowed_tools:
            return []

        tool_desc = "\n".join(
            f"- {name}: {spec.description} | args={json.dumps(spec.parameters_schema)}"
            for name, spec in self.allowed_tools.items()
        )
        planner_prompt = (
            "Decide which attached tool(s) to run BEFORE answering the user question.\n"
            "Only call a tool if the question genuinely needs exact CSV filtering, arithmetic calculation, "
            "live weather, or today's date.\n"
            f"Available Tools:\n{tool_desc}\n\n"
            f"Retrieved Document Context:\n{context_text[:1800]}\n\n"
            f"User Question: {question}\n\n"
            'Return ONLY JSON: {"tool_calls": [{"tool": "name", "args": {...}}]} '
            'or {"tool_calls": []} if no tool is needed.'
        )
        try:
            data = self.llm.chat_json(
                [{"role": "user", "content": planner_prompt}],
                temperature=0.0,
                max_tokens=200,
                retries=1,
                stage="runtime_tool_plan",
            )
            raw_calls = data.get("tool_calls", []) if isinstance(data, dict) else []
        except (LLMJSONError, ValueError):
            return []

        executed: list[dict[str, Any]] = []
        for call in raw_calls[:2]:
            if not isinstance(call, dict):
                continue
            name = str(call.get("tool", "")).strip()
            if name not in self.allowed_tools:
                continue
            args = call.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            res = execute_tool(name, args, self.docs_dir)
            executed.append({"tool": name, "args": args, "result": res})

        if (
            "calculator" in self.allowed_tools
            and executed
            and not any(c["tool"] == "calculator" for c in executed)
            and re.search(r"\b(total|cost|price|sum|calculate|how much|multiply|times)\b", question.lower())
        ):
            calc_prompt = (
                "Given the tool output below, decide if you need to call 'calculator' to compute an exact number.\n"
                f"Question: {question}\n"
                f"Previous Tool Output: {json.dumps(executed, ensure_ascii=False)[:1400]}\n"
                'Return ONLY JSON: {"expression": "..."} or {"expression": null}.'
            )
            try:
                cdata = self.llm.chat_json(
                    [{"role": "user", "content": calc_prompt}],
                    temperature=0.0,
                    max_tokens=100,
                    retries=0,
                    stage="runtime_calc_followup",
                )
                expr = cdata.get("expression") if isinstance(cdata, dict) else None
                if expr and isinstance(expr, str):
                    res = execute_tool("calculator", {"expression": expr}, self.docs_dir)
                    executed.append({"tool": "calculator", "args": {"expression": expr}, "result": res})
            except (LLMJSONError, ValueError):
                pass

        return executed

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> AgentTurnResult:
        """Run retrieval + optional tools + grounded answer synthesis."""
        retrieved = self.retriever.retrieve(question)
        context_blocks = [
            f"[{rc.chunk.filename} | {rc.chunk.section}]\n{rc.chunk.text}"
            for rc in retrieved
        ]
        context_text = (
            "\n\n---\n\n".join(context_blocks)
            if context_blocks
            else "(No matching document chunks retrieved.)"
        )

        try:
            tool_calls = self._plan_tool_calls(question, context_text)
        except LLMExecutionError as exc:
            return AgentTurnResult(
                answer="",
                retrieved_chunks=retrieved,
                tool_calls=[],
                infra_error=True,
                infra_error_detail=str(exc),
            )

        tool_text = (
            "\n\n".join(
                f"[Tool Result: {tc['tool']}({json.dumps(tc['args'])})]\n{json.dumps(tc['result'], ensure_ascii=False)}"
                for tc in tool_calls
            )
            if tool_calls
            else "None"
        )

        contract = self.agent_def.output_contract
        contract_rules = (
            f"OUTPUT CONTRACT:\n"
            f"- Max words: {contract.max_words}\n"
            f"- Citations required when answering: {contract.require_citations} using format {contract.citation_format}\n"
            f"- Exact refusal phrase if out-of-scope or unsupported by context/tools: {contract.refusal_phrase}\n"
            f"- Forbid extrapolation beyond retrieved facts: {contract.forbid_extrapolation}\n"
        )
        system_msg = f"{self.agent_def.system_prompt}\n\n{contract_rules}"

        messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
        if history:
            messages.extend(history[-4:])

        user_msg = (
            f"Retrieved Context:\n{context_text}\n\n"
            f"Tool Results:\n{tool_text}\n\n"
            f"User Question: {question}\n\n"
            "Answer strictly using ONLY the Retrieved Context and Tool Results above. "
            "If the context and tools do not contain enough information to answer, respond with the refusal phrase."
        )
        messages.append({"role": "user", "content": user_msg})

        try:
            reply = self.llm.chat(
                messages,
                temperature=0.1,
                max_tokens=max(260, min(450, int(contract.max_words * 1.8))),
                stage="runtime_answer",
            ).strip()
        except LLMExecutionError as exc:
            return AgentTurnResult(
                answer="",
                retrieved_chunks=retrieved,
                tool_calls=tool_calls,
                infra_error=True,
                infra_error_detail=str(exc),
            )

        if reply.startswith("{") and reply.endswith("}"):
            try:
                parsed = extract_json_payload(reply)
                if isinstance(parsed, dict) and "answer" in parsed:
                    reply = str(parsed["answer"]).strip()
            except Exception:
                pass

        return AgentTurnResult(
            answer=reply,
            retrieved_chunks=retrieved,
            tool_calls=tool_calls,
        )
