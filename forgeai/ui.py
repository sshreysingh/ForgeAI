"""Stretch Goal: Streamlit Web UI for ForgeAI Factory & Generic Chat Runner."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.llm import LLMClient
from forgeai.pipeline import run_factory
from forgeai.runtime import ForgeAgentRuntime
from forgeai.schemas import AgentDefinition

st.set_page_config(page_title="ForgeAI — Agent Factory", layout="wide")
st.title("ForgeAI — The Agent That Builds Agents")

tab_factory, tab_chat = st.tabs(["1. Agent Factory", "2. Generic Chat Runner"])

with tab_factory:
    st.subheader("Run Autonomous Agent Factory")
    col1, col2 = st.columns(2)
    with col1:
        brief = st.text_area(
            "One-Paragraph Brief",
            value="I need an assistant that answers HR policy questions for shore staff based on our official handbooks.",
            height=130,
        )
        docs_dir = st.text_input("Documents Folder Path", value="demos/demo1_hr_policy/docs")
        out_dir = st.text_input("Output Artifacts Folder", value="demos/ui_run_artifacts")
    with col2:
        model_name = st.text_input("Ollama / OpenAI Model", value="qwen2.5:3b")
        max_iters = st.slider("Max Critic-Optimizer Iterations", 1, 3, 3)
        enable_tournament = st.checkbox("Run Prompt Tournament", value=True)
        unattended = st.checkbox("Unattended Mode", value=True)

    if st.button("Build & Test Agent", type="primary"):
        log_box = st.empty()
        logs: list[str] = []

        def _log(msg: str) -> None:
            logs.append(msg)
            log_box.code("\n".join(logs[-12:]))

        with st.spinner("Running ForgeAI factory pipeline..."):
            report = run_factory(
                brief=brief,
                docs_dir=docs_dir,
                output_dir=out_dir,
                llm_config=LLMConfig(model=model_name),
                budget_config=BudgetConfig(max_iterations=max_iters),
                unattended=unattended,
                enable_tournament=enable_tournament,
                log_fn=_log,
            )
        st.success(f"Completed! Final pass rate: {report.final_pass_rate:.1%}")
        st.markdown((Path(out_dir) / "report.md").read_text(encoding="utf-8"))

with tab_chat:
    st.subheader("Chat With Any Produced Agent Definition")
    c1, c2, c3 = st.columns(3)
    with c1:
        agent_path = st.text_input(
            "Agent Definition JSON",
            value="demos/demo1_hr_policy/artifacts/agent_definition.json",
        )
    with c2:
        chat_docs = st.text_input("Knowledge Base Docs Folder", value="demos/demo1_hr_policy/docs")
    with c3:
        chat_model = st.text_input("Runtime Model", value="qwen2.5:3b")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if Path(agent_path).exists() and Path(chat_docs).exists():
        agent_def = AgentDefinition.model_validate_json(Path(agent_path).read_text(encoding="utf-8"))
        st.caption(
            f"Loaded **{agent_def.agent_name}** (v{agent_def.version}) | "
            f"Tools: {[t.name for t in agent_def.selected_tools] or 'none'}"
        )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.caption(msg["meta"])

        prompt = st.chat_input("Ask the generated agent...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            llm = LLMClient(LLMConfig(model=chat_model))
            runtime = ForgeAgentRuntime(agent_def, chat_docs, llm)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    turn = runtime.answer(prompt)
                st.markdown(turn.answer)
                meta = f"Sources: {turn.retrieved_sources} | Tools: {[tc['tool'] for tc in turn.tool_calls]}"
                st.caption(meta)
                if turn.tool_calls:
                    with st.expander("Tool Call Trace"):
                        st.json(turn.tool_calls)
            st.session_state.messages.append({"role": "assistant", "content": turn.answer, "meta": meta})
    else:
        st.info("Provide a valid `agent_definition.json` and docs directory to start chatting.")
