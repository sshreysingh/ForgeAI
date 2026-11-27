"""CLI entrypoint for ForgeAI Factory and Generic Chat Runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.judge import evaluate_agent
from forgeai.llm import LLMClient
from forgeai.pipeline import run_factory, run_regression_check
from forgeai.runtime import ForgeAgentRuntime
from forgeai.schemas import AgentDefinition, EvalCase

console = Console()


def _cmd_build(args: argparse.Namespace) -> None:
    brief_text = Path(args.brief).read_text(encoding="utf-8").strip() if Path(args.brief).exists() else args.brief
    answers: list[str] | None = None
    if args.answers:
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))

    llm_cfg = LLMConfig(provider=args.provider, model=args.model, base_url=args.base_url)
    budget_cfg = BudgetConfig(
        max_iterations=args.max_iters,
        max_total_tokens=args.max_tokens,
        max_wall_seconds=args.max_seconds,
    )
    report = run_factory(
        brief=brief_text,
        docs_dir=args.docs,
        output_dir=args.out,
        llm_config=llm_cfg,
        budget_config=budget_cfg,
        unattended=args.unattended,
        provided_answers=answers,
        human_checkpoint=args.checkpoint,
        enable_tournament=not args.no_tournament,
        min_eval_cases=args.min_evals,
        log_fn=lambda msg: console.print(msg),
    )

    table = Table(title=f"ForgeAI Scorecard — {report.agent_name}")
    table.add_column("Iter", justify="right")
    table.add_column("Label")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Grounded", justify="right")
    table.add_column("Failures")
    for sc in report.scorecards:
        table.add_row(
            str(sc.iteration),
            sc.label,
            f"{sc.pass_rate:.1%} ({sc.passed_cases}/{sc.total_cases})",
            f"{sc.avg_score:.3f}",
            f"{sc.grounded_rate:.1%}",
            str(sc.failure_counts),
        )
    console.print(table)
    console.print(Panel(report.honest_assessment, title="Honest Assessment"))


def _cmd_chat(args: argparse.Namespace) -> None:
    agent_def = AgentDefinition.model_validate_json(Path(args.agent).read_text(encoding="utf-8"))
    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model, base_url=args.base_url))
    runtime = ForgeAgentRuntime(agent_def, args.docs, llm)

    tools_str = ", ".join(t.name for t in agent_def.selected_tools) or "none"
    console.print(
        Panel(
            f"[bold]{agent_def.agent_name}[/bold] (v{agent_def.version})\n"
            f"Tools: {tools_str}\n"
            f"Type 'exit' or 'quit' to stop.",
            title="ForgeAI Chat Runner",
        )
    )
    history: list[dict[str, str]] = []
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        turn = runtime.answer(q, history=history)
        console.print(f"\n[bold cyan]Agent>[/bold cyan] {turn.answer}")
        if turn.retrieved_sources:
            console.print(f"[dim]Retrieved: {', '.join(turn.retrieved_sources)}[/dim]")
        if turn.tool_calls:
            console.print(f"[dim]Tools used: {[tc['tool'] for tc in turn.tool_calls]}[/dim]")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": turn.answer})


def _cmd_eval(args: argparse.Namespace) -> None:
    agent_def = AgentDefinition.model_validate_json(Path(args.agent).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(x) for x in json.loads(Path(args.evals).read_text(encoding="utf-8"))]
    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model, base_url=args.base_url))
    runtime = ForgeAgentRuntime(agent_def, args.docs, llm)
    verdicts, sc = evaluate_agent(runtime, cases, llm, iteration=0, label="manual_eval")
    console.print_json(sc.model_dump_json())
    if args.out:
        Path(args.out).write_text(json.dumps([v.model_dump() for v in verdicts], indent=2), encoding="utf-8")


def _cmd_regress(args: argparse.Namespace) -> None:
    res = run_regression_check(
        agent_path=args.agent,
        new_docs_dir=args.docs,
        eval_set_path=args.evals,
        baseline_verdicts_path=args.baseline_verdicts,
        llm_config=LLMConfig(provider=args.provider, model=args.model, base_url=args.base_url),
        output_path=args.out,
    )
    console.print_json(json.dumps(res, indent=2))


def _cmd_ui(_args: argparse.Namespace) -> None:
    ui_path = Path(__file__).resolve().parent / "ui.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)], check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgeai", description="ForgeAI — Autonomous Agent Factory")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_llm_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--provider", default="ollama", help="ollama | openai_compat")
        p.add_argument("--model", default="qwen2.5:3b", help="Model name")
        p.add_argument("--base-url", default="http://127.0.0.1:11434", help="Model API base URL")

    p_build = sub.add_parser("build", help="Run ForgeAI factory end-to-end")
    p_build.add_argument("--brief", required=True, help="One-paragraph brief text or path to .txt file")
    p_build.add_argument("--docs", required=True, help="Path to documents folder")
    p_build.add_argument("--out", required=True, help="Output directory for artifacts")
    p_build.add_argument("--unattended", action="store_true", help="Run unattended with no interactive prompts")
    p_build.add_argument("--answers", help="Optional JSON list of answers to intake questions")
    p_build.add_argument("--checkpoint", action="store_true", help="Pause for human approval after requirements")
    p_build.add_argument("--no-tournament", action="store_true", help="Skip prompt tournament stretch goal")
    p_build.add_argument("--max-iters", type=int, default=3, help="Max critic-optimizer iterations (default 3)")
    p_build.add_argument("--min-evals", type=int, default=22, help="Minimum eval cases to generate (>=20)")
    p_build.add_argument("--max-tokens", type=int, default=180000, help="Token budget cap")
    p_build.add_argument("--max-seconds", type=float, default=1800.0, help="Wall-clock budget cap in seconds")
    add_llm_args(p_build)

    p_chat = sub.add_parser("chat", help="Run generic interactive chat runner on any built agent")
    p_chat.add_argument("--agent", required=True, help="Path to agent_definition.json")
    p_chat.add_argument("--docs", required=True, help="Path to documents folder")
    add_llm_args(p_chat)

    p_eval = sub.add_parser("eval", help="Evaluate an agent definition against an eval set")
    p_eval.add_argument("--agent", required=True)
    p_eval.add_argument("--docs", required=True)
    p_eval.add_argument("--evals", required=True)
    p_eval.add_argument("--out")
    add_llm_args(p_eval)

    p_reg = sub.add_parser("regress", help="Re-run old evals after documents change")
    p_reg.add_argument("--agent", required=True)
    p_reg.add_argument("--docs", required=True)
    p_reg.add_argument("--evals", required=True)
    p_reg.add_argument("--baseline-verdicts")
    p_reg.add_argument("--out")
    add_llm_args(p_reg)

    sub.add_parser("ui", help="Launch the Streamlit Web UI")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "build":
        _cmd_build(args)
    elif args.command == "chat":
        _cmd_chat(args)
    elif args.command == "eval":
        _cmd_eval(args)
    elif args.command == "regress":
        _cmd_regress(args)
    elif args.command == "ui":
        _cmd_ui(args)


if __name__ == "__main__":
    main()
