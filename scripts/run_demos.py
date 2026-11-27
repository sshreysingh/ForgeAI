"""Run ForgeAI end-to-end on Demo 1 and/or Demo 2 with local Ollama qwen2.5:3b."""

from __future__ import annotations

import argparse
from pathlib import Path

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.pipeline import run_factory


def run_demo(name: str, model: str = "qwen2.5:3b", max_iters: int = 3) -> None:
    root = Path(__file__).resolve().parent.parent / "demos" / name
    brief = (root / "brief.txt").read_text(encoding="utf-8").strip()
    docs_dir = root / "docs"
    out_dir = root / "artifacts"

    print(f"\n================ RUNNING {name} ================")
    report = run_factory(
        brief=brief,
        docs_dir=docs_dir,
        output_dir=out_dir,
        llm_config=LLMConfig(provider="ollama", model=model),
        budget_config=BudgetConfig(
            max_iterations=max_iters,
            max_total_tokens=300_000,
            max_wall_seconds=2400.0,
        ),
        unattended=True,
        enable_tournament=True,
        min_eval_cases=22,
    )
    print(f"Completed {name}: final pass_rate={report.final_pass_rate:.1%}, avg_score={report.final_avg_score:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=["demo1_hr_policy", "demo2_ship_spares", "both"], default="both")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--max-iters", type=int, default=3)
    args = parser.parse_args()

    if args.demo in {"demo1_hr_policy", "both"}:
        run_demo("demo1_hr_policy", model=args.model, max_iters=args.max_iters)
    if args.demo in {"demo2_ship_spares", "both"}:
        run_demo("demo2_ship_spares", model=args.model, max_iters=args.max_iters)
