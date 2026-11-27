# ForgeAI — Autonomous Agent Factory

ForgeAI takes a one-paragraph brief and a folder of documents (`PDF`, `CSV`, `TXT`, `MD`, `JSON`) and autonomously builds, tests, diagnoses, and ships a working RAG + tool-using agent with an honest quality report.

## Core Capabilities

1. **Intake Interviewer (`forgeai/intake.py`)** — Inspects the document corpus, asks up to 5 clarifying questions (or runs unattended), and synthesizes a structured requirements document (`scope`, `audience`, `tone`, `must_answer_topics`, `must_refuse_topics`).
2. **Groundability Guard (`forgeai/intake.py`)** — Combines LLM analysis with a deterministic full-corpus scanner (`_scan_brief_gaps_against_corpus`) to flag unsupported brief requirements (e.g., *annual performance bonus tiers* when absent from HR docs) and push them into `must_refuse_topics`.
3. **Agent Generator & Selective Tool Guard (`forgeai/generator.py`, `forgeai/tools.py`)** — Produces a declarative `AgentDefinition` (`system_prompt`, `retrieval_config`, `selected_tools`, `output_contract`) and deterministically strips tools not justified by the brief and corpus (`csv_lookup`, `calculator`, `open_meteo`, `current_date`). Includes a 2-style **Prompt Tournament** (`strict_extractive` vs `structured_synthesis`) on a calibration slice.
4. **Batched Eval Generator (`forgeai/eval_gen.py`)** — Generates >= 20 grounded test cases (`answerable`, `out_of_scope`, `edge_case`) in small batches with per-batch schema validation, deduplication, and automatic retry/top-up.
5. **Hybrid Bias-Defended Judge (`forgeai/judge.py`)** — Evaluates each case with atomic binary fact verdicts (`SUPPORTED` / `MISSING` / `CONTRADICTED`), deterministic citation/number/token checks, and position-swapped pairwise comparison `(A,B)` / `(B,A)` in tournaments. Classifies failures into `retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`, or `infrastructure_error`.
6. **Critic–Optimizer Loop (`forgeai/critic.py`, `forgeai/pipeline.py`)** — Diagnoses failures and applies targeted surgical patches (max 3 iterations), keeping improvements and rolling back regressions, with full per-iteration change logs.
7. **Honest Reporting (`forgeai/reporter.py`)** — Outputs `report.md` and `report.json` with per-iteration scorecards, tool audit, groundability findings, and explicit disclosure of remaining failures.
8. **Generic Runtime, CLI & UI (`forgeai/runtime.py`, `forgeai/cli.py`, `forgeai/ui.py`)** — Loads any generated `agent_definition.json` for interactive CLI chat, regression checks, or Streamlit UI.

## Setup

Requires Python 3.11+ and a local [Ollama](https://ollama.com/) instance (default model: `qwen2.5:3b`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
ollama pull qwen2.5:3b
```

## Usage

### Run the Factory (CLI)

```bash
# Unattended run on any brief + document folder
forgeai build \
  --brief demos/demo1_hr_policy/brief.txt \
  --docs demos/demo1_hr_policy/docs \
  --out artifacts/my_agent \
  --unattended \
  --max-iters 3
```

### Chat with Any Generated Agent

```bash
forgeai chat \
  --agent demos/demo1_hr_policy/artifacts/agent_definition.json \
  --docs demos/demo1_hr_policy/docs
```

### Run Demos

```bash
python -u scripts/run_demos.py --demo demo1_hr_policy --max-iters 3
python -u scripts/run_demos.py --demo demo2_ship_spares --max-iters 3
```

### Launch Streamlit UI

```bash
forgeai ui
```

### Run Tests

```bash
.venv/bin/pytest -v tests
```

All **26 unit and end-to-end tests** in `tests/` cover ingestion/retrieval, deterministic groundability and tool guards, judge bias defenses, LLM timeout/JSON retries, infrastructure failure classification, critic targeting, and full pipeline execution.

## Demo Results

### Demo 1 — Shore Staff HR Policy Assistant (`demos/demo1_hr_policy/`)
- **Documents:** `shore_leave_policy.pdf`, `hybrid_and_workplace_policy.pdf`, `business_travel_and_expenses.pdf`
- **Groundability Guard:** Flagged `partial_gap` — caught unsupported requirement *"annual performance bonus tiers"* and added it to `must_refuse_topics`.
- **Tools Attached:** None (all 4 registry tools deterministically rejected).
- **Eval Set:** 22 generated cases.
- **Optimization:**
  - Iter 0 (`baseline`): `14/22` (**63.6%**, avg score `0.923`, failures: `wrong_refusal: 6`, `prompt_defect: 2`)
  - Iter 1 (`patch_v1`): `18/22` (**81.8%**, avg score `0.973`, failures: `wrong_refusal: 4`)
- **Artifacts:** `demos/demo1_hr_policy/artifacts/` (`requirements.md`, `requirements.json`, `agent_definition.json`, `eval_set.json`, `iterations.json`, `scorecards.json`, `verdicts_iter_0.json`, `verdicts_iter_1.json`, `report.md`, `report.json`).

### Demo 2 — Ship-Spares Procurement Assistant (`demos/demo2_ship_spares/`)
- **Documents:** `spares_catalogue.csv`, `nordic_marine_supplier_terms.pdf`, `asia_pacific_spares_guide.pdf`
- **Artifacts:** `demos/demo2_ship_spares/artifacts/` (currently includes `inventory.json`, `requirements.md`, `requirements.json`, `agent_v0_initial.json`, and 23 generated cases in `eval_set.json`; run `scripts/run_demos.py --demo demo2_ship_spares --max-iters 3` to regenerate full evaluation and optimization artifacts).

## Repository Structure

```text
forgeai/          Core package (intake, ingestion, retrieval, tools, generator, eval_gen, judge, critic, reporter, runtime, pipeline, cli, ui)
prompts/          Versioned prompt templates for all stages and demo document synthesis
scripts/          Demo document generator and demo runner scripts
demos/            Demo 1 (HR Policy) and Demo 2 (Ship Spares) briefs, docs, and artifacts
tests/            26 pytest tests
```
