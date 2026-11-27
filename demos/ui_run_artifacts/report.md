# ForgeAI Quality Report — HR Policy Assistant

- **Generated at:** `2026-11-27T05:05:48Z`
- **Model:** `qwen2.5:3b`
- **Final Agent Version:** `v0` (`strict_extractive`)
- **Final Pass Rate:** **0.0%** (Avg Score: **0.000**)
- **Groundability Severity:** `ungroundable`

## 1. Executive Honest Assessment
All 0 automated eval cases passed (0.0%). Caveat: automated evals run on a small open model (with deterministic checks + atomic LLM rubric) and may not capture every adversarial phrasing outside the generated test set.

## 2. Groundability Guard
- **Guard Notes:** The factory has constrained the scope to only support the topics and capabilities explicitly mentioned in the provided documents, ensuring that the assistant does not invent support for unsupported topics or capabilities. Flagged 6 unsupported gap(s) and added them to must_refuse_topics.
- **Supported Claims (0):**
- **Unsupported Gaps Flagged (6):**
  - **The assistant cannot handle situations where the documents are silent on certain aspects of HR policies.** — The assistant is designed to strictly follow what is explicitly supported in the provided documents, which includes addressing situations where the documents are silent on certain aspects of HR policies.
  - **The assistant can answer HR policy questions based on provided documents.** — Groundability guard could not verify cited source 'Document Inventory' in the document inventory or tool registry.
  - **The assistant can handle specific edge cases such as employees on probation or those with medical exemptions.** — Groundability guard could not verify cited source 'Document Inventory' in the document inventory or tool registry.
  - **The assistant can address situations where the documents are silent on certain aspects of HR policies.** — Groundability guard could not verify cited source 'Document Inventory' in the document inventory or tool registry.
  - **The assistant can maintain a concise and professional tone in responses.** — Groundability guard could not verify cited source 'Document Inventory' in the document inventory or tool registry.
  - **The assistant can address limitations or boundaries on types of HR policies it can address (e.g., only those related to shore staff).** — Groundability guard could not verify cited source 'Document Inventory' in the document inventory or tool registry.

## 3. Selective Tool Attachment Audit
- **Attached Tools:**
  - None (pure document-grounded agent).
- **Rejected / Unattached Tools:**
  - `csv_lookup` — Aborted due to ungroundable brief.
  - `calculator` — Aborted due to ungroundable brief.
  - `open_meteo` — Aborted due to ungroundable brief.
  - `current_date` — Aborted due to ungroundable brief.

## 5. Per-Iteration Scorecard
| Iter | Label | Passed | Pass Rate | Avg Score | Grounded | Correct | Refusal Acc | Contract | Failures (R/P/H/W) | Tokens | Latency (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | ungroundable_aborted | 0/0 | 0.0% | 0.000 | 100.0% | 0.0% | 100.0% | 100.0% | R:0 P:0 H:0 W:0 | 0 | 0.0 |

## 6. Critic–Optimizer Iteration Change Log
- No optimization patches required (target pass rate achieved at baseline or budget reached).

## 7. Remaining Failures & Root Causes (Honest Disclosure)
- 0 remaining failures on the generated evaluation set.

## 8. Judge Defenses & Budget Summary
- **Position Bias Defense:** Pairwise tournament evaluations execute dual position-swapped prompts `(A,B)` and `(B,A)`, counting a win only on consistent agreement.
- **Verbosity Bias Defense:** Single-case LLM judge evaluates atomic binary fact verdicts (`SUPPORTED`/`MISSING`/`CONTRADICTED`) instead of open-ended holistic quality scores, combined with deterministic word-count checks.
- **Self-Preference Defense:** Deterministic checks verify exact numbers, part/policy codes, valid filenames, and refusal phrasing independently of LLM judge confidence.
- **Budget Summary:** `{'aborted': 'ungroundable', 'total_tokens': 3174}`
- **Must-Refuse Scope Enforced:** 6 rule(s).
