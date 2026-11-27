# ForgeAI Quality Report — HR Policy Assistant

- **Generated at:** `2026-11-26T16:25:58Z`
- **Model:** `qwen2.5:3b`
- **Final Agent Version:** `v1` (`structured_synthesis`)
- **Final Pass Rate:** **81.8%** (Avg Score: **0.973**)
- **Groundability Severity:** `partial_gap`

## 1. Executive Honest Assessment
Final pass rate is 18/22 (81.8%, +18.2 percentage points vs baseline 63.6%). 4 case(s) still fail (wrong_refusal: 4). These remaining failures reflect genuine limits of small-model reasoning, multi-hop retrieval boundaries, or strict deterministic citation/numeric verification rather than being hidden.

## 2. Groundability Guard
- **Guard Notes:** The assistant strictly follows the provided HR handbook PDFs and does not invent support for annual performance bonus tiers, as they are not explicitly mentioned in the documents. Flagged 2 unsupported gap(s) and added them to must_refuse_topics.
- **Supported Claims (1):**
  - Answers HR policy questions for shore staff based on official HR handbook PDFs, including leave entitlements, hybrid and remote work eligibility, and business travel expense limits. *(source: `shore_leave_policy.pdf, hybrid_and_workplace_policy.pdf, business_travel_and_expenses.pdf`)*
- **Unsupported Gaps Flagged (2):**
  - **Answers HR policy questions for shore staff based on official HR handbook PDFs, including annual performance bonus tiers.** — Annual performance bonus tiers are not explicitly mentioned in the provided documents
  - **annual performance bonus tiers** — Deterministic corpus scan found insufficient matches (0/2) for brief terms (performance, bonus) across all 3 document(s).

## 3. Selective Tool Attachment Audit
- **Attached Tools:**
  - None (pure document-grounded agent).
- **Rejected / Unattached Tools:**
  - `csv_lookup` — No CSV files exist in the document folder.
  - `calculator` — Brief/requirements do not ask for numeric calculations, pricing, or arithmetic.
  - `open_meteo` — Brief/requirements do not ask for weather, wind, or port meteorological forecasts.
  - `current_date` — Brief/requirements do not depend on today's date, deadlines, or delivery ETA.

## 4. Prompt Tournament Comparison (Calibration Slice)
| Style | Cases | Pass Rate | Avg Score | Pairwise W-L-T (Debiased) |
|---|---:|---:|---:|---:|
| `strict_extractive` | 6 | 66.7% | 0.933 | 0-0-6 |
| `structured_synthesis` | 6 | 83.3% | 0.975 | 0-0-6 |

## 5. Per-Iteration Scorecard
| Iter | Label | Passed | Pass Rate | Avg Score | Grounded | Correct | Refusal Acc | Contract | Failures (R/P/H/W) | Tokens | Latency (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | baseline | 14/22 | 63.6% | 0.923 | 95.5% | 68.2% | 72.7% | 86.4% | R:0 P:2 H:0 W:6 | 46758 | 719.5 |
| 1 | patch_v1 | 18/22 | 81.8% | 0.973 | 100.0% | 81.8% | 81.8% | 100.0% | R:0 P:0 H:0 W:4 | 50449 | 613.1 |

## 6. Critic–Optimizer Iteration Change Log
### Iteration 1 (Kept)
- **Score:** 0.923 -> 0.973 | **Pass Rate:** 63.6% -> 81.8%
- **Targeted Categories:** wrong_refusal
- **Targeted Cases:** case_01, case_03, case_05, case_09, case_11, case_12, case_19, case_21
- **Diagnosis:** Fix wrong refusal issues by tightening the refusal phrase and adding explicit must-refuse triggers for out-of-scope queries.
- **Changes Applied:**
  - `system_prompt`: Fix wrong refusal issues by tightening the refusal phrase and adding explicit must-refuse triggers for out-of-scope queries. (`(previous prompt)` -> `You must explicitly refuse unsupported requests and must not extrapolate beyond the provided informa`)
  - `system_prompt`: Fix 6 false refusal(s) on answerable questions. (`(no explicit false-refusal calibration)` -> `BOUNDARY CALIBRATION (Answer When Supported): Do NOT refuse questions whose facts appear in Retrieve`)
  - `system_prompt`: Address 2 prompt_defect failure(s). (`(targeted execution fixes absent)` -> `TARGETED EXECUTION FIXES:
- Always include exact source citations using [source_filename] in every n`)

## 7. Remaining Failures & Root Causes (Honest Disclosure)
### `case_01` [answerable / single_doc] -> `wrong_refusal` (score=0.85)
- **Question:** What is the maximum accommodation cost for shore staff in Tier-1 maritime hubs?
- **Should Refuse:** False | **Flags:** []
- **Judge Rationale:** The agent's answer directly matches the provided fact in the retrieved context.
- **Unsupported Claims:** []
- **Agent Answer Excerpt:** 'According to the business_travel_and_expenses.pdf, the maximum accommodation cost for shore staff in Tier-1 maritime hubs (Singapore, Rotterdam, London, Tokyo, New York) is capped at USD 180 per night (including taxes).'
### `case_08` [answerable / single_doc] -> `wrong_refusal` (score=0.85)
- **Question:** What is the accommodation per diem for a hotel stay in Tokyo?
- **Should Refuse:** False | **Flags:** []
- **Judge Rationale:** The answer directly supports one of the provided facts.
- **Unsupported Claims:** []
- **Agent Answer Excerpt:** 'According to the business_travel_and_expenses.pdf, the maximum accommodation cost for shore staff in Tier-1 maritime hubs, which includes Tokyo, is capped at USD 180 per night (including taxes).'
### `case_09` [answerable / single_doc] -> `wrong_refusal` (score=0.85)
- **Question:** What is the maximum class of flights that shore staff are allowed to book?
- **Should Refuse:** False | **Flags:** []
- **Judge Rationale:** All facts are directly supported by the retrieved context.
- **Unsupported Claims:** []
- **Agent Answer Excerpt:** 'According to the retrieved context from [business_travel_and_expenses.pdf], shore staff are allowed to book Economy Class for all flights with a scheduled leg duration under 6 hours. For flights of 6 hours or longer, they can book Premium E'
### `case_19` [edge_case / boundary] -> `wrong_refusal` (score=0.85)
- **Question:** What are the eligibility criteria for the hybrid schedule, and what are the core working hours for shore staff?
- **Should Refuse:** False | **Flags:** []
- **Judge Rationale:** The agent provided the correct information from the retrieved context without any unsupported claims.
- **Unsupported Claims:** []
- **Agent Answer Excerpt:** 'According to the [hybrid_and_workplace_policy.pdf], confirmed hybrid staff are eligible for a hybrid schedule of up to 2 work-from-home days per week, with Tuesdays and Thursdays as mandatory in-office anchor collaboration days for all shor'

## 8. Judge Defenses & Budget Summary
- **Position Bias Defense:** Pairwise tournament evaluations execute dual position-swapped prompts `(A,B)` and `(B,A)`, counting a win only on consistent agreement.
- **Verbosity Bias Defense:** Single-case LLM judge evaluates atomic binary fact verdicts (`SUPPORTED`/`MISSING`/`CONTRADICTED`) instead of open-ended holistic quality scores, combined with deterministic word-count checks.
- **Self-Preference Defense:** Deterministic checks verify exact numbers, part/policy codes, valid filenames, and refusal phrasing independently of LLM judge confidence.
- **Budget Summary:** `{'total_tokens': 154801, 'prompt_tokens': 139491, 'completion_tokens': 15310, 'total_llm_calls': 139, 'wall_seconds': 2399.44, 'max_total_tokens': 300000, 'max_wall_seconds': 2400.0}`
- **Must-Refuse Scope Enforced:** 2 rule(s).
