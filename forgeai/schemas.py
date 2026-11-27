"""Pydantic schemas shared across all stages of ForgeAI."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    filename: str
    file_type: str
    char_count: int
    page_or_row_count: int
    headings_or_columns: list[str] = Field(default_factory=list)
    preview: str
    key_terms: list[str] = Field(default_factory=list)


class DocumentInventory(BaseModel):
    docs_dir: str
    total_files: int
    documents: list[DocumentSummary] = Field(default_factory=list)

    def to_prompt_text(self, max_preview_chars: int = 450) -> str:
        lines: list[str] = [f"Total files: {self.total_files}"]
        for doc in self.documents:
            meta = ", ".join(doc.headings_or_columns[:12]) or "none detected"
            preview = doc.preview[:max_preview_chars].replace("\n", " ")
            lines.append(
                f"- {doc.filename} ({doc.file_type}, {doc.page_or_row_count} pages/rows, "
                f"{doc.char_count} chars) | Sections/Cols: {meta} | Preview: {preview}"
            )
        return "\n".join(lines)


class GroundedClaim(BaseModel):
    claim: str
    evidence_source: str


class UnsupportedGap(BaseModel):
    claim: str
    reason: str


class GroundabilityReport(BaseModel):
    severity: Literal["clear", "partial_gap", "ungroundable"] = "clear"
    supported_claims: list[GroundedClaim] = Field(default_factory=list)
    unsupported_gaps: list[UnsupportedGap] = Field(default_factory=list)
    guard_notes: str = ""


class ClarifyingQA(BaseModel):
    question: str
    answer: str


class RequirementsDoc(BaseModel):
    brief: str
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    requested_capabilities: list[str] = Field(default_factory=list)
    clarifying_qa: list[ClarifyingQA] = Field(default_factory=list)
    groundability: GroundabilityReport = Field(default_factory=GroundabilityReport)


class RetrievalConfig(BaseModel):
    chunk_size: int = Field(default=550, ge=150, le=2000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    top_k: int = Field(default=5, ge=1, le=15)
    hybrid_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    min_score: float = Field(default=0.06, ge=0.0, le=0.9)
    enable_query_expansion: bool = False


class SelectedTool(BaseModel):
    name: str
    justification_quote: str


class OutputContract(BaseModel):
    require_citations: bool = True
    citation_format: str = "[source_filename]"
    refusal_phrase: str = "I cannot answer this based on the provided documents and tools."
    max_words: int = 220
    require_direct_answer_first: bool = True
    forbid_extrapolation: bool = True


class AgentDefinition(BaseModel):
    agent_name: str
    version: int = 0
    prompt_style: str = "strict_extractive"
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    selected_tools: list[SelectedTool] = Field(default_factory=list)
    rejected_tools: dict[str, str] = Field(default_factory=dict)
    output_contract: OutputContract = Field(default_factory=OutputContract)


class EvalCase(BaseModel):
    case_id: str
    question: str
    category: Literal["answerable", "out_of_scope", "edge_case"]
    subcategory: str = "single_doc"
    should_refuse: bool = False
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    expected_tool: str | None = None


class FactVerdict(BaseModel):
    fact: str
    status: Literal["SUPPORTED", "MISSING", "CONTRADICTED"]


FailureCategory = Literal[
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "infrastructure_error",
]


class JudgeVerdict(BaseModel):
    case_id: str
    question: str
    category: str
    subcategory: str
    should_refuse: bool
    agent_answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    grounded: bool
    correct: bool
    refusal_appropriate: bool
    contract_compliant: bool
    infra_error: bool = False
    passed: bool
    score: float
    failure_category: FailureCategory | None = None
    fact_verdicts: list[FactVerdict] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    deterministic_flags: list[str] = Field(default_factory=list)
    rationale: str = ""


class IterationScorecard(BaseModel):
    iteration: int
    label: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_score: float
    grounded_rate: float
    correct_rate: float
    refusal_accuracy: float
    contract_rate: float
    infra_error_cases: int = 0
    failure_counts: dict[str, int] = Field(default_factory=dict)
    tokens_used: int = 0
    latency_s: float = 0.0


class IterationLog(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    pass_rate_before: float
    pass_rate_after: float
    targeted_categories: list[str] = Field(default_factory=list)
    targeted_case_ids: list[str] = Field(default_factory=list)
    diagnosis: str = ""
    changes_applied: list[dict[str, Any]] = Field(default_factory=list)
    kept_patch: bool = True
    notes: str = ""


class TournamentCandidateResult(BaseModel):
    style: str
    calibration_cases: int
    pass_rate: float
    avg_score: float
    pairwise_wins: int = 0
    pairwise_losses: int = 0
    pairwise_ties: int = 0


class FactoryReport(BaseModel):
    agent_name: str
    model_used: str
    created_at: str
    groundability: GroundabilityReport
    selected_tools: list[SelectedTool]
    rejected_tools: dict[str, str]
    tournament_results: list[TournamentCandidateResult] = Field(default_factory=list)
    scorecards: list[IterationScorecard] = Field(default_factory=list)
    iteration_logs: list[IterationLog] = Field(default_factory=list)
    final_pass_rate: float
    final_avg_score: float
    remaining_failures: list[dict[str, Any]] = Field(default_factory=list)
    honest_assessment: str
    budget_summary: dict[str, Any] = Field(default_factory=dict)
