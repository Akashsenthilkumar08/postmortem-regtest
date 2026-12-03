from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

# JSON Schema validated via `jsonschema.validate` in Stage 2 (Extract)
EXTRACTION_JSON_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "symptom",
        "affected_component",
        "trigger_conditions",
        "expected_vs_actual",
        "confidence",
    ],
    "properties": {
        "symptom": {"type": "string", "minLength": 5},
        "affected_component": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
        },
        "trigger_conditions": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
        },
        "expected_vs_actual": {
            "type": "object",
            "additionalProperties": False,
            "required": ["expected", "actual"],
            "properties": {
                "expected": {"type": "string", "minLength": 3},
                "actual": {"type": "string", "minLength": 3},
            },
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


# ---------------------------------------------------------------------------
# Stage 1: Ingestion
# ---------------------------------------------------------------------------
class IssueComment(BaseModel):
    author: str
    body: str
    created_at: str


class IngestedIssue(BaseModel):
    issue_number: int
    issue_url: str
    title: str
    body: str
    comments: list[IssueComment] = Field(default_factory=list)
    fix_pr_number: Optional[int] = None
    fix_pr_url: Optional[str] = None
    fix_commit_sha: str
    buggy_commit_sha: str
    changed_files: list[str]
    fix_diff: str


class IngestionOutput(BaseModel):
    repo: str
    ingested_at: str
    issues: list[IngestedIssue]


# ---------------------------------------------------------------------------
# Stage 2: Extraction (SIE)
# ---------------------------------------------------------------------------
class ExpectedVsActual(BaseModel):
    expected: str
    actual: str


class ExtractedFields(BaseModel):
    symptom: str
    affected_component: list[str]
    trigger_conditions: list[str]
    expected_vs_actual: ExpectedVsActual


class ExtractionRecord(BaseModel):
    issue_number: int
    status: Literal["extracted", "unsure", "rejected"]
    reason: Optional[str] = None
    confidence: float = 0.0
    schema_valid: bool = False
    extracted: Optional[ExtractedFields] = None

    @model_validator(mode="after")
    def require_reason_unless_extracted(self) -> "ExtractionRecord":
        if self.status != "extracted" and not self.reason:
            raise ValueError("reason is required when extraction status is 'unsure' or 'rejected'")
        return self


class ExtractionOutput(BaseModel):
    repo: str
    extracted_at: str
    records: list[ExtractionRecord]


# ---------------------------------------------------------------------------
# Stage 3: Retrieval (SIE or Baseline Grep)
# ---------------------------------------------------------------------------
class CodeChunk(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: Literal["function", "class"]
    start_line: int
    end_line: int
    code: str
    score: float


class RetrievalRecord(BaseModel):
    issue_number: int
    mode: Literal["sie", "baseline"]
    status: Literal["retrieved", "unsure"]
    reason: Optional[str] = None
    buggy_commit_sha: str
    worktree_path: str
    total_chunks_indexed: int
    candidates: list[CodeChunk] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_reason_when_unsure(self) -> "RetrievalRecord":
        if self.status == "unsure" and not self.reason:
            raise ValueError("reason is required when retrieval status is 'unsure'")
        return self


class RetrievalOutput(BaseModel):
    repo: str
    mode: Literal["sie", "baseline"]
    retrieved_at: str
    records: list[RetrievalRecord]


# ---------------------------------------------------------------------------
# Stage 4: Test Generation (Gemini)
# ---------------------------------------------------------------------------
class GeneratedTestRecord(BaseModel):
    issue_number: int
    retrieval_mode: Literal["sie", "baseline"]
    status: Literal["generated", "unsure", "rejected"]
    reason: Optional[str] = None
    test_file_path: str
    test_code: str = ""
    imports_used: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_reason_unless_generated(self) -> "GeneratedTestRecord":
        if self.status != "generated" and not self.reason:
            raise ValueError("reason is required when generation status is 'unsure' or 'rejected'")
        return self


class GenerationOutput(BaseModel):
    repo: str
    generated_at: str
    records: list[GeneratedTestRecord]


# ---------------------------------------------------------------------------
# Stage 5: Verification
# ---------------------------------------------------------------------------
class CheckResult(BaseModel):
    passed_check: bool
    exit_code: int
    summary: str


class VerificationChecks(BaseModel):
    buggy_commit_fails: Optional[CheckResult] = None
    fix_commit_passes: Optional[CheckResult] = None
    full_suite_on_fix: Optional[CheckResult] = None


class VerificationRecord(BaseModel):
    issue_number: int
    retrieval_mode: Literal["sie", "baseline"]
    status: Literal["valid", "unsure", "rejected"]
    reason: Optional[str] = None
    buggy_worktree: Optional[str] = None
    fix_worktree: Optional[str] = None
    checks: VerificationChecks = Field(default_factory=VerificationChecks)
    local_branch: Optional[str] = None
    patch_file: Optional[str] = None

    @model_validator(mode="after")
    def require_reason_when_not_valid(self) -> "VerificationRecord":
        if self.status in ("unsure", "rejected") and not self.reason:
            raise ValueError("reason is required when verification status is 'unsure' or 'rejected'")
        return self


class VerificationOutput(BaseModel):
    repo: str
    verified_at: str
    records: list[VerificationRecord]


# ---------------------------------------------------------------------------
# Audit & Report
# ---------------------------------------------------------------------------
class AuditLogEntry(BaseModel):
    timestamp: str
    stage: str
    issue_number: Optional[int] = None
    command: list[str]
    cwd: str
    decision: Literal["allowed", "blocked"]
    exit_code: Optional[int] = None
    reason: str


class ModeMetrics(BaseModel):
    mode: Literal["sie", "baseline"]
    total_issues: int
    valid_tests: int
    rejected_count: int
    rejected_reasons: dict[str, int]
    unsure_count: int
    unsure_reasons: dict[str, int]


class EvaluationReport(BaseModel):
    repo: str
    generated_at: str
    modes: dict[str, ModeMetrics]
