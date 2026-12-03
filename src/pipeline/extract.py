from __future__ import annotations

import argparse
from datetime import datetime, timezone
import jsonschema

from src.clients.sie_client import SIEClient
from src.config import DATA_DIR, Settings, ensure_directories, get_settings
from src.schemas import (
    EXTRACTION_JSON_SCHEMA,
    ExpectedVsActual,
    ExtractedFields,
    ExtractionOutput,
    ExtractionRecord,
    IngestedIssue,
    IngestionOutput,
)


def _format_issue_text(issue: IngestedIssue) -> str:
    comments_text = "\n\n".join(
        f"Comment by {c.author} ({c.created_at}):\n{c.body}" for c in issue.comments
    )
    return (
        f"Issue #{issue.issue_number}: {issue.title}\n\n"
        f"Description:\n{issue.body}\n\n"
        f"Comments:\n{comments_text}"
    ).strip()


def extract_issue(
    issue: IngestedIssue,
    sie_client: SIEClient,
    min_confidence: float,
) -> ExtractionRecord:
    """Stage 2: Extract structured postmortem fields with SIE and validate against JSON schema."""
    raw_text = _format_issue_text(issue)
    raw_result = sie_client.extract_structured(text=raw_text, schema=EXTRACTION_JSON_SCHEMA)

    try:
        jsonschema.validate(instance=raw_result, schema=EXTRACTION_JSON_SCHEMA)
    except jsonschema.ValidationError as exc:
        return ExtractionRecord(
            issue_number=issue.issue_number,
            status="rejected",
            reason=f"SIE extraction failed JSON schema validation: {exc.message}",
            confidence=float(raw_result.get("confidence", 0.0)) if isinstance(raw_result, dict) else 0.0,
            schema_valid=False,
            extracted=None,
        )

    confidence = float(raw_result["confidence"])
    fields = ExtractedFields(
        symptom=raw_result["symptom"],
        affected_component=raw_result["affected_component"],
        trigger_conditions=raw_result["trigger_conditions"],
        expected_vs_actual=ExpectedVsActual(**raw_result["expected_vs_actual"]),
    )

    if confidence < min_confidence:
        return ExtractionRecord(
            issue_number=issue.issue_number,
            status="unsure",
            reason=f"Extraction confidence {confidence:.2f} below threshold {min_confidence:.2f}",
            confidence=confidence,
            schema_valid=True,
            extracted=fields,
        )

    return ExtractionRecord(
        issue_number=issue.issue_number,
        status="extracted",
        reason=None,
        confidence=confidence,
        schema_valid=True,
        extracted=fields,
    )


def extract_all(settings: Settings | None = None) -> ExtractionOutput:
    ensure_directories()
    settings = settings or get_settings()
    ingested_path = DATA_DIR / "ingested_issues.json"
    ingested = IngestionOutput.model_validate_json(ingested_path.read_text(encoding="utf-8"))

    sie_client = SIEClient(settings=settings)
    records = [
        extract_issue(issue=issue, sie_client=sie_client, min_confidence=settings.min_extraction_confidence)
        for issue in ingested.issues
    ]

    output = ExtractionOutput(
        repo=ingested.repo,
        extracted_at=datetime.now(timezone.utc).isoformat(),
        records=records,
    )
    (DATA_DIR / "extracted_issues.json").write_text(output.model_dump_json(indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Extract structured postmortem fields via SIE.")
    parser.parse_args()
    result = extract_all()
    print(f"Processed {len(result.records)} extraction records -> data/extracted_issues.json")


if __name__ == "__main__":
    main()
