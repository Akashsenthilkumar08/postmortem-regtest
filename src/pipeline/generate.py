from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from typing import Literal

from src.clients.gemini_client import GeminiTestGeneratorClient
from src.config import DATA_DIR, Settings, ensure_directories, get_settings
from src.schemas import (
    ExtractionOutput,
    GeneratedTestRecord,
    GenerationOutput,
    IngestionOutput,
    RetrievalOutput,
)


def _validate_pytest_syntax(code: str) -> tuple[bool, str | None]:
    if not code.strip():
        return False, "Generated test code is empty."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError in generated test: {exc}"

    has_test_fn = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in tree.body
    )
    if not has_test_fn:
        return False, "Generated code contains no top-level `test_*` function."
    return True, None


def generate_tests(
    modes: list[Literal["sie", "baseline"]],
    settings: Settings | None = None,
) -> GenerationOutput:
    """Stage 4: Generate minimal public-API pytest regression tests with Gemini."""
    ensure_directories()
    settings = settings or get_settings()

    ingested = IngestionOutput.model_validate_json(
        (DATA_DIR / "ingested_issues.json").read_text(encoding="utf-8")
    )
    extracted = ExtractionOutput.model_validate_json(
        (DATA_DIR / "extracted_issues.json").read_text(encoding="utf-8")
    )
    issue_map = {i.issue_number: i for i in ingested.issues}
    extract_map = {r.issue_number: r for r in extracted.records}

    gemini: GeminiTestGeneratorClient | None = None
    all_records: list[GeneratedTestRecord] = []

    for mode in modes:
        retrieved_path = DATA_DIR / f"retrieved_{mode}.json"
        if not retrieved_path.exists():
            continue
        retrieved = RetrievalOutput.model_validate_json(retrieved_path.read_text(encoding="utf-8"))

        for ret_rec in retrieved.records:
            num = ret_rec.issue_number
            test_rel_path = f"tests/regression/test_issue_{num}.py"
            ext_rec = extract_map.get(num)
            issue = issue_map.get(num)

            if not issue or not ext_rec:
                all_records.append(
                    GeneratedTestRecord(
                        issue_number=num,
                        retrieval_mode=mode,
                        status="rejected",
                        reason="Missing upstream ingested or extracted record.",
                        test_file_path=test_rel_path,
                    )
                )
                continue

            if ext_rec.status != "extracted" or ext_rec.extracted is None:
                all_records.append(
                    GeneratedTestRecord(
                        issue_number=num,
                        retrieval_mode=mode,
                        status="unsure" if ext_rec.status == "unsure" else "rejected",
                        reason=f"Upstream extraction {ext_rec.status}: {ext_rec.reason}",
                        test_file_path=test_rel_path,
                    )
                )
                continue

            if ret_rec.status != "retrieved" or not ret_rec.candidates:
                all_records.append(
                    GeneratedTestRecord(
                        issue_number=num,
                        retrieval_mode=mode,
                        status="unsure",
                        reason=f"Upstream retrieval unsure: {ret_rec.reason}",
                        test_file_path=test_rel_path,
                    )
                )
                continue

            if gemini is None:
                gemini = GeminiTestGeneratorClient(settings=settings)

            gen = gemini.generate_regression_test(
                issue=issue,
                extracted=ext_rec.extracted,
                chunks=ret_rec.candidates,
            )

            if gen.get("unsure"):
                all_records.append(
                    GeneratedTestRecord(
                        issue_number=num,
                        retrieval_mode=mode,
                        status="unsure",
                        reason=gen.get("reason") or "LLM marked test generation unsure.",
                        test_file_path=test_rel_path,
                        test_code=gen.get("test_code") or "",
                        imports_used=gen.get("imports_used") or [],
                    )
                )
                continue

            test_code = gen.get("test_code") or ""
            valid_syntax, syntax_err = _validate_pytest_syntax(test_code)
            if not valid_syntax:
                all_records.append(
                    GeneratedTestRecord(
                        issue_number=num,
                        retrieval_mode=mode,
                        status="rejected",
                        reason=syntax_err,
                        test_file_path=test_rel_path,
                        test_code=test_code,
                        imports_used=gen.get("imports_used") or [],
                    )
                )
                continue

            all_records.append(
                GeneratedTestRecord(
                    issue_number=num,
                    retrieval_mode=mode,
                    status="generated",
                    reason=None,
                    test_file_path=test_rel_path,
                    test_code=test_code,
                    imports_used=gen.get("imports_used") or [],
                )
            )

    output = GenerationOutput(
        repo=ingested.repo,
        generated_at=datetime.now(timezone.utc).isoformat(),
        records=all_records,
    )
    (DATA_DIR / "generated_tests.json").write_text(output.model_dump_json(indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Generate pytest regression tests with Gemini.")
    parser.add_argument("--mode", choices=["sie", "baseline", "both"], default="both")
    args = parser.parse_args()

    modes: list[Literal["sie", "baseline"]] = ["sie", "baseline"] if args.mode == "both" else [args.mode]
    res = generate_tests(modes=modes)
    print(f"Generated {len(res.records)} test records -> data/generated_tests.json")


if __name__ == "__main__":
    main()
