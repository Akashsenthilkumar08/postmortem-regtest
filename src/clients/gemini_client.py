from __future__ import annotations

import json
from typing import Any
from google import genai
from google.genai import types

from src.config import Settings, get_settings
from src.schemas import CodeChunk, ExtractedFields, IngestedIssue


class GeminiTestGeneratorClient:
    """Wrapper around the Gemini API (`google-genai`) for regression test synthesis."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key or self.settings.gemini_api_key == "MY_GEMINI_API_KEY":
            raise RuntimeError("GEMINI_API_KEY must be configured in .env.")
        self.client = genai.Client(api_key=self.settings.gemini_api_key)

    def generate_regression_test(
        self,
        issue: IngestedIssue,
        extracted: ExtractedFields,
        chunks: list[CodeChunk],
    ) -> dict[str, Any]:
        """Generate a minimal pytest regression test reproducing the extracted bug."""
        code_context = "\n\n".join(
            f"# {c.file_path} :: {c.symbol_name} (lines {c.start_line}-{c.end_line}, score={c.score:.3f})\n{c.code}"
            for c in chunks
        )

        prompt = f"""You are writing a minimal pytest regression test for {self.settings.target_repo} (issue #{issue.issue_number}).

Requirements:
1. Import ONLY from the public API of the repository wherever possible (avoid private `_internal` imports unless the issue itself explicitly relies on them).
2. Assert the expected behaviour described in the issue so that the test FAILS on the buggy commit and PASSES on the fixed commit.
3. Do NOT depend on internal implementation details introduced by the fix diff.
4. Keep the test minimal, self-contained, and deterministic (no network calls, no sleeping).
5. If the context is ambiguous or insufficient to write a reliable reproducing test, set "unsure": true and explain why in "reason".

Issue Title: {issue.title}
Symptom: {extracted.symptom}
Affected Components: {extracted.affected_component}
Trigger Conditions: {extracted.trigger_conditions}
Expected Behaviour: {extracted.expected_vs_actual.expected}
Actual Buggy Behaviour: {extracted.expected_vs_actual.actual}

Retrieved Code Context (from buggy commit {issue.buggy_commit_sha}):
{code_context}

Fix Diff (reference only - do not couple test assertions to internal diff details):
{issue.fix_diff[:6000]}
"""

        response_schema = {
            "type": "OBJECT",
            "required": ["unsure", "reason", "test_code", "imports_used"],
            "properties": {
                "unsure": {"type": "BOOLEAN"},
                "reason": {"type": "STRING"},
                "test_code": {"type": "STRING"},
                "imports_used": {"type": "ARRAY", "items": {"type": "STRING"}},
            },
        }

        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        return json.loads(response.text)
