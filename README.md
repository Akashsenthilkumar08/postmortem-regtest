Workflow: A maintainer reads a closed bug report, identifies the root cause in code, writes a pytest regression test reproducing the issue, and manually verifies it fails before the fix commit and passes after.
Input: GitHub issues and fix commits from pydantic/pydantic; text, code diffs
Action: generates and verifies pytest regression tests; proposes a patch for human approval
Proof: each test fails on the buggy commit and passes on the fix commit; results in report/

Superlinked has permission to republish this project as an example.

# Postmortem-to-Regression-Test Agent

An automated, guardrail-enforced Python agent that converts historical GitHub bug reports from `pydantic/pydantic` into verified `pytest` regression tests (fail-before-fix, pass-after-fix, full-suite safe) and emits human-reviewable `.patch` files.

## Architecture & Pipeline

1. **Ingest (`src/pipeline/ingest.py`)**: Fetches closed GitHub issues, comments, linked fix PR/commit SHAs, parent (`buggy`) commit SHAs, and unified fix diffs into `data/ingested_issues.json`.
2. **Extract (`src/pipeline/extract.py`)**: Uses Superlinked SIE structured extraction + `jsonschema` validation to extract `symptom`, `affected_component`, `trigger_conditions`, and `expected_vs_actual`. Low-confidence or malformed records are marked `unsure` or `rejected`.
3. **Retrieve (`src/pipeline/retrieve.py`)**: Spawns a detached `git worktree` at `buggy_commit_sha`, AST-chunks Python modules by function/class, and ranks relevant code locations using either **SIE (`encode` + `rerank`)** or a **plain keyword/grep baseline** for evaluation comparison.
4. **Generate (`src/pipeline/generate.py`)**: Calls Gemini (`google-genai`) with extracted postmortem fields, retrieved code chunks, and the fix diff to generate a minimal public-API `pytest` test.
5. **Verify (`src/pipeline/verify.py`)**: Spawns isolated `git worktree` checkouts for both `buggy_commit_sha` and `fix_commit_sha`. A test is marked `valid` only if it **fails on buggy**, **passes on fix**, and **passes the existing test suite on fix**. Tests that pass on buggy or hit inconclusive setup errors are marked `unsure` with a reason; failures on fix are marked `rejected`. Valid tests produce a local branch and a `.patch` file in `patches/`.
6. **Guardrails (`src/guardrails/sandbox.py`)**: Every command passes a runtime guard check immediately before execution (executable allowlist, shell-injection rejection, no `git push`/remote/main mutations, sandboxed `cwd`), with every decision logged to `logs/audit.jsonl`.
7. **Report (`report.py`)**: Prints and exports (`report/metrics.json`, `report/summary.md`) an ablation table comparing SIE retrieval vs. the grep baseline.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your GITHUB_TOKEN, SIE_API_KEY, SIE_BASE_URL, and GEMINI_API_KEY
```

### Required: Verify SIE Cookbook Endpoints (`src/clients/sie_client.py`)

Per project constraints, no SIE endpoint paths or payload shapes have been guessed. Before running `make extract` or `make retrieve`, check the Superlinked SIE cookbook and fill in the `# TODO(SIE-cookbook)` sections in `src/clients/sie_client.py`:
- **Structured Extraction (`extract_structured`)**: endpoint URL path, auth header format, JSON schema payload field name, and response JSON parsing.
- **Embeddings (`encode_texts`)**: endpoint URL path, model identifier, input batch format, and embedding vector extraction.
- **Reranking (`rerank`)**: endpoint URL path, model identifier, query/documents payload fields, and relevance score parsing.

## Usage

Run stage by stage or end-to-end:

```bash
make ingest
make extract
make retrieve
make generate
make verify
make report

# Or run the full pipeline (both SIE and grep baseline):
make run-all
```
