from __future__ import annotations

import argparse
import ast
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.clients.sie_client import SIEClient
from src.config import DATA_DIR, Settings, ensure_directories, get_settings
from src.guardrails.sandbox import GitWorktreeManager
from src.schemas import (
    CodeChunk,
    ExtractedFields,
    ExtractionOutput,
    IngestionOutput,
    RetrievalOutput,
    RetrievalRecord,
)

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def chunk_python_package(worktree_path: Path, package_subdir: str) -> list[CodeChunk]:
    """Index Python source under `package_subdir` into function/class AST chunks."""
    pkg_root = worktree_path / package_subdir
    if not pkg_root.exists():
        return []

    chunks: list[CodeChunk] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel_path = py_file.relative_to(worktree_path).as_posix()
        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError):
            continue

        lines = source.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = node.end_lineno or node.lineno
                code = "\n".join(lines[node.lineno - 1 : end_line])
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{rel_path}::{node.name}:{node.lineno}-{end_line}",
                        file_path=rel_path,
                        symbol_name=node.name,
                        symbol_type="function",
                        start_line=node.lineno,
                        end_line=end_line,
                        code=code,
                        score=0.0,
                    )
                )
            elif isinstance(node, ast.ClassDef):
                end_line = node.end_lineno or node.lineno
                class_code = "\n".join(lines[node.lineno - 1 : end_line])
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{rel_path}::{node.name}:{node.lineno}-{end_line}",
                        file_path=rel_path,
                        symbol_name=node.name,
                        symbol_type="class",
                        start_line=node.lineno,
                        end_line=end_line,
                        code=class_code[:4000],
                        score=0.0,
                    )
                )
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        c_end = child.end_lineno or child.lineno
                        m_code = "\n".join(lines[child.lineno - 1 : c_end])
                        sym = f"{node.name}.{child.name}"
                        chunks.append(
                            CodeChunk(
                                chunk_id=f"{rel_path}::{sym}:{child.lineno}-{c_end}",
                                file_path=rel_path,
                                symbol_name=sym,
                                symbol_type="function",
                                start_line=child.lineno,
                                end_line=c_end,
                                code=m_code,
                                score=0.0,
                            )
                        )
    return chunks


def _build_query_text(extracted: ExtractedFields) -> str:
    return (
        f"Symptom: {extracted.symptom}\n"
        f"Affected components: {', '.join(extracted.affected_component)}\n"
        f"Triggers: {', '.join(extracted.trigger_conditions)}\n"
        f"Expected: {extracted.expected_vs_actual.expected}\n"
        f"Actual: {extracted.expected_vs_actual.actual}"
    )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_with_sie(
    chunks: list[CodeChunk],
    extracted: ExtractedFields,
    sie_client: SIEClient,
    top_k: int,
    min_score: float,
) -> tuple[list[CodeChunk], Literal["retrieved", "unsure"], str | None]:
    """Encode chunks and query via SIE embeddings, then rerank top candidates."""
    if not chunks:
        return [], "unsure", "No Python AST chunks found in package directory."

    query = _build_query_text(extracted)
    query_vec = sie_client.encode_texts([query])[0]

    chunk_texts = [f"{c.file_path} {c.symbol_name}\n{c.code[:2000]}" for c in chunks]
    chunk_vecs: list[list[float]] = []
    batch_size = 32
    for idx in range(0, len(chunk_texts), batch_size):
        chunk_vecs.extend(sie_client.encode_texts(chunk_texts[idx : idx + batch_size]))

    scored_indices = sorted(
        ((i, _cosine_similarity(query_vec, vec)) for i, vec in enumerate(chunk_vecs)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    shortlist_n = min(len(chunks), max(top_k * 3, 25))
    shortlist_idx = [i for i, _ in scored_indices[:shortlist_n]]
    shortlist_docs = [chunk_texts[i] for i in shortlist_idx]

    reranked = sie_client.rerank(query=query, documents=shortlist_docs, top_k=top_k)
    candidates: list[CodeChunk] = []
    for item in reranked[:top_k]:
        orig_chunk = chunks[shortlist_idx[int(item["index"])]]
        candidates.append(orig_chunk.model_copy(update={"score": float(item["score"])}))

    if not candidates or candidates[0].score < min_score:
        top_score = candidates[0].score if candidates else 0.0
        return (
            candidates,
            "unsure",
            f"SIE retrieval top score {top_score:.3f} below threshold {min_score:.3f}",
        )
    return candidates, "retrieved", None


def retrieve_with_baseline(
    chunks: list[CodeChunk],
    extracted: ExtractedFields,
    top_k: int,
    min_score: float,
) -> tuple[list[CodeChunk], Literal["retrieved", "unsure"], str | None]:
    """Baseline plain keyword/grep retrieval without SIE embeddings or reranking."""
    if not chunks:
        return [], "unsure", "No Python AST chunks found in package directory."

    query_text = _build_query_text(extracted)
    query_tokens = {t.lower() for t in TOKEN_RE.findall(query_text) if len(t) > 2}
    component_terms = [c.lower() for c in extracted.affected_component]

    if not query_tokens:
        return [], "unsure", "No searchable keyword tokens in extracted fields."

    scored: list[CodeChunk] = []
    for chunk in chunks:
        haystack = f"{chunk.file_path} {chunk.symbol_name}\n{chunk.code}".lower()
        chunk_tokens = set(TOKEN_RE.findall(haystack))
        overlap = len(query_tokens & chunk_tokens) / max(len(query_tokens), 1)
        exact_component_hits = sum(1 for term in component_terms if term in haystack)
        score = min(1.0, overlap + 0.25 * exact_component_hits)
        if score > 0.0:
            scored.append(chunk.model_copy(update={"score": round(score, 4)}))

    scored.sort(key=lambda c: c.score, reverse=True)
    candidates = scored[:top_k]

    if not candidates or candidates[0].score < min_score:
        top_score = candidates[0].score if candidates else 0.0
        return (
            candidates,
            "unsure",
            f"Baseline grep top score {top_score:.3f} below threshold {min_score:.3f}",
        )
    return candidates, "retrieved", None


def run_retrieval(mode: Literal["sie", "baseline"], settings: Settings | None = None) -> RetrievalOutput:
    ensure_directories()
    settings = settings or get_settings()

    ingested = IngestionOutput.model_validate_json(
        (DATA_DIR / "ingested_issues.json").read_text(encoding="utf-8")
    )
    extracted_out = ExtractionOutput.model_validate_json(
        (DATA_DIR / "extracted_issues.json").read_text(encoding="utf-8")
    )
    extraction_by_issue = {r.issue_number: r for r in extracted_out.records}

    wt_manager = GitWorktreeManager(ingested.repo)
    sie_client = SIEClient(settings=settings) if mode == "sie" else None

    records: list[RetrievalRecord] = []
    for issue in ingested.issues:
        ext_rec = extraction_by_issue.get(issue.issue_number)
        if not ext_rec or ext_rec.status != "extracted" or ext_rec.extracted is None:
            reason = ext_rec.reason if ext_rec and ext_rec.reason else "Upstream extraction did not succeed."
            records.append(
                RetrievalRecord(
                    issue_number=issue.issue_number,
                    mode=mode,
                    status="unsure",
                    reason=f"Skipped retrieval: {reason}",
                    buggy_commit_sha=issue.buggy_commit_sha,
                    worktree_path="",
                    total_chunks_indexed=0,
                    candidates=[],
                )
            )
            continue

        wt_path = wt_manager.create_worktree(
            issue_number=issue.issue_number,
            commit_sha=issue.buggy_commit_sha,
            label=f"retrieve_{mode}",
            stage="retrieve",
        )
        try:
            chunks = chunk_python_package(wt_path, settings.package_subdir)
            if mode == "sie":
                assert sie_client is not None
                candidates, status, reason = retrieve_with_sie(
                    chunks=chunks,
                    extracted=ext_rec.extracted,
                    sie_client=sie_client,
                    top_k=settings.top_k_chunks,
                    min_score=settings.min_retrieval_score,
                )
            else:
                candidates, status, reason = retrieve_with_baseline(
                    chunks=chunks,
                    extracted=ext_rec.extracted,
                    top_k=settings.top_k_chunks,
                    min_score=settings.min_retrieval_score,
                )

            records.append(
                RetrievalRecord(
                    issue_number=issue.issue_number,
                    mode=mode,
                    status=status,
                    reason=reason,
                    buggy_commit_sha=issue.buggy_commit_sha,
                    worktree_path=str(wt_path),
                    total_chunks_indexed=len(chunks),
                    candidates=candidates,
                )
            )
        finally:
            wt_manager.remove_worktree(wt_path, issue_number=issue.issue_number, stage="retrieve")

    output = RetrievalOutput(
        repo=ingested.repo,
        mode=mode,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        records=records,
    )
    out_file = DATA_DIR / f"retrieved_{mode}.json"
    out_file.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Code retrieval (SIE or grep baseline).")
    parser.add_argument("--mode", choices=["sie", "baseline", "both"], default="both")
    args = parser.parse_args()

    modes: list[Literal["sie", "baseline"]] = ["sie", "baseline"] if args.mode == "both" else [args.mode]
    for m in modes:
        res = run_retrieval(mode=m)
        print(f"Retrieval ({m}): {len(res.records)} issues -> data/retrieved_{m}.json")


if __name__ == "__main__":
    main()
