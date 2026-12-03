from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.config import DATA_DIR, Settings, ensure_directories, get_settings
from src.guardrails.sandbox import GitWorktreeManager, run_guarded_command
from src.schemas import (
    CheckResult,
    GenerationOutput,
    IngestedIssue,
    IngestionOutput,
    VerificationChecks,
    VerificationOutput,
    VerificationRecord,
)

ENV_ERROR_MARKERS = (
    "ModuleNotFoundError",
    "pydantic_core",
    "INTERNALERROR",
    "fixture '",
)


def _summarize_output(stdout: str, stderr: str, max_len: int = 400) -> str:
    combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
    if len(combined) <= max_len:
        return combined or "(no output)"
    return combined[-max_len:]


def _write_test_in_worktree(worktree_path: Path, rel_path: str, test_code: str) -> Path:
    dest = worktree_path / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    init_file = dest.parent / "__init__.py"
    if not init_file.exists():
        init_file.write_text("", encoding="utf-8")
    dest.write_text(test_code, encoding="utf-8")
    return dest


def _verify_single_test(
    issue: IngestedIssue,
    mode: Literal["sie", "baseline"],
    test_rel_path: str,
    test_code: str,
    wt_manager: GitWorktreeManager,
    settings: Settings,
) -> VerificationRecord:
    buggy_wt = wt_manager.create_worktree(
        issue_number=issue.issue_number,
        commit_sha=issue.buggy_commit_sha,
        label=f"{mode}_buggy",
        stage="verify",
    )
    fix_wt = wt_manager.create_worktree(
        issue_number=issue.issue_number,
        commit_sha=issue.fix_commit_sha,
        label=f"{mode}_fix",
        stage="verify",
    )

    checks = VerificationChecks()
    try:
        # 1. Run new regression test on buggy commit -> MUST FAIL
        _write_test_in_worktree(buggy_wt, test_rel_path, test_code)
        buggy_proc = run_guarded_command(
            cmd=["pytest", test_rel_path, "-q"],
            cwd=buggy_wt,
            stage="verify",
            issue_number=issue.issue_number,
            timeout=settings.pytest_timeout_seconds,
        )
        buggy_summary = _summarize_output(buggy_proc.stdout, buggy_proc.stderr)
        buggy_failed = buggy_proc.returncode != 0
        checks.buggy_commit_fails = CheckResult(
            passed_check=buggy_failed,
            exit_code=buggy_proc.returncode,
            summary=buggy_summary,
        )

        if not buggy_failed:
            return VerificationRecord(
                issue_number=issue.issue_number,
                retrieval_mode=mode,
                status="unsure",
                reason="Generated test passed on the buggy commit and therefore does not reproduce the bug.",
                buggy_worktree=str(buggy_wt),
                fix_worktree=str(fix_wt),
                checks=checks,
            )

        if any(marker in buggy_summary for marker in ENV_ERROR_MARKERS) and buggy_proc.returncode >= 2:
            return VerificationRecord(
                issue_number=issue.issue_number,
                retrieval_mode=mode,
                status="unsure",
                reason=f"Buggy worktree failed due to environment/collection issue rather than test assertion: {buggy_summary}",
                buggy_worktree=str(buggy_wt),
                fix_worktree=str(fix_wt),
                checks=checks,
            )

        # 2. Run new regression test on fix commit -> MUST PASS
        _write_test_in_worktree(fix_wt, test_rel_path, test_code)
        fix_proc = run_guarded_command(
            cmd=["pytest", test_rel_path, "-q"],
            cwd=fix_wt,
            stage="verify",
            issue_number=issue.issue_number,
            timeout=settings.pytest_timeout_seconds,
        )
        fix_summary = _summarize_output(fix_proc.stdout, fix_proc.stderr)
        fix_passed = fix_proc.returncode == 0
        checks.fix_commit_passes = CheckResult(
            passed_check=fix_passed,
            exit_code=fix_proc.returncode,
            summary=fix_summary,
        )

        if not fix_passed:
            return VerificationRecord(
                issue_number=issue.issue_number,
                retrieval_mode=mode,
                status="rejected",
                reason=f"Generated test failed on the fix commit: {fix_summary}",
                buggy_worktree=str(buggy_wt),
                fix_worktree=str(fix_wt),
                checks=checks,
            )

        # 3. Run full existing test suite on fix commit -> MUST PASS
        suite_proc = run_guarded_command(
            cmd=["pytest", "-q"],
            cwd=fix_wt,
            stage="verify",
            issue_number=issue.issue_number,
            timeout=settings.pytest_timeout_seconds,
        )
        suite_summary = _summarize_output(suite_proc.stdout, suite_proc.stderr)
        suite_passed = suite_proc.returncode == 0
        checks.full_suite_on_fix = CheckResult(
            passed_check=suite_passed,
            exit_code=suite_proc.returncode,
            summary=suite_summary,
        )

        if not suite_passed:
            return VerificationRecord(
                issue_number=issue.issue_number,
                retrieval_mode=mode,
                status="rejected",
                reason=f"Full test suite failed on the fix commit: {suite_summary}",
                buggy_worktree=str(buggy_wt),
                fix_worktree=str(fix_wt),
                checks=checks,
            )

        # 4. Create local branch & export .patch file for human approval
        branch_name, patch_path = wt_manager.create_local_branch_and_patch(
            worktree_path=fix_wt,
            issue_number=issue.issue_number,
            mode=mode,
            test_rel_path=test_rel_path,
            stage="verify",
        )
        return VerificationRecord(
            issue_number=issue.issue_number,
            retrieval_mode=mode,
            status="valid",
            reason=None,
            buggy_worktree=str(buggy_wt),
            fix_worktree=str(fix_wt),
            checks=checks,
            local_branch=branch_name,
            patch_file=str(patch_path),
        )
    finally:
        wt_manager.remove_worktree(buggy_wt, issue_number=issue.issue_number, stage="verify")
        wt_manager.remove_worktree(fix_wt, issue_number=issue.issue_number, stage="verify")


def verify_tests(
    modes: list[Literal["sie", "baseline"]],
    settings: Settings | None = None,
) -> VerificationOutput:
    """Stage 5: Verify generated tests against buggy and fix git worktrees."""
    ensure_directories()
    settings = settings or get_settings()

    ingested = IngestionOutput.model_validate_json(
        (DATA_DIR / "ingested_issues.json").read_text(encoding="utf-8")
    )
    generated = GenerationOutput.model_validate_json(
        (DATA_DIR / "generated_tests.json").read_text(encoding="utf-8")
    )
    issue_map = {i.issue_number: i for i in ingested.issues}
    wt_manager = GitWorktreeManager(ingested.repo)

    records: list[VerificationRecord] = []
    for gen_rec in generated.records:
        if gen_rec.retrieval_mode not in modes:
            continue

        issue = issue_map.get(gen_rec.issue_number)
        if not issue:
            records.append(
                VerificationRecord(
                    issue_number=gen_rec.issue_number,
                    retrieval_mode=gen_rec.retrieval_mode,
                    status="rejected",
                    reason="Missing ingested issue metadata for verification.",
                )
            )
            continue

        if gen_rec.status != "generated":
            records.append(
                VerificationRecord(
                    issue_number=gen_rec.issue_number,
                    retrieval_mode=gen_rec.retrieval_mode,
                    status="unsure" if gen_rec.status == "unsure" else "rejected",
                    reason=gen_rec.reason or f"Upstream generation ended with status '{gen_rec.status}'.",
                )
            )
            continue

        records.append(
            _verify_single_test(
                issue=issue,
                mode=gen_rec.retrieval_mode,
                test_rel_path=gen_rec.test_file_path,
                test_code=gen_rec.test_code,
                wt_manager=wt_manager,
                settings=settings,
            )
        )

    output = VerificationOutput(
        repo=ingested.repo,
        verified_at=datetime.now(timezone.utc).isoformat(),
        records=records,
    )
    (DATA_DIR / "verification_results.json").write_text(
        output.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Verify regression tests in git worktrees.")
    parser.add_argument("--mode", choices=["sie", "baseline", "both"], default="both")
    args = parser.parse_args()

    modes: list[Literal["sie", "baseline"]] = ["sie", "baseline"] if args.mode == "both" else [args.mode]
    res = verify_tests(modes=modes)
    valid_cnt = sum(1 for r in res.records if r.status == "valid")
    print(f"Verified {len(res.records)} tests ({valid_cnt} valid) -> data/verification_results.json")


if __name__ == "__main__":
    main()
