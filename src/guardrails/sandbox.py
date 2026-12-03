from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import (
    ALLOWED_EXECUTABLES,
    ALLOWED_GIT_SUBCOMMANDS,
    AUDIT_LOG_PATH,
    BLOCKED_GIT_SUBCOMMANDS,
    LOGS_DIR,
    PATCHES_DIR,
    REPO_CACHE_DIR,
    WORKTREES_DIR,
)
from src.schemas import AuditLogEntry

SHELL_METACHARS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r")


class GuardrailViolation(RuntimeError):
    """Raised when a command fails the pre-execution guard check."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_audit_event(
    stage: str,
    command: list[str],
    cwd: Path,
    decision: str,
    reason: str,
    issue_number: Optional[int] = None,
    exit_code: Optional[int] = None,
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    entry = AuditLogEntry(
        timestamp=_utc_now(),
        stage=stage,
        issue_number=issue_number,
        command=command,
        cwd=str(cwd),
        decision="allowed" if decision == "allowed" else "blocked",
        exit_code=exit_code,
        reason=reason,
    )
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(entry.model_dump_json() + "\n")


def _is_within_sandbox(path: Path, allow_repo_cache: bool = False) -> bool:
    resolved = path.resolve()
    worktrees_root = WORKTREES_DIR.resolve()
    if resolved == worktrees_root or resolved.is_relative_to(worktrees_root):
        return True
    if allow_repo_cache:
        cache_root = REPO_CACHE_DIR.resolve()
        if resolved == cache_root or resolved.is_relative_to(cache_root):
            return True
    return False


def check_command_guard(
    cmd: list[str],
    cwd: Path,
    allow_repo_cache: bool = False,
    allow_git_clone: bool = False,
) -> tuple[bool, str]:
    """Validate every command immediately before execution."""
    if not isinstance(cmd, list) or not cmd:
        return False, "Command must be a non-empty argument list (shell=False)."

    for arg in cmd:
        if not isinstance(arg, str):
            return False, "All command arguments must be strings."
        for bad in SHELL_METACHARS:
            if bad in arg:
                return False, f"Disallowed shell metacharacter '{bad}' in argument: {arg}"

    if not _is_within_sandbox(cwd, allow_repo_cache=allow_repo_cache):
        return False, f"Working directory outside sandbox: {cwd}"

    exe = Path(cmd[0]).name
    if exe not in ALLOWED_EXECUTABLES:
        return False, f"Executable '{exe}' is outside the command allowlist."

    if exe == "git":
        if len(cmd) < 2:
            return False, "Missing git subcommand."
        subcmd = cmd[1]
        if subcmd in BLOCKED_GIT_SUBCOMMANDS:
            return False, f"Git subcommand '{subcmd}' is explicitly blocked."
        if subcmd not in ALLOWED_GIT_SUBCOMMANDS:
            return False, f"Git subcommand '{subcmd}' is not in the allowlist."
        if subcmd == "clone" and not allow_git_clone:
            return False, "git clone is only permitted when initializing .repo_cache."
        if subcmd in ("checkout", "switch", "branch"):
            for token in cmd[2:]:
                if token in ("main", "master", "origin/main", "origin/master"):
                    return False, f"Mutating or checking out protected branch '{token}' is blocked."
                if token in ("-D", "--delete") and any(b in cmd[2:] for b in ("main", "master")):
                    return False, "Deleting main/master branch is blocked."

    elif exe == "pip" or (exe in ("python", "python3") and len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "pip"):
        pip_args = cmd[1:] if exe == "pip" else cmd[3:]
        if not (len(pip_args) == 3 and pip_args[0] == "install" and pip_args[1] == "-r"):
            return False, "pip is restricted strictly to 'pip install -r <requirements_file>'."
        req_name = Path(pip_args[2]).name
        if not req_name.startswith("requirements"):
            return False, f"pip install -r target must be a requirements file, got: {pip_args[2]}"

    elif exe in ("python", "python3"):
        if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "http.server":
            return False, "Network server modules are blocked."

    return True, "Command passed runtime guard check."


def run_guarded_command(
    cmd: list[str],
    cwd: Path,
    stage: str,
    issue_number: Optional[int] = None,
    timeout: int = 300,
    allow_repo_cache: bool = False,
    allow_git_clone: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command only after passing the per-command guard check, logging every attempt."""
    allowed, reason = check_command_guard(
        cmd=cmd,
        cwd=cwd,
        allow_repo_cache=allow_repo_cache,
        allow_git_clone=allow_git_clone,
    )
    if not allowed:
        log_audit_event(
            stage=stage,
            issue_number=issue_number,
            command=cmd,
            cwd=cwd,
            decision="blocked",
            exit_code=None,
            reason=reason,
        )
        raise GuardrailViolation(reason)

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    log_audit_event(
        stage=stage,
        issue_number=issue_number,
        command=cmd,
        cwd=cwd,
        decision="allowed",
        exit_code=proc.returncode,
        reason=reason,
    )
    return proc


class GitWorktreeManager:
    """Manages a cached bare/local repo and isolated git worktrees for buggy & fix commits."""

    def __init__(self, repo_slug: str) -> None:
        self.repo_slug = repo_slug
        safe_name = repo_slug.replace("/", "__")
        self.repo_cache_path = REPO_CACHE_DIR / safe_name

    def ensure_repo_cache(self, stage: str = "worktree") -> Path:
        REPO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        WORKTREES_DIR.mkdir(parents=True, exist_ok=True)
        if not (self.repo_cache_path / ".git").exists():
            clone_url = f"https://github.com/{self.repo_slug}.git"
            proc = run_guarded_command(
                cmd=["git", "clone", "--no-checkout", clone_url, str(self.repo_cache_path)],
                cwd=REPO_CACHE_DIR,
                stage=stage,
                timeout=600,
                allow_repo_cache=True,
                allow_git_clone=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to clone {clone_url}: {proc.stderr.strip()}")
        return self.repo_cache_path

    def create_worktree(
        self,
        issue_number: int,
        commit_sha: str,
        label: str,
        stage: str,
    ) -> Path:
        self.ensure_repo_cache(stage=stage)
        wt_path = WORKTREES_DIR / f"issue_{issue_number}_{label}"
        if wt_path.exists():
            self.remove_worktree(wt_path, issue_number=issue_number, stage=stage)

        proc = run_guarded_command(
            cmd=["git", "worktree", "add", "--force", "--detach", str(wt_path), commit_sha],
            cwd=self.repo_cache_path,
            stage=stage,
            issue_number=issue_number,
            allow_repo_cache=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create git worktree at {commit_sha}: {proc.stderr.strip()}"
            )
        return wt_path

    def remove_worktree(
        self,
        wt_path: Path,
        issue_number: Optional[int] = None,
        stage: str = "worktree",
    ) -> None:
        if not wt_path.exists():
            return
        run_guarded_command(
            cmd=["git", "worktree", "remove", "--force", str(wt_path)],
            cwd=self.repo_cache_path,
            stage=stage,
            issue_number=issue_number,
            allow_repo_cache=True,
        )

    def create_local_branch_and_patch(
        self,
        worktree_path: Path,
        issue_number: int,
        mode: str,
        test_rel_path: str,
        stage: str = "verify",
    ) -> tuple[str, Path]:
        """Create a local branch (never main, never pushed) and export a .patch file."""
        PATCHES_DIR.mkdir(parents=True, exist_ok=True)
        branch_name = f"regression/{mode}-issue-{issue_number}"

        run_guarded_command(
            cmd=["git", "checkout", "-B", branch_name],
            cwd=worktree_path,
            stage=stage,
            issue_number=issue_number,
        )
        run_guarded_command(
            cmd=["git", "add", test_rel_path],
            cwd=worktree_path,
            stage=stage,
            issue_number=issue_number,
        )
        diff_proc = run_guarded_command(
            cmd=["git", "diff", "--cached"],
            cwd=worktree_path,
            stage=stage,
            issue_number=issue_number,
        )
        if diff_proc.returncode != 0:
            raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")

        patch_path = PATCHES_DIR / f"{mode}_issue_{issue_number}.patch"
        patch_path.write_text(diff_proc.stdout, encoding="utf-8")
        return branch_name, patch_path
