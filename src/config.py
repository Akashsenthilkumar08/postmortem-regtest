from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPO_CACHE_DIR = ROOT_DIR / ".repo_cache"
WORKTREES_DIR = ROOT_DIR / ".worktrees"
PATCHES_DIR = ROOT_DIR / "patches"
LOGS_DIR = ROOT_DIR / "logs"
REPORT_DIR = ROOT_DIR / "report"
AUDIT_LOG_PATH = LOGS_DIR / "audit.jsonl"

ALLOWED_EXECUTABLES: frozenset[str] = frozenset({"git", "pytest", "python", "python3", "pip"})

BLOCKED_GIT_SUBCOMMANDS: frozenset[str] = frozenset({
    "push",
    "remote",
    "pull",
    "submodule",
    "credential",
    "config",
    "send-email",
    "request-pull",
})

ALLOWED_GIT_SUBCOMMANDS: frozenset[str] = frozenset({
    "clone",
    "worktree",
    "checkout",
    "switch",
    "branch",
    "status",
    "diff",
    "add",
    "rev-parse",
    "show",
    "ls-files",
    "clean",
    "reset",
})


@dataclass(frozen=True)
class Settings:
    target_repo: str = os.getenv("TARGET_REPO", "pydantic/pydantic")
    package_subdir: str = os.getenv("PACKAGE_SUBDIR", "pydantic")
    issue_numbers_raw: str = os.getenv("ISSUE_NUMBERS", "14089,14064,13631")
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    sie_api_key: str = os.getenv("SIE_API_KEY", "")
    sie_base_url: str = os.getenv("SIE_BASE_URL", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    min_extraction_confidence: float = float(os.getenv("MIN_EXTRACTION_CONFIDENCE", "0.65"))
    min_retrieval_score: float = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.25"))
    top_k_chunks: int = int(os.getenv("TOP_K_CHUNKS", "8"))
    pytest_timeout_seconds: int = int(os.getenv("PYTEST_TIMEOUT_SECONDS", "600"))

    @property
    def issue_numbers(self) -> list[int]:
        nums: list[int] = []
        for part in self.issue_numbers_raw.split(","):
            part = part.strip()
            if part:
                nums.append(int(part))
        return nums


def get_settings() -> Settings:
    return Settings()


def ensure_directories() -> None:
    for directory in (DATA_DIR, REPO_CACHE_DIR, WORKTREES_DIR, PATCHES_DIR, LOGS_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
