from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from typing import Any, Optional
import requests

from src.config import DATA_DIR, Settings, ensure_directories, get_settings
from src.schemas import IngestedIssue, IngestionOutput, IssueComment

FIX_REF_RE = re.compile(
    r"(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+(?:https://github\.com/[^/]+/[^/]+/issues/|#)(\d+)",
    re.IGNORECASE,
)


class GitHubClient:
    def __init__(self, token: str = "") -> None:
        self.base_url = "https://api.github.com"
        self.session = requests.Session()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "postmortem-regression-agent",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.session.headers.update(headers)

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self.session.get(f"{self.base_url}{path}", params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_diff(self, path: str) -> str:
        resp = self.session.get(
            f"{self.base_url}{path}",
            headers={"Accept": "application/vnd.github.diff"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.text


def _find_linked_fix(
    gh: GitHubClient,
    repo: str,
    issue_number: int,
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """Return (fix_pr_number, fix_pr_url, fix_commit_sha) or (None, None, None)."""
    timeline = gh.get_json(f"/repos/{repo}/issues/{issue_number}/timeline", params={"per_page": 100})

    # 1. Prefer a merged PR linked via timeline cross-reference/connected events
    for event in timeline:
        if event.get("event") in ("cross-referenced", "connected"):
            source_issue = (event.get("source") or {}).get("issue") or {}
            pr_info = source_issue.get("pull_request")
            if pr_info and source_issue.get("number"):
                pr_num = int(source_issue["number"])
                pr_data = gh.get_json(f"/repos/{repo}/pulls/{pr_num}")
                if pr_data.get("merged_at") and pr_data.get("merge_commit_sha"):
                    return pr_num, pr_data.get("html_url"), pr_data["merge_commit_sha"]

    # 2. Fallback: closing commit directly attached to the closed event
    for event in timeline:
        if event.get("event") == "closed" and event.get("commit_id"):
            return None, None, event["commit_id"]

    return None, None, None


def ingest_issues(
    repo: str,
    issue_numbers: list[int] | None = None,
    limit: int = 20,
    settings: Settings | None = None,
) -> IngestionOutput:
    """Stage 1: Fetch closed GitHub issues that have a linked fix PR or commit."""
    ensure_directories()
    settings = settings or get_settings()
    gh = GitHubClient(token=settings.github_token)

    candidates: list[dict[str, Any]] = []
    if issue_numbers:
        for num in issue_numbers:
            issue_data = gh.get_json(f"/repos/{repo}/issues/{num}")
            if "pull_request" not in issue_data:
                candidates.append(issue_data)
    else:
        raw_items = gh.get_json(
            f"/repos/{repo}/issues",
            params={"state": "closed", "sort": "updated", "direction": "desc", "per_page": limit},
        )
        candidates = [item for item in raw_items if "pull_request" not in item]

    ingested: list[IngestedIssue] = []
    for item in candidates:
        if item.get("state") != "closed":
            continue
        num = int(item["number"])
        fix_pr_num, fix_pr_url, fix_sha = _find_linked_fix(gh, repo, num)
        if not fix_sha:
            # Filter out issues with no linked fix
            continue

        commit_data = gh.get_json(f"/repos/{repo}/commits/{fix_sha}")
        parents = commit_data.get("parents") or []
        if not parents:
            continue
        buggy_sha = parents[0]["sha"]
        changed_files = [f["filename"] for f in (commit_data.get("files") or [])]

        diff_path = f"/repos/{repo}/pulls/{fix_pr_num}" if fix_pr_num else f"/repos/{repo}/commits/{fix_sha}"
        fix_diff = gh.get_diff(diff_path)

        raw_comments = gh.get_json(f"/repos/{repo}/issues/{num}/comments", params={"per_page": 100})
        comments = [
            IssueComment(
                author=(c.get("user") or {}).get("login", "unknown"),
                body=c.get("body") or "",
                created_at=c.get("created_at") or "",
            )
            for c in raw_comments
        ]

        ingested.append(
            IngestedIssue(
                issue_number=num,
                issue_url=item.get("html_url") or f"https://github.com/{repo}/issues/{num}",
                title=item.get("title") or "",
                body=item.get("body") or "",
                comments=comments,
                fix_pr_number=fix_pr_num,
                fix_pr_url=fix_pr_url,
                fix_commit_sha=fix_sha,
                buggy_commit_sha=buggy_sha,
                changed_files=changed_files,
                fix_diff=fix_diff,
            )
        )

    output = IngestionOutput(
        repo=repo,
        ingested_at=datetime.now(timezone.utc).isoformat(),
        issues=ingested,
    )
    (DATA_DIR / "ingested_issues.json").write_text(output.model_dump_json(indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Ingest closed GitHub issues with linked fixes.")
    parser.add_argument("--repo", default=None, help="GitHub owner/repo slug")
    parser.add_argument("--issues", nargs="*", type=int, default=None, help="Explicit issue numbers")
    parser.add_argument("--limit", type=int, default=20, help="Max closed issues to scan when --issues is omitted")
    args = parser.parse_args()

    settings = get_settings()
    repo = args.repo or settings.target_repo
    issue_nums = args.issues if args.issues is not None else settings.issue_numbers
    result = ingest_issues(repo=repo, issue_numbers=issue_nums, limit=args.limit, settings=settings)
    print(f"Ingested {len(result.issues)} issues from {result.repo} -> data/ingested_issues.json")


if __name__ == "__main__":
    main()
