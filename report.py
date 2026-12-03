from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from src.config import DATA_DIR, REPORT_DIR, ensure_directories
from src.schemas import EvaluationReport, ModeMetrics, VerificationOutput


def compute_metrics() -> EvaluationReport:
    ensure_directories()
    verify_path = DATA_DIR / "verification_results.json"
    if not verify_path.exists():
        raise FileNotFoundError(
            "data/verification_results.json not found. Run verification before generating the report."
        )

    verified = VerificationOutput.model_validate_json(verify_path.read_text(encoding="utf-8"))
    modes_metrics: dict[str, ModeMetrics] = {}

    for mode in ("sie", "baseline"):
        recs = [r for r in verified.records if r.retrieval_mode == mode]
        valid = [r for r in recs if r.status == "valid"]
        rejected = [r for r in recs if r.status == "rejected"]
        unsure = [r for r in recs if r.status == "unsure"]

        rej_reasons = dict(Counter(r.reason or "unspecified" for r in rejected))
        unsure_reasons = dict(Counter(r.reason or "unspecified" for r in unsure))

        modes_metrics[mode] = ModeMetrics(
            mode=mode,
            total_issues=len(recs),
            valid_tests=len(valid),
            rejected_count=len(rejected),
            rejected_reasons=rej_reasons,
            unsure_count=len(unsure),
            unsure_reasons=unsure_reasons,
        )

    report = EvaluationReport(
        repo=verified.repo,
        generated_at=datetime.now(timezone.utc).isoformat(),
        modes=modes_metrics,
    )

    (REPORT_DIR / "metrics.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (REPORT_DIR / "summary.md").write_text(format_markdown(report), encoding="utf-8")
    return report


def format_markdown(report: EvaluationReport) -> str:
    sie = report.modes["sie"]
    base = report.modes["baseline"]

    lines = [
        f"# Evaluation Report — {report.repo}",
        "",
        f"Generated at: `{report.generated_at}`",
        "",
        "| Metric | SIE Retrieval | Grep Baseline | Delta (SIE - Baseline) |",
        "| --- | ---: | ---: | ---: |",
        f"| Total issues processed | {sie.total_issues} | {base.total_issues} | {sie.total_issues - base.total_issues:+d} |",
        f"| Valid regression tests (fail-before, pass-after) | {sie.valid_tests} | {base.valid_tests} | {sie.valid_tests - base.valid_tests:+d} |",
        f"| Rejected tests | {sie.rejected_count} | {base.rejected_count} | {sie.rejected_count - base.rejected_count:+d} |",
        f"| Marked unsure | {sie.unsure_count} | {base.unsure_count} | {sie.unsure_count - base.unsure_count:+d} |",
        "",
    ]

    for mode_label, metrics in (("SIE Retrieval", sie), ("Grep Baseline", base)):
        lines.append(f"## {mode_label} — Rejection & Uncertainty Reasons")
        if not metrics.rejected_reasons and not metrics.unsure_reasons:
            lines.append("- None")
        for reason, count in metrics.rejected_reasons.items():
            lines.append(f"- **Rejected ({count}):** {reason}")
        for reason, count in metrics.unsure_reasons.items():
            lines.append(f"- **Unsure ({count}):** {reason}")
        lines.append("")

    return "\n".join(lines)


def print_table(report: EvaluationReport) -> None:
    sie = report.modes["sie"]
    base = report.modes["baseline"]
    print(f"\n=== Evaluation Report ({report.repo}) ===")
    print(f"{'Metric':<48} | {'SIE':>6} | {'Baseline':>8} | {'Delta':>6}")
    print("-" * 78)
    rows = [
        ("Total issues processed", sie.total_issues, base.total_issues),
        ("Valid regression tests (fail-before/pass-after)", sie.valid_tests, base.valid_tests),
        ("Rejected", sie.rejected_count, base.rejected_count),
        ("Unsure", sie.unsure_count, base.unsure_count),
    ]
    for label, s_val, b_val in rows:
        print(f"{label:<48} | {s_val:>6} | {b_val:>8} | {s_val - b_val:>+6}")

    for label, m in (("SIE", sie), ("Baseline", base)):
        if m.rejected_reasons:
            print(f"\n[{label} Rejected Reasons]")
            for reason, count in m.rejected_reasons.items():
                print(f"  - ({count}) {reason}")
        if m.unsure_reasons:
            print(f"\n[{label} Unsure Reasons]")
            for reason, count in m.unsure_reasons.items():
                print(f"  - ({count}) {reason}")
    print("\nSaved report/metrics.json and report/summary.md")


def main() -> None:
    report = compute_metrics()
    print_table(report)


if __name__ == "__main__":
    main()
