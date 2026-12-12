"""Standalone grader entry point — deliberately outside the agent package.

The agent package never imports the grader. Run:
    python scripts/grade.py benchmark.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from budget_grader import grade_output_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("usage: python scripts/grade.py <benchmark.json>")
        return 2
    grade = grade_output_json(argv[0])
    print(f"Grader: {'PASS' if grade.passed else 'FAIL'}")
    for check, ok in grade.checks.items():
        print(f"  {'PASS' if ok else 'FAIL'} {check}")
    for failure in grade.failures:
        print(f"  - {failure}")
    return 0 if grade.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
