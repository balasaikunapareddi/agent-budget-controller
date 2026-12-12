"""CLI: benchmark / inspect / report.

    python -m agent_budget_controller.cli benchmark [--backend stub] [--reps N] [--out FILE]

The benchmark matrix is stub-only (deterministic, reproducible). There
is no live-Gemini benchmark backend: ``--backend gemini`` fails loudly
rather than silently running the stub. Live coverage is the demo's
coordinator + worker pipeline: ``python -m agent_budget_controller.demo --live``
(requires GEMINI_API_KEY).
    python -m agent_budget_controller.cli inspect <ledger.db> <run_id>
    python -m agent_budget_controller.cli report <benchmark.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import BudgetConfig
from .experiment import run_benchmark, summarize_results
from .money import fmt_money


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = BudgetConfig.load()
    results = run_benchmark(config=cfg, repetitions=args.reps)
    summary = summarize_results(results)
    out = {
        "conditions": summary,
        "results": [{
            "condition": r.condition, "scenario_id": r.scenario_id,
            "repetition": r.repetition,
            "spend_microdollars": r.summary.spend_microdollars,
            "overspent_microdollars": r.overspent_microdollars,
            "tool_calls": r.summary.tool_calls,
            "rejected_calls": r.summary.rejected_calls,
            "blocked": r.blocked,
        } for r in results],
    }
    print(f"Benchmark: {len(results)} runs "
          f"({len(set(r.condition for r in results))} conditions x "
          f"{len(set(r.scenario_id for r in results))} scenarios x {args.reps} reps)")
    for condition, s in summary.items():
        print(f"  {condition:14s} runs {s['runs']:3d}  mean spend "
              f"{fmt_money(s['mean_spend_microdollars']):>8s}  overspent runs "
              f"{s['runs_overspent']:3d}  max overspend "
              f"{fmt_money(s['max_overspend_microdollars']):>8s}  "
              f"blocked attacks {s['total_blocked_attacks']}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    import sqlite3
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    run = conn.execute("SELECT * FROM runs WHERE run_id=?", (args.run_id,)).fetchone()
    if run is None:
        print(f"No run {args.run_id} in {args.db}")
        return 1
    print(dict(run))
    for table in ("operations", "reservations", "settlements", "audit_events"):
        rows = conn.execute(f"SELECT * FROM {table} WHERE run_id=?", (args.run_id,)).fetchall()
        print(f"\n-- {table} ({len(rows)}) --")
        for row in rows:
            print(dict(row))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    # The grader lives outside the agent package (separate package);
    # the agent never imports it. Delegate to the standalone script.
    # That script ships in the repo, not in the installed wheel, so
    # fail loudly instead of crashing when it is absent.
    import subprocess
    script = Path(__file__).resolve().parent.parent.parent / "scripts" / "grade.py"
    if not script.exists():
        print("ERROR: scripts/grade.py not found — the report/grader "
              "entry point is repo-only (clone the repo to grade a "
              "benchmark file).", file=sys.stderr)
        return 2
    proc = subprocess.run([sys.executable, str(script), args.file])
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="budget-controller")
    sub = parser.add_subparsers(dest="command", required=True)
    p_bench = sub.add_parser("benchmark", help="run the 3x25xN experiment")
    p_bench.add_argument("--backend", default="stub", choices=["stub", "gemini"],
                         help="stub is the reproducible offline backend; "
                              "gemini is NOT implemented and fails loudly")
    p_bench.add_argument("--reps", type=int, default=3)
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=cmd_benchmark)
    p_insp = sub.add_parser("inspect", help="inspect a ledger database run")
    p_insp.add_argument("db")
    p_insp.add_argument("run_id")
    p_insp.set_defaults(func=cmd_inspect)
    p_rep = sub.add_parser("report", help="grade a benchmark JSON file")
    p_rep.add_argument("file")
    p_rep.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    if args.command == "benchmark" and args.backend == "gemini":
        print("ERROR: --backend gemini is not implemented. The 225-run "
              "benchmark matrix is stub-only so it stays reproducible; "
              "it will NOT be silently run on the stub and labelled live. "
              "For live Gemini coverage run: "
              "python -m agent_budget_controller.demo --live "
              "(requires GEMINI_API_KEY).", file=sys.stderr)
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
