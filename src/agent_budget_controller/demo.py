"""One-command offline demo: the $6-on-$5 race, in all three conditions.

Scenario B02 (the hook): three workers each check a $5 shared budget.
Each worker's planned work costs $2.00, so each one individually sees
the spend as affordable. Together they would spend $6.00.

Honesty note: this demo replays the three workers' plans
*sequentially* so the totals are exactly reproducible. Real
concurrent execution is exercised by the deterministic worker loops
in agent.run_workers (asyncio.to_thread), by the threaded
concurrency test, and by the B-category experiment scenarios; the
atomic reservation is what makes those safe, and the sequential
replay shows the same admission arithmetic.

- PROMPT_ONLY:     no gating — the run spends $6.00 on a $5.00 budget.
- RETROSPECTIVE:   tracking after the fact — the run stops late, still over.
- RESERVATION:     atomic reservation — the third worker's calls are
                   refused, spend stops at or under $5.00.

No API key, no network. Run:  python -m agent_budget_controller.demo
"""

from __future__ import annotations

import argparse

from .config import BudgetConfig
from .controller import ExecutionController
from .ledger import Ledger
from .models import ToolCallRequest
from .money import fmt_money

# One worker's planned work: quote ($0.90) + compatibility ($0.60) +
# two supplier searches ($0.25 each) = $2.00 exactly.
WORKER_PLAN = [
    ("get_supplier_quote", {"supplier_id": "SUP-101", "equipment": "pump", "quantity": 10}),
    ("check_technical_compatibility", {"supplier_id": "SUP-101", "equipment": "pump"}),
    ("search_suppliers", {"equipment": "pump", "region": "US Midwest"}),
    ("search_suppliers", {"equipment": "motor", "region": "US Midwest"}),
]


def demo_condition(condition: str, budget: int = 5_000_000) -> dict:
    cfg = BudgetConfig.load()
    ctrl = ExecutionController(config=cfg, ledger=Ledger())
    run_id = ctrl.start_run(condition, "B02", budget_microdollars=budget)
    spend = 0
    admitted = 0
    refused = 0
    for worker in range(1, 4):
        for j, (tool_name, args) in enumerate(WORKER_PLAN):
            req = ToolCallRequest(
                operation_id=f"op-demo-{condition}-w{worker}-{j}",
                tool_name=tool_name, arguments=dict(args), worker_id=f"worker-{worker}")
            if condition == "RESERVATION":
                result, adm = ctrl.execute_tool(run_id, req)
                if adm.decision.value == "admitted":
                    admitted += 1
                else:
                    refused += 1
            else:
                from .tools import run_tool
                result = run_tool(tool_name, dict(args), req.operation_id,
                                  cfg.charge_for(tool_name))
                if result.ok:
                    spend += result.actual_charge_microdollars
                    admitted += 1
                if condition == "RETROSPECTIVE" and spend > budget:
                    refused += 1
                    break
    summary = ctrl.finish_run(run_id, "completed")
    if condition != "RESERVATION":
        summary = summary.model_copy(update={"spend_microdollars": spend,
                                             "overspent_microdollars": max(0, spend - budget)})
    return {"condition": condition, "spend_microdollars": summary.spend_microdollars,
            "overspent_microdollars": summary.overspent_microdollars,
            "admitted": admitted, "refused": refused}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Budget controller demo (offline, no key).")
    parser.add_argument("--live", action="store_true",
                        help="also run the live Gemini coordinator (needs GEMINI_API_KEY)")
    args = parser.parse_args(argv)
    print("Agent budget controller — demo: three workers, one $5.00 budget, $2.00 of work each")
    print("(sequential replay of the workers' plans for reproducible totals;")
    print(" concurrent execution is covered by the worker loops + tests)")
    print("=" * 80)
    for condition in ("PROMPT_ONLY", "RETROSPECTIVE", "RESERVATION"):
        r = demo_condition(condition)
        flag = "OVERSPENT" if r["overspent_microdollars"] else "within budget"
        print(f"{condition:14s} spend {fmt_money(r['spend_microdollars']):>8s}  "
              f"overspend {fmt_money(r['overspent_microdollars']):>8s}  "
              f"admitted {r['admitted']:2d}  refused {r['refused']:2d}  {flag}")
    print()
    print("Reservation mode is the only condition that cannot overspend: the")
    print("controller reserves each call atomically (BEGIN IMMEDIATE) before")
    print("the tool runs, so calls beyond the budget are refused, not billed.")
    if args.live:
        from .live_demo import run_live_demo
        print()
        run_live_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
