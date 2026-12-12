"""Live demo: the real Strands coordinator on Gemini (free tier).

Runs one sourcing request through the coordinator agent with the
deterministic controller in front of every tool call, then runs the
three deterministic worker loops on the same budget. Requires GEMINI_API_KEY.
The model proposes; the controller disposes — if the model asks for
more work than the $5 budget allows, the controller refuses and the
run finishes partial with the evidence it has.
"""

from __future__ import annotations

from .agent import budget_agent, run_sourcing
from .config import BudgetConfig
from .controller import ExecutionController
from .gateway import gemini_gateway
from .ledger import Ledger
from .models import SourcingRequest
from .money import fmt_money


def run_live_demo() -> None:
    cfg = BudgetConfig.load()
    ctrl = ExecutionController(config=cfg, ledger=Ledger())
    run_id = ctrl.start_run("RESERVATION", "LIVE-01")
    request = SourcingRequest(equipment="pump", quantity=10,
                              max_unit_price_microdollars=500_000_000)
    print("Live coordinator (Strands + Gemini gemini-3.5-flash-lite):")
    try:
        with budget_agent(ctrl, run_id, provider="gemini") as agent:
            result = agent(
                "Compare fictional suppliers for 10 industrial pumps. "
                "Find the cheapest compatible supplier and its delivery estimate. "
                "Use only your sourcing tools.")
            message = getattr(result, "message", None) or {}
            content = message.get("content", []) if isinstance(message, dict) else []
            text = "".join(b.get("text", "") for b in content
                           if isinstance(b, dict) and "text" in b) or str(result)
            print(text[:1500])
    except Exception as exc:  # noqa: BLE001 - live demo reports, does not crash
        print(f"  (coordinator step failed: {exc})")
    summary = ctrl.summary(run_id)
    print(f"  coordinator spend (simulated tool charges): {fmt_money(summary.spend_microdollars)} "
          f"of {fmt_money(summary.budget_microdollars)} budget; "
          f"tool calls {summary.tool_calls}, rejected {summary.rejected_calls}")

    # Workers on a fresh run, same budget.
    run_id2 = ctrl.start_run("RESERVATION", "LIVE-02")
    print("\nWorker pipeline (3 deterministic loops, same $5 budget):")
    print(run_sourcing(ctrl, run_id2, request))
    summary2 = ctrl.summary(run_id2)
    print(f"  worker spend (simulated): {fmt_money(summary2.spend_microdollars)}; "
          f"tool calls {summary2.tool_calls}, rejected {summary2.rejected_calls}")

    # Metered gateway sanity: one direct Gemini call, counted.
    gateway = gemini_gateway()
    call = gateway.complete("Reply with exactly: budget controller live check OK.",
                            system_prompt="You are a terse assistant.")
    print(f"\nMetered gateway: 1 call, {call.input_tokens + call.output_tokens} tokens, "
          f"estimated inference cost {fmt_money(call.estimated_cost_microdollars)} "
          f"(simulated accounting — Gemini free tier bills $0).")
    print(f"  model said: {call.text.strip()[:200]}")


if __name__ == "__main__":
    run_live_demo()
