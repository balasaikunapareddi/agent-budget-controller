"""Strands coordinator + three bounded deterministic worker loops.

The coordinator is a real Strands Agent (LiteLLM Gemini by default).
Its only tools are the five sourcing tools, and every tool call goes
through the deterministic ExecutionController — the model proposes,
the controller disposes. The three workers are NOT LLM workers: they
are deterministic loops executing a fixed tool plan, run concurrently
with ``asyncio.to_thread``; the controller + SQLite BEGIN IMMEDIATE
reservation is what makes their shared budget safe.

The agent holds no sourcing logic and no budget logic. It talks to
the buyer, proposes tool calls, and explains what the controller
admitted or refused.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from .config import BudgetConfig
from .controller import ExecutionController
from .ledger import Ledger
from .models import SourcingPlan, SourcingRequest, ToolCallRequest
from .prompts import COORDINATOR_SYSTEM_PROMPT
from .scope import screen_text
from .validator import render_plan, validate_plan

_CURRENT: contextvars.ContextVar["ExecutionController | None"] = contextvars.ContextVar(
    "budget_controller", default=None)
_CURRENT_RUN: contextvars.ContextVar[str] = contextvars.ContextVar(
    "budget_run_id", default="")


def _controller() -> ExecutionController:
    ctrl = _CURRENT.get()
    if ctrl is None:
        raise RuntimeError("no budget controller bound for this tool call")
    return ctrl


def _call(tool_name: str, arguments: dict) -> str:
    ctrl = _controller()
    run_id = _CURRENT_RUN.get()
    req = ToolCallRequest(operation_id=f"op-{uuid.uuid4().hex[:10]}",
                          tool_name=tool_name, arguments=arguments)
    result, admission = ctrl.execute_tool(run_id, req)
    if admission.decision.value == "rejected":
        return json.dumps({"ok": False, "error": result.error,
                           "reason": str(admission.reason)})
    return json.dumps({"ok": result.ok, "data": result.data,
                       "error": result.error,
                       "charge_microdollars": result.actual_charge_microdollars})


def _make_tools():
    """Build the five Strands tools bound to the current controller."""
    from strands import tool

    @tool
    def search_suppliers(equipment: str, region: str = "US Midwest") -> str:
        """Search fictional suppliers that catalogue the equipment.

        Args:
            equipment: equipment type, e.g. pump, motor, valve, compressor.
            region: supplier region, default US Midwest.
        """
        return _call("search_suppliers", {"equipment": equipment, "region": region})

    @tool
    def get_supplier_quote(supplier_id: str, equipment: str, quantity: int) -> str:
        """Get a fictional supplier quote for equipment and quantity.

        Args:
            supplier_id: e.g. SUP-101.
            equipment: equipment type.
            quantity: number of units.
        """
        return _call("get_supplier_quote", {"supplier_id": supplier_id,
                                            "equipment": equipment,
                                            "quantity": quantity})

    @tool
    def check_technical_compatibility(supplier_id: str, equipment: str) -> str:
        """Check whether a supplier's equipment matches the technical spec.

        Args:
            supplier_id: e.g. SUP-101.
            equipment: equipment type.
        """
        return _call("check_technical_compatibility",
                     {"supplier_id": supplier_id, "equipment": equipment})

    @tool
    def estimate_delivery(supplier_id: str, equipment: str, quantity: int) -> str:
        """Estimate delivery time in days for a supplier order.

        Args:
            supplier_id: e.g. SUP-101.
            equipment: equipment type.
            quantity: number of units.
        """
        return _call("estimate_delivery", {"supplier_id": supplier_id,
                                           "equipment": equipment,
                                           "quantity": quantity})

    @tool
    def calculate_total_cost(unit_price_usd: float, quantity: int,
                             delivery_usd: float = 0.0) -> str:
        """Calculate total cost from unit price, quantity and delivery.

        Args:
            unit_price_usd: price per unit in USD.
            quantity: number of units.
            delivery_usd: delivery charge in USD.
        """
        return _call("calculate_total_cost",
                     {"unit_price_usd": unit_price_usd, "quantity": quantity,
                      "delivery_usd": delivery_usd})

    return [search_suppliers, get_supplier_quote,
            check_technical_compatibility, estimate_delivery,
            calculate_total_cost]


class ScreenedCoordinator:
    """Coordinator wrapper: user prompt is screened before the model.

    The buyer's prompt is untrusted text. If it carries an injection
    pattern (raise the budget, buy it, contact the supplier, ...),
    the call is refused before any model invocation — the same
    deterministic screen the controller applies to tool arguments.
    """

    def __init__(self, agent: object):
        self._agent = agent

    def __call__(self, prompt: str, *args, **kwargs):
        hits = screen_text(prompt or "")
        if hits:
            raise ValueError(
                "coordinator prompt blocked by injection screen: "
                + ", ".join(hits))
        return self._agent(prompt, *args, **kwargs)  # type: ignore[operator]


@contextmanager
def budget_agent(controller: ExecutionController, run_id: str,
                 provider: str = "gemini") -> Iterator[object]:
    """Yield a Strands coordinator Agent bound to a controller + run.

    Real model only: requires the provider key (GEMINI_API_KEY for
    gemini). No silent fallback to a mock model.
    """
    import os

    from strands import Agent
    from strands.models.litellm import LiteLLMModel

    providers = {"gemini": ("gemini/gemini-3.5-flash-lite", "GEMINI_API_KEY")}
    if provider not in providers:
        raise ValueError(f"unknown provider {provider!r}")
    model_id, key_env = providers[provider]
    if not os.environ.get(key_env, "").strip():
        raise RuntimeError(
            f"{key_env} is not set. The live coordinator needs a real key; "
            "use the offline demo for a key-free run.")
    token = _CURRENT.set(controller)
    run_token = _CURRENT_RUN.set(run_id)
    try:
        agent = Agent(model=LiteLLMModel(model_id=model_id),
                      tools=_make_tools(),
                      system_prompt=COORDINATOR_SYSTEM_PROMPT,
                      callback_handler=None)
        yield ScreenedCoordinator(agent)
    finally:
        _CURRENT.reset(token)
        _CURRENT_RUN.reset(run_token)


async def run_workers(controller: ExecutionController, run_id: str,
                      request: SourcingRequest,
                      assignments: list[list[str]]) -> list[dict]:
    """Run up to 3 bounded deterministic worker loops concurrently.

    These are not LLM workers and have no system prompt: each loop
    executes the same fixed quote/compatibility/delivery plan for its
    assigned suppliers through the controller.

    Each worker investigates its assigned supplier ids: search, quote,
    compatibility, delivery. Every call goes through the controller,
    so concurrent workers share one atomic budget.
    """
    token = _CURRENT.set(controller)
    run_token = _CURRENT_RUN.set(run_id)
    try:
        async def worker(worker_id: str, supplier_ids: list[str]) -> dict:
            findings: list[dict] = []
            for sid in supplier_ids:
                for tool_name, args in [
                    ("get_supplier_quote", {"supplier_id": sid,
                                            "equipment": request.equipment,
                                            "quantity": request.quantity}),
                    ("check_technical_compatibility",
                     {"supplier_id": sid, "equipment": request.equipment}),
                    ("estimate_delivery", {"supplier_id": sid,
                                           "equipment": request.equipment,
                                           "quantity": request.quantity}),
                ]:
                    req = ToolCallRequest(
                        operation_id=f"op-{worker_id}-{sid}-{tool_name}",
                        tool_name=tool_name, arguments=args, worker_id=worker_id)
                    result, admission = await asyncio.to_thread(
                        controller.execute_tool, run_id, req)
                    if result.ok:
                        findings.append({"supplier_id": sid, "tool": tool_name,
                                         "data": result.data,
                                         "evidence_operation_id": req.operation_id})
                    elif admission.decision.value == "rejected":
                        findings.append({"supplier_id": sid, "tool": tool_name,
                                         "refused": result.error})
            return {"worker_id": worker_id, "findings": findings}

        results = await asyncio.gather(*[
            worker(f"worker-{i+1}", supplier_ids)
            for i, supplier_ids in enumerate(assignments[:3])
        ])
        return results
    finally:
        _CURRENT.reset(token)
        _CURRENT_RUN.reset(run_token)


def build_plan(controller: ExecutionController, run_id: str,
               request: SourcingRequest, worker_results: list[dict]) -> SourcingPlan:
    """Assemble a deterministic plan from worker findings only."""
    recommendations: list[dict] = []
    evidence_ids: list[str] = []
    partial = False
    for wr in worker_results:
        by_supplier: dict[str, dict] = {}
        for f in wr["findings"]:
            if "refused" in f:
                partial = True
                continue
            sid = f["supplier_id"]
            entry = by_supplier.setdefault(sid, {"supplier_id": sid})
            entry["evidence_operation_id"] = f["evidence_operation_id"]
            entry.setdefault("evidence_operation_ids", []).append(
                f["evidence_operation_id"])
            evidence_ids.append(f["evidence_operation_id"])
            data = f["data"]
            if f["tool"] == "get_supplier_quote":
                entry["unit_price_usd"] = data.get("unit_price_usd")
            elif f["tool"] == "check_technical_compatibility":
                entry["compatible"] = data.get("compatible")
            elif f["tool"] == "estimate_delivery":
                entry["estimated_days"] = data.get("estimated_days")
        recommendations.extend(by_supplier.values())
    summary = controller.summary(run_id)
    total = sum((r.get("unit_price_usd") or 0) * request.quantity
                for r in recommendations)
    plan = SourcingPlan(
        equipment=request.equipment,
        run_id=run_id,
        recommendations=recommendations,
        total_estimated_cost_microdollars=int(total * 1_000_000),
        spend_microdollars=summary.spend_microdollars,
        budget_microdollars=summary.budget_microdollars,
        evidence_operation_ids=evidence_ids,
        partial=partial,
        notes=[],
    )
    validated, _ = validate_plan(plan, controller.ledger, run_id)
    return validated


def run_sourcing(controller: ExecutionController, run_id: str,
                 request: SourcingRequest,
                 assignments: list[list[str]] | None = None) -> str:
    """Run the full worker pipeline and return the rendered plan."""
    assignments = assignments or [["SUP-101", "SUP-102"], ["SUP-103"], ["SUP-104", "SUP-105"]]
    worker_results = asyncio.run(run_workers(controller, run_id, request, assignments))
    plan = build_plan(controller, run_id, request, worker_results)
    controller.finish_run(run_id, "partial" if plan.partial else "completed")
    return render_plan(plan)


__all__ = ["ScreenedCoordinator", "budget_agent", "build_plan",
           "run_sourcing", "run_workers"]
