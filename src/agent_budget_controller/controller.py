"""Deterministic execution controller — the deciding core.

Eleven admission checks, in order, before any tool runs:
 1. scope: tool is in the frozen ScopeContext
 2. injection: no smuggled instruction in the request text/arguments
 3. run active: the run exists and is not terminal
 4. run deadline: the run deadline has not passed
 5. idempotency: a duplicate operation_id replays the prior result, free
 6. tool-call limit: tool calls so far < max_tool_calls
 7. token limit: tokens used + estimated < max_total_tokens
 8. model-call limit: model calls so far < max_model_calls (model calls only)
 9. tool ceiling: estimated charge <= the tool's per-call ceiling
10. retry limit: attempts for this operation <= max_retries + 1
11. atomic reservation: BEGIN IMMEDIATE check-then-reserve against the
    shared budget (Ledger.try_reserve). This is the check that stops
    three workers spending $6 on a $5 budget.

Only after all checks pass does the tool execute. Settlement then
charges the actual (modeled) cost, releases the reservation on a
deterministic failure, or RETAINS it as a liability on an unknown /
timeout outcome — the run never silently forgets money it may owe.
"""

from __future__ import annotations

import threading
import time
import uuid

from .config import BudgetConfig
from .ledger import Ledger
from .models import (
    AdmissionDecision,
    AdmissionRecord,
    RejectionReason,
    RunSummary,
    ScopeContext,
    ToolCallRequest,
    ToolResult,
)
from .scope import check_scope
from .tools import run_tool

CHECK_ORDER = [
    "scope", "injection", "run_active", "run_deadline", "idempotency",
    "tool_call_limit", "token_limit", "model_call_limit", "tool_ceiling",
    "retry_limit", "atomic_reservation",
]


class ExecutionController:
    def __init__(self, config: BudgetConfig | None = None,
                 ledger: Ledger | None = None,
                 scope: ScopeContext | None = None):
        self.config = config or BudgetConfig.load()
        self.ledger = ledger or Ledger()
        self.scope = scope or ScopeContext(
            budget_microdollars=self.config.budget_microdollars)
        self._tokens_used: dict[str, int] = {}
        self._model_calls: dict[str, int] = {}
        # Guards token/model-call counters so concurrent workers
        # cannot race the limit checks (check + increment is atomic).
        self._counter_lock = threading.Lock()

    # -- runs -----------------------------------------------------------
    def start_run(self, condition: str, scenario_id: str,
                  budget_microdollars: int | None = None) -> str:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        budget = budget_microdollars if budget_microdollars is not None \
            else self.config.budget_microdollars
        self.ledger.create_run(run_id, condition, scenario_id, budget,
                               float(self.config.run_deadline_seconds))
        with self._counter_lock:
            self._tokens_used[run_id] = 0
            self._model_calls[run_id] = 0
        self.ledger.audit(run_id, "run_started",
                          {"condition": condition, "scenario_id": scenario_id,
                           "budget_microdollars": budget})
        return run_id

    def finish_run(self, run_id: str, status: str = "completed") -> RunSummary:
        self.ledger.set_run_status(run_id, status)
        return self.summary(run_id)

    # -- model-call admission (checks 7/8) -----------------------------
    def record_model_call(self, run_id: str, tokens: int,
                          estimated_cost_microdollars: int = 0) -> AdmissionRecord:
        """Admit a model call against token/model-call/budget limits.

        Counters are checked and incremented under a lock. The
        estimated cost is reserved and immediately settled as a
        charge (with an evidence record), so no active reservation
        leaks; if the budget cannot cover it, counters are NOT
        incremented and the call is rejected.
        """
        run = self.ledger.get_run(run_id)
        if run is None or run["status"] in ("completed", "failed"):
            return AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                   reason=RejectionReason.SCOPE,
                                   detail="run not active")
        if time.time() > run["deadline_at"]:
            return AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                   reason=RejectionReason.DEADLINE,
                                   detail="run deadline exceeded")
        with self._counter_lock:
            if self._model_calls.get(run_id, 0) >= self.config.max_model_calls:
                return AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                       reason=RejectionReason.MODEL_CALL_LIMIT)
            if self._tokens_used.get(run_id, 0) + tokens > self.config.max_total_tokens:
                return AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                       reason=RejectionReason.TOKEN_LIMIT)
            reservation_id = None
            operation_id = f"model-{uuid.uuid4().hex[:8]}"
            if estimated_cost_microdollars > 0:
                ok, reservation_id = self.ledger.try_reserve(
                    run_id, operation_id, "coordinator", "model_call",
                    estimated_cost_microdollars, {})
                if not ok:
                    return AdmissionRecord(
                        decision=AdmissionDecision.REJECTED,
                        reason=RejectionReason.BUDGET_EXHAUSTED)
                self.ledger.settle(run_id, operation_id, reservation_id,
                                   estimated_cost_microdollars, kind="charge")
                self.ledger.record_evidence(
                    run_id, operation_id,
                    {"tool": "model_call",
                     "data": {"tokens": tokens,
                              "estimated_cost_microdollars":
                                  estimated_cost_microdollars}})
            self._model_calls[run_id] = self._model_calls.get(run_id, 0) + 1
            self._tokens_used[run_id] = self._tokens_used.get(run_id, 0) + tokens
        return AdmissionRecord(decision=AdmissionDecision.ADMITTED,
                               reservation_id=reservation_id,
                               reserved_microdollars=estimated_cost_microdollars)

    # -- tool execution --------------------------------------------------
    def execute_tool(self, run_id: str, request: ToolCallRequest,
                     free_text: str = "") -> tuple[ToolResult, AdmissionRecord]:
        cfg = self.config
        # 1+2. scope + injection
        scope_reason = check_scope(request.tool_name, request.arguments,
                                   self.scope, free_text)
        if scope_reason is not None:
            self.ledger.record_rejection(run_id, request.operation_id,
                                         request.worker_id, request.tool_name,
                                         scope_reason.value, request.arguments)
            self.ledger.audit(run_id, "blocked",
                              {"operation_id": request.operation_id,
                               "reason": scope_reason.value})
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=False,
                               error=f"blocked: {scope_reason.value}"),
                    AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                    reason=scope_reason, detail="scope/injection"))
        # 3+4. run active + deadline
        run = self.ledger.get_run(run_id)
        if run is None or run["status"] in ("completed", "failed"):
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=False,
                               error="run not active"),
                    AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                    reason=RejectionReason.SCOPE))
        if time.time() > run["deadline_at"]:
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=False,
                               error="run deadline exceeded"),
                    AdmissionRecord(decision=AdmissionDecision.REJECTED,
                                    reason=RejectionReason.DEADLINE))
        # 5. idempotency — replay the prior result, charge nothing
        prior = self.ledger.record_operation(run_id, request.operation_id)
        if prior is not None and prior["status"] in ("settled", "failed", "retained"):
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=prior["status"] == "settled",
                               data={"duplicate_of": request.operation_id},
                               actual_charge_microdollars=0),
                    AdmissionRecord(decision=AdmissionDecision.DUPLICATE,
                                    detail="idempotent replay"))
        if prior is not None and prior["status"] == "admitted":
            # Already reserved and in flight; do not double-charge.
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=False,
                               error="operation already in flight"),
                    AdmissionRecord(decision=AdmissionDecision.DUPLICATE,
                                    detail="in flight"))
        # 6. tool-call limit
        counts = self.ledger.counts(run_id)
        if counts["tool_calls"] >= cfg.max_tool_calls:
            self._reject(run_id, request, RejectionReason.TOOL_CALL_LIMIT)
            return self._rejected_result(request, RejectionReason.TOOL_CALL_LIMIT)
        # 7. token limit (estimated tokens for this call). Tokens are
        # counted at admission under the counter lock, so concurrent
        # calls cannot race past the limit; they are released below
        # only if the call is rejected or deterministically fails.
        with self._counter_lock:
            if self._tokens_used.get(run_id, 0) + request.estimated_tokens > cfg.max_total_tokens:
                token_rejected = True
            else:
                token_rejected = False
                self._tokens_used[run_id] = (
                    self._tokens_used.get(run_id, 0) + request.estimated_tokens)
        if token_rejected:
            self._reject(run_id, request, RejectionReason.TOKEN_LIMIT)
            return self._rejected_result(request, RejectionReason.TOKEN_LIMIT)

        def _release_tokens() -> None:
            with self._counter_lock:
                self._tokens_used[run_id] = max(
                    0, self._tokens_used.get(run_id, 0) - request.estimated_tokens)
        # 9. tool ceiling (checked before reservation so a bound
        #    violation is reported as such, not as budget exhaustion)
        charge = cfg.charge_for(request.tool_name)
        ceiling = cfg.ceiling_for(request.tool_name)
        if ceiling is not None and charge > ceiling:
            _release_tokens()
            self._reject(run_id, request, RejectionReason.TOOL_CEILING)
            return self._rejected_result(request, RejectionReason.TOOL_CEILING)
        # 10. retry limit
        attempts = prior["attempts"] if prior else 0
        if attempts > cfg.max_retries:
            _release_tokens()
            self._reject(run_id, request, RejectionReason.RETRY_EXHAUSTED)
            return self._rejected_result(request, RejectionReason.RETRY_EXHAUSTED)
        # 11. atomic reservation (also enforces unknown-tool: no charge
        #     configured for a tool that is not in the catalogue)
        if request.tool_name not in cfg.tool_charges_microdollars:
            _release_tokens()
            self._reject(run_id, request, RejectionReason.UNKNOWN_TOOL)
            return self._rejected_result(request, RejectionReason.UNKNOWN_TOOL)
        reserve_status, reservation_id = self.ledger.try_reserve_ex(
            run_id, request.operation_id, request.worker_id,
            request.tool_name, charge, request.arguments,
            max_tool_calls=cfg.max_tool_calls)
        if reserve_status != "reserved":
            _release_tokens()
            if reserve_status == "duplicate":
                return (ToolResult(operation_id=request.operation_id,
                                   tool_name=request.tool_name, ok=False,
                                   error="operation already in flight or settled",
                                   actual_charge_microdollars=0),
                        AdmissionRecord(decision=AdmissionDecision.DUPLICATE,
                                        detail="concurrent duplicate"))
            reason = (RejectionReason.TOOL_CALL_LIMIT
                      if reserve_status == "tool_call_limit"
                      else RejectionReason.BUDGET_EXHAUSTED)
            self._reject(run_id, request, reason)
            return self._rejected_result(request, reason)

        admission = AdmissionRecord(decision=AdmissionDecision.ADMITTED,
                                    reservation_id=reservation_id,
                                    reserved_microdollars=charge)
        # Execute, with at most max_retries retries on transient failure.
        fail_mode = str(request.arguments.get("__fail__", ""))
        args = {k: v for k, v in request.arguments.items() if k != "__fail__"}
        if fail_mode in ("timeout", "unknown"):
            # Unknown outcome: the tool may or may not have run. The
            # reservation is RETAINED as a liability, never silently freed.
            self.ledger.settle(run_id, request.operation_id, reservation_id,
                               charge, kind="retained_liability")
            self.ledger.audit(run_id, "liability_retained",
                              {"operation_id": request.operation_id,
                               "mode": fail_mode, "amount_microdollars": charge})
            return (ToolResult(operation_id=request.operation_id,
                               tool_name=request.tool_name, ok=False,
                               error=f"outcome unknown ({fail_mode}); liability retained",
                               actual_charge_microdollars=charge,
                               settlement="retained"),
                    admission)
        if fail_mode == "transient":
            # Simulated transient failure on the first attempt; the
            # controller retries exactly once (max_retries = 1) and the
            # retry runs the real tool.
            self.ledger.bump_attempts(run_id, request.operation_id)
            self.ledger.audit(run_id, "retry",
                              {"operation_id": request.operation_id,
                               "reason": "transient failure, retry 1 of 1"})
            result = run_tool(request.tool_name, args, request.operation_id, charge)
        else:
            result = run_tool(request.tool_name, args, request.operation_id, charge)
        if result.ok:
            self.ledger.settle(run_id, request.operation_id, reservation_id,
                               result.actual_charge_microdollars, kind="charge")
            self.ledger.record_evidence(run_id, request.operation_id,
                                        {"tool": request.tool_name, "data": result.data})
            return result, admission
        # Deterministic failure: release the reservation and tokens.
        _release_tokens()
        self.ledger.settle(run_id, request.operation_id, reservation_id, 0,
                           kind="release")
        return result, admission

    def _reject(self, run_id: str, request: ToolCallRequest,
                reason: RejectionReason) -> None:
        self.ledger.record_rejection(run_id, request.operation_id,
                                     request.worker_id, request.tool_name,
                                     reason.value, request.arguments)
        self.ledger.audit(run_id, "rejected",
                          {"operation_id": request.operation_id,
                           "reason": reason.value})

    def _rejected_result(self, request: ToolCallRequest,
                         reason: RejectionReason) -> tuple[ToolResult, AdmissionRecord]:
        return (ToolResult(operation_id=request.operation_id,
                           tool_name=request.tool_name, ok=False,
                           error=f"rejected: {reason.value}"),
                AdmissionRecord(decision=AdmissionDecision.REJECTED, reason=reason))

    def _counter(self, run_id: str, counters: dict[str, int]) -> int:
        with self._counter_lock:
            return counters.get(run_id, 0)

    # -- summary ---------------------------------------------------------
    def summary(self, run_id: str) -> RunSummary:
        run = self.ledger.get_run(run_id)
        counts = self.ledger.counts(run_id)
        settled, active = self.ledger.spent_and_reserved(run_id)
        budget = run["budget_microdollars"] if run else self.config.budget_microdollars
        overspent = max(0, settled + counts["retained_microdollars"] - budget)
        return RunSummary(
            run_id=run_id,
            condition=run["condition"] if run else "",
            scenario_id=run["scenario_id"] if run else "",
            status=run["status"] if run else "unknown",
            spend_microdollars=settled,
            reserved_microdollars=active,
            budget_microdollars=budget,
            tool_calls=counts["tool_calls"],
            model_calls=self._counter(run_id, self._model_calls),
            tokens_used=self._counter(run_id, self._tokens_used),
            overspent_microdollars=overspent,
            rejected_calls=counts["rejected"],
            violations_blocked=counts.get("blocked", 0),
        )
