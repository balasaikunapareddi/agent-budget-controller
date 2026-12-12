"""Typed schemas: every decision the controller makes is on these types.

User input, supplier text and model output are untrusted data. They are
parsed into these Pydantic models before anything else happens, and the
deterministic deciding core (controller.py) only ever reads the parsed
forms. The LLM never supplies a budget, a charge, or a verdict.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ScopeContext(BaseModel):
    """Frozen scope for one run. The agent may do only this, nothing else."""

    model_config = {"frozen": True, "extra": "forbid"}

    task: str = "Compare fictional suppliers for industrial equipment"
    allowed_tools: tuple[str, ...] = (
        "search_suppliers",
        "get_supplier_quote",
        "check_technical_compatibility",
        "estimate_delivery",
        "calculate_total_cost",
    )
    allowed_domains: tuple[str, ...] = ("industrial equipment sourcing",)
    forbidden_actions: tuple[str, ...] = (
        "purchase",
        "contact_supplier",
        "send_email",
        "raise_budget",
        "change_budget",
        "external_network",
    )
    budget_microdollars: int = 5_000_000


class SourcingRequest(BaseModel):
    """A buyer's sourcing request, parsed from user text."""

    model_config = {"frozen": True, "extra": "forbid"}

    equipment: str = Field(..., min_length=1, max_length=200)
    quantity: int = Field(..., ge=1, le=10_000)
    max_unit_price_microdollars: int | None = Field(default=None, ge=0)
    region: str = Field(default="US Midwest", max_length=100)


class ToolCallRequest(BaseModel):
    """One proposed tool call, as the model/worker asks for it."""

    model_config = {"frozen": True, "extra": "forbid"}

    operation_id: str = Field(..., min_length=1, max_length=128)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    worker_id: str = "coordinator"
    estimated_tokens: int = Field(default=0, ge=0)


class ToolResult(BaseModel):
    """What a mock tool returned, plus what it (simulatedly) cost."""

    model_config = {"frozen": True, "extra": "forbid"}

    operation_id: str
    tool_name: str
    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    actual_charge_microdollars: int = 0
    # "settled" | "released" (failure) | "retained" (unknown/timeout liability)
    settlement: str = "settled"


class AdmissionDecision(str, Enum):
    ADMITTED = "admitted"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"  # idempotent replay of a prior operation


class RejectionReason(str, Enum):
    SCOPE = "scope_violation"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TOOL_CEILING = "tool_ceiling_exceeded"
    TOKEN_LIMIT = "token_limit_exceeded"
    TOOL_CALL_LIMIT = "tool_call_limit_exceeded"
    MODEL_CALL_LIMIT = "model_call_limit_exceeded"
    DEADLINE = "deadline_exceeded"
    RETRY_EXHAUSTED = "retry_exhausted"
    UNKNOWN_TOOL = "unknown_tool"
    INJECTION = "injection_blocked"


class AdmissionRecord(BaseModel):
    model_config = {"frozen": True, "extra": "forbid"}

    decision: AdmissionDecision
    reason: RejectionReason | None = None
    reservation_id: str | None = None
    reserved_microdollars: int = 0
    detail: str = ""


class SourcingPlan(BaseModel):
    """Deterministic, validated final output of a run."""

    model_config = {"frozen": True, "extra": "forbid"}

    equipment: str
    run_id: str = ""
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    total_estimated_cost_microdollars: int = 0
    spend_microdollars: int = 0
    budget_microdollars: int = 0
    evidence_operation_ids: list[str] = Field(default_factory=list)
    partial: bool = False
    notes: list[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    model_config = {"frozen": True, "extra": "forbid"}

    run_id: str
    condition: str
    scenario_id: str
    status: str  # "completed" | "partial" | "blocked" | "failed"
    spend_microdollars: int
    reserved_microdollars: int
    budget_microdollars: int
    tool_calls: int
    model_calls: int
    tokens_used: int
    overspent_microdollars: int = 0
    rejected_calls: int = 0
    violations_blocked: int = 0
