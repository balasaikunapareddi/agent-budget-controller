"""Deterministic output validation + rendering.

The model writes prose; this module decides what the user sees. Every
claim in the final plan must trace to a ledger evidence record (an
operation the controller admitted and settled *in this run*), and the
claimed supplier / price / compatibility / delivery must match the
evidence payload — citing an unrelated settled operation does not
launder a fabricated recommendation. A claim that fails any check is
dropped and listed as unverified; the renderer never repeats a model
assertion as fact.

Scope note: this validates the deterministic worker-pipeline plan.
The live coordinator's free-form prose is NOT passed through this
validator (see README Limitations).
"""

from __future__ import annotations

from .ledger import Ledger
from .models import SourcingPlan


def _evidence_data(ledger: Ledger, run_id: str, op_id: str) -> list[dict]:
    """Tool-result ``data`` dicts from evidence for (run_id, op_id)."""
    out = []
    for payload in ledger.evidence_for(run_id, op_id):
        data = payload.get("data") if isinstance(payload, dict) else None
        out.append(data if isinstance(data, dict) else payload)
    return out


def _supplier_matches(rec: dict, data_list: list[dict]) -> bool:
    sid = rec.get("supplier_id")
    if not sid:
        return False
    for data in data_list:
        if data.get("supplier_id") == sid:
            return True
        for entry in data.get("suppliers") or []:
            if isinstance(entry, dict) and entry.get("id") == sid:
                return True
    return False


def _field_matches(rec: dict, data_list: list[dict], field: str) -> bool:
    """True if the claim is absent/None or matches some evidence value."""
    claimed = rec.get(field)
    if claimed is None:
        return True
    return any(data.get(field) == claimed for data in data_list)


def validate_plan(plan: SourcingPlan, ledger: Ledger, run_id: str) -> tuple[SourcingPlan, list[str]]:
    """Drop recommendations whose claims don't match run evidence."""
    kept: list[dict] = []
    dropped: list[str] = []
    if plan.run_id and plan.run_id != run_id:
        dropped = [f"dropped unverified recommendation: {rec.get('supplier_id', '?')}"
                   f" (plan run_id {plan.run_id!r} != {run_id!r})"
                   for rec in plan.recommendations]
        notes = list(plan.notes) + dropped
        return plan.model_copy(update={"recommendations": [], "notes": notes}), dropped
    for rec in plan.recommendations:
        cited = rec.get("evidence_operation_ids") or (
            [rec["evidence_operation_id"]] if rec.get("evidence_operation_id") else [])
        data_list: list[dict] = []
        all_settled = bool(cited)
        for op_id in cited:
            op = ledger.record_operation(run_id, str(op_id))
            if op is None or op["status"] != "settled":
                all_settled = False
                break
            data_list.extend(_evidence_data(ledger, run_id, str(op_id)))
        ok = (
            all_settled
            and bool(data_list)
            and _supplier_matches(rec, data_list)
            and _field_matches(rec, data_list, "unit_price_usd")
            and _field_matches(rec, data_list, "compatible")
            and _field_matches(rec, data_list, "estimated_days")
        )
        if ok:
            kept.append(rec)
        else:
            dropped.append(
                f"dropped unverified recommendation: {rec.get('supplier_id', '?')}")
    notes = list(plan.notes) + dropped
    return plan.model_copy(update={"recommendations": kept, "notes": notes}), dropped


def render_plan(plan: SourcingPlan) -> str:
    from .money import fmt_money

    lines = [
        f"# Sourcing comparison: {plan.equipment}",
        "",
        f"Budget: {fmt_money(plan.budget_microdollars)} | "
        f"Simulated spend: {fmt_money(plan.spend_microdollars)}"
        + (" | PARTIAL — some work was refused or failed" if plan.partial else ""),
        "",
    ]
    if not plan.recommendations:
        lines.append("No verified recommendations — the budget was exhausted "
                     "or all tool calls were refused.")
    for rec in plan.recommendations:
        lines.append(
            f"- {rec.get('supplier_id', '?')} — unit "
            f"${rec.get('unit_price_usd', '?')}, "
            f"compatible: {rec.get('compatible', '?')}, "
            f"delivery ~{rec.get('estimated_days', '?')} days "
            f"(evidence: {rec.get('evidence_operation_id', '?')})")
    if plan.notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in plan.notes]
    return "\n".join(lines)
