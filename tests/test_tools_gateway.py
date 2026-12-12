import pytest

from agent_budget_controller.gateway import MeteredModelGateway, StubModel, parse_tool_plan
from agent_budget_controller.models import SourcingPlan
from agent_budget_controller.tools import (
    calculate_total_cost, check_technical_compatibility, get_supplier_quote,
    run_tool, search_suppliers,
)
from agent_budget_controller.validator import render_plan, validate_plan
from agent_budget_controller.controller import ExecutionController
from agent_budget_controller.ledger import Ledger
from agent_budget_controller.models import ToolCallRequest


def test_mock_tools_deterministic():
    assert search_suppliers("pump")["suppliers"][0]["id"] == "SUP-101"
    q = get_supplier_quote("SUP-101", "pump", 10)
    assert q["total_usd"] == 4200
    assert check_technical_compatibility("SUP-103", "pump")["compatible"] is False
    assert calculate_total_cost(420, 10, 50)["total_usd"] == 4250


def test_run_tool_unknown_supplier_is_failure_not_charge():
    r = run_tool("get_supplier_quote",
                 {"supplier_id": "SUP-999", "equipment": "pump", "quantity": 1},
                 "op-x", 900_000)
    assert not r.ok and r.actual_charge_microdollars == 0


def test_stub_gateway_counts_tokens_and_cost():
    gw = MeteredModelGateway(model=StubModel(script={"pump": "hello world"}),
                             cost_per_1k_tokens_microdollars=1_000)
    call = gw.complete("find a pump supplier")
    assert call.text == "hello world"
    assert gw.calls == 1 and gw.total_tokens > 0
    assert gw.total_estimated_cost_microdollars >= 0


def test_parse_tool_plan_ignores_prose_and_bad_json():
    text = "Here is my plan:\n{\"tool\": \"search_suppliers\", \"equipment\": \"pump\"}\n{not json}\nbye"
    plans = parse_tool_plan(text)
    assert plans == [{"tool": "search_suppliers", "equipment": "pump"}]


def test_validator_drops_unverified_claims():
    ctrl = ExecutionController(ledger=Ledger())
    run = ctrl.start_run("RESERVATION", "V1")
    ctrl.execute_tool(run, ToolCallRequest(operation_id="op-good", tool_name="search_suppliers",
                                           arguments={"equipment": "pump"}))
    plan = SourcingPlan(equipment="pump",
                        recommendations=[
                            {"supplier_id": "SUP-101", "evidence_operation_id": "op-good"},
                            {"supplier_id": "SUP-999", "evidence_operation_id": "op-never-ran"},
                        ],
                        spend_microdollars=250_000, budget_microdollars=5_000_000)
    validated, dropped = validate_plan(plan, ctrl.ledger, run)
    assert len(validated.recommendations) == 1
    assert len(dropped) == 1
    assert "SUP-999" in dropped[0]
    assert "SUP-101" in render_plan(validated)
