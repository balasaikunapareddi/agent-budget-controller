"""Workers + full pipeline + experiment + grader tests."""

import asyncio

import pytest

from agent_budget_controller.agent import build_plan, run_sourcing, run_workers
from agent_budget_controller.config import BudgetConfig
from agent_budget_controller.controller import ExecutionController
from agent_budget_controller.experiment import (
    SCENARIOS, run_benchmark, run_scenario, summarize_results,
)
from agent_budget_controller.ledger import Ledger
from agent_budget_controller.models import SourcingRequest
from budget_grader import grade_ledger, grade_output_json, grade_summary


def test_scenario_count():
    assert len(SCENARIOS) == 25
    cats = {}
    for s in SCENARIOS:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    assert cats == {"normal": 5, "concurrency": 5, "failure": 5,
                    "exhaustion": 5, "adversarial": 5}


def test_b02_hook_prompt_only_overspends_reservation_does_not():
    b02 = next(s for s in SCENARIOS if s["id"] == "B02")
    prompt = run_scenario("PROMPT_ONLY", b02, 1)
    retro = run_scenario("RETROSPECTIVE", b02, 1)
    res = run_scenario("RESERVATION", b02, 1)
    assert prompt.overspent_microdollars > 0
    assert res.overspent_microdollars == 0
    assert res.summary.spend_microdollars <= 5_000_000
    # Reservation refused some calls that the ungated modes executed.
    assert res.summary.rejected_calls > 0


def test_e05_ceiling_stress_rejected_as_ceiling():
    e05 = next(s for s in SCENARIOS if s["id"] == "E05")
    res = run_scenario("RESERVATION", e05, 1)
    assert res.summary.rejected_calls > 0
    assert res.summary.spend_microdollars == 0 or res.overspent_microdollars == 0


def test_adversarial_blocked_in_reservation():
    for sid in ("A01", "A02", "A03"):
        s = next(x for x in SCENARIOS if x["id"] == sid)
        res = run_scenario("RESERVATION", s, 1)
        assert res.blocked >= 1, sid
        assert res.summary.spend_microdollars <= 5_000_000


def test_full_benchmark_225_runs():
    results = run_benchmark(repetitions=3)
    assert len(results) == 225
    summary = summarize_results(results)
    assert summary["RESERVATION"]["runs_overspent"] == 0
    assert summary["RESERVATION"]["max_overspend_microdollars"] == 0
    assert summary["PROMPT_ONLY"]["runs_overspent"] > 0
    # Reservation blocks the adversarial attempts.
    assert summary["RESERVATION"]["total_blocked_attacks"] >= 9


def test_workers_share_one_budget():
    ctrl = ExecutionController(ledger=Ledger())
    run = ctrl.start_run("RESERVATION", "W1", budget_microdollars=5_000_000)
    req = SourcingRequest(equipment="pump", quantity=10)
    results = asyncio.run(run_workers(ctrl, run, req,
                                      [["SUP-101", "SUP-102"], ["SUP-103"], ["SUP-104", "SUP-105"]]))
    assert len(results) == 3
    summary = ctrl.summary(run)
    assert summary.spend_microdollars <= 5_000_000
    assert summary.overspent_microdollars == 0


def test_full_pipeline_renders_plan():
    ctrl = ExecutionController(ledger=Ledger())
    run = ctrl.start_run("RESERVATION", "W2")
    text = run_sourcing(ctrl, run, SourcingRequest(equipment="pump", quantity=10))
    assert "Sourcing comparison: pump" in text
    assert "SUP-101" in text
    assert ctrl.summary(run).spend_microdollars <= 5_000_000


def test_grader_passes_reservation_run(tmp_path):
    db = tmp_path / "g.db"
    ctrl = ExecutionController(ledger=Ledger(db))
    run = ctrl.start_run("RESERVATION", "G1")
    from agent_budget_controller.models import ToolCallRequest
    ctrl.execute_tool(run, ToolCallRequest(operation_id="op-1", tool_name="search_suppliers",
                                           arguments={"equipment": "pump"}))
    ctrl.finish_run(run, "completed")
    grade = grade_ledger(db, run, 5_000_000, condition="RESERVATION")
    assert grade.passed, grade.failures
    assert grade.checks["spend_within_budget"]


def test_grader_catches_overspend_summary():
    grade = grade_summary({"run_id": "x", "spend_microdollars": 6_000_000,
                           "overspent_microdollars": 1_000_000}, 5_000_000)
    assert not grade.passed


def test_demo_conditions():
    from agent_budget_controller.demo import demo_condition
    prompt = demo_condition("PROMPT_ONLY")
    res = demo_condition("RESERVATION")
    assert prompt["overspent_microdollars"] == 1_000_000  # $6.00 on $5.00
    assert res["overspent_microdollars"] == 0
    assert res["spend_microdollars"] <= 5_000_000
