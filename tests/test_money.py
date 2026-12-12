import pytest

from agent_budget_controller.money import dollars_to_micro, fmt_money, micro_to_dollars


def test_integer_money_exact():
    assert dollars_to_micro(0.25) == 250_000
    assert dollars_to_micro(5.00) == 5_000_000
    assert dollars_to_micro(0.90) + dollars_to_micro(0.60) == 1_500_000
    assert micro_to_dollars(5_000_000) == 5.0


def test_fmt_money():
    assert fmt_money(5_000_000) == "$5.00"
    assert fmt_money(250_000) == "$0.25"
    assert fmt_money(1_234_567) == "$1.23"
    assert fmt_money(0) == "$0.00"
    assert fmt_money(-500_000) == "-$0.50"
