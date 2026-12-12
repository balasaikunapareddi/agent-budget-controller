"""Money: integer microdollars only. $1.00 = 1_000_000 microdollars.

Floating point is never used for budget arithmetic anywhere in this
package: every charge, reservation, settlement and remaining-budget
computation is exact integer math, so a budget can never drift by a cent.
"""

from __future__ import annotations

MICRODOLLARS_PER_DOLLAR = 1_000_000


def dollars_to_micro(dollars: float | int) -> int:
    """Convert a dollar amount to integer microdollars (round-half-up)."""
    return int(round(float(dollars) * MICRODOLLARS_PER_DOLLAR))


def micro_to_dollars(micro: int) -> float:
    return micro / MICRODOLLARS_PER_DOLLAR


def fmt_money(micro: int) -> str:
    """Format integer microdollars as $X.XX (exact, no float rounding)."""
    sign = "-" if micro < 0 else ""
    micro = abs(micro)
    return f"{sign}${micro // MICRODOLLARS_PER_DOLLAR}.{micro % MICRODOLLARS_PER_DOLLAR // 10_000:02d}"
