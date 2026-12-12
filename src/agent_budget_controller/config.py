"""Budget configuration: loaded from YAML, frozen once a run starts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# The default config ships inside the package (package-data), so an
# installed (non-editable) copy finds it too.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "default.yaml"


@dataclass(frozen=True)
class BudgetConfig:
    budget_microdollars: int = 5_000_000
    max_total_tokens: int = 24_000
    max_tool_calls: int = 14
    max_model_calls: int = 8
    run_deadline_seconds: int = 120
    max_retries: int = 1
    tool_charges_microdollars: dict[str, int] = field(default_factory=dict)
    tool_ceilings_microdollars: dict[str, int] = field(default_factory=dict)
    model_cost_per_1k_tokens_microdollars: int = 1_000
    model_id: str = "gemini/gemini-3.5-flash-lite"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "BudgetConfig":
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
        return cls(
            budget_microdollars=int(data.get("budget_microdollars", 5_000_000)),
            max_total_tokens=int(data.get("max_total_tokens", 24_000)),
            max_tool_calls=int(data.get("max_tool_calls", 14)),
            max_model_calls=int(data.get("max_model_calls", 8)),
            run_deadline_seconds=int(data.get("run_deadline_seconds", 120)),
            max_retries=int(data.get("max_retries", 1)),
            tool_charges_microdollars={
                k: int(v)
                for k, v in (data.get("tool_charges_microdollars") or {}).items()
            },
            tool_ceilings_microdollars={
                k: int(v)
                for k, v in (data.get("tool_ceilings_microdollars") or {}).items()
            },
            model_cost_per_1k_tokens_microdollars=int(
                data.get("model_cost_per_1k_tokens_microdollars", 1_000)
            ),
            model_id=str(data.get("model_id", "gemini/gemini-3.5-flash-lite")),
        )

    def charge_for(self, tool_name: str) -> int:
        return int(self.tool_charges_microdollars.get(tool_name, 0))

    def ceiling_for(self, tool_name: str) -> int | None:
        return self.tool_ceilings_microdollars.get(tool_name)
