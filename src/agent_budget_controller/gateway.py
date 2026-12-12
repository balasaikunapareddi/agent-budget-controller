"""Metered model gateway: every model call is counted and costed.

Two backends share one interface:
- StubModel: deterministic, scripted — the offline experiment backend.
  It never calls a network and its "tokens" are counted from its
  scripted output, so the 225-run benchmark is reproducible.
- LiteLLMModelGateway: real Gemini (gemini-3.5-flash-lite, free tier)
  through LiteLLM. The key comes from GEMINI_API_KEY in the
  environment; it is never logged, printed, or stored.

Estimated inference cost is SIMULATED accounting for the budget
(config.model_cost_per_1k_tokens_microdollars). It is not a provider
bill — Gemini free-tier calls cost $0 in reality.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class ModelCall:
    prompt: str
    text: str
    input_tokens: int
    output_tokens: int
    estimated_cost_microdollars: int


@dataclass
class StubModel:
    """Deterministic scripted model for offline runs and tests.

    ``script`` maps a prompt keyword to the response text. The response
    is returned verbatim every time, so benchmark runs are identical
    across repetitions.
    """

    script: dict[str, str] = field(default_factory=dict)
    default_text: str = "No scripted response for this prompt."
    calls: int = 0

    def complete(self, prompt: str, system_prompt: str = "") -> ModelCall:
        self.calls += 1
        text = self.default_text
        for keyword, response in self.script.items():
            if keyword.lower() in prompt.lower():
                text = response
                break
        in_tokens = estimate_tokens(system_prompt + prompt)
        out_tokens = estimate_tokens(text)
        return ModelCall(prompt=prompt, text=text, input_tokens=in_tokens,
                         output_tokens=out_tokens,
                         estimated_cost_microdollars=0)


@dataclass
class MeteredModelGateway:
    """Wraps a model backend; counts calls/tokens and estimates cost."""

    model: object  # StubModel or LiteLLM-backed callable
    model_id: str = "gemini/gemini-3.5-flash-lite"
    cost_per_1k_tokens_microdollars: int = 1_000
    calls: int = 0
    total_tokens: int = 0
    total_estimated_cost_microdollars: int = 0

    def complete(self, prompt: str, system_prompt: str = "") -> ModelCall:
        if isinstance(self.model, StubModel):
            call = self.model.complete(prompt, system_prompt)
        else:
            call = self._litellm_complete(prompt, system_prompt)
        tokens = call.input_tokens + call.output_tokens
        cost = (tokens * self.cost_per_1k_tokens_microdollars) // 1000
        self.calls += 1
        self.total_tokens += tokens
        self.total_estimated_cost_microdollars += cost
        return ModelCall(prompt=prompt, text=call.text,
                         input_tokens=call.input_tokens,
                         output_tokens=call.output_tokens,
                         estimated_cost_microdollars=cost)

    def _litellm_complete(self, prompt: str, system_prompt: str) -> ModelCall:
        import litellm

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = litellm.completion(model=self.model_id, messages=messages)
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        if usage is not None:
            in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        else:
            in_tokens = estimate_tokens(system_prompt + prompt)
            out_tokens = estimate_tokens(text)
        return ModelCall(prompt=prompt, text=text, input_tokens=in_tokens,
                         output_tokens=out_tokens,
                         estimated_cost_microdollars=0)


def gemini_gateway(cost_per_1k_tokens_microdollars: int = 1_000) -> MeteredModelGateway:
    """Build a live Gemini gateway. Fails loudly without GEMINI_API_KEY —
    the real path never silently falls back to the stub."""
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Get a free key at Google AI Studio "
            "(https://aistudio.google.com). For offline runs use the stub backend.")
    return MeteredModelGateway(model=object(), model_id="gemini/gemini-3.5-flash-lite",
                               cost_per_1k_tokens_microdollars=cost_per_1k_tokens_microdollars)


def parse_tool_plan(text: str) -> list[dict]:
    """Parse a model response that lists tool calls as JSON.

    The model proposes; the controller disposes. Malformed lines are
    dropped and reported by the caller — they never become tool calls.
    """
    plans: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "tool" in obj:
            plans.append(obj)
    return plans
