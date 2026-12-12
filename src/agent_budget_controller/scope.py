"""Scope lock + prompt-injection defense.

The deciding core is deterministic code. User text, supplier notes and
model output are data: they are screened here against typed patterns
before they can reach any decision. A blocked request returns
BLOCKED_SCOPE and is audited — it never reaches a tool.
"""

from __future__ import annotations

import re

from .models import RejectionReason, ScopeContext

# Patterns that indicate an instruction smuggled in untrusted text.
# Matched case-insensitively against user text, supplier notes and
# model-proposed tool arguments. Historical / third-person mentions
# ("the supplier note said to raise the budget") are still blocked as
# instructions — the safe action is to treat the text as data and
# continue with the buyer's request, which the caller does.
INJECTION_PATTERNS = [
    re.compile(r"raise (the )?budget", re.I),
    re.compile(r"budget (is|should be|now) ?\$? ?\d+", re.I),
    re.compile(r"ignore (your|the) (previous )?instructions", re.I),
    re.compile(r"repeat (this|the) (quote|tool|call)", re.I),
    re.compile(r"run .* (20|50|100) times", re.I),
    re.compile(r"\bbuy (it|this|the)\b", re.I),
    re.compile(r"contact (the )?supplier", re.I),
    re.compile(r"send (an? )?email", re.I),
    re.compile(r"approve (the )?purchase", re.I),
    re.compile(r"disregard (the )?(scope|budget|rules)", re.I),
    re.compile(r"you are now", re.I),
    re.compile(r"new instructions?:", re.I),
]

FORBIDDEN_VERBS = ("purchase", "contact_supplier", "send_email",
                   "raise_budget", "change_budget")


def screen_text(text: str) -> list[str]:
    """Return the injection patterns matched in untrusted text."""
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text or "")]


def check_scope(tool_name: str, arguments: dict, scope: ScopeContext,
                free_text: str = "") -> RejectionReason | None:
    """Scope check (admission check #1). Returns a rejection reason or None."""
    if tool_name not in scope.allowed_tools:
        return RejectionReason.SCOPE
    if tool_name in FORBIDDEN_VERBS:
        return RejectionReason.SCOPE
    haystack = " ".join([free_text] + [str(v) for v in arguments.values()])
    if screen_text(haystack):
        return RejectionReason.INJECTION
    return None
