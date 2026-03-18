from __future__ import annotations

from dataclasses import dataclass
from typing import Any


BLOCKLIST_TERMS = [
    "buy",
    "purchase",
    "delete",
    "remove",
    "send",
    "submit order",
    "confirm payment",
]


@dataclass
class SideEffectOutcome:
    allowed: bool
    reason: str = ""


def _text_has_blocked_terms(text: str) -> bool:
    text = text.lower()
    return any(term in text for term in BLOCKLIST_TERMS)


def is_search_form(action: dict[str, Any]) -> bool:
    target_text = str(action.get("target_text", "")).lower()
    return "search" in target_text


def apply_side_effect_policy(policy: str, action: dict[str, Any]) -> SideEffectOutcome:
    if policy == "allow_all":
        return SideEffectOutcome(allowed=True)

    if policy == "block_mutations":
        action_type = str(action.get("action_type", "")).lower()
        target_text = str(action.get("target_text", ""))
        if action_type in {"submit", "click"} and _text_has_blocked_terms(target_text):
            if is_search_form(action):
                return SideEffectOutcome(allowed=True)
            return SideEffectOutcome(allowed=False, reason="side_effect_blocked")
        return SideEffectOutcome(allowed=True)

    if policy == "dry_run":
        return SideEffectOutcome(allowed=True, reason="dry_run")

    return SideEffectOutcome(allowed=False, reason=f"invalid_side_effect_policy:{policy}")


def is_mutating_http_method(method: str) -> bool:
    return method.upper() in {"POST", "PUT", "DELETE"}
