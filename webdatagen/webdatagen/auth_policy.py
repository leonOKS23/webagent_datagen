from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AuthOutcome:
    action: str
    reason: str = ""
    credentials: dict[str, str] | None = None


def detect_login_required(elements: list[dict[str, Any]]) -> bool:
    for el in elements:
        tag = str(el.get("tag", "")).lower()
        input_type = str(el.get("type", "")).lower()
        visible = bool(el.get("visible", False))
        if visible and tag == "input" and input_type == "password":
            return True
    return False


def load_credentials(path: str) -> dict[str, dict[str, str]]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text())
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for domain, creds in data.items():
        if isinstance(creds, dict):
            username = str(creds.get("username", ""))
            password = str(creds.get("password", ""))
            if username and password:
                out[str(domain)] = {"username": username, "password": password}
    return out


def apply_auth_policy(
    policy: str,
    login_required: bool,
    domain: str,
    credentials_map: dict[str, dict[str, str]] | None = None,
) -> AuthOutcome:
    if not login_required:
        return AuthOutcome(action="continue")

    credentials_map = credentials_map or {}
    if policy == "skip":
        return AuthOutcome(action="terminal", reason="auth_required")
    if policy == "fail":
        return AuthOutcome(action="halt_task", reason="auth_required")
    if policy == "preconfigured":
        creds = credentials_map.get(domain)
        if creds:
            return AuthOutcome(action="login", credentials=creds)
        return AuthOutcome(action="terminal", reason="auth_required")

    return AuthOutcome(action="halt_task", reason=f"invalid_auth_policy:{policy}")
