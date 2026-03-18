from __future__ import annotations

import json
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from webdatagen.element_extractor import ElementExtractor, hash_elements, visible_elements
from webdatagen.graph_ops import verify_landing_signature
from webdatagen.side_effect_policy import is_mutating_http_method
from webdatagen.types import ActionCandidate, Config, StateCapture, StateNode


@dataclass
class MaterializationResult:
    page: Any
    replay_fallback: bool
    landing_similarity: float
    _context: Any = None

    def close(self) -> None:
        try:
            if self.page is not None:
                self.page.close()
        except Exception:
            pass
        try:
            if self._context is not None:
                self._context.close()
        except Exception:
            pass


@dataclass
class ActionExecutionResult:
    capture: StateCapture
    execution_ok: bool
    error_type: str
    error_message: str
    latency_ms: int


class WebNavigator:
    def __init__(self, config: Config, extractor: ElementExtractor | None = None) -> None:
        self.config = config
        self.extractor = extractor or ElementExtractor()
        self._playwright = None
        self._browser = None
        self._blocked_requests: list[dict[str, Any]] = []

    def _ensure_browser(self) -> None:
        if self._browser is not None:
            return
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:  # pragma: no cover - depends on runtime env
            raise RuntimeError("Playwright is required for web navigation") from exc

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.config.browser_headless)

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None

    def open_root(self, url: str) -> MaterializationResult:
        self._ensure_browser()
        context = self._new_context(storage_state=None)
        page = context.new_page()
        page.set_default_navigation_timeout(self.config.navigation_timeout_ms)
        page.goto(url)
        return MaterializationResult(page=page, replay_fallback=False, landing_similarity=1.0, _context=context)

    def materialize_parent(
        self,
        parent_state: StateNode,
        parent_dom_pairs: set[tuple[str, str]],
        landing_threshold: float,
        replay_callback: Callable[[Any], None] | None = None,
    ) -> MaterializationResult:
        self._ensure_browser()
        storage_state = self._load_json(parent_state.storage_state_path)
        context = self._new_context(storage_state=storage_state if storage_state else None)
        page = context.new_page()
        page.set_default_navigation_timeout(self.config.navigation_timeout_ms)
        page.goto(parent_state.url)
        self.restore_session_storage(page, parent_state.session_storage_path)

        current_pairs = self._extract_dom_pairs(page)
        ok, score = verify_landing_signature(
            parent_url=parent_state.url,
            current_url=page.url,
            parent_dom_pairs=parent_dom_pairs,
            current_dom_pairs=current_pairs,
            threshold=landing_threshold,
        )
        if ok:
            return MaterializationResult(page=page, replay_fallback=False, landing_similarity=score, _context=context)

        if replay_callback is not None:
            replay_callback(page)
            current_pairs = self._extract_dom_pairs(page)
            _, score = verify_landing_signature(
                parent_url=parent_state.url,
                current_url=page.url,
                parent_dom_pairs=parent_dom_pairs,
                current_dom_pairs=current_pairs,
                threshold=landing_threshold,
            )

        return MaterializationResult(page=page, replay_fallback=True, landing_similarity=score, _context=context)

    def execute_action(self, page: Any, action: ActionCandidate) -> ActionExecutionResult:
        started = time.time()
        execution_ok, error_type, error_message = self.replay_action(page, action)
        capture = self.capture_state_artifacts(page)
        latency_ms = int((time.time() - started) * 1000)
        return ActionExecutionResult(
            capture=capture,
            execution_ok=execution_ok,
            error_type=error_type,
            error_message=error_message,
            latency_ms=latency_ms,
        )

    def replay_action(self, page: Any, action: ActionCandidate) -> tuple[bool, str, str]:
        try:
            target = action.target_element_id or ""
            if action.action_type == "click" and target:
                page.locator(target).first.click()
            elif action.action_type == "type" and target:
                page.locator(target).first.fill(action.input_value or "")
            elif action.action_type == "select" and target:
                page.locator(target).first.select_option(action.input_value or "")
            elif action.action_type == "scroll":
                page.mouse.wheel(0, 800)
            elif action.action_type == "back":
                page.go_back()
            elif action.action_type == "wait":
                page.wait_for_timeout(1000)
            else:
                page.wait_for_timeout(250)
        except Exception as exc:
            return False, type(exc).__name__, str(exc)
        return True, "", ""

    def capture_state_artifacts(self, page: Any) -> StateCapture:
        url = page.url
        html = page.content()
        screenshot_bytes = page.screenshot(
            type=self.config.screenshot_format,
            timeout=self.config.screenshot_timeout_ms,
            animations="disabled",
        )
        elements = self.extractor.extract(page)
        visible = visible_elements(elements)
        dom_hash = sha256(html.encode("utf-8", errors="ignore")).hexdigest()
        key_elements_hash = hash_elements(
            [
                {
                    "tag": e.get("tag", ""),
                    "role": e.get("role", ""),
                    "text": e.get("text", ""),
                    "selector": e.get("selector", ""),
                }
                for e in visible
            ]
        )

        viewport_payload = {
            "viewport": page.viewport_size or {},
            "scroll_x": page.evaluate("() => window.scrollX") if hasattr(page, "evaluate") else 0,
            "scroll_y": page.evaluate("() => window.scrollY") if hasattr(page, "evaluate") else 0,
        }
        viewport_hash = sha256(json.dumps(viewport_payload, sort_keys=True).encode("utf-8")).hexdigest()

        return StateCapture(
            url=url,
            netloc=urlparse(url).netloc.lower(),
            title=page.title(),
            dom_hash=dom_hash,
            key_elements_hash=key_elements_hash,
            viewport_hash=viewport_hash,
            screenshot_bytes=screenshot_bytes,
            html=html,
            elements=elements,
            dom_pairs=self._extract_dom_pairs(page),
            storage_state=page.context.storage_state(),
            session_storage=self.capture_session_storage(page),
        )

    def capture_session_storage(self, page: Any) -> dict[str, str]:
        try:
            data = page.evaluate("() => JSON.stringify(sessionStorage)")
            parsed = json.loads(data) if data else {}
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            return {}
        return {}

    def restore_session_storage(self, page: Any, session_storage_path: str) -> None:
        payload = self._load_json(session_storage_path) or {}
        data = json.dumps(payload)
        page.evaluate(
            """(serialized) => {
                const data = JSON.parse(serialized);
                sessionStorage.clear();
                for (const [k, v] of Object.entries(data)) {
                    sessionStorage.setItem(k, String(v));
                }
            }""",
            data,
        )

    def _extract_dom_pairs(self, page: Any) -> set[tuple[str, str]]:
        try:
            rows = page.evaluate(
                """() =>
                Array.from(document.querySelectorAll('*')).map(el => [
                    el.tagName.toLowerCase(),
                    el.id || ''
                ])"""
            )
            if not isinstance(rows, list):
                return set()
            pairs: set[tuple[str, str]] = set()
            for row in rows:
                if isinstance(row, list) and len(row) == 2:
                    pairs.add((str(row[0]), str(row[1])))
            return pairs
        except Exception:
            return set()

    def _new_context(self, storage_state: dict[str, Any] | None) -> Any:
        context = self._browser.new_context(
            storage_state=storage_state,
            ignore_https_errors=self.config.allow_insecure_certs,
        )
        if self.config.side_effect_policy == "dry_run":
            context.route("**/*", self._route_handler)
        return context

    def _route_handler(self, route: Any, request: Any) -> None:
        try:
            method = request.method
            url = request.url
        except Exception:
            route.continue_()
            return

        if is_mutating_http_method(method):
            self._blocked_requests.append(
                {
                    "method": method,
                    "url": url,
                    "timestamp": time.time(),
                }
            )
            route.abort()
            return
        route.continue_()

    def pop_blocked_requests(self) -> list[dict[str, Any]]:
        rows = list(self._blocked_requests)
        self._blocked_requests.clear()
        return rows

    def _load_json(self, path: str) -> dict[str, Any]:
        if not path:
            return {}
        p = Path(path)
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text())
            if isinstance(data, dict):
                return data
        except Exception:
            return {}
        return {}
