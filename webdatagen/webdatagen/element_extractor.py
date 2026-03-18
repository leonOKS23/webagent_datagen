from __future__ import annotations

import hashlib
import json
from typing import Any


INTERACTIVE_SELECTOR = ", ".join(
    [
        "a",
        "button",
        "input",
        "select",
        "textarea",
        "[role='button']",
        "[onclick]",
    ]
)


def role_selector(role: str, name: str) -> str:
    role = role.strip()
    if not role:
        return ""
    if not name:
        return f"role={role}"
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'role={role}[name="{escaped}"]'


def in_viewport(bbox: dict[str, float] | None, viewport: dict[str, int] | None) -> bool:
    if not bbox or not viewport:
        return False
    x = float(bbox.get("x", 0))
    y = float(bbox.get("y", 0))
    w = float(bbox.get("width", 0))
    h = float(bbox.get("height", 0))
    vw = int(viewport.get("width", 0))
    vh = int(viewport.get("height", 0))
    if w <= 0 or h <= 0:
        return False
    return not (x + w < 0 or y + h < 0 or x > vw or y > vh)


def hash_elements(elements: list[dict[str, Any]]) -> str:
    canonical = json.dumps(elements, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def visible_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in elements if bool(e.get("visible", False))]


class ElementExtractor:
    def extract(self, page: Any) -> list[dict[str, Any]]:
        ax_elements = self._extract_from_accessibility(page)
        dom_elements = self._extract_from_dom(page)

        merged: dict[str, dict[str, Any]] = {}
        for el in ax_elements + dom_elements:
            key = el.get("selector") or el.get("element_id") or f"{el.get('tag','')}-{el.get('text','')}"
            merged[key] = {**merged.get(key, {}), **el}

        return list(merged.values())

    def _extract_from_accessibility(self, page: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            snapshot = page.accessibility.snapshot()  # type: ignore[attr-defined]
        except Exception:
            return out

        def walk(node: dict[str, Any]) -> None:
            role = str(node.get("role", ""))
            name = str(node.get("name", ""))
            if role in {"button", "link", "textbox", "combobox", "checkbox", "radio"}:
                selector = role_selector(role, name)
                out.append(
                    {
                        "element_id": selector,
                        "role": role,
                        "tag": "",
                        "text": name,
                        "selector": selector,
                        "visible": True,
                        "enabled": not bool(node.get("disabled", False)),
                        "in_viewport": True,
                    }
                )
            for child in node.get("children", []) or []:
                if isinstance(child, dict):
                    walk(child)

        if isinstance(snapshot, dict):
            walk(snapshot)
        return out

    def _extract_from_dom(self, page: Any) -> list[dict[str, Any]]:
        elements: list[dict[str, Any]] = []
        try:
            handles = page.query_selector_all(INTERACTIVE_SELECTOR)
            viewport = page.viewport_size or {}
        except Exception:
            return elements

        for idx, handle in enumerate(handles):
            try:
                text = (handle.inner_text() or "").strip()
            except Exception:
                text = ""
            try:
                tag = str(handle.evaluate("el => el.tagName.toLowerCase()"))
            except Exception:
                tag = ""
            try:
                role = str(handle.get_attribute("role") or "")
            except Exception:
                role = ""
            try:
                etype = str(handle.get_attribute("type") or "")
            except Exception:
                etype = ""
            try:
                disabled = bool(handle.is_disabled())
            except Exception:
                disabled = False
            try:
                visible = bool(handle.is_visible())
            except Exception:
                visible = True
            try:
                bbox = handle.bounding_box()
            except Exception:
                bbox = None

            selector = self._selector_for_handle(handle)
            if not selector:
                continue
            elements.append(
                {
                    "element_id": selector,
                    "tag": tag,
                    "role": role,
                    "type": etype,
                    "text": text,
                    "selector": selector,
                    "visible": visible,
                    "enabled": not disabled,
                    "bbox": bbox,
                    "in_viewport": in_viewport(bbox, viewport),
                }
            )

        return elements

    def _selector_for_handle(self, handle: Any) -> str:
        try:
            selector = handle.evaluate(
                """el => {
                    function absoluteXPath(node) {
                        if (!(node instanceof Element)) return "";
                        if (node.id) {
                            return `//*[@id=${JSON.stringify(node.id)}]`;
                        }
                        const parts = [];
                        let current = node;
                        while (current && current.nodeType === Node.ELEMENT_NODE) {
                            let index = 1;
                            let sibling = current.previousElementSibling;
                            while (sibling) {
                                if (sibling.tagName === current.tagName) {
                                    index += 1;
                                }
                                sibling = sibling.previousElementSibling;
                            }
                            parts.unshift(`${current.tagName.toLowerCase()}[${index}]`);
                            current = current.parentElement;
                        }
                        if (!parts.length) return "";
                        return "/" + parts.join("/");
                    }

                    const xpath = absoluteXPath(el);
                    return xpath ? `xpath=${xpath}` : "";
                }"""
            )
        except Exception:
            return ""
        return str(selector or "")
