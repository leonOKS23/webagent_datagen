from __future__ import annotations

import hashlib
from pathlib import Path

from jinja2 import Environment, FileSystemLoader


class PromptRegistry:
    def __init__(self, prompts_dir: Path | None = None) -> None:
        self.prompts_dir = prompts_dir or Path(__file__).with_name("prompts")
        self._env = Environment(loader=FileSystemLoader(str(self.prompts_dir)), autoescape=False)

    def list_templates(self) -> list[str]:
        return sorted([p.name for p in self.prompts_dir.glob("*.jinja2")])

    def render(self, template_name: str, context: dict | None = None) -> str:
        template = self._env.get_template(template_name)
        return template.render(**(context or {}))

    def template_source(self, template_name: str) -> str:
        path = self.prompts_dir / template_name
        return path.read_text(encoding="utf-8")

    def template_hash(self, template_name: str) -> str:
        source = self.template_source(template_name)
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def all_hashes(self) -> dict[str, str]:
        return {name: self.template_hash(name) for name in self.list_templates()}
