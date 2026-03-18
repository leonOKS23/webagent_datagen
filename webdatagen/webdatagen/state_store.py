from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from webdatagen.types import ActionEdge, Config, DiscoveredTask, PrefixSample, RunManifest, StateCapture, StateNode, Trajectory, to_dict


class StateStore:
    def __init__(self, config: Config, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        self.run_dir = Path(config.output_root) / self.run_id
        self.tasks_dir = self.run_dir / "tasks"
        self.exports_dir = self.run_dir / "exports"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._task_bytes: dict[int, int] = {}

    def init_manifest(self) -> RunManifest:
        return RunManifest(run_id=self.run_id, started_at=datetime.now(timezone.utc).isoformat())

    def write_manifest(self, manifest: RunManifest) -> None:
        path = self.run_dir / "manifest.json"
        path.write_text(json.dumps(to_dict(manifest), indent=2, sort_keys=True), encoding="utf-8")

    def task_dir(self, task_id: int) -> Path:
        task = self.tasks_dir / str(task_id)
        for child in [
            task,
            task / "screenshots",
            task / "dom",
            task / "elements",
            task / "storage",
        ]:
            child.mkdir(parents=True, exist_ok=True)
        return task

    def append_state(self, node: StateNode) -> None:
        path = self.task_dir(node.task_id) / "states.jsonl"
        self._append_jsonl(path, to_dict(node), task_id=node.task_id)

    def append_edge(self, edge: ActionEdge) -> None:
        path = self.task_dir(edge.task_id) / "edges.jsonl"
        self._append_jsonl(path, to_dict(edge), task_id=edge.task_id)

    def append_trajectories(self, task_id: int, trajectories: Iterable[Trajectory]) -> None:
        path = self.task_dir(task_id) / "trajectories.jsonl"
        for t in trajectories:
            self._append_jsonl(path, to_dict(t), task_id=task_id)

    def append_prefix_samples(self, task_id: int, samples: Iterable[PrefixSample]) -> None:
        path = self.task_dir(task_id) / "prefix_samples.jsonl"
        for s in samples:
            self._append_jsonl(path, to_dict(s), task_id=task_id)

    def append_retry(self, task_id: int, payload: dict[str, Any]) -> None:
        path = self.task_dir(task_id) / "llm_retries.jsonl"
        self._append_jsonl(path, payload, task_id=task_id)

    def append_skip(self, task_id: int, payload: dict[str, Any]) -> None:
        path = self.task_dir(task_id) / "skip_records.jsonl"
        self._append_jsonl(path, payload, task_id=task_id)

    def append_blocked_request(self, task_id: int, payload: dict[str, Any]) -> None:
        path = self.task_dir(task_id) / "blocked_requests.jsonl"
        self._append_jsonl(path, payload, task_id=task_id)

    def write_evaluation_candidates(self, task_id: int, payload: list[dict[str, Any]]) -> None:
        path = self.task_dir(task_id) / "evaluation_candidates.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def append_discovered_tasks(self, task_id: int, tasks: list[DiscoveredTask]) -> None:
        path = self.task_dir(task_id) / "discovered_tasks.jsonl"
        for t in tasks:
            self._append_jsonl(path, to_dict(t), task_id=task_id)

    def append_discovered_mind2web_record(self, record: dict[str, Any]) -> None:
        path = self.exports_dir / "discovered_mind2web_records.jsonl"
        self._append_jsonl(path, record)

    def assemble_discovered_tasks_export(self) -> Path:
        jsonl_path = self.exports_dir / "discovered_mind2web_records.jsonl"
        records = self.load_jsonl(jsonl_path) if jsonl_path.exists() else []
        path = self.exports_dir / "discovered_tasks.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return path

    def append_mind2web_record(self, record: dict[str, Any]) -> None:
        path = self.exports_dir / "mind2web_records.jsonl"
        self._append_jsonl(path, record)

    def assemble_mind2web_export(self) -> Path:
        jsonl_path = self.exports_dir / "mind2web_records.jsonl"
        records = self.load_jsonl(jsonl_path) if jsonl_path.exists() else []
        return self.write_mind2web_export(records)

    def write_mind2web_export(self, records: list[dict[str, Any]]) -> Path:
        path = self.exports_dir / "mind2web_compatible.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return path

    def persist_state_artifacts(
        self,
        task_id: int,
        state_id: str,
        capture: StateCapture,
        html_storage_mode: str,
        screenshot_format: str,
    ) -> dict[str, str]:
        task_dir = self.task_dir(task_id)
        screenshot_path = task_dir / "screenshots" / f"{state_id}.{screenshot_format}"
        html_path = task_dir / "dom" / f"{state_id}.html"
        elements_path = task_dir / "elements" / f"{state_id}.json"
        storage_path = task_dir / "storage" / f"{state_id}.storage_state.json"
        session_path = task_dir / "storage" / f"{state_id}.session_storage.json"

        screenshot_path.write_bytes(capture.screenshot_bytes or b"")
        self._track_bytes(task_id, screenshot_path.stat().st_size)

        if html_storage_mode == "full":
            html_payload = capture.html
        elif html_storage_mode == "truncated":
            html_payload = capture.html[:500_000]
        else:
            html_payload = ""
        html_path.write_text(html_payload, encoding="utf-8")
        self._track_bytes(task_id, html_path.stat().st_size)

        elements_path.write_text(json.dumps(capture.elements, ensure_ascii=True), encoding="utf-8")
        self._track_bytes(task_id, elements_path.stat().st_size)

        storage_path.write_text(json.dumps(capture.storage_state), encoding="utf-8")
        self._track_bytes(task_id, storage_path.stat().st_size)

        session_payload = capture.session_storage if capture.session_storage else {}
        session_path.write_text(json.dumps(session_payload), encoding="utf-8")
        self._track_bytes(task_id, session_path.stat().st_size)

        return {
            "screenshot_path": str(screenshot_path),
            "html_path": str(html_path),
            "elements_path": str(elements_path),
            "storage_state_path": str(storage_path),
            "session_storage_path": str(session_path),
        }

    def task_disk_bytes(self, task_id: int) -> int:
        return self._task_bytes.get(task_id, 0)

    def task_disk_mb(self, task_id: int) -> float:
        return self.task_disk_bytes(task_id) / (1024 * 1024)

    def load_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    rows.append(parsed)
            except json.JSONDecodeError:
                continue
        return rows

    def _append_jsonl(self, path: Path, payload: dict[str, Any], task_id: int | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        if task_id is not None:
            self._track_bytes(task_id, len(line.encode("utf-8")))

    def _track_bytes(self, task_id: int, nbytes: int) -> None:
        self._task_bytes[task_id] = self._task_bytes.get(task_id, 0) + int(nbytes)
