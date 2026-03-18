from __future__ import annotations

from pathlib import Path
from typing import Any

from webdatagen.graph_ops import BestFirstQueue


def is_task_resumable(task_dir: Path) -> bool:
    states_path = task_dir / "states.jsonl"
    if not states_path.exists():
        return False
    skip_path = task_dir / "skip_records.jsonl"
    if not skip_path.exists():
        return True
    for line in skip_path.read_text(encoding="utf-8").splitlines():
        if "terminal_reason" in line or "reason_code" in line:
            return False
    return True


def load_latest_states(state_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in state_rows:
        state_id = str(row.get("state_id", ""))
        if state_id:
            latest[state_id] = row
    return latest


def reconstruct_frontier_queue(
    states_by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
) -> BestFirstQueue:
    outgoing_count: dict[str, int] = {sid: 0 for sid in states_by_id}
    for edge in edges:
        from_state = str(edge.get("from_state_id", ""))
        if from_state in outgoing_count:
            outgoing_count[from_state] += 1

    queue = BestFirstQueue()
    for state_id, row in states_by_id.items():
        terminal = bool(row.get("terminal", False))
        if terminal:
            continue
        branch_n = int(row.get("branch_n", 0))
        if outgoing_count.get(state_id, 0) < branch_n or branch_n == 0:
            queue.push(
                state_id=state_id,
                priority_score=float(row.get("priority_score", 0.0)),
                depth=int(row.get("depth", 0)),
                creation_timestamp=float(row.get("creation_timestamp", 0.0)),
            )
    return queue


def restore_counters(states: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "node_count": len({row.get('state_id') for row in states if row.get('state_id')}),
        "edge_count": len(edges),
    }
