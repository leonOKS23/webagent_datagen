from __future__ import annotations

from typing import Any

from webdatagen.types import PrefixSample, Trajectory


def build_adjacency(edges: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        out.setdefault(str(edge["from_state_id"]), []).append(edge)
    return out


def extract_terminal_trajectories(
    task_id: int,
    root_state_id: str,
    states_by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    max_keep: int,
) -> list[Trajectory]:
    adjacency = build_adjacency(edges)
    trajectories: list[Trajectory] = []

    def dfs(state_id: str, state_path: list[str], edge_path: list[str]) -> None:
        state = states_by_id[state_id]
        if bool(state.get("terminal", False)):
            trajectories.append(
                Trajectory(
                    trajectory_id=f"traj_{task_id}_{len(trajectories)}",
                    task_id=task_id,
                    state_path=list(state_path),
                    edge_path=list(edge_path),
                    terminal_state_id=state_id,
                    terminal_label=str(state.get("judge_label", "")),
                    terminal_confidence=float(state.get("judge_confidence", 0.0)),
                    trajectory_score=float(state.get("judge_confidence", 0.0)),
                )
            )
            return

        for edge in adjacency.get(state_id, []):
            to_state = str(edge["to_state_id"])
            if to_state in state_path:
                continue
            dfs(to_state, state_path + [to_state], edge_path + [str(edge["edge_id"])])

    dfs(root_state_id, [root_state_id], [])

    trajectories.sort(
        key=lambda t: (
            t.terminal_label != "success",
            -t.terminal_confidence,
            len(t.state_path),
        )
    )
    return trajectories[:max_keep]


def build_prefix_samples(trajectories: list[Trajectory]) -> list[PrefixSample]:
    samples: list[PrefixSample] = []
    for t in trajectories:
        for i, edge_id in enumerate(t.edge_path):
            sample = PrefixSample(
                sample_id=f"sample_{t.trajectory_id}_{i}",
                task_id=t.task_id,
                trajectory_id=t.trajectory_id,
                prefix_state_ids=t.state_path[: i + 1],
                prefix_edge_ids=t.edge_path[:i],
                next_action_label=edge_id,
                next_action_reasoning={},
            )
            samples.append(sample)
    return samples


def summarize_trajectories(trajectories: list[Trajectory]) -> list[dict[str, Any]]:
    return [
        {
            "trajectory_id": t.trajectory_id,
            "terminal_label": t.terminal_label,
            "terminal_confidence": t.terminal_confidence,
            "length": len(t.state_path),
        }
        for t in trajectories
    ]
