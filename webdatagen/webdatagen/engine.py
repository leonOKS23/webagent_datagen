from __future__ import annotations

import base64
import json
import logging
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

from webdatagen.auth_policy import apply_auth_policy, detect_login_required, load_credentials
from webdatagen.config_schema import config_hash
from webdatagen.exporter_mind2web import export_discovered_task_record, export_task_record
from webdatagen.graph_ops import (
    BestFirstQueue,
    bounded_branch_n,
    cache_key,
    dedup_key,
    dedup_on_enqueue,
    shallow_budget_limit,
    should_block_shallow_expansion,
)
from webdatagen.prompt_registry import PromptRegistry
from webdatagen.resume import is_task_resumable, load_latest_states, reconstruct_frontier_queue, restore_counters
from webdatagen.side_effect_policy import apply_side_effect_policy
from webdatagen.state_store import StateStore
from webdatagen.trajectory_builder import build_prefix_samples, extract_terminal_trajectories, summarize_trajectories
from webdatagen.types import (
    ActionCandidate,
    ActionEdge,
    Config,
    DiscoveredTask,
    PolicyDecision,
    StateNode,
    TaskSeed,
)
from webdatagen.webnav import WebNavigator


class Engine:
    def __init__(
        self,
        config: Config,
        store: StateStore | None = None,
        prompt_registry: PromptRegistry | None = None,
        navigator: WebNavigator | None = None,
    ) -> None:
        self.config = config
        self.store = store or StateStore(config)
        self.prompt_registry = prompt_registry or PromptRegistry()
        self.navigator = navigator or WebNavigator(config)

        self.manifest = self.store.init_manifest()
        self.manifest.config_hash = config_hash(config)
        self.manifest.prompt_hashes = self.prompt_registry.all_hashes()

        self._llm_cache: dict[str, dict[str, Any]] = {}
        self._credentials = load_credentials(config.credentials_path)

    def run_all_tasks(self) -> str:
        tasks = self._load_seed_tasks(self.config.seed_tasks_path)
        logger.info("Starting run %s with %d seed tasks", self.store.run_id, len(tasks))
        logger.info(
            "LLM HTTP timeout=%ds model=%s",
            self.config.model.timeout_seconds,
            self.config.model.name,
        )
        self.manifest.estimated_llm_calls = len(tasks) * (
            self.config.max_llm_calls_per_task + self.config.max_llm_calls_per_task_postprocess
        )
        for task in tasks:
            try:
                logger.info("Running task %d: %s", task.index, task.task[:80])
                self.run_task(task)
            except Exception as exc:
                logger.error("Task %d failed: %s", task.index, exc)
                self.store.append_skip(
                    task.index,
                    {
                        "task_id": task.index,
                        "reason_code": "task_runtime_error",
                        "reason_detail": str(exc),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                self.manifest.skipped_task_count += 1

        if self.manifest.total_edges > 0:
            self.manifest.replay_fallback_rate = self.manifest.replay_fallback_count / self.manifest.total_edges

        self.manifest.ended_at = datetime.now(timezone.utc).isoformat()
        self.store.write_manifest(self.manifest)
        self.store.assemble_mind2web_export()
        self.store.assemble_discovered_tasks_export()
        self.navigator.close()
        logger.info(
            "Run %s complete: edges=%d, expansion_calls=%d, postprocess_calls=%d, skipped=%d",
            self.store.run_id,
            self.manifest.total_edges,
            self.manifest.actual_llm_calls_expansion,
            self.manifest.actual_llm_calls_postprocess,
            self.manifest.skipped_task_count,
        )
        return self.store.run_id

    def run_task(self, task: TaskSeed) -> None:
        task_id = task.index
        task_dir = self.store.task_dir(task_id)

        states_by_id: dict[str, StateNode] = {}
        edges_by_id: dict[str, ActionEdge] = {}
        state_dom_pairs: dict[str, set[tuple[str, str]]] = {}
        dedup_index: dict[str, str] = {}
        queue = BestFirstQueue()
        shallow_limit = shallow_budget_limit(self.config.max_nodes_per_task, self.config.shallow_budget_ratio_depth_0_2)
        shallow_created = 0
        replay_fallback_count_task = 0
        task_llm_calls_expansion = 0
        task_llm_calls_postprocess = 0

        if is_task_resumable(task_dir) and (task_dir / "states.jsonl").exists():
            state_rows = self.store.load_jsonl(task_dir / "states.jsonl")
            edge_rows = self.store.load_jsonl(task_dir / "edges.jsonl")
            latest = load_latest_states(state_rows)
            for sid, row in latest.items():
                states_by_id[sid] = self._node_from_row(row)
                dkey = dedup_key(
                    row.get("url", ""),
                    row.get("dom_hash", ""),
                    row.get("key_elements_hash", ""),
                    row.get("viewport_hash", ""),
                )
                dedup_index[dkey] = sid
                if int(row.get("depth", 0)) <= 2:
                    shallow_created += 1
            for row in edge_rows:
                edge = self._edge_from_row(row)
                edges_by_id[edge.edge_id] = edge
                if edge.replay_fallback:
                    replay_fallback_count_task += 1
            queue = reconstruct_frontier_queue(latest, edge_rows)
            counters = restore_counters(state_rows, edge_rows)
            node_count = counters["node_count"]
        else:
            root_url = self._first_task_url(task)
            root_materialized = self.navigator.open_root(root_url)
            root_capture = self.navigator.capture_state_artifacts(root_materialized.page)
            root_materialized.close()
            root_id = self._new_state_id(task_id)
            paths = self.store.persist_state_artifacts(
                task_id,
                root_id,
                root_capture,
                html_storage_mode=self.config.html_storage_mode,
                screenshot_format=self.config.screenshot_format,
            )
            root = StateNode(
                run_id=self.store.run_id,
                task_id=task_id,
                state_id=root_id,
                parent_state_id=None,
                depth=0,
                creation_timestamp=time.time(),
                url=root_capture.url,
                netloc=root_capture.netloc,
                title=root_capture.title,
                dom_hash=root_capture.dom_hash,
                key_elements_hash=root_capture.key_elements_hash,
                viewport_hash=root_capture.viewport_hash,
                branch_n=0,
                priority_score=1.0,
                screenshot_path=paths["screenshot_path"],
                html_path=paths["html_path"],
                elements_path=paths["elements_path"],
                storage_state_path=paths["storage_state_path"],
                session_storage_path=paths["session_storage_path"],
            )
            self.store.append_state(root)
            states_by_id[root.state_id] = root
            state_dom_pairs[root.state_id] = root_capture.dom_pairs

            dkey = dedup_key(root.url, root.dom_hash, root.key_elements_hash, root.viewport_hash)
            dedup_index[dkey] = root.state_id

            queue.push(root.state_id, root.priority_score, root.depth, root.creation_timestamp)
            node_count = 1

        while len(queue) > 0 and node_count < self.config.max_nodes_per_task:
            item = queue.pop()
            state = states_by_id.get(item.state_id)
            if state is None or state.terminal:
                continue

            if self.store.task_disk_mb(task_id) > self.config.max_disk_per_task_mb:
                self.store.append_skip(
                    task_id,
                    {
                        "task_id": task_id,
                        "reason_code": "disk_budget_exceeded",
                        "reason_detail": f"Exceeded {self.config.max_disk_per_task_mb}MB",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                break

            if task_llm_calls_expansion >= self.config.max_llm_calls_per_task:
                self.store.append_skip(
                    task_id,
                    {
                        "task_id": task_id,
                        "reason_code": "llm_cap_exceeded",
                        "reason_detail": f"Exceeded {self.config.max_llm_calls_per_task} expansion calls",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                break

            elements_payload = self._load_elements_json(state.elements_path)
            auth_required = detect_login_required(elements_payload)
            auth_outcome = apply_auth_policy(
                self.config.auth_policy,
                login_required=auth_required,
                domain=state.netloc,
                credentials_map=self._credentials,
            )
            if auth_outcome.action == "halt_task":
                self.store.append_skip(
                    task_id,
                    {
                        "task_id": task_id,
                        "reason_code": "auth_required",
                        "reason_detail": "Login required and auth_policy=fail",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                break
            if auth_outcome.action in ("terminal", "login"):
                state.terminal = True
                state.terminal_reason = "auth_required"
                state.judge_label = "blocked"
                state.judge_confidence = 1.0
                if auth_outcome.action == "login":
                    state.terminal_reason = "auth_login_unsupported_v1"
                self.store.append_state(state)
                continue

            if state.depth >= self.config.max_depth:
                state.terminal = True
                state.terminal_reason = "max_depth_reached"
                self._apply_judge(task, state)
                task_llm_calls_expansion += 1
                self.store.append_state(state)
                continue

            policy, llm_cached = self._policy_decision(task, state, elements_payload)
            task_llm_calls_expansion += 1
            state.branch_n = bounded_branch_n(policy.branch_n, self.config.branch_n_max, state.depth, self.config.branch_n_min)
            self.store.append_state(state)

            if policy.terminal and policy.confidence >= self.config.high_confidence_threshold:
                self._apply_judge(task, state)
                task_llm_calls_expansion += 1
                self.store.append_state(state)
                continue

            candidates = policy.candidates[: state.branch_n]
            for candidate in candidates:
                if node_count >= self.config.max_nodes_per_task:
                    break

                child_depth = state.depth + 1
                if should_block_shallow_expansion(child_depth, shallow_created, shallow_limit):
                    continue

                side_effect = apply_side_effect_policy(
                    self.config.side_effect_policy,
                    {
                        "action_type": candidate.action_type,
                        "target_text": candidate.reasoning.get("target_text", "") if candidate.reasoning else "",
                    },
                )
                if not side_effect.allowed:
                    blocked_state = self._new_terminal_child(
                        parent=state,
                        terminal_reason=side_effect.reason,
                        priority_score=candidate.confidence,
                    )
                    self.store.append_state(blocked_state)
                    states_by_id[blocked_state.state_id] = blocked_state
                    node_count += 1
                    edge = self._make_edge(
                        task_id=task_id,
                        from_state_id=state.state_id,
                        to_state_id=blocked_state.state_id,
                        candidate=candidate,
                        execution_ok=False,
                        llm_cached=llm_cached,
                        error_type="side_effect_policy",
                        error_message=side_effect.reason,
                    )
                    self.store.append_edge(edge)
                    self.manifest.total_edges += 1
                    edges_by_id[edge.edge_id] = edge
                    continue

                parent_pairs = state_dom_pairs.get(state.state_id, set())
                materialized = self.navigator.materialize_parent(
                    state,
                    parent_dom_pairs=parent_pairs,
                    landing_threshold=self.config.landing_signature_threshold,
                    replay_callback=self._replay_callback_for_state(state, states_by_id, edges_by_id),
                )
                if materialized.replay_fallback:
                    self.manifest.replay_fallback_count += 1
                    replay_fallback_count_task += 1

                execution = self.navigator.execute_action(materialized.page, candidate)
                if hasattr(self.navigator, "pop_blocked_requests"):
                    for req in self.navigator.pop_blocked_requests():
                        self.store.append_blocked_request(task_id, req)
                materialized.close()
                capture = execution.capture

                child_id = self._new_state_id(task_id)
                child_terminal = (not execution.execution_ok) or bool(capture.error_type)
                child_reason = "navigation_error" if child_terminal else ""

                dkey = dedup_key(capture.url, capture.dom_hash, capture.key_elements_hash, capture.viewport_hash)
                is_new, mapped_state_id = dedup_on_enqueue(dedup_index, dkey, child_id)

                if is_new:
                    paths = self.store.persist_state_artifacts(
                        task_id,
                        child_id,
                        capture,
                        html_storage_mode=self.config.html_storage_mode,
                        screenshot_format=self.config.screenshot_format,
                    )
                    child = StateNode(
                        run_id=self.store.run_id,
                        task_id=task_id,
                        state_id=child_id,
                        parent_state_id=state.state_id,
                        depth=child_depth,
                        creation_timestamp=time.time(),
                        url=capture.url,
                        netloc=capture.netloc,
                        title=capture.title,
                        dom_hash=capture.dom_hash,
                        key_elements_hash=capture.key_elements_hash,
                        viewport_hash=capture.viewport_hash,
                        priority_score=float(candidate.confidence),
                        screenshot_path=paths["screenshot_path"],
                        html_path=paths["html_path"],
                        elements_path=paths["elements_path"],
                        storage_state_path=paths["storage_state_path"],
                        session_storage_path=paths["session_storage_path"],
                        terminal=child_terminal,
                        terminal_reason=child_reason,
                        reasoning=self._candidate_reasoning(candidate),
                    )
                    if child.terminal:
                        self._apply_judge(task, child)
                        task_llm_calls_expansion += 1
                    self.store.append_state(child)
                    states_by_id[child.state_id] = child
                    state_dom_pairs[child.state_id] = capture.dom_pairs
                    node_count += 1
                    if child_depth <= 2:
                        shallow_created += 1
                    if not child.terminal:
                        queue.push(child.state_id, child.priority_score, child.depth, child.creation_timestamp)
                    to_state_id = child.state_id
                else:
                    to_state_id = mapped_state_id

                edge = self._make_edge(
                    task_id=task_id,
                    from_state_id=state.state_id,
                    to_state_id=to_state_id,
                    candidate=candidate,
                    execution_ok=execution.execution_ok,
                    llm_cached=llm_cached,
                    replay_fallback=materialized.replay_fallback,
                    landing_similarity=materialized.landing_similarity,
                    dedup_hit=not is_new,
                    error_type=execution.error_type,
                    error_message=execution.error_message,
                    latency_ms=execution.latency_ms,
                )
                self.store.append_edge(edge)
                self.manifest.total_edges += 1
                edges_by_id[edge.edge_id] = edge

        if replay_fallback_count_task > 0:
            total_edges = max(1, len(edges_by_id))
            replay_rate = replay_fallback_count_task / total_edges
            if replay_rate > 0.3:
                self.store.append_skip(
                    task_id,
                    {
                        "task_id": task_id,
                        "reason_code": "warning",
                        "reason_detail": "High replay fallback rate - snapshot restore may be ineffective for this domain.",
                        "replay_fallback_rate": replay_rate,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )

        if not states_by_id:
            return

        root_id = min(states_by_id.values(), key=lambda n: n.depth).state_id
        trajectories = extract_terminal_trajectories(
            task_id=task_id,
            root_state_id=root_id,
            states_by_id={k: self._node_to_row(v) for k, v in states_by_id.items()},
            edges=[self._edge_to_row(e) for e in edges_by_id.values()],
            max_keep=self.config.trajectory_dynamic_k_max,
        )
        task_llm_calls_postprocess = self._postprocess_milestones(task, states_by_id, edges_by_id, trajectories, state_dom_pairs)
        ranked, _rank_calls = self._rank_trajectories(task, trajectories, task_llm_calls_postprocess)
        samples = build_prefix_samples(ranked)
        self.store.append_trajectories(task_id, ranked)
        self.store.append_prefix_samples(task_id, samples)

        terminal = None
        for t in ranked:
            if t.terminal_label == "success":
                terminal = states_by_id.get(t.terminal_state_id)
                break
        if terminal is None and ranked:
            terminal = states_by_id.get(ranked[0].terminal_state_id)

        milestones = [self._node_to_row(n) for n in states_by_id.values() if n.is_milestone]
        if terminal is not None:
            record, candidates = export_task_record(
                task_seed={
                    "index": task.index,
                    "task": task.task,
                    "reference_task_length": task.reference_task_length,
                },
                milestones=milestones,
                terminal_state=self._node_to_row(terminal),
                mode=self.config.evaluation_generation_mode,
            )
            self.store.append_mind2web_record(record)
            if self.config.evaluation_generation_mode == "full":
                self.store.write_evaluation_candidates(task_id, candidates)

        discovered_tasks = self._discover_tasks_from_graph(task, states_by_id, edges_by_id)
        if discovered_tasks:
            self.store.append_discovered_tasks(task_id, discovered_tasks)
            for dt in discovered_tasks:
                dt_record = export_discovered_task_record(dt)
                self.store.append_discovered_mind2web_record(dt_record)

    def _load_seed_tasks(self, path: str) -> list[TaskSeed]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        out: list[TaskSeed] = []
        for row in payload:
            out.append(
                TaskSeed(
                    index=int(row["index"]),
                    task=str(row["task"]),
                    reference_task_length=int(row.get("reference_task_length", 0)),
                    evaluation=list(row.get("evaluation", [])),
                )
            )
        out.sort(key=lambda t: t.index)
        if self.config.seed_task_offset > 0:
            out = out[self.config.seed_task_offset :]
        if self.config.seed_task_limit > 0:
            out = out[: self.config.seed_task_limit]
        return out

    def _first_task_url(self, task: TaskSeed) -> str:
        for entry in task.evaluation:
            content = entry.get("content", {})
            if isinstance(content, dict) and content.get("url"):
                return str(content["url"])
        raise ValueError(f"Task {task.index} has no starting URL")

    def _policy_decision(
        self,
        task: TaskSeed,
        state: StateNode,
        elements_payload: list[dict[str, Any]],
    ) -> tuple[PolicyDecision, bool]:
        prompt_name = "policy_v1.jinja2"
        payload = {
            "task_text": task.task,
            "current_url": state.url,
            "depth": state.depth,
            "visible_elements_json": json.dumps(
                self._trim_elements_for_prompt(elements_payload), ensure_ascii=True
            ),
        }
        response, cached = self._llm_call(
            role="policy",
            prompt_name=prompt_name,
            payload=payload,
            task_id=task.index,
            dom_hash=state.dom_hash,
            viewport_hash=state.viewport_hash,
            phase="expansion",
            screenshot_path=state.screenshot_path,
        )
        try:
            candidates = [
                ActionCandidate(
                    action_type=str(c.get("action_type", "wait")),
                    target_element_id=c.get("target_element_id"),
                    input_value=c.get("input_value"),
                    confidence=float(c.get("confidence", 0.5)),
                    reasoning=dict(c.get("reasoning", {})),
                )
                for c in response.get("candidates", [])
            ]
            decision = PolicyDecision(
                terminal=bool(response.get("terminal", False)),
                confidence=float(response.get("confidence", 0.5)),
                branch_n=int(response.get("branch_n", 1)),
                candidates=candidates,
                reasoning=dict(response.get("reasoning", {})),
            )
            if not decision.candidates:
                decision.candidates = [ActionCandidate(action_type="wait", confidence=0.2)]
            return decision, cached
        except Exception:
            return PolicyDecision(terminal=False, confidence=0.1, branch_n=1, candidates=[ActionCandidate("wait")]), cached

    def _apply_judge(self, task: TaskSeed, state: StateNode) -> None:
        prompt_name = "judge_v1.jinja2"
        payload = {
            "task_text": task.task,
            "current_url": state.url,
            "state_summary_json": json.dumps({"title": state.title, "url": state.url}),
        }
        response, _ = self._llm_call(
            role="judge",
            prompt_name=prompt_name,
            payload=payload,
            task_id=task.index,
            dom_hash=state.dom_hash,
            viewport_hash=state.viewport_hash,
            phase="expansion",
            screenshot_path=state.screenshot_path,
        )
        state.terminal = True
        state.judge_label = str(response.get("judge_label", "partial"))
        state.judge_confidence = float(response.get("confidence", 0.5))
        if not state.terminal_reason:
            state.terminal_reason = "model_terminal"

    def _postprocess_milestones(
        self,
        task: TaskSeed,
        states_by_id: dict[str, StateNode],
        edges_by_id: dict[str, ActionEdge],
        trajectories: list[Any],
        state_dom_pairs: dict[str, set[tuple[str, str]]] | None = None,
    ) -> int:
        from webdatagen.graph_ops import jaccard_similarity

        state_dom_pairs = state_dom_pairs or {}
        calls = 0
        for traj in trajectories:
            if traj.terminal_label != "success":
                continue
            for sid in traj.state_path:
                if calls >= self.config.max_llm_calls_per_task_postprocess:
                    return calls
                node = states_by_id.get(sid)
                if node is None or node.parent_state_id is None or node.terminal:
                    continue
                parent = states_by_id.get(node.parent_state_id)
                if parent and node.url == parent.url:
                    node_pairs = state_dom_pairs.get(node.state_id, set())
                    parent_pairs = state_dom_pairs.get(parent.state_id, set())
                    if node_pairs and parent_pairs:
                        dom_sim = jaccard_similarity(node_pairs, parent_pairs)
                    else:
                        dom_sim = 1.0 if node.dom_hash == parent.dom_hash else 0.0
                    if dom_sim >= 0.95:
                        node.is_milestone = False
                        node.milestone_rationale = f"Filtered as near-duplicate (similarity={dom_sim:.2f})"
                        self.store.append_state(node)
                        continue

                response, _ = self._llm_call(
                    role="milestone",
                    prompt_name="milestone_v1.jinja2",
                    payload={
                        "task_text": task.task,
                        "current_url": node.url,
                        "state_summary_json": json.dumps({"title": node.title, "depth": node.depth}),
                    },
                    task_id=task.index,
                    dom_hash=node.dom_hash,
                    viewport_hash=node.viewport_hash,
                    phase="postprocess",
                    screenshot_path=node.screenshot_path,
                )
                calls += 1
                node.is_milestone = bool(response.get("is_milestone", False))
                node.milestone_rationale = str(response.get("rationale", ""))
                self.store.append_state(node)
        return calls

    def _rank_trajectories(
        self, task: TaskSeed, trajectories: list[Any], task_postprocess_calls: int = 0
    ) -> tuple[list[Any], int]:
        if not trajectories:
            return [], task_postprocess_calls

        if task_postprocess_calls >= self.config.max_llm_calls_per_task_postprocess:
            ranked = sorted(
                trajectories,
                key=lambda t: (
                    t.terminal_label != "success",
                    -t.terminal_confidence,
                    len(t.state_path),
                ),
            )
            return ranked, task_postprocess_calls

        response, _ = self._llm_call(
            role="trajectory_rank",
            prompt_name="trajectory_rank_v1.jinja2",
            payload={
                "task_text": task.task,
                "trajectories_summary_json": json.dumps(summarize_trajectories(trajectories)),
            },
            task_id=task.index,
            dom_hash="trajectory_rank",
            viewport_hash="trajectory_rank",
            phase="postprocess",
        )
        task_postprocess_calls += 1
        ranked_ids = [str(x) for x in response.get("ranked_trajectory_ids", [])]
        by_id = {t.trajectory_id: t for t in trajectories}
        ranked: list[Any] = [by_id[i] for i in ranked_ids if i in by_id]
        remainder = [t for t in trajectories if t.trajectory_id not in ranked_ids]
        return ranked + remainder, task_postprocess_calls

    def _discover_tasks_from_graph(
        self,
        task: TaskSeed,
        states_by_id: dict[str, StateNode],
        edges_by_id: dict[str, ActionEdge],
    ) -> list[DiscoveredTask]:
        if not self.config.enable_task_discovery:
            return []

        root_url = self._first_task_url(task)
        root_id = min(states_by_id.values(), key=lambda n: n.depth).state_id

        candidates: list[StateNode] = []
        for node in states_by_id.values():
            if node.depth < self.config.task_discovery_min_depth:
                continue
            if node.terminal and node.terminal_reason in ("navigation_error", "side_effect_policy"):
                continue
            if node.judge_label in ("error", "blocked"):
                continue
            candidates.append(node)

        candidates.sort(key=lambda n: (-n.depth, -n.priority_score))

        discovered: list[DiscoveredTask] = []
        calls = 0
        seen_tasks: set[str] = set()

        for node in candidates:
            if calls >= self.config.max_task_discovery_calls_per_task:
                break

            elements_payload = self._load_elements_json(node.elements_path)
            state_path = self._path_to_state(node, states_by_id)
            edge_path = self._edge_path_for_state_path(state_path, edges_by_id)

            path_summary = [
                {"url": states_by_id[sid].url, "title": states_by_id[sid].title}
                for sid in state_path
                if sid in states_by_id
            ]

            response, _ = self._llm_call(
                role="task_discovery",
                prompt_name="task_discovery_v1.jinja2",
                payload={
                    "root_url": root_url,
                    "current_url": node.url,
                    "page_title": node.title,
                    "depth": node.depth,
                    "path_summary_json": json.dumps(path_summary),
                    "visible_elements_json": json.dumps(
                        self._trim_elements_for_prompt(elements_payload), ensure_ascii=True
                    ),
                },
                task_id=task.index,
                dom_hash=node.dom_hash,
                viewport_hash=f"discovery_{node.viewport_hash}",
                phase="postprocess",
                screenshot_path=node.screenshot_path,
            )
            calls += 1

            for raw_task in response.get("tasks", []):
                task_text = str(raw_task.get("task", "")).strip()
                if not task_text:
                    continue
                confidence = float(raw_task.get("confidence", 0.0))
                if confidence < self.config.task_discovery_min_confidence:
                    continue

                dedup_sig = task_text.lower()[:80]
                if dedup_sig in seen_tasks:
                    continue
                seen_tasks.add(dedup_sig)

                dt = DiscoveredTask(
                    discovered_task_id=f"disc_{task.index}_{len(discovered)}",
                    source_task_id=task.index,
                    source_state_id=node.state_id,
                    task=task_text,
                    confidence=confidence,
                    category=str(raw_task.get("category", "")),
                    verifiable_info=str(raw_task.get("verifiable_info", "")),
                    source_url=node.url,
                    source_title=node.title,
                    state_path=state_path,
                    edge_path=edge_path,
                )
                discovered.append(dt)

        logger.info(
            "Task %d: discovered %d new tasks from %d states (%d LLM calls)",
            task.index, len(discovered), len(candidates), calls,
        )
        return discovered

    def _path_to_state(
        self, target: StateNode, states_by_id: dict[str, StateNode]
    ) -> list[str]:
        path: list[str] = []
        current = target
        while current is not None:
            path.append(current.state_id)
            if current.parent_state_id is None:
                break
            current = states_by_id.get(current.parent_state_id)
        path.reverse()
        return path

    def _edge_path_for_state_path(
        self, state_path: list[str], edges_by_id: dict[str, ActionEdge]
    ) -> list[str]:
        edge_path: list[str] = []
        for i in range(len(state_path) - 1):
            from_id = state_path[i]
            to_id = state_path[i + 1]
            for edge in edges_by_id.values():
                if edge.from_state_id == from_id and edge.to_state_id == to_id:
                    edge_path.append(edge.edge_id)
                    break
        return edge_path

    def _llm_call(
        self,
        role: str,
        prompt_name: str,
        payload: dict[str, Any],
        task_id: int,
        dom_hash: str,
        viewport_hash: str,
        phase: str,
        screenshot_path: str = "",
    ) -> tuple[dict[str, Any], bool]:
        prompt_hash = self.prompt_registry.template_hash(prompt_name)
        key = cache_key(prompt_hash, dom_hash, task_id, viewport_hash)
        if key in self._llm_cache:
            logger.debug("LLM cache hit for %s (task=%d)", role, task_id)
            return self._llm_cache[key], True

        prompt = self.prompt_registry.render(prompt_name, payload)

        screenshot_b64 = ""
        if screenshot_path:
            try:
                screenshot_b64 = base64.b64encode(Path(screenshot_path).read_bytes()).decode("ascii")
            except Exception as exc:
                logger.warning("Could not read screenshot %s: %s", screenshot_path, exc)

        logger.info("LLM call: role=%s task=%d prompt_len=%d has_image=%s", role, task_id, len(prompt), bool(screenshot_b64))

        retries = 0
        wait_s = 1.0
        while True:
            try:
                raw = self._call_model_api(prompt, screenshot_b64=screenshot_b64)
                raw_text = str(raw.get("text", "{}"))
                parsed = self._parse_json_response(raw_text)
                if not parsed:
                    parsed = self._coerce_non_json_response(role=role, text=raw_text)
                usage = raw.get("usage", {})
                in_tokens = int(usage.get("prompt_tokens", 0))
                out_tokens = int(usage.get("completion_tokens", 0))
                self.manifest.total_input_tokens += in_tokens
                self.manifest.total_output_tokens += out_tokens
                if phase == "expansion":
                    self.manifest.actual_llm_calls_expansion += 1
                else:
                    self.manifest.actual_llm_calls_postprocess += 1
                self._llm_cache[key] = parsed
                return parsed, False
            except HTTPError as exc:
                if exc.code not in {429, 503} or retries >= 5:
                    raise
                self.store.append_retry(
                    task_id,
                    {
                        "task_id": task_id,
                        "role": role,
                        "http_status": exc.code,
                        "retry": retries + 1,
                        "wait_seconds": min(wait_s, 60.0),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
            except URLError:
                if retries >= 5:
                    raise
                self.store.append_retry(
                    task_id,
                    {
                        "task_id": task_id,
                        "role": role,
                        "http_status": "network_error",
                        "retry": retries + 1,
                        "wait_seconds": min(wait_s, 60.0),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
            retries += 1
            time.sleep(min(wait_s, 60.0) + random.uniform(0.0, 0.25))
            wait_s = min(wait_s * 2, 60.0)

    def _call_model_api(self, prompt: str, screenshot_b64: str = "") -> dict[str, Any]:
        if screenshot_b64:
            content: Any = [
                {"type": "image_url", "image_url": {"url": f"data:image/{self.config.screenshot_format};base64,{screenshot_b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            content = prompt
        payload = {
            "model": self.config.model.name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
        }
        body = json.dumps(payload).encode("utf-8")
        url = self.config.model.base_url.rstrip("/") + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.model.api_key:
            headers["Authorization"] = f"Bearer {self.config.model.api_key}"
        req = Request(url=url, data=body, headers=headers, method="POST")
        with urlopen(req, timeout=self.config.model.timeout_seconds) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        choice = parsed.get("choices", [{}])[0]
        msg = choice.get("message", {})
        text = msg.get("content", "{}")
        usage = parsed.get("usage", {})
        return {"text": text, "usage": usage}

    def _parse_json_response(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            return {}
        # Strip markdown code fences that LLMs commonly wrap JSON in
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    logger.warning("Failed to parse LLM JSON response: %s", text[:200])
                    return {}
            logger.warning("No JSON object found in LLM response: %s", text[:200])
            return {}

    def _coerce_non_json_response(self, role: str, text: str) -> dict[str, Any]:
        """Best-effort coercion for weaker local models that ignore JSON-only instructions."""
        low = text.lower()
        if role == "policy":
            if "already achieved" in low or "goal is achieved" in low or "task is completed" in low:
                return {
                    "terminal": True,
                    "confidence": 0.75,
                    "branch_n": 1,
                    "candidates": [],
                    "reasoning": {"coerced_from_text": True},
                }
            return {
                "terminal": False,
                "confidence": 0.2,
                "branch_n": 1,
                "candidates": [{"action_type": "wait", "confidence": 0.2}],
                "reasoning": {"coerced_from_text": True},
            }

        if role == "judge":
            label = "partial"
            if "success" in low or "completed" in low or "achieved" in low:
                label = "success"
            elif "blocked" in low or "captcha" in low or "login" in low:
                label = "blocked"
            elif "error" in low or "failed" in low:
                label = "error"
            return {
                "judge_label": label,
                "confidence": 0.6,
                "reasoning": {"coerced_from_text": True},
            }

        if role == "milestone":
            return {
                "is_milestone": "milestone" in low or "progress" in low,
                "rationale": "Coerced from non-JSON model output",
            }

        if role == "trajectory_rank":
            return {"ranked_trajectory_ids": []}

        if role == "task_discovery":
            return {"tasks": []}

        return {}

    def _new_state_id(self, task_id: int) -> str:
        return f"s_{task_id}_{uuid.uuid4().hex[:10]}"

    def _new_edge_id(self, task_id: int) -> str:
        return f"e_{task_id}_{uuid.uuid4().hex[:10]}"

    def _new_terminal_child(self, parent: StateNode, terminal_reason: str, priority_score: float) -> StateNode:
        return StateNode(
            run_id=self.store.run_id,
            task_id=parent.task_id,
            state_id=self._new_state_id(parent.task_id),
            parent_state_id=parent.state_id,
            depth=parent.depth + 1,
            creation_timestamp=time.time(),
            url=parent.url,
            netloc=parent.netloc,
            title=parent.title,
            dom_hash=parent.dom_hash,
            key_elements_hash=parent.key_elements_hash,
            viewport_hash=parent.viewport_hash,
            priority_score=priority_score,
            terminal=True,
            terminal_reason=terminal_reason,
            judge_label="blocked",
            judge_confidence=1.0,
        )

    def _make_edge(
        self,
        task_id: int,
        from_state_id: str,
        to_state_id: str,
        candidate: ActionCandidate,
        execution_ok: bool,
        llm_cached: bool,
        replay_fallback: bool = False,
        landing_similarity: float = 0.0,
        dedup_hit: bool = False,
        error_type: str = "",
        error_message: str = "",
        latency_ms: int = 0,
    ) -> ActionEdge:
        return ActionEdge(
            run_id=self.store.run_id,
            task_id=task_id,
            edge_id=self._new_edge_id(task_id),
            from_state_id=from_state_id,
            to_state_id=to_state_id,
            action_type=candidate.action_type,
            target_element_id=candidate.target_element_id,
            input_value=candidate.input_value,
            execution_ok=execution_ok,
            policy_confidence=candidate.confidence,
            dedup_hit=dedup_hit,
            replay_fallback=replay_fallback,
            landing_similarity=landing_similarity,
            llm_cached=llm_cached,
            error_type=error_type,
            error_message=error_message,
            latency_ms=latency_ms,
            reasoning=candidate.reasoning,
        )

    def _candidate_reasoning(self, candidate: ActionCandidate) -> dict[str, Any]:
        reasoning = dict(candidate.reasoning or {})
        reasoning.setdefault(
            "selected_action",
            {
                "action_type": candidate.action_type,
                "target_element_id": candidate.target_element_id,
                "input_value": candidate.input_value,
            },
        )
        return reasoning

    def _replay_callback_for_state(
        self,
        state: StateNode,
        states_by_id: dict[str, StateNode],
        edges_by_id: dict[str, ActionEdge],
    ):
        if state.parent_state_id is None:
            return None

        def replay(page: Any) -> None:
            self._replay_state_path(page, state, states_by_id, edges_by_id)

        return replay

    def _replay_state_path(
        self,
        page: Any,
        target_state: StateNode,
        states_by_id: dict[str, StateNode],
        edges_by_id: dict[str, ActionEdge],
    ) -> None:
        edge_path = self._replay_edge_path(target_state, states_by_id, edges_by_id)
        root_state = self._root_state_for(target_state, states_by_id)
        if root_state is not None and root_state.url:
            page.goto(root_state.url)
            if hasattr(self.navigator, "restore_session_storage"):
                self.navigator.restore_session_storage(page, root_state.session_storage_path)

        for edge in edge_path:
            candidate = ActionCandidate(
                action_type=edge.action_type,
                target_element_id=edge.target_element_id,
                input_value=edge.input_value,
                confidence=edge.policy_confidence,
                reasoning=edge.reasoning,
            )
            if hasattr(self.navigator, "replay_action"):
                execution_ok, _, _ = self.navigator.replay_action(page, candidate)
            else:
                execution = self.navigator.execute_action(page, candidate)
                execution_ok = execution.execution_ok
            if not execution_ok:
                break

    def _replay_edge_path(
        self,
        target_state: StateNode,
        states_by_id: dict[str, StateNode],
        edges_by_id: dict[str, ActionEdge],
    ) -> list[ActionEdge]:
        path: list[ActionEdge] = []
        current = target_state
        while current.parent_state_id is not None:
            edge = self._incoming_edge_for_state(current, edges_by_id)
            if edge is None:
                return []
            path.append(edge)
            parent = states_by_id.get(current.parent_state_id)
            if parent is None:
                return []
            current = parent
        path.reverse()
        return path

    def _incoming_edge_for_state(self, state: StateNode, edges_by_id: dict[str, ActionEdge]) -> ActionEdge | None:
        if state.parent_state_id is None:
            return None
        matches = [
            edge
            for edge in edges_by_id.values()
            if edge.from_state_id == state.parent_state_id and edge.to_state_id == state.state_id
        ]
        if not matches:
            return None
        matches.sort(key=lambda edge: (not edge.execution_ok, -edge.policy_confidence, edge.latency_ms))
        return matches[0]

    def _root_state_for(self, state: StateNode, states_by_id: dict[str, StateNode]) -> StateNode | None:
        current = state
        while current.parent_state_id is not None:
            parent = states_by_id.get(current.parent_state_id)
            if parent is None:
                return None
            current = parent
        return current

    def _trim_elements_for_prompt(
        self, elements: list[dict[str, Any]], max_elements: int = 50
    ) -> list[dict[str, Any]]:
        """Return a compact, token-budget-safe subset of elements for LLM prompts.

        Priority order: visible + in-viewport > visible > rest.
        Strips heavy fields (bbox, storage paths) to keep each entry small.
        """
        keep_fields = {"element_id", "tag", "role", "type", "text", "selector", "enabled"}

        def compact(el: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in el.items() if k in keep_fields and v not in (None, "", False)}

        in_vp = [compact(e) for e in elements if e.get("visible") and e.get("in_viewport")]
        visible_only = [compact(e) for e in elements if e.get("visible") and not e.get("in_viewport")]
        rest = [compact(e) for e in elements if not e.get("visible")]

        combined = in_vp + visible_only + rest
        return combined[:max_elements]

    def _load_elements_json(self, path: str) -> list[dict[str, Any]]:
        p = Path(path)
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict)]
        except json.JSONDecodeError:
            return []
        return []

    def _node_from_row(self, row: dict[str, Any]) -> StateNode:
        return StateNode(
            run_id=str(row.get("run_id", self.store.run_id)),
            task_id=int(row.get("task_id", 0)),
            state_id=str(row.get("state_id", "")),
            parent_state_id=row.get("parent_state_id"),
            depth=int(row.get("depth", 0)),
            creation_timestamp=float(row.get("creation_timestamp", 0.0)),
            url=str(row.get("url", "")),
            netloc=str(row.get("netloc", "")),
            title=str(row.get("title", "")),
            dom_hash=str(row.get("dom_hash", "")),
            key_elements_hash=str(row.get("key_elements_hash", "")),
            viewport_hash=str(row.get("viewport_hash", "")),
            branch_n=int(row.get("branch_n", 0)),
            priority_score=float(row.get("priority_score", 0.0)),
            screenshot_path=str(row.get("screenshot_path", "")),
            html_path=str(row.get("html_path", "")),
            elements_path=str(row.get("elements_path", "")),
            storage_state_path=str(row.get("storage_state_path", "")),
            session_storage_path=str(row.get("session_storage_path", "")),
            terminal=bool(row.get("terminal", False)),
            terminal_reason=str(row.get("terminal_reason", "")),
            judge_label=str(row.get("judge_label", "")),
            judge_confidence=float(row.get("judge_confidence", 0.0)),
            is_milestone=bool(row.get("is_milestone", False)),
            milestone_rationale=str(row.get("milestone_rationale", "")),
            reasoning=dict(row.get("reasoning", {})),
        )

    def _edge_from_row(self, row: dict[str, Any]) -> ActionEdge:
        return ActionEdge(
            run_id=str(row.get("run_id", self.store.run_id)),
            task_id=int(row.get("task_id", 0)),
            edge_id=str(row.get("edge_id", "")),
            from_state_id=str(row.get("from_state_id", "")),
            to_state_id=str(row.get("to_state_id", "")),
            action_type=str(row.get("action_type", "")),
            target_element_id=row.get("target_element_id"),
            input_value=row.get("input_value"),
            execution_ok=bool(row.get("execution_ok", True)),
            policy_confidence=float(row.get("policy_confidence", 0.0)),
            dedup_hit=bool(row.get("dedup_hit", False)),
            replay_fallback=bool(row.get("replay_fallback", False)),
            landing_similarity=float(row.get("landing_similarity", 0.0)),
            llm_cached=bool(row.get("llm_cached", False)),
            error_type=str(row.get("error_type", "")),
            error_message=str(row.get("error_message", "")),
            error_http_status=row.get("error_http_status"),
            latency_ms=int(row.get("latency_ms", 0)),
            reasoning=dict(row.get("reasoning", {})),
        )

    def _node_to_row(self, node: StateNode) -> dict[str, Any]:
        return {
            "run_id": node.run_id,
            "task_id": node.task_id,
            "state_id": node.state_id,
            "parent_state_id": node.parent_state_id,
            "depth": node.depth,
            "creation_timestamp": node.creation_timestamp,
            "url": node.url,
            "netloc": node.netloc,
            "title": node.title,
            "dom_hash": node.dom_hash,
            "key_elements_hash": node.key_elements_hash,
            "viewport_hash": node.viewport_hash,
            "branch_n": node.branch_n,
            "priority_score": node.priority_score,
            "screenshot_path": node.screenshot_path,
            "html_path": node.html_path,
            "elements_path": node.elements_path,
            "storage_state_path": node.storage_state_path,
            "session_storage_path": node.session_storage_path,
            "terminal": node.terminal,
            "terminal_reason": node.terminal_reason,
            "judge_label": node.judge_label,
            "judge_confidence": node.judge_confidence,
            "is_milestone": node.is_milestone,
            "milestone_rationale": node.milestone_rationale,
            "reasoning": node.reasoning,
        }

    def _edge_to_row(self, edge: ActionEdge) -> dict[str, Any]:
        return {
            "run_id": edge.run_id,
            "task_id": edge.task_id,
            "edge_id": edge.edge_id,
            "from_state_id": edge.from_state_id,
            "to_state_id": edge.to_state_id,
            "action_type": edge.action_type,
            "target_element_id": edge.target_element_id,
            "input_value": edge.input_value,
            "execution_ok": edge.execution_ok,
            "policy_confidence": edge.policy_confidence,
            "dedup_hit": edge.dedup_hit,
            "replay_fallback": edge.replay_fallback,
            "landing_similarity": edge.landing_similarity,
            "llm_cached": edge.llm_cached,
            "error_type": edge.error_type,
            "error_message": edge.error_message,
            "error_http_status": edge.error_http_status,
            "latency_ms": edge.latency_ms,
            "reasoning": edge.reasoning,
        }
