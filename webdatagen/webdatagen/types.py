from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    base_url: str
    name: str
    timeout_seconds: int = 60
    api_key: str = ""


@dataclass
class Config:
    seed_tasks_path: str
    output_root: str
    model: ModelConfig
    auth_policy: str
    side_effect_policy: str
    seed_task_offset: int = 0
    seed_task_limit: int = 0
    credentials_path: str = ""
    evaluation_generation_mode: str = "url_only"
    html_storage_mode: str = "full"
    max_depth: int = 12
    max_nodes_per_task: int = 200
    branch_n_max: int = 8
    branch_n_min: int = 1
    shallow_budget_ratio_depth_0_2: float = 0.40
    max_llm_calls_per_task: int = 400
    max_llm_calls_per_task_postprocess: int = 50
    high_confidence_threshold: float = 0.75
    landing_signature_threshold: float = 0.7
    navigation_timeout_ms: int = 30000
    allow_insecure_certs: bool = False
    browser_headless: bool = True
    max_disk_per_task_mb: int = 200
    max_concurrent_llm_requests: int = 1
    trajectory_dynamic_k_max: int = 12
    screenshot_format: str = "png"
    screenshot_timeout_ms: int = 120000
    llm_input_token_budget: int = 12000
    parallel_workers: int = 1
    allowlist_exceptions: list[str] = field(default_factory=list)
    enable_task_discovery: bool = True
    max_task_discovery_calls_per_task: int = 30
    task_discovery_min_depth: int = 1
    task_discovery_min_confidence: float = 0.5


@dataclass
class TaskSeed:
    index: int
    task: str
    reference_task_length: int
    evaluation: list[dict[str, Any]]


@dataclass
class ActionCandidate:
    action_type: str
    target_element_id: str | None = None
    input_value: str | None = None
    confidence: float = 0.5
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyDecision:
    terminal: bool
    confidence: float
    branch_n: int
    candidates: list[ActionCandidate] = field(default_factory=list)
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class StateCapture:
    url: str
    netloc: str
    title: str
    dom_hash: str
    key_elements_hash: str
    viewport_hash: str
    screenshot_bytes: bytes = b""
    html: str = ""
    elements: list[dict[str, Any]] = field(default_factory=list)
    dom_pairs: set[tuple[str, str]] = field(default_factory=set)
    storage_state: dict[str, Any] = field(default_factory=dict)
    session_storage: dict[str, str] = field(default_factory=dict)
    status_code: int | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass
class StateNode:
    run_id: str
    task_id: int
    state_id: str
    parent_state_id: str | None
    depth: int
    creation_timestamp: float
    url: str
    netloc: str
    title: str
    dom_hash: str
    key_elements_hash: str
    viewport_hash: str
    branch_n: int = 0
    priority_score: float = 0.0
    screenshot_path: str = ""
    html_path: str = ""
    elements_path: str = ""
    storage_state_path: str = ""
    session_storage_path: str = ""
    terminal: bool = False
    terminal_reason: str = ""
    judge_label: str = ""
    judge_confidence: float = 0.0
    is_milestone: bool = False
    milestone_rationale: str = ""
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionEdge:
    run_id: str
    task_id: int
    edge_id: str
    from_state_id: str
    to_state_id: str
    action_type: str
    target_element_id: str | None = None
    input_value: str | None = None
    execution_ok: bool = True
    policy_confidence: float = 0.0
    dedup_hit: bool = False
    replay_fallback: bool = False
    landing_similarity: float = 0.0
    llm_cached: bool = False
    error_type: str = ""
    error_message: str = ""
    error_http_status: int | None = None
    latency_ms: int = 0
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    trajectory_id: str
    task_id: int
    state_path: list[str]
    edge_path: list[str]
    milestones: list[str] = field(default_factory=list)
    terminal_state_id: str = ""
    terminal_label: str = ""
    terminal_confidence: float = 0.0
    trajectory_score: float = 0.0


@dataclass
class PrefixSample:
    sample_id: str
    task_id: int
    trajectory_id: str
    prefix_state_ids: list[str]
    prefix_edge_ids: list[str]
    next_action_label: str
    next_action_reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiscoveredTask:
    discovered_task_id: str
    source_task_id: int
    source_state_id: str
    task: str
    confidence: float
    category: str = ""
    verifiable_info: str = ""
    source_url: str = ""
    source_title: str = ""
    state_path: list[str] = field(default_factory=list)
    edge_path: list[str] = field(default_factory=list)
    evaluation: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunManifest:
    run_id: str
    started_at: str
    ended_at: str = ""
    config_hash: str = ""
    prompt_hashes: dict[str, str] = field(default_factory=dict)
    estimated_llm_calls: int = 0
    actual_llm_calls_expansion: int = 0
    actual_llm_calls_postprocess: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_edges: int = 0
    replay_fallback_count: int = 0
    replay_fallback_rate: float = 0.0
    skipped_task_count: int = 0


def to_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"Unsupported type for to_dict: {type(obj)!r}")
