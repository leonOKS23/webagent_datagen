from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    path = parsed.path.rstrip("/")
    normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"
    if parsed.query:
        normalized += f"?{parsed.query}"
    return normalized


def netloc(url: str) -> str:
    return urlparse(url).netloc.lower()


def dedup_key(url: str, dom_hash: str, key_elements_hash: str, viewport_hash: str) -> str:
    canonical = f"{normalize_url(url)}|{dom_hash}|{key_elements_hash}|{viewport_hash}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_key(prompt_version_hash: str, dom_hash: str, task_id: int, viewport_hash: str) -> str:
    raw = f"{prompt_version_hash}|{dom_hash}|{task_id}|{viewport_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def effective_branch_max(branch_n_max: int, depth: int) -> int:
    return max(1, branch_n_max - depth)


def bounded_branch_n(llm_branch_n: int, branch_n_max: int, depth: int, branch_n_min: int = 1) -> int:
    capped = min(max(llm_branch_n, branch_n_min), effective_branch_max(branch_n_max, depth))
    return max(branch_n_min, capped)


def jaccard_similarity(a: set[tuple[str, str]], b: set[tuple[str, str]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    intersection = len(a.intersection(b))
    union = len(a.union(b))
    if union == 0:
        return 0.0
    return intersection / union


def verify_landing_signature(
    parent_url: str,
    current_url: str,
    parent_dom_pairs: set[tuple[str, str]],
    current_dom_pairs: set[tuple[str, str]],
    threshold: float,
) -> tuple[bool, float]:
    parent_norm = normalize_url(parent_url)
    current_norm = normalize_url(current_url)
    if parent_norm == current_norm:
        return True, 1.0

    if netloc(parent_url) != netloc(current_url):
        return False, 0.0

    if not parent_dom_pairs or not current_dom_pairs:
        return True, 0.5

    score = jaccard_similarity(parent_dom_pairs, current_dom_pairs)
    return score >= threshold, score


@dataclass(order=True)
class QueueItem:
    sort_key: tuple[float, int, float] = field(init=False, repr=False)
    priority_score: float
    depth: int
    creation_timestamp: float
    state_id: str = field(compare=False)

    def __post_init__(self) -> None:
        # Use negative priority for max-heap behavior on top of min-heap.
        self.sort_key = (-self.priority_score, self.depth, self.creation_timestamp)


class BestFirstQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[tuple[float, int, float], int, QueueItem]] = []
        self._counter = 0

    def push(self, state_id: str, priority_score: float, depth: int, creation_timestamp: float) -> None:
        item = QueueItem(
            state_id=state_id,
            priority_score=float(priority_score),
            depth=int(depth),
            creation_timestamp=float(creation_timestamp),
        )
        heapq.heappush(self._heap, (item.sort_key, self._counter, item))
        self._counter += 1

    def pop(self) -> QueueItem:
        _, _, item = heapq.heappop(self._heap)
        return item

    def __len__(self) -> int:
        return len(self._heap)


def dedup_on_enqueue(
    dedup_index: dict[str, str],
    key: str,
    candidate_state_id: str,
) -> tuple[bool, str]:
    """Return (is_new_node, state_id_to_use)."""
    existing = dedup_index.get(key)
    if existing is not None:
        return False, existing
    dedup_index[key] = candidate_state_id
    return True, candidate_state_id


def shallow_budget_limit(max_nodes_per_task: int, ratio: float) -> int:
    return max(1, int(max_nodes_per_task * ratio))


def depth_bucket(depth: int) -> str:
    return "0_2" if depth <= 2 else "3_plus"


def should_block_shallow_expansion(depth: int, shallow_created: int, shallow_limit: int) -> bool:
    return depth <= 2 and shallow_created >= shallow_limit
