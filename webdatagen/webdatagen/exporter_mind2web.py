from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from webdatagen.constants import ELEMENT_MATCH_FNS, URL_MATCH_FNS
from webdatagen.types import DiscoveredTask


def _mk_url_eval(match_fn: str, url: str, ref_answer: str) -> dict[str, Any]:
    return {
        "match_function_name": match_fn,
        "content": {
            "key": "",
            "reference_answer": ref_answer,
            "url": url,
        },
    }


def _selector_from_milestone(milestone: dict[str, Any]) -> str:
    selector = str(milestone.get("selector", "")).strip()
    if selector:
        return selector
    reasoning = milestone.get("reasoning", {})
    if not isinstance(reasoning, dict):
        return ""
    action = reasoning.get("selected_action", {})
    if not isinstance(action, dict):
        return ""
    return str(action.get("target_element_id", "")).strip()


def export_task_record(
    task_seed: dict[str, Any],
    milestones: list[dict[str, Any]],
    terminal_state: dict[str, Any],
    mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_text = str(task_seed.get("task", ""))
    index = int(task_seed.get("index", 0))
    ref_len = int(task_seed.get("reference_task_length", 0))
    terminal_url = str(terminal_state.get("url", ""))

    evals: list[dict[str, Any]] = []
    domain = urlparse(terminal_url).netloc
    if domain:
        evals.append(_mk_url_eval("url_included_match", terminal_url, domain.split(".")[0] + "."))
    for m in milestones:
        murl = str(m.get("url", ""))
        if murl:
            evals.append(_mk_url_eval("url_included_match", murl, urlparse(murl).path or "/"))
    evals.append(_mk_url_eval("url_exactly_match", terminal_url, terminal_url))
    evals.append(_mk_url_eval("url_semantic_match", terminal_url, task_text[:32]))

    record = {
        "index": index,
        "task": task_text,
        "reference_task_length": ref_len,
        "evaluation": [e for e in evals if e["match_function_name"] in URL_MATCH_FNS],
    }

    candidates: list[dict[str, Any]] = []
    if mode == "full":
        for m in milestones:
            selector = _selector_from_milestone(m)
            if not selector:
                continue
            candidates.append(
                {
                    "requires_human_review": True,
                    "source_state_id": m.get("state_id", ""),
                    "task_index": index,
                    "proposed_evaluations": [
                        {
                            "match_function_name": fn,
                            "method": "selector",
                            "content": {
                                "reference_answer": selector,
                                "netloc": m.get("netloc", ""),
                                "url": m.get("url", ""),
                            },
                        }
                        for fn in ELEMENT_MATCH_FNS
                    ],
                }
            )

    return record, candidates


def export_discovered_task_record(discovered: DiscoveredTask) -> dict[str, Any]:
    evals: list[dict[str, Any]] = []
    domain = urlparse(discovered.source_url).netloc
    if domain:
        evals.append(_mk_url_eval(
            "url_included_match",
            discovered.source_url,
            domain.split(".")[0] + ".",
        ))
    evals.append(_mk_url_eval(
        "url_exactly_match",
        discovered.source_url,
        discovered.source_url,
    ))
    if discovered.verifiable_info:
        evals.append(_mk_url_eval(
            "url_semantic_match",
            discovered.source_url,
            discovered.verifiable_info[:64],
        ))

    for eval_entry in discovered.evaluation:
        if eval_entry.get("match_function_name") in URL_MATCH_FNS | ELEMENT_MATCH_FNS:
            evals.append(eval_entry)

    return {
        "index": discovered.discovered_task_id,
        "task": discovered.task,
        "reference_task_length": len(discovered.edge_path),
        "evaluation": evals,
        "source": {
            "discovered_from_task_id": discovered.source_task_id,
            "source_state_id": discovered.source_state_id,
            "source_url": discovered.source_url,
            "confidence": discovered.confidence,
            "category": discovered.category,
            "state_path": discovered.state_path,
            "edge_path": discovered.edge_path,
        },
    }
