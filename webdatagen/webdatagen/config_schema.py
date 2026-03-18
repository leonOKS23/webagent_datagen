from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from webdatagen.constants import (
    AUTH_POLICIES,
    EVALUATION_MODES,
    HTML_STORAGE_MODES,
    SIDE_EFFECT_POLICIES,
)
from webdatagen.types import Config, ModelConfig


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _deep_merge(base[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a mapping: {path}")
    return data


def _validate_enum(name: str, value: str, valid_values: set[str]) -> None:
    if value not in valid_values:
        values = ", ".join(sorted(valid_values))
        raise ConfigError(f"Invalid {name}: {value!r}. Valid values: {values}")


def validate_config_dict(config: dict[str, Any]) -> None:
    required = [
        "seed_tasks_path",
        "output_root",
        "model",
        "auth_policy",
        "side_effect_policy",
    ]
    for key in required:
        if key not in config:
            raise ConfigError(f"Missing required config key: {key}")

    if not isinstance(config["model"], dict):
        raise ConfigError("Config key 'model' must be a mapping")

    model = config["model"]
    for key in ["base_url", "name"]:
        if not model.get(key):
            raise ConfigError(f"Missing required config key: model.{key}")

    for key in ["seed_tasks_path", "output_root", "auth_policy", "side_effect_policy"]:
        if not config.get(key):
            raise ConfigError(f"Missing required config key: {key}")

    if int(config.get("seed_task_offset", 0)) < 0:
        raise ConfigError("seed_task_offset must be >= 0")
    if int(config.get("seed_task_limit", 0)) < 0:
        raise ConfigError("seed_task_limit must be >= 0")

    _validate_enum("auth_policy", config["auth_policy"], AUTH_POLICIES)
    _validate_enum("side_effect_policy", config["side_effect_policy"], SIDE_EFFECT_POLICIES)

    evaluation_mode = config.get("evaluation_generation_mode", "url_only")
    _validate_enum("evaluation_generation_mode", evaluation_mode, EVALUATION_MODES)

    html_mode = config.get("html_storage_mode", "full")
    _validate_enum("html_storage_mode", html_mode, HTML_STORAGE_MODES)

    if config.get("max_depth", 0) <= 0:
        raise ConfigError("max_depth must be > 0")
    if config.get("max_nodes_per_task", 0) <= 0:
        raise ConfigError("max_nodes_per_task must be > 0")
    if not 0 < float(config.get("shallow_budget_ratio_depth_0_2", 0)) <= 1.0:
        raise ConfigError("shallow_budget_ratio_depth_0_2 must be in (0, 1]")


def config_hash(config: Config | dict[str, Any]) -> str:
    payload = config_to_dict(config) if isinstance(config, Config) else config
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def config_to_dict(config: Config) -> dict[str, Any]:
    return {
        "seed_tasks_path": config.seed_tasks_path,
        "output_root": config.output_root,
        "model": {
            "base_url": config.model.base_url,
            "name": config.model.name,
            "timeout_seconds": config.model.timeout_seconds,
            "api_key": config.model.api_key,
        },
        "auth_policy": config.auth_policy,
        "side_effect_policy": config.side_effect_policy,
        "seed_task_offset": config.seed_task_offset,
        "seed_task_limit": config.seed_task_limit,
        "credentials_path": config.credentials_path,
        "evaluation_generation_mode": config.evaluation_generation_mode,
        "html_storage_mode": config.html_storage_mode,
        "max_depth": config.max_depth,
        "max_nodes_per_task": config.max_nodes_per_task,
        "branch_n_max": config.branch_n_max,
        "branch_n_min": config.branch_n_min,
        "shallow_budget_ratio_depth_0_2": config.shallow_budget_ratio_depth_0_2,
        "max_llm_calls_per_task": config.max_llm_calls_per_task,
        "max_llm_calls_per_task_postprocess": config.max_llm_calls_per_task_postprocess,
        "high_confidence_threshold": config.high_confidence_threshold,
        "landing_signature_threshold": config.landing_signature_threshold,
        "navigation_timeout_ms": config.navigation_timeout_ms,
        "allow_insecure_certs": config.allow_insecure_certs,
        "browser_headless": config.browser_headless,
        "max_disk_per_task_mb": config.max_disk_per_task_mb,
        "max_concurrent_llm_requests": config.max_concurrent_llm_requests,
        "trajectory_dynamic_k_max": config.trajectory_dynamic_k_max,
        "screenshot_format": config.screenshot_format,
        "screenshot_timeout_ms": config.screenshot_timeout_ms,
        "llm_input_token_budget": config.llm_input_token_budget,
        "parallel_workers": config.parallel_workers,
        "allowlist_exceptions": list(config.allowlist_exceptions),
        "enable_task_discovery": config.enable_task_discovery,
        "max_task_discovery_calls_per_task": config.max_task_discovery_calls_per_task,
        "task_discovery_min_depth": config.task_discovery_min_depth,
        "task_discovery_min_confidence": config.task_discovery_min_confidence,
    }


def load_config(path: str | Path) -> Config:
    package_default = Path(__file__).with_name("default_config.yaml")
    default_data = _load_yaml(package_default)
    user_data = _load_yaml(Path(path))
    merged = _deep_merge(default_data, user_data)
    validate_config_dict(merged)

    model_data = merged["model"]
    model = ModelConfig(
        base_url=str(model_data["base_url"]),
        name=str(model_data["name"]),
        timeout_seconds=int(model_data.get("timeout_seconds", 60)),
        api_key=str(model_data.get("api_key", "")),
    )

    return Config(
        seed_tasks_path=str(merged["seed_tasks_path"]),
        output_root=str(merged["output_root"]),
        model=model,
        auth_policy=str(merged["auth_policy"]),
        side_effect_policy=str(merged["side_effect_policy"]),
        seed_task_offset=int(merged.get("seed_task_offset", 0)),
        seed_task_limit=int(merged.get("seed_task_limit", 0)),
        credentials_path=str(merged.get("credentials_path", "")),
        evaluation_generation_mode=str(merged.get("evaluation_generation_mode", "url_only")),
        html_storage_mode=str(merged.get("html_storage_mode", "full")),
        max_depth=int(merged.get("max_depth", 12)),
        max_nodes_per_task=int(merged.get("max_nodes_per_task", 200)),
        branch_n_max=int(merged.get("branch_n_max", 8)),
        branch_n_min=int(merged.get("branch_n_min", 1)),
        shallow_budget_ratio_depth_0_2=float(merged.get("shallow_budget_ratio_depth_0_2", 0.40)),
        max_llm_calls_per_task=int(merged.get("max_llm_calls_per_task", 400)),
        max_llm_calls_per_task_postprocess=int(merged.get("max_llm_calls_per_task_postprocess", 50)),
        high_confidence_threshold=float(merged.get("high_confidence_threshold", 0.75)),
        landing_signature_threshold=float(merged.get("landing_signature_threshold", 0.7)),
        navigation_timeout_ms=int(merged.get("navigation_timeout_ms", 30000)),
        allow_insecure_certs=bool(merged.get("allow_insecure_certs", False)),
        browser_headless=bool(merged.get("browser_headless", True)),
        max_disk_per_task_mb=int(merged.get("max_disk_per_task_mb", 200)),
        max_concurrent_llm_requests=int(merged.get("max_concurrent_llm_requests", 1)),
        trajectory_dynamic_k_max=int(merged.get("trajectory_dynamic_k_max", 12)),
        screenshot_format=str(merged.get("screenshot_format", "png")),
        screenshot_timeout_ms=int(merged.get("screenshot_timeout_ms", 120000)),
        llm_input_token_budget=int(merged.get("llm_input_token_budget", 12000)),
        parallel_workers=int(merged.get("parallel_workers", 1)),
        allowlist_exceptions=list(merged.get("allowlist_exceptions", [])),
        enable_task_discovery=bool(merged.get("enable_task_discovery", True)),
        max_task_discovery_calls_per_task=int(merged.get("max_task_discovery_calls_per_task", 30)),
        task_discovery_min_depth=int(merged.get("task_discovery_min_depth", 1)),
        task_discovery_min_confidence=float(merged.get("task_discovery_min_confidence", 0.5)),
    )
