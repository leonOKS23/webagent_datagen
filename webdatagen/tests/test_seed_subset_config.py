from __future__ import annotations

import json

import pytest

from webdatagen.config_schema import ConfigError, load_config
from webdatagen.engine import Engine
from webdatagen.types import Config, ModelConfig


def _write_config(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_seed_subset_fields_load(tmp_path):
    path = _write_config(
        tmp_path,
        """
seed_tasks_path: /tmp/tasks.json
seed_task_offset: 2
seed_task_limit: 5
output_root: /tmp/out
model:
  base_url: http://localhost:8000
  name: qwen

auth_policy: skip
side_effect_policy: allow_all
""",
    )
    cfg = load_config(path)
    assert cfg.seed_task_offset == 2
    assert cfg.seed_task_limit == 5


def test_negative_seed_subset_fields_fail(tmp_path):
    path = _write_config(
        tmp_path,
        """
seed_tasks_path: /tmp/tasks.json
seed_task_limit: -1
output_root: /tmp/out
model:
  base_url: http://localhost:8000
  name: qwen

auth_policy: skip
side_effect_policy: allow_all
""",
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_engine_load_seed_tasks_honors_offset_and_limit(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(
        json.dumps(
            [
                {"index": 0, "task": "zero", "reference_task_length": 1, "evaluation": []},
                {"index": 1, "task": "one", "reference_task_length": 1, "evaluation": []},
                {"index": 2, "task": "two", "reference_task_length": 1, "evaluation": []},
                {"index": 3, "task": "three", "reference_task_length": 1, "evaluation": []},
            ]
        ),
        encoding="utf-8",
    )

    cfg = Config(
        seed_tasks_path=str(seed),
        output_root=str(tmp_path / "runs"),
        model=ModelConfig(base_url="http://localhost:1", name="qwen"),
        auth_policy="skip",
        side_effect_policy="allow_all",
        seed_task_offset=1,
        seed_task_limit=2,
    )
    eng = Engine(config=cfg, navigator=object())
    tasks = eng._load_seed_tasks(str(seed))
    assert [t.index for t in tasks] == [1, 2]
