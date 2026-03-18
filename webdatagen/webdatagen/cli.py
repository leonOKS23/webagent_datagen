from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from webdatagen.config_schema import ConfigError, config_to_dict, load_config
from webdatagen.engine import Engine
from webdatagen.exporter_mind2web import export_task_record
from webdatagen.prompt_registry import PromptRegistry
from webdatagen.state_store import StateStore


def _latest_state_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("state_id", ""))
        if sid:
            out[sid] = row
    return out


def _export_existing_run(config, run_id: str) -> Path:
    store = StateStore(config, run_id=run_id)
    tasks = json.loads(Path(config.seed_tasks_path).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []

    for task in tasks:
        task_id = int(task["index"])
        task_dir = store.task_dir(task_id)
        states_rows = store.load_jsonl(task_dir / "states.jsonl")
        if not states_rows:
            continue
        latest = _latest_state_by_id(states_rows)
        milestones = [s for s in latest.values() if bool(s.get("is_milestone", False))]
        terminals = [s for s in latest.values() if bool(s.get("terminal", False))]
        if not terminals:
            continue
        terminals.sort(key=lambda x: float(x.get("judge_confidence", 0.0)), reverse=True)
        terminal = terminals[0]
        record, candidates = export_task_record(
            task_seed=task,
            milestones=milestones,
            terminal_state=terminal,
            mode=config.evaluation_generation_mode,
        )
        records.append(record)
        if config.evaluation_generation_mode == "full":
            store.write_evaluation_candidates(task_id, candidates)

    return store.write_mind2web_export(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="webdatagen")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--config", required=True)

    exp = sub.add_parser("export-mind2web")
    exp.add_argument("--run-id", required=True)
    exp.add_argument("--config", required=True)

    val = sub.add_parser("validate")
    val.add_argument("--config", required=True)

    prm = sub.add_parser("prompts")
    prm.add_argument("--list", action="store_true")
    prm.add_argument("--config", required=False)

    args = parser.parse_args(argv)

    try:
        if args.command == "prompts":
            reg = PromptRegistry()
            if args.list:
                for name, h in reg.all_hashes().items():
                    print(f"{name}\t{h}")
                return 0
            parser.error("prompts supports only --list")

        config = load_config(args.config)

        if args.command == "validate":
            print(json.dumps(config_to_dict(config), indent=2, sort_keys=True))
            return 0

        if args.command == "generate":
            engine = Engine(config=config)
            run_id = engine.run_all_tasks()
            print(run_id)
            return 0

        if args.command == "export-mind2web":
            output = _export_existing_run(config, run_id=args.run_id)
            print(str(output))
            return 0

    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 2

    return 1
