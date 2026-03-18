# webdatagen

`webdatagen` builds a deduplicated DAG of browser states from seed tasks, then exports
DFS trajectories and Mind2Web-compatible evaluation artifacts.

## Quickstart

```bash
python -m webdatagen validate --config webdatagen/default_config.yaml
python -m webdatagen generate --config your_config.yaml
python -m webdatagen export-mind2web --run-id <run_id> --config your_config.yaml
python -m webdatagen prompts --list --config your_config.yaml
```

For the local Mind2Web-Live seed file in `mind2web-live_test_20241024 copy.json`,
use:

```bash
python -m webdatagen validate --config webdatagen/configs/mind2web_live_test_20241024_copy.yaml
python -m webdatagen generate --config webdatagen/configs/mind2web_live_test_20241024_copy.yaml
```

To run only a subset of seeds, use `seed_task_offset` and `seed_task_limit`.
An example config for the first 5 seeds is:

```bash
python -m webdatagen validate --config webdatagen/configs/mind2web_live_test_20241024_copy_small.yaml
python -m webdatagen generate --config webdatagen/configs/mind2web_live_test_20241024_copy_small.yaml
```

## Notes

- Default `evaluation_generation_mode` is `url_only`.
- Element-level evaluations in `full` mode are emitted as candidates for review.
- `auth_policy` and `side_effect_policy` are required and validated strictly.
