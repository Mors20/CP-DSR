# Local setup

From the repository root, copy `scripts/runtime_config.example.json` to `scripts/runtime_config.json`. Set `data_paths` to your audio directories and `python_envs` to your [Python environments](../environments/README.md). Relative paths in this JSON resolve from its directory.

```bash
python scripts/unpack_manifests.py
python scripts/configure_runtime.py --config scripts/runtime_config.json --output .runtime
```

This creates the local launchers in `.runtime/CP-DSR/`. Use a new output directory when changing the configuration.
