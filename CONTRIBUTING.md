# Contributing

Most useful right now: **hardware reports** (NVIDIA and AMD are untested), bug reports with the error text, and sprites
you made that we may show in the README.

- **Nodes** are in `ComfyUI-SpriteKiln/`: algorithms in `sk_core.py`, nodes in the `nodes_*.py` files.
- **Workflows** are generated. Edit `build/build_workflows.py`, not the JSON, and run it with ComfyUI running.
- **Web app** is plain JavaScript in `webui/`, no build step.
- **Models** are listed in `scripts/models.json`. Say which licence a new model has.

Run `python -m pytest tests` before a pull request. For a bug fix, add a test that fails without it. For a change to
prompts or sampling, show a before and after with the same seed.
