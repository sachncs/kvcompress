# Contributing

Thanks for your interest in contributing to kvfold.

## Start here

- [Setup](docs/dev/setup.md): environment, the gate, building the docs
- [Architecture](docs/dev/architecture.md): package layering
- [Style](docs/dev/style.md): naming, classes, docstrings, logging
- [Testing](docs/dev/testing.md): contract, property and docs tests
- [Adding a compressor](docs/dev/adding_a_compressor.md)

## Workflow

1. Fork and create a topic branch.
2. Make atomic commits with [Conventional Commits](https://www.conventionalcommits.org/)
   messages in the imperative mood.
3. Run the gate before pushing:

   ```bash
   uv sync --locked --extra dev
   uv run ruff check kvfold tests examples scripts
   uv run ruff format --check kvfold tests examples scripts
   uv run mypy kvfold
   uv run python scripts/check_conventions.py
   uv run python scripts/check_doc_links.py
   uv run pytest -m "not slow and not integration and not gpu"
   ```

4. If you touched documentation, also build it and run its code blocks:

   ```bash
   uv run --frozen --with "mkdocstrings[python]" --with mkdocs-material mkdocs build --strict
   uv run pytest tests/docs
   ```

5. Open a pull request that references any related issue.

## Principles

- `kvfold.core` depends only on PyTorch; storage, adapters and the API build
  on it, never the other way round. Only adapter modules import Transformers
  or vLLM.
- No leading-underscore names, no module-level functions and no `try`
  statements in `kvfold/` (classes, methods and dataclasses instead; see
  `docs/dev/style.md` for what replaces `try`). The convention checker
  enforces all three.
- Public APIs have Google-style docstrings; the API reference is generated
  from them.
- Anything random takes a seed and uses its own generator.
- The library logs through `logging.getLogger(__name__)` and never configures
  handlers.
- Numbers in documentation come from `results/*.json` or a command recorded
  next to them. Do not quote numbers you have not measured.
- Breaking changes are explicit: update `CHANGELOG.md` and
  `docs/user/migration.md`; do not add compatibility aliases.

## Reporting bugs

Please include a minimal reproduction, the output of `kvfold version`, your
Python, PyTorch and Transformers versions, and your hardware (CPU, CUDA GPU or
Apple MPS).
