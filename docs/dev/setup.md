# Setup

## Clone and install

```bash
git clone https://github.com/sachncs/kvcompress
cd kvcompress
uv sync --locked --extra dev
```

Add `--extra bench`, `--extra paper` or `--extra docs` as needed. Run every
tool through `uv run` (or `uv run --frozen` to forbid lockfile changes).

## The gate

```bash
uv run ruff check kvfold tests examples scripts
uv run ruff format --check kvfold tests examples scripts
uv run mypy kvfold
uv run pydocstyle --convention=google --match='.*\.py' --add-ignore=D100,D104,D105,D107 kvfold
uv run python scripts/check_conventions.py      # no leading-underscore names, no free functions
uv run python scripts/check_doc_links.py        # relative Markdown links resolve
uv run pytest -m "not slow and not integration and not gpu" --cov=kvfold
uv run coverage report --fail-under=90
```

CI (`.github/workflows/ci.yaml`) runs the same checks on Ubuntu and macOS for
Python 3.11 to 3.13.

## Integration tests

`pytest -m integration` downloads GPT-2 (pinned revision) on first use;
`pytest -m mps` needs Apple Silicon. `HF_HUB_OFFLINE=1` keeps runs offline
once the model is cached.

## Building the documentation

The site is built with MkDocs Material and mkdocstrings. The API reference
pages (`docs/reference/`) are generated from the docstrings, so they need the
`mkdocstrings[python]` plugin in addition to the `docs` extra:

```bash
uv run --frozen --with "mkdocstrings[python]" --with mkdocs-material mkdocs build --strict
uv run --frozen --with "mkdocstrings[python]" --with mkdocs-material mkdocs serve
```

The build writes to `build/docs/`. `--strict` turns every warning (broken
link, page missing from the nav, unresolved docstring reference) into an
error. The Pages workflow publishes the result under `/docs/` next to the
marketing site.

`tests/docs/docblocks_test.py` executes every ` ```python ` block in
`README.md` and `docs/`. Use ` ```python-skip ` for code that needs a model
other than the cached GPT-2, a GPU or network access, and ` ```text ` for
shell transcripts or historical (0.2) code.

## Project layout

```text
kvfold/
  __init__.py        eager core exports, lazy integration exports, NullHandler
  api.py             Compression, TargetMemory
  cli.py             Typer Cli class: version, validate, benchmark, perplexity, profile, compress, capture
  errors.py          KVCompressError hierarchy
  core/              compressors, allocator, quantiser, residual codec, rotations, SVD, Tucker
  store/             Cache, Pool, Meta/LayerMeta, CacheBackend port
  adapter/           Adapter base and CompressionStats, HF, VllmBridge, Offload
  runtime/           Profile, Seed
  kernel/triton/     optional fused Tucker reconstruction
  bench/             Benchmark classes, KvSample, KvCapture, Provenance, Reporter, Plotter
  paper/             PerplexityBenchmark
tests/
  unit/              per-package unit, contract and property tests
  integration/       GPT-2 and MPS tests (marked)
  docs/              executes documentation code blocks
  fixtures/kv/       captured GPT-2 K/V and its provenance
scripts/             convention and link checkers, fixture capture, reproduction script
examples/            runnable scripts
docs/                this site
site/                the Vite + React landing page
```
