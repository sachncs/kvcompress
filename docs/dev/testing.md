# Testing

## Layout

| Path | What |
|---|---|
| `tests/unit/core/` | compressors, allocator, quantiser, residual codec, rotations, SVD, Tucker, registry; contract and property tests |
| `tests/unit/store/`, `tests/unit/bench/`, `tests/unit/paper/` | storage, benchmarks, perplexity |
| `tests/unit/*.py` | adapters, CLI, errors, runtime, kernels, vLLM, conventions |
| `tests/integration/` | GPT-2 generation, compressed forward passes and perplexity, cache residency, Apple MPS (marked `integration` / `mps`) |
| `tests/docs/` | runs every Python block in `README.md` and `docs/` |
| `tests/fixtures/kv/` | captured GPT-2 K/V (`gpt2.safetensors`) and its provenance (`gpt2.json`) |

Markers: `slow`, `integration` (downloads a model), `gpu` (CUDA), `mps`
(Apple MPS). The default CI selection is
`-m "not slow and not integration and not gpu"`.

## Contract tests

`tests/unit/core/contract_test.py` pins what users rely on, independent of
internals, on synthetic tensors and on the GPT-2 fixture:

- the requested ratio is honoured for K and V together (never exceeded, not
  wasted);
- error does not fall as compression rises;
- at equal or fewer bytes JoLT is at least as accurate as every quantisation
  and low-rank baseline;
- `Compressor.decode` reproduces `restore` from the payload alone.

When an algorithm change breaks a contract test, the change is wrong or the
contract needs a documented revision; do not loosen tolerances silently.

## Property tests

`tests/unit/core/property_test.py` uses Hypothesis over every method in
`Compressor.available()`:

- restore preserves shape and dtype, and byte accounting is exact;
- the same seed and input give bit-identical payloads;
- payloads survive a safetensors/JSON round trip and decode to exactly what
  `restore` returns;
- allocating methods meet their target ratio whenever it is feasible.

A new compressor is picked up automatically, so it must satisfy all of them.

## Regression tests for fixed bugs

Every bug fix lands with a test that fails on the old code. Examples: the
rotation tests in `tests/unit/core/jl_test.py` and
`tests/unit/core/residual_test.py` assert orthogonality, exact inversion and
bit-width-bounded codec error (they fail on the pre-0.3 non-orthogonal
projection); the budget tests assert that `CostModel` equals
`Payload.bytes_compressed`.

## Documentation tests

`tests/docs/docblocks_test.py` extracts every ` ```python ` block from
`README.md` and `docs/**/*.md` and executes it in a fresh namespace with the
repository root as working directory and `HF_HUB_OFFLINE=1`. Blocks that load
GPT-2 run only when it is already in the local Hugging Face cache and are
skipped otherwise. Mark code that needs another model, a GPU or the network
as ` ```python-skip `.

## Running

```bash
uv run pytest -m "not slow and not integration and not gpu"   # what CI runs
uv run pytest tests/unit/core -q                               # one package
uv run pytest tests/docs -q                                    # documentation blocks
uv run pytest -m integration                                   # downloads GPT-2
uv run pytest --cov=kvfold --cov-report=term-missing
```

## Coverage

CI fails below 95% combined line and branch coverage of `kvfold/`
(`--cov-branch --cov-fail-under=95`). Only `kvfold/kernel/triton/tucker.py`
is omitted, because it needs CUDA. The lowest packages are the adapters,
runtime, cli and paper (85% to 92%); core, store, api and errors are near or
at 100%.

## Mutation testing

`mutmut` is configured in `pyproject.toml` and runs in spawn mode: forked
workers segfault on macOS, and mutmut counts a crashed worker as a killed
mutant.

```bash
uv run --frozen --with mutmut mutmut run
```

Scores measured on 0.3.0 (equal-weight allocation, instance-owned caches),
1680 mutants against `tests/unit/core`:

| Module | Mutants | Survived | Score |
|---|---:|---:|---:|
| `budget` | 696 | 75 | 89.2% |
| `quant` | 426 | 25 | 94.1% |
| `residual` | 131 | 16 | 87.8% |
| `tucker` | 214 | 34 | 84.1% |
| `jl` | 213 | 41 | 80.8% |
| **total** | 1680 | 191 | 88.6% |

Most survivors are equivalent mutants: log text, `strict=` on equal-length
`zip`, dtype choices with the same numeric result, lock and LRU bookkeeping
that only changes timing, and the unused 8-bit packing branch. List them with
`mutmut results` and inspect one with `mutmut show <name>`.

## Fixtures

`tests/conftest.py` provides seeded K/V fixtures (`tiny_kv`, `medium_kv`,
`large_kv`, `kv_factory`) and `compressor_factory`. Prefer the captured GPT-2
fixture when a test is about quality: Gaussian data has a flat spectrum and
says little about real caches.
