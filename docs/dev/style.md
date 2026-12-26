# Style guide

## Naming

- **No leading-underscore names.** Not for methods (`def _helper`), not for
  attributes (`self._lock`), not for module globals (`_REGISTRY`), not for
  import aliases. Dunders (`__init__`) and the throwaway `_` are fine.
  `scripts/check_conventions.py` enforces this in CI.
- **One-word class names where they read well** (`Cache`, `Pool`, `Jolt`,
  `Bisect`); no `-Manager`, `-Helper`, `-Factory` suffixes.
- **Spell things out**: `key_payload`, not `kp`; `features`, not `d`, except
  where a docstring maps the code to a formula.
- **No compatibility aliases.** A rename is an explicit break recorded in the
  [migration guide](../user/migration.md) and the changelog, with every
  in-repository caller updated.

## Classes over free functions

Inside `kvfold/` there are no module-level functions except a package's
`__getattr__` (for lazy imports) and `@triton.jit` kernels. Behaviour lives on
the class it belongs to, as a method, `classmethod` or `staticmethod`:
`TargetMemory(0.25).ratio` instead of a free parsing function,
`Compressor.create` instead of a factory function. The convention checker
enforces this too.

Configuration is a dataclass. Compressors are keyword-only dataclasses whose
fields are their options, so `Compressor.options(method)` and validation in
`__post_init__` are the single source of truth. That validation raises
`MethodConfigError` itself, naming the method and the field.

## No try statements

`kvfold/` contains no `try`, neither `except` nor `finally`; the convention
checker rejects both. Each use has a direct replacement:

- **Expected failure**: check the condition first (`method in catalogue`,
  `shutil.which("git")`, required keys present) and raise or return.
- **A failure the caller can recover from**: return it as a value.
  `Allocator.attempt` returns `Plan | AllocatorNoFeasibleError`, and
  `optimize` raises what `attempt` returns.
- **Optional dependency**: `kvfold.lazy.OptionalModule(name).load()` returns
  the module or `None`; `.version()` returns the distribution version or
  `None`.
- **Cleanup or rollback**: register it with `contextlib.ExitStack().callback`,
  and `pop_all()` once the work has succeeded if the cleanup is only for
  failure.

## Docstrings

Google style, checked by ruff's pydocstyle rules (`D`, `google`
convention, configured in `ruff.toml`; tests are exempt). Every public class documents
its `Attributes:`, every public method its `Args:`, `Returns:` and
`Raises:` where they apply. The API reference is rendered from these
docstrings by mkdocstrings, so write them for readers of the website.

State tensor shapes explicitly: `(m, T, dh)` for a cell, `(m·T, dh)` for its
flattened view.

## Logging

- Every module creates `log = logging.getLogger(__name__)`.
- The library never adds handlers or calls `logging.basicConfig`;
  `kvfold/__init__.py` attaches a single `logging.NullHandler`. The CLI's
  `--log-level` is the only place handlers are configured.
- Levels: `DEBUG` for per-call detail (allocator plans, shapes), `INFO` for
  lifecycle events (session started, benchmark written, JoLT falling back to
  residual-only), `WARNING` for recoverable surprises. Errors raise; they are
  not logged and swallowed.
- Use `%`-style arguments (`log.debug("x=%d", x)`), not f-strings, so
  disabled levels cost nothing.

## Types and formatting

- Python 3.11+, `from __future__ import annotations` in every module.
- `ruff check` and `ruff format` (line length 100); `mypy kvfold`.
- Prefer frozen dataclasses for values and explicit `ClassVar` annotations
  for class-level constants and catalogues.

## State and randomness

- No hidden global mutable state. The one process-wide object, the
  compressor catalogue, is explicit and documented. Caches (rotations,
  noise calibrations) belong to the compressor instance that uses them.
- Anything random takes a seed and uses its own `torch.Generator`; never
  consume the caller's global RNG stream.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/), one logical
change per commit, imperative mood:

```text
fix(jl): orthonormalise projections so the residual codec inverts exactly
refactor(core): dataclass compressor registry, exact rate-distortion allocator
docs: rewrite the user guide for the 0.3 API
```
