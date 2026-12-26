# Adding a compressor

A compressor is a keyword-only dataclass that subclasses `Compressor`.
Declaring a `method` class variable registers it under that name the moment
the class is defined (`Compressor.__init_subclass__`); from then on
`Compressor.create`, `Compressor.options`, `Compressor.decode`,
`Compression.enable`, the benchmarks and the CLI all accept it.

## 1. Write the class

Implement two methods:

- `encode(self, x, kind) -> Payload`: compress one `(m, T, dh)` tensor;
  `kind` is `"key"` or `"value"` (use it to derive independent seeds). Wrap
  the result with `self.package(x, metadata, data)`, which stamps
  `format_version` and the byte counts.
- `reconstruct(self, payload) -> torch.Tensor`: rebuild the tensor from the
  payload alone, in the original shape and dtype. `restore` calls it on the
  compressor that encoded the payload, so instance caches are reused;
  `Compressor.decode(payload)` calls it on a default-constructed instance, so
  every field needs a default and decoding must not depend on options.

Every tensor needed to decode goes in `data` (it is counted by
`Payload.bytes_compressed`); every scalar goes in `metadata`.

```python
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold import Compressor, Family, Payload


@dataclass(kw_only=True)
class TokenStride(Compressor):
    """Keep every ``stride``-th token and repeat it on restore (a toy).

    Attributes:
        stride: keep one token in this many.
    """

    method: ClassVar[str] = "token-stride"
    family: ClassVar[Family] = Family.LOW_RANK

    stride: int = 2

    def __post_init__(self) -> None:
        """Validate the stride."""
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1; got {self.stride}")

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Store the kept tokens."""
        kept = x[:, :: self.stride].contiguous()
        return self.package(x, {"stride": self.stride}, {"kept": kept})

    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """Repeat each kept token ``stride`` times and trim to length."""
        stride = int(payload.metadata["stride"])
        tokens = int(payload.shape[1])
        restored = payload.data["kept"].repeat_interleave(stride, dim=1)[:, :tokens]
        return restored.to(payload.dtype)


assert "token-stride" in Compressor.available()
compressor = Compressor.create("token-stride", stride=4)
x = torch.randn(2, 16, 8)
key_payload, value_payload = compressor.compress(x, x)
assert Compressor.decode(key_payload).shape == x.shape
assert key_payload.bytes_original == 4 * key_payload.bytes_compressed
```

Rules the base class and tests rely on:

- **Fields are options.** Validate them in `__post_init__` and raise
  `ValueError`/`TypeError`; `Compressor.create` turns those into
  `MethodConfigError`. Use `ClassVar` for anything that is not an option.
- **`method` must be unique.** Registering a different class under an
  existing name raises `TypeError`.
- **No per-call state** except the `stats_history` the base class keeps, so
  one instance can be shared across threads.
- **Seeds, not global RNG.** Use a private `torch.Generator` seeded from an
  option (see `Jolt.cell_seed`).
- **Joint K/V allocation** is done by overriding `compress(key, value)`, as
  `Jolt` does; call `self.validate(key, value)` first and `self.record(...)`
  after.
- **Changing an existing payload layout** means bumping
  `kvfold.core.base.FORMAT_VERSION`, so old payloads fail loudly.

## 2. Put it in the package

Add the module under `kvfold/core/` and import the class in
`kvfold/core/__init__.py` (and `kvfold/__init__.py` if it should be a
top-level name). Importing `kvfold.core` must define the class, otherwise it
is not registered.

## 3. Tests

The property tests in `tests/unit/core/property_test.py` iterate over
`Compressor.available()`, so the new method is checked for shape and dtype
preservation, exact byte accounting, determinism and serialisation round
trips without extra code. Add unit tests for its own error behaviour and,
if it has a rate knob, a contract test against the baselines on the GPT-2
fixture.

## 4. Documentation

Add a row to [Compression methods](../user/compression_methods.md) and, if it
changes the public surface, to the changelog. The API reference picks up the
docstrings automatically once the module is listed in
`docs/reference/core.md`.
