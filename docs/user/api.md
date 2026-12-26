# Using the API

This page is a guided tour. The [API reference](../reference/index.md) is
generated from the docstrings and lists every class and method.

## Top-level names

```python
import kvfold

eager = [
    "Compressor",
    "Payload",
    "Stats",
    "Family",
    "FORMAT_VERSION",
    "Jolt",
    "Flash",
    "Low",
    "Int2",
    "Int4",
    "Int8",
    "Float8",
    "Fp16",
    "Bf16",
    "Pass",
    "Bisect",
    "Greedy",
]
lazy = [
    "Compression",
    "CompressionStats",
    "TargetMemory",
    "HF",
    "Cache",
    "Pool",
    "Meta",
    "LayerMeta",
]
assert set(eager + lazy) <= set(kvfold.__all__)
assert kvfold.FORMAT_VERSION == 4
```

The eager names need only PyTorch. The lazy names import Transformers (or the
store) the first time you touch them.

## `Compression`: a Hugging Face model

```python-skip
from kvfold import Compression

session = Compression.enable(
    model,  # a transformers PreTrainedModel
    "flash",  # method, default "flash"
    target_memory=0.25,  # or ratio=4.0, exactly one of the two
    cache_implementation="dynamic",  # or "dynamic_full"
    device=None,  # inferred from the model
    seed=1,  # any further keyword is a compressor option
)
model.generate(...)
print(session.stats.snapshot())  # compress/decompress calls, bytes, ratio
session.disable()  # idempotent; also done by leaving a `with` block
```

`Compression.enable` validates everything before touching the model:

- at most one of `target_memory` / `ratio` (`ValueError` otherwise); with
  neither, the compressor's default applies;
- `target_memory` must be a real number in `(0, 1]` (`TargetMemory` raises
  `TypeError` or `ValueError`);
- the method must be registered (`UnsupportedMethodError`) and options must be
  fields of that compressor (`MethodConfigError`).

If the method has a `ratio` option (`jolt`, `flash`, `low`) the resolved ratio
is passed to it; fixed-rate methods ignore it and log a warning. The session
exposes `model`, `active`, `stats` (a `CompressionStats`), `adapter` and
`cache()`.

`generate()` builds the compressed cache itself. A direct forward pass builds
an ordinary, uncompressed cache unless you pass `session.cache()`:

```python-skip
with Compression.enable(model, "int4") as session:
    out = model(ids, past_key_values=session.cache(), use_cache=True)
```

Each new cache clears the session's store, so use one cache at a time per
session.

```python
import pytest

from kvfold import TargetMemory

assert TargetMemory(0.5).ratio == 2.0
with pytest.raises(ValueError):
    TargetMemory(1.5)
with pytest.raises(TypeError):
    TargetMemory(True)
```

## `Compressor`: tensors in, payloads out

```python
import torch

from kvfold import Compressor, Jolt
from kvfold.errors import MethodConfigError, UnsupportedMethodError

compressor = Compressor.create("jolt", ratio=4.0, seed=3)
assert isinstance(compressor, Jolt) and compressor.ratio == 4.0

direct = Jolt(ratio=4.0, seed=3)  # equivalent: the dataclass itself
assert direct == compressor

for bad in (lambda: Compressor.create("nope"), lambda: Compressor.create("jolt", rank=4)):
    try:
        bad()
    except (UnsupportedMethodError, MethodConfigError) as error:
        print(type(error).__name__, error)
```

`compress(key, value)` takes two tensors of the same 3-D shape `(m, T, dh)`
with no empty axis and returns `(key_payload, value_payload)`;
`restore(key_payload, value_payload)` returns tensors of the original shape
and dtype. `Compressor.decode(payload)` decodes any payload by its `method`.

```python
import torch

from kvfold import Compressor

torch.manual_seed(0)
key, value = torch.randn(4, 96, 32), torch.randn(4, 96, 32)
compressor = Compressor.create("jolt", ratio=3.0)
key_payload, value_payload = compressor.compress(key, value)

print(key_payload.method, key_payload.shape, key_payload.dtype)
print({name: key_payload.metadata[name] for name in ("r_token", "r_feature", "bits")})
print(sorted(key_payload.data))  # the tensors that are counted
print(key_payload.bytes_original, key_payload.bytes_compressed)

record = compressor.history()[-1]  # one Stats per compress call
print(f"{record.compression_ratio:.2f}x in {record.compress_ms:.0f} ms")
```

JoLT payload metadata records `r_token`, `r_feature`, `bits`, the tail
masses of the truncation and, when a residual is stored, the codec settings
(`residual_bits`, `residual_seed`, ...). A rank of `(0, 0)` means the payload
is the rotated quantised tensor alone.

## Payload versions

```python
import pytest
import torch

from kvfold import Compressor
from kvfold.errors import SerializationError

payload, _ = Compressor.create("int4").compress(torch.randn(2, 8, 16), torch.randn(2, 8, 16))
assert payload.metadata["format_version"] == 4
payload.metadata["format_version"] = 1
with pytest.raises(SerializationError):
    Compressor.decode(payload)
```

## Choosing an allocator

`Bisect` (the default) bisects a Lagrange multiplier, then spends leftover
bytes greedily; `Greedy` starts from every cell's cheapest candidate and only
spends greedily. Pass one with the same target ratio:

```python
import torch

from kvfold import Greedy, Jolt

torch.manual_seed(0)
x = torch.randn(4, 64, 32)
compressor = Jolt(ratio=4.0, allocator=Greedy(4.0))
key_payload, value_payload = compressor.compress(x, x.flip(1))
total = key_payload.bytes_compressed + value_payload.bytes_compressed
assert (key_payload.bytes_original * 2) / total >= 4.0
```

## The cache store

`Cache` holds payloads by layer and reconstructs on read; `Pool` adds
live-layer tracking on top of any `CacheBackend`. Both accept
`(B, n_kv, T, dh)` or `(n_kv, T, dh)` tensors.

```python
import torch

from kvfold import Cache, Compressor

cache = Cache(Compressor.create("int8"), max_layers=2)
for layer in range(3):
    cache.store(layer, torch.randn(1, 2, 16, 8), torch.randn(1, 2, 16, 8))

assert sorted(cache.layers()) == [1, 2]  # layer 0 was evicted (LRU)
key, value = cache.retrieve(2)
print(key.shape, f"{cache.compression_ratio():.2f}x")
print(cache.metadata().to_dict()["schema_version"])
```

## Logging

The library logs to the `kvfold` logger hierarchy and attaches only a
`logging.NullHandler`; it never configures handlers. Applications opt in:

```python
import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger("kvfold").setLevel(logging.INFO)  # or DEBUG for allocator plans
```

The CLI's `--log-level` option is the only place kvfold calls
`logging.basicConfig`.

## Errors

All library errors derive from `kvfold.errors.KVCompressError` and carry a
stable `code`, a message and an optional hint. The ones you are most likely to
meet: `UnsupportedMethodError`, `MethodConfigError`, `ShapeError`,
`CacheValidationError`, `SerializationError`, `AllocatorNoFeasibleError`
(the requested ratio is not reachable), `DeviceError` and `DTypeError`. See
[Errors](../dev/errors.md).
