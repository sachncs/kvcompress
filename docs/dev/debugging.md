# Debugging

## Turn on logging

kvfold never configures logging itself. In an application:

```python
import logging

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("kvfold").setLevel(logging.DEBUG)
```

From the CLI, pass `--log-level DEBUG` before the command. At `DEBUG` you see
allocator plans (target and achieved ratio, predicted error, picks), tensor
shapes and cache stores; at `INFO`, session start, compressor creation,
benchmark progress and JoLT's closed-loop switch to a residual-only plan.

## See what JoLT chose

```python
import torch

from kvfold import Compressor

torch.manual_seed(0)
key, value = torch.randn(4, 96, 32), torch.randn(4, 96, 32)
compressor = Compressor.create("jolt", ratio=4.0)
compressor.compress(key, value)

record = compressor.history()[-1]
# bytes, ratio, compress_ms, key_pick/value_pick = (r_token, r_feature, bits)
print(record.to_dict())
```

## Inspect a cache store

```python
import torch

from kvfold import Cache, Compressor

cache = Cache(Compressor.create("jolt", ratio=3.0))
cache.store(0, torch.randn(4, 64, 32), torch.randn(4, 64, 32))
print(cache.stats())  # n_layers, bytes_original, bytes_compressed, bytes_resident, ...
for entry in cache.metadata().layers:
    print(entry.layer, entry.kind, entry.r_token, entry.r_feature, entry.bits)
```

## Time a block

```python
import torch

from kvfold import Compressor
from kvfold.runtime import Profile

key = value = torch.randn(4, 64, 32)
compressor = Compressor.create("int4")
profile = Profile()
with profile.record("compress", bytes_in=2 * key.numel() * key.element_size()):
    compressor.compress(key, value)
print(profile.summary())
```

## Is compression active on a model?

```python-skip
from kvfold import HF

session = Compression.enable(model, "int8")
print(session.active, HF.is_active(model))  # True True
print(session.adapter.state())  # immutable AdapterState snapshot
session.disable()
print(session.active, HF.is_active(model))  # False False
```

## Common pitfalls

- **Disabling mid-generation.** Disable between `generate` calls, not inside
  a streaming loop.
- **Reusing a cache object across enable/disable.** Let `generate` build a
  new cache after toggling compression.
- **Comparing K and V errors separately.** JoLT gives bytes to whichever of
  K and V is harder to compress; compare the combined
  `sqrt((e_K² + e_V²) / 2)` error it minimises.
- **Trusting reconstruction error alone.** It does not predict perplexity
  well (see `docs/research/results.md`); measure with
  `kvfold perplexity`, which scores tokens that read the compressed cache.
- **Benchmarking on Gaussian data.** It has a flat spectrum and hides how the
  methods behave on real caches; capture K/V with `kvfold capture`.

## Reporting a bug

Open an issue with the output of `kvfold version`, your Python, PyTorch and
Transformers versions, hardware (CPU, CUDA GPU or MPS) and a minimal
reproduction.
