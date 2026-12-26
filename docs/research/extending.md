# Extending JoLT

JoLT is built from small strategy objects. Each section below names the
variation point, shows how to use it, and says what it does not cover.

## A different token-mode decomposition

`Jolt.tucker(x)` returns the `PartialTucker` used for both calibration and
encoding; `Flash` overrides only this method. A subclass that does not
declare its own `method` is not registered and keeps producing `"jolt"`
payloads, which `Compressor.decode` reads with `Jolt.reconstruct`:

```python
from dataclasses import dataclass

import torch

from kvfold import Compressor, Jolt
from kvfold.core import PartialTucker, Randomized


@dataclass(kw_only=True)
class DeepSketchJolt(Jolt):
    """JoLT with a four-step randomised token SVD."""

    def tucker(self, x: torch.Tensor) -> PartialTucker:
        return PartialTucker(token_decomposer=Randomized(seed=self.seed, power=4))


torch.manual_seed(0)
key, value = torch.randn(4, 128, 32), torch.randn(4, 128, 32)
compressor = DeepSketchJolt(ratio=3.0)
key_payload, value_payload = compressor.compress(key, value)
assert key_payload.method == "jolt"
assert Compressor.decode(key_payload).shape == key.shape
```

To make it selectable by name, declare `method: ClassVar[str] = "..."`; see
[Adding a compressor](../dev/adding_a_compressor.md).

## A different allocator

An `Allocator` subclass implements `initial(grids, budget)` (a feasible start
index per cell plus the multiplier used); `Allocator.fill` then spends the
leftover bytes. Overriding `fill` changes the spending rule. This allocator
stops after the Lagrangian step:

```python
from dataclasses import dataclass

import torch

from kvfold import Bisect, Jolt


@dataclass(frozen=True)
class LagrangeOnly(Bisect):
    """Bisect without the greedy fill."""

    @staticmethod
    def fill(grids, chosen, budget):
        return list(chosen)


torch.manual_seed(0)
x = torch.randn(4, 96, 32)
for allocator in (Bisect(4.0), LagrangeOnly(4.0)):
    key_payload, value_payload = Jolt(ratio=4.0, allocator=allocator).compress(x, x.roll(1, 1))
    used = key_payload.bytes_compressed + value_payload.bytes_compressed
    print(type(allocator).__name__, used)
```

The allocator receives one layer's cells; cross-layer allocation would need
`Jolt.compress` (or a new compressor) to see several layers at once, which
the `Compressor` contract (one layer per call) does not provide today.

## A different candidate grid

`RankGrid(dense=32, growth=1.125, factored=True)` controls which ranks are
considered. A coarser grid is faster to search and slightly worse:

```python
from kvfold import Bisect, Jolt
from kvfold.core.budget import RankGrid

coarse = Jolt(ratio=4.0, allocator=Bisect(4.0, grid=RankGrid(dense=8, growth=1.5)))
print(coarse.allocator.grid.ranks(64))
```

## A different rotation

`Projector` subclasses choose only the entry law (`sample`); seeding and
orthonormalisation live in the base class, so any law yields an exactly
invertible rotation. Jolt accepts `distribution="gaussian"` or
`"rademacher"`. Adding a third law means adding a `Projector` subclass,
registering it in `ProjectionCache.projectors` and extending `Jolt`'s
`distribution` validation; there is no runtime hook for it.

## A different storage backend

`kvfold.store.ports.CacheBackend` is the storage protocol (`store`,
`retrieve`, `payload`, `evict_layer`, memory accounting, `metadata`,
`layers`, `__len__`, `__contains__`). `Pool(compressor, backend=...)` accepts
any implementer; `Cache` is the in-memory one.

```python
import torch

from kvfold import Cache, Compressor, Pool

compressor = Compressor.create("int4")
pool = Pool(compressor, backend=Cache(compressor, max_layers=8))
pool.store(0, torch.randn(2, 16, 8), torch.randn(2, 16, 8))
print(list(pool.layers()), f"{pool.compression_ratio():.2f}x")
```

The Hugging Face adapter builds its own `Pool` with the default backend; it
does not yet accept an injected backend.

## Quantiser layouts

The residual codec and the integer baselines share `IntQuantizer`. Grouped or
asymmetric layouts are options, not subclasses:

```python
import torch

from kvfold import Compressor

x = torch.randn(4, 32, 64)
grouped = Compressor.create("jolt", ratio=4.0, per_channel=False, group_size=32)
asymmetric = Compressor.create("int4", symmetric=False)
for compressor in (grouped, asymmetric):
    key_payload, _ = compressor.compress(x, x)
    print(compressor.method, key_payload.bytes_compressed)
```
