# Architecture

## Layering

```text
            api   bench   cli   paper
              \     |     /      /
               adapter   runtime
                  |
                store
                  |
                 core          (errors is shared by all)
```

Dependencies point downwards only:

- **`kvfold.core`** depends on PyTorch alone: the `Compressor` contract and
  catalogue, every compressor, the allocator and the numerical primitives.
  It knows nothing about models or storage.
- **`kvfold.store`** depends on `core`: payload storage by layer (`Cache`),
  a facade that tracks live layers (`Pool`), serialisable metadata (`Meta`,
  `LayerMeta`) and the `CacheBackend` protocol.
- **`kvfold.adapter`** and **`kvfold.runtime`** depend on `store`/`core`:
  framework integrations (Transformers, vLLM) and runtime helpers (`Profile`,
  `Seed`). Adapter modules are the only place that imports Transformers or
  vLLM machinery, and they are loaded lazily.
- **`kvfold.api`**, **`kvfold.bench`**, **`kvfold.paper`** and
  **`kvfold.cli`** sit on top: the user-facing session object, measurements
  and the command line.

`import kvfold` imports `core` eagerly so every compressor is registered;
everything that needs Transformers is resolved on first attribute access
through `kvfold.__getattr__`.

## Key abstractions

| Abstraction | Where | Role |
|---|---|---|
| `Compressor` | `core/base.py` | keyword-only dataclass ABC; subclasses with a `method` ClassVar self-register; `encode`/`reconstruct` per tensor, `compress`/`restore` per K/V pair |
| `Payload` | `core/base.py` | self-describing envelope; `data` holds every stored tensor, `metadata` the scalars and `format_version` |
| `Allocator` | `core/budget.py` | chooses one candidate per cell under a byte budget (`Bisect`, `Greedy`) |
| `CostModel`, `Spectrum`, `QuantisationNoise` | `core/budget.py` | exact bytes, measured spectra, measured noise |
| `ResidualCodec` | `core/residual.py` | rotate + quantise; `stored_bytes` equals what `encode` writes |
| `Projector`, `ProjectionCache` | `core/jl.py` | seeded orthonormal rotations; bounded LRU memo owned by each `Jolt` |
| `Decomposer` | `core/svd.py` | `Exact` or `Randomized` truncated SVD |
| `PartialTucker` | `core/tucker.py` | ST-HOSVD with the head mode pinned |
| `CacheBackend` | `store/ports.py` | storage protocol implemented by `Cache` and `Pool` |
| `Adapter` | `adapter/base.py` | enable/disable lifecycle, context manager, immutable `AdapterState` |
| `Benchmark` | `bench/base.py` | `measure()` plus seeding, provenance, JSON, report and plot |

## Data flow during generation

```text
model.generate
  -> wrapped _prepare_cache_for_generation      (installed by HF.enable)
  -> compressed DynamicCache subclass
       update(layer, new_k, new_v):
         old = Pool.retrieve(layer)             reconstruct from payloads
         full = cat(old, new)
         Pool.store(layer, full)                Compressor.compress -> 2 payloads
         CompressionStats.record_compress(...)
         return full                            attention runs on full tensors
```

Persistent state is only the payloads in the `Pool`; the framework's layer
objects hold metadata.

## Data flow inside JoLT (one layer)

```text
compress(K, V)
  cells = [Cell(spectrum, calibrated noise, energy) for K, V]
  plan  = allocator.optimize(cells, CostModel, noise)
  payloads = [encode_pick(x, pick)]             factors at dtype, residual vs stored factors
  measured = sum(energy * measured error)
  fallback = residual-only plan (exact errors)
  return better of the two
```

See the [algorithm walkthrough](../research/algorithm.md).

## Extension points

- **New compressor**: subclass `Compressor`
  ([guide](adding_a_compressor.md)).
- **New decomposition for JoLT**: override `Jolt.tucker`.
- **New allocation rule**: subclass `Allocator` (`initial`, optionally
  `fill`).
- **New storage**: implement `CacheBackend` and pass it to `Pool`.
- **New serving integration**: subclass `Adapter`.

Details and examples: [Extending JoLT](../research/extending.md).
