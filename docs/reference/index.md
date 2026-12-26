# API reference

These pages are generated from the docstrings in the source tree with
[mkdocstrings](https://mkdocstrings.github.io/), so they always match the
code they were built from.

| Page | Contents |
|---|---|
| [kvfold.core](core.md) | `Compressor` contract, every built-in compressor, allocator, quantiser, residual codec, rotations, SVD and Tucker primitives |
| [kvfold.store](store.md) | `Cache`, `Pool`, `Meta`/`LayerMeta`, the `CacheBackend` port |
| [kvfold.api](api.md) | `Compression`, `TargetMemory` |
| [kvfold.adapter](adapter.md) | `Adapter`, `CompressionStats`, Hugging Face adapter, vLLM export/import bridge, vLLM offload handler |
| [kvfold.bench](bench.md) | Benchmarks, K/V samples and capture, provenance, reporting, perplexity |

The top-level package re-exports the most used names:

- eager (only need PyTorch): `Compressor`, `Payload`, `Stats`, `Family`,
  `FORMAT_VERSION`, `Jolt`, `Flash`, `Low`, `Int2`, `Int4`, `Int8`,
  `Float8`, `Fp16`, `Bf16`, `Pass`, `Bisect`, `Greedy`;
- lazy (import Transformers on first access): `Compression`,
  `CompressionStats`, `TargetMemory`, `HF`, `Cache`, `Pool`, `Meta`,
  `LayerMeta`.
