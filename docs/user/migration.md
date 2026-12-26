# Migrating from 0.2 to 0.3

0.3 replaced the public API. There are no compatibility aliases: every old
name below raises `AttributeError` or `ImportError` in 0.3. The table was
derived by comparing `kvfold/__init__.py`, `kvfold/api.py`,
`kvfold/config.py`, `kvfold/adapter/*.py` and `kvfold/cli.py` at commit
`5964ba0` (the last commit with the 0.2 API) with the current tree.

## Entry points

| 0.2 | 0.3 |
|---|---|
| `kvfold.enable_compression(model, method=..., ratio=...)` | `kvfold.Compression.enable(model, method, ratio=...)` (method may be positional) |
| `CompressionHandle` (returned by `enable_compression`) | `Compression` (the session object) |
| `handle.disable()` / `disable_compression(handle)` | `session.disable()`, or leave a `with Compression.enable(...)` block |
| `handle.is_active` | `session.active` |
| `handle.stats_dict()` | `session.stats.snapshot()` |
| `parse_target_memory(0.25)` | `TargetMemory(0.25).ratio` |
| `build_compressor(method, **kwargs)` | `Compressor.create(method, **options)` |
| `supported_methods()` | `Compressor.available()` |
| `method_descriptors()`, `MethodName` | `Compressor.options(method)`, `Compressor.resolve(method)` |
| `kvfold.config.MethodConfig`, `MethodConfigRegistry`, `JoltConfig`, ... | removed: each compressor dataclass *is* its config |
| `kvfold.core.dispatch`, `kvfold.core.builtins`, `kvfold.method` | removed: subclasses self-register on definition |

## Keyword arguments

| 0.2 | 0.3 |
|---|---|
| `enable_compression(..., layer_groups=G)` | removed; allocation is per layer (K and V jointly) |
| `enable_compression(..., bits=(0, 2, 4, 8), seed=0)` | still accepted, but only as options of compressors that have them (`jolt`, `flash`); passing them to e.g. `int4` raises `MethodConfigError` |
| `distribution="sparse"` (JoLT) | removed; `"gaussian"` or `"rademacher"` |
| `cap_policy=` (Flash) | removed; `cap=None` derives the cap |
| `low` with `rank=64` default | `low` derives the rank from `ratio` unless `rank` is given |
| `int4`/`int8` accepted `bits=` | the width is the class (`Int2`, `Int4`, `Int8`); `bits` is not an option |
| `pass` accepted `dtype=` | `pass` has no options |
| `Bisect(target_ratio, epsilon_squared=..., factor_dtype_bytes=..., element_size_bytes=..., max_token_rank=..., bits_grid=...)` | `Bisect(target_ratio, grid=RankGrid(...), iterations=80)`; bytes come from `CostModel`, noise is measured |

## Classes and functions

| 0.2 | 0.3 |
|---|---|
| `IntQuant` (one class, `bits` field) | `Int2`, `Int4`, `Int8` (subclasses of `kvfold.core.IntQuant`) |
| `kvfold.core.quant.IntQuant` (the quantiser), `quantize_tensor`, `dequantize_tensor`, `bit_packing_signed`, `estimate_int_bytes`, `Quantizer`, `FloatCastQuantizer` | `kvfold.core.IntQuantizer`, `QuantizedTensor`, `BitPacker`, `ScaleLayout`; `IntQuantizer.stored_bytes` |
| `kvfold.core.residual.Residual`, `encode_residual`, `decode_residual`, `estimate_residual_bytes` | `kvfold.core.ResidualCodec` (`encode`, `decode`, `stored_bytes`) |
| `kvfold.core.jl.Sparse` | removed |
| `TuckerDecomposer`, `TuckerReconstructor`, `TuckerBackendRegistry`, `HoSVDDecomposer`, `TorchReconstructor` | `kvfold.core.PartialTucker` (`decompose`, `reconstruct`) and `Tucker` |
| `AllocatorRegistry` | removed; pass an `Allocator` instance |
| `kvfold.runtime.pool.Pool` (tensor recycling) | removed (`kvfold.Pool` is the store facade) |
| `kvfold.adapter.vllm.export_kv(model, path, method=, ratio=, bits=, seed=)` | `VllmBridge.export_kv(model, path, method=..., **options)` |
| `kvfold.adapter.vllm.import_kv(model, path, target_memory=, ratio=, method=, ...)` | `VllmBridge.import_kv(model, path, strict=True)`; the method is read from the sidecar |
| `is_vllm_available()` | `VllmBridge.available()` |
| `is_vllm_offload_available()`, `vllm_offload_version()` | `OffloadSupport.available()`, `OffloadSupport.installed_version()` |
| `kvfold.bench.memory.run_memory_sweep`, `kvfold.bench.speed.run_speed_sweep`, `kvfold.paper.table2.run_table2` | `MemoryBenchmark`, `SpeedBenchmark`, `ReconstructionBenchmark` (`.standard(samples, ...)`, `.run()`, `.to_json()`) |
| `make_synthetic_kv` | `KvSample.gaussian`, `KvSample.spectral`, `KvSample.load` |

## Scripts and CLI

| 0.2 | 0.3 |
|---|---|
| `scripts/run_table2_reconstruction.py` | `kvfold benchmark --suite reconstruction` |
| `scripts/run_memory_benchmark.py`, `scripts/run_speed_benchmark.py` | `kvfold benchmark --suite memory` / `--suite speed` |
| `scripts/run_table1_perplexity.py` | `kvfold perplexity` |
| `scripts/validate_install.py` | `kvfold validate` |
| `scripts/profile_model.py` | `kvfold profile` |
| `scripts/run_needle_haystack.py`, `scripts/sweep_compression_ratio.py` | removed |
| `kvfold benchmark --timeout --output-dir` (subprocess per suite) | `kvfold benchmark --suite --kv --method --ratio --output-dir --plot ...` (in process) |
| `kvfold compress --seed --bits` | removed options; `kvfold compress --model --method --target --prompt --max-new --cache-implementation` |
| (none) | new: `kvfold capture`, `kvfold perplexity`, global `--log-level` |

## Data formats

- **Payloads** now carry `metadata["format_version"] == 2`.
  `Compressor.decode` raises `SerializationError` for anything else, including
  0.2 payloads (which had no version). Recompress; there is no converter.
- **Cache metadata** (`Meta.to_dict()`) is at `schema_version` 2; other
  versions are rejected by `Meta.from_dict`.
- **vLLM exports** carry a sidecar `format_version`; files written by 0.2 are
  rejected by `VllmBridge.import_kv`.

## Behaviour changes worth knowing

- The residual rotation is now orthonormal and inverted exactly. In 0.2 the
  residual's round-trip error was near 1.0 at every bit width, so JoLT
  results from 0.2 are not comparable.
- The allocator's byte model is exact. In 0.2 it charged
  `(bits // 8) * m * T * dh` bytes for the residual, i.e. **zero** bytes for 2-
  and 4-bit residuals, so 0.2 overshot its byte budgets.
- The default `Compression.enable` method is still `"flash"`.

## Before and after

```text
# 0.2
from kvfold import enable_compression, build_compressor
handle = enable_compression(model, method="flash", target_memory=0.25)
model.generate(...)
print(handle.stats_dict())
handle.disable()
compressor = build_compressor("jolt", ratio=3.0)
```

```python-skip
# 0.3
from kvfold import Compression, Compressor

with Compression.enable(model, "flash", target_memory=0.25) as session:
    model.generate(...)
    print(session.stats.snapshot())
compressor = Compressor.create("jolt", ratio=3.0)
```
