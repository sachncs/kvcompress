# Troubleshooting

## `ValueError: Pass at most one of target_memory and ratio.`

`Compression.enable` takes one rate or none (the compressor's default):

```python-skip
Compression.enable(model, "flash", target_memory=0.25)
Compression.enable(model, "flash", ratio=4.0)
Compression.enable(model, "int4")  # fixed-rate methods take no rate
```

## `UnsupportedMethodError: unknown method ...`

The method name is not registered. `Compressor.available()` lists valid names
(`jolt`, `flash`, `low`, `int2`, `int4`, `int8`, `fp8`, `fp16`, `bf16`,
`pass`). Names from 0.1 and 0.2 such as `lowrank` or `identity` are gone; see
[Migration](migration.md).

## `MethodConfigError: invalid config for method ...`

An option is not a field of that compressor, or its value is invalid (for
example `ratio <= 1` for `jolt`, or `bits` containing 3). Options are per
method: `int4` has no `ratio`, `bits` or `seed`.

```python
from kvfold import Compressor

print(sorted(Compressor.options("int4")))
```

## `AllocatorNoFeasibleError: target ratio ... not reachable`

Even the cheapest candidates exceed the budget. This happens at very high
ratios on small tensors, or when `bits` excludes the cheap widths (for
example `bits=(8,)` at 8x). Lower the ratio or widen `bits`.

## `SerializationError: payload format version ...`

The payload or exported file was produced by an older kvfold. Recompress it
with the current version; there is no converter.

## `ShapeError` / `CacheValidationError`

Compressors take two 3-D tensors `(m, T, dh)` of identical shape with no
zero-length axis. `Cache.store` also accepts 4-D `(B, n_kv, T, dh)` and
reshapes it.

## `DeviceError: Float8 is not supported on Apple MPS`

Use `bf16`, an integer method, or compress on CPU.

## Output quality drops

- Lower the ratio. Check [Choosing a ratio](performance_guide.md): on GPT-2
  small, combined errors reach 0.1 to 0.15 at 4x on some layers.
- At 2x prefer `int8`, which beats JoLT there.
- Generation recompresses each layer every step, so error can accumulate;
  measure perplexity with `kvfold perplexity`.

## Compression is slow

JoLT and Flash spend a few hundred milliseconds per layer on CPU, mostly
measuring spectra and calibrating the residual codec. For per-token
recompression use `int4` or `int8`. See
[Choosing a ratio](performance_guide.md#speed).

## `disable()` and leftover caches

`disable()` restores the model's cache-preparation hook and generation
config and is idempotent; `session.active` reports the state. Create a new
cache (or let `generate` create one) after disabling rather than reusing a
cache object that was built while compression was enabled.

## Nothing is logged

kvfold never configures logging. Enable it in your application
(`logging.getLogger("kvfold").setLevel(logging.INFO)` plus a handler), or pass
`--log-level INFO` to the CLI.
