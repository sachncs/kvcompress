# Compression methods

Every method is a registered `Compressor` subclass. `Compressor.available()`
lists them in registration order and `Compressor.options(method)` returns their
configurable dataclass fields.

| Method | Class | Family | Options (defaults) | Rate |
|---|---|---|---|---|
| `jolt` | `Jolt` | low rank | `ratio=3.0`, `bits=(0, 2, 4, 8)`, `dtype=torch.float16`, `distribution="gaussian"`, `symmetric=True`, `per_channel=True`, `group_size=None`, `seed=0`, `allocator=None` | `ratio` |
| `flash` | `Flash` | low rank | as `jolt`, plus `cap=None` | `ratio` |
| `low` | `Low` | low rank | `ratio=3.0`, `rank=None`, `dtype=torch.float16` | `ratio`, or `rank` |
| `int2`, `int4`, `int8` | `Int2`, `Int4`, `Int8` | quantised | `symmetric=True`, `per_channel=True`, `group_size=None` | fixed |
| `fp8` | `Float8` | quantised | `variant="e4m3"` (or `"e5m2"`), `per_channel=True`, `group_size=None` | fixed |
| `fp16`, `bf16` | `Fp16`, `Bf16` | cast | none | fixed |
| `pass` | `Pass` | passthrough | none | 1x |

Rates are relative to the input dtype. On a float16 `(12, 256, 64)` tensor
(`results/memory.json`): `int8` and `fp8` give 2.00x, `int4` 3.99x, `int2`
7.96x, and `fp16` 1.00x.

## `jolt`

Partial Tucker factors plus a rotated, quantised residual, with ranks and
residual width chosen per layer by a rate-distortion allocator. The achieved
ratio lands at or just above the target (for example 4.02x to 4.03x for a 4x
target in `results/memory.json`). Options:

- `ratio`: target compression ratio, `> 1`.
- `bits`: residual widths the allocator may use, a non-empty subset of
  `{0, 2, 4, 8}`. `bits=(0,)` forces a factors-only encoding.
- `dtype`: storage dtype of the Tucker factors (`float16`, `bfloat16` or
  `float32`). The core is stored divided by a float32 scale, so float16
  cannot overflow.
- `distribution`: entry law of the rotation before orthonormalisation,
  `"gaussian"` or `"rademacher"`.
- `symmetric`, `per_channel`, `group_size`: residual quantiser layout.
- `seed`: base seed; keys use `2*seed`, values `2*seed + 1`.
- `allocator`: a `Bisect` (default) or `Greedy` instance. Its own
  `target_ratio` sets the budget, so build it with the same ratio, for
  example `Jolt(ratio=4.0, allocator=Greedy(4.0))`.

## `flash`

`jolt` with a seeded randomised SVD (Halko, Martinsson and Tropp, with a QR
after every power step) for the token mode. `cap` bounds the ranks worth
sketching; larger ranks fall back to the exact SVD. With `cap=None` it is
`clamp(ceil(T / 32), 32, 512)`, with a floor of 64 when `ratio >= 5`.

At `T = 256` the randomised path is rarely taken and Flash is not
consistently faster than JoLT (`results/speed.json`); its advantage is
expected only for long contexts, which have not been benchmarked here.

## `low`

Truncated SVD of the flattened `(m·T, dh)` matrix. With `rank=None` the rank
is the largest whose bytes fit `bytes_original / ratio`. Singular values are
stored in float32. This is a baseline: real KV caches are not low rank enough
for it to be competitive (relative errors 0.30 to 0.76 at 2x to 8x on GPT-2,
see [Measured results](../research/results.md)).

## `int2`, `int4`, `int8`

Uniform integer quantisation along the last axis with bit packing. Symmetric
mode is mid-rise: all `2^b` levels are used and no zero-point is stored. For
`b <= 4` the scale of each group is chosen by an MSE-optimal clipping search.
`per_channel=False` with `group_size=g` uses one scale per `g` channels per
row; `symmetric=False` stores an offset per scale.

## `fp8`

Scaled FP8. Each scale group is divided by `amax / fp8_max`, cast to
`float8_e4m3fn` or `float8_e5m2`, and stored bit-cast as `uint8`. Not
supported on Apple MPS (`DeviceError`).

## `fp16`, `bf16`, `pass`

Casts and the identity. `pass` is selected automatically by
`Compression.enable` when the requested ratio is exactly 1.

## Which one?

- Want a fixed 2x, 4x or 8x and speed matters: `int8`, `int4`, `int2`.
- Want a ratio the quantisers do not offer (3x, 5x, 6x), or usually lower
  error than a quantiser at the same budget: `jolt` (or `flash` for long
  contexts). Check your own layers: at a ratio just above a quantiser's own
  rate, the quantiser can win.
- Want a reference point: `low`, `fp8`, `pass`.
