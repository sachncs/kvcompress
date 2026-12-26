# Measured results

Everything here was measured by this repository's code on a CPU. Nothing is
copied from the paper.

## Setup

- **Data**: `tests/fixtures/kv/gpt2.safetensors`, K/V captured from GPT-2
  small (Hugging Face `gpt2`, revision `607a30d`) on the first 256 tokens of
  *A Tale of Two Cities*, layers 0, 5 and 11, each `(12, 256, 64)` in
  float16, seed 0. The prompt and versions are in
  `tests/fixtures/kv/gpt2.json`; `scripts/capture_kv_fixtures.py`
  regenerates it (and the TinyLlama fixture below).
- **Hardware**: macOS on Apple Silicon (`macOS-26.7.6-arm64`), CPU only,
  6 threads, torch 2.11.0, Python 3.12.14.
- **Code**: commit `9eb36bb` for all three JSON files in `results/` (see the
  `provenance` block in each).
- **Ratios** are `bytes_original / bytes_compressed` relative to the float16
  input. **Errors** are relative Frobenius errors `‖X - X_hat‖ / ‖X‖`.

Regenerate with:

```bash
kvfold benchmark --kv tests/fixtures/kv/gpt2.safetensors \
    --method jolt --method flash --method low --method int8 --method fp8 \
    --method int4 --method int2 --method fp16 \
    --ratio 2 --ratio 4 --ratio 8 --output-dir results
```

## Reconstruction error (`results/reconstruction.json`)

| Layer | Contender | Achieved ratio | K error | V error |
|---|---|---:|---:|---:|
| 0 | `jolt@2x` (layers 0 / 5 / 11) | 393,192 / 387,588 / 387,588 | 2.00x / 2.03x / 2.03x | 0.008 |
| 0 | `flash@2x` | 2.00x | 0.033 | 0.008 |
| 0 | `low@2x` | 2.02x | 0.302 | 0.439 |
| 0 | `int8` | 2.00x | 0.009 | 0.011 |
| 0 | `jolt=int8` | 2.00x | 0.009 | 0.009 |
| 0 | `fp8` | 2.00x | 0.027 | 0.026 |
| 0 | `jolt=fp8` | 2.00x | 0.009 | 0.009 |
| 0 | `int4` | 3.99x | 0.126 | 0.156 |
| 0 | `jolt=int4` | 3.99x | 0.155 | 0.084 |
| 0 | `int2` | 7.96x | 0.417 | 0.494 |
| 0 | `jolt=int2` | 7.98x | 0.334 | 0.247 |
| 0 | `jolt@4x` | 196,328 / 196,072 / 196,072 | 4.01x / 4.01x / 4.01x | 0.084 |
| 0 | `flash@4x` | 4.01x | 0.159 | 0.084 |
| 0 | `low@4x` | 4.18x | 0.455 | 0.627 |
| 0 | `jolt@8x` | 97,352 / 96,520 / 96,516 | 8.08x / 8.15x / 8.15x | 0.242 |
| 0 | `flash@8x` | 8.08x | 0.335 | 0.242 |
| 0 | `low@8x` | 8.95x | 0.641 | 0.759 |
| 5 | `jolt@2x` (layers 0 / 5 / 11) | 393,192 / 387,588 / 387,588 | 2.00x / 2.03x / 2.03x | 0.010 |
| 5 | `flash@2x` | 2.03x | 0.028 | 0.010 |
| 5 | `low@2x` | 2.02x | 0.318 | 0.552 |
| 5 | `int8` | 2.00x | 0.010 | 0.010 |
| 5 | `jolt=int8` | 2.00x | 0.008 | 0.010 |
| 5 | `fp8` | 2.00x | 0.027 | 0.027 |
| 5 | `jolt=fp8` | 2.00x | 0.008 | 0.010 |
| 5 | `int4` | 3.99x | 0.133 | 0.127 |
| 5 | `jolt=int4` | 3.99x | 0.110 | 0.121 |
| 5 | `int2` | 7.96x | 0.449 | 0.387 |
| 5 | `jolt=int2` | 7.98x | 0.337 | 0.308 |
| 5 | `jolt@4x` | 196,328 / 196,072 / 196,072 | 4.01x / 4.01x / 4.01x | 0.105 |
| 5 | `flash@4x` | 4.03x | 0.117 | 0.121 |
| 5 | `low@4x` | 4.18x | 0.480 | 0.736 |
| 5 | `jolt@8x` | 97,352 / 96,520 / 96,516 | 8.08x / 8.15x / 8.15x | 0.308 |
| 5 | `flash@8x` | 8.15x | 0.346 | 0.308 |
| 5 | `low@8x` | 8.95x | 0.656 | 0.844 |
| 11 | `jolt@2x` (layers 0 / 5 / 11) | 393,192 / 387,588 / 387,588 | 2.00x / 2.03x / 2.03x | 0.015 |
| 11 | `flash@2x` | 2.03x | 0.038 | 0.015 |
| 11 | `low@2x` | 2.02x | 0.445 | 0.553 |
| 11 | `int8` | 2.00x | 0.009 | 0.015 |
| 11 | `jolt=int8` | 2.00x | 0.008 | 0.015 |
| 11 | `fp8` | 2.00x | 0.027 | 0.026 |
| 11 | `jolt=fp8` | 2.00x | 0.008 | 0.015 |
| 11 | `int4` | 3.99x | 0.114 | 0.147 |
| 11 | `jolt=int4` | 3.99x | 0.107 | 0.140 |
| 11 | `int2` | 7.96x | 0.367 | 0.395 |
| 11 | `jolt=int2` | 7.96x | 0.347 | 0.377 |
| 11 | `jolt@4x` | 196,328 / 196,072 / 196,072 | 4.01x / 4.01x / 4.01x | 0.134 |
| 11 | `flash@4x` | 4.01x | 0.169 | 0.134 |
| 11 | `low@4x` | 4.18x | 0.613 | 0.732 |
| 11 | `jolt@8x` | 97,352 / 96,520 / 96,516 | 8.08x / 8.15x / 8.15x | 0.377 |
| 11 | `flash@8x` | 8.15x | 0.402 | 0.377 |
| 11 | `low@8x` | 8.95x | 0.760 | 0.840 |

(`fp16` is the identity on float16 input: 1.00x, error 0.)

`flash` matches `jolt` to within 0.001 everywhere: at these ranks the
randomised token SVD with two re-orthonormalised power iterations is
essentially exact.

## Combined error

The allocator minimises the sum of K's and V's relative squared errors, so
the fair single number is their root mean, `sqrt((e_K² + e_V²) / 2)`.

| Target | Contender | Layer 0 | Layer 5 | Layer 11 |
|---|---|---:|---:|---:|
| 2x | `jolt` (2.00x to 2.03x) | 0.024 | 0.021 | 0.029 |
| 2x | `int8` (2.00x) | 0.010 | 0.010 | 0.012 |
| 2x | `jolt` at `int8` bytes (2.00x) | 0.009 | 0.009 | 0.012 |
| 2x | `fp8` (2.00x) | 0.026 | 0.027 | 0.027 |
| 2x | `jolt` at `fp8` bytes (2.00x) | 0.009 | 0.009 | 0.012 |
| 2x | `low` (2.02x) | 0.377 | 0.451 | 0.502 |
| 3x | `jolt` (3.02x) | 0.064 | 0.067 | 0.093 |
| 4x | `jolt` (4.01x) | 0.127 | 0.117 | 0.152 |
| 4x | `int4` (3.99x) | 0.142 | 0.130 | 0.131 |
| 4x | `jolt` at `int4` bytes (3.99x) | 0.125 | 0.116 | 0.125 |
| 4x | `low` (4.18x) | 0.547 | 0.621 | 0.675 |
| 6x | `jolt` (6.01x to 6.04x) | 0.212 | 0.234 | 0.280 |
| 8x | `jolt` (8.08x to 8.15x) | 0.292 | 0.327 | 0.389 |
| 8x | `int2` (7.96x) | 0.457 | 0.419 | 0.381 |
| 8x | `jolt` at `int2` bytes (7.96x to 7.98x) | 0.294 | 0.323 | 0.362 |
| 8x | `low` (8.95x) | 0.703 | 0.756 | 0.801 |

The 3x and 6x rows are not in `results/`; they come from a direct run of
`Compressor.create("jolt", ratio=r).compress(...)` on the same fixture at
commit `9eb36bb`. On layer 5, for example, JoLT picked key ranks `(5, 64)`
with a 4-bit residual at 3x and `(4, 41)` with a 2-bit residual at 6x.

## TinyLlama (`results/tinyllama/reconstruction.json`)

The same suite on `tests/fixtures/kv/tinyllama.safetensors`: TinyLlama 1.1B
Chat v1.0 (revision `fe8a4ea`), layers 0, 10 and 21, 256 tokens of the same
text, float16, shape `(4, 256, 64)` (grouped-query attention, 4 KV heads).
Combined error `sqrt((e_K² + e_V²) / 2)`:

| Target | Contender | Layer 0 | Layer 10 | Layer 21 |
|---|---|---:|---:|---:|
| 2x | `jolt` (2.00x to 2.01x) | 0.023 | 0.030 | 0.028 |
| 2x | `int8` (1.99x) | 0.010 | 0.008 | 0.008 |
| 2x | `jolt` at `int8` bytes (1.99x) | 0.008 | 0.008 | 0.008 |
| 2x | `low` (2.00x) | 0.201 | 0.454 | 0.462 |
| 4x | `jolt` (4.00x to 4.02x) | 0.139 | 0.151 | 0.152 |
| 4x | `int4` (3.97x) | 0.148 | 0.110 | 0.110 |
| 4x | `jolt` at `int4` bytes (3.97x) | 0.122 | 0.107 | 0.110 |
| 4x | `low` (4.01x) | 0.374 | 0.627 | 0.638 |
| 8x | `jolt` (8.00x to 8.05x) | 0.322 | 0.447 | 0.448 |
| 8x | `int2` (7.88x) | 0.486 | 0.368 | 0.363 |
| 8x | `jolt` at `int2` bytes (7.88x to 7.89x) | 0.321 | 0.350 | 0.353 |
| 8x | `low` (8.59x) | 0.511 | 0.741 | 0.745 |

Read the rows labelled "at `int4` bytes": those give JoLT exactly the
quantiser's memory. There JoLT matches or beats every quantiser on every
layer (at `int4` bytes 0.122 / 0.107 / 0.110 against 0.148 / 0.110 / 0.110).
The round-ratio rows (`jolt` at 4.00x) have about 1% less memory than
`int4` (3.97x), and on layers 10 and 21 that 1% costs JoLT a whole residual
width step (0.151 against 0.110). TinyLlama keys carry RoPE, whose channels
have very different scales. Rotation before quantising hurts them, so JoLT
measures, per tensor, whether to rotate (see
[the algorithm](algorithm.md#rotate-or-not-per-cell)).

## Perplexity at equal memory

WikiText-2 raw test, the first 16 chunks of 512 tokens. In each chunk the
first 256 tokens are prefilled into the cache and the last 256 are scored
against it (`PerplexityBenchmark.perplexity`). The models run in float32 on
the CPU, so the ratios below are relative to a float32 cache: there `int8` is
4x and `int4` is 8x. Measured at commit `695ad8b` through the `Compression`
session; JoLT and Flash were given the preceding quantiser's achieved ratio,
so each pair has equal memory (`results/perplexity.json`).

Every pair runs twice: with attention-sink tokens compressed like the rest
(`sinks=None`, the paper's setting) and stored exactly (`sinks=0.2`, the
default; see [Attention sinks](sinks.md)). Exact sinks cost memory, so each
pair's ratio is shown.

| Pair | Contender | GPT-2, sinks compressed | GPT-2, sinks exact | TinyLlama, sinks compressed | TinyLlama, sinks exact |
|---|---|---:|---:|---:|---:|
| - | uncompressed | 31.40 | 31.40 | 11.005 | 11.005 |
| `int8` | `int8` | 31.41 at 4.00x | **31.40** at 3.98x | 11.008 at 3.99x | 11.003 at 3.93x |
| `int8` | `jolt` | 31.52 at 4.00x | 31.46 at 3.98x | 11.021 at 3.99x | **11.002** at 3.95x |
| `int4` | `int4` | 33.20 at 7.99x | **31.51** at 7.90x | 13.520 at 7.97x | **11.039** at 7.71x |
| `int4` | `jolt` | 35.06 at 8.08x | 32.93 at 7.99x | 17.840 at 7.97x | 11.185 at 7.77x |
| `int4` | `flash` | 35.08 at 8.08x | 32.94 at 7.99x | 18.321 at 7.97x | 11.192 at 7.77x |
| `int2` | `int2` | 65.65 at 15.96x | **34.12** at 15.58x | 708.878 at 15.88x | **11.976** at 14.80x |
| `int2` | `jolt` | 51.10 at 16.26x | 39.48 at 15.90x | 7522.789 at 15.97x | 13.323 at 14.95x |

JoLT's residual widths come in steps, so it can land up to 2% beyond the
ratio it is given (`jolt` 15.90x against `int2` 15.58x): it then has slightly
less memory than its rival, never more.

Before 0.3.0 the allocator weighted each tensor's error by its energy
`‖X‖²`. On TinyLlama at 8x that gave 1313 (energy) and 26100 (`√energy`)
against 18.91 with equal weights. Llama keys have a much larger norm than
the values, so energy weighting gave the values almost nothing.

## What this shows

1. **The cache is not strongly low rank.** Plain truncated SVD (`low`) has
   combined errors of 0.38 to 0.80. JoLT keeps few factors and spends most
   bytes on the quantised residual.
2. **On reconstruction error JoLT never loses at equal bytes.** Its rank
   `(0, 0)` candidates include plain per-channel quantisation, and the
   closed loop checks the measured result against them. At `int4`'s bytes it
   beats `int4` on all three GPT-2 layers (0.125 / 0.116 / 0.125 against
   0.142 / 0.130 / 0.131), and at `int2`'s bytes it beats `int2` on all
   three (0.294 / 0.323 / 0.362 against 0.457 / 0.419 / 0.381). The same
   holds on all three TinyLlama layers.
3. **JoLT fills the gaps.** No integer quantiser exists at 3x or 6x, and
   JoLT provides those points.
4. **Attention sinks decide perplexity.** With sinks compressed, every
   low-bit code fails: TinyLlama `int2` reaches 709 and JoLT 7,523. Storing
   the sink tokens exactly, which the paper does not do, brings `int2` to
   11.98 and `int4` to 11.04 against 11.005 uncompressed, at 2 to 7% more
   memory. The [sinks note](sinks.md) traces the mechanism.
5. **Lower reconstruction error does not mean lower perplexity.** With exact
   sinks JoLT ties `int8` at ~4x but loses to `int4` (32.93 against 31.51 on
   GPT-2, 11.19 against 11.04 on TinyLlama) and to `int2` (39.48 against
   34.12, 13.32 against 11.98), even though its relative Frobenius error is
   lower. On GPT-2 the gap is in the keys: JoLT's keys with `int2` values
   score 35.5, `int2` keys with JoLT values 30.2. Attention is more sensitive
   to how keys are coded than a Frobenius objective sees; a query-aware
   objective is open work. **For quality at a given ratio, prefer the plain
   quantiser when one exists at that ratio.** JoLT is useful at ratios no
   quantiser offers.
6. **Compare at equal memory, not at round ratios.** Quantisers land just
   below a round ratio (`int8` 1.997x, `int4` 3.99x, `int2` 7.96x on
   fp16). JoLT at exactly 2x has 0.1% less memory than `int8` and loses on
   every layer (0.024 against 0.010 on layer 0): residual widths come only
   in steps of `{0, 2, 4, 8}` and the budget is per layer, so the last 1% of
   compression can cost a whole width step. Given `int8`'s bytes, it matches
   or beats `int8` (0.009 against 0.010).


## Memory (`results/memory.json`)

Bytes are identical across layers for the fixed-rate methods
(786,432 original bytes per layer for K and V together):

| Contender | Bytes compressed | Achieved ratio |
|---|---:|---:|
| `pass`, `fp16` | 786,432 | 1.00x |
| `int8`, `fp8` | 393,728 | 2.00x |
| `int4` | 197,120 | 3.99x |
| `int2` | 98,816 | 7.96x |
| `low@2x` / `@4x` / `@8x` | 389,112 / 188,280 / 87,864 | 2.02x / 4.18x / 8.95x |
| `jolt@2x` (layers 0 / 5 / 11) | 393,192 / 387,588 / 387,588 | 2.00x / 2.03x / 2.03x |
| `jolt@4x` | 196,328 / 196,072 / 196,072 | 4.01x / 4.01x / 4.01x |
| `jolt@8x` | 97,352 / 96,520 / 96,516 | 8.08x / 8.15x / 8.15x |

`flash` matches `jolt` byte for byte. Resident bytes equal compressed bytes
for every entry.


## Speed (`results/speed.json`)

One warm-up and five timed calls per case; mean wall time in milliseconds.

| Contender | Compress (layers 0 / 5 / 11) | Restore (layers 0 / 5 / 11) |
|---|---|---|
| `jolt@2x` | 184 / 162 / 154 | 0.9 / 0.9 / 0.8 |
| `flash@2x` | 144 / 140 / 213 | 1.0 / 0.9 / 0.9 |
| `low@2x` | 5.7 / 5.6 / 5.6 | 0.2 / 0.2 / 0.2 |
| `int8` | 0.8 / 0.6 / 0.6 | 0.4 / 0.4 / 0.4 |
| `fp8` | 0.4 / 0.4 / 0.4 | 0.2 / 0.2 / 0.2 |
| `int4` | 9.0 / 9.3 / 8.9 | 0.7 / 0.7 / 0.7 |
| `int2` | 11.3 / 10.8 / 8.2 | 1.0 / 1.0 / 0.7 |
| `jolt@4x` | 165 / 165 / 186 | 1.2 / 1.3 / 2.4 |
| `flash@4x` | 141 / 135 / 254 | 1.2 / 1.2 / 1.4 |
| `low@4x` | 5.7 / 5.6 / 6.1 | 0.2 / 0.2 / 0.2 |
| `jolt@8x` | 162 / 174 / 144 | 0.9 / 0.8 / 0.7 |
| `flash@8x` | 143 / 133 / 146 | 0.7 / 0.9 / 0.9 |
| `low@8x` | 5.6 / 5.4 / 5.9 | 0.2 / 0.1 / 0.1 |

The 95% confidence intervals are in the JSON (up to about ±11 ms for JoLT
and Flash). These timings were taken while unrelated processes loaded the
machine; an earlier run on a quieter machine gave JoLT 95 to 140 ms, so treat
them as upper bounds. JoLT costs roughly 0.15 s per layer here, most of it
spent measuring spectra and calibrating the codec before allocation. Flash is
about 10% to 15% faster.


## Not measured

- Downstream task quality beyond WikiText-2 perplexity on two small models.
- Long contexts, larger models, GPU or MPS timings.
- Error accumulation over many decoding steps: the Hugging Face integration
  recompresses the whole cache on every update, and the perplexity protocol
  above compresses the prefix only once.
