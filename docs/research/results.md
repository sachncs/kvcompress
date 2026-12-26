# Measured results

Everything here was measured by this repository's code on a CPU. Nothing is
copied from the paper.

## Setup

- **Data**: `tests/fixtures/kv/gpt2.safetensors`, K/V captured from GPT-2
  small (Hugging Face `gpt2`, revision `607a30d`) on the first 256 tokens of
  *A Tale of Two Cities*, layers 0, 5 and 11, each `(12, 256, 64)` in
  float16, seed 0. The prompt and versions are in
  `tests/fixtures/kv/gpt2.json`; `scripts/capture_kv_fixtures.py`
  regenerates it.
- **Hardware**: macOS on Apple Silicon (`macOS-26.7.6-arm64`), CPU only,
  6 threads, torch 2.11.0, Python 3.12.14.
- **Code**: commit `1c0a390` for all three JSON files in `results/` (see the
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
| 0 | `jolt@2x` | 2.00x | 0.033 | 0.008 |
| 0 | `flash@2x` | 2.00x | 0.033 | 0.008 |
| 0 | `low@2x` | 2.02x | 0.302 | 0.439 |
| 0 | `int8` | 2.00x | 0.009 | 0.011 |
| 0 | `fp8` | 2.00x | 0.027 | 0.026 |
| 0 | `int4` | 3.99x | 0.126 | 0.156 |
| 0 | `int2` | 7.96x | 0.417 | 0.494 |
| 0 | `jolt@4x` | 4.01x | 0.159 | 0.084 |
| 0 | `flash@4x` | 4.01x | 0.159 | 0.084 |
| 0 | `low@4x` | 4.18x | 0.455 | 0.627 |
| 0 | `jolt@8x` | 8.08x | 0.334 | 0.242 |
| 0 | `flash@8x` | 8.08x | 0.335 | 0.242 |
| 0 | `low@8x` | 8.95x | 0.641 | 0.759 |
| 5 | `jolt@2x` | 2.03x | 0.028 | 0.010 |
| 5 | `flash@2x` | 2.03x | 0.028 | 0.010 |
| 5 | `low@2x` | 2.02x | 0.318 | 0.552 |
| 5 | `int8` | 2.00x | 0.010 | 0.010 |
| 5 | `fp8` | 2.00x | 0.027 | 0.027 |
| 5 | `int4` | 3.99x | 0.133 | 0.127 |
| 5 | `int2` | 7.96x | 0.449 | 0.387 |
| 5 | `jolt@4x` | 4.01x | 0.128 | 0.105 |
| 5 | `flash@4x` | 4.01x | 0.128 | 0.105 |
| 5 | `low@4x` | 4.18x | 0.480 | 0.736 |
| 5 | `jolt@8x` | 8.15x | 0.345 | 0.308 |
| 5 | `flash@8x` | 8.15x | 0.346 | 0.308 |
| 5 | `low@8x` | 8.95x | 0.656 | 0.844 |
| 11 | `jolt@2x` | 2.03x | 0.038 | 0.015 |
| 11 | `flash@2x` | 2.03x | 0.038 | 0.015 |
| 11 | `low@2x` | 2.02x | 0.445 | 0.553 |
| 11 | `int8` | 2.00x | 0.009 | 0.015 |
| 11 | `fp8` | 2.00x | 0.027 | 0.026 |
| 11 | `int4` | 3.99x | 0.114 | 0.147 |
| 11 | `int2` | 7.96x | 0.367 | 0.395 |
| 11 | `jolt@4x` | 4.01x | 0.169 | 0.134 |
| 11 | `flash@4x` | 4.01x | 0.169 | 0.134 |
| 11 | `low@4x` | 4.18x | 0.613 | 0.732 |
| 11 | `jolt@8x` | 8.15x | 0.402 | 0.377 |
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
| 2x | `fp8` (2.00x) | 0.026 | 0.027 | 0.027 |
| 2x | `low` (2.02x) | 0.377 | 0.451 | 0.502 |
| 3x | `jolt` (3.02x) | 0.064 | 0.067 | 0.093 |
| 4x | `jolt` (4.01x) | 0.127 | 0.117 | 0.152 |
| 4x | `int4` (3.99x) | 0.142 | 0.130 | 0.131 |
| 4x | `low` (4.18x) | 0.547 | 0.621 | 0.675 |
| 6x | `jolt` (6.01x to 6.04x) | 0.212 | 0.234 | 0.280 |
| 8x | `jolt` (8.08x to 8.15x) | 0.292 | 0.327 | 0.389 |
| 8x | `int2` (7.96x) | 0.457 | 0.419 | 0.381 |
| 8x | `low` (8.95x) | 0.703 | 0.756 | 0.801 |

The 3x and 6x rows are not in `results/`; they come from a direct run of
`Compressor.create("jolt", ratio=r).compress(...)` on the same fixture at
commit `1c0a390`. On layer 5, for example, JoLT picked key ranks `(5, 64)`
with a 4-bit residual at 3x and `(4, 41)` with a 2-bit residual at 6x.

## Perplexity

WikiText-2 raw test, the first 4 chunks of 512 tokens. In each chunk the
first 256 tokens are prefilled into the cache and the last 256 are scored
against it (`PerplexityBenchmark.perplexity`). The models run in float32 on
the CPU, so the ratios below are relative to a float32 cache: there `int8` is
4x and `int4` is 8x. Measured at commit `1c0a390`, with JoLT and Flash
targeted at the quantisers' ratios.

| Ratio | Contender | GPT-2 small | TinyLlama 1.1B Chat v1.0 |
|---|---|---:|---:|
| 1x | uncompressed | 26.21 | 9.96 |
| 4x | `int8` | 26.22 | 9.97 |
| 4x | `jolt` | 26.31 | 9.96 |
| 8x | `int4` | **27.69** | **13.08** |
| 8x | `jolt` | 31.61 | 18.91 |
| 8x | `flash` | 32.05 | 18.95 |
| 16x | `int2` | 61.24 | 712.96 |
| 16x | `jolt` | **48.10** | 32256 |

Before 0.3.0 the allocator weighted each tensor's error by its energy
`‖X‖²`. On TinyLlama at 8x that gave 1313 (energy) and 26100 (`√energy`)
against 18.91 with equal weights. Llama keys have a much larger norm than
the values, so energy weighting gave the values almost nothing.


## What this shows

1. **The cache is not strongly low rank.** Plain truncated SVD (`low`) has
   combined errors of 0.38 to 0.80. JoLT keeps few factors and spends most
   bytes on the quantised residual.
2. **On reconstruction error JoLT never loses at equal bytes.** The closed
   loop guarantees it is at least as good as the best rotated-quantisation
   allocation at its budget. At 4x it beats `int4` on layers 0 and 5 and
   loses on layer 11 (0.152 against 0.131). At 8x it beats `int2` on layers
   0 and 5 and loses narrowly on layer 11 (0.389 against 0.381).
3. **JoLT fills the gaps.** No integer quantiser exists at 3x or 6x, and
   JoLT provides those points.
4. **Lower reconstruction error does not mean lower perplexity.** At 8x,
   `int4` beats JoLT on perplexity on both models (27.7 against 31.6, and
   13.1 against 18.9), even though JoLT's relative Frobenius error is
   comparable or lower. On float32 GPT-2 K/V at 8x, JoLT gives the keys a
   2-bit residual over token rank 12 to 14, and the values a 4-bit residual
   over a smaller rank (for example `(12, 64, 2)` and `(6, 46, 4)` on
   layer 0). Attention seems more sensitive to coarse key error than the
   Frobenius objective assumes, whereas `int4` keeps 4 bits on every key. At 4x JoLT and `int8` tie. At 16x JoLT
   beats `int2` on GPT-2, but both destroy TinyLlama. **For quality at a
   given ratio, prefer the plain quantiser when one exists at that ratio.**
   JoLT is useful at ratios no quantiser offers. Making the allocator's
   objective track attention quality is open work.
5. **It can lose to a quantiser just below the target.** `int8` (1.997x)
   beats JoLT at 2x on every layer. Residual widths come only in steps of
   `{0, 2, 4, 8}` and the budget is per layer, so the last 1% of compression
   can cost a whole width step on part of the tensor.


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
| `jolt@2x` | 112 / 102 / 102 | 0.9 / 0.8 / 0.8 |
| `flash@2x` | 98.9 / 93.0 / 108 | 0.9 / 0.8 / 0.9 |
| `low@2x` | 6.6 / 5.3 / 5.7 | 0.5 / 0.2 / 0.3 |
| `int8` | 1.0 / 0.5 / 0.6 | 0.6 / 0.4 / 0.4 |
| `fp8` | 0.6 / 0.4 / 0.3 | 0.3 / 0.2 / 0.2 |
| `int4` | 15.7 / 9.3 / 9.4 | 0.8 / 0.6 / 0.7 |
| `int2` | 8.8 / 9.5 / 7.1 | 0.9 / 0.9 / 1.5 |
| `jolt@4x` | 134 / 120 / 141 | 2.0 / 1.1 / 0.9 |
| `flash@4x` | 104 / 107 / 91.1 | 1.3 / 1.0 / 0.9 |
| `low@4x` | 5.3 / 5.6 / 5.4 | 0.2 / 0.2 / 0.2 |
| `jolt@8x` | 112 / 118 / 94.6 | 0.7 / 0.8 / 0.8 |
| `flash@8x` | 89.7 / 90.4 / 77.4 | 0.7 / 0.7 / 0.8 |
| `low@8x` | 5.1 / 5.1 / 5.4 | 0.1 / 0.1 / 0.1 |

The 95% confidence intervals are in the JSON (up to about ±21 ms for JoLT
and Flash). JoLT costs roughly 0.1 s per layer here, most of it spent
measuring spectra and calibrating the codec before allocation. Flash is 10%
to 25% faster.


## Not measured

- Downstream task quality beyond WikiText-2 perplexity on two small models.
- Long contexts, larger models, GPU or MPS timings.
- Error accumulation over many decoding steps: the Hugging Face integration
  recompresses the whole cache on every update, and the perplexity protocol
  above compresses the prefix only once.
