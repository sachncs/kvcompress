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
- **Code**: commit `fb649d6` for all three JSON files in `results/` (see the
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
| 0 | `jolt@2x` | 2.01x | 0.005 | 0.053 |
| 0 | `flash@2x` | 2.01x | 0.005 | 0.053 |
| 0 | `low@2x` | 2.02x | 0.302 | 0.439 |
| 0 | `int8` | 2.00x | 0.009 | 0.011 |
| 0 | `fp8` | 2.00x | 0.027 | 0.026 |
| 0 | `int4` | 3.99x | 0.126 | 0.156 |
| 0 | `int2` | 7.96x | 0.417 | 0.494 |
| 0 | `jolt@4x` | 4.02x | 0.058 | 0.236 |
| 0 | `flash@4x` | 4.02x | 0.058 | 0.236 |
| 0 | `low@4x` | 4.18x | 0.455 | 0.627 |
| 0 | `jolt@8x` | 8.08x | 0.161 | 0.585 |
| 0 | `flash@8x` | 8.08x | 0.161 | 0.585 |
| 0 | `low@8x` | 8.95x | 0.641 | 0.759 |
| 5 | `jolt@2x` | 2.00x | 0.005 | 0.060 |
| 5 | `flash@2x` | 2.00x | 0.005 | 0.060 |
| 5 | `low@2x` | 2.02x | 0.318 | 0.552 |
| 5 | `int8` | 2.00x | 0.010 | 0.010 |
| 5 | `fp8` | 2.00x | 0.027 | 0.027 |
| 5 | `int4` | 3.99x | 0.133 | 0.127 |
| 5 | `int2` | 7.96x | 0.449 | 0.387 |
| 5 | `jolt@4x` | 4.02x | 0.055 | 0.258 |
| 5 | `flash@4x` | 4.02x | 0.055 | 0.258 |
| 5 | `low@4x` | 4.18x | 0.480 | 0.736 |
| 5 | `jolt@8x` | 8.15x | 0.162 | 0.679 |
| 5 | `flash@8x` | 8.15x | 0.162 | 0.680 |
| 5 | `low@8x` | 8.95x | 0.656 | 0.844 |
| 11 | `jolt@2x` | 2.03x | 0.038 | 0.015 |
| 11 | `flash@2x` | 2.03x | 0.038 | 0.015 |
| 11 | `low@2x` | 2.02x | 0.445 | 0.553 |
| 11 | `int8` | 2.00x | 0.009 | 0.015 |
| 11 | `fp8` | 2.00x | 0.027 | 0.026 |
| 11 | `int4` | 3.99x | 0.114 | 0.147 |
| 11 | `int2` | 7.96x | 0.367 | 0.395 |
| 11 | `jolt@4x` | 4.03x | 0.153 | 0.140 |
| 11 | `flash@4x` | 4.03x | 0.153 | 0.140 |
| 11 | `low@4x` | 4.18x | 0.613 | 0.732 |
| 11 | `jolt@8x` | 8.15x | 0.402 | 0.377 |
| 11 | `flash@8x` | 8.15x | 0.402 | 0.377 |
| 11 | `low@8x` | 8.95x | 0.760 | 0.840 |

(`fp16` is the identity on float16 input: 1.00x, error 0.)

`flash` matches `jolt` to within 0.001 everywhere: at these ranks the
randomised token SVD with two re-orthonormalised power iterations is
essentially exact.

## Combined error

The allocator minimises the energy-weighted total error of K and V, so the
fair single number is the combined relative error
`sqrt((e_K²·‖K‖² + e_V²·‖V‖²) / (‖K‖² + ‖V‖²))`, computed from the table above
and the fixture's energies. Keys hold 97.5%, 89.1% and 52.3% of the energy in
layers 0, 5 and 11.

| Target | Contender | Layer 0 | Layer 5 | Layer 11 |
|---|---|---:|---:|---:|
| 2x | `jolt` | 0.010 | 0.020 | 0.029 |
| 2x | `int8` (2.00x) | 0.009 | 0.010 | 0.012 |
| 2x | `fp8` (2.00x) | 0.027 | 0.027 | 0.027 |
| 2x | `low` | 0.306 | 0.351 | 0.499 |
| 3x | `jolt` (3.02x) | 0.046 | 0.050 | 0.092 |
| 4x | `jolt` | 0.068 | 0.100 | 0.147 |
| 4x | `int4` (3.99x) | 0.127 | 0.133 | 0.131 |
| 4x | `low` | 0.460 | 0.514 | 0.672 |
| 6x | `jolt` (6.02x to 6.07x) | 0.109 | 0.177 | 0.277 |
| 8x | `jolt` | 0.184 | 0.272 | 0.390 |
| 8x | `int2` (7.96x) | 0.419 | 0.443 | 0.381 |
| 8x | `low` | 0.644 | 0.679 | 0.799 |

The 3x and 6x rows are not in `results/`; they come from a direct run of
`Compressor.create("jolt", ratio=r).compress(...)` on the same fixture at
commit `fb649d6`. At those ratios JoLT picked, for example on layer 5, key
ranks `(17, 64)` with a 4-bit residual at 3x and `(11, 64)` with a 2-bit
residual at 6x.

## What this shows

1. **The cache is not strongly low rank.** Plain truncated SVD (`low`) has
   combined errors of 0.31 to 0.80. JoLT keeps few factors and spends most
   bytes on the quantised residual.
2. **JoLT never loses at equal bytes.** The closed loop guarantees it is at
   least as good as the best rotated-quantisation allocation at its budget.
3. **JoLT fills the gaps.** At 3x and 6x no integer quantiser exists. At 3x
   JoLT's errors lie between `int8`'s and `int4`'s; at 6x they are below
   `int2`'s on every layer and, on layer 0, even below `int4`'s.
4. **It can lose to a quantiser just below the target.** `int8` (1.997x)
   beats JoLT at 2x on every layer, and `int4` (3.99x) beats JoLT at 4.03x on
   layer 11 (0.131 against 0.147); `int2` (7.96x) edges JoLT at 8.15x on
   layer 11 (0.381 against 0.390). Residual widths come only in steps of
   `{0, 2, 4, 8}` and the budget is per layer, so the last 1% of compression
   can cost a whole width step on part of the tensor.
5. **Where K dominates the energy, JoLT shines.** On layers 0 and 5 at 4x
   and 8x JoLT's combined error is 25% to 56% lower than the quantisers', by
   spending bytes on keys and accepting larger value error (for example layer 0 at 4x: K 0.058 /
   V 0.236 against `int4`'s 0.126 / 0.156).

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
| `jolt@2x` (layers 0 / 5 / 11) | 391,688 / 393,128 / 387,588 | 2.01x / 2.00x / 2.03x |
| `jolt@4x` | 195,624 / 195,784 / 195,076 | 4.02x / 4.02x / 4.03x |
| `jolt@8x` | 97,352 / 96,520 / 96,516 | 8.08x / 8.15x / 8.15x |

`flash` matches `jolt` byte for byte. Resident bytes equal compressed bytes
for every entry.

## Speed (`results/speed.json`)

One warm-up and five timed calls per case; mean wall time in milliseconds.

| Contender | Compress (layers 0 / 5 / 11) | Restore (layers 0 / 5 / 11) |
|---|---|---|
| `jolt@2x` | 267 / 218 / 261 | 2.7 / 2.1 / 2.1 |
| `jolt@4x` | 219 / 231 / 258 | 2.0 / 3.9 / 3.0 |
| `jolt@8x` | 188 / 251 / 201 | 1.6 / 2.0 / 1.5 |
| `flash@4x` | 182 / 314 / 186 | 2.1 / 3.1 / 2.5 |
| `low@4x` | 7.0 / 9.9 / 8.3 | 0.4 / 0.6 / 0.4 |
| `int4` | 17.5 / 27.9 / 23.3 | 1.2 / 1.6 / 1.6 |
| `int8` | 1.0 / 1.2 / 1.4 | 0.7 / 0.7 / 0.9 |

The 95% confidence intervals are in the JSON (up to about ±60 ms for JoLT
and Flash). JoLT costs roughly 0.2 to 0.3 s per layer here, most of it
measuring spectra and calibrating the codec before allocation. At this context
length Flash is not consistently faster than JoLT.

## Not measured

- Perplexity or downstream task quality (`kvfold perplexity` exists; no
  results are committed).
- Long contexts, other models, GPU or MPS timings.
- Error accumulation over many decoding steps with the Hugging Face
  integration.
