# Benchmark results

Generated from the JSON files in this directory; every number below is copied
from them. Do not edit numbers by hand: rerun the benchmarks and regenerate.

## What was measured

- **Data**: `tests/fixtures/kv/gpt2.safetensors`, K/V captured from Hugging Face `gpt2` (revision `607a30d`) on the first 256 tokens of Charles Dickens, A Tale of Two Cities (1859), Book 1, Ch. 1; layers 0, 5, 11; shape `(12, 256, 64)` (heads, tokens, head dim); dtype `float16`; seed 0; captured with torch 2.11.0 and transformers 4.57.6 (full provenance in `tests/fixtures/kv/gpt2.json`).
- **Ratios** are `bytes_original / bytes_compressed`, **relative to the float16 input**. `int8` is therefore 2x and `int4` about 4x.
- **Errors** are relative Frobenius errors `||X - X_hat|| / ||X||`, for keys and values separately.
- **Hardware**: CPU only, macOS on Apple Silicon. No GPU numbers exist.

| File | Commit | Created (UTC) | torch | Python | Platform | Device | Threads | Seed |
|---|---|---|---|---|---|---|---:|---:|
| `memory.json` | `9eb36bb` | 2026-12-26T18:30:22+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |
| `speed.json` | `9eb36bb` | 2026-12-26T18:30:26+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |
| `reconstruction.json` | `9eb36bb` | 2026-12-26T18:30:47+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |

Regenerate all three with:

```bash
kvfold benchmark --kv tests/fixtures/kv/gpt2.safetensors \
    --method jolt --method flash --method low --method int8 --method fp8 \
    --method int4 --method int2 --method fp16 \
    --ratio 2 --ratio 4 --ratio 8 --output-dir results
```

`perplexity.json` is WikiText-2 perplexity on GPT-2 small and TinyLlama 1.1B,
with JoLT (and Flash) run at each integer quantiser's exact memory;
regenerate it with
`HF_HUB_OFFLINE=1 uv run --frozen --extra paper python scripts/measure_perplexity.py`.

`tinyllama/reconstruction.json` is the reconstruction suite on the TinyLlama
fixture (`tests/fixtures/kv/tinyllama.safetensors`), regenerated with
`--kv tests/fixtures/kv/tinyllama.safetensors --suite reconstruction
--output-dir results/tinyllama`; its tables are in
`docs/research/results.md`.

## Reconstruction (`reconstruction.json`)

| Sample | Contender | Achieved ratio | K error | V error | K bytes | V bytes |
|---|---|---:|---:|---:|---:|---:|
| gpt2/layer0 | `jolt@2x` | 2.00x | 0.033 | 0.008 | 190,724 | 202,468 |
| gpt2/layer0 | `flash@2x` | 2.00x | 0.033 | 0.008 | 190,724 | 202,468 |
| gpt2/layer0 | `low@2x` | 2.02x | 0.302 | 0.439 | 194,556 | 194,556 |
| gpt2/layer0 | `int8` | 2.00x | 0.009 | 0.011 | 196,864 | 196,864 |
| gpt2/layer0 | `jolt=int8` | 2.00x | 0.009 | 0.009 | 196,864 | 196,864 |
| gpt2/layer0 | `fp8` | 2.00x | 0.027 | 0.026 | 196,864 | 196,864 |
| gpt2/layer0 | `jolt=fp8` | 2.00x | 0.009 | 0.009 | 196,864 | 196,864 |
| gpt2/layer0 | `int4` | 3.99x | 0.126 | 0.156 | 98,560 | 98,560 |
| gpt2/layer0 | `jolt=int4` | 3.99x | 0.155 | 0.084 | 84,228 | 112,788 |
| gpt2/layer0 | `int2` | 7.96x | 0.417 | 0.494 | 49,408 | 49,408 |
| gpt2/layer0 | `jolt=int2` | 7.98x | 0.334 | 0.247 | 30,724 | 67,844 |
| gpt2/layer0 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer0 | `jolt@4x` | 4.01x | 0.159 | 0.084 | 82,180 | 114,148 |
| gpt2/layer0 | `flash@4x` | 4.01x | 0.159 | 0.084 | 82,180 | 114,148 |
| gpt2/layer0 | `low@4x` | 4.18x | 0.455 | 0.627 | 94,140 | 94,140 |
| gpt2/layer0 | `jolt@8x` | 8.08x | 0.334 | 0.242 | 30,724 | 66,628 |
| gpt2/layer0 | `flash@8x` | 8.08x | 0.335 | 0.242 | 30,724 | 66,628 |
| gpt2/layer0 | `low@8x` | 8.95x | 0.641 | 0.759 | 43,932 | 43,932 |
| gpt2/layer5 | `jolt@2x` | 2.03x | 0.028 | 0.010 | 190,724 | 196,864 |
| gpt2/layer5 | `flash@2x` | 2.03x | 0.028 | 0.010 | 190,724 | 196,864 |
| gpt2/layer5 | `low@2x` | 2.02x | 0.318 | 0.552 | 194,556 | 194,556 |
| gpt2/layer5 | `int8` | 2.00x | 0.010 | 0.010 | 196,864 | 196,864 |
| gpt2/layer5 | `jolt=int8` | 2.00x | 0.008 | 0.010 | 196,864 | 196,864 |
| gpt2/layer5 | `fp8` | 2.00x | 0.027 | 0.027 | 196,864 | 196,864 |
| gpt2/layer5 | `jolt=fp8` | 2.00x | 0.008 | 0.010 | 196,864 | 196,864 |
| gpt2/layer5 | `int4` | 3.99x | 0.133 | 0.127 | 98,560 | 98,560 |
| gpt2/layer5 | `jolt=int4` | 3.99x | 0.110 | 0.121 | 98,560 | 98,560 |
| gpt2/layer5 | `int2` | 7.96x | 0.449 | 0.387 | 49,408 | 49,408 |
| gpt2/layer5 | `jolt=int2` | 7.98x | 0.337 | 0.308 | 34,820 | 63,748 |
| gpt2/layer5 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer5 | `jolt@4x` | 4.01x | 0.128 | 0.105 | 86,276 | 109,796 |
| gpt2/layer5 | `flash@4x` | 4.03x | 0.117 | 0.121 | 96,516 | 98,560 |
| gpt2/layer5 | `low@4x` | 4.18x | 0.480 | 0.736 | 94,140 | 94,140 |
| gpt2/layer5 | `jolt@8x` | 8.15x | 0.345 | 0.308 | 32,772 | 63,748 |
| gpt2/layer5 | `flash@8x` | 8.15x | 0.346 | 0.308 | 32,772 | 63,748 |
| gpt2/layer5 | `low@8x` | 8.95x | 0.656 | 0.844 | 43,932 | 43,932 |
| gpt2/layer11 | `jolt@2x` | 2.03x | 0.038 | 0.015 | 190,724 | 196,864 |
| gpt2/layer11 | `flash@2x` | 2.03x | 0.038 | 0.015 | 190,724 | 196,864 |
| gpt2/layer11 | `low@2x` | 2.02x | 0.445 | 0.553 | 194,556 | 194,556 |
| gpt2/layer11 | `int8` | 2.00x | 0.009 | 0.015 | 196,864 | 196,864 |
| gpt2/layer11 | `jolt=int8` | 2.00x | 0.008 | 0.015 | 196,864 | 196,864 |
| gpt2/layer11 | `fp8` | 2.00x | 0.027 | 0.026 | 196,864 | 196,864 |
| gpt2/layer11 | `jolt=fp8` | 2.00x | 0.008 | 0.015 | 196,864 | 196,864 |
| gpt2/layer11 | `int4` | 3.99x | 0.114 | 0.147 | 98,560 | 98,560 |
| gpt2/layer11 | `jolt=int4` | 3.99x | 0.107 | 0.140 | 98,560 | 98,560 |
| gpt2/layer11 | `int2` | 7.96x | 0.367 | 0.395 | 49,408 | 49,408 |
| gpt2/layer11 | `jolt=int2` | 7.96x | 0.347 | 0.377 | 49,408 | 49,408 |
| gpt2/layer11 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer11 | `jolt@4x` | 4.01x | 0.169 | 0.134 | 86,276 | 109,796 |
| gpt2/layer11 | `flash@4x` | 4.01x | 0.169 | 0.134 | 86,276 | 109,796 |
| gpt2/layer11 | `low@4x` | 4.18x | 0.613 | 0.732 | 94,140 | 94,140 |
| gpt2/layer11 | `jolt@8x` | 8.15x | 0.402 | 0.377 | 47,108 | 49,408 |
| gpt2/layer11 | `flash@8x` | 8.15x | 0.402 | 0.377 | 47,108 | 49,408 |
| gpt2/layer11 | `low@8x` | 8.95x | 0.760 | 0.840 | 43,932 | 43,932 |

## Memory (`memory.json`)

`pass` is always included as the uncompressed baseline. Resident bytes equal
compressed bytes for every row.

| Sample | Contender | Target | Bytes original | Bytes compressed | Achieved ratio |
|---|---|---:|---:|---:|---:|
| gpt2/layer0 | `pass` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer0 | `jolt@2x` | 2x | 786,432 | 393,192 | 2.00x |
| gpt2/layer0 | `flash@2x` | 2x | 786,432 | 393,192 | 2.00x |
| gpt2/layer0 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer0 | `int8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer0 | `fp8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer0 | `int4` | - | 786,432 | 197,120 | 3.99x |
| gpt2/layer0 | `int2` | - | 786,432 | 98,816 | 7.96x |
| gpt2/layer0 | `fp16` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer0 | `jolt@4x` | 4x | 786,432 | 196,328 | 4.01x |
| gpt2/layer0 | `flash@4x` | 4x | 786,432 | 196,328 | 4.01x |
| gpt2/layer0 | `low@4x` | 4x | 786,432 | 188,280 | 4.18x |
| gpt2/layer0 | `jolt@8x` | 8x | 786,432 | 97,352 | 8.08x |
| gpt2/layer0 | `flash@8x` | 8x | 786,432 | 97,352 | 8.08x |
| gpt2/layer0 | `low@8x` | 8x | 786,432 | 87,864 | 8.95x |
| gpt2/layer5 | `pass` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer5 | `jolt@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer5 | `flash@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer5 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer5 | `int8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer5 | `fp8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer5 | `int4` | - | 786,432 | 197,120 | 3.99x |
| gpt2/layer5 | `int2` | - | 786,432 | 98,816 | 7.96x |
| gpt2/layer5 | `fp16` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer5 | `jolt@4x` | 4x | 786,432 | 196,072 | 4.01x |
| gpt2/layer5 | `flash@4x` | 4x | 786,432 | 195,076 | 4.03x |
| gpt2/layer5 | `low@4x` | 4x | 786,432 | 188,280 | 4.18x |
| gpt2/layer5 | `jolt@8x` | 8x | 786,432 | 96,520 | 8.15x |
| gpt2/layer5 | `flash@8x` | 8x | 786,432 | 96,520 | 8.15x |
| gpt2/layer5 | `low@8x` | 8x | 786,432 | 87,864 | 8.95x |
| gpt2/layer11 | `pass` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer11 | `jolt@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer11 | `flash@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer11 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer11 | `int8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer11 | `fp8` | - | 786,432 | 393,728 | 2.00x |
| gpt2/layer11 | `int4` | - | 786,432 | 197,120 | 3.99x |
| gpt2/layer11 | `int2` | - | 786,432 | 98,816 | 7.96x |
| gpt2/layer11 | `fp16` | - | 786,432 | 786,432 | 1.00x |
| gpt2/layer11 | `jolt@4x` | 4x | 786,432 | 196,072 | 4.01x |
| gpt2/layer11 | `flash@4x` | 4x | 786,432 | 196,072 | 4.01x |
| gpt2/layer11 | `low@4x` | 4x | 786,432 | 188,280 | 4.18x |
| gpt2/layer11 | `jolt@8x` | 8x | 786,432 | 96,516 | 8.15x |
| gpt2/layer11 | `flash@8x` | 8x | 786,432 | 96,516 | 8.15x |
| gpt2/layer11 | `low@8x` | 8x | 786,432 | 87,864 | 8.95x |

## Speed (`speed.json`)

1 warm-up call(s) and 5 timed calls per case; times in milliseconds for
compressing (or restoring) one layer's K and V together. The 95% interval is
the half-width reported in the JSON.

| Sample | Contender | Compress mean | Compress 95% CI | Restore mean | Restore 95% CI |
|---|---|---:|---:|---:|---:|
| gpt2/layer0 | `jolt@2x` | 183.55 | 22.08 | 0.90 | 0.01 |
| gpt2/layer0 | `flash@2x` | 144.46 | 4.56 | 0.95 | 0.02 |
| gpt2/layer0 | `low@2x` | 5.71 | 0.17 | 0.25 | 0.01 |
| gpt2/layer0 | `int8` | 0.75 | 0.06 | 0.42 | 0.04 |
| gpt2/layer0 | `fp8` | 0.42 | 0.02 | 0.24 | 0.01 |
| gpt2/layer0 | `int4` | 9.03 | 0.83 | 0.71 | 0.02 |
| gpt2/layer0 | `int2` | 11.34 | 0.49 | 0.95 | 0.02 |
| gpt2/layer0 | `fp16` | 0.01 | 0.00 | 0.00 | 0.00 |
| gpt2/layer0 | `jolt@4x` | 164.78 | 5.34 | 1.23 | 0.03 |
| gpt2/layer0 | `flash@4x` | 141.05 | 3.92 | 1.25 | 0.09 |
| gpt2/layer0 | `low@4x` | 5.74 | 0.20 | 0.23 | 0.00 |
| gpt2/layer0 | `jolt@8x` | 162.45 | 2.70 | 0.86 | 0.03 |
| gpt2/layer0 | `flash@8x` | 142.89 | 7.32 | 0.72 | 0.03 |
| gpt2/layer0 | `low@8x` | 5.60 | 0.18 | 0.16 | 0.01 |
| gpt2/layer5 | `jolt@2x` | 161.71 | 4.49 | 0.93 | 0.11 |
| gpt2/layer5 | `flash@2x` | 139.63 | 9.69 | 0.85 | 0.02 |
| gpt2/layer5 | `low@2x` | 5.60 | 0.07 | 0.24 | 0.02 |
| gpt2/layer5 | `int8` | 0.62 | 0.04 | 0.40 | 0.02 |
| gpt2/layer5 | `fp8` | 0.41 | 0.02 | 0.23 | 0.01 |
| gpt2/layer5 | `int4` | 9.31 | 1.37 | 0.71 | 0.01 |
| gpt2/layer5 | `int2` | 10.75 | 0.75 | 0.99 | 0.04 |
| gpt2/layer5 | `fp16` | 0.01 | 0.00 | 0.00 | 0.00 |
| gpt2/layer5 | `jolt@4x` | 165.49 | 6.11 | 1.28 | 0.03 |
| gpt2/layer5 | `flash@4x` | 134.54 | 1.09 | 1.23 | 0.03 |
| gpt2/layer5 | `low@4x` | 5.65 | 0.08 | 0.23 | 0.01 |
| gpt2/layer5 | `jolt@8x` | 173.76 | 35.28 | 0.83 | 0.02 |
| gpt2/layer5 | `flash@8x` | 133.44 | 5.73 | 0.93 | 0.08 |
| gpt2/layer5 | `low@8x` | 5.36 | 0.03 | 0.14 | 0.01 |
| gpt2/layer11 | `jolt@2x` | 153.98 | 5.29 | 0.79 | 0.03 |
| gpt2/layer11 | `flash@2x` | 212.96 | 8.33 | 0.92 | 0.02 |
| gpt2/layer11 | `low@2x` | 5.59 | 0.06 | 0.23 | 0.01 |
| gpt2/layer11 | `int8` | 0.63 | 0.02 | 0.40 | 0.02 |
| gpt2/layer11 | `fp8` | 0.41 | 0.01 | 0.24 | 0.01 |
| gpt2/layer11 | `int4` | 8.94 | 1.48 | 0.74 | 0.01 |
| gpt2/layer11 | `int2` | 8.19 | 0.49 | 0.69 | 0.02 |
| gpt2/layer11 | `fp16` | 0.01 | 0.00 | 0.00 | 0.00 |
| gpt2/layer11 | `jolt@4x` | 186.26 | 29.51 | 2.37 | 0.17 |
| gpt2/layer11 | `flash@4x` | 254.23 | 62.60 | 1.45 | 0.10 |
| gpt2/layer11 | `low@4x` | 6.06 | 0.19 | 0.25 | 0.01 |
| gpt2/layer11 | `jolt@8x` | 144.11 | 7.91 | 0.69 | 0.07 |
| gpt2/layer11 | `flash@8x` | 146.42 | 9.74 | 0.90 | 0.01 |
| gpt2/layer11 | `low@8x` | 5.94 | 0.06 | 0.15 | 0.01 |

## Reading these numbers

See `docs/research/results.md` for the analysis, including the combined
`sqrt((e_K² + e_V²) / 2)` error JoLT minimises and WikiText-2 perplexity. In
short:

- The cache of real text is not strongly low rank: `low` is poor everywhere.
- At equal bytes (`jolt=int8`, `jolt=int4`, `jolt=int2` rows) JoLT has
  lower or equal reconstruction error than every quantiser, and it fills the
  ratios the integer quantisers cannot reach.
- At a round ratio just above a quantiser's own rate, the quantiser can be
  more accurate. Example: JoLT at 4.01x against `int4` at 3.99x on layer 11.
- Lower reconstruction error does not mean lower perplexity: at equal memory
  `int4` and `int2` beat JoLT on perplexity (`perplexity.json`).
- Storing attention-sink tokens exactly (`sinks` 0.2, the default) is what
  makes low-bit codes usable: TinyLlama `int2` goes from perplexity 709 to
  12.0. `perplexity.json` records every row with `sinks` null (compressed)
  and 0.2 (exact).
