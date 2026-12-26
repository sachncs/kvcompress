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
| `memory.json` | `fb649d6` | 2026-12-26T15:12:50+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |
| `speed.json` | `fb649d6` | 2026-12-26T15:12:54+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |
| `reconstruction.json` | `fb649d6` | 2026-12-26T15:13:24+00:00 | 2.11.0 | 3.12.14 | `macOS-26.7.6-arm64-arm-64bit` | cpu | 6 | 0 |

Regenerate all three with:

```bash
kvfold benchmark --kv tests/fixtures/kv/gpt2.safetensors \
    --method jolt --method flash --method low --method int8 --method fp8 \
    --method int4 --method int2 --method fp16 \
    --ratio 2 --ratio 4 --ratio 8 --output-dir results
```

## Reconstruction (`reconstruction.json`)

| Sample | Contender | Achieved ratio | K error | V error | K bytes | V bytes |
|---|---|---:|---:|---:|---:|---:|
| gpt2/layer0 | `jolt@2x` | 2.01x | 0.005 | 0.053 | 219,396 | 172,292 |
| gpt2/layer0 | `flash@2x` | 2.01x | 0.005 | 0.053 | 219,396 | 172,292 |
| gpt2/layer0 | `low@2x` | 2.02x | 0.302 | 0.439 | 194,556 | 194,556 |
| gpt2/layer0 | `int8` | 2.00x | 0.009 | 0.011 | 196,864 | 196,864 |
| gpt2/layer0 | `fp8` | 2.00x | 0.027 | 0.026 | 196,864 | 196,864 |
| gpt2/layer0 | `int4` | 3.99x | 0.126 | 0.156 | 98,560 | 98,560 |
| gpt2/layer0 | `int2` | 7.96x | 0.417 | 0.494 | 49,408 | 49,408 |
| gpt2/layer0 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer0 | `jolt@4x` | 4.02x | 0.058 | 0.236 | 127,236 | 68,388 |
| gpt2/layer0 | `flash@4x` | 4.02x | 0.058 | 0.236 | 127,236 | 68,388 |
| gpt2/layer0 | `low@4x` | 4.18x | 0.455 | 0.627 | 94,140 | 94,140 |
| gpt2/layer0 | `jolt@8x` | 8.08x | 0.161 | 0.585 | 80,132 | 17,220 |
| gpt2/layer0 | `flash@8x` | 8.08x | 0.161 | 0.585 | 80,132 | 17,220 |
| gpt2/layer0 | `low@8x` | 8.95x | 0.641 | 0.759 | 43,932 | 43,932 |
| gpt2/layer5 | `jolt@2x` | 2.00x | 0.005 | 0.060 | 202,404 | 190,724 |
| gpt2/layer5 | `flash@2x` | 2.00x | 0.005 | 0.060 | 202,404 | 190,724 |
| gpt2/layer5 | `low@2x` | 2.02x | 0.318 | 0.552 | 194,556 | 194,556 |
| gpt2/layer5 | `int8` | 2.00x | 0.010 | 0.010 | 196,864 | 196,864 |
| gpt2/layer5 | `fp8` | 2.00x | 0.027 | 0.027 | 196,864 | 196,864 |
| gpt2/layer5 | `int4` | 3.99x | 0.133 | 0.127 | 98,560 | 98,560 |
| gpt2/layer5 | `int2` | 7.96x | 0.449 | 0.387 | 49,408 | 49,408 |
| gpt2/layer5 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer5 | `jolt@4x` | 4.02x | 0.055 | 0.258 | 113,604 | 82,180 |
| gpt2/layer5 | `flash@4x` | 4.02x | 0.055 | 0.258 | 113,604 | 82,180 |
| gpt2/layer5 | `low@4x` | 4.18x | 0.480 | 0.736 | 94,140 | 94,140 |
| gpt2/layer5 | `jolt@8x` | 8.15x | 0.162 | 0.679 | 65,796 | 30,724 |
| gpt2/layer5 | `flash@8x` | 8.15x | 0.162 | 0.680 | 65,796 | 30,724 |
| gpt2/layer5 | `low@8x` | 8.95x | 0.656 | 0.844 | 43,932 | 43,932 |
| gpt2/layer11 | `jolt@2x` | 2.03x | 0.038 | 0.015 | 190,724 | 196,864 |
| gpt2/layer11 | `flash@2x` | 2.03x | 0.038 | 0.015 | 190,724 | 196,864 |
| gpt2/layer11 | `low@2x` | 2.02x | 0.445 | 0.553 | 194,556 | 194,556 |
| gpt2/layer11 | `int8` | 2.00x | 0.009 | 0.015 | 196,864 | 196,864 |
| gpt2/layer11 | `fp8` | 2.00x | 0.027 | 0.026 | 196,864 | 196,864 |
| gpt2/layer11 | `int4` | 3.99x | 0.114 | 0.147 | 98,560 | 98,560 |
| gpt2/layer11 | `int2` | 7.96x | 0.367 | 0.395 | 49,408 | 49,408 |
| gpt2/layer11 | `fp16` | 1.00x | 0.000 | 0.000 | 393,216 | 393,216 |
| gpt2/layer11 | `jolt@4x` | 4.03x | 0.153 | 0.140 | 96,516 | 98,560 |
| gpt2/layer11 | `flash@4x` | 4.03x | 0.153 | 0.140 | 96,516 | 98,560 |
| gpt2/layer11 | `low@4x` | 4.18x | 0.613 | 0.732 | 94,140 | 94,140 |
| gpt2/layer11 | `jolt@8x` | 8.15x | 0.402 | 0.377 | 47,108 | 49,408 |
| gpt2/layer11 | `flash@8x` | 8.15x | 0.402 | 0.377 | 47,108 | 49,408 |
| gpt2/layer11 | `low@8x` | 8.95x | 0.760 | 0.840 | 43,932 | 43,932 |

## Memory (`memory.json`)

`pass` is always included as the uncompressed baseline. Resident bytes equal
compressed bytes for every row.

| Sample | Contender | Target | Bytes original | Bytes compressed | Achieved ratio |
|---|---|---:|---:|---:|---:|
| gpt2/layer0 | `pass` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer0 | `jolt@2x` | 2x | 786,432 | 391,688 | 2.01x |
| gpt2/layer0 | `flash@2x` | 2x | 786,432 | 391,688 | 2.01x |
| gpt2/layer0 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer0 | `int8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer0 | `fp8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer0 | `int4` |  | 786,432 | 197,120 | 3.99x |
| gpt2/layer0 | `int2` |  | 786,432 | 98,816 | 7.96x |
| gpt2/layer0 | `fp16` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer0 | `jolt@4x` | 4x | 786,432 | 195,624 | 4.02x |
| gpt2/layer0 | `flash@4x` | 4x | 786,432 | 195,624 | 4.02x |
| gpt2/layer0 | `low@4x` | 4x | 786,432 | 188,280 | 4.18x |
| gpt2/layer0 | `jolt@8x` | 8x | 786,432 | 97,352 | 8.08x |
| gpt2/layer0 | `flash@8x` | 8x | 786,432 | 97,352 | 8.08x |
| gpt2/layer0 | `low@8x` | 8x | 786,432 | 87,864 | 8.95x |
| gpt2/layer5 | `pass` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer5 | `jolt@2x` | 2x | 786,432 | 393,128 | 2.00x |
| gpt2/layer5 | `flash@2x` | 2x | 786,432 | 393,128 | 2.00x |
| gpt2/layer5 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer5 | `int8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer5 | `fp8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer5 | `int4` |  | 786,432 | 197,120 | 3.99x |
| gpt2/layer5 | `int2` |  | 786,432 | 98,816 | 7.96x |
| gpt2/layer5 | `fp16` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer5 | `jolt@4x` | 4x | 786,432 | 195,784 | 4.02x |
| gpt2/layer5 | `flash@4x` | 4x | 786,432 | 195,784 | 4.02x |
| gpt2/layer5 | `low@4x` | 4x | 786,432 | 188,280 | 4.18x |
| gpt2/layer5 | `jolt@8x` | 8x | 786,432 | 96,520 | 8.15x |
| gpt2/layer5 | `flash@8x` | 8x | 786,432 | 96,520 | 8.15x |
| gpt2/layer5 | `low@8x` | 8x | 786,432 | 87,864 | 8.95x |
| gpt2/layer11 | `pass` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer11 | `jolt@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer11 | `flash@2x` | 2x | 786,432 | 387,588 | 2.03x |
| gpt2/layer11 | `low@2x` | 2x | 786,432 | 389,112 | 2.02x |
| gpt2/layer11 | `int8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer11 | `fp8` |  | 786,432 | 393,728 | 2.00x |
| gpt2/layer11 | `int4` |  | 786,432 | 197,120 | 3.99x |
| gpt2/layer11 | `int2` |  | 786,432 | 98,816 | 7.96x |
| gpt2/layer11 | `fp16` |  | 786,432 | 786,432 | 1.00x |
| gpt2/layer11 | `jolt@4x` | 4x | 786,432 | 195,076 | 4.03x |
| gpt2/layer11 | `flash@4x` | 4x | 786,432 | 195,076 | 4.03x |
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
| gpt2/layer0 | `jolt@2x` | 267.1 | ±48.0 | 2.67 | ±0.21 |
| gpt2/layer0 | `flash@2x` | 171.7 | ±15.4 | 1.44 | ±0.11 |
| gpt2/layer0 | `low@2x` | 6.9 | ±0.4 | 0.38 | ±0.03 |
| gpt2/layer0 | `int8` | 1.0 | ±0.1 | 0.67 | ±0.05 |
| gpt2/layer0 | `fp8` | 0.6 | ±0.1 | 0.36 | ±0.02 |
| gpt2/layer0 | `int4` | 17.5 | ±0.2 | 1.21 | ±0.06 |
| gpt2/layer0 | `int2` | 17.8 | ±0.3 | 1.61 | ±0.04 |
| gpt2/layer0 | `fp16` | 0.0 | ±0.0 | 0.00 | ±0.00 |
| gpt2/layer0 | `jolt@4x` | 218.6 | ±22.0 | 1.97 | ±0.10 |
| gpt2/layer0 | `flash@4x` | 182.1 | ±23.3 | 2.09 | ±0.15 |
| gpt2/layer0 | `low@4x` | 7.0 | ±0.5 | 0.38 | ±0.03 |
| gpt2/layer0 | `jolt@8x` | 188.1 | ±19.8 | 1.63 | ±0.23 |
| gpt2/layer0 | `flash@8x` | 184.1 | ±22.2 | 1.75 | ±0.24 |
| gpt2/layer0 | `low@8x` | 8.1 | ±1.2 | 0.23 | ±0.05 |
| gpt2/layer5 | `jolt@2x` | 218.0 | ±28.4 | 2.06 | ±0.28 |
| gpt2/layer5 | `flash@2x` | 249.2 | ±14.1 | 2.31 | ±0.23 |
| gpt2/layer5 | `low@2x` | 10.7 | ±1.0 | 0.51 | ±0.10 |
| gpt2/layer5 | `int8` | 1.2 | ±0.1 | 0.71 | ±0.06 |
| gpt2/layer5 | `fp8` | 0.9 | ±0.1 | 0.58 | ±0.06 |
| gpt2/layer5 | `int4` | 27.9 | ±4.0 | 1.58 | ±0.27 |
| gpt2/layer5 | `int2` | 23.4 | ±1.9 | 1.87 | ±0.24 |
| gpt2/layer5 | `fp16` | 0.0 | ±0.0 | 0.00 | ±0.00 |
| gpt2/layer5 | `jolt@4x` | 231.3 | ±2.2 | 3.87 | ±0.28 |
| gpt2/layer5 | `flash@4x` | 313.6 | ±60.8 | 3.06 | ±0.43 |
| gpt2/layer5 | `low@4x` | 9.9 | ±0.4 | 0.56 | ±0.05 |
| gpt2/layer5 | `jolt@8x` | 250.5 | ±17.0 | 2.00 | ±0.25 |
| gpt2/layer5 | `flash@8x` | 201.2 | ±7.1 | 1.99 | ±0.12 |
| gpt2/layer5 | `low@8x` | 8.6 | ±0.8 | 0.25 | ±0.06 |
| gpt2/layer11 | `jolt@2x` | 260.6 | ±49.3 | 2.08 | ±0.41 |
| gpt2/layer11 | `flash@2x` | 206.2 | ±5.0 | 2.19 | ±0.19 |
| gpt2/layer11 | `low@2x` | 9.3 | ±0.8 | 0.47 | ±0.02 |
| gpt2/layer11 | `int8` | 1.4 | ±0.3 | 0.87 | ±0.12 |
| gpt2/layer11 | `fp8` | 0.7 | ±0.0 | 0.40 | ±0.01 |
| gpt2/layer11 | `int4` | 23.3 | ±2.5 | 1.61 | ±0.10 |
| gpt2/layer11 | `int2` | 22.8 | ±0.8 | 2.54 | ±0.26 |
| gpt2/layer11 | `fp16` | 0.0 | ±0.0 | 0.00 | ±0.00 |
| gpt2/layer11 | `jolt@4x` | 257.5 | ±23.4 | 2.98 | ±0.26 |
| gpt2/layer11 | `flash@4x` | 185.5 | ±5.9 | 2.54 | ±0.28 |
| gpt2/layer11 | `low@4x` | 8.3 | ±0.6 | 0.36 | ±0.02 |
| gpt2/layer11 | `jolt@8x` | 201.0 | ±8.5 | 1.47 | ±0.13 |
| gpt2/layer11 | `flash@8x` | 164.8 | ±4.7 | 1.43 | ±0.07 |
| gpt2/layer11 | `low@8x` | 7.6 | ±0.3 | 0.22 | ±0.05 |

## Reading these numbers

See `docs/research/results.md` for the analysis, including the energy-weighted
combined K+V error. In short: the cache of real text is not strongly low rank
(`low` is poor everywhere); JoLT never loses to rotated quantisation at equal
bytes and fills ratios the integer quantisers cannot reach; but at a round
ratio just above a quantiser's own rate (for example JoLT at 4.03x against
`int4` at 3.99x on layer 11) the quantiser can be more accurate, because
residual widths come in steps of {0, 2, 4, 8} and the budget is per layer.
