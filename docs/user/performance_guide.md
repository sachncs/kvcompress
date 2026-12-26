# Choosing a ratio

Every number on this page comes from `results/*.json` or from commands shown
in [Measured results](../research/results.md): captured GPT-2 small K/V
(layers 0, 5, 11; 256 tokens; float16; `(12, 256, 64)`), on a macOS Apple
Silicon CPU. Your model, context and hardware will differ, so measure.

## Quality

Reconstruction error per layer, as the root mean of the K and V relative
errors:

| Target | JoLT (layers 0 / 5 / 11) | Nearest quantiser (layers 0 / 5 / 11) | JoLT at the quantiser's bytes |
|---|---|---|---|
| 2x | 0.024 / 0.021 / 0.029 at 2.00x to 2.03x | `int8` 0.010 / 0.010 / 0.012 at 2.00x | 0.009 / 0.009 / 0.012 |
| 3x | 0.064 / 0.067 / 0.093 at 3.02x | none: `int8` is 2x, `int4` is 3.99x | - |
| 4x | 0.127 / 0.117 / 0.152 at 4.01x | `int4` 0.142 / 0.130 / 0.131 at 3.99x | 0.125 / 0.116 / 0.125 |
| 6x | 0.212 / 0.234 / 0.280 at 6.01x to 6.04x | none | - |
| 8x | 0.292 / 0.327 / 0.389 at 8.08x to 8.15x | `int2` 0.457 / 0.419 / 0.381 at 7.96x | 0.294 / 0.323 / 0.362 |

Model quality is a different matter. WikiText-2 perplexity (see
[Measured results](../research/results.md#perplexity-at-equal-memory); ratios relative to a
float32 cache):

| Ratio | GPT-2 small (31.40 uncompressed) | TinyLlama 1.1B (11.005) |
|---|---|---|
| ~4x | `int8` **31.40**, `jolt` 31.46 | `int8` 11.003, `jolt` **11.002** |
| ~8x | `int4` **31.51**, `jolt` 32.93 | `int4` **11.039**, `jolt` 11.185 |
| ~16x | `int2` **34.12**, `jolt` 39.48 | `int2` **11.976**, `jolt` 13.323 |

These use the default `sinks=0.2`, which stores attention-sink tokens
exactly. With `sinks=None` the same `int4` scores 13.52 on TinyLlama and
`int2` 709, so keep the default unless you are reproducing the paper.

Reading it:

- **If a plain quantiser exists at your ratio, use it.** `int8` and `int4`
  are about lossless relative to float32 with exact sinks. At equal memory
  JoLT has lower reconstruction error than every quantiser (last column of
  the table above), but the quantisers still win on perplexity.
- **Compare at equal memory.** A quantiser lands just under its round ratio
  (`int4` is 3.99x), so `ratio=4.0` gives JoLT slightly less memory than
  `int4`. Pass the quantiser's achieved ratio for a fair comparison.
- **Use JoLT for ratios no quantiser offers**, such as 3x or 6x relative to
  float16, or when you need a byte budget met exactly.
- `low` (plain SVD) is far worse everywhere (0.38 to 0.80).

## Speed

JoLT compress costs about 95 to 185 ms per layer for `(12, 256, 64)` K and V
on this CPU, depending on load; Flash is about 10% to 15% faster; restore
takes 1 to 2 ms (`results/speed.json`).
Most of JoLT's time goes into measuring the cell before allocating: mode
spectra, plus the real residual codec run on the tensor and on a pilot
truncation for every candidate width. In a spot check on layer 5 at 4x
(three runs, `Jolt.cells` timed separately), that took 75 to 100 ms of a
122 to 154 ms compress call. Integer quantisation takes 0.3 to 16 ms.

With the Hugging Face integration each decoding step recompresses every
layer, so JoLT adds that cost per layer per token. Prefer it for caches that
are written once and read many times (prompt caching, offload, export), or
use `int4`/`int8` for per-token recompression.

## Error accumulation during generation

The Hugging Face cache reconstructs a layer, appends the new tokens and
compresses the whole layer again. Error from earlier steps is therefore
carried into the next encoding. The integration tests check that generation
runs and that the cache stores compressed bytes; they do not bound quality
over long generations. Measure perplexity on your workload:

```bash
uv sync --extra paper
uv run kvfold perplexity --model gpt2 --method jolt --ratio 1 --ratio 3 --ratio 4
```

## Residual widths

`bits` limits the residual widths JoLT may use. Removing widths can only
raise error at a given budget, but it can simplify downstream kernels:

```python
from kvfold import Compressor

factors_only = Compressor.create("jolt", ratio=4.0, bits=(0,))
four_bit = Compressor.create("jolt", ratio=4.0, bits=(0, 4))
print(factors_only.bits, four_bit.bits)
```

## Memory accounting

- `Payload.bytes_compressed` counts every tensor the payload stores.
- `Payload.bytes_resident` counts allocator-visible storage, counting shared
  storage once.
- `CompressionStats` reports both for a whole Hugging Face session.

## Devices

`Compression.enable(..., device=None)` keeps stored tensors on the model's
device. Flash's randomised SVD and spectrum measurement run on CPU for MPS
inputs because MPS lacks the needed LAPACK kernels; FP8 is not supported on
MPS. CUDA has not been benchmarked.
