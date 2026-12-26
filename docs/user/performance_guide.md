# Choosing a ratio

Every number on this page comes from `results/*.json` or from commands shown
in [Measured results](../research/results.md): captured GPT-2 small K/V
(layers 0, 5, 11; 256 tokens; float16; `(12, 256, 64)`), on a macOS Apple
Silicon CPU. Your model, context and hardware will differ, so measure.

## Quality

Combined relative error (K and V, weighted by their energy) per layer:

| Target | JoLT (layers 0 / 5 / 11) | Nearest quantiser (layers 0 / 5 / 11) |
|---|---|---|
| 2x | 0.010 / 0.020 / 0.029 at 2.00x to 2.03x | `int8` 0.009 / 0.010 / 0.012 at 2.00x |
| 3x | 0.046 / 0.050 / 0.092 at 3.02x | none: `int8` is 2x, `int4` is 3.99x |
| 4x | 0.068 / 0.100 / 0.147 at 4.02x to 4.03x | `int4` 0.127 / 0.133 / 0.131 at 3.99x |
| 6x | 0.109 / 0.177 / 0.277 at 6.02x to 6.07x | none |
| 8x | 0.184 / 0.272 / 0.390 at 8.08x to 8.15x | `int2` 0.419 / 0.443 / 0.381 at 7.96x |

Reading it:

- At 2x, `int8` wins: it sits at 1.997x, just under a 2x budget, so JoLT
  cannot afford 8-bit codes for every element and must mix in fewer bits.
  If you want 2x, use `int8`.
- At 3x and 6x there is no integer quantiser; JoLT gives you the point.
- At 4x and 8x JoLT wins clearly on layers 0 and 5 and loses slightly on
  layer 11, whose keys and values carry similar energy and are not low rank.
- `low` (plain SVD) is far worse everywhere (0.31 to 0.80).

## Speed

JoLT compress costs about 190 to 270 ms per layer for `(12, 256, 64)` K and V
on this CPU; Flash 165 to 315 ms; restore 1.4 to 3.9 ms (`results/speed.json`).
Most of JoLT's time goes into measuring the cell before allocating: mode
spectra, plus the real residual codec run on the tensor and on a pilot
truncation for every candidate width. In a spot check on layer 5 at 4x
(three runs, `Jolt.cells` timed separately), that took 118 to 155 ms of a
187 to 229 ms compress call. Integer quantisation takes 1 to 28 ms.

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
