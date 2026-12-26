# Concepts

## The KV cache

An autoregressive transformer keeps the key and value projections of every
previous token so it does not recompute them. For each layer the cache holds
one key and one value tensor; kvfold views each as a third-order tensor of
shape `(m, T, dh)`: `m` merges batch and KV heads, `T` is the token axis and
`dh` the head dimension. A 4-D `(B, n_kv, T, dh)` tensor is reshaped to
`(B·n_kv, T, dh)` before compression (`Cache.normalize`).

## Ratios

All ratios are `bytes_original / bytes_compressed`, where `bytes_original`
uses the **input dtype**. Compressing a float16 cache with `int8` is therefore
about 2x, not 4x. Every byte a payload stores is a tensor in `Payload.data`,
and `Payload.bytes_compressed` counts exactly those tensors; there is no
hidden metadata cost besides small Python scalars in `Payload.metadata`.

## Partial Tucker factors

JoLT approximates `X` by a core `G` of shape `(m, rT, rd)` and two bases with
orthonormal columns, `U_T` (`T × rT`) and `U_d` (`dh × rd`):

```text
X_hat = einsum("mar,ta,dr->mtd", G, U_T, U_d)
```

The head mode is kept at full rank ("partial" Tucker). The factors are
computed by sequentially truncated HOSVD: the feature mode first, then the
token mode of the projected tensor (`kvfold.core.tucker.PartialTucker`).

## The rotated residual

Whatever the factors miss, `R = X - X_hat`, is stored by
`kvfold.core.residual.ResidualCodec`:

1. each `dh`-vector of `R` is multiplied by a seeded **orthogonal** matrix;
2. the rotated vectors are quantised to 2, 4 or 8 bits with per-channel
   scales;
3. decoding dequantises and multiplies by the transpose, which is the exact
   inverse of the rotation.

Rotation spreads outlier channels across all coordinates so a uniform
quantiser fits. Only the seed is stored, never the matrix. Where rotating
makes things worse, as on keys whose channels have very different scales
(Llama-family keys after RoPE), JoLT measures that and skips it for that
tensor.

## The allocator

For every cell (one layer's keys or values) the allocator chooses
`(rT, rd, b)`: token rank, feature rank and residual width, where `b` is in
`{0, 2, 4, 8}` and `b = 0` means no residual. Rank `(0, 0)` means no
factors, i.e. plain (rotated or unrotated) quantisation. The allocator minimises the
sum of the predicted relative squared errors of the layer's K and V under the budget
`bytes_original / ratio`, using an exact byte model and error predictions
measured on the data. See the [algorithm walkthrough](../research/algorithm.md).

The budget is **per layer**. K and V of a layer share one budget, and each
counts by its relative error, so whichever of the two is harder to compress
gets more bytes. Bytes are not moved between layers.

## Attention sinks

A few tokens per layer take a large share of attention while carrying a
value vector far smaller than the others: the first token, and often
delimiters such as the `=` of a heading. Integer and low-rank codes share
one scale across many tokens, so such a token comes back with an error
larger than itself, and because attention concentrates on it that error
dominates the layer's output.

Every compressor therefore stores these tokens exactly and compresses the
rest. A token is a sink when its value norm in some head is below `sinks`
(default `0.2`) times that head's median, so no queries are needed; at most
2% of a layer's tokens are kept, the smallest first. The sink
rows count against the budget: `int4` lands a little below 4x, and JoLT,
Flash and `low` spend the remaining bytes so the whole layer still meets the
requested ratio. Pass `sinks=None` to compress them like any other token.
Float formats (`fp8`, `fp16`, `bf16`) and `pass` keep small values accurate on
their own and ignore the option.

On TinyLlama 1.1B, sinks take int2 from WikiText-2 perplexity 708 to 12.0 at
7.1x; the [sinks research note](../research/sinks.md) has the measurements.

## Payloads and format versions

A `Payload` holds `method`, `shape`, `dtype`, `metadata` (serialisable
scalars, including `format_version`) and `data` (tensors). When a layer has
sinks, `data` also holds `sink_index` (their token positions) and
`sink_rows` (their exact values); `shape` is the full tensor's. The current
layout is `kvfold.FORMAT_VERSION == 4`; `Compressor.decode` rejects payloads
with any other version rather than misreading them.

## How the Hugging Face integration works

`Compression.enable` wraps the model's cache-preparation hook so that only
this model's generation cache becomes a compressed `DynamicCache` subclass.
That cache keeps only metadata and compressed payloads (in a `Pool`); on each
update it reconstructs the layer's K/V for the current attention call,
appends the new tokens and compresses the result again. `disable()` removes
the wrapper and restores the model's previous cache settings.

This means every decoding step recompresses each layer. With `jolt` or
`flash` that costs a few hundred milliseconds per layer on a CPU (see
[Measured results](../research/results.md)), so the integration is best
suited to experiments and long-lived caches, not latency-critical decoding.
