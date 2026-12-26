# FAQ

### Is this the paper authors' code?

No. It is an independent re-implementation of arXiv:2607.12550. Behaviour and
numbers can differ from the paper; this documentation reports only what this
code measures.

### Does JoLT allocate bytes across layers?

No. Each layer gets the budget `bytes_original / ratio`, shared between its
keys and values in proportion to how much error each would add. Cross-layer
allocation is not implemented.

### Why does JoLT lose to `int8` at 2x?

`int8` with per-channel scales is 1.997x on float16 input, just under 2x.
JoLT's budget at exactly 2x is a little smaller than `int8`'s bytes, so it
cannot store 8-bit codes for everything. Use `int8` if 2x is what you want.

### Is the KV cache low rank?

On captured GPT-2 small K/V of non-repetitive text, not strongly: a plain
truncated SVD at 2x already has relative errors of 0.30 to 0.55
(`results/reconstruction.json`). JoLT's gains come from combining a small
number of factors with a quantised residual and from allocating between K and
V, not from the cache being low rank.

### Can JoLT be worse than plain quantisation?

Not at equal bytes. Rank `(0, 0)` is the residual quantiser alone, rotated
or not, whichever JoLT measured to be better on that tensor. After encoding,
JoLT also compares its measured error with the exactly measured best
residual-only allocation at the same budget and keeps the better. Compare at
equal bytes, though: `int4` on fp16 is 3.99x, so JoLT at 4x has slightly
less memory. Give JoLT the quantiser's achieved ratio, or read the
benchmark's `jolt=int4` rows.

### Does it work with encoder-decoder models or Mamba?

No. The integration targets decoder-only Transformers models that use
`DynamicCache` through the `_prepare_cache_for_generation` hook.

### Does it work with sliding-window attention?

The compressed cache mirrors Transformers' sliding-window layers: it returns
the current window and persists `window - 1` states. Only GPT-2 has
integration tests.

### Does it work with FlashAttention?

Attention receives ordinary reconstructed tensors, so any attention
implementation works; nothing is fused into attention.

### Where is the perplexity reproduction?

`kvfold perplexity` (class `kvfold.paper.PerplexityBenchmark`) measures
WikiText-2 perplexity at each ratio. Results for GPT-2 small and TinyLlama
1.1B, with each JoLT run at the quantiser's exact memory, are in
`results/perplexity.json` and [Measured results](../research/results.md#perplexity-at-equal-memory).

### How do I add my own method?

Subclass `Compressor` as a keyword-only dataclass with a `method` class
variable; it registers itself. See
[Adding a compressor](../dev/adding_a_compressor.md).
