# Attention sinks: why perplexity disagreed with reconstruction error

JoLT had the lowest reconstruction error at equal memory on every captured
layer, yet lost to plain integer quantisation on WikiText-2 perplexity, and on
TinyLlama at 8x it fell apart (perplexity 34,000 against 713 for int2, itself
useless). This note records how the cause was found and what kvfold does
about it. It goes beyond the paper, which neither measures perplexity at
equal memory nor treats sink tokens.

## Protocol

Each WikiText-2 chunk of 512 tokens is split in half. The first half is run
through the model, every layer's cached K/V is replaced by its
compress-then-restore reconstruction, and the second half is scored through
that cache. This reproduces the `Compression` session numbers exactly (int4
13.07, JoLT 18.99 on TinyLlama, 4 chunks) while letting each hypothesis swap
keys and values independently. JoLT is always given exactly the bytes of the
quantiser it is compared with, per layer: at the quantiser's nominal ratio
(3.97 or 7.88) it lands just past the 4-bit or 2-bit point and is forced onto
coarser codes, which makes it look worse than it is.

## What the decomposition showed

1. **The damage is in a handful of tokens.** With true attention weights
   from the model, 87 to 99.9% of the value error reaching the attention
   output of TinyLlama's layers comes from token 0. Its value vector has a
   norm of about 0.03 against about 1 for other tokens, and it receives a
   large share of attention: the attention-sink pattern.
2. **Not only the first token.** In one chunk, tokens 1 and 2 (the two `=`
   of a ` = Heading = ` line) each took 30% of layer 3's attention with the
   same tiny values. Compressing layer 3's values alone took perplexity from
   9.96 to 36.9; every other layer was harmless. A positional rule ("keep the
   first token") misses these.
3. **Every quantiser fails on them.** A sink shares its scale (int) or its
   basis (low rank) with tokens a hundred times larger, so it comes back with
   a relative error of 2 to 20. JoLT's rotation spreads that error across
   all channels, which is why it suffered most.
4. **Float formats do not.** fp8 keeps precision relative to each element;
   storing its sinks exactly changed perplexity from 9.948 to 9.944.

## The rule

A token is a sink when its value norm in some head is below `threshold`
times that head's median value norm. It needs only the values, so it runs at
encode time without queries. Some heads have bimodal value norms: in
TinyLlama's layer 1 one head has 81 of 512 tokens below a fifth of its
median, and taking every head's flags would store most of the layer exactly
(the first sweep hit sinks larger than the whole budget). So each token is
scored by its smallest ratio across heads and at most 2% of the tokens are
kept, smallest first. Averaging the ratio over heads instead misses GPT-2's
head-specific sinks (int2 perplexity 48.3 against 34.1), so it is not used.
On 4 TinyLlama chunks with int2 (before the 2% cap):

| threshold | perplexity | ratio |
| --- | --- | --- |
| none | 713.0 | 7.88x |
| 0.1 | 13.41 | 7.51x |
| **0.2** (default) | **10.65** | **7.09x** |
| 0.3 | 10.62 | 6.56x |

Adding "always keep token 0" on top of the 0.2 rule changed nothing (10.646
against 10.645), so the rule is purely data-driven.

## Implementation

`Compressor.compress` finds the sinks, stores their rows exactly in the
payload (`sink_index`, `sink_rows`) and encodes only the other tokens;
decoding scatters them back (`kvfold/core/sinks.py`). The rows count against
the budget, and rate-flexible methods (JoLT, Flash, `low`) receive a `Budget`
so the whole layer still meets the requested ratio. Methods with
`relative_precision` (float formats, `pass`) skip it.

## Results

Through the `Compression` session, 16 chunks, ratios relative to the models'
float32 cache (full table in the
[measured results](results.md#perplexity-at-equal-memory)):

| Model | Contender | sinks compressed | sinks exact |
| --- | --- | ---: | ---: |
| TinyLlama (11.005) | `int4` | 13.520 at 7.97x | **11.039** at 7.71x |
| TinyLlama | `int2` | 708.878 at 15.88x | **11.976** at 14.80x |
| TinyLlama | `jolt` at `int2`'s memory | 7522.789 | **13.323** |
| GPT-2 (31.40) | `int4` | 33.20 at 7.99x | **31.51** at 7.90x |
| GPT-2 | `int2` | 65.65 at 15.96x | **34.12** at 15.58x |
| GPT-2 | `jolt` at `int2`'s memory | 51.10 | **39.48** |

Exact sinks help every method on both models. They do not make JoLT beat the
quantisers at the quantisers' own ratios: with sinks exact, `int4` and `int2`
still have lower perplexity than JoLT at equal memory. In the probe above
JoLT did win on TinyLlama (11.53 against 11.97 at about 7x relative to
float16), but that probe used the uncapped rule and matched JoLT to the
quantiser's bytes layer by layer, while the session gives JoLT one ratio for
the whole cache. Whether per-layer matching is what made the difference is
not yet measured.

## Prior work

Attention sinks were described by Xiao et al. (StreamingLLM, 2023), and
keeping their K/V lossless during quantisation by IntactKV (Liu et al.,
2024). kvfold's contribution is detecting them from value norms alone,
including mid-sequence delimiter sinks, inside a byte budget that
rate-flexible methods honour exactly.
