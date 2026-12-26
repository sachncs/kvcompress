# kvfold

`kvfold` compresses the key/value cache of decoder-only language models. Its
main method is **JoLT**: partial Tucker factors on the token and feature
modes, a rotated and quantised residual, and a rate-distortion allocator that
picks ranks and bit widths per layer under an exact byte budget. **Flash** is
the same method with a randomised token-mode SVD. Integer, FP8, cast and
low-rank baselines share the same `Compressor` interface.

!!! note "Authorship"
    This is an independent re-implementation of
    *Krishnan, R. & Schulz, V. (2026). "A JoLT for the KV Cache: Near-Lossless
    KV Cache Compression via Joint Tucker and JL-Residual Allocation for
    LLMs." [arXiv:2607.12550](https://arxiv.org/abs/2607.12550).*
    The maintainer is not an author of the paper; cite the paper for the
    method.

## Where to go

| I want to... | Read |
|---|---|
| Compress a Hugging Face model's cache | [Quickstart](quickstart.md) |
| Understand the moving parts | [Concepts](user/concepts.md) |
| Pick a method and a ratio | [Compression methods](user/compression_methods.md), [Choosing a ratio](user/performance_guide.md) |
| Use the Python API in depth | [Using the API](user/api.md), [API reference](reference/index.md) |
| See what the code actually does | [Algorithm walkthrough](research/algorithm.md) |
| See measured numbers | [Measured results](research/results.md) |
| Upgrade from 0.2 | [Migration](user/migration.md) |
| Add a compressor | [Adding a compressor](dev/adding_a_compressor.md) |
| Use vLLM | [vLLM](user/vllm.md) |

## The library in three objects

1. **`Compressor`**: one layer's `(m, T, dh)` key and value tensors in, two
   self-describing `Payload` objects out, and back. Every compressor is a
   keyword-only dataclass registered under a method name; build one with
   `Compressor.create("jolt", ratio=4.0)`.
2. **`Cache` / `Pool`**: layer-indexed storage of payloads with optional LRU
   eviction. Tensors are reconstructed on read and never cached decompressed.
3. **`Compression`**: patches a Hugging Face model so its generation cache
   stores compressed payloads. `Compression.enable(model, "flash",
   target_memory=0.25)` returns a session you can disable or use as a context
   manager.

## Honest summary of results

On captured GPT-2 small K/V (layers 0, 5, 11; 256 tokens; float16) JoLT beats
the integer quantisers at rates they cannot hit, has lower reconstruction
error than plain quantisation at equal bytes, and is far better than plain
low-rank SVD. Lower reconstruction error is not lower perplexity, though:
at equal memory `int4` beats JoLT on WikiText-2 perplexity on GPT-2 and
TinyLlama. What decides perplexity is a handful of attention-sink tokens;
storing them exactly (the default, beyond the paper) takes TinyLlama `int4`
from 13.5 to 11.04 against 11.005 uncompressed, and `int2` from 709 to 12.0.
The cache of real text is not strongly low-rank. Details
and every number are in [Measured results](research/results.md).

## Out of scope

- Cross-layer budget sharing: allocation is per layer (K and V jointly).
- Encoder-decoder, cross-attention and state-space caches.
- Training: compression is an inference-time cache transform.
- Hardware claims beyond CPU and Apple MPS: CUDA, Triton and vLLM have no
  recorded hardware run.
