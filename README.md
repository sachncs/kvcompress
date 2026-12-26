<p align="center">
  <h1 align="center">kvfold</h1>
  <p align="center">KV-cache compression for decoder-only LLMs: JoLT, its randomised variant Flash, and honest baselines.</p>
  <p align="center">
    <a href="https://www.python.org"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License"></a>
    <a href="https://arxiv.org/abs/2607.12550"><img src="https://img.shields.io/badge/arXiv-2607.12550-red" alt="Paper"></a>
    <a href="https://github.com/sachncs/kvcompress/actions"><img src="https://img.shields.io/github/actions/workflow/status/sachncs/kvcompress/ci.yaml?branch=master" alt="CI"></a>
    <a href="https://sachncs.github.io/kvcompress/docs/"><img src="https://img.shields.io/badge/docs-mkdocs-blue" alt="Docs"></a>
  </p>
</p>

The repository is `kvcompress`; the Python distribution and import name is
`kvfold`. It is an independent re-implementation of the JoLT algorithm from
[Krishnan & Schulz (2026), arXiv:2607.12550](https://arxiv.org/abs/2607.12550).

> **Disclaimer.** The maintainer is not an author of the paper. Cite the paper,
> not this repository, for the method.

## What it does

For each layer, JoLT stores the key and value tensors (shape `(m, T, dh)`:
heads, tokens, head dimension) as

1. **partial Tucker factors** on the token and feature modes (the head mode is
   kept at full rank), plus
2. a **rotated, quantised residual**: the part the factors missed is rotated by
   a seeded orthogonal matrix and quantised to 2, 4 or 8 bits,

with the ranks and residual width chosen by a **rate-distortion allocator**
that minimises predicted squared error under an exact byte budget. Rank
`(0, 0)` (residual only, i.e. plain quantisation, rotated or not, whichever
measures better on that tensor) is one of the candidates. After encoding,
JoLT checks its measured error against the best residual-only allocation at
the same budget and keeps the better of the two. So at equal bytes JoLT's
reconstruction error is never worse than plain per-channel quantisation.

Allocation is **per layer, K and V jointly**. It is not a cross-layer
allocation: every layer gets the same byte budget.

## Install

```bash
pip install kvfold                 # PyTorch, Transformers, Typer, safetensors
pip install "kvfold[bench]"        # matplotlib, pandas, datasets for benchmarks
pip install "kvfold[vllm]"         # vLLM offload handler (vllm>=0.19,<1.0)
pip install "kvfold[triton]"       # optional fused Tucker reconstruction kernel
```

From source:

```bash
git clone https://github.com/sachncs/kvcompress.git
cd kvcompress
uv sync --locked --extra dev
```

## Quick start: a Hugging Face model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvfold import Compression

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
inputs = tokenizer("The quick brown fox", return_tensors="pt")

with Compression.enable(model, "flash", target_memory=0.25) as session, torch.no_grad():
    output = model.generate(
        **inputs, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    stats = session.stats.snapshot()

print(tokenizer.decode(output[0]))
print(f"cache ratio {stats['ratio']:.2f}x")
assert not session.active  # leaving the block restored the model
```

`Compression.enable(model, method="flash", *, target_memory=None, ratio=None,
cache_implementation="dynamic", device=None, **options)` takes at most one of
`target_memory` (fraction of the original cache, `0.25` = 4x) or `ratio`; with
neither, the compressor's default applies. Fixed-rate methods such as `int4`
need neither. Remaining keyword arguments are options of the chosen
compressor. Call `session.disable()` instead of using `with` if you prefer.

`generate()` uses the compressed cache automatically. A direct forward pass
builds an ordinary cache unless you pass one:
`model(ids, past_key_values=session.cache(), use_cache=True)`.

## Quick start: tensors directly

```python
import torch

from kvfold import Compressor

key = torch.randn(8, 128, 64, dtype=torch.float16)  # (heads, tokens, head_dim)
value = torch.randn(8, 128, 64, dtype=torch.float16)

compressor = Compressor.create("jolt", ratio=4.0)
key_payload, value_payload = compressor.compress(key, value)
key_hat, value_hat = compressor.restore(key_payload, value_payload)

stored = key_payload.bytes_compressed + value_payload.bytes_compressed
original = key_payload.bytes_original + value_payload.bytes_original
print(f"{original / stored:.2f}x", key_payload.metadata["format_version"])
assert key_hat.shape == key.shape and key_hat.dtype == key.dtype
```

`Compressor.available()` lists the methods and `Compressor.options(method)`
their options:

| Method | Class | What it stores | Rate knob |
|---|---|---|---|
| `jolt` | `Jolt` | partial Tucker factors + rotated residual, allocated per layer | `ratio` |
| `flash` | `Flash` | as `jolt`, randomised token-mode SVD | `ratio`, `cap` |
| `low` | `Low` | truncated SVD of the `(m·T, dh)` matrix | `ratio` or `rank` |
| `int2` / `int4` / `int8` | `Int2` / `Int4` / `Int8` | symmetric integer codes + per-channel scales | fixed |
| `fp8` | `Float8` | scaled E4M3 or E5M2 | fixed |
| `fp16` / `bf16` | `Fp16` / `Bf16` | dtype cast | fixed |
| `pass` | `Pass` | the input unchanged | none |

Ratios are relative to the input dtype. For a float16 cache, `int4` is about
4x (3.99x with its scales) and `int8` about 2x.

## Measured results (GPT-2 small, CPU)

Captured K/V of GPT-2 small (layers 0, 5 and 11; 256 tokens of *A Tale of Two
Cities*; float16; shape `(12, 256, 64)`), from `results/reconstruction.json`.
Error is the relative Frobenius error.

| Layer | Contender | Achieved ratio | K error | V error |
|---|---|---:|---:|---:|
| 0 | `jolt@4x` | 4.01x | 0.159 | 0.084 |
| 0 | `int4` | 3.99x | 0.126 | 0.156 |
| 0 | `jolt=int4` | 3.99x | 0.155 | 0.084 |
| 0 | `low@4x` | 4.18x | 0.455 | 0.627 |
| 11 | `jolt@4x` | 4.01x | 0.169 | 0.134 |
| 11 | `int4` | 3.99x | 0.114 | 0.147 |
| 11 | `jolt=int4` | 3.99x | 0.107 | 0.140 |
| 11 | `low@4x` | 4.18x | 0.613 | 0.732 |

WikiText-2 perplexity (16 chunks of 512 tokens; the second half of each
chunk is scored against a compressed cache of the first; ratios relative to
the models' float32 cache). "Sinks exact" is the default: attention-sink
tokens are stored exactly (see [Attention sinks](docs/research/sinks.md));
"sinks compressed" is the paper's setting, `sinks=None`.

| Ratio | Contender | GPT-2, sinks compressed | GPT-2, sinks exact | TinyLlama, sinks compressed | TinyLlama, sinks exact |
|---|---|---:|---:|---:|---:|
| 1x | uncompressed | 31.40 | 31.40 | 11.005 | 11.005 |
| ~4x | `int8` | 31.41 | **31.40** | 11.008 | 11.003 |
| ~4x | `jolt` | 31.52 | 31.46 | 11.021 | **11.002** |
| ~8x | `int4` | 33.20 | **31.51** | 13.520 | **11.039** |
| ~8x | `jolt` | 35.06 | 32.93 | 17.840 | 11.185 |
| ~16x | `int2` | 65.65 | **34.12** | 708.878 | **11.976** |
| ~16x | `jolt` | 51.10 | 39.48 | 7522.789 | 13.323 |

Each pair has equal memory: JoLT was given the quantiser's achieved ratio.
Exact sinks cost a few percent of memory (`int4` lands at 7.7x to 7.9x
instead of 8.0x).

What the numbers say:

- On real, non-repetitive text the KV cache is **not strongly low-rank**: the
  plain low-rank baseline is poor at every ratio.
- JoLT reaches ratios the integer quantisers cannot (3x, 6x, ...) and, at
  equal memory, has lower or equal *reconstruction error* than every integer
  quantiser on all six captured GPT-2 and TinyLlama layers.
- **Attention sinks decide model quality.** A few tokens per layer take most
  of the attention while their values are tiny, and every quantiser ruins
  them. Storing them exactly, kvfold's default and not part of the paper,
  takes TinyLlama `int2` from perplexity 709 to 12.0 and `int4` from 13.5 to
  11.04, against 11.005 uncompressed.
- **Reconstruction error is not model quality.** Even with exact sinks, at
  equal memory `int4` and `int2` beat JoLT on perplexity on both models; at
  ~4x JoLT ties `int8`. When a plain quantiser exists at your ratio, prefer
  it; use JoLT for the ratios in between.
- Compare at equal memory: quantisers land just under round ratios (`int4`
  is 3.99x), so JoLT at exactly 4x has slightly less memory. With that 1%
  less, JoLT loses on layer 11 (0.152 against 0.131); with `int4`'s exact
  bytes it wins (0.125).
- JoLT compress takes roughly 0.1 to 0.2 s per layer on this CPU for
  `(12, 256, 64)` K and V; restore takes 1 to 2 ms.

Full tables, provenance and caveats: [results/README.md](results/README.md)
and [docs/research/results.md](docs/research/results.md).

## Command line

```bash
kvfold version
kvfold validate --skip-hf                    # synthetic round trip, no download
kvfold benchmark --suite reconstruction --kv tests/fixtures/kv/gpt2.safetensors \
    --method jolt --method int4 --ratio 4 --output-dir results
kvfold compress --model gpt2 --method flash --target 0.25 --prompt "Hello"
kvfold capture --output kv.safetensors --model gpt2 --layer 0 --max-tokens 256
kvfold --log-level INFO perplexity --model gpt2 --ratio 1 --ratio 3
```

`--log-level` goes before the command. The library itself only attaches a
`logging.NullHandler`; the CLI is the one place that configures handlers.

## vLLM

- `kvfold.adapter.vllm.VllmBridge.export_kv(model, path, method=..., **options)`
  and `VllmBridge.import_kv(model, path)` save and restore a compressed cache
  as safetensors plus a versioned JSON sidecar, written atomically.
- `kvfold.adapter.vllm_offload.Offload` is an offload handler for
  `vllm>=0.19,<1.0`; `OffloadSupport.available()` probes the installed API. It
  has not been verified end to end on a GPU deployment.

See [docs/user/vllm.md](docs/user/vllm.md).

## Upgrading from 0.2

0.3 replaced the API. Models are wrapped with `Compression.enable(...)`,
compressors are built with `Compressor.create`, and
payloads carry `format_version == 2` (older payloads are rejected). See
[docs/user/migration.md](docs/user/migration.md) and
[CHANGELOG.md](CHANGELOG.md).

## Documentation

- [Quickstart](docs/quickstart.md) and the [user guide](docs/user/index.md)
- [Algorithm walkthrough](docs/research/algorithm.md) against the real code
- [Developer guide](docs/dev/index.md): architecture, style, testing, adding a compressor
- API reference: built with `mkdocs build` from the docstrings (see
  [docs/dev/setup.md](docs/dev/setup.md))

## Development

```bash
uv sync --locked --extra dev
uv run pytest -m "not slow and not integration and not gpu"
uv run ruff check kvfold tests examples scripts
uv run mypy kvfold
uv run python scripts/check_conventions.py
uv run python scripts/check_doc_links.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md). The project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md); report vulnerabilities as
described in [SECURITY.md](SECURITY.md).

## Known limitations

- Allocation is per layer; there is no cross-layer budget sharing.
- Encoder-decoder, cross-attention and state-space caches are out of scope.
- Benchmarks in `results/` are CPU-only (macOS, Apple Silicon). CUDA, Triton
  and vLLM paths have no recorded hardware run.
- JoLT compress is a few hundred milliseconds per layer on CPU, so it suits
  caches that are compressed once and read many times better than per-token
  recompression.

## License

[Apache-2.0](LICENSE).
