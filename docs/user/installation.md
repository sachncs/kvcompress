# Installation

## Requirements

- Python 3.11, 3.12 or 3.13
- PyTorch `>=2.5,<3`
- Transformers `>=4.45,<5`
- Typer, NumPy and safetensors (installed automatically)

## From PyPI

```bash
pip install kvfold
```

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `bench` | matplotlib, pandas, datasets | benchmark plots, WikiText-2 |
| `paper` | datasets | `kvfold perplexity` on WikiText-2 |
| `vllm` | `vllm>=0.19,<1.0` | the vLLM offload handler |
| `triton` | triton | the optional fused Tucker reconstruction kernel |
| `dev` | pytest, pytest-cov, hypothesis, ruff, mypy, vulture, pydocstyle | development |
| `docs` | mkdocs, mkdocs-material | building these docs (see [Setup](../dev/setup.md) for the extra `mkdocstrings[python]` plugin) |

```bash
pip install "kvfold[bench]"
```

## From source

```bash
git clone https://github.com/sachncs/kvcompress
cd kvcompress
uv sync --locked --extra dev
```

## Verify

```bash
kvfold version
kvfold validate --skip-hf
```

`validate` round-trips synthetic K/V through `jolt` and `flash` and prints the
relative error. Without `--skip-hf` it also generates five tokens with GPT-2
under compression, which downloads the model on first use.
