# Running benchmarks

All suites run through the `kvfold benchmark` command:

```text
kvfold benchmark [--suite all|memory|speed|reconstruction] [--kv PATH]
                 [--method NAME ...] [--ratio R ...]
                 [--heads 8 --length 1024 --head-dim 128] [--seed 0]
                 [--warmup 1 --iterations 5] [--output-dir DIR] [--plot]
```

Without `--kv` each suite uses its synthetic default sample with the given
shape. With `--output-dir` each suite writes `<suite>.json` (and `<suite>.png`
with `--plot`, which needs matplotlib from the `bench` extra).

## Captured GPT-2 K/V (what `results/` contains)

```bash
kvfold benchmark --kv tests/fixtures/kv/gpt2.safetensors \
    --method jolt --method flash --method low --method int8 --method fp8 \
    --method int4 --method int2 --method fp16 \
    --ratio 2 --ratio 4 --ratio 8 --output-dir results
```

## Capture your own model

```bash
kvfold capture --model gpt2 --output kv/gpt2.safetensors --layer 0 --layer 5 --max-tokens 256
kvfold benchmark --suite reconstruction --kv kv/gpt2.safetensors --method jolt --method int4 --ratio 4
```

`--prompt` replaces the default public-domain text. The GPT-2 and TinyLlama
fixtures in `tests/fixtures/kv/` are regenerated, from cached models, by
`HF_HUB_OFFLINE=1 uv run --frozen --with sentencepiece --with protobuf python scripts/capture_kv_fixtures.py`.

## Synthetic

```bash
kvfold benchmark --suite memory --length 1024 --head-dim 128
kvfold benchmark --suite speed --length 1024 --head-dim 128 --ratio 3 --iterations 10
```

## Perplexity

Needs the `paper` extra (`transformers`, `pyarrow`). The WikiText-2 raw test
split is downloaded as one pinned Parquet file. Each chunk's first half is
prefilled into the cache, compressed when compression is enabled, and only the
second half is scored. Those tokens read the cache, so compression shows up in
the loss. A single forward pass over the chunk would never read the cache:

```bash
kvfold --log-level INFO perplexity --model gpt2 --method jolt \
    --ratio 1 --ratio 2 --ratio 3 --ratio 4 --length 1024 --max-chunks 8 \
    --output results/perplexity.json
```

## Everything

`scripts/reproduce_paper_numbers.sh` runs the reconstruction suite on
synthetic and captured K/V, the memory and speed suites on synthetic K/V and
the perplexity grid, writing under `results/synthetic`, `results/gpt2` and
`results/perplexity.json`.

## Profiling a model

```bash
kvfold profile --model gpt2 --method flash --ratio 3 --max-new 20
```

prints generation throughput and the session's compression counters.
