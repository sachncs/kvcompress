#!/usr/bin/env bash
# Run every paper benchmark in order. Writes JSON outputs under results/.
set -euo pipefail

mkdir -p results

echo "== table 2 reconstruction (synthetic, then captured gpt2 K/V) =="
kvfold --log-level INFO benchmark --suite reconstruction --ratio 2 --ratio 3 \
    --length 1024 --output-dir results/synthetic
kvfold --log-level INFO benchmark --suite reconstruction --ratio 2 --ratio 3 \
    --kv tests/fixtures/kv/gpt2.safetensors --output-dir results/gpt2

echo "== memory and speed benchmarks =="
kvfold --log-level INFO benchmark --suite memory --length 1024 --head-dim 128 \
    --output-dir results/synthetic
kvfold --log-level INFO benchmark --suite speed --length 1024 --head-dim 128 --ratio 3 \
    --output-dir results/synthetic

echo "== perplexity grid (Table 1; needs the paper extra) =="
kvfold --log-level INFO perplexity --model gpt2 --length 1024 \
    --ratio 1 --ratio 2 --ratio 3 --ratio 4 --ratio 5 --ratio 8 \
    --output results/perplexity.json || true

echo "== done. results in ./results/ =="
