"""Tests for PerplexityBenchmark on a randomly initialised tiny GPT-2."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from kvfold.paper import PerplexityBenchmark


def test_perplexity_sweep_on_tiny_model() -> None:
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=64, n_positions=64)
    chunks = [torch.randint(0, 64, (16,)) for _ in range(2)]
    bench = PerplexityBenchmark(
        model=GPT2LMHeadModel(config), chunks=chunks, ratios=(2.0,), method="int8"
    )
    results = bench.run()
    assert [(r.ratio, r.method) for r in results] == [(1.0, "pass"), (2.0, "int8")]
    assert all(math.isfinite(r.perplexity) and r.perplexity > 1.0 for r in results)
    assert bench.to_dict()["parameters"]["method"] == "int8"


def test_max_chunks_limits_evaluation() -> None:
    bench = PerplexityBenchmark(chunks=[torch.zeros(4)] * 5, max_chunks=2)
    assert len(bench.load_chunks()) == 2


def test_cached_continuation_matches_single_forward() -> None:
    """Without compression, prefill-then-score equals one forward on the same tokens."""
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=64, n_positions=64)
    model = GPT2LMHeadModel(config).eval()
    chunk = torch.randint(0, 64, (24,))
    bench = PerplexityBenchmark(model=model, chunks=[chunk], context=0.5)
    with torch.no_grad():
        logits = model(chunk.unsqueeze(0)).logits[0]
    loss = torch.nn.functional.cross_entropy(logits[11:-1], chunk[12:])
    assert bench.perplexity(model, [chunk]) == pytest.approx(math.exp(float(loss)), rel=1e-4)


def test_parameters_record_context_and_corpus() -> None:
    parameters = PerplexityBenchmark(chunks=[torch.zeros(4)]).parameters()
    assert parameters["context"] == 0.5
    assert parameters["corpus"].startswith("Salesforce/wikitext/")
