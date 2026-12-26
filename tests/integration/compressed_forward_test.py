"""Compression must reach attention: repeated generation and direct forward passes.

Regression tests for two bugs: a second ``generate()`` call inherited the
previous call's compressed layers (and crashed), and a direct forward pass
silently used an uncompressed cache, so perplexity under compression equalled
the baseline.
"""

from __future__ import annotations

import pytest
import torch

from kvfold.api import Compression
from kvfold.paper.perplexity import PerplexityBenchmark

transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.integration

TEXT = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, "
    "it was the age of foolishness, it was the epoch of belief, it was the epoch of "
    "incredulity, it was the season of Light, it was the season of Darkness, it was "
    "the spring of hope, it was the winter of despair."
)


@pytest.fixture(scope="module")
def model_and_ids() -> tuple[object, torch.Tensor]:
    """Cached GPT-2 and the token ids of :data:`TEXT`."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "gpt2", local_files_only=True
        ).eval()
    except OSError:
        pytest.skip("gpt2 is not in the local Hugging Face cache")
    return model, tokenizer(TEXT, return_tensors="pt").input_ids


def test_repeated_generate_is_deterministic(model_and_ids: tuple[object, torch.Tensor]) -> None:
    model, ids = model_and_ids
    with Compression.enable(model, "int8"):
        first = model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=50256)
        second = model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=50256)
    assert torch.equal(first, second)


def test_session_cache_compresses_direct_forward(
    model_and_ids: tuple[object, torch.Tensor],
) -> None:
    model, ids = model_and_ids
    with Compression.enable(model, "int8") as session:
        model(ids, past_key_values=session.cache(), use_cache=True)
        assert session.stats.compress_calls > 0


def test_perplexity_reflects_compression(model_and_ids: tuple[object, torch.Tensor]) -> None:
    model, ids = model_and_ids
    chunks = [ids[0]]
    benchmark = PerplexityBenchmark(model=model, method="int2", chunks=chunks)
    reference = benchmark.perplexity(model, chunks)
    # int2 is coarse enough that reading it back must change the continuation loss.
    with Compression.enable(model, "int2") as session:
        degraded = benchmark.perplexity(model, chunks, cache=session.cache)
    assert degraded > reference
