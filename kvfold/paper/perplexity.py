"""Perplexity under compression (paper Table 1).

Loads a Hugging Face causal LM, enables compression at each target ratio and
measures perplexity on WikiText-2 (requires the ``paper`` extra for
``datasets``) or on caller-supplied token chunks.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from kvfold.api import Compression
from kvfold.bench.base import Benchmark
from kvfold.bench.report import Column

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerplexityResult:
    """Perplexity at one compression ratio.

    Attributes:
        ratio: target compression ratio (``1.0`` is the uncompressed baseline).
        method: compressor name (``pass`` for the baseline).
        perplexity: ``exp`` of the token-weighted mean loss.
        wall_ms: wall time of the evaluation in milliseconds.
    """

    ratio: float
    method: str
    perplexity: float
    wall_ms: float


@dataclass(kw_only=True)
class PerplexityBenchmark(Benchmark[PerplexityResult]):
    """Sweeps compression ratios and measures model perplexity.

    Attributes:
        model_id: Hugging Face model id, used to load the model and tokenizer.
        ratios: target compression ratios; ``1.0`` is the baseline.
        method: compressor name.
        sequence_length: tokens per evaluation chunk.
        max_chunks: evaluate at most this many chunks; ``None`` uses all.
        model: preloaded model; loaded from ``model_id`` when ``None``.
        chunks: pre-tokenised 1-D chunks; WikiText-2 is used when ``None``.
    """

    name: ClassVar[str] = "perplexity"
    columns: ClassVar[tuple[Column, ...]] = (
        Column("ratio", "ratio", 7, ".2f"),
        Column("method", "method", 10, align="<"),
        Column("perplexity", "perplexity", 12, ".3f"),
        Column("wall_ms", "wall_ms", 12, ".1f"),
    )

    model_id: str = "gpt2"
    ratios: Sequence[float] = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0)
    method: str = "jolt"
    sequence_length: int = 1024
    max_chunks: int | None = None
    model: Any = field(default=None, repr=False)
    chunks: Sequence[torch.Tensor] | None = field(default=None, repr=False)

    def load_model(self) -> Any:
        """Return the model, loading it from :attr:`model_id` if needed."""
        if self.model is None:
            from transformers import AutoModelForCausalLM

            log.info("loading model %s", self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self.model.eval()
        return self.model

    def load_chunks(self) -> list[torch.Tensor]:
        """Return evaluation chunks, tokenising WikiText-2 test if none were given."""
        if self.chunks is None:
            from datasets import load_dataset
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids[0]
            count = ids.numel() // self.sequence_length
            self.chunks = [
                ids[i * self.sequence_length : (i + 1) * self.sequence_length] for i in range(count)
            ]
        chunks = list(self.chunks)
        return chunks if self.max_chunks is None else chunks[: self.max_chunks]

    @staticmethod
    def perplexity(model: Any, chunks: Sequence[torch.Tensor]) -> float:
        """Return ``exp`` of the token-weighted mean language-model loss."""
        device = next(model.parameters()).device
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for chunk in chunks:
                ids = chunk.long().unsqueeze(0).to(device)
                total_loss += float(model(ids, labels=ids).loss) * chunk.numel()
                total_tokens += chunk.numel()
        return math.exp(total_loss / max(total_tokens, 1))

    def evaluate(self, model: Any, chunks: Sequence[torch.Tensor], ratio: float) -> float:
        """Return perplexity with compression enabled at ``ratio``."""
        with Compression.enable(model, self.method, ratio=ratio):
            return self.perplexity(model, chunks)

    def measure(self) -> list[PerplexityResult]:
        """Measure the baseline and every compressed ratio."""
        model = self.load_model()
        chunks = self.load_chunks()
        log.info("evaluating %d chunks of %d tokens", len(chunks), self.sequence_length)
        results = []
        for ratio in sorted({1.0, *self.ratios}):
            start = time.perf_counter()
            if ratio == 1.0:
                value, method = self.perplexity(model, chunks), "pass"
            else:
                value, method = self.evaluate(model, chunks, ratio), self.method
            wall_ms = (time.perf_counter() - start) * 1000
            log.debug("perplexity ratio=%.2f: %.3f in %.1f ms", ratio, value, wall_ms)
            results.append(PerplexityResult(ratio, method, value, wall_ms))
        return results

    def parameters(self) -> dict[str, Any]:
        """Return the sweep configuration."""
        return {
            "model_id": self.model_id,
            "ratios": list(self.ratios),
            "method": self.method,
            "sequence_length": self.sequence_length,
            "max_chunks": self.max_chunks,
        }
