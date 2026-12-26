"""Perplexity under compression (paper Table 1).

KV compression only affects tokens that *read* the cache, so each chunk is
split: the first ``context`` fraction is prefilled into the cache (compressed
when a session is active) and only the continuation, which attends to that
cache, is scored. Scoring a whole chunk in one forward pass would never read
a compressed entry and would report the uncompressed perplexity.

Chunks come from the WikiText-2 raw test split (downloaded as Parquet through
``huggingface_hub``; reading it needs ``pyarrow``) or from the caller.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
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
        context: fraction of each chunk prefilled into the cache; the rest
            is scored.
        max_chunks: evaluate at most this many chunks; ``None`` uses all.
        model: preloaded model; loaded from ``model_id`` when ``None``.
        chunks: pre-tokenised 1-D chunks; WikiText-2 is used when ``None``.
    """

    name: ClassVar[str] = "perplexity"
    corpus: ClassVar[tuple[str, str, str]] = (
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
    )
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
    context: float = 0.5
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
            from huggingface_hub import hf_hub_download
            from pyarrow import parquet
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            path = hf_hub_download(
                self.corpus[0], self.corpus[1], repo_type="dataset", revision=self.corpus[2]
            )
            text = "".join(parquet.read_table(path).column("text").to_pylist())
            ids = tokenizer(text, return_tensors="pt").input_ids[0]
            count = ids.numel() // self.sequence_length
            self.chunks = [
                ids[i * self.sequence_length : (i + 1) * self.sequence_length] for i in range(count)
            ]
        chunks = list(self.chunks)
        return chunks if self.max_chunks is None else chunks[: self.max_chunks]

    def perplexity(
        self,
        model: Any,
        chunks: Sequence[torch.Tensor],
        cache: Callable[[], Any] | None = None,
    ) -> float:
        """``exp`` of the mean loss on each chunk's continuation, read through the cache.

        Args:
            model: causal LM.
            chunks: 1-D token chunks of at least two tokens.
            cache: factory for the cache the prefix is written into; ``None``
                lets the model build its default (uncompressed) cache.

        Returns:
            Perplexity over all continuation tokens.
        """
        device = next(model.parameters()).device
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for chunk in chunks:
                ids = chunk.long().unsqueeze(0).to(device)
                split = min(max(1, int(ids.shape[1] * self.context)), ids.shape[1] - 1)
                prefix = model(
                    ids[:, :split],
                    past_key_values=None if cache is None else cache(),
                    use_cache=True,
                )
                continuation = ids[:, split:]
                logits = model(
                    continuation, past_key_values=prefix.past_key_values, use_cache=True
                ).logits
                predictions = torch.cat([prefix.logits[:, -1:], logits[:, :-1]], dim=1)
                total_loss += float(
                    torch.nn.functional.cross_entropy(
                        predictions[0].float(), continuation[0], reduction="sum"
                    )
                )
                total_tokens += continuation.numel()
        return math.exp(total_loss / max(total_tokens, 1))

    def evaluate(self, model: Any, chunks: Sequence[torch.Tensor], ratio: float) -> float:
        """Perplexity with the prefix stored in a compressed cache at ``ratio``."""
        with Compression.enable(model, self.method, ratio=ratio) as session:
            return self.perplexity(model, chunks, cache=session.cache)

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
            "context": self.context,
            "corpus": "/".join(self.corpus),
            "max_chunks": self.max_chunks,
        }
