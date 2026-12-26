r"""Regenerate ``results/perplexity.json``: WikiText-2 perplexity at equal memory.

For each integer quantiser (int8, int4, int2) the cache is compressed with
the quantiser, its achieved ratio is read from the session statistics, and
JoLT (and Flash at int4) is run at exactly that ratio. Every pair therefore
compares the same memory. Each comparison runs twice: with attention-sink
tokens compressed like the rest (``sinks=None``, the paper's setting) and
with them stored exactly (the default). Models run in float32 on the CPU, so
int8 is 4x. Both models must already be in the local Hugging Face cache.

Usage::

    HF_HUB_OFFLINE=1 uv run --frozen --extra paper python scripts/measure_perplexity.py
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kvfold.api import Compression
from kvfold.bench.provenance import Provenance
from kvfold.paper.perplexity import PerplexityBenchmark

log = logging.getLogger("measure_perplexity")

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "perplexity.json"
MODELS = {"gpt2": "gpt2", "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"}
QUANTISERS = ("int8", "int4", "int2")
SINKS = (None, 0.2)


@dataclass
class EqualMemorySweep:
    """Perplexity of each quantiser and of JoLT at the quantiser's achieved ratio.

    Attributes:
        name: short model name recorded in the results.
        model_id: Hugging Face model id.
        sequence_length: tokens per evaluation chunk.
        count: number of WikiText-2 test chunks.
        rows: measured rows, filled by :meth:`run`.
        bench: the perplexity benchmark, built by :meth:`run`.
        model: the loaded model.
        chunks: the tokenised evaluation chunks.
    """

    name: str
    model_id: str
    sequence_length: int = 512
    count: int = 16
    rows: list[dict[str, Any]] = field(default_factory=list)
    bench: PerplexityBenchmark | None = field(default=None, init=False)
    model: Any = field(default=None, init=False)
    chunks: list[Any] = field(default_factory=list, init=False)

    def run(self) -> list[dict[str, Any]]:
        """Measure the baseline, then each quantiser and its equal-memory rivals."""
        self.bench = PerplexityBenchmark(
            model_id=self.model_id,
            sequence_length=self.sequence_length,
            max_chunks=self.count,
            method="jolt",
        )
        self.model = self.bench.load_model()
        self.chunks = list(self.bench.load_chunks())
        self.record("none", None, 1.0, self.bench.perplexity(self.model, self.chunks))
        for sinks in SINKS:
            for quantiser in QUANTISERS:
                ratio = self.measure(quantiser, sinks)
                rivals = ("jolt", "flash") if quantiser == "int4" else ("jolt",)
                for rival in rivals:
                    self.measure(rival, sinks, ratio, label=f"{rival}={quantiser}")
        return self.rows

    def measure(
        self,
        method: str,
        sinks: float | None,
        ratio: float | None = None,
        label: str | None = None,
    ) -> float:
        """Score ``method`` (at ``ratio`` if given) and return its achieved ratio."""
        assert self.bench is not None
        with Compression.enable(self.model, method, ratio=ratio, sinks=sinks) as session:
            value = self.bench.perplexity(self.model, self.chunks, cache=session.cache)
            stats = session.stats
        achieved = stats.bytes_original / max(stats.bytes_compressed, 1)
        self.record(label or method, sinks, achieved, value)
        return achieved

    def record(self, method: str, sinks: float | None, ratio: float, value: float) -> None:
        """Append one row and log it."""
        log.info("%s %s sinks=%s at %.4fx: perplexity %.3f", self.name, method, sinks, ratio, value)
        self.rows.append(
            {
                "model": self.name,
                "method": method,
                "sinks": sinks,
                "ratio_achieved": round(ratio, 4),
                "perplexity": round(value, 3),
            }
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = [
        row for name, model_id in MODELS.items() for row in EqualMemorySweep(name, model_id).run()
    ]
    payload = {
        "provenance": Provenance.capture(0, device="cpu", benchmark="perplexity").to_dict(),
        "parameters": {
            "corpus": "WikiText-2 raw test (Salesforce/wikitext, pinned Parquet)",
            "sequence_length": 512,
            "chunks": 16,
            "context": 0.5,
            "cache_dtype": "float32",
            "protocol": (
                "prefill the first half of each chunk into the compressed cache and score "
                "the continuation; JoLT and Flash get the quantiser's achieved ratio; "
                "sinks=None compresses attention-sink tokens, sinks=0.2 stores them exactly"
            ),
        },
        "results": rows,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    log.info("wrote %s", OUTPUT)
