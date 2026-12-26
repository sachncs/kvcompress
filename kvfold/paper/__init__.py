"""Paper reproductions that need a full model.

* :class:`PerplexityBenchmark` — Table 1 perplexity under compression.

Table 2 (reconstruction error) is :class:`kvfold.bench.ReconstructionBenchmark`.
"""

from __future__ import annotations

from kvfold.paper.perplexity import PerplexityBenchmark, PerplexityResult

__all__ = ["PerplexityBenchmark", "PerplexityResult"]
