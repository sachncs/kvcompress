"""Benchmarks for kvfold compressors.

* :class:`MemoryBenchmark` — bytes held by compressed versus raw K/V.
* :class:`SpeedBenchmark` — compress and restore wall time.
* :class:`ReconstructionBenchmark` — relative Frobenius error (paper Table 2).
* :class:`KvCapture` — record real per-layer K/V from a Hugging Face model.

Every benchmark accepts :class:`KvSample` inputs, either synthetic
(:meth:`KvSample.gaussian`, :meth:`KvSample.spectral`) or captured from a
model (:meth:`KvSample.load`), and records a :class:`Provenance` with its
results.
"""

from __future__ import annotations

from kvfold.bench.base import Benchmark, Contender, KvBenchmark
from kvfold.bench.capture import KvCapture, KvSnapshot
from kvfold.bench.memory import MemoryBenchmark, MemoryResult
from kvfold.bench.plot import Plotter
from kvfold.bench.provenance import Provenance
from kvfold.bench.reconstruction import ReconstructionBenchmark, ReconstructionResult
from kvfold.bench.report import Column, Reporter
from kvfold.bench.sample import KvSample
from kvfold.bench.speed import SpeedBenchmark, SpeedResult, Timer, Timing

__all__ = [
    "Benchmark",
    "Column",
    "Contender",
    "KvBenchmark",
    "KvCapture",
    "KvSample",
    "KvSnapshot",
    "MemoryBenchmark",
    "MemoryResult",
    "Plotter",
    "Provenance",
    "ReconstructionBenchmark",
    "ReconstructionResult",
    "Reporter",
    "SpeedBenchmark",
    "SpeedResult",
    "Timer",
    "Timing",
]
