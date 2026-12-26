"""Reconstruction benchmark: relative Frobenius error (paper Table 2).

The paper reports, on Mistral-7B layer 15 at T=1024 and 2x compression:
JoLT K=0.009 / V=0.006, int4 per-token K=0.080 / V=0.131 and xKV
K=0.077 / V=0.237. Without those weights the default sample is
:meth:`KvSample.spectral`, whose mode spectra follow the paper's
measurements; absolute numbers therefore differ, but the ordering
(JoLT well below int4 and low-rank) is preserved. Pass captured K/V
(:meth:`KvSample.load`) to measure a real model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch

from kvfold.bench.base import KvBenchmark
from kvfold.bench.report import Column
from kvfold.bench.sample import KvSample

if TYPE_CHECKING:
    from kvfold.bench.plot import Plotter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconstructionResult:
    """Fidelity and storage of one contender on one sample.

    Attributes:
        sample: sample name.
        label: contender label.
        method: registered method name.
        rel_err_k: relative Frobenius error of the key.
        rel_err_v: relative Frobenius error of the value.
        bytes_k: bytes of the key payload.
        bytes_v: bytes of the value payload.
        ratio_achieved: original over compressed bytes for key and value.
    """

    sample: str
    label: str
    method: str
    rel_err_k: float
    rel_err_v: float
    bytes_k: int
    bytes_v: int
    ratio_achieved: float


@dataclass(kw_only=True)
class ReconstructionBenchmark(KvBenchmark[ReconstructionResult]):
    """Measures how faithfully each contender reconstructs K and V."""

    name: ClassVar[str] = "reconstruction"
    default_methods: ClassVar[tuple[str, ...]] = ("jolt", "flash", "low", "int4")
    default_ratios: ClassVar[tuple[float, ...]] = (2.0,)
    columns: ClassVar[tuple[Column, ...]] = (
        Column("sample", "sample", 18, align="<"),
        Column("label", "contender", 14, align="<"),
        Column("rel_err_k", "K error", 10, ".4f"),
        Column("rel_err_v", "V error", 10, ".4f"),
        Column("ratio_achieved", "achieved", 9, ".2f"),
    )

    @classmethod
    def synthetic(cls, *, heads: int, length: int, head_dim: int, seed: int) -> KvSample:
        """Return K/V with the paper's Mistral-7B-like spectra."""
        return KvSample.spectral(heads=heads, length=length, head_dim=head_dim, seed=seed)

    @staticmethod
    def relative_error(original: torch.Tensor, restored: torch.Tensor) -> float:
        """Return ``||original - restored||_F / ||original||_F`` (0 for a zero input)."""
        original = original.float()
        norm = float(torch.linalg.norm(original))
        if norm == 0.0:
            return 0.0
        return float(torch.linalg.norm(original - restored.float())) / norm

    def measure(self) -> list[ReconstructionResult]:
        """Round-trip every sample through every contender."""
        results = []
        for sample in self.samples:
            for contender in self.contenders:
                key, value = contender.compress(sample)
                key_hat, value_hat = contender.compressor.restore(key, value)
                result = ReconstructionResult(
                    sample=sample.name,
                    label=contender.label,
                    method=contender.method,
                    rel_err_k=self.relative_error(sample.key, key_hat),
                    rel_err_v=self.relative_error(sample.value, value_hat),
                    bytes_k=key.bytes_compressed,
                    bytes_v=value.bytes_compressed,
                    ratio_achieved=(key.bytes_original + value.bytes_original)
                    / (key.bytes_compressed + value.bytes_compressed),
                )
                results.append(result)
                log.debug(
                    "reconstruction %s %s: K %.4f V %.4f",
                    sample.name,
                    contender.label,
                    result.rel_err_k,
                    result.rel_err_v,
                )
        return results

    def plot(self, plotter: Plotter, path: str | Path) -> bool:
        """Draw a log-scale bar chart of K and V errors."""
        return plotter.reconstruction(self.ensure_results(), path)
