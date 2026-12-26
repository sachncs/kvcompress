"""Reconstruction benchmark: relative Frobenius error (paper Table 2).

The paper reports, on Mistral-7B layer 15 at T=1024 and 2x compression:
JoLT K=0.009 / V=0.006, int4 per-token K=0.080 / V=0.131 and xKV
K=0.077 / V=0.237. Without those weights the default sample is
:meth:`KvSample.spectral`, whose mode spectra follow the paper's
measurements; absolute numbers therefore differ, but the ordering
(JoLT well below int4 and low-rank) is preserved. Pass captured K/V
(:meth:`KvSample.load`) to measure a real model.

A fixed-rate baseline rarely lands on a round ratio (int4 on fp16 is 3.99x,
not 4x, because of its scales), so ``jolt@4x`` and ``int4`` are not an
equal-memory comparison. For every fixed-rate contender the benchmark also
runs :attr:`ReconstructionBenchmark.matched` at that contender's exact byte
count, labelled e.g. ``jolt=int4``; compare those rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from kvfold.bench.base import KvBenchmark
from kvfold.bench.report import Column
from kvfold.bench.sample import KvSample
from kvfold.core import Compressor, Payload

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
    """Measures how faithfully each contender reconstructs K and V.

    Attributes:
        matched: rate-controlled method re-run at each lossy fixed-rate
            contender's exact byte count (``None`` skips the matched rows).
    """

    matched: str | None = "jolt"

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
        """Round-trip every sample through every contender, plus matched-byte reruns."""
        results = []
        for sample in self.samples:
            for contender in self.contenders:
                key, value = contender.compress(sample)
                result = self.score(sample, contender.label, contender.compressor, key, value)
                results.append(result)
                if self.matches(contender.target, result.ratio_achieved):
                    assert self.matched is not None
                    rival = Compressor.create(self.matched, ratio=result.ratio_achieved)
                    key, value = rival.compress(sample.key, sample.value)
                    label = f"{self.matched}={contender.label}"
                    results.append(self.score(sample, label, rival, key, value))
        return results

    def parameters(self) -> dict[str, Any]:
        """Sample shapes, contender labels and the matched-byte method."""
        return {**super().parameters(), "matched": self.matched}

    def matches(self, target: float | None, achieved: float) -> bool:
        """Whether a contender gets a matched-byte rerun: fixed-rate and lossy-sized.

        Args:
            target: the contender's target ratio (``None`` for fixed-rate methods).
            achieved: the ratio it achieved.
        """
        return (
            self.matched is not None
            and target is None
            and achieved > 1.0
            and "ratio" in Compressor.options(self.matched)
        )

    def score(
        self,
        sample: KvSample,
        label: str,
        compressor: Compressor,
        key: Payload,
        value: Payload,
    ) -> ReconstructionResult:
        """Restore ``(key, value)`` and measure them against ``sample``."""
        key_hat, value_hat = compressor.restore(key, value)
        result = ReconstructionResult(
            sample=sample.name,
            label=label,
            method=compressor.method,
            rel_err_k=self.relative_error(sample.key, key_hat),
            rel_err_v=self.relative_error(sample.value, value_hat),
            bytes_k=key.bytes_compressed,
            bytes_v=value.bytes_compressed,
            ratio_achieved=(key.bytes_original + value.bytes_original)
            / (key.bytes_compressed + value.bytes_compressed),
        )
        log.debug(
            "reconstruction %s %s: K %.4f V %.4f at %.3fx",
            sample.name,
            label,
            result.rel_err_k,
            result.rel_err_v,
            result.ratio_achieved,
        )
        return result

    def plot(self, plotter: Plotter, path: str | Path) -> bool:
        """Draw a log-scale bar chart of K and V errors."""
        return plotter.reconstruction(self.ensure_results(), path)
