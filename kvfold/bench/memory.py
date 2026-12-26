"""Memory benchmark: bytes held by compressed versus uncompressed K/V."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from kvfold.bench.base import Contender, KvBenchmark
from kvfold.bench.report import Column

if TYPE_CHECKING:
    from kvfold.bench.plot import Plotter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MemoryResult:
    """Storage of one contender on one sample.

    Attributes:
        sample: sample name.
        label: contender label.
        method: registered method name.
        ratio_target: requested ratio, ``None`` for fixed-rate methods.
        bytes_original: bytes of the uncompressed key and value.
        bytes_compressed: bytes of every tensor in both payloads.
        bytes_resident: allocator-visible bytes of both payloads.
        ratio_achieved: ``bytes_original / bytes_compressed``.
    """

    sample: str
    label: str
    method: str
    ratio_target: float | None
    bytes_original: int
    bytes_compressed: int
    bytes_resident: int
    ratio_achieved: float


@dataclass(kw_only=True)
class MemoryBenchmark(KvBenchmark[MemoryResult]):
    """Measures compressed bytes for each contender on each sample.

    The ``pass`` method is always included as the uncompressed baseline.
    """

    name: ClassVar[str] = "memory"
    default_ratios: ClassVar[tuple[float, ...]] = (2.0, 3.0, 4.0, 5.0, 8.0)
    columns: ClassVar[tuple[Column, ...]] = (
        Column("sample", "sample", 18, align="<"),
        Column("label", "contender", 14, align="<"),
        Column("ratio_target", "target", 8, ".2f"),
        Column("bytes_original", "original(B)", 12),
        Column("bytes_compressed", "compressed(B)", 14),
        Column("ratio_achieved", "achieved", 9, ".2f"),
    )

    def measure(self) -> list[MemoryResult]:
        """Compress every sample with the baseline and each contender."""
        baseline = Contender.at_ratio("pass", 1.0, head_dim=1)
        contenders = [baseline, *(c for c in self.contenders if c.label != baseline.label)]
        results = []
        for sample in self.samples:
            for contender in contenders:
                key, value = contender.compress(sample)
                original = key.bytes_original + value.bytes_original
                compressed = key.bytes_compressed + value.bytes_compressed
                results.append(
                    MemoryResult(
                        sample=sample.name,
                        label=contender.label,
                        method=contender.method,
                        ratio_target=contender.target,
                        bytes_original=original,
                        bytes_compressed=compressed,
                        bytes_resident=key.bytes_resident + value.bytes_resident,
                        ratio_achieved=original / compressed,
                    )
                )
                log.debug("memory %s %s: %d bytes", sample.name, contender.label, compressed)
        return results

    def plot(self, plotter: Plotter, path: str | Path) -> bool:
        """Draw a grouped bar chart of compressed bytes."""
        return plotter.memory(self.ensure_results(), path)
