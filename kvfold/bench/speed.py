"""Speed benchmark: wall time of compress and restore."""

from __future__ import annotations

import functools
import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from typing import Any, ClassVar

from kvfold.bench.base import KvBenchmark
from kvfold.bench.report import Column

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Timing:
    """Wall-time statistics of repeated calls, in milliseconds.

    Attributes:
        mean_ms: sample mean.
        std_ms: sample standard deviation.
        ci95_ms: half-width of the normal-approximation 95% interval.
        min_ms: fastest call.
        max_ms: slowest call.
    """

    mean_ms: float
    std_ms: float
    ci95_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class Timer:
    """Times a callable after warm-up calls.

    Attributes:
        warmup: unmeasured calls that absorb allocator and first-call costs.
        iterations: measured calls; at least two so a deviation exists.
    """

    warmup: int = 1
    iterations: int = 5

    def __post_init__(self) -> None:
        """Validate the call counts.

        Raises:
            ValueError: if ``warmup < 0`` or ``iterations < 2``.
        """
        if self.warmup < 0 or self.iterations < 2:
            raise ValueError("warmup must be >= 0 and iterations must be >= 2")

    def measure(self, call: Callable[[], Any]) -> Timing:
        """Return wall-time statistics of ``call``."""
        for _ in range(self.warmup):
            call()
        samples = []
        for _ in range(self.iterations):
            start = time.perf_counter()
            call()
            samples.append((time.perf_counter() - start) * 1000)
        std = statistics.stdev(samples)
        return Timing(
            mean_ms=statistics.mean(samples),
            std_ms=std,
            ci95_ms=1.96 * std / sqrt(len(samples)),
            min_ms=min(samples),
            max_ms=max(samples),
        )


@dataclass(frozen=True)
class SpeedResult:
    """Compress and restore timings of one contender on one sample.

    Attributes:
        sample: sample name.
        label: contender label.
        method: registered method name.
        compress: timing of ``compress(key, value)``.
        restore: timing of ``restore(key_payload, value_payload)``.
        ratio_achieved: achieved compression ratio.
    """

    sample: str
    label: str
    method: str
    compress: Timing
    restore: Timing
    ratio_achieved: float


@dataclass(kw_only=True)
class SpeedBenchmark(KvBenchmark[SpeedResult]):
    """Measures compress and restore wall time for each contender.

    Attributes:
        timer: warm-up and iteration counts.
    """

    name: ClassVar[str] = "speed"
    columns: ClassVar[tuple[Column, ...]] = (
        Column("sample", "sample", 18, align="<"),
        Column("label", "contender", 14, align="<"),
        Column("compress_ms", "compress_ms", 12, ".2f"),
        Column("restore_ms", "restore_ms", 12, ".2f"),
        Column("ratio_achieved", "achieved", 9, ".2f"),
    )

    timer: Timer = Timer()

    def measure(self) -> list[SpeedResult]:
        """Time every contender on every sample."""
        results = []
        for sample in self.samples:
            for contender in self.contenders:
                compressor = contender.compressor
                key, value = contender.compress(sample)
                compress = self.timer.measure(
                    functools.partial(compressor.compress, sample.key, sample.value)
                )
                restore = self.timer.measure(functools.partial(compressor.restore, key, value))
                results.append(
                    SpeedResult(
                        sample=sample.name,
                        label=contender.label,
                        method=contender.method,
                        compress=compress,
                        restore=restore,
                        ratio_achieved=(key.bytes_original + value.bytes_original)
                        / (key.bytes_compressed + value.bytes_compressed),
                    )
                )
                log.debug(
                    "speed %s %s: compress %.2f ms, restore %.2f ms",
                    sample.name,
                    contender.label,
                    compress.mean_ms,
                    restore.mean_ms,
                )
        return results

    def parameters(self) -> dict[str, Any]:
        """Return sample shapes, contenders and timer settings."""
        return {
            **super().parameters(),
            "warmup": self.timer.warmup,
            "iterations": self.timer.iterations,
        }

    def row(self, result: SpeedResult) -> dict[str, Any]:
        """Return mean timings flattened for the table."""
        return {
            "sample": result.sample,
            "label": result.label,
            "compress_ms": result.compress.mean_ms,
            "restore_ms": result.restore.mean_ms,
            "ratio_achieved": result.ratio_achieved,
        }
