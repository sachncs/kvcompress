"""Lightweight call profiler for compress / decompress paths.

:class:`Profile` records wall-clock time and optional byte counts for named
blocks. It is passive: setting :attr:`Profile.enabled` to ``False`` removes
all measurement cost.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["CallRecord", "Profile"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One profiled call.

    Attributes:
        name: Call-site label.
        duration_ms: Wall time of the call in milliseconds.
        bytes_in: Logical input size in bytes.
        bytes_out: Logical output size in bytes.
    """

    name: str
    duration_ms: float
    bytes_in: int = 0
    bytes_out: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-friendly dict."""
        return asdict(self)


@dataclass(slots=True)
class Profile:
    """Records timings of named calls.

    Example::

        prof = Profile()
        with prof.record("compress"):
            ...
        prof.summary()

    Attributes:
        records: Recorded calls in completion order.
        enabled: When ``False``, :meth:`record` measures nothing.
    """

    records: list[CallRecord] = field(default_factory=list)
    enabled: bool = True

    @contextmanager
    def record(self, name: str, *, bytes_in: int = 0, bytes_out: int = 0) -> Iterator[None]:
        """Time the wrapped block and append a :class:`CallRecord`.

        The record is appended even when the block raises, so failed calls
        appear in the summary.

        Args:
            name: Call-site label.
            bytes_in: Logical input size attached to the record.
            bytes_out: Logical output size attached to the record.

        Yields:
            Nothing; the block runs inside the timer.
        """
        if not self.enabled:
            yield
            return
        with ExitStack() as finish:
            finish.callback(self.close, name, time.perf_counter(), bytes_in, bytes_out)
            yield

    def close(self, name: str, start: float, bytes_in: int, bytes_out: int) -> None:
        """Append the record for a block that started at ``start``."""
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.records.append(CallRecord(name, elapsed_ms, bytes_in, bytes_out))
        log.debug("profiled %s in %.3f ms", name, elapsed_ms)

    def summary(self) -> dict[str, dict[str, Any]]:
        """Aggregate records by name.

        Returns:
            Mapping from name to ``count``, ``total_ms``, ``mean_ms``,
            ``bytes_in`` and ``bytes_out``.
        """
        out: dict[str, dict[str, Any]] = {}
        for rec in self.records:
            agg = out.setdefault(
                rec.name, {"count": 0, "total_ms": 0.0, "bytes_in": 0, "bytes_out": 0}
            )
            agg["count"] += 1
            agg["total_ms"] += rec.duration_ms
            agg["bytes_in"] += rec.bytes_in
            agg["bytes_out"] += rec.bytes_out
        for agg in out.values():
            agg["mean_ms"] = agg["total_ms"] / agg["count"]
        return out

    def reset(self) -> None:
        """Drop every recorded call."""
        self.records.clear()
