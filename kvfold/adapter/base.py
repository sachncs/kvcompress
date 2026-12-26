"""Lifecycle contract shared by framework adapters.

An adapter installs a framework patch with :meth:`Adapter.enable`, removes it
with :meth:`Adapter.disable` and reports its lifecycle through
:meth:`Adapter.state`. Adapters are context managers: entering enables the
patch and leaving disables it. :class:`CompressionStats` holds the counters an
adapter updates while its patch is active.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

__all__ = ["Adapter", "AdapterState", "CompressionStats"]


@dataclass(frozen=True)
class AdapterState:
    """Immutable lifecycle snapshot of an adapter.

    Attributes:
        name: framework the adapter integrates with.
        enabled: whether the adapter's patch is currently installed.
    """

    name: str
    enabled: bool


class Adapter(abc.ABC):
    """Abstract base for framework adapters."""

    @abc.abstractmethod
    def enable(self) -> None:
        """Install the adapter's patch."""

    @abc.abstractmethod
    def disable(self) -> None:
        """Remove the adapter's patch and restore original behaviour."""

    @abc.abstractmethod
    def state(self) -> AdapterState:
        """Return an immutable snapshot of the adapter's lifecycle."""

    def __enter__(self) -> Self:
        """Enable the adapter and return it."""
        self.enable()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Disable the adapter."""
        self.disable()


@dataclass
class CompressionStats:
    """Thread-safe statistics gathered across one compression session.

    Attributes:
        compress_calls: number of cache compressions.
        decompress_calls: number of cache reconstructions.
        bytes_original: uncompressed bytes currently represented by the cache.
        bytes_compressed: compressed bytes currently stored.
        bytes_resident: bytes actually resident on the device.
        lock: guards every counter.
    """

    compress_calls: int = 0
    decompress_calls: int = 0
    bytes_original: int = 0
    bytes_compressed: int = 0
    bytes_resident: int = 0
    lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )

    def record_compress(
        self, *, bytes_original: int, bytes_compressed: int, bytes_resident: int
    ) -> None:
        """Atomically record one compression and the current cache totals."""
        with self.lock:
            self.compress_calls += 1
            self.bytes_original = bytes_original
            self.bytes_compressed = bytes_compressed
            self.bytes_resident = bytes_resident

    def record_decompress(self) -> None:
        """Atomically record one reconstruction."""
        with self.lock:
            self.decompress_calls += 1

    def snapshot(self) -> dict[str, int | float]:
        """Return an atomic snapshot of every counter and derived metric."""
        with self.lock:
            return {
                "compress_calls": self.compress_calls,
                "decompress_calls": self.decompress_calls,
                "bytes_original": self.bytes_original,
                "bytes_compressed": self.bytes_compressed,
                "bytes_resident": self.bytes_resident,
                "ratio": self.compression_ratio,
                "memory_saved_bytes": self.memory_saved_bytes,
            }

    @property
    def compression_ratio(self) -> float:
        """Achieved ratio ``bytes_original / bytes_compressed`` (``1.0`` if empty)."""
        with self.lock:
            if self.bytes_compressed == 0:
                return 1.0
            return self.bytes_original / self.bytes_compressed

    @property
    def memory_saved_bytes(self) -> int:
        """Bytes saved versus the raw K/V cache, floored at zero."""
        with self.lock:
            return max(0, self.bytes_original - self.bytes_compressed)
