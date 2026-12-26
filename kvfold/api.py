"""kvfold public API.

:meth:`Compression.enable` patches a Hugging Face model so its KV cache is
compressed transparently during generation::

    with Compression.enable(model, "flash", target_memory=0.25) as session:
        model.generate(...)
        print(session.stats.snapshot())

Compressors themselves are built with :meth:`kvfold.core.Compressor.create`.
"""

from __future__ import annotations

import logging
import numbers
import threading
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import torch

from kvfold.adapter.huggingface import HF
from kvfold.core import Compressor

__all__ = ["Compression", "CompressionStats", "TargetMemory"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetMemory:
    """Target cache size as a fraction of the uncompressed cache.

    Attributes:
        fraction: retained fraction in ``(0, 1]``; ``0.25`` means 4x compression.
    """

    fraction: float

    def __post_init__(self) -> None:
        """Validate the fraction.

        Raises:
            TypeError: if ``fraction`` is not a real number (booleans rejected).
            ValueError: if ``fraction`` is outside ``(0, 1]``.
        """
        if isinstance(self.fraction, bool) or not isinstance(self.fraction, numbers.Real):
            raise TypeError(f"target_memory must be a numeric fraction, got {self.fraction!r}")
        if not 0 < self.fraction <= 1:
            raise ValueError(f"target_memory fraction must be in (0, 1], got {self.fraction}")

    @property
    def ratio(self) -> float:
        """Compression ratio implied by the fraction (``1 / fraction``)."""
        return 1.0 / float(self.fraction)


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


class Compression:
    """An active compression session on one Hugging Face model.

    Create sessions with :meth:`enable`; end them with :meth:`disable` or by
    leaving a ``with`` block.

    Attributes:
        adapter: the Hugging Face adapter that owns the patch.
        stats: counters updated by the compressed cache.
    """

    def __init__(self, adapter: HF, stats: CompressionStats) -> None:
        """Wrap an already-enabled adapter.

        Args:
            adapter: the enabled adapter.
            stats: the counters the adapter updates.
        """
        self.adapter = adapter
        self.stats = stats

    @classmethod
    def enable(
        cls,
        model: Any,
        method: str = "flash",
        *,
        target_memory: float | None = None,
        ratio: float | None = None,
        cache_implementation: str = "dynamic",
        device: torch.device | str | None = None,
        **options: Any,
    ) -> Compression:
        """Enable transparent KV-cache compression on a Hugging Face model.

        Args:
            model: a Transformers ``PreTrainedModel``.
            method: compressor name; see :meth:`Compressor.available`.
            target_memory: target memory as a fraction of the original, e.g.
                ``0.25`` for 4x compression. Mutually exclusive with ``ratio``.
            ratio: target compression ratio, e.g. ``3.0``. Mutually exclusive
                with ``target_memory``. A ratio of ``1.0`` selects ``"pass"``.
            cache_implementation: ``"dynamic"`` or ``"dynamic_full"``.
            device: device for stored tensors; inferred from the model if
                ``None``.
            **options: compressor options; see :meth:`Compressor.options`.

        Returns:
            The active session.

        Raises:
            ValueError: if not exactly one of ``target_memory`` and ``ratio``
                is given, or ``cache_implementation`` is unsupported.
            UnsupportedMethodError: if ``method`` is not registered.
            MethodConfigError: if an option is unknown or invalid.
        """
        if target_memory is not None and ratio is None:
            resolved = TargetMemory(target_memory).ratio
        elif ratio is not None and target_memory is None:
            resolved = float(ratio)
        else:
            raise ValueError("Exactly one of `target_memory` or `ratio` must be provided.")
        if resolved == 1.0:
            method = "pass"
        if "ratio" in Compressor.options(method):
            options["ratio"] = resolved
        compressor = Compressor.create(method, **options)
        stats = CompressionStats()
        adapter = HF(
            model=model,
            compressor=compressor,
            cache_implementation=cache_implementation,
            device=device,
            stats=stats,
        )
        adapter.enable()
        log.info(
            "kvfold: compression session started (method=%s ratio=%.2fx model=%s)",
            method,
            resolved,
            type(model).__name__,
        )
        return cls(adapter, stats)

    @property
    def model(self) -> Any:
        """The patched model."""
        return self.adapter.model

    @property
    def active(self) -> bool:
        """``True`` while compression is enabled on the model."""
        return self.adapter.enabled

    def disable(self) -> None:
        """Disable compression and restore the model; idempotent."""
        self.adapter.disable()

    def __enter__(self) -> Compression:
        """Return this session for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Disable compression when leaving a ``with`` block."""
        self.disable()
