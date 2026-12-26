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
from dataclasses import dataclass
from types import TracebackType
from typing import Any

import torch

from kvfold.adapter.base import CompressionStats
from kvfold.adapter.huggingface import HF
from kvfold.core import Compressor

__all__ = ["Compression", "TargetMemory"]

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
                With neither, the compressor's own default applies. Methods
                with a fixed rate (such as ``int4``) ignore it with a warning.
            cache_implementation: ``"dynamic"`` or ``"dynamic_full"``.
            device: device for stored tensors; inferred from the model if
                ``None``.
            **options: compressor options; see :meth:`Compressor.options`.

        Returns:
            The active session.

        Raises:
            ValueError: if both ``target_memory`` and ``ratio`` are given, or
                ``cache_implementation`` is unsupported.
            UnsupportedMethodError: if ``method`` is not registered.
            MethodConfigError: if an option is unknown or invalid.
        """
        if target_memory is not None and ratio is not None:
            raise ValueError("Pass at most one of `target_memory` and `ratio`.")
        resolved = TargetMemory(target_memory).ratio if target_memory is not None else ratio
        if resolved is not None and float(resolved) == 1.0:
            method = "pass"
        elif resolved is not None and "ratio" in Compressor.options(method):
            options["ratio"] = float(resolved)
        elif resolved is not None:
            log.warning("kvfold: method %r has a fixed rate; ignoring ratio %.2f", method, resolved)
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
            "kvfold: compression session started (method=%s ratio=%s model=%s)",
            method,
            "default" if resolved is None else f"{float(resolved):.2f}x",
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

    def cache(self) -> Any:
        """A fresh compressed cache for direct forward passes.

        ``generate()`` uses the compressed cache automatically. A direct
        ``model(ids, use_cache=True)`` call builds an ordinary cache unless
        one is passed: use ``model(ids, past_key_values=session.cache())``.
        """
        return self.adapter.new_cache()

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
