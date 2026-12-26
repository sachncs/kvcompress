"""High-level cache facade used by framework adapters.

:class:`Pool` wraps a :class:`~kvfold.store.ports.CacheBackend` (by default
an in-memory :class:`~kvfold.store.compress.Cache`) and tracks which layers
are live, so adapters can decide whether to reconstruct or pass through.
It implements :class:`~kvfold.store.ports.CacheBackend` itself.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

from kvfold.core import Compressor, Payload
from kvfold.store.compress import Cache
from kvfold.store.metadata import Meta
from kvfold.store.ports import CacheBackend

__all__ = ["Pool"]

log = logging.getLogger(__name__)


@dataclass
class Pool:
    """Cache facade that tracks live layers.

    Attributes:
        compressor: Compressor used by the default backend.
        max_layers: LRU eviction cap for the default backend.
        device: Device the default backend materialises tensors on.
        backend: Optional backend to use instead of a new :class:`Cache`.
        cache: The backend in use.
        live_layers: Stored layer indices, least recently used first.
        lock: Re-entrant lock serialising public operations.
    """

    compressor: Compressor
    max_layers: int | None = None
    device: torch.device | str | None = None
    backend: CacheBackend | None = None
    cache: CacheBackend = field(init=False)
    live_layers: list[int] = field(default_factory=list, init=False)
    lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        """Select the injected backend or build a default :class:`Cache`."""
        if self.backend is not None:
            self.cache = self.backend
        else:
            self.cache = Cache(
                compressor=self.compressor, max_layers=self.max_layers, device=self.device
            )
        log.debug(
            "pool created method=%s backend=%s max_layers=%s",
            self.compressor.method,
            type(self.cache).__name__,
            self.max_layers,
        )

    def store(
        self,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        group_id: int = 0,
        group_size: int = 1,
    ) -> None:
        """Compress and store the K/V pair for one layer.

        Args:
            layer: Layer index.
            key: Tensor of shape ``(B, n_kv, T, dh)`` or ``(n_kv, T, dh)``.
            value: Tensor with the same shape as ``key``.
            group_id: Layer-group index recorded in the metadata.
            group_size: Number of layers per group recorded in the metadata.
        """
        with self.lock:
            self.cache.store(layer, key, value, group_id=group_id, group_size=group_size)
            # The backend may have evicted an older layer, so re-derive.
            self.live_layers = list(self.cache.layers())

    def retrieve(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct the K/V pair for ``layer``.

        Args:
            layer: Layer index.

        Returns:
            The reconstructed ``(key, value)`` tensors.

        Raises:
            CacheMissingLayerError: If ``layer`` is not stored.
        """
        with self.lock:
            return self.cache.retrieve(layer)

    def payload(self, layer: int, kind: str) -> Payload:
        """Return the raw payload for one ``(layer, kind)`` cell.

        Args:
            layer: Layer index.
            kind: ``"key"`` or ``"value"``.

        Returns:
            The stored payload.

        Raises:
            CacheMissingLayerError: If ``layer`` is not stored.
            ValueError: If ``kind`` is neither ``"key"`` nor ``"value"``.
        """
        with self.lock:
            return self.cache.payload(layer, kind)

    def clear(self) -> None:
        """Drop every entry and reset :attr:`live_layers`."""
        with self.lock:
            self.cache.clear()
            self.live_layers.clear()

    def evict_layer(self, layer: int) -> None:
        """Remove ``layer``; a no-op when absent.

        Args:
            layer: Layer index.
        """
        with self.lock:
            self.cache.evict_layer(layer)
            self.live_layers = list(self.cache.layers())

    def memory_used(self) -> int:
        """Return logical compressed bytes across all payloads."""
        with self.lock:
            return self.cache.memory_used()

    def memory_original(self) -> int:
        """Return uncompressed bytes across all payloads."""
        with self.lock:
            return self.cache.memory_original()

    def memory_resident(self) -> int:
        """Return backing tensor-storage bytes across all payloads."""
        with self.lock:
            return self.cache.memory_resident()

    def compression_ratio(self) -> float:
        """Return original over compressed bytes, or 1.0 when empty."""
        with self.lock:
            return self.cache.compression_ratio()

    def stats(self) -> dict[str, Any]:
        """Return backend stats plus ``live_layers``."""
        with self.lock:
            stats = self.cache.stats()
            stats["live_layers"] = list(self.live_layers)
            return stats

    def metadata(self) -> Meta:
        """Return an independent metadata snapshot."""
        with self.lock:
            return self.cache.metadata()

    def layers(self) -> Iterator[int]:
        """Iterate over stored layer indices, least recently used first."""
        with self.lock:
            return iter(list(self.cache.layers()))

    def __len__(self) -> int:
        """Return the number of stored layers."""
        with self.lock:
            return len(self.cache)

    def __contains__(self, layer: object) -> bool:
        """Return whether ``layer`` is stored."""
        with self.lock:
            return layer in self.cache
