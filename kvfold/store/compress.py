"""Compressed KV cache.

:class:`Cache` stores compressed payloads per layer and reconstructs the
full K/V tensors on demand. It sits directly above the compressor payloads
and below :class:`~kvfold.store.manager.Pool`.

Lifecycle:

1. Create a :class:`Cache` with a compressor and an optional eviction cap.
2. ``store(layer, key, value)`` accepts ``(B, n_kv, T, dh)`` or
   ``(n_kv, T, dh)`` tensors (see :meth:`Cache.normalize`), compresses
   them and keeps the two :class:`~kvfold.core.Payload` objects.
3. ``retrieve(layer)`` reconstructs the K/V pair. Decompressed tensors are
   never cached; callers that need amortised cost cache them themselves.
4. With ``max_layers`` set, the least-recently-used layer is evicted when
   the cap is exceeded; otherwise the cache grows unbounded.

Thread safety: public operations are serialised by a re-entrant lock.
Independent cache instances are preferred for high-throughput concurrent
generations.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from kvfold.core import Compressor, Payload
from kvfold.errors import CacheMissingLayerError
from kvfold.store.metadata import LayerMeta, Meta

__all__ = ["Cache", "LayerEntry"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LayerEntry:
    """The compressed K and V payloads of one layer.

    Attributes:
        layer: Layer index.
        key: Compressed key payload.
        value: Compressed value payload.
    """

    layer: int
    key: Payload
    value: Payload

    def payload(self, kind: str) -> Payload:
        """Return the payload for ``kind``.

        Args:
            kind: ``"key"`` or ``"value"``.

        Returns:
            The matching payload.

        Raises:
            ValueError: If ``kind`` is neither ``"key"`` nor ``"value"``.
        """
        if kind == "key":
            return self.key
        if kind == "value":
            return self.value
        raise ValueError(f"kind must be 'key' or 'value', got {kind!r}")

    @property
    def bytes_compressed(self) -> int:
        """Logical compressed bytes of both payloads."""
        return self.key.bytes_compressed + self.value.bytes_compressed


class Cache:
    """In-memory compressed KV cache indexed by layer.

    Attributes:
        compressor: Compressor used for every entry; held by reference.
        meta: Live metadata, mutated as entries are added and removed.
            :meth:`metadata` returns an independent snapshot.
        max_layers: LRU eviction cap, or ``None`` for no eviction.
        device: Device reconstructed tensors are moved to, or ``None`` to
            keep the payload device.
        entries: Layer entries in least- to most-recently-used order.
        lock: Re-entrant lock serialising public operations.
    """

    def __init__(
        self,
        compressor: Compressor,
        metadata: Meta | None = None,
        max_layers: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialise the cache.

        Args:
            compressor: Compressor used to (de)compress every entry.
            metadata: Optional initial metadata, mutated as entries are
                added. Defaults to an empty :class:`Meta` for
                ``compressor.method``.
            max_layers: Optional cap on stored layers; the least recently
                used layer is evicted first. ``None`` disables eviction.
            device: Device reconstructed tensors are moved to. ``None``
                keeps the device of the stored payloads.
        """
        self.compressor = compressor
        self.meta = metadata if metadata is not None else Meta(compressor.method, "unknown")
        self.max_layers = max_layers
        self.device = torch.device(device) if device is not None else None
        self.entries: OrderedDict[int, LayerEntry] = OrderedDict()
        self.lock = threading.RLock()

    @staticmethod
    def normalize(key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape K/V to the ``(m, T, dh)`` layout compressors expect.

        ``(B, n_kv, T, dh)`` becomes ``(B * n_kv, T, dh)``; 3-D input is
        returned unchanged. Compressors treat each merged head
        independently, so flattening batch and heads keeps them simple.

        Args:
            key: Key tensor, 3-D or 4-D.
            value: Value tensor with the same shape as ``key``.

        Returns:
            The reshaped ``(key, value)`` pair.

        Raises:
            ValueError: If the shapes differ or the rank is not 3 or 4.
        """
        if key.shape != value.shape:
            raise ValueError(f"K/V shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}")
        if key.dim() == 4:
            b, h, t, d = key.shape
            return key.reshape(b * h, t, d), value.reshape(b * h, t, d)
        if key.dim() == 3:
            return key, value
        raise ValueError(f"unsupported K/V rank: {key.dim()}")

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

        Replaces any existing entry for ``layer`` and marks it most
        recently used. All derived state is prepared before anything is
        mutated, so a failure leaves the previous entry intact.

        Args:
            layer: Layer index.
            key: Tensor of shape ``(B, n_kv, T, dh)`` or ``(n_kv, T, dh)``.
            value: Tensor with the same shape as ``key``.
            group_id: Layer-group index recorded in the metadata.
            group_size: Number of layers per group recorded in the metadata.

        Raises:
            ValueError: If the K/V shapes are invalid.
        """
        with self.lock:
            k, v = self.normalize(key, value)
            k_payload, v_payload = self.compressor.compress(k, v)
            k_meta = LayerMeta.from_payload(
                layer, "key", k_payload, group_id=group_id, group_size=group_size
            )
            v_meta = LayerMeta.from_payload(
                layer, "value", v_payload, group_id=group_id, group_size=group_size
            )
            entry = LayerEntry(layer=layer, key=k_payload, value=v_payload)
            self.entries[layer] = entry
            self.entries.move_to_end(layer)
            if self.meta.dtype == "unknown":
                self.meta.dtype = str(key.dtype)
            self.meta.add_layer(k_meta)
            self.meta.add_layer(v_meta)
            log.debug(
                "stored layer %d shape=%s bytes=%d->%d",
                layer,
                tuple(k.shape),
                k_payload.bytes_original + v_payload.bytes_original,
                entry.bytes_compressed,
            )
            self.enforce_eviction()

    def entry(self, layer: int) -> LayerEntry:
        """Return the entry for ``layer`` without touching LRU order.

        Args:
            layer: Layer index.

        Returns:
            The stored entry.

        Raises:
            CacheMissingLayerError: If ``layer`` is not stored.
        """
        with self.lock:
            found = self.entries.get(layer)
            if found is None:
                raise CacheMissingLayerError(layer)
            return found

    def retrieve(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct the K/V pair for ``layer`` and mark it recently used.

        Args:
            layer: Layer index.

        Returns:
            The reconstructed ``(key, value)`` tensors in ``(m, T, dh)``
            layout, on :attr:`device` when set.

        Raises:
            CacheMissingLayerError: If ``layer`` is not stored.
        """
        with self.lock:
            entry = self.entry(layer)
            self.entries.move_to_end(layer)
            k, v = self.compressor.restore(entry.key, entry.value)
            if self.device is not None:
                k = k.to(self.device)
                v = v.to(self.device)
            log.debug("retrieved layer %d shape=%s", layer, tuple(k.shape))
            return k, v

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
        return self.entry(layer).payload(kind)

    def clear(self) -> None:
        """Drop every entry and all metadata cells."""
        with self.lock:
            count = len(self.entries)
            self.entries.clear()
            self.meta.clear()
            log.info("cleared cache (%d layers)", count)

    def evict_layer(self, layer: int) -> None:
        """Remove ``layer`` and its metadata; a no-op when absent.

        Args:
            layer: Layer index.
        """
        with self.lock:
            if self.entries.pop(layer, None) is None:
                return
            self.meta.drop_layer(layer)
            log.info("evicted layer %d", layer)

    def enforce_eviction(self) -> None:
        """Evict least-recently-used layers until under :attr:`max_layers`."""
        with self.lock:
            if self.max_layers is None:
                return
            while len(self.entries) > self.max_layers:
                evicted, _ = self.entries.popitem(last=False)
                self.meta.drop_layer(evicted)
                log.info("evicted LRU layer %d (cap %d)", evicted, self.max_layers)

    def all_payloads(self) -> list[Payload]:
        """Return the K and V payloads of every stored layer."""
        with self.lock:
            return [p for e in self.entries.values() for p in (e.key, e.value)]

    def memory_used(self) -> int:
        """Return logical compressed bytes across all payloads."""
        with self.lock:
            return sum(p.bytes_compressed for p in self.all_payloads())

    def memory_resident(self) -> int:
        """Return backing tensor-storage bytes across all payloads."""
        with self.lock:
            return sum(p.bytes_resident for p in self.all_payloads())

    def memory_original(self) -> int:
        """Return uncompressed bytes across all payloads."""
        with self.lock:
            return sum(p.bytes_original for p in self.all_payloads())

    def compression_ratio(self) -> float:
        """Return original over compressed bytes, or 1.0 when empty."""
        with self.lock:
            compressed = self.memory_used()
            return self.memory_original() / compressed if compressed else 1.0

    def stats(self) -> dict[str, Any]:
        """Return aggregate stats for logging and benchmarks.

        Returns:
            Dict with ``n_layers``, ``bytes_original``, ``bytes_compressed``,
            ``bytes_resident``, ``compression_ratio`` and ``method``.
        """
        with self.lock:
            original = self.memory_original()
            compressed = self.memory_used()
            return {
                "n_layers": len(self.entries),
                "bytes_original": original,
                "bytes_compressed": compressed,
                "bytes_resident": self.memory_resident(),
                "compression_ratio": original / compressed if compressed else 1.0,
                "method": self.compressor.method,
            }

    def metadata(self) -> Meta:
        """Return an independent snapshot of :attr:`meta`."""
        with self.lock:
            return self.meta.snapshot()

    def layers(self) -> Iterator[int]:
        """Iterate over stored layer indices, least recently used first."""
        with self.lock:
            return iter(list(self.entries))

    def __len__(self) -> int:
        """Return the number of stored layers."""
        with self.lock:
            return len(self.entries)

    def __contains__(self, layer: object) -> bool:
        """Return whether ``layer`` is stored."""
        with self.lock:
            return layer in self.entries
