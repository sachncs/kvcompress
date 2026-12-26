"""Storage port shared by compressed-cache backends.

:class:`~kvfold.store.compress.Cache` and :class:`~kvfold.store.manager.Pool`
both implement :class:`CacheBackend`; ``Pool`` accepts any implementer as its
backend, which makes bounded, persistent, remote and test-double stores
explicit extension points.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol

import torch

from kvfold.core import Payload
from kvfold.store.metadata import Meta

__all__ = ["CacheBackend"]


class CacheBackend(Protocol):
    """Contract of a layer-indexed compressed KV store."""

    def store(
        self,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        group_id: int = 0,
        group_size: int = 1,
    ) -> None:
        """Compress and store one layer's key/value tensors."""

    def retrieve(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct one layer's key/value tensors."""

    def payload(self, layer: int, kind: str) -> Payload:
        """Return the raw payload of one ``(layer, kind)`` cell."""

    def clear(self) -> None:
        """Remove all stored layers."""

    def evict_layer(self, layer: int) -> None:
        """Remove one layer; a no-op when absent."""

    def memory_used(self) -> int:
        """Return logical compressed payload bytes."""

    def memory_original(self) -> int:
        """Return original uncompressed bytes."""

    def memory_resident(self) -> int:
        """Return resident tensor-storage bytes."""

    def compression_ratio(self) -> float:
        """Return original bytes divided by compressed bytes."""

    def stats(self) -> dict[str, Any]:
        """Return aggregate backend metrics."""

    def metadata(self) -> Meta:
        """Return an independent metadata snapshot."""

    def layers(self) -> Iterator[int]:
        """Iterate over stored layer indices."""

    def __len__(self) -> int:
        """Return the number of stored layers."""

    def __contains__(self, layer: object) -> bool:
        """Return whether a layer is stored."""
