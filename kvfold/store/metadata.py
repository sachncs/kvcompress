"""Compression metadata: the serialisable side of a compressed cache.

Every cell of a compressed cache carries a small record describing its
layout. The payload tensors live separately; only these records need to be
JSON-serialisable for safetensors round trips.

* :class:`LayerMeta` describes one (layer, kind) cell: the ranks and
  bit-width chosen by the compressor plus byte bookkeeping.
* :class:`Meta` is the top-level record for one cache: the list of
  :class:`LayerMeta` entries plus cache-wide settings.

Serialised dictionaries carry ``schema_version``; :meth:`Meta.from_dict`
rejects any version other than :attr:`Meta.SCHEMA_VERSION`.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar

from kvfold.core import Payload
from kvfold.errors import SerializationError

log = logging.getLogger(__name__)

__all__ = ["LayerMeta", "Meta"]


@dataclass(frozen=True, slots=True)
class LayerMeta:
    """Metadata for one (layer, key-or-value) compressed tensor.

    Attributes:
        layer: Layer index in the model.
        kind: ``"key"`` or ``"value"``.
        m: Merged head count (``batch * n_kv_heads``).
        tokens: Number of cached tokens.
        dh: Per-head feature dimension.
        r_token: Token-mode rank, or 0 when the method has none.
        r_feature: Feature-mode rank, or 0 when the method has none.
        bits: Quantisation bit-width, or 0 when the method has none.
        core_dtype: Dtype of the Tucker core, or ``None`` when not applicable.
        bytes_original: Size of the uncompressed tensor in bytes.
        bytes_compressed: Logical size of the compressed payload in bytes.
        group_id: Layer-group index supplied by the caller.
        group_size: Number of layers per group supplied by the caller.
    """

    layer: int
    kind: str
    m: int
    tokens: int
    dh: int
    r_token: int = 0
    r_feature: int = 0
    bits: int = 0
    core_dtype: str | None = None
    bytes_original: int = 0
    bytes_compressed: int = 0
    group_id: int = 0
    group_size: int = 1

    @classmethod
    def from_payload(
        cls,
        layer: int,
        kind: str,
        payload: Payload,
        *,
        group_id: int = 0,
        group_size: int = 1,
    ) -> LayerMeta:
        """Build the metadata record describing ``payload``.

        Args:
            layer: Layer index.
            kind: ``"key"`` or ``"value"``.
            payload: Payload produced by a compressor for a ``(m, T, dh)``
                tensor.
            group_id: Layer-group index.
            group_size: Number of layers per group.

        Returns:
            The metadata record. Ranks, bits and core dtype are read from
            ``payload.metadata`` when the method records them.
        """
        m, tokens, dh = payload.shape
        info = payload.metadata
        core_dtype = info.get("core_dtype")
        return cls(
            layer=layer,
            kind=kind,
            m=int(m),
            tokens=int(tokens),
            dh=int(dh),
            r_token=int(info.get("r_token", 0)),
            r_feature=int(info.get("r_feature", 0)),
            bits=int(info.get("bits", 0)),
            core_dtype=None if core_dtype is None else str(core_dtype),
            bytes_original=payload.bytes_original,
            bytes_compressed=payload.bytes_compressed,
            group_id=group_id,
            group_size=group_size,
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Original ``(m, tokens, dh)`` shape of the cell."""
        return (self.m, self.tokens, self.dh)

    @property
    def compression_ratio(self) -> float:
        """Original over compressed bytes, or 1.0 when nothing is stored."""
        if self.bytes_compressed == 0:
            return 1.0
        return self.bytes_original / self.bytes_compressed

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict.

        Returns:
            A dict with one entry per dataclass field.
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerMeta:
        """Inverse of :meth:`to_dict`.

        Args:
            data: Dict produced by :meth:`to_dict`.

        Returns:
            The reconstructed record.

        Raises:
            SerializationError: If ``data`` has unknown keys or lacks a
                required key.
        """
        fields = dataclasses.fields(cls)
        known = {f.name for f in fields}
        unknown = sorted(set(data) - known)
        if unknown:
            raise SerializationError(
                f"unknown LayerMeta keys: {unknown}",
                hint="the data was written by an incompatible kvfold version",
            )
        required = {
            f.name
            for f in fields
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        }
        missing = sorted(required - set(data))
        if missing:
            raise SerializationError(f"missing LayerMeta keys: {missing}")
        return cls(**data)


@dataclass(slots=True)
class Meta:
    """Top-level metadata for one compressed cache.

    Attributes:
        method: Compressor method name.
        dtype: Original tensor dtype, e.g. ``"torch.bfloat16"``.
        layers: Per-cell entries; the source of truth for ordering.
        layer_groups: Number of layer groups used by the allocator.
        bits_allowed: Residual bit-widths the allocator chose from.
        extras: Compressor-specific serialisable extras.
        index: ``(layer, kind) -> position in layers`` lookup, kept in sync
            by :meth:`add_layer` and :meth:`rebuild_index`.
    """

    SCHEMA_VERSION: ClassVar[int] = 2

    method: str
    dtype: str
    layers: list[LayerMeta] = field(default_factory=list)
    layer_groups: int = 1
    bits_allowed: tuple[int, ...] = (0, 2, 4, 8)
    extras: dict[str, Any] = field(default_factory=dict)
    index: dict[tuple[int, str], int] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Build the lookup index from the initial ``layers``."""
        self.rebuild_index()

    def layer(self, idx: int) -> LayerMeta:
        """Return the first entry recorded for layer ``idx``.

        Args:
            idx: Layer index.

        Returns:
            The first matching entry (normally the key cell).

        Raises:
            KeyError: If no entry matches.
        """
        for entry in self.layers:
            if entry.layer == idx:
                return entry
        raise KeyError(f"no metadata for layer {idx}")

    def add_layer(self, entry: LayerMeta) -> None:
        """Insert ``entry``, replacing any existing ``(layer, kind)`` match.

        Args:
            entry: Record to insert.
        """
        key = (entry.layer, entry.kind)
        position = self.index.get(key)
        if position is not None:
            self.layers[position] = entry
            return
        self.index[key] = len(self.layers)
        self.layers.append(entry)

    def drop_layer(self, layer: int) -> None:
        """Remove every entry for ``layer`` and resync the index.

        Args:
            layer: Layer index to drop.
        """
        self.layers = [entry for entry in self.layers if entry.layer != layer]
        self.rebuild_index()

    def clear(self) -> None:
        """Remove every entry."""
        self.layers.clear()
        self.index.clear()

    def rebuild_index(self) -> None:
        """Resync :attr:`index` after mutating :attr:`layers` directly."""
        self.index = {(entry.layer, entry.kind): i for i, entry in enumerate(self.layers)}

    def bytes_original(self) -> int:
        """Return the sum of uncompressed bytes across all entries."""
        return sum(entry.bytes_original for entry in self.layers)

    def bytes_compressed(self) -> int:
        """Return the sum of compressed bytes across all entries."""
        return sum(entry.bytes_compressed for entry in self.layers)

    def compression_ratio(self) -> float:
        """Return the aggregate ratio, or 1.0 when nothing is stored."""
        compressed = self.bytes_compressed()
        return self.bytes_original() / compressed if compressed else 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict.

        Returns:
            A dict including ``schema_version``.
        """
        return {
            "schema_version": self.SCHEMA_VERSION,
            "method": self.method,
            "dtype": self.dtype,
            "layers": [entry.to_dict() for entry in self.layers],
            "layer_groups": self.layer_groups,
            "bits_allowed": list(self.bits_allowed),
            "extras": dict(self.extras),
        }

    def snapshot(self) -> Meta:
        """Return an independent deep copy via a serialisation round trip."""
        return type(self).from_dict(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Meta:
        """Inverse of :meth:`to_dict`.

        Args:
            data: Dict produced by :meth:`to_dict`.

        Returns:
            The reconstructed metadata with a rebuilt index.

        Raises:
            SerializationError: If the schema version is not
                :attr:`SCHEMA_VERSION`, a required key is missing, or a
                layer entry is malformed.
        """
        version = data.get("schema_version")
        if version != cls.SCHEMA_VERSION:
            raise SerializationError(
                f"unsupported metadata schema version {version!r}; expected {cls.SCHEMA_VERSION}",
                hint="re-export the cache with this kvfold version",
            )
        try:
            method = data["method"]
            dtype = data["dtype"]
        except KeyError as e:
            raise SerializationError(f"metadata is missing key {e.args[0]!r}") from e
        meta = cls(
            method=str(method),
            dtype=str(dtype),
            layers=[LayerMeta.from_dict(x) for x in data.get("layers", [])],
            layer_groups=int(data.get("layer_groups", 1)),
            bits_allowed=tuple(data.get("bits_allowed", (0, 2, 4, 8))),
            extras=dict(data.get("extras", {})),
        )
        log.debug("loaded metadata method=%s cells=%d", meta.method, len(meta.layers))
        return meta
