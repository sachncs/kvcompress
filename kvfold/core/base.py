"""Compressor contract, self-registering method catalogue and payload envelope.

A :class:`Compressor` turns one layer's key/value tensors into two
:class:`Payload` envelopes and back. Every concrete compressor is a
keyword-only dataclass whose fields *are* its configuration, so there is a
single source of truth for option names, defaults and validation.

Concrete subclasses register themselves under their ``method`` name when the
class is defined (:meth:`Compressor.__init_subclass__`). The catalogue is then
reached polymorphically:

* :meth:`Compressor.create` builds a compressor from a method name and options;
* :meth:`Compressor.available` lists method names;
* :meth:`Compressor.decode` reconstructs any payload by dispatching on
  ``payload.method`` to that class's :meth:`Compressor.reconstruct`.

Payloads are self-describing: everything needed to decode them lives in
``metadata`` (serialisable scalars) and ``data`` (tensors), stamped with
:data:`FORMAT_VERSION` so stale serialised caches fail loudly.

Thread-safety: compressors keep no per-call state other than an append-only
stats history, so one instance may be shared across threads.
"""

from __future__ import annotations

import abc
import dataclasses
import enum
import logging
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from kvfold.core.sinks import Budget, Sinks
from kvfold.errors import (
    CacheValidationError,
    MethodConfigError,
    SerializationError,
    ShapeError,
    UnsupportedMethodError,
)

__all__ = ["DTYPE_BYTES", "FORMAT_VERSION", "Compressor", "Family", "Payload", "Stats"]

log = logging.getLogger(__name__)


FORMAT_VERSION = 4
"""Version of the payload layout. Bump whenever stored tensors change meaning."""


DTYPE_BYTES: dict[torch.dtype, int] = {
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.uint8: 1,
}
"""Bytes per element for every supported dtype."""


class Family(enum.Enum):
    """Algorithm family a compression method belongs to."""

    LOW_RANK = "low_rank"
    QUANTISED = "quantised"
    CAST = "cast"
    PASSTHROUGH = "passthrough"


@dataclass
class Stats:
    """Statistics about one compressor invocation.

    Attributes:
        compress_ms: wall time of the compress call.
        restore_ms: wall time of the most recent restore.
        bytes_original: size of the input tensors in bytes.
        bytes_compressed: total bytes occupied by the payloads.
        reconstruction_error: relative Frobenius error of the most recent
            reconstruction, ``None`` until measured.
        cell_count: number of (K, V) cells processed so far.
        error_bound: documented worst-case error bound, if any.
        extra: method-specific counters.
    """

    compress_ms: float = 0.0
    restore_ms: float = 0.0
    bytes_original: int = 0
    bytes_compressed: int = 0
    reconstruction_error: float | None = None
    cell_count: int = 0
    error_bound: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        """Achieved ratio ``bytes_original / bytes_compressed`` (``1.0`` if empty)."""
        if self.bytes_compressed == 0:
            return 1.0
        return self.bytes_original / self.bytes_compressed

    def to_dict(self) -> dict[str, Any]:
        """Serialise this record as a flat dict for JSON or log lines."""
        return {
            "compress_ms": self.compress_ms,
            "restore_ms": self.restore_ms,
            "bytes_original": self.bytes_original,
            "bytes_compressed": self.bytes_compressed,
            "compression_ratio": self.compression_ratio,
            "reconstruction_error": self.reconstruction_error,
            "cell_count": self.cell_count,
            "error_bound": self.error_bound,
            **self.extra,
        }


@dataclass
class Payload:
    """Self-describing envelope for one compressed tensor.

    Attributes:
        method: registered name of the compressor that produced it.
        shape: shape of the original tensor.
        dtype: dtype of the original tensor.
        metadata: serialisable scalars needed to decode (ranks, bit-widths,
            seeds, ``format_version``).
        data: tensors needed to decode. Every tensor here is counted by
            :attr:`bytes_compressed`; nothing else is.
        stats: statistics captured at compression time.
    """

    method: str
    shape: tuple[int, ...] | torch.Size
    dtype: torch.dtype
    metadata: dict[str, Any]
    data: dict[str, Any]
    stats: Stats = field(default_factory=Stats)

    @property
    def bytes_compressed(self) -> int:
        """Bytes occupied by every tensor in ``data`` (the single byte truth)."""
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self.iter_tensors(self.data)
        )

    @property
    def bytes_original(self) -> int:
        """Bytes of the original, uncompressed tensor."""
        count = 1
        for size in self.shape:
            count *= int(size)
        return count * DTYPE_BYTES.get(self.dtype, self.dtype.itemsize)

    @property
    def bytes_resident(self) -> int:
        """Allocator-visible storage bytes, counting shared storage once."""
        seen: set[tuple[str, int | None, int]] = set()
        total = 0
        for tensor in self.iter_tensors(self.data):
            storage = tensor.untyped_storage()
            key = (tensor.device.type, tensor.device.index, storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        return total

    @property
    def format_version(self) -> int:
        """Payload layout version recorded at compression time (``0`` if absent)."""
        return int(self.metadata.get("format_version", 0))

    @staticmethod
    def iter_tensors(value: object) -> list[torch.Tensor]:
        """Flatten nested dicts, lists and tuples into the tensors they contain."""
        if isinstance(value, torch.Tensor):
            return [value]
        if isinstance(value, dict):
            return [tensor for item in value.values() for tensor in Payload.iter_tensors(item)]
        if isinstance(value, (list, tuple)):
            return [tensor for item in value for tensor in Payload.iter_tensors(item)]
        return []


@dataclass(kw_only=True)
class Compressor(abc.ABC):
    """Abstract base for every KV cache compressor.

    Subclasses are keyword-only dataclasses. Declaring ``method`` on a
    concrete subclass registers it; ``family`` classifies it.

    Subclasses implement :meth:`encode` (one tensor to one payload) and
    :meth:`reconstruct` (one payload back to a tensor). :meth:`compress` and
    :meth:`restore` apply them to a key/value pair; compressors that allocate
    jointly across K and V, or that aim at a ratio, override
    :meth:`encode_pair`.

    :meth:`compress` stores attention-sink tokens exactly (see
    :mod:`kvfold.core.sinks`) and encodes only the rest; decoding scatters
    them back, so subclasses never see them.

    Attributes:
        sinks: store exactly every token whose value norm in some head is
            below this fraction of that head's median value norm; ``None``
            stores none. Methods with :attr:`relative_precision` ignore it.
    """

    method: ClassVar[str]
    family: ClassVar[Family]
    requires_gpu: ClassVar[bool] = False
    relative_precision: ClassVar[bool] = False
    """``True`` for codes whose precision is relative to each element (float
    formats, pass-through): they keep sink tokens accurate, so :attr:`sinks`
    does not apply."""
    catalogue: ClassVar[dict[str, type[Compressor]]] = {}

    sinks: float | None = 0.2
    stats_history: list[Stats] = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the options every compressor shares.

        Raises:
            MethodConfigError: if ``sinks`` is not ``None`` or in ``(0, 1)``.
        """
        if self.sinks is not None and not 0.0 < self.sinks < 1.0:
            raise MethodConfigError(
                self.method, "sinks", f"must be in (0, 1) or None; got {self.sinks}"
            )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register concrete subclasses that declare their own ``method``."""
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("method")
        if name is None:
            return
        existing = Compressor.catalogue.get(name)
        if existing is not None and existing.__qualname__ != cls.__qualname__:
            raise TypeError(f"method {name!r} is already registered to {existing.__name__}")
        Compressor.catalogue[name] = cls
        log.debug("registered compressor %s as %r", cls.__name__, name)

    # ------------------------------------------------------------------
    # Catalogue
    # ------------------------------------------------------------------

    @classmethod
    def available(cls) -> tuple[str, ...]:
        """Return every registered method name in registration order."""
        return tuple(Compressor.catalogue)

    @classmethod
    def resolve(cls, method: str) -> type[Compressor]:
        """Return the class registered under ``method``.

        Raises:
            UnsupportedMethodError: if no class is registered under ``method``.
        """
        if method not in Compressor.catalogue:
            raise UnsupportedMethodError(method=method, supported=cls.available())
        return Compressor.catalogue[method]

    @classmethod
    def options(cls, method: str | None = None) -> dict[str, dataclasses.Field[Any]]:
        """Return the configurable fields of ``method`` (or of ``cls`` when omitted)."""
        target = cls.resolve(method) if method is not None else cls
        return {item.name: item for item in dataclasses.fields(target) if item.init}

    @classmethod
    def create(cls, method: str, **options: Any) -> Compressor:
        """Build a configured compressor from its method name.

        Args:
            method: registered method name, e.g. ``"jolt"`` or ``"int4"``.
            **options: values for the method's dataclass fields.

        Returns:
            A configured compressor instance.

        Raises:
            UnsupportedMethodError: if ``method`` is not registered.
            MethodConfigError: if an option name is unknown or a value is invalid.
        """
        target = cls.resolve(method)
        valid = cls.options(method)
        unknown = sorted(set(options) - set(valid))
        if unknown:
            raise MethodConfigError(
                method, ",".join(unknown), f"unknown field(s); valid: {sorted(valid)}"
            )
        compressor = target(**options)
        log.info("created %s compressor with options %s", method, options)
        return compressor

    @classmethod
    def decode(cls, payload: Payload) -> torch.Tensor:
        """Reconstruct any payload by dispatching on ``payload.method``.

        Uses a default-configured instance of the payload's method: payloads
        record everything decoding needs, so no options are required.

        Raises:
            SerializationError: if the payload layout version is not current.
            UnsupportedMethodError: if ``payload.method`` is not registered.
        """
        cls.check_version(payload)
        return cls.resolve(payload.method)().rebuild(payload)

    @staticmethod
    def check_version(payload: Payload) -> None:
        """Reject payloads written with another layout version.

        Raises:
            SerializationError: if ``payload.format_version`` is not current.
        """
        if payload.format_version != FORMAT_VERSION:
            raise SerializationError(
                f"payload format version {payload.format_version} is not supported "
                f"(expected {FORMAT_VERSION}) for method {payload.method!r}",
                hint="recompress the cache with the current kvfold version",
            )

    # ------------------------------------------------------------------
    # Contract
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """Rebuild one tensor from a payload produced by this method.

        Args:
            payload: a current-format payload whose ``method`` is this
                compressor's.

        Returns:
            The reconstructed tensor in the payload's shape and dtype.
        """

    @abc.abstractmethod
    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Compress one tensor of shape ``(m, T, dh)``.

        Args:
            x: tensor to compress.
            kind: ``"key"`` or ``"value"``; used to derive independent seeds.
        """

    def compress(self, key: torch.Tensor, value: torch.Tensor) -> tuple[Payload, Payload]:
        """Compress a key/value pair into two payloads, keeping sink tokens exact."""
        self.validate(key, value)
        started = time.perf_counter()
        threshold = None if self.relative_precision else self.sinks
        found = Sinks.find(value, threshold)
        budget = Budget(
            original=2 * key.numel() * key.element_size(),
            reserved=found.bytes(key) + found.bytes(value),
        )
        key_payload, value_payload = self.encode_pair(found.rest(key), found.rest(value), budget)
        key_payload = found.attach(key_payload, key)
        value_payload = found.attach(value_payload, value)
        stats = self.record(
            key,
            key_payload,
            value_payload,
            sinks=found.count,
            **self.details(key_payload, value_payload),
        )
        stats.compress_ms = (time.perf_counter() - started) * 1000
        return key_payload, value_payload

    def encode_pair(
        self, key: torch.Tensor, value: torch.Tensor, budget: Budget
    ) -> tuple[Payload, Payload]:
        """Encode the non-sink tokens of a key/value pair.

        Args:
            key: keys without sink tokens, shape ``(m, T - n, dh)``.
            value: values without sink tokens, same shape.
            budget: bytes of the full pair and those the sinks use; methods
                that aim at a ratio spend the rest so the pair meets it.
                Fixed-rate methods ignore it.
        """
        del budget  # fixed-rate methods have no ratio to aim at
        return self.encode(key, "key"), self.encode(value, "value")

    def details(self, key_payload: Payload, value_payload: Payload) -> dict[str, Any]:
        """Method-specific fields recorded with each compress call."""
        del key_payload, value_payload  # most methods record nothing extra
        return {}

    def restore(
        self, key_payload: Payload, value_payload: Payload
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse of :meth:`compress`, reusing this instance's state (e.g. caches).

        Raises:
            SerializationError: if a payload layout version is not current.
            UnsupportedMethodError: if a payload's method is not registered.
        """
        return self.decode_own(key_payload), self.decode_own(value_payload)

    def decode_own(self, payload: Payload) -> torch.Tensor:
        """Decode with this instance when it produced ``payload``'s method, else :meth:`decode`.

        Raises:
            SerializationError: if the payload layout version is not current.
            UnsupportedMethodError: if ``payload.method`` is not registered.
        """
        if payload.method != self.method:
            return self.decode(payload)
        self.check_version(payload)
        return self.rebuild(payload)

    def rebuild(self, payload: Payload) -> torch.Tensor:
        """Reconstruct a current-format payload, scattering its sink rows back."""
        inner, found, rows = Sinks.detach(payload)
        rest = self.reconstruct(inner)
        if rows is None:
            return rest
        return found.merge(rest, rows, tuple(payload.shape))

    # ------------------------------------------------------------------
    # Helpers shared by subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def validate(key: torch.Tensor, value: torch.Tensor) -> None:
        """Check the shared input contract: equal shapes, 3-D, no empty axis.

        Raises:
            CacheValidationError: if ``key`` and ``value`` shapes differ.
            ShapeError: if the tensors are not 3-D or contain an empty axis.
        """
        if key.shape != value.shape:
            raise CacheValidationError(
                layer=-1, expected=tuple(key.shape), actual=tuple(value.shape)
            )
        if key.dim() != 3:
            raise ShapeError(
                f"expected 3-D tensor (m, T, dh); got {key.dim()}-D with shape {tuple(key.shape)}",
                hint="KV tensors must be (heads, length, head_dim)",
            )
        if any(int(size) == 0 for size in key.shape):
            raise ShapeError(
                f"KV tensors cannot contain a zero-length dimension: {tuple(key.shape)}",
                hint="provide at least one head, token, and feature element",
            )

    def package(
        self, x: torch.Tensor, metadata: dict[str, Any], data: dict[str, torch.Tensor]
    ) -> Payload:
        """Wrap encoded tensors in a versioned :class:`Payload` for ``x``."""
        payload = Payload(
            method=self.method,
            shape=tuple(x.shape),
            dtype=x.dtype,
            metadata={"format_version": FORMAT_VERSION, **metadata},
            data=data,
        )
        payload.stats = Stats(
            bytes_original=payload.bytes_original, bytes_compressed=payload.bytes_compressed
        )
        return payload

    def record(self, key: torch.Tensor, *payloads: Payload, **extra: Any) -> Stats:
        """Append a stats record for one compress call and log it."""
        stats = Stats(
            bytes_original=sum(payload.bytes_original for payload in payloads),
            bytes_compressed=sum(payload.bytes_compressed for payload in payloads),
            cell_count=len(self.stats_history) + 1,
            extra=extra,
        )
        self.stats_history.append(stats)
        log.debug(
            "%s compressed shape=%s ratio=%.3f %s",
            self.method,
            tuple(key.shape),
            stats.compression_ratio,
            extra,
        )
        return stats

    def history(self) -> list[Stats]:
        """Return the per-call stats records."""
        return list(self.stats_history)

    def clear_history(self) -> None:
        """Drop the per-call stats records."""
        self.stats_history.clear()
