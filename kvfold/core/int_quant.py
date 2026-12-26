"""Integer quantisation baselines: ``int2``, ``int4`` and ``int8``.

Each width is its own registered subclass of :class:`IntQuant`; the shared
behaviour delegates to :class:`~kvfold.core.quant.IntQuantizer`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload
from kvfold.core.quant import IntQuantizer, QuantizedTensor

__all__ = ["Int2", "Int4", "Int8", "IntQuant"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class IntQuant(Compressor):
    """Uniform integer quantisation of every element along the last axis.

    Attributes:
        symmetric: mid-rise symmetric levels if ``True``.
        per_channel: one scale per channel if ``True``.
        group_size: per-row group size when not per-channel.
    """

    family: ClassVar[Family] = Family.QUANTISED
    bits: ClassVar[int]

    symmetric: bool = True
    per_channel: bool = True
    group_size: int | None = None

    def __post_init__(self) -> None:
        """Reject invalid scale layouts at construction rather than at encode time."""
        if self.per_channel and self.group_size is not None:
            raise ValueError("per_channel=True and group_size are mutually exclusive")
        if self.group_size is not None and self.group_size <= 0:
            raise ValueError(f"group_size must be positive; got {self.group_size}")

    @property
    def quantizer(self) -> IntQuantizer:
        """The configured quantiser."""
        return IntQuantizer(
            bits=self.bits,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
            group_size=self.group_size,
        )

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Quantise ``x`` and wrap codes and scales in a payload."""
        quantized = self.quantizer.quantize(x)
        data = {"codes": quantized.codes, "scale": quantized.scale}
        if not self.symmetric:
            data["offset"] = quantized.offset
        log.debug("int%d %s shape=%s", self.bits, kind, tuple(x.shape))
        return self.package(
            x,
            {
                "bits": self.bits,
                "symmetric": self.symmetric,
                "per_channel": self.per_channel,
                "group_size": self.group_size,
            },
            data,
        )

    @classmethod
    def reconstruct(cls, payload: Payload) -> torch.Tensor:
        """Dequantise using the settings recorded in the payload."""
        meta = payload.metadata
        quantizer = IntQuantizer(
            bits=int(meta["bits"]),
            symmetric=bool(meta["symmetric"]),
            per_channel=bool(meta["per_channel"]),
            group_size=meta["group_size"],
        )
        codes = payload.data["codes"]
        quantized = QuantizedTensor(
            codes=codes,
            scale=payload.data["scale"],
            offset=payload.data.get("offset", codes.new_zeros(0, dtype=torch.float32)),
            length=int(payload.shape[-1]),
        )
        return quantizer.dequantize(quantized).reshape(tuple(payload.shape)).to(payload.dtype)


@dataclass(kw_only=True)
class Int2(IntQuant):
    """Two-bit integer quantisation (four levels)."""

    method: ClassVar[str] = "int2"
    bits: ClassVar[int] = 2


@dataclass(kw_only=True)
class Int4(IntQuant):
    """Four-bit integer quantisation."""

    method: ClassVar[str] = "int4"
    bits: ClassVar[int] = 4


@dataclass(kw_only=True)
class Int8(IntQuant):
    """Eight-bit integer quantisation."""

    method: ClassVar[str] = "int8"
    bits: ClassVar[int] = 8
