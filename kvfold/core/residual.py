"""Rotated, quantised residual codec for JoLT.

After partial Tucker truncation the residual ``R = X - X̂`` still carries
energy the low-rank factors missed. :class:`ResidualCodec` stores it cheaply:

1. flatten ``R`` to ``(m·T, dh)`` feature vectors;
2. rotate every vector by a seeded orthogonal matrix ``Π`` (only the seed is
   stored); rotation spreads outlier channels so a uniform quantiser fits;
3. quantise the rotated vectors with :class:`~kvfold.core.quant.IntQuantizer`;
4. decode by dequantising and applying ``Πᵀ``, which is the exact inverse.

The codec writes its tensors into the payload ``data`` under ``residual_*``
keys and its settings into ``metadata``, and :meth:`ResidualCodec.stored_bytes`
equals the bytes it writes, so the allocator's cost model is exact.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from kvfold.core.jl import Distribution, ProjectionCache
from kvfold.core.quant import IntQuantizer, QuantizedTensor

__all__ = ["ResidualCodec"]


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResidualCodec:
    """Encode and decode a (by default rotated) quantised residual.

    Rotation spreads a spiky residual's energy evenly over channels, which
    usually lowers quantisation error. It hurts tensors whose channels have
    very different scales, which per-channel scales already handle (Llama
    keys after RoPE), so it can be switched off; :class:`~kvfold.core.jolt.Jolt`
    measures both per cell.

    Attributes:
        bits: code width; one of 2, 4 or 8.
        seed: rotation seed; stored in metadata, the matrix is regenerated.
        distribution: sampling law of the rotation.
        symmetric: symmetric (mid-rise) or asymmetric quantisation.
        per_channel: one scale per rotated channel.
        group_size: per-row group size when not per-channel.
        rotate: rotate before quantising; recorded in metadata.
        projections: cache the rotation is drawn from; share one across
            codecs (as :class:`~kvfold.core.jolt.Jolt` does) to build each
            rotation once.
    """

    bits: int
    seed: int
    distribution: Distribution = "gaussian"
    symmetric: bool = True
    per_channel: bool = True
    group_size: int | None = None
    rotate: bool = True
    prefix: ClassVar[str] = "residual_"
    projections: ProjectionCache = field(
        default_factory=lambda: ProjectionCache(capacity=4), compare=False, repr=False
    )

    @property
    def quantizer(self) -> IntQuantizer:
        """The quantiser applied to rotated residual vectors."""
        return IntQuantizer(
            bits=self.bits,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
            group_size=self.group_size,
        )

    @classmethod
    def from_metadata(
        cls, metadata: dict[str, Any], projections: ProjectionCache | None = None
    ) -> ResidualCodec | None:
        """Rebuild the codec recorded in payload ``metadata`` (``None`` if no residual).

        Args:
            metadata: payload metadata written by :meth:`metadata`.
            projections: cache to draw the rotation from; a private one when
                ``None``.

        Returns:
            The codec, or ``None`` when the payload has no residual.
        """
        bits = int(metadata.get("residual_bits", 0))
        if bits == 0:
            return None
        group_size = metadata.get("residual_group_size")
        return cls(
            bits=bits,
            seed=int(metadata["residual_seed"]),
            distribution=metadata["residual_distribution"],
            symmetric=bool(metadata["residual_symmetric"]),
            per_channel=bool(metadata["residual_per_channel"]),
            group_size=None if group_size is None else int(group_size),
            rotate=bool(metadata["residual_rotate"]),
            projections=projections or ProjectionCache(capacity=4),
        )

    def metadata(self) -> dict[str, Any]:
        """Serialisable settings needed to decode."""
        return {
            "residual_bits": self.bits,
            "residual_seed": self.seed,
            "residual_distribution": self.distribution,
            "residual_symmetric": self.symmetric,
            "residual_per_channel": self.per_channel,
            "residual_group_size": self.group_size,
            "residual_rotate": self.rotate,
        }

    def stored_bytes(self, shape: tuple[int, int, int]) -> int:
        """Exact bytes :meth:`encode` writes for a residual of ``shape``."""
        m, tokens, features = shape
        return self.quantizer.stored_bytes(m * tokens, features)

    def rotation(self, features: int, device: torch.device) -> torch.Tensor:
        """Return the cached orthogonal ``(features, features)`` rotation."""
        projection = self.projections.get_or_build(
            features,
            features,
            distribution=self.distribution,
            seed=self.seed,
            device=device,
            dtype=torch.float32,
        )
        return projection.matrix

    def encode(self, residual: torch.Tensor) -> dict[str, torch.Tensor]:
        """Rotate and quantise ``residual`` of shape ``(m, T, dh)``.

        Returns:
            Payload tensors keyed ``residual_codes``, ``residual_scale`` and,
            for asymmetric codecs, ``residual_offset``.
        """
        features = int(residual.shape[-1])
        flat = residual.reshape(-1, features).to(torch.float32)
        rotated = flat @ self.rotation(features, flat.device).t() if self.rotate else flat
        quantized = self.quantizer.quantize(rotated)
        log.debug(
            "encoded residual shape=%s bits=%d bytes=%d",
            tuple(residual.shape),
            self.bits,
            self.stored_bytes((residual.shape[0], residual.shape[1], residual.shape[2])),
        )
        return quantized.tensors(self.prefix)

    def decode(self, data: dict[str, torch.Tensor], shape: tuple[int, int, int]) -> torch.Tensor:
        """Inverse of :meth:`encode`; returns a float32 tensor of ``shape``."""
        features = int(shape[-1])
        quantized = QuantizedTensor.from_tensors(data, features, self.prefix)
        rotated = self.quantizer.dequantize(quantized)
        if self.rotate:
            rotated = rotated @ self.rotation(features, rotated.device)
        return rotated.reshape(shape)
