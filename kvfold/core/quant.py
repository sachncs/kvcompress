"""Uniform integer quantisation with exact byte accounting.

:class:`IntQuantizer` maps a floating-point tensor to ``bits``-wide codes
along its last axis, with one scale per channel, per group, or per tensor.

* **Symmetric** quantisation is *mid-rise*: the ``2^bits`` reconstruction
  levels are ``(k + 0.5) · s`` for ``k ∈ [-2^(bits-1), 2^(bits-1) - 1]``,
  so every level is used and 2-bit codes get four levels instead of three.
  No zero-point is stored.
* **Asymmetric** quantisation stores a float offset per scale and uses
  levels ``offset + k · s`` for ``k ∈ [0, 2^bits - 1]``.
* For ``bits <= 4`` the quantiser searches a grid of clipping ratios per
  scale group and keeps the one with the smallest squared error. Absmax
  scaling wastes most of a 2-bit budget on rare outliers; clipping roughly
  halves 2-bit error on Gaussian data.

:class:`BitPacker` packs codes into ``uint8`` along the last axis, and
:meth:`IntQuantizer.stored_bytes` returns exactly the bytes a
:class:`QuantizedTensor` occupies, which the allocator's cost model relies on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import ClassVar

import torch

__all__ = ["BitPacker", "IntQuantizer", "QuantizedTensor", "ScaleLayout"]


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BitPacker:
    """Packs unsigned ``bits``-wide codes into ``uint8`` along the last axis.

    Attributes:
        bits: code width; one of 2, 4 or 8.
    """

    bits: int

    def __post_init__(self) -> None:
        """Validate the code width."""
        if self.bits not in (2, 4, 8):
            raise ValueError(f"bits must be 2, 4 or 8; got {self.bits}")

    @property
    def per_byte(self) -> int:
        """Number of codes stored in one byte."""
        return 8 // self.bits

    def packed_length(self, length: int) -> int:
        """Bytes needed to pack ``length`` codes."""
        return -(-length * self.bits // 8)

    def pack(self, codes: torch.Tensor) -> torch.Tensor:
        """Pack integer codes in ``[0, 2^bits)`` into ``uint8``.

        Args:
            codes: integer tensor; the last axis is packed.

        Returns:
            ``uint8`` tensor whose last axis has :meth:`packed_length` entries.
        """
        unsigned = codes.to(torch.uint8)
        if self.bits == 8:
            return unsigned.contiguous()
        length = unsigned.shape[-1]
        padding = self.packed_length(length) * self.per_byte - length
        if padding:
            pad = unsigned.new_zeros(*unsigned.shape[:-1], padding)
            unsigned = torch.cat([unsigned, pad], dim=-1)
        grouped = unsigned.reshape(*unsigned.shape[:-1], -1, self.per_byte)
        packed = torch.zeros(grouped.shape[:-1], dtype=torch.uint8, device=codes.device)
        for slot in range(self.per_byte):
            shift = self.bits * (self.per_byte - 1 - slot)
            packed |= grouped[..., slot] << shift
        return packed

    def unpack(self, packed: torch.Tensor, length: int) -> torch.Tensor:
        """Inverse of :meth:`pack`; returns ``int64`` codes with ``length`` entries."""
        if self.bits == 8:
            return packed.to(torch.int64)
        mask = (1 << self.bits) - 1
        slots = [
            (packed >> (self.bits * (self.per_byte - 1 - slot))) & mask
            for slot in range(self.per_byte)
        ]
        codes = torch.stack(slots, dim=-1).reshape(*packed.shape[:-1], -1)
        return codes[..., :length].to(torch.int64)


@dataclass(frozen=True)
class ScaleLayout:
    """Which elements of a ``(rows, channels)`` view share one scale.

    Attributes:
        per_channel: one scale per channel (column) if ``True``.
        group_size: when not per-channel, one scale per contiguous group of
            this many channels within each row; ``None`` means one scale for
            the whole tensor.
    """

    per_channel: bool = True
    group_size: int | None = None

    def __post_init__(self) -> None:
        """Validate the group size."""
        if self.group_size is not None and self.group_size <= 0:
            raise ValueError(f"group_size must be positive; got {self.group_size}")

    def count(self, rows: int, columns: int) -> int:
        """Number of scales for a ``(rows, columns)`` input."""
        if self.per_channel:
            return columns
        if self.group_size is not None:
            return rows * (columns // self.group_size)
        return 1

    def blocks(self, flat: torch.Tensor) -> torch.Tensor:
        """View ``flat`` so each scale group occupies the reduced dimensions.

        Raises:
            ValueError: if ``group_size`` does not divide the channel count.
        """
        if self.per_channel or self.group_size is None:
            return flat
        rows, columns = flat.shape
        if columns % self.group_size != 0:
            raise ValueError(f"last dim {columns} not divisible by group_size {self.group_size}")
        return flat.reshape(rows, columns // self.group_size, self.group_size)

    def reduce_dims(self, blocks: torch.Tensor) -> tuple[int, ...]:
        """Dimensions of ``blocks`` that share one scale."""
        if self.per_channel:
            return (0,)
        if self.group_size is not None:
            return (blocks.dim() - 1,)
        return tuple(range(blocks.dim()))


@dataclass(frozen=True)
class QuantizedTensor:
    """Codes and scales produced by :meth:`IntQuantizer.quantize`.

    Attributes:
        codes: packed ``uint8`` codes, shape ``(rows, packed_length)``.
        scale: float32 step sizes with the quantiser's broadcast layout.
        offset: float32 offsets (asymmetric) or an empty tensor (symmetric).
        length: number of channels before packing.
    """

    codes: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    length: int

    def tensors(self, prefix: str = "") -> dict[str, torch.Tensor]:
        """Payload tensors ``{prefix}codes``, ``{prefix}scale`` and, if any, ``{prefix}offset``.

        Args:
            prefix: name prefix, so several quantised tensors can share a payload.

        Returns:
            The tensors to store; a symmetric quantiser's empty offset is omitted.
        """
        stored = {f"{prefix}codes": self.codes, f"{prefix}scale": self.scale}
        if self.offset.numel() > 0:
            stored[f"{prefix}offset"] = self.offset
        return stored

    @classmethod
    def from_tensors(
        cls, data: dict[str, torch.Tensor], length: int, prefix: str = ""
    ) -> QuantizedTensor:
        """Inverse of :meth:`tensors`.

        Args:
            data: payload tensors.
            length: number of channels before packing.
            prefix: the prefix :meth:`tensors` was called with.

        Returns:
            The quantised tensor; a missing offset becomes an empty one.
        """
        codes = data[f"{prefix}codes"]
        empty = codes.new_zeros(0, dtype=torch.float32)
        return cls(
            codes=codes,
            scale=data[f"{prefix}scale"],
            offset=data.get(f"{prefix}offset", empty),
            length=length,
        )


@dataclass(frozen=True)
class IntQuantizer:
    """Uniform ``bits``-wide quantiser over the last axis of a 2-D view.

    Attributes:
        bits: code width; one of 2, 4 or 8.
        symmetric: mid-rise symmetric levels if ``True``; asymmetric otherwise.
        per_channel: one scale per channel (column) if ``True``.
        group_size: when not per-channel, one scale per contiguous group of
            this many channels within each row; ``None`` means one scale for
            the whole tensor.
        clip_search: search clipping ratios for ``bits <= 4``.
    """

    bits: int
    symmetric: bool = True
    per_channel: bool = True
    group_size: int | None = None
    clip_search: bool = True
    packer: BitPacker = field(init=False, repr=False, compare=False)
    layout: ScaleLayout = field(init=False, repr=False, compare=False)

    clip_ratios: ClassVar[tuple[float, ...]] = (
        1.0,
        0.9,
        0.8,
        0.7,
        0.6,
        0.55,
        0.5,
        0.45,
        0.4,
        0.35,
        0.3,
        0.25,
        0.2,
    )

    def __post_init__(self) -> None:
        """Validate options and build the bit packer."""
        object.__setattr__(self, "packer", BitPacker(self.bits))
        object.__setattr__(self, "layout", ScaleLayout(self.per_channel, self.group_size))

    @property
    def levels(self) -> int:
        """Number of reconstruction levels, ``2^bits``."""
        return 1 << self.bits

    # ------------------------------------------------------------------
    # Byte accounting
    # ------------------------------------------------------------------

    def stored_bytes(self, rows: int, columns: int) -> int:
        """Exact bytes of the :class:`QuantizedTensor` for a ``(rows, columns)`` input."""
        scales = self.layout.count(rows, columns)
        offsets = 0 if self.symmetric else scales
        return rows * self.packer.packed_length(columns) + 4 * (scales + offsets)

    # ------------------------------------------------------------------
    # Quantise / dequantise
    # ------------------------------------------------------------------

    def quantize(self, x: torch.Tensor) -> QuantizedTensor:
        """Quantise ``x``, treating its last axis as channels.

        Args:
            x: floating-point tensor; flattened to ``(rows, channels)``.

        Returns:
            The packed codes and scales.

        Raises:
            ValueError: if ``group_size`` does not divide the channel count.
        """
        flat = x.reshape(-1, x.shape[-1]).to(torch.float32)
        blocks = self.layout.blocks(flat)
        reduce_dims = self.layout.reduce_dims(blocks)
        low = blocks.amin(dim=reduce_dims, keepdim=True)
        high = blocks.amax(dim=reduce_dims, keepdim=True)
        scale, offset = self.fit(blocks, low, high, reduce_dims)
        codes = self.encode_codes(blocks, scale, offset).reshape(flat.shape)
        log.debug(
            "quantised %s to int%d symmetric=%s scales=%d",
            tuple(flat.shape),
            self.bits,
            self.symmetric,
            scale.numel(),
        )
        return QuantizedTensor(
            codes=self.packer.pack(codes),
            scale=scale.contiguous(),
            offset=offset.contiguous() if not self.symmetric else flat.new_zeros(0),
            length=int(flat.shape[-1]),
        )

    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:
        """Return the float32 ``(rows, channels)`` reconstruction of ``quantized``."""
        codes = self.packer.unpack(quantized.codes, quantized.length).to(torch.float32)
        blocks = self.layout.blocks(codes)
        scale = quantized.scale.to(blocks.device)
        offset = quantized.offset.to(blocks.device)
        return self.decode_codes(blocks, scale, offset).reshape(codes.shape)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def step(self, low: torch.Tensor, high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale and offset covering ``[low, high]`` with this quantiser's levels."""
        if self.symmetric:
            bound = torch.maximum(low.abs(), high.abs()).clamp(min=1e-12)
            return bound / (self.levels / 2), torch.zeros_like(bound)
        span = (high - low).clamp(min=1e-12)
        return span / (self.levels - 1), low

    def encode_codes(
        self, blocks: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        """Map values to unsigned codes in ``[0, 2^bits)``."""
        if self.symmetric:
            signed = torch.floor(blocks / scale).clamp(-self.levels / 2, self.levels / 2 - 1)
            return (signed + self.levels / 2).to(torch.int64)
        return torch.round((blocks - offset) / scale).clamp(0, self.levels - 1).to(torch.int64)

    def decode_codes(
        self, codes: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        """Map unsigned codes back to values (inverse of :meth:`encode_codes`)."""
        if self.symmetric:
            return (codes - self.levels / 2 + 0.5) * scale
        return offset + codes * scale

    def fit(
        self,
        blocks: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        reduce_dims: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose scale and offset, searching clip ratios when ``bits <= 4``."""
        if not self.clip_search or self.bits > 4:
            return self.step(low, high)
        centre = (low + high) / 2
        best_scale, best_offset = self.step(low, high)
        best_error = self.squared_error(blocks, best_scale, best_offset, reduce_dims)
        for ratio in self.clip_ratios[1:]:
            if self.symmetric:
                scale, offset = self.step(low * ratio, high * ratio)
            else:
                scale, offset = self.step(
                    centre + (low - centre) * ratio, centre + (high - centre) * ratio
                )
            error = self.squared_error(blocks, scale, offset, reduce_dims)
            better = error < best_error
            best_scale = torch.where(better, scale, best_scale)
            best_offset = torch.where(better, offset, best_offset)
            best_error = torch.minimum(error, best_error)
        return best_scale, best_offset

    def squared_error(
        self,
        blocks: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        reduce_dims: tuple[int, ...],
    ) -> torch.Tensor:
        """Per-scale-group squared reconstruction error for one candidate."""
        restored = self.decode_codes(self.encode_codes(blocks, scale, offset), scale, offset)
        return ((blocks - restored) ** 2).sum(dim=reduce_dims, keepdim=True)
