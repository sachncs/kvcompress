"""FP8 (E4M3 / E5M2) quantisation with per-channel, per-group or per-tensor scales.

Values are scaled so the largest magnitude in each scale group maps to the
format's maximum finite value, cast to the FP8 dtype, and stored by
*reinterpreting* the FP8 bits as ``uint8`` (a bitcast). An earlier revision
converted FP8 values to ``uint8`` numerically, which discarded signs and
fractions and produced relative errors above 1.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch

from kvfold.core.base import Compressor, Family, Payload
from kvfold.core.quant import QuantizedTensor, ScaleLayout
from kvfold.errors import DeviceError, DTypeError, MethodConfigError

__all__ = ["Float8", "Float8Format"]

log = logging.getLogger(__name__)


class Float8Format(enum.Enum):
    """Supported FP8 formats."""

    E4M3 = "e4m3"
    E5M2 = "e5m2"

    @property
    def dtype(self) -> torch.dtype:
        """The torch dtype implementing this format."""
        name = "float8_e4m3fn" if self is Float8Format.E4M3 else "float8_e5m2"
        dtype: torch.dtype | None = getattr(torch, name, None)
        if dtype is None:
            raise DTypeError(
                f"torch.{name} is not available in this torch build",
                hint="upgrade to torch >= 2.5 or use method='bf16'",
            )
        return dtype

    @property
    def max(self) -> float:
        """Largest finite magnitude representable in this format."""
        return float(torch.finfo(self.dtype).max)


@dataclass(kw_only=True)
class Float8(Compressor):
    """Scaled FP8 quantisation.

    Attributes:
        variant: ``"e4m3"`` (more precision) or ``"e5m2"`` (more range).
        per_channel: one scale per channel if ``True``.
        group_size: per-row group size when not per-channel.
    """

    method: ClassVar[str] = "fp8"
    family: ClassVar[Family] = Family.QUANTISED
    relative_precision: ClassVar[bool] = True

    variant: Literal["e4m3", "e5m2"] = "e4m3"
    per_channel: bool = True
    group_size: int | None = None

    def __post_init__(self) -> None:
        """Validate the variant and scale layout."""
        super().__post_init__()
        if self.per_channel and self.group_size is not None:
            raise MethodConfigError(
                self.method,
                "per_channel,group_size",
                "per_channel=True and group_size are mutually exclusive",
            )
        variants = [variant.value for variant in Float8Format]
        if self.variant not in variants:
            raise MethodConfigError(
                self.method, "variant", f"must be one of {variants}; got {self.variant!r}"
            )

    @property
    def layout(self) -> ScaleLayout:
        """Which elements share a scale."""
        return ScaleLayout(self.per_channel, self.group_size)

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Scale, cast to FP8 and bitcast to ``uint8``.

        Raises:
            DTypeError: if ``x`` is not floating point.
            DeviceError: if ``x`` lives on Apple MPS, which lacks FP8 support.
        """
        if not x.is_floating_point():
            raise DTypeError(
                f"Float8 expects floating-point input; got dtype {x.dtype}",
                hint="cast to float32 or float16 before compress()",
            )
        if x.device.type == "mps":
            raise DeviceError(
                "Float8 is not supported on Apple MPS",
                hint="compress on CPU or CUDA, or use method='bf16'",
            )
        fmt = Float8Format(self.variant)
        flat = x.reshape(-1, x.shape[-1]).to(torch.float32)
        blocks = self.layout.blocks(flat)
        amax = blocks.abs().amax(dim=self.layout.reduce_dims(blocks), keepdim=True)
        scale = (amax.clamp(min=1e-12) / fmt.max).to(torch.float32)
        codes = (blocks / scale).to(fmt.dtype).view(torch.uint8).reshape(flat.shape)
        log.debug("fp8-%s %s shape=%s", self.variant, kind, tuple(x.shape))
        return self.package(
            x,
            {
                "variant": self.variant,
                "per_channel": self.per_channel,
                "group_size": self.group_size,
            },
            QuantizedTensor(
                codes=codes.contiguous(),
                scale=scale.contiguous(),
                offset=scale.new_zeros(0),
                length=int(x.shape[-1]),
            ).tensors(),
        )

    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """Bitcast back to FP8, upcast and rescale."""
        meta = payload.metadata
        fmt = Float8Format(meta["variant"])
        layout = ScaleLayout(bool(meta["per_channel"]), meta["group_size"])
        quantized = QuantizedTensor.from_tensors(payload.data, int(payload.shape[-1]))
        values = quantized.codes.view(fmt.dtype).to(torch.float32)
        blocks: torch.Tensor = layout.blocks(values) * quantized.scale
        return blocks.reshape(tuple(payload.shape)).to(payload.dtype)
