"""Half-precision cast baselines: ``fp16`` and ``bf16``."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload

__all__ = ["Bf16", "FloatCast", "Fp16"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class FloatCast(Compressor):
    """Store each tensor cast to ``storage_dtype``; restore casts back."""

    family: ClassVar[Family] = Family.CAST
    relative_precision: ClassVar[bool] = True
    storage_dtype: ClassVar[torch.dtype]

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Cast ``x`` to the storage dtype."""
        log.debug("%s cast %s shape=%s", self.method, kind, tuple(x.shape))
        return self.package(x, {}, {"value": x.to(self.storage_dtype).contiguous()})

    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """Cast the stored tensor back to the original dtype."""
        restored: torch.Tensor = payload.data["value"].to(payload.dtype)
        return restored


@dataclass(kw_only=True)
class Fp16(FloatCast):
    """IEEE half precision."""

    method: ClassVar[str] = "fp16"
    storage_dtype: ClassVar[torch.dtype] = torch.float16


@dataclass(kw_only=True)
class Bf16(FloatCast):
    """bfloat16: fp32 range with 8 mantissa bits."""

    method: ClassVar[str] = "bf16"
    storage_dtype: ClassVar[torch.dtype] = torch.bfloat16
