"""Passthrough compressor: stores tensors unchanged (ratio exactly 1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload

__all__ = ["Pass"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Pass(Compressor):
    """Identity compressor used for ``target_memory=1.0`` and as a control."""

    method: ClassVar[str] = "pass"
    family: ClassVar[Family] = Family.PASSTHROUGH

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Store ``x`` as-is."""
        log.debug("pass %s shape=%s", kind, tuple(x.shape))
        return self.package(x, {}, {"value": x.contiguous()})

    @classmethod
    def reconstruct(cls, payload: Payload) -> torch.Tensor:
        """Return the stored tensor."""
        restored: torch.Tensor = payload.data["value"]
        return restored
