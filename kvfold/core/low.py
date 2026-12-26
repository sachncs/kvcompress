"""Truncated-SVD baseline over the flattened ``(m·T, dh)`` matrix."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload
from kvfold.core.svd import Exact

__all__ = ["Low"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Low(Compressor):
    """Rank-``r`` SVD of each side, bases stored at ``dtype``.

    Singular values are kept in float32 so half-precision bases cannot overflow.

    Attributes:
        ratio: target compression ratio, used to derive the rank when
            ``rank`` is ``None``.
        rank: explicit retained rank (clamped to ``dh``); overrides ``ratio``.
        dtype: storage dtype of the singular vectors.
    """

    method: ClassVar[str] = "low"
    family: ClassVar[Family] = Family.LOW_RANK
    singular_value_bytes: ClassVar[int] = 4

    ratio: float = 3.0
    rank: int | None = None
    dtype: torch.dtype = torch.float16

    def __post_init__(self) -> None:
        """Validate the ratio and rank."""
        if self.ratio <= 1.0:
            raise ValueError(f"ratio must be > 1.0; got {self.ratio}")
        if self.rank is not None and self.rank < 1:
            raise ValueError(f"rank must be >= 1; got {self.rank}")

    def rank_for(self, x: torch.Tensor) -> int:
        """Explicit ``rank``, else the largest rank whose bytes fit ``original / ratio``."""
        if self.rank is not None:
            return self.rank
        rows = x.numel() // x.shape[-1]
        features = int(x.shape[-1])
        budget = x.numel() * x.element_size() / self.ratio
        per_rank = (rows + features) * self.dtype.itemsize + self.singular_value_bytes
        return max(1, int(budget // per_rank))

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Store the top singular triplets of the flattened tensor."""
        flat = x.reshape(-1, x.shape[-1])
        decomposition = Exact().decompose(flat, rank=self.rank_for(x))
        log.debug(
            "low-rank %s rank=%d tail=%.3e", kind, decomposition.rank, decomposition.tail_mass
        )
        return self.package(
            x,
            {"rank": decomposition.rank},
            {
                "u": decomposition.u.to(self.dtype).contiguous(),
                "s": decomposition.s.to(torch.float32).contiguous(),
                "vh": decomposition.vh.to(self.dtype).contiguous(),
            },
        )

    @classmethod
    def reconstruct(cls, payload: Payload) -> torch.Tensor:
        """``U · diag(S) · Vh`` reshaped to the original tensor."""
        u = payload.data["u"].to(torch.float32)
        s = payload.data["s"].to(torch.float32)
        vh = payload.data["vh"].to(torch.float32)
        restored: torch.Tensor = ((u * s) @ vh).reshape(tuple(payload.shape))
        return restored.to(payload.dtype)
