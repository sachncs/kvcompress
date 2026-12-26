"""Truncated-SVD baseline over the flattened ``(m·T, dh)`` matrix."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload
from kvfold.core.sinks import Budget
from kvfold.core.svd import Decomposition, Exact
from kvfold.errors import MethodConfigError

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
        super().__post_init__()
        if self.ratio <= 1.0:
            raise MethodConfigError(self.method, "ratio", f"must be > 1.0; got {self.ratio}")
        if self.rank is not None and self.rank < 1:
            raise MethodConfigError(self.method, "rank", f"must be >= 1; got {self.rank}")

    def rank_for(self, x: torch.Tensor, ratio: float | None = None) -> int:
        """Explicit ``rank``, else the largest rank whose bytes fit ``original / ratio``.

        Args:
            x: tensor of shape ``(m, T, dh)``.
            ratio: ratio to fit; :attr:`ratio` when ``None``.
        """
        if self.rank is not None:
            return self.rank
        rows = x.numel() // x.shape[-1]
        features = int(x.shape[-1])
        budget = x.numel() * x.element_size() / (ratio or self.ratio)
        per_rank = (rows + features) * self.dtype.itemsize + self.singular_value_bytes
        return max(1, int(budget // per_rank))

    def encode_pair(
        self, key: torch.Tensor, value: torch.Tensor, budget: Budget
    ) -> tuple[Payload, Payload]:
        """Encode both sides at the rank that keeps the pair, sinks included, at :attr:`ratio`."""
        ratio = budget.ratio(self.ratio, 2 * key.numel() * key.element_size())
        return self.factorise(key, "key", ratio), self.factorise(value, "value", ratio)

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Store the top singular triplets of the flattened tensor."""
        return self.factorise(x, kind, self.ratio)

    def factorise(self, x: torch.Tensor, kind: str, ratio: float) -> Payload:
        """Store the top singular triplets of ``x`` at the rank that fits ``ratio``."""
        flat = x.reshape(-1, x.shape[-1])
        decomposition = Exact().decompose(flat, rank=self.rank_for(x, ratio))
        log.debug(
            "low-rank %s rank=%d tail=%.3e", kind, decomposition.rank, decomposition.tail_mass
        )
        return self.package(
            x,
            {"rank": decomposition.rank},
            decomposition.tensors(self.dtype),
        )

    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """``U · diag(S) · Vh`` reshaped to the original tensor."""
        factors = Decomposition.from_tensors(payload.data)
        restored: torch.Tensor = factors.reconstruct().reshape(tuple(payload.shape))
        return restored.to(payload.dtype)
