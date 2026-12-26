"""Flash: JoLT with a randomised token-mode SVD.

The token mode dominates ST-HOSVD cost for long contexts. Flash replaces only
that decomposition with a seeded Halko-Martinsson-Tropp randomised SVD whose
sketch size is capped; allocation, residual coding and payload layout are
inherited unchanged from :class:`~kvfold.core.jolt.Jolt`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import ClassVar

import torch

from kvfold.core.jolt import Jolt
from kvfold.core.svd import Randomized
from kvfold.core.tucker import PartialTucker

__all__ = ["Flash"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Flash(Jolt):
    """JoLT with a capped randomised SVD on the token mode.

    Attributes:
        cap: randomised-SVD sketch cap; ``None`` derives it from the context
            length and ratio (see :meth:`default_cap`).
    """

    method: ClassVar[str] = "flash"

    cap: int | None = None

    @staticmethod
    def default_cap(tokens: int, ratio: float) -> int:
        """Sketch cap ``clamp(ceil(T / 32), 32 or 64, 512)`` (64 floor when ``ratio >= 5``)."""
        floor = 64 if ratio >= 5.0 else 32
        return min(max(floor, math.ceil(tokens / 32)), 512)

    def tucker(self, x: torch.Tensor) -> PartialTucker:
        """Exact feature-mode SVD, randomised token-mode SVD."""
        cap = self.cap if self.cap is not None else self.default_cap(int(x.shape[1]), self.ratio)
        log.debug("flash token sketch cap=%d for T=%d", cap, x.shape[1])
        return PartialTucker(token_decomposer=Randomized(seed=self.seed, cap=cap))
