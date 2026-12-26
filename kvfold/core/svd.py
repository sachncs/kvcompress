"""Truncated SVD strategies: exact and randomised.

:class:`Decomposer` is a template: :meth:`Decomposer.decompose` validates the
input, stages it to a float32/float64 compute tensor (MPS lacks the needed
LAPACK kernels, so MPS inputs are computed on CPU), calls the strategy's
:meth:`Decomposer.factorise`, and returns the factors on the input's device
and dtype.

:class:`Randomized` follows Halko, Martinsson & Tropp (2011): a Gaussian
sketch with oversampling, then subspace iteration with a QR after every
multiplication (their Algorithm 4.4). Re-orthonormalising matters: without it
each power step squares the condition number and float32 loses the weaker
directions.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from kvfold.errors import ShapeError

__all__ = ["Decomposer", "Decomposition", "Exact", "Randomized"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Decomposition:
    """Rank-``k`` factors ``A ≈ U · diag(S) · Vh``.

    Attributes:
        u: ``(m, k)`` with orthonormal columns.
        s: ``(k,)`` non-negative singular values, descending.
        vh: ``(k, n)`` right singular vectors, transposed.
        tail_mass: fraction of ``‖A‖_F²`` discarded by the truncation.
    """

    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    tail_mass: float

    @property
    def rank(self) -> int:
        """Retained rank ``k``."""
        return int(self.s.shape[0])

    def reconstruct(self) -> torch.Tensor:
        """``U · diag(S) · Vh``."""
        return (self.u * self.s) @ self.vh

    def tensors(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Payload tensors: ``u`` and ``vh`` in ``dtype``, ``s`` in float32.

        Singular values stay float32 because they can exceed float16's range.

        Args:
            dtype: storage dtype of the singular vectors.

        Returns:
            ``u``, ``s`` and ``vh``.
        """
        return {
            "u": self.u.to(dtype).contiguous(),
            "s": self.s.to(torch.float32).contiguous(),
            "vh": self.vh.to(dtype).contiguous(),
        }

    @classmethod
    def from_tensors(cls, data: dict[str, torch.Tensor]) -> Decomposition:
        """Inverse of :meth:`tensors`, in float32 (``tail_mass`` is not stored: 0).

        Args:
            data: payload tensors.

        Returns:
            The float32 factors.
        """
        return cls(
            u=data["u"].to(torch.float32),
            s=data["s"].to(torch.float32),
            vh=data["vh"].to(torch.float32),
            tail_mass=0.0,
        )

    @staticmethod
    def tail_fraction(s: torch.Tensor, rank: int) -> float:
        """Fraction of ``Σ s²`` beyond the top-``rank`` singular values."""
        total = float(torch.sum(s * s))
        if rank >= s.shape[0] or total <= 0.0:
            return 0.0
        return float(torch.sum(s[rank:] * s[rank:])) / total


@dataclass(frozen=True)
class Decomposer(ABC):
    """Strategy computing a rank-``r`` truncated SVD of a matrix."""

    def decompose(self, a: torch.Tensor, rank: int) -> Decomposition:
        """Return the rank-``rank`` truncation of ``a`` (rank clamped to ``[1, min(a.shape)]``).

        Factors come back in float32 (float64 for float64 input) on ``a``'s
        device. Half-precision inputs are not cast back: singular values of a
        float16 tensor can exceed its range, so callers cast at storage.

        Raises:
            ShapeError: if ``a`` is not a matrix.
        """
        if a.dim() != 2:
            raise ShapeError(
                f"{type(self).__name__} expects a 2-D matrix; got shape {tuple(a.shape)}"
            )
        rank = max(1, min(int(rank), *a.shape))
        compute_dtype = a.dtype if a.dtype in (torch.float32, torch.float64) else torch.float32
        compute_device = torch.device("cpu") if a.device.type == "mps" else a.device
        staged = a.to(device=compute_device, dtype=compute_dtype)
        u, s, vh, tail = self.factorise(staged, rank)
        log.debug(
            "%s: shape=%s rank=%d tail_mass=%.4e",
            type(self).__name__,
            tuple(a.shape),
            rank,
            tail,
        )
        return Decomposition(
            u=u.to(device=a.device).contiguous(),
            s=s.to(device=a.device).contiguous(),
            vh=vh.to(device=a.device).contiguous(),
            tail_mass=tail,
        )

    @abstractmethod
    def factorise(
        self, a: torch.Tensor, rank: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Return ``(U_r, S_r, Vh_r, tail_mass)`` for a staged float matrix."""


@dataclass(frozen=True)
class Exact(Decomposer):
    """Full LAPACK SVD, truncated."""

    def factorise(
        self, a: torch.Tensor, rank: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Full SVD of ``a`` truncated to ``rank``."""
        full = torch.linalg.svd(a, full_matrices=False)
        tail = Decomposition.tail_fraction(full.S, rank)
        return full.U[:, :rank], full.S[:rank], full.Vh[:rank], tail


@dataclass(frozen=True)
class Randomized(Decomposer):
    """Seeded randomised SVD with subspace iteration.

    Attributes:
        oversampling: extra sketch columns beyond ``rank``.
        power: subspace-iteration steps (each re-orthonormalised).
        seed: sketch seed; a per-call generator leaves global RNG untouched.
        cap: largest rank worth sketching; larger requests (and sketches as
            wide as the matrix) fall back to :class:`Exact`, which is then
            no slower.
    """

    oversampling: int = 10
    power: int = 2
    seed: int = 0
    cap: int | None = None

    def factorise(
        self, a: torch.Tensor, rank: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Sketch, iterate, then solve the small projected SVD."""
        rows, columns = a.shape
        width = rank + self.oversampling
        if (self.cap is not None and rank > self.cap) or width >= min(rows, columns):
            return Exact().factorise(a, rank)
        generator = torch.Generator(device=a.device)
        generator.manual_seed(self.seed)
        sketch = torch.randn(columns, width, dtype=a.dtype, device=a.device, generator=generator)
        basis = torch.linalg.qr(a @ sketch).Q
        for _ in range(self.power):
            basis = torch.linalg.qr(a @ torch.linalg.qr(a.t() @ basis).Q).Q
        small = torch.linalg.svd(basis.t() @ a, full_matrices=False)
        s = small.S[:rank]
        total = float(torch.sum(a * a))
        tail = max(0.0, 1.0 - float(torch.sum(s * s)) / total) if total > 0.0 else 0.0
        return (basis @ small.U)[:, :rank], s, small.Vh[:rank], tail
