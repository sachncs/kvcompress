"""Seeded random rotations for the JoLT residual codec.

The residual codec rotates each feature vector before uniform quantisation so
that the quantiser sees isotropic, near-Gaussian coordinates instead of a few
outlier channels. Decoding must undo that rotation exactly, so every
projection built here is *orthonormalised*:

* square projections (``out_dim == in_dim``) are orthogonal, so
  ``x @ P.T @ P == x`` up to floating-point error;
* wide projections (``out_dim < in_dim``) have orthonormal rows, so
  :meth:`Projection.apply_inverse` is the Moore-Penrose pseudo-inverse;
* tall projections (``out_dim > in_dim``) have orthonormal columns.

Earlier revisions inverted an unnormalised Gaussian matrix with its
transpose. ``PᵀP`` is then ``I`` plus O(1) noise, which capped the residual
round-trip error near 1.0 regardless of bit-width.

Each :class:`Projector` subclass only decides how raw entries are sampled; the
base class owns seeding and orthonormalisation. :class:`ProjectionCache`
memoises matrices by shape, distribution, seed, device and dtype.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch

from kvfold.errors import ShapeError

__all__ = [
    "CACHE",
    "Distribution",
    "Gaussian",
    "Projection",
    "ProjectionCache",
    "Projector",
    "Rademacher",
    "Sparse",
]


log = logging.getLogger(__name__)


Distribution = Literal["gaussian", "rademacher", "sparse"]


@dataclass(frozen=True)
class Projection:
    """An orthonormalised random projection and the recipe that built it.

    Attributes:
        matrix: the ``(out_dim, in_dim)`` projection matrix.
        distribution: name of the sampling strategy.
        seed: seed used to construct the matrix.
    """

    matrix: torch.Tensor
    distribution: Distribution
    seed: int

    @property
    def device(self) -> torch.device:
        """Return the device holding the projection matrix."""
        return self.matrix.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the projection matrix."""
        return self.matrix.dtype

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` to ``y = x @ matrix.T``.

        Args:
            x: tensor of shape ``(..., in_dim)``.

        Returns:
            Tensor of shape ``(..., out_dim)``.

        Raises:
            ShapeError: if the trailing dimension does not match ``in_dim``.
        """
        if x.shape[-1] != self.matrix.shape[1]:
            raise ShapeError(
                f"input trailing dim {x.shape[-1]} != projector in_dim {self.matrix.shape[1]}",
                hint="pass a tensor whose last dim matches the projection's input dim",
            )
        return x @ self.matrix.t()

    def apply_inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Invert :meth:`apply`: ``x̂ = y @ matrix``.

        Exact for square projections because ``matrix`` is orthogonal; the
        least-squares pseudo-inverse for wide projections.

        Args:
            y: tensor of shape ``(..., out_dim)``.

        Returns:
            Tensor of shape ``(..., in_dim)``.
        """
        return y @ self.matrix


class Projector(ABC):
    """Builds seeded, orthonormalised projections; subclasses choose the entry law."""

    distribution: ClassVar[Distribution]

    def build(
        self,
        out_dim: int,
        in_dim: int,
        *,
        seed: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Projection:
        """Build one deterministic orthonormalised projection.

        Args:
            out_dim: number of output coordinates.
            in_dim: number of input coordinates.
            seed: generator seed; the same seed always yields the same matrix.
            device: device for the returned matrix.
            dtype: dtype for the returned matrix.

        Returns:
            A :class:`Projection` whose rows (or columns, if tall) are orthonormal.
        """
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        raw = self.sample(int(out_dim), int(in_dim), generator)
        matrix = self.orthonormalise(raw)
        log.debug(
            "built %s projection out_dim=%d in_dim=%d seed=%d",
            self.distribution,
            out_dim,
            in_dim,
            seed,
        )
        return Projection(
            matrix=matrix.to(device=device, dtype=dtype),
            distribution=self.distribution,
            seed=int(seed),
        )

    @abstractmethod
    def sample(self, out_dim: int, in_dim: int, generator: torch.Generator) -> torch.Tensor:
        """Draw the raw ``(out_dim, in_dim)`` float32 matrix before orthonormalisation."""

    @staticmethod
    def orthonormalise(raw: torch.Tensor) -> torch.Tensor:
        """Return the orthonormal factor of ``raw`` with a deterministic sign convention.

        Uses a reduced QR of the taller orientation and flips column signs so
        the diagonal of ``R`` is positive, which makes the result a unique
        function of ``raw`` (and therefore of the seed).
        """
        out_dim, in_dim = raw.shape
        tall = out_dim >= in_dim
        basis = raw if tall else raw.t()
        factorisation = torch.linalg.qr(basis.to(torch.float64), mode="reduced")
        q: torch.Tensor = factorisation.Q
        signs = torch.sign(torch.diagonal(factorisation.R))
        signs[signs == 0] = 1.0
        q = q * signs
        oriented = q if tall else q.t()
        return oriented.to(torch.float32).contiguous()


class Gaussian(Projector):
    """Rotation sampled from i.i.d. ``N(0, 1)`` entries (Haar-distributed when square)."""

    distribution: ClassVar[Distribution] = "gaussian"

    def sample(self, out_dim: int, in_dim: int, generator: torch.Generator) -> torch.Tensor:
        """Draw i.i.d. standard normal entries."""
        return torch.randn(out_dim, in_dim, generator=generator, dtype=torch.float32)


class Rademacher(Projector):
    """Rotation sampled from i.i.d. ``±1`` entries."""

    distribution: ClassVar[Distribution] = "rademacher"

    def sample(self, out_dim: int, in_dim: int, generator: torch.Generator) -> torch.Tensor:
        """Draw i.i.d. Rademacher signs."""
        signs = torch.randint(0, 2, (out_dim, in_dim), generator=generator) * 2 - 1
        return signs.to(torch.float32)


class Sparse(Projector):
    """Rotation sampled from a sparse sign matrix (``sparsity`` non-zeros per column).

    Orthonormalisation densifies the matrix, so sparsity only changes the
    sampling law, not the storage or apply cost.
    """

    distribution: ClassVar[Distribution] = "sparse"

    def __init__(self, sparsity: float = 0.1) -> None:
        """Create a sparse sampler.

        Args:
            sparsity: fraction of non-zero entries per column, in ``(0, 1]``.

        Raises:
            ValueError: if ``sparsity`` is outside ``(0, 1]``.
        """
        if not 0 < sparsity <= 1:
            raise ValueError(f"sparsity must be in (0, 1]; got {sparsity}")
        self.sparsity = float(sparsity)

    def sample(self, out_dim: int, in_dim: int, generator: torch.Generator) -> torch.Tensor:
        """Draw a sparse sign matrix with a guaranteed non-zero per column."""
        matrix = torch.zeros(out_dim, in_dim, dtype=torch.float32)
        per_column = max(1, round(self.sparsity * out_dim))
        for column in range(in_dim):
            rows = torch.randperm(out_dim, generator=generator)[:per_column]
            signs = (torch.randint(0, 2, (per_column,), generator=generator) * 2 - 1).to(
                torch.float32
            )
            matrix[rows, column] = signs
        return matrix


class ProjectionCache:
    """Thread-safe memo of :class:`Projection` objects keyed by their full recipe."""

    projectors: ClassVar[dict[Distribution, type[Projector]]] = {
        "gaussian": Gaussian,
        "rademacher": Rademacher,
        "sparse": Sparse,
    }

    def __init__(self) -> None:
        """Create an empty cache."""
        self.entries: dict[tuple[int, int, str, int, str, torch.dtype], Projection] = {}
        self.lock = threading.Lock()

    def get_or_build(
        self,
        out_dim: int,
        in_dim: int,
        *,
        distribution: Distribution,
        seed: int,
        device: torch.device | str,
        dtype: torch.dtype,
        projector: Projector | None = None,
    ) -> Projection:
        """Return a cached projection or construct and cache one.

        Args:
            out_dim: number of output coordinates.
            in_dim: number of input coordinates.
            distribution: sampling law name.
            seed: generator seed.
            device: device for the matrix.
            dtype: dtype for the matrix.
            projector: optional explicit projector (e.g. a :class:`Sparse`
                with custom sparsity); defaults to the class for ``distribution``.

        Returns:
            The cached or newly built :class:`Projection`.

        Raises:
            ValueError: if ``distribution`` is unknown and no projector is given.
        """
        device_key = str(torch.device(device))
        key = (int(out_dim), int(in_dim), distribution, int(seed), device_key, dtype)
        with self.lock:
            existing = self.entries.get(key)
            if existing is not None:
                return existing
            if projector is None:
                projector_type = self.projectors.get(distribution)
                if projector_type is None:
                    raise ValueError(f"unknown distribution {distribution!r}")
                projector = projector_type()
            projection = projector.build(out_dim, in_dim, seed=seed, device=device, dtype=dtype)
            self.entries[key] = projection
            return projection

    def info(self) -> dict[str, int]:
        """Return the number of cached projections."""
        return {"size": len(self.entries)}

    def clear(self) -> None:
        """Remove all cached projection matrices."""
        with self.lock:
            self.entries.clear()


CACHE: ProjectionCache = ProjectionCache()
"""Process-wide projection cache shared by the residual codec."""
