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
from collections import OrderedDict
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
]


log = logging.getLogger(__name__)


Distribution = Literal["gaussian", "rademacher"]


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
    salt: ClassVar[int] = 0x6A6C_726F_7461_7465  # "jlrotate"
    mask: ClassVar[int] = (1 << 64) - 1

    @classmethod
    def stream(cls, seed: int, out_dim: int, in_dim: int) -> int:
        """Generator seed for one projection, decorrelated from the caller's seed.

        A raw ``torch.manual_seed(seed)`` stream is the same stream callers use
        for their own data (``seed=0`` is everyone's default); a rotation drawn
        from it can be a function of the very tensor it rotates. SplitMix64
        over ``(salt, seed, out_dim, in_dim)`` gives an independent stream.
        """
        state = cls.salt
        for word in (seed, out_dim, in_dim):
            state = (state ^ (int(word) & cls.mask)) * 0x9E37_79B9_7F4A_7C15 & cls.mask
            state = (state ^ (state >> 30)) * 0xBF58_476D_1CE4_E5B9 & cls.mask
            state = (state ^ (state >> 27)) * 0x94D0_49BB_1331_11EB & cls.mask
            state ^= state >> 31
        return state >> 1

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
        generator.manual_seed(self.stream(seed, out_dim, in_dim))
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


class ProjectionCache:
    """Thread-safe, bounded LRU memo of :class:`Projection` objects.

    Keys are the full recipe ``(out_dim, in_dim, projector, seed, device,
    dtype)``; the least recently used entry is evicted beyond ``capacity``.

    Attributes:
        capacity: maximum number of cached projections.
        entries: cached projections, least recently used first.
        hits: lookups served from the cache.
        misses: lookups that built a projection.
        lock: guards every field above.
    """

    projectors: ClassVar[dict[Distribution, type[Projector]]] = {
        "gaussian": Gaussian,
        "rademacher": Rademacher,
    }

    def __init__(self, capacity: int = 256) -> None:
        """Create an empty cache holding at most ``capacity`` projections.

        Raises:
            ValueError: if ``capacity`` is not positive.
        """
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1; got {capacity}")
        self.capacity = capacity
        self.entries: OrderedDict[tuple[int, int, str, int, str, torch.dtype], Projection] = (
            OrderedDict()
        )
        self.hits = 0
        self.misses = 0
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
            projector: optional explicit projector; defaults to the class
                registered for ``distribution``.

        Returns:
            The cached or newly built :class:`Projection`.

        Raises:
            ValueError: if ``distribution`` is unknown and no projector is given.
        """
        if projector is None:
            projector_type = self.projectors.get(distribution)
            if projector_type is None:
                raise ValueError(f"unknown distribution {distribution!r}")
            projector = projector_type()
        key = (
            int(out_dim),
            int(in_dim),
            type(projector).__qualname__,
            int(seed),
            str(torch.device(device)),
            dtype,
        )
        with self.lock:
            existing = self.entries.get(key)
            if existing is not None:
                self.entries.move_to_end(key)
                self.hits += 1
                return existing
            self.misses += 1
            projection = projector.build(out_dim, in_dim, seed=seed, device=device, dtype=dtype)
            self.entries[key] = projection
            if len(self.entries) > self.capacity:
                evicted, _ = self.entries.popitem(last=False)
                log.debug("projection cache evicted %s", evicted)
            return projection

    def info(self) -> dict[str, int]:
        """Size, capacity, hit/miss counts and bytes held."""
        with self.lock:
            return {
                "size": len(self.entries),
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "bytes": sum(
                    entry.matrix.numel() * entry.matrix.element_size()
                    for entry in self.entries.values()
                ),
            }

    def clear(self) -> None:
        """Remove all cached projections and reset the counters."""
        with self.lock:
            self.entries.clear()
            self.hits = 0
            self.misses = 0
        log.info("projection cache cleared")


CACHE: ProjectionCache = ProjectionCache()
"""Process-wide projection cache shared by the residual codec."""
