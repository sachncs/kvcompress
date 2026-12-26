"""Rate-distortion allocation of Tucker ranks and residual bit-widths.

For every cell (one layer's keys or values, shape ``(m, T, dh)``) JoLT
chooses a token rank ``rT``, a feature rank ``rd`` and a residual width ``b``.
The allocator minimises the summed predicted error subject to a byte budget
``B = bytes_original / target_ratio``.

**Cost** is exact. :class:`CostModel` counts the bytes the payload will
actually hold: Tucker core and bases at the factor dtype, one float32 core
scale, and the packed residual codes plus scales, using the same
:class:`~kvfold.core.quant.IntQuantizer` formula the codec uses.

**Error** is predicted from the data. :class:`Spectrum` holds the fraction of
energy left outside the leading ``r`` singular vectors of the token and
feature unfoldings; ST-HOSVD's squared relative error is bounded by the sum of
the two tails. :class:`QuantisationNoise` is the relative MSE the residual
quantiser leaves on rotated (near-Gaussian) data, measured by running the real
quantiser once per setting. Predicted error is
``min(1, tail_T(rT) + tail_d(rd)) · ε²(b)`` with ``ε²(0) = 1``.

**Search.** Each cell's candidates are pruned to the Pareto frontier of
(cost, error). :class:`Bisect` finds the Lagrange multiplier that spends as
much of the budget as possible; :class:`Greedy` starts from the cheapest
candidates. Both then spend any leftover bytes on the upgrade with the best
error reduction per byte.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import torch

from kvfold.core.quant import IntQuantizer
from kvfold.errors import AllocatorInvalidTargetError, AllocatorNoFeasibleError

__all__ = [
    "Allocator",
    "Bisect",
    "CandidateGrid",
    "Cell",
    "CostModel",
    "Greedy",
    "Pick",
    "Plan",
    "QuantisationNoise",
    "RankGrid",
    "Rotation",
    "Spectrum",
]


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spectrum:
    """Energy tails of a cell's token and feature unfoldings.

    Attributes:
        token_tail: ``token_tail[r]`` is the fraction of energy outside the
            top ``r`` token-mode singular vectors; length ``T + 1``.
        feature_tail: same for the feature mode; length ``dh + 1``.
    """

    token_tail: torch.Tensor
    feature_tail: torch.Tensor

    @classmethod
    def from_tensor(cls, x: torch.Tensor) -> Spectrum:
        """Measure the mode spectra of ``x`` with shape ``(m, T, dh)``."""
        m, tokens, features = x.shape
        values = x.detach().cpu().to(torch.float64)  # MPS has no float64
        token_unfolding = values.permute(1, 0, 2).reshape(tokens, m * features)
        feature_unfolding = values.reshape(m * tokens, features)
        return cls(
            token_tail=cls.tail(cls.energies(token_unfolding), tokens),
            feature_tail=cls.tail(cls.energies(feature_unfolding.t()), features),
        )

    @classmethod
    def uniform(cls, tokens: int, features: int) -> Spectrum:
        """Flat spectrum: every singular direction carries equal energy."""
        return cls(
            token_tail=1.0 - torch.arange(tokens + 1, dtype=torch.float64) / tokens,
            feature_tail=1.0 - torch.arange(features + 1, dtype=torch.float64) / features,
        )

    @staticmethod
    def energies(unfolding: torch.Tensor) -> torch.Tensor:
        """Squared singular values of ``unfolding`` (rows = mode fibres), descending."""
        rows, columns = unfolding.shape
        gram = unfolding @ unfolding.t() if rows <= columns else unfolding.t() @ unfolding
        energies: torch.Tensor = torch.linalg.eigvalsh(gram).clamp(min=0.0).flip(0)
        return energies

    @staticmethod
    def tail(energies: torch.Tensor, length: int) -> torch.Tensor:
        """Fraction of total energy beyond rank ``r`` for ``r = 0..length``."""
        padded = torch.zeros(length, dtype=torch.float64)
        count = min(length, energies.numel())
        padded[:count] = energies[:count]
        total = float(padded.sum())
        if total <= 0.0:
            return torch.zeros(length + 1, dtype=torch.float64)
        kept = torch.cat([torch.zeros(1, dtype=torch.float64), padded.cumsum(0)])
        return (1.0 - kept / total).clamp(min=0.0)

    def truncation_error(self, r_token: torch.Tensor, r_feature: torch.Tensor) -> torch.Tensor:
        """Predicted squared relative error of truncating to ``(r_token, r_feature)``."""
        return (self.token_tail[r_token] + self.feature_tail[r_feature]).clamp(max=1.0)


@dataclass(frozen=True)
class QuantisationNoise:
    """Relative MSE ``ε²(b)`` the residual quantiser leaves, per bit-width.

    Quantisation noise depends on what is quantised. ``raw_mse`` is measured
    on the tensor itself (truncation fraction ``t = 1``, i.e. rank ``(0, 0)``)
    and ``relative_mse`` on the residual of a pilot truncation with fraction
    ``pilot``. Between the two, ``log ε²`` is interpolated linearly in ``t``;
    below ``pilot`` the residual curve applies. ``0`` bits maps to ``1``.

    Attributes:
        relative_mse: residual noise by bit-width.
        raw_mse: whole-tensor noise by bit-width; ``None`` uses ``relative_mse``
            everywhere.
        pilot: predicted truncation fraction at which ``relative_mse`` was measured.
    """

    relative_mse: dict[int, float]
    raw_mse: dict[int, float] | None = None
    pilot: float = 0.0

    @classmethod
    def calibrate(
        cls,
        bits: Sequence[int],
        *,
        symmetric: bool = True,
        per_channel: bool = True,
        group_size: int | None = None,
        features: int = 128,
    ) -> QuantisationNoise:
        """Measure ``ε²(b)`` by quantising a fixed Gaussian sample.

        Args:
            bits: residual widths to calibrate.
            symmetric: quantiser symmetry.
            per_channel: per-channel scales.
            group_size: per-row group size when not per-channel; must divide
                ``features``.
            features: sample width, i.e. the head dimension being coded.

        Returns:
            The calibrated noise model.
        """
        widths = tuple(sorted(set(bits)))
        generator = torch.Generator().manual_seed(0)
        sample = torch.randn(4096, features, generator=generator)
        energy = float((sample * sample).sum())
        relative_mse = {0: 1.0}
        for width in widths:
            if width == 0:
                continue
            quantizer = IntQuantizer(
                bits=width, symmetric=symmetric, per_channel=per_channel, group_size=group_size
            )
            restored = quantizer.dequantize(quantizer.quantize(sample))
            relative_mse[width] = float(((sample - restored) ** 2).sum()) / energy
        noise = cls(relative_mse=relative_mse)
        log.info("calibrated quantisation noise %s", relative_mse)
        return noise

    @classmethod
    def measure(
        cls,
        raw: dict[int, tuple[torch.Tensor, torch.Tensor]],
        residual: dict[int, tuple[torch.Tensor, torch.Tensor]],
        pilot: float,
    ) -> QuantisationNoise:
        """Build from measured ``(original, reconstruction)`` pairs per bit-width."""
        return cls(
            relative_mse=cls.relative(residual),
            raw_mse=cls.relative(raw),
            pilot=min(max(pilot, 0.0), 1.0),
        )

    @staticmethod
    def relative(pairs: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[int, float]:
        """Relative squared error of each ``(original, reconstruction)`` pair."""
        table = {0: 1.0}
        for width, (source, restored) in pairs.items():
            # float32 on-device: MPS has no float64, and norms do not need it.
            energy = float(torch.linalg.vector_norm(source.float()) ** 2)
            error = float(torch.linalg.vector_norm(source.float() - restored.float()) ** 2)
            table[width] = min(1.0, error / energy) if energy > 0.0 else 0.0
        return table

    @staticmethod
    def lookup(curve: dict[int, float], bits: torch.Tensor) -> torch.Tensor:
        """Vectorised ``curve[bits]``."""
        table = torch.zeros(max(curve) + 1, dtype=torch.float64)
        for width, value in curve.items():
            table[width] = value
        return table[bits]

    def of(self, bits: torch.Tensor, truncation: torch.Tensor | None = None) -> torch.Tensor:
        """``ε²`` per candidate at predicted truncation fractions ``truncation``."""
        residual = self.lookup(self.relative_mse, bits)
        if truncation is None or self.raw_mse is None:
            return residual
        raw = self.lookup(self.raw_mse, bits)
        if self.pilot >= 1.0:
            return raw
        weight = ((truncation - self.pilot) / (1.0 - self.pilot)).clamp(0.0, 1.0)
        floor = torch.finfo(torch.float64).tiny
        return torch.exp(
            weight * raw.clamp(min=floor).log() + (1 - weight) * residual.clamp(min=floor).log()
        )


@dataclass(frozen=True)
class CostModel:
    """Exact payload byte counts for JoLT candidates.

    Attributes:
        element_bytes: bytes per element of the uncompressed input.
        factor_bytes: bytes per stored Tucker factor element.
        symmetric: residual quantiser symmetry.
        per_channel: residual quantiser per-channel scales.
        group_size: residual quantiser group size.
    """

    element_bytes: int
    factor_bytes: int
    symmetric: bool = True
    per_channel: bool = True
    group_size: int | None = None

    core_scale_bytes: ClassVar[int] = 4

    def original(self, shape: tuple[int, int, int]) -> int:
        """Bytes of the uncompressed cell."""
        m, tokens, features = shape
        return m * tokens * features * self.element_bytes

    def factors(
        self, shape: tuple[int, int, int], r_token: torch.Tensor, r_feature: torch.Tensor
    ) -> torch.Tensor:
        """Bytes of the Tucker core, bases and core scale (nothing at rank ``(0, 0)``)."""
        m, tokens, features = shape
        scalars = m * r_token * r_feature + tokens * r_token + features * r_feature
        stored = scalars * self.factor_bytes + self.core_scale_bytes
        return torch.where(r_token * r_feature > 0, stored, torch.zeros_like(stored))

    def residual(self, shape: tuple[int, int, int], bits: int) -> int:
        """Bytes of a ``bits``-wide residual (``0`` when ``bits == 0``)."""
        if bits == 0:
            return 0
        m, tokens, features = shape
        quantizer = IntQuantizer(
            bits=bits,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
            group_size=self.group_size,
        )
        return quantizer.stored_bytes(m * tokens, features)


@dataclass(frozen=True)
class RankGrid:
    """Candidate ranks: every rank up to ``dense``, then geometric steps.

    Attributes:
        dense: ranks ``1..dense`` are all candidates.
        growth: multiplicative step above ``dense``.
        factored: if ``False`` there are no factored candidates, only the
            residual-only rank ``(0, 0)``.
    """

    dense: int = 32
    growth: float = 1.125
    factored: bool = True

    def ranks(self, limit: int) -> list[int]:
        """Candidate ranks in ``[1, limit]``, always including ``limit`` (none if unfactored)."""
        if not self.factored:
            return []
        ranks = list(range(1, min(limit, self.dense) + 1))
        value = float(self.dense)
        while value < limit:
            value = max(value * self.growth, value + 1)
            ranks.append(min(limit, math.ceil(value)))
        return sorted(set(ranks))


@dataclass(frozen=True)
class Rotation:
    """Measured choice of rotating before quantising, per regime and width.

    Attributes:
        raw: choice when coding the tensor itself (rank ``(0, 0)``), by width.
        residual: choice when coding a Tucker residual, by width.

    Widths missing from a table rotate.
    """

    raw: dict[int, bool] = field(default_factory=dict)
    residual: dict[int, bool] = field(default_factory=dict)

    def applies(self, pick: Pick) -> bool:
        """Whether to rotate when encoding ``pick``."""
        table = self.raw if pick.r_token == 0 else self.residual
        return table.get(pick.bits, True)


@dataclass(frozen=True)
class Cell:
    """One allocation target: a layer's keys or values.

    Attributes:
        shape: ``(m, T, dh)``.
        kind: ``"key"`` or ``"value"`` (informational).
        spectrum: measured mode spectra; a uniform spectrum when ``None``.
        bits: residual widths this cell may use.
        noise: noise measured on this cell; the allocator's shared model
            when ``None``.
        rotation: whether the residual codec rotates, as measured on this
            cell; does not change bytes, only which codec settings encode.

    Allocators minimise the sum of per-cell *relative* errors: every cell
    counts equally whatever its norm. Weighting by ``‖X‖²`` instead starves
    the low-norm tensor (values, on Llama-family models) and wrecks
    perplexity: TinyLlama at 8x went from 18.9 to 1313.
    """

    shape: tuple[int, int, int]
    kind: str = "key"
    spectrum: Spectrum | None = None
    bits: tuple[int, ...] = (0, 2, 4, 8)
    noise: QuantisationNoise | None = None
    rotation: Rotation = field(default_factory=Rotation)


@dataclass(frozen=True)
class Pick:
    """Allocation chosen for one cell.

    Attributes:
        r_token: token-mode rank.
        r_feature: feature-mode rank.
        bits: residual width.
        cost_bytes: exact payload bytes.
        error: predicted squared relative error.
    """

    r_token: int
    r_feature: int
    bits: int
    cost_bytes: int
    error: float


@dataclass(frozen=True)
class CandidateGrid:
    """Pareto frontier of one cell's candidates, sorted by increasing cost.

    Attributes:
        r_token: token ranks.
        r_feature: feature ranks.
        bits: residual widths.
        cost: exact bytes (increasing).
        error: predicted squared relative error (strictly decreasing).
    """

    r_token: torch.Tensor
    r_feature: torch.Tensor
    bits: torch.Tensor
    cost: torch.Tensor
    error: torch.Tensor

    @classmethod
    def build(
        cls, cell: Cell, cost: CostModel, noise: QuantisationNoise, grid: RankGrid
    ) -> CandidateGrid:
        """Enumerate every candidate for ``cell`` and keep the Pareto frontier."""
        _, tokens, features = cell.shape
        spectrum = cell.spectrum or Spectrum.uniform(tokens, features)
        token_ranks = torch.tensor(grid.ranks(tokens), dtype=torch.int64)
        feature_ranks = torch.tensor(grid.ranks(features), dtype=torch.int64)
        widths = torch.tensor(sorted(set(cell.bits)), dtype=torch.int64)
        mesh = torch.meshgrid(token_ranks, feature_ranks, widths, indexing="ij")
        r_token, r_feature, bits = (axis.flatten() for axis in mesh)
        # PartialTucker caps r_feature at m·T and r_token at m·r_feature; larger
        # requests would be charged for factors that are never stored.
        heads = cell.shape[0]
        valid = (r_feature <= heads * tokens) & (r_token <= heads * r_feature)
        r_token, r_feature, bits = r_token[valid], r_feature[valid], bits[valid]
        # Rank (0, 0) is the residual quantiser alone, so JoLT's candidate set
        # contains plain integer quantisation and can never lose to it.
        quantised = widths[widths > 0]
        none = torch.zeros_like(quantised)
        r_token = torch.cat([none, r_token])
        r_feature = torch.cat([none, r_feature])
        bits = torch.cat([quantised, bits])
        residual_bytes = torch.tensor(
            [cost.residual(cell.shape, int(width)) for width in widths], dtype=torch.int64
        )
        total = (
            cost.factors(cell.shape, r_token, r_feature)
            + residual_bytes[torch.searchsorted(widths, bits)]
        )
        truncation = spectrum.truncation_error(r_token, r_feature)
        error = truncation * (cell.noise or noise).of(bits, truncation)
        return cls.frontier(r_token, r_feature, bits, total, error)

    @classmethod
    def frontier(
        cls,
        r_token: torch.Tensor,
        r_feature: torch.Tensor,
        bits: torch.Tensor,
        cost: torch.Tensor,
        error: torch.Tensor,
    ) -> CandidateGrid:
        """Keep candidates that strictly improve on every cheaper candidate's error."""
        by_error = torch.argsort(error, stable=True)
        order = by_error[torch.argsort(cost[by_error], stable=True)]
        sorted_error = error[order]
        running = torch.cummin(sorted_error, dim=0).values
        previous = torch.cat([torch.full((1,), math.inf, dtype=running.dtype), running[:-1]])
        keep = order[sorted_error < previous]
        return cls(
            r_token=r_token[keep],
            r_feature=r_feature[keep],
            bits=bits[keep],
            cost=cost[keep],
            error=error[keep],
        )

    def pick(self, index: int) -> Pick:
        """Materialise the candidate at ``index``."""
        return Pick(
            r_token=int(self.r_token[index]),
            r_feature=int(self.r_feature[index]),
            bits=int(self.bits[index]),
            cost_bytes=int(self.cost[index]),
            error=float(self.error[index]),
        )


@dataclass(frozen=True)
class Plan:
    """Allocation for a set of cells.

    Attributes:
        allocations: one :class:`Pick` per cell, in input order.
        total_bytes: exact bytes of all picks.
        target_bytes: the budget.
        original_bytes: uncompressed bytes of all cells.
        target_ratio: requested compression ratio.
        lambda_star: Lagrange multiplier used (``0.0`` for :class:`Greedy`).
    """

    allocations: list[Pick] = field(default_factory=list)
    total_bytes: int = 0
    target_bytes: int = 0
    original_bytes: int = 0
    target_ratio: float = 1.0
    lambda_star: float = 0.0

    @property
    def achieved_ratio(self) -> float:
        """``original_bytes / total_bytes`` (``1.0`` when empty)."""
        return self.original_bytes / self.total_bytes if self.total_bytes else 1.0

    @property
    def predicted_error(self) -> float:
        """Mean predicted squared relative error over the cells."""
        if not self.allocations:
            return 0.0
        return sum(pick.error for pick in self.allocations) / len(self.allocations)

    def __iter__(self) -> Iterator[Pick]:
        """Iterate over the per-cell picks."""
        return iter(self.allocations)

    def __len__(self) -> int:
        """Number of cells allocated."""
        return len(self.allocations)


@dataclass(frozen=True)
class Allocator(ABC):
    """Chooses one candidate per cell under a shared byte budget.

    Attributes:
        target_ratio: requested ``bytes_original / bytes_compressed``.
        grid: candidate rank grid.
    """

    target_ratio: float
    grid: RankGrid = field(default_factory=RankGrid)

    def __post_init__(self) -> None:
        """Reject ratios that cannot compress."""
        if self.target_ratio <= 1.0:
            raise AllocatorInvalidTargetError(self.target_ratio, minimum=1.0)

    def optimize(self, cells: Sequence[Cell], cost: CostModel, noise: QuantisationNoise) -> Plan:
        """Allocate ranks and widths for ``cells`` within the budget.

        Raises:
            AllocatorNoFeasibleError: if even the cheapest candidates exceed
                the budget.
        """
        plan = self.attempt(cells, cost, noise)
        if isinstance(plan, AllocatorNoFeasibleError):
            raise plan
        return plan

    def attempt(
        self, cells: Sequence[Cell], cost: CostModel, noise: QuantisationNoise
    ) -> Plan | AllocatorNoFeasibleError:
        """Like :meth:`optimize`, but return the infeasibility instead of raising it.

        Callers that have a fallback for an infeasible budget branch on the
        result type.
        """
        if not cells:
            return Plan(target_ratio=self.target_ratio)
        grids = [CandidateGrid.build(cell, cost, noise, self.grid) for cell in cells]
        if any(grid.cost.numel() == 0 for grid in grids):
            return AllocatorNoFeasibleError(target_ratio=self.target_ratio, achieved_ratio=1.0)
        original = sum(cost.original(cell.shape) for cell in cells)
        # Relative 1e-9 slack: a ratio computed as ``original / bytes`` must
        # admit exactly ``bytes`` despite floating-point rounding.
        budget = math.floor(original / self.target_ratio * (1 + 1e-9))
        cheapest = sum(int(grid.cost[0]) for grid in grids)
        if cheapest > budget:
            return AllocatorNoFeasibleError(
                target_ratio=self.target_ratio, achieved_ratio=original / cheapest
            )
        start, multiplier = self.initial(grids, budget)
        chosen = self.fill(grids, start, budget)
        picks = [grid.pick(index) for grid, index in zip(grids, chosen, strict=True)]
        plan = Plan(
            allocations=picks,
            total_bytes=sum(pick.cost_bytes for pick in picks),
            target_bytes=budget,
            original_bytes=original,
            target_ratio=self.target_ratio,
            lambda_star=multiplier,
        )
        log.debug(
            "%s plan: target=%.3f achieved=%.3f error=%.4e picks=%s",
            type(self).__name__,
            self.target_ratio,
            plan.achieved_ratio,
            plan.predicted_error,
            [(pick.r_token, pick.r_feature, pick.bits) for pick in picks],
        )
        return plan

    @abstractmethod
    def initial(self, grids: Sequence[CandidateGrid], budget: int) -> tuple[list[int], float]:
        """Return a feasible starting index per grid and the multiplier used."""

    @staticmethod
    def fill(grids: Sequence[CandidateGrid], chosen: list[int], budget: int) -> list[int]:
        """Spend leftover bytes on the upgrade with the best error drop per byte."""
        chosen = list(chosen)
        total = sum(int(grid.cost[index]) for grid, index in zip(grids, chosen, strict=True))
        while True:
            best_gain, best_cell, best_index = 0.0, -1, -1
            for cell, (grid, index) in enumerate(zip(grids, chosen, strict=True)):
                extra = grid.cost - grid.cost[index]
                drop = grid.error[index] - grid.error
                usable = (extra > 0) & (extra <= budget - total) & (drop > 0)
                if not bool(usable.any()):
                    continue
                gains = torch.where(usable, drop / extra.to(torch.float64), torch.zeros_like(drop))
                candidate = int(torch.argmax(gains))
                if float(gains[candidate]) > best_gain:
                    best_gain, best_cell, best_index = float(gains[candidate]), cell, candidate
            if best_cell < 0:
                return chosen
            grid = grids[best_cell]
            total += int(grid.cost[best_index] - grid.cost[chosen[best_cell]])
            chosen[best_cell] = best_index


@dataclass(frozen=True)
class Bisect(Allocator):
    """Lagrangian allocator: bisect ``λ`` so ``Σ argmin(error + λ·cost)`` fits the budget.

    Attributes:
        iterations: bisection steps over ``log10 λ ∈ [-24, 6]``.
    """

    iterations: int = 80

    def initial(self, grids: Sequence[CandidateGrid], budget: int) -> tuple[list[int], float]:
        """Find the smallest ``λ`` whose per-cell minimisers fit within ``budget``."""
        low, high = -24.0, 6.0
        best = [0] * len(grids)
        best_lambda = 10.0**high
        for _ in range(self.iterations):
            middle = (low + high) / 2
            indices = self.minimisers(grids, 10.0**middle)
            total = sum(int(grid.cost[i]) for grid, i in zip(grids, indices, strict=True))
            if total <= budget:
                best, best_lambda, high = indices, 10.0**middle, middle
            else:
                low = middle
        return best, best_lambda

    @staticmethod
    def minimisers(grids: Sequence[CandidateGrid], multiplier: float) -> list[int]:
        """Per-grid index minimising ``error + multiplier · cost``."""
        return [
            int(torch.argmin(grid.error + multiplier * grid.cost.to(torch.float64)))
            for grid in grids
        ]


@dataclass(frozen=True)
class Greedy(Allocator):
    """Marginal-gain allocator starting from every cell's cheapest candidate."""

    def initial(self, grids: Sequence[CandidateGrid], budget: int) -> tuple[list[int], float]:
        """Start at the cheapest candidate of each grid.

        The start ignores ``budget``: :meth:`Allocator.fill` spends whatever
        the cheapest candidates leave over.
        """
        del budget
        return [0] * len(grids), 0.0
