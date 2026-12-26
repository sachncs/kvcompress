"""JoLT: partial Tucker factors plus a rotated, quantised residual.

For one layer, :meth:`Jolt.compress`:

1. measures each side's token/feature mode spectra (:class:`Spectrum`) and
   calibrates its quantisation noise with the real residual codec, both on
   the tensor itself and on the residual of a pilot truncation;
2. asks the allocator for ``(r_token, r_feature, bits)`` per side, minimising
   total squared error under the byte budget ``bytes_original / ratio`` with
   an exact :class:`CostModel`; rank ``(0, 0)`` (residual only) is a candidate;
3. factorises each side with :class:`PartialTucker`, casts the factors to
   their storage dtype, and codes the residual against *those* stored
   factors so cast error is corrected rather than ignored;
4. verifies the result: the measured total error is compared with the best
   residual-only allocation, whose errors were measured exactly in step 1,
   and the better of the two is kept.

The core is stored divided by a float32 scale so half-precision storage
cannot overflow, and K and V use independent rotation seeds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import torch

from kvfold.core.base import Compressor, Family, Payload
from kvfold.core.budget import (
    Allocator,
    Bisect,
    Cell,
    CostModel,
    Pick,
    QuantisationNoise,
    Rotation,
    Spectrum,
)
from kvfold.core.jl import Distribution, ProjectionCache
from kvfold.core.residual import ResidualCodec
from kvfold.core.sinks import Budget
from kvfold.core.tucker import PartialTucker, Tucker
from kvfold.errors import AllocatorNoFeasibleError, MethodConfigError

__all__ = ["Jolt"]

log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Jolt(Compressor):
    """Allocator-driven partial Tucker + residual compressor.

    Attributes:
        ratio: target compression ratio relative to the input dtype.
        bits: residual widths the allocator may choose; ``0`` means no residual.
        dtype: storage dtype of the Tucker factors.
        distribution: sampling law of the residual rotation.
        symmetric: symmetric (mid-rise) residual quantisation.
        per_channel: per-channel residual scales.
        group_size: per-row residual group size when not per-channel.
        seed: base seed for residual rotations.
        allocator: budget allocator; defaults to :class:`Bisect` at ``ratio``.
        projections: rotation cache shared by this instance's codecs, for
            encoding and :meth:`restore` alike.
        calibrations: Gaussian noise models, one per head dimension.
    """

    method: ClassVar[str] = "jolt"
    family: ClassVar[Family] = Family.LOW_RANK
    factor_dtypes: ClassVar[tuple[torch.dtype, ...]] = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    )

    ratio: float = 3.0
    bits: tuple[int, ...] = (0, 2, 4, 8)
    dtype: torch.dtype = torch.float16
    distribution: Distribution = "gaussian"
    symmetric: bool = True
    per_channel: bool = True
    group_size: int | None = None
    seed: int = 0
    allocator: Allocator | None = field(default=None, repr=False)
    projections: ProjectionCache = field(
        default_factory=ProjectionCache, init=False, compare=False, repr=False
    )
    calibrations: dict[int, QuantisationNoise] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        """Validate options and build the default allocator."""
        super().__post_init__()
        if self.ratio <= 1.0:
            raise MethodConfigError(self.method, "ratio", f"must be > 1.0; got {self.ratio}")
        widths = tuple(sorted({int(width) for width in self.bits}))
        if not widths or not set(widths) <= {0, 2, 4, 8}:
            raise MethodConfigError(
                self.method, "bits", f"must be a non-empty subset of (0, 2, 4, 8); got {self.bits}"
            )
        if self.dtype not in self.factor_dtypes:
            raise MethodConfigError(
                self.method, "dtype", f"must be one of {self.factor_dtypes}; got {self.dtype}"
            )
        if self.distribution not in ("gaussian", "rademacher"):
            raise MethodConfigError(
                self.method, "distribution", f"unknown distribution {self.distribution!r}"
            )
        self.bits = widths
        if self.allocator is None:
            self.allocator = Bisect(self.ratio)

    # ------------------------------------------------------------------
    # Variation points
    # ------------------------------------------------------------------

    def tucker(self, x: torch.Tensor) -> PartialTucker:
        """Return the decomposition strategy for ``x`` (exact SVD on both modes).

        Exact SVD needs nothing from ``x``; subclasses such as :class:`Flash`
        size their sketches from its shape.
        """
        del x
        return PartialTucker()

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def cost_model(self, x: torch.Tensor) -> CostModel:
        """Exact byte model for inputs shaped and typed like ``x``."""
        return CostModel(
            element_bytes=x.element_size(),
            factor_bytes=self.dtype.itemsize,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
            group_size=self.group_size,
        )

    def noise(self, features: int) -> QuantisationNoise:
        """Gaussian-calibrated noise for ``features``-wide rows, for unmeasured cells.

        Calibrated once per width and kept in :attr:`calibrations`.
        """
        noise = self.calibrations.get(features)
        if noise is None:
            noise = QuantisationNoise.calibrate(
                self.bits,
                symmetric=self.symmetric,
                per_channel=self.per_channel,
                group_size=self.group_size,
                features=features,
            )
            self.calibrations[features] = noise
        return noise

    def codec(self, bits: int, kind: str, rotate: bool = True) -> ResidualCodec:
        """Residual codec for one side at ``bits``, rotating if ``rotate``."""
        return ResidualCodec(
            bits=bits,
            seed=self.cell_seed(kind),
            distribution=self.distribution,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
            group_size=self.group_size,
            rotate=rotate,
            projections=self.projections,
        )

    def cell_seed(self, kind: str) -> int:
        """Independent rotation seed per side: keys even, values odd."""
        return 2 * self.seed + (0 if kind == "key" else 1)

    def calibrate(
        self, x: torch.Tensor, kind: str, spectrum: Spectrum
    ) -> tuple[QuantisationNoise, Rotation]:
        """Measure this cell's quantisation noise with the real residual codec.

        ``raw`` noise comes from coding ``x`` itself and casting back to its
        dtype, exactly as a rank ``(0, 0)`` payload decodes, so it is exact for
        that candidate. ``residual`` noise comes from coding the residual of a
        pilot truncation at ``(T/8, dh/2)``, which on real caches is spikier
        than Gaussian data. The pilot is placed at ``spectrum``'s predicted
        truncation for its ranks, the axis :meth:`QuantisationNoise.of`
        interpolates along.

        Every width is coded with and without rotation, and the lower error
        is kept for each regime. Rotation costs no bytes, so rank ``(0, 0)``
        is then at least as accurate as plain per-channel integer
        quantisation at the same size.

        Returns:
            The measured noise and the rotation choices it was measured with.
        """
        heads, tokens, features = (int(size) for size in x.shape)
        shape = (heads, tokens, features)
        source = x.to(torch.float32)
        pilot = self.tucker(x).decompose(
            x, r_token=max(1, tokens // 8), r_feature=max(1, features // 2)
        )
        residual = source - PartialTucker.reconstruct(pilot, shape)
        raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        truncated: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        rotation = Rotation()
        for width in self.bits:
            if width == 0:
                continue
            raw[width], rotation.raw[width] = self.best_coding(x, source, width, kind)
            truncated[width], rotation.residual[width] = self.best_coding(
                residual, residual, width, kind
            )
        ranks = pilot.core.shape
        at = spectrum.truncation_error(torch.tensor([ranks[1]]), torch.tensor([ranks[2]]))
        noise = QuantisationNoise.measure(raw, truncated, pilot=float(at[0]))
        log.debug("jolt %s rotation raw=%s residual=%s", kind, rotation.raw, rotation.residual)
        return noise, rotation

    def best_coding(
        self, target: torch.Tensor, source: torch.Tensor, width: int, kind: str
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], bool]:
        """Code ``source`` at ``width`` with and without rotation; keep the better.

        Args:
            target: what the reconstruction is compared with; its dtype is
                the one the reconstruction is cast back to.
            source: float32 tensor to code.
            width: residual bit-width.
            kind: ``"key"`` or ``"value"`` (selects the rotation seed).

        Returns:
            ``((target, reconstruction), rotate)`` for the lower-error choice.
        """
        shape = (int(source.shape[0]), int(source.shape[1]), int(source.shape[2]))
        best: tuple[float, tuple[torch.Tensor, torch.Tensor], bool] | None = None
        for rotate in (True, False):
            codec = self.codec(width, kind, rotate)
            restored = codec.decode(codec.encode(source), shape).to(target.dtype)
            error = float(torch.linalg.vector_norm(target.float() - restored.float()))
            if best is None or error < best[0]:
                best = (error, (target, restored), rotate)
        assert best is not None
        return best[1], best[2]

    def cells(self, tensors: dict[str, torch.Tensor]) -> list[Cell]:
        """Measured allocation targets, one per named tensor."""
        cells = []
        for kind, x in tensors.items():
            spectrum = Spectrum.from_tensor(x)
            noise, rotation = self.calibrate(x, kind, spectrum)
            cells.append(
                Cell(
                    shape=(int(x.shape[0]), int(x.shape[1]), int(x.shape[2])),
                    kind=kind,
                    spectrum=spectrum,
                    bits=self.bits,
                    noise=noise,
                    rotation=rotation,
                )
            )
        return cells

    # ------------------------------------------------------------------
    # Compress
    # ------------------------------------------------------------------

    def encode_pair(
        self, key: torch.Tensor, value: torch.Tensor, budget: Budget
    ) -> tuple[Payload, Payload]:
        """Allocate jointly across K and V so the pair, sinks included, meets :attr:`ratio`."""
        rest = 2 * key.numel() * key.element_size()
        key_payload, value_payload = self.encode_all(
            {"key": key, "value": value}, ratio=budget.ratio(self.ratio, rest)
        )
        return key_payload, value_payload

    def details(self, key_payload: Payload, value_payload: Payload) -> dict[str, Any]:
        """The picks for K and V and the requested ratio."""
        return {
            "key_pick": self.summary(key_payload),
            "value_pick": self.summary(value_payload),
            "target_ratio": self.ratio,
        }

    def encode(self, x: torch.Tensor, kind: str) -> Payload:
        """Allocate for a single tensor and encode it."""
        (payload,) = self.encode_all({kind: x})
        return payload

    def encode_all(
        self, tensors: dict[str, torch.Tensor], ratio: float | None = None
    ) -> list[Payload]:
        """Allocate across ``tensors``, encode, and keep the verified-better result.

        Args:
            tensors: kind -> tensor of shape ``(m, T, dh)``.
            ratio: ratio to allocate for; the allocator's own when ``None``.
        """
        assert self.allocator is not None
        allocator = self.allocator
        if ratio is not None and ratio != allocator.target_ratio:
            allocator = replace(allocator, target_ratio=ratio)
        cells = self.cells(tensors)
        cost = self.cost_model(next(iter(tensors.values())))
        noise = self.noise(int(next(iter(tensors.values())).shape[-1]))
        plan = allocator.optimize(cells, cost, noise)
        log.debug(
            "jolt plan target=%.3f achieved=%.3f predicted=%.3e picks=%s",
            plan.target_ratio,
            plan.achieved_ratio,
            plan.predicted_error,
            plan.allocations,
        )
        sources = list(tensors.values())
        payloads = [
            self.encode_pick(x, cell.kind, pick, cell.rotation.applies(pick))
            for x, cell, pick in zip(sources, cells, plan.allocations, strict=True)
        ]
        measured = sum(
            self.relative_error(x, payload) for x, payload in zip(sources, payloads, strict=True)
        )
        residual_only = replace(allocator, grid=replace(allocator.grid, factored=False))
        fallback = residual_only.attempt(cells, cost, noise)
        if isinstance(fallback, AllocatorNoFeasibleError):
            log.debug("jolt: residual-only plan infeasible at this budget; keeping factored plan")
            return payloads
        exact = sum(pick.error for pick in fallback.allocations)
        if exact >= measured:
            return payloads
        log.info(
            "jolt: measured error %.3e exceeds residual-only %.3e at the same budget; using %s",
            measured / len(cells),
            exact / len(cells),
            [pick.bits for pick in fallback.allocations],
        )
        return [
            self.encode_pick(x, cell.kind, pick, cell.rotation.applies(pick))
            for x, cell, pick in zip(sources, cells, fallback.allocations, strict=True)
        ]

    def encode_pick(self, x: torch.Tensor, kind: str, pick: Pick, rotate: bool = True) -> Payload:
        """Encode ``x`` with the ranks and residual width in ``pick``.

        Rank ``(0, 0)`` stores no Tucker factors: the payload is the coded
        residual of ``x`` itself. ``rotate`` selects the residual codec's
        rotation (see :class:`Rotation`).
        """
        stored: dict[str, torch.Tensor] = {}
        metadata: dict[str, object] = {
            "r_token": 0,
            "r_feature": 0,
            "bits": pick.bits,
            "core_dtype": str(self.dtype).removeprefix("torch."),
            "token_tail_mass": 1.0,
            "feature_tail_mass": 1.0,
            "residual_bits": 0,
        }
        if pick.r_token > 0 and pick.r_feature > 0:
            factors = self.tucker(x).decompose(x, r_token=pick.r_token, r_feature=pick.r_feature)
            stored = factors.tensors(self.dtype)
            metadata.update(
                r_token=factors.r_token,
                r_feature=factors.r_feature,
                token_tail_mass=factors.token_tail_mass,
                feature_tail_mass=factors.feature_tail_mass,
            )
        if pick.bits > 0:
            codec = self.codec(pick.bits, kind, rotate)
            residual = x.to(torch.float32) - self.expand(stored, x.shape, x.device)
            stored.update(codec.encode(residual))
            metadata.update(codec.metadata())
        return self.package(x, metadata, stored)

    def relative_error(self, x: torch.Tensor, payload: Payload) -> float:
        """Measured squared relative error of ``payload`` against ``x``."""
        source = x.float()
        energy = float(torch.linalg.vector_norm(source) ** 2)
        if energy <= 0.0:
            return 0.0
        restored = self.reconstruct(payload).float()
        return float(torch.linalg.vector_norm(source - restored) ** 2) / energy

    @staticmethod
    def summary(payload: Payload) -> tuple[object, ...]:
        """``(r_token, r_feature, bits)`` recorded in ``payload``."""
        return tuple(payload.metadata[name] for name in ("r_token", "r_feature", "bits"))

    # ------------------------------------------------------------------
    # Restore
    # ------------------------------------------------------------------

    @staticmethod
    def expand(
        data: dict[str, torch.Tensor],
        shape: tuple[int, ...] | torch.Size,
        device: torch.device,
    ) -> torch.Tensor:
        """Float32 Tucker reconstruction from stored payload tensors (zeros without factors)."""
        factors = Tucker.from_tensors(data)
        if factors is None:
            return torch.zeros(tuple(shape), dtype=torch.float32, device=device)
        return PartialTucker.reconstruct(factors, shape)

    def reconstruct(self, payload: Payload) -> torch.Tensor:
        """Tucker reconstruction plus the decoded residual, cast to the input dtype."""
        shape = tuple(int(size) for size in payload.shape)
        device = next(iter(payload.data.values())).device
        restored = self.expand(payload.data, shape, device)
        codec = ResidualCodec.from_metadata(payload.metadata, self.projections)
        if codec is not None:
            restored = restored + codec.decode(payload.data, (shape[0], shape[1], shape[2]))
        return restored.to(payload.dtype)
