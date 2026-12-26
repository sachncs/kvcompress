"""Partial Tucker decomposition via sequentially truncated HOSVD (ST-HOSVD).

One layer's cache is a third-order tensor ``X ∈ R^{m × T × dh}`` where ``m``
merges heads (and batch), ``T`` is the token axis and ``dh`` the head
dimension. JoLT keeps mode 0 at identity and truncates only the token and
feature modes:

    X̂ = core ×₂ U_T ×₃ U_d = einsum("mar,ta,dr->mtd", core, U_T, U_d)

:class:`PartialTucker` truncates the (small) feature mode first, projects,
then truncates the token mode of the projected tensor, which bounds the token
SVD at ``T × m·rd``. Each mode uses its own :class:`~kvfold.core.svd.Decomposer`,
so a variant can swap the token-mode SVD for a randomised one without touching
the rest of the pipeline.

Einsum labels use ``a`` for the token rank and ``r`` for the feature rank so
they never collide with the ``t``/``d`` axis labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import torch

from kvfold.core.svd import Decomposer, Exact
from kvfold.errors import ShapeError

__all__ = ["ModeUnfolding", "PartialTucker", "Tucker"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tucker:
    """Partial Tucker factors.

    Attributes:
        core: ``(m, rT, rd)`` core tensor.
        u_token: ``(T, rT)`` token basis with orthonormal columns.
        u_feature: ``(dh, rd)`` feature basis with orthonormal columns.
        token_tail_mass: fraction of token-mode energy discarded.
        feature_tail_mass: fraction of feature-mode energy discarded.
    """

    core: torch.Tensor
    u_token: torch.Tensor
    u_feature: torch.Tensor
    token_tail_mass: float = 0.0
    feature_tail_mass: float = 0.0

    @property
    def r_token(self) -> int:
        """Token-mode rank ``rT``."""
        return int(self.u_token.shape[1])

    @property
    def r_feature(self) -> int:
        """Feature-mode rank ``rd``."""
        return int(self.u_feature.shape[1])

    def tensors(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Payload tensors storing these factors in ``dtype``.

        The core is divided by ``core_scale = max |G|`` (kept in float32), so
        a half-precision core cannot overflow.

        Args:
            dtype: storage dtype of the core and both bases.

        Returns:
            ``core``, ``core_scale``, ``u_token`` and ``u_feature``.
        """
        core_scale = self.core.abs().amax().to(torch.float32).clamp(min=1e-30)
        return {
            "core": (self.core / core_scale).to(dtype).contiguous(),
            "core_scale": core_scale.reshape(()),
            "u_token": self.u_token.to(dtype).contiguous(),
            "u_feature": self.u_feature.to(dtype).contiguous(),
        }

    @classmethod
    def from_tensors(cls, data: dict[str, torch.Tensor]) -> Tucker | None:
        """Inverse of :meth:`tensors`, in float32; ``None`` if ``data`` stores no factors.

        Args:
            data: payload tensors.

        Returns:
            The float32 factors, or ``None``.
        """
        if "core" not in data:
            return None
        return cls(
            core=data["core"].to(torch.float32) * data["core_scale"].to(torch.float32),
            u_token=data["u_token"].to(torch.float32),
            u_feature=data["u_feature"].to(torch.float32),
        )

    @property
    def bytes_factors(self) -> int:
        """Bytes of the core and both bases at their current dtypes."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.core, self.u_token, self.u_feature)
        )


class ModeUnfolding:
    """Mode-n unfolding and folding of 3-D tensors."""

    @staticmethod
    def unfold(x: torch.Tensor, mode: int) -> torch.Tensor:
        """Arrange the mode-``mode`` fibres of a 3-D tensor as rows.

        Raises:
            ShapeError: if ``x`` is not 3-D.
        """
        if x.dim() != 3:
            raise ShapeError(f"unfold expects a 3-D tensor, got {tuple(x.shape)}")
        return torch.moveaxis(x, mode, 0).reshape(x.shape[mode], -1)

    @staticmethod
    def fold(matrix: torch.Tensor, mode: int, shape: tuple[int, int, int]) -> torch.Tensor:
        """Inverse of :meth:`unfold`.

        Raises:
            ShapeError: if ``shape`` is not 3-D.
        """
        if len(shape) != 3:
            raise ShapeError(f"shape must have 3 dims, got {shape}")
        others = [size for axis, size in enumerate(shape) if axis != mode]
        full = matrix.reshape(shape[mode], *others)
        return torch.moveaxis(full, 0, mode).contiguous()


@dataclass(frozen=True)
class PartialTucker:
    """ST-HOSVD with the head mode pinned to identity.

    Attributes:
        feature_decomposer: SVD strategy for the feature mode.
        token_decomposer: SVD strategy for the token mode.
    """

    feature_decomposer: Decomposer = field(default_factory=Exact)
    token_decomposer: Decomposer = field(default_factory=Exact)

    def decompose(
        self, x: torch.Tensor, *, r_token: int | None = None, r_feature: int | None = None
    ) -> Tucker:
        """Factorise ``x`` of shape ``(m, T, dh)`` at ranks ``(r_token, r_feature)``.

        Ranks are clamped to what the unfoldings can carry:
        ``r_feature <= min(dh, m·T)`` and ``r_token <= min(T, m·r_feature)``
        (the token SVD runs on the ``(T, m·r_feature)`` projected unfolding).
        ``None`` requests the largest such rank.

        Raises:
            ShapeError: if ``x`` is not 3-D.
        """
        if x.dim() != 3:
            raise ShapeError(f"x must be 3-D, got {tuple(x.shape)}")
        heads, tokens, features = (int(size) for size in x.shape)
        # Half precision would overflow the core (its leading entry is about
        # ‖X‖ per head); factors stay float32 until the caller stores them.
        if x.dtype not in (torch.float32, torch.float64):
            x = x.float()
        rank_feature = self.limit(r_feature, features, heads * tokens)
        rank_token = self.limit(r_token, tokens, heads * rank_feature)

        feature_svd = self.feature_decomposer.decompose(
            ModeUnfolding.unfold(x, 2), rank=rank_feature
        )
        u_feature = feature_svd.u
        projected = torch.einsum("mtd,dr->mtr", x, u_feature)
        token_svd = self.token_decomposer.decompose(
            ModeUnfolding.unfold(projected, 1), rank=rank_token
        )
        u_token = token_svd.u
        core = torch.einsum("mtr,ta->mar", projected, u_token)
        log.debug(
            "partial tucker shape=%s ranks=(%d, %d) tails=(%.3e, %.3e)",
            tuple(x.shape),
            rank_token,
            rank_feature,
            token_svd.tail_mass,
            feature_svd.tail_mass,
        )
        return Tucker(
            core=core.contiguous(),
            u_token=u_token.contiguous(),
            u_feature=u_feature.contiguous(),
            token_tail_mass=token_svd.tail_mass,
            feature_tail_mass=feature_svd.tail_mass,
        )

    @staticmethod
    def limit(requested: int | None, axis: int, unfolded: int) -> int:
        """Clamp ``requested`` to ``[1, min(axis, unfolded)]`` (``None`` → the maximum)."""
        ceiling = min(axis, unfolded)
        return ceiling if requested is None else max(1, min(int(requested), ceiling))

    @staticmethod
    def reconstruct(
        factors: Tucker,
        shape: tuple[int, ...] | torch.Size,
        *,
        backend: Literal["torch", "triton"] = "torch",
    ) -> torch.Tensor:
        """Rebuild ``X̂`` of ``shape`` from ``factors``.

        Raises:
            ShapeError: if the factor shapes do not match ``shape``.
            KernelNotAvailableError: if ``backend="triton"`` and Triton is missing.
        """
        m, tokens, features = (int(size) for size in shape)
        expected = {
            "core": (factors.core, (m, factors.r_token, factors.r_feature)),
            "u_token": (factors.u_token, (tokens, factors.r_token)),
            "u_feature": (factors.u_feature, (features, factors.r_feature)),
        }
        for name, (tensor, want) in expected.items():
            if tuple(tensor.shape) != want:
                raise ShapeError(f"{name} shape {tuple(tensor.shape)} != expected {want}")
        if backend == "triton":
            from kvfold.kernel.triton.tucker import TritonTucker

            return TritonTucker.reconstruct(factors.core, factors.u_token, factors.u_feature)
        return torch.einsum("mar,ta,dr->mtd", factors.core, factors.u_token, factors.u_feature)
