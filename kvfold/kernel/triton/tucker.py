"""Fused Tucker reconstruction in Triton (CUDA only).

Computes ``X̂[m, t, d] = Σ_{a, r} core[m, a, r] · U_T[t, a] · U_d[d, r]`` with
one program per output element. Each program loads the full ``(r_T, r_d)``
core slice as one power-of-two tile, so ranks are never truncated; tiles
larger than :attr:`TritonTucker.max_tile` elements would spill registers and
are rejected by :meth:`TritonTucker.supports` (callers then use ``einsum``).

The kernel is compiled lazily on first use and cached on the class.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, ClassVar

import torch

from kvfold.errors import KernelNotAvailableError

__all__ = ["TritonTucker"]

log = logging.getLogger(__name__)


class TritonTucker:
    """Lazily compiled Triton kernel for Tucker reconstruction."""

    max_tile: ClassVar[int] = 4096
    kernel: ClassVar[Any] = None
    lock: ClassVar[threading.Lock] = threading.Lock()

    @staticmethod
    def available() -> bool:
        """``True`` when Triton is importable and a CUDA device is present."""
        try:
            import triton  # noqa: F401
        except ImportError:
            log.debug("Triton is not installed; the fused Tucker kernel is unavailable")
            return False
        return torch.cuda.is_available()

    @staticmethod
    def tile(rank: int) -> int:
        """Smallest power of two holding ``rank`` (``tl.arange`` needs powers of two)."""
        return 1 << max(0, int(rank) - 1).bit_length()

    @classmethod
    def supports(cls, r_token: int, r_feature: int) -> bool:
        """Whether one ``(r_token, r_feature)`` tile fits the register budget."""
        return cls.tile(r_token) * cls.tile(r_feature) <= cls.max_tile

    @classmethod
    def compile(cls) -> Any:
        """Return the compiled kernel, compiling it on first call.

        Raises:
            KernelNotAvailableError: if Triton or CUDA is unavailable.
        """
        if not cls.available():
            raise KernelNotAvailableError(backend="triton", required="triton package and CUDA")
        with cls.lock:
            if cls.kernel is None:
                import triton
                import triton.language as tl

                @triton.jit
                def reconstruct(
                    core_ptr,
                    u_token_ptr,
                    u_feature_ptr,
                    out_ptr,
                    tokens,
                    features,
                    r_token,
                    r_feature,
                    block_token: tl.constexpr,
                    block_feature: tl.constexpr,
                ):
                    head = tl.program_id(0)
                    token = tl.program_id(1)
                    feature = tl.program_id(2)
                    rows = tl.arange(0, block_token)
                    columns = tl.arange(0, block_feature)
                    u_t = tl.load(
                        u_token_ptr + token * r_token + rows, mask=rows < r_token, other=0.0
                    )
                    u_d = tl.load(
                        u_feature_ptr + feature * r_feature + columns,
                        mask=columns < r_feature,
                        other=0.0,
                    )
                    core = tl.load(
                        core_ptr
                        + head * r_token * r_feature
                        + rows[:, None] * r_feature
                        + columns[None, :],
                        mask=(rows[:, None] < r_token) & (columns[None, :] < r_feature),
                        other=0.0,
                    )
                    mixed = tl.sum(core * u_t[:, None], axis=0)
                    value = tl.sum(mixed * u_d, axis=0)
                    tl.store(out_ptr + head * tokens * features + token * features + feature, value)

                cls.kernel = reconstruct
                log.info("compiled Triton Tucker reconstruction kernel")
        return cls.kernel

    @classmethod
    def reconstruct(
        cls, core: torch.Tensor, u_token: torch.Tensor, u_feature: torch.Tensor
    ) -> torch.Tensor:
        """``einsum("mar,ta,dr->mtd")`` on the GPU.

        Raises:
            KernelNotAvailableError: if Triton/CUDA is unavailable or the
                ranks exceed one register tile.
        """
        heads, r_token, r_feature = (int(size) for size in core.shape)
        if not cls.supports(r_token, r_feature):
            raise KernelNotAvailableError(
                backend="triton", required=f"ranks with tile <= {cls.max_tile} elements"
            )
        kernel = cls.compile()
        tokens, features = int(u_token.shape[0]), int(u_feature.shape[0])
        out = torch.empty((heads, tokens, features), dtype=core.dtype, device=core.device)
        kernel[(heads, tokens, features)](
            core.contiguous(),
            u_token.contiguous(),
            u_feature.contiguous(),
            out,
            tokens,
            features,
            r_token,
            r_feature,
            block_token=cls.tile(r_token),
            block_feature=cls.tile(r_feature),
        )
        return out
