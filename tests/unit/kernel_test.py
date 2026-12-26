"""Tests for the optional Triton Tucker kernel, its fallbacks and einsum parity.

The parity tests need CUDA and Triton and are skipped otherwise; without them
the Triton backend must refuse loudly rather than fall back silently.
"""

from __future__ import annotations

import pytest
import torch

from kvfold.core.tucker import PartialTucker, Tucker
from kvfold.errors import KernelNotAvailableError
from kvfold.kernel.triton import TritonTucker

AVAILABLE = TritonTucker.available()


@pytest.fixture
def factors() -> Tucker:
    """Random Tucker factors for an ``(8, 128, 64)`` tensor on CUDA when available."""
    device = torch.device("cuda") if AVAILABLE else torch.device("cpu")
    generator = torch.Generator().manual_seed(0)
    return Tucker(
        core=torch.randn(8, 16, 16, generator=generator).to(device),
        u_token=torch.randn(128, 16, generator=generator).to(device),
        u_feature=torch.randn(64, 16, generator=generator).to(device),
    )


class TestTile:
    """Power-of-two tiling covers every rank without truncation."""

    @pytest.mark.parametrize(
        ("rank", "tile"), [(1, 1), (2, 2), (3, 4), (12, 16), (64, 64), (65, 128)]
    )
    def test_tile_is_smallest_power_of_two(self, rank: int, tile: int) -> None:
        assert TritonTucker.tile(rank) == tile

    def test_supports_rejects_tiles_beyond_register_budget(self) -> None:
        assert TritonTucker.supports(64, 64)
        assert not TritonTucker.supports(128, 64)


def test_available_is_boolean() -> None:
    assert isinstance(AVAILABLE, bool)


@pytest.mark.skipif(AVAILABLE, reason="checks behaviour without Triton + CUDA")
def test_triton_backend_without_kernel_raises(factors: Tucker) -> None:
    with pytest.raises(KernelNotAvailableError):
        PartialTucker.reconstruct(factors, (8, 128, 64), backend="triton")


@pytest.mark.gpu
@pytest.mark.skipif(not AVAILABLE, reason="CUDA + Triton required")
@pytest.mark.parametrize(("r_token", "r_feature"), [(1, 1), (12, 40), (64, 64)])
def test_triton_matches_einsum(r_token: int, r_feature: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    core = torch.randn(4, r_token, r_feature, device="cuda", generator=generator)
    u_token = torch.randn(96, r_token, device="cuda", generator=generator)
    u_feature = torch.randn(64, r_feature, device="cuda", generator=generator)
    expected = torch.einsum("mar,ta,dr->mtd", core, u_token, u_feature)
    torch.testing.assert_close(TritonTucker.reconstruct(core, u_token, u_feature), expected)


@pytest.mark.gpu
@pytest.mark.skipif(not AVAILABLE, reason="CUDA + Triton required")
def test_partial_tucker_triton_backend_matches_torch(factors: Tucker) -> None:
    reference = PartialTucker.reconstruct(factors, (8, 128, 64), backend="torch")
    fused = PartialTucker.reconstruct(factors, (8, 128, 64), backend="triton")
    assert fused.shape == (8, 128, 64)
    # float32 accumulation in a different order: 1e-5 relative is generous.
    error = float(torch.linalg.norm(fused - reference) / torch.linalg.norm(reference))
    assert error < 1e-5
