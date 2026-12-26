"""Tests for the optional Triton Tucker kernel and its fallbacks."""

from __future__ import annotations

import pytest
import torch

from kvfold.core.tucker import PartialTucker, Tucker
from kvfold.errors import KernelNotAvailableError
from kvfold.kernel.triton import TritonTucker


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
    assert isinstance(TritonTucker.available(), bool)


@pytest.mark.skipif(TritonTucker.available(), reason="checks behaviour without Triton/CUDA")
def test_triton_backend_raises_without_triton() -> None:
    factors = Tucker(
        core=torch.randn(2, 3, 4), u_token=torch.randn(5, 3), u_feature=torch.randn(6, 4)
    )
    with pytest.raises(KernelNotAvailableError):
        PartialTucker.reconstruct(factors, (2, 5, 6), backend="triton")


@pytest.mark.gpu
@pytest.mark.skipif(not TritonTucker.available(), reason="needs Triton and CUDA")
@pytest.mark.parametrize(("r_token", "r_feature"), [(1, 1), (12, 40), (64, 64)])
def test_triton_matches_einsum(r_token: int, r_feature: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    core = torch.randn(4, r_token, r_feature, device="cuda", generator=generator)
    u_token = torch.randn(96, r_token, device="cuda", generator=generator)
    u_feature = torch.randn(64, r_feature, device="cuda", generator=generator)
    expected = torch.einsum("mar,ta,dr->mtd", core, u_token, u_feature)
    torch.testing.assert_close(TritonTucker.reconstruct(core, u_token, u_feature), expected)
