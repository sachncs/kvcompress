"""Tests for :mod:`kvfold.core.tucker`: mode unfoldings and partial Tucker (ST-HOSVD)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core.svd import Randomized
from kvfold.core.tucker import ModeUnfolding, PartialTucker, Tucker
from kvfold.errors import ShapeError


@pytest.fixture
def tensor() -> torch.Tensor:
    """A dense Gaussian ``(3, 40, 16)`` tensor."""
    return torch.randn(3, 40, 16, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def low_rank() -> torch.Tensor:
    """A ``(4, 120, 32)`` tensor with exact multilinear ranks ``(rT, rd) = (3, 5)``."""
    generator = torch.Generator().manual_seed(1)
    core = torch.randn(4, 3, 5, generator=generator)
    u_token = torch.randn(120, 3, generator=generator)
    u_feature = torch.randn(32, 5, generator=generator)
    return torch.einsum("mar,ta,dr->mtd", core, u_token, u_feature)


class TestModeUnfolding:
    @pytest.mark.parametrize("mode", [0, 1, 2])
    def test_fold_inverts_unfold(self, tensor: torch.Tensor, mode: int) -> None:
        unfolded = ModeUnfolding.unfold(tensor, mode)
        assert unfolded.shape == (tensor.shape[mode], tensor.numel() // tensor.shape[mode])
        assert torch.equal(ModeUnfolding.fold(unfolded, mode, (3, 40, 16)), tensor)

    def test_rows_are_mode_fibres(self, tensor: torch.Tensor) -> None:
        unfolded = ModeUnfolding.unfold(tensor, 1)
        assert torch.equal(unfolded[7], tensor[:, 7, :].reshape(-1))

    def test_unfold_rejects_non_3d(self) -> None:
        with pytest.raises(ShapeError, match="3-D"):
            ModeUnfolding.unfold(torch.zeros(2, 3), 0)

    def test_fold_rejects_non_3d_shape(self) -> None:
        with pytest.raises(ShapeError, match="3 dims"):
            ModeUnfolding.fold(torch.zeros(2, 3), 0, (2, 3))  # type: ignore[arg-type]


class TestPartialTucker:
    def test_full_rank_reconstructs_exactly(
        self, tensor: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        factors = PartialTucker().decompose(tensor)
        assert (factors.r_token, factors.r_feature) == (40, 16)
        restored = PartialTucker.reconstruct(factors, tensor.shape)
        # Orthogonal projections in float32: round-off is ~1e-6 relative.
        assert relative_error(restored, tensor) < 1e-4
        assert factors.token_tail_mass == pytest.approx(0.0, abs=1e-6)
        assert factors.feature_tail_mass == pytest.approx(0.0, abs=1e-6)

    def test_bases_are_orthonormal(self, tensor: torch.Tensor) -> None:
        factors = PartialTucker().decompose(tensor, r_token=9, r_feature=6)
        assert factors.core.shape == (3, 9, 6)
        assert torch.allclose(factors.u_token.t() @ factors.u_token, torch.eye(9), atol=1e-5)
        assert torch.allclose(factors.u_feature.t() @ factors.u_feature, torch.eye(6), atol=1e-5)

    @pytest.mark.parametrize(
        ("r_token", "r_feature", "expected"),
        # The projected token unfolding is (T, m * rd), so the token rank is
        # also bounded by m * rd: (None, 4) on m = 3 gives 12, not T = 40.
        [(0, 0, (1, 1)), (-2, 3, (1, 3)), (1000, 1000, (40, 16)), (None, 4, (12, 4))],
    )
    def test_ranks_are_clamped(
        self,
        tensor: torch.Tensor,
        r_token: int | None,
        r_feature: int | None,
        expected: tuple[int, int],
    ) -> None:
        factors = PartialTucker().decompose(tensor, r_token=r_token, r_feature=r_feature)
        assert (factors.r_token, factors.r_feature) == expected

    def test_tail_masses_match_discarded_energy(self, tensor: torch.Tensor) -> None:
        factors = PartialTucker().decompose(tensor, r_token=10, r_feature=7)
        feature_energy = torch.linalg.svdvals(ModeUnfolding.unfold(tensor, 2)) ** 2
        expected_feature = float(feature_energy[7:].sum() / feature_energy.sum())
        projected = torch.einsum("mtd,dr->mtr", tensor, factors.u_feature)
        token_energy = torch.linalg.svdvals(ModeUnfolding.unfold(projected, 1)) ** 2
        expected_token = float(token_energy[10:].sum() / token_energy.sum())
        assert factors.feature_tail_mass == pytest.approx(expected_feature, rel=1e-4)
        assert factors.token_tail_mass == pytest.approx(expected_token, rel=1e-4)

    def test_error_decomposes_into_the_two_tails(
        self, tensor: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        factors = PartialTucker().decompose(tensor, r_token=12, r_feature=5)
        restored = PartialTucker.reconstruct(factors, tensor.shape)
        projected_energy = float(
            (torch.einsum("mtd,dr->mtr", tensor, factors.u_feature) ** 2).sum()
        )
        total_energy = float((tensor**2).sum())
        # ST-HOSVD error splits into orthogonal parts: the feature truncation plus
        # the token truncation of the already projected tensor.
        expected = factors.feature_tail_mass + factors.token_tail_mass * (
            projected_energy / total_energy
        )
        assert relative_error(restored, tensor) ** 2 == pytest.approx(expected, rel=1e-3)

    def test_error_decreases_with_rank(
        self, tensor: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        errors = [
            relative_error(
                PartialTucker.reconstruct(
                    PartialTucker().decompose(tensor, r_token=rank, r_feature=rank), tensor.shape
                ),
                tensor,
            )
            for rank in (2, 6, 12, 16)
        ]
        assert errors == sorted(errors, reverse=True)
        assert errors[0] > errors[-1]

    def test_low_rank_input_is_recovered(
        self, low_rank: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        factors = PartialTucker().decompose(low_rank, r_token=3, r_feature=5)
        restored = PartialTucker.reconstruct(factors, low_rank.shape)
        assert relative_error(restored, low_rank) < 1e-4

    def test_randomized_token_mode_matches_exact_on_low_rank(
        self, low_rank: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        exact = PartialTucker().decompose(low_rank, r_token=3, r_feature=5)
        randomized = PartialTucker(token_decomposer=Randomized(seed=0)).decompose(
            low_rank, r_token=3, r_feature=5
        )
        exact_restored = PartialTucker.reconstruct(exact, low_rank.shape)
        randomized_restored = PartialTucker.reconstruct(randomized, low_rank.shape)
        # Exactly rank-3 token mode: the sketch captures the range up to round-off.
        assert relative_error(randomized_restored, exact_restored) < 1e-4

    def test_rejects_non_3d(self) -> None:
        with pytest.raises(ShapeError, match="3-D"):
            PartialTucker().decompose(torch.zeros(4, 4))

    def test_reconstruct_rejects_mismatched_shape(self, tensor: torch.Tensor) -> None:
        factors = PartialTucker().decompose(tensor, r_token=4, r_feature=4)
        with pytest.raises(ShapeError, match="u_token shape"):
            PartialTucker.reconstruct(factors, (3, 41, 16))


class TestTucker:
    def test_ranks_and_factor_bytes(self) -> None:
        factors = Tucker(
            core=torch.zeros(2, 3, 4, dtype=torch.float16),
            u_token=torch.zeros(10, 3, dtype=torch.float16),
            u_feature=torch.zeros(8, 4, dtype=torch.float32),
        )
        assert (factors.r_token, factors.r_feature) == (3, 4)
        assert factors.bytes_factors == 24 * 2 + 30 * 2 + 32 * 4
