"""Tests for :mod:`kvfold.core.svd`: exact and randomised truncated SVD."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core.svd import Decomposer, Decomposition, Exact, Randomized
from kvfold.errors import ShapeError


@pytest.fixture
def matrix() -> torch.Tensor:
    """A dense ``(60, 40)`` Gaussian matrix."""
    return torch.randn(60, 40, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def low_rank() -> torch.Tensor:
    """An exactly rank-5 ``(200, 80)`` matrix."""
    generator = torch.Generator().manual_seed(1)
    return torch.randn(200, 5, generator=generator) @ torch.randn(5, 80, generator=generator)


class TestDecomposition:
    def test_tail_fraction(self) -> None:
        s = torch.tensor([3.0, 2.0, 1.0])
        assert Decomposition.tail_fraction(s, 1) == pytest.approx(5 / 14)
        assert Decomposition.tail_fraction(s, 3) == 0.0
        assert Decomposition.tail_fraction(s, 10) == 0.0

    def test_tail_fraction_of_zero_spectrum(self) -> None:
        assert Decomposition.tail_fraction(torch.zeros(4), 1) == 0.0

    def test_rank_and_reconstruct(self) -> None:
        decomposition = Decomposition(
            u=torch.eye(3)[:, :2], s=torch.tensor([2.0, 1.0]), vh=torch.eye(2, 4), tail_mass=0.0
        )
        assert decomposition.rank == 2
        expected = torch.zeros(3, 4)
        expected[0, 0], expected[1, 1] = 2.0, 1.0
        assert torch.equal(decomposition.reconstruct(), expected)


DECOMPOSERS = [Exact(), Randomized(seed=0)]
IDS = ["exact", "randomized"]


class TestContract:
    @pytest.mark.parametrize("decomposer", DECOMPOSERS, ids=IDS)
    @pytest.mark.parametrize(("requested", "expected"), [(0, 1), (-3, 1), (7, 7), (500, 40)])
    def test_rank_is_clamped(
        self, decomposer: Decomposer, matrix: torch.Tensor, requested: int, expected: int
    ) -> None:
        decomposition = decomposer.decompose(matrix, rank=requested)
        assert decomposition.rank == expected
        assert decomposition.u.shape == (60, expected)
        assert decomposition.vh.shape == (expected, 40)

    @pytest.mark.parametrize("decomposer", DECOMPOSERS, ids=IDS)
    def test_rejects_non_matrix(self, decomposer: Decomposer) -> None:
        with pytest.raises(ShapeError, match="2-D"):
            decomposer.decompose(torch.zeros(2, 3, 4), rank=1)

    @pytest.mark.parametrize("decomposer", DECOMPOSERS, ids=IDS)
    def test_factors_are_orthonormal_and_sorted(
        self, decomposer: Decomposer, matrix: torch.Tensor
    ) -> None:
        decomposition = decomposer.decompose(matrix, rank=6)
        assert torch.allclose(decomposition.u.t() @ decomposition.u, torch.eye(6), atol=1e-5)
        assert torch.allclose(decomposition.vh @ decomposition.vh.t(), torch.eye(6), atol=1e-5)
        assert bool((decomposition.s[:-1] >= decomposition.s[1:]).all())

    @pytest.mark.parametrize("decomposer", DECOMPOSERS, ids=IDS)
    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ],
    )
    def test_half_precision_factors_come_back_in_float32(
        self,
        decomposer: Decomposer,
        matrix: torch.Tensor,
        dtype: torch.dtype,
        expected: torch.dtype,
    ) -> None:
        # Singular values of a float16 tensor can exceed float16's range.
        decomposition = decomposer.decompose(matrix.to(dtype), rank=4)
        factors = (decomposition.u, decomposition.s, decomposition.vh)
        assert {factor.dtype for factor in factors} == {expected}

    @pytest.mark.parametrize("decomposer", DECOMPOSERS, ids=IDS)
    def test_low_rank_input_is_recovered(
        self,
        decomposer: Decomposer,
        low_rank: torch.Tensor,
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        decomposition = decomposer.decompose(low_rank, rank=5)
        # Rank-5 input: residual is float32 round-off, ~1e-6 relative.
        assert relative_error(decomposition.reconstruct(), low_rank) < 1e-4
        assert decomposition.tail_mass == pytest.approx(0.0, abs=1e-6)

    def test_decomposers_are_frozen(self) -> None:
        with pytest.raises(AttributeError):
            Randomized().seed = 3  # type: ignore[misc]


class TestExact:
    def test_matches_svdvals_and_tail(self, matrix: torch.Tensor) -> None:
        reference = torch.linalg.svdvals(matrix)
        decomposition = Exact().decompose(matrix, rank=10)
        assert torch.allclose(decomposition.s, reference[:10], rtol=1e-5)
        expected_tail = float((reference[10:] ** 2).sum() / (reference**2).sum())
        assert decomposition.tail_mass == pytest.approx(expected_tail, rel=1e-5)

    def test_full_rank_is_exact(
        self, matrix: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        decomposition = Exact().decompose(matrix, rank=40)
        assert decomposition.tail_mass == 0.0
        assert relative_error(decomposition.reconstruct(), matrix) < 1e-5

    def test_error_matches_tail_mass(
        self, matrix: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        decomposition = Exact().decompose(matrix, rank=12)
        error = relative_error(decomposition.reconstruct(), matrix)
        # Eckart-Young: squared relative error of a truncated SVD is its tail mass.
        assert error**2 == pytest.approx(decomposition.tail_mass, rel=1e-4)


class TestRandomized:
    def test_same_seed_is_bitwise_deterministic(self) -> None:
        a = torch.randn(400, 300, generator=torch.Generator().manual_seed(2))
        first = Randomized(seed=7).decompose(a, rank=8)
        second = Randomized(seed=7).decompose(a, rank=8)
        assert torch.equal(first.u, second.u)
        assert torch.equal(first.s, second.s)
        assert torch.equal(first.vh, second.vh)

    def test_different_seeds_give_different_factors(self) -> None:
        a = torch.randn(400, 300, generator=torch.Generator().manual_seed(2))
        first = Randomized(seed=1, power=0).decompose(a, rank=8)
        second = Randomized(seed=2, power=0).decompose(a, rank=8)
        assert not torch.allclose(first.s, second.s)

    def test_does_not_touch_global_rng(self, matrix: torch.Tensor) -> None:
        # The global state is captured *after* the inputs exist, so only
        # ``decompose`` is left free to advance it (regression B-07).
        tall = torch.randn(300, 200, generator=torch.Generator().manual_seed(1))
        torch.manual_seed(123)
        before = torch.get_rng_state()
        Randomized(seed=9, oversampling=2).decompose(tall, rank=4)
        Randomized(seed=9).decompose(matrix, rank=4)
        assert torch.equal(torch.get_rng_state(), before)

    def test_close_to_exact_on_decaying_spectrum(self) -> None:
        generator = torch.Generator().manual_seed(3)
        left = torch.linalg.qr(torch.randn(500, 100, generator=generator)).Q
        right = torch.linalg.qr(torch.randn(300, 100, generator=generator)).Q
        a = (left * (0.7 ** torch.arange(100.0))) @ right.t()
        exact = Exact().decompose(a, rank=10)
        randomized = Randomized(seed=0).decompose(a, rank=10)
        # Geometric decay 0.7 with two re-orthonormalised power steps: the leading
        # singular values agree to ~1e-6 relative.
        assert torch.allclose(randomized.s, exact.s, rtol=1e-4)
        assert randomized.tail_mass == pytest.approx(exact.tail_mass, rel=1e-3)

    def test_wide_sketch_falls_back_to_exact(self, matrix: torch.Tensor) -> None:
        # rank 35 + oversampling 10 >= min(60, 40): the Exact path is used verbatim.
        randomized = Randomized(seed=0).decompose(matrix, rank=35)
        exact = Exact().decompose(matrix, rank=35)
        assert torch.equal(randomized.s, exact.s)
        assert randomized.tail_mass == exact.tail_mass

    def test_rank_above_cap_falls_back_to_exact(self) -> None:
        a = torch.randn(500, 400, generator=torch.Generator().manual_seed(4))
        randomized = Randomized(seed=0, cap=4).decompose(a, rank=8)
        exact = Exact().decompose(a, rank=8)
        assert torch.equal(randomized.u, exact.u)

    def test_rank_within_cap_sketches(self) -> None:
        a = torch.randn(500, 400, generator=torch.Generator().manual_seed(4))
        randomized = Randomized(seed=0, cap=16, power=0).decompose(a, rank=8)
        exact = Exact().decompose(a, rank=8)
        # A flat Gaussian spectrum with no power steps: the sketch is visibly
        # suboptimal, which proves the randomised path ran.
        assert randomized.tail_mass > exact.tail_mass
        assert randomized.rank == 8

    def test_zero_matrix_has_zero_tail(self) -> None:
        decomposition = Randomized(seed=0).decompose(torch.zeros(300, 200), rank=4)
        assert decomposition.tail_mass == 0.0
        assert torch.equal(decomposition.reconstruct(), torch.zeros(300, 200))
