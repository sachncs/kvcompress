"""Tests for :mod:`kvfold.core.budget`: spectra, exact costs and budget allocation."""

from __future__ import annotations

import itertools

import pytest
import torch

from kvfold.core import Jolt
from kvfold.core.budget import (
    Allocator,
    Bisect,
    CandidateGrid,
    Cell,
    CostModel,
    Greedy,
    Pick,
    Plan,
    QuantisationNoise,
    RankGrid,
    Rotation,
    Spectrum,
)
from kvfold.core.quant import IntQuantizer
from kvfold.core.tucker import ModeUnfolding
from kvfold.errors import AllocatorInvalidTargetError, AllocatorNoFeasibleError


@pytest.fixture
def tensor() -> torch.Tensor:
    """A ``(4, 48, 24)`` tensor with a decaying feature spectrum."""
    generator = torch.Generator().manual_seed(0)
    decay = 0.85 ** torch.arange(24.0)
    return torch.randn(4, 48, 24, generator=generator) * decay


@pytest.fixture
def noise() -> QuantisationNoise:
    """Calibrated noise for the default residual widths."""
    return QuantisationNoise.calibrate((0, 2, 4, 8))


@pytest.fixture
def cost() -> CostModel:
    """Cost model for fp16 inputs with fp16 factors."""
    return CostModel(element_bytes=2, factor_bytes=2)


class RandomCells:
    """Cells with random shapes and random decaying spectra."""

    @staticmethod
    def draw(seed: int, count: int = 4) -> list[Cell]:
        """Draw ``count`` cells deterministically from ``seed``."""
        generator = torch.Generator().manual_seed(seed)
        cells = []
        for index in range(count):
            m, tokens, features = (
                int(torch.randint(1, 5, (1,), generator=generator)),
                int(torch.randint(16, 96, (1,), generator=generator)),
                int(torch.randint(8, 48, (1,), generator=generator)),
            )
            rate = float(torch.rand(1, generator=generator)) * 0.3 + 0.65
            x = torch.randn(m, tokens, features, generator=generator) * rate ** torch.arange(
                float(features)
            )
            cells.append(
                Cell(
                    shape=(m, tokens, features),
                    kind="key" if index % 2 == 0 else "value",
                    spectrum=Spectrum.from_tensor(x),
                )
            )
        return cells


class TestSpectrum:
    @pytest.mark.parametrize("shape", [(5, 40), (40, 5), (12, 12)])
    def test_energies_are_squared_singular_values(self, shape: tuple[int, int]) -> None:
        matrix = torch.randn(
            *shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64
        )
        expected = torch.linalg.svdvals(matrix) ** 2
        energies = Spectrum.energies(matrix)
        assert energies.shape == expected.shape
        assert torch.allclose(energies, expected, rtol=1e-8, atol=1e-10)

    def test_from_tensor_tails_match_unfoldings(self, tensor: torch.Tensor) -> None:
        spectrum = Spectrum.from_tensor(tensor)
        for mode, tail in ((1, spectrum.token_tail), (2, spectrum.feature_tail)):
            energy = torch.linalg.svdvals(ModeUnfolding.unfold(tensor, mode).double()) ** 2
            kept = torch.cat([torch.zeros(1, dtype=torch.float64), energy.cumsum(0)])
            expected = 1.0 - kept / energy.sum()
            length = tensor.shape[mode]
            assert tail.shape == (length + 1,)
            # Rows beyond the unfolding's rank carry no energy: tail stays at 0.
            assert torch.allclose(tail[: expected.numel()], expected.clamp(min=0), atol=1e-9)
            assert torch.allclose(tail[expected.numel() :], torch.zeros(1, dtype=torch.float64))

    def test_tails_are_monotone_from_one_to_zero(self, tensor: torch.Tensor) -> None:
        spectrum = Spectrum.from_tensor(tensor)
        for tail in (spectrum.token_tail, spectrum.feature_tail):
            assert float(tail[0]) == pytest.approx(1.0)
            assert float(tail[-1]) == pytest.approx(0.0, abs=1e-12)
            assert bool((tail[1:] <= tail[:-1] + 1e-12).all())

    def test_tail_pads_short_spectra(self) -> None:
        tail = Spectrum.tail(torch.tensor([3.0, 1.0], dtype=torch.float64), 4)
        assert tail.tolist() == pytest.approx([1.0, 0.25, 0.0, 0.0, 0.0])

    def test_tail_of_zero_energy_is_zero(self) -> None:
        assert torch.equal(
            Spectrum.tail(torch.zeros(3, dtype=torch.float64), 3),
            torch.zeros(4, dtype=torch.float64),
        )
        assert torch.equal(
            Spectrum.from_tensor(torch.zeros(2, 4, 3)).feature_tail,
            torch.zeros(4, dtype=torch.float64),
        )

    def test_uniform(self) -> None:
        spectrum = Spectrum.uniform(4, 2)
        assert spectrum.token_tail.tolist() == [1.0, 0.75, 0.5, 0.25, 0.0]
        assert spectrum.feature_tail.tolist() == [1.0, 0.5, 0.0]
        # Tails are float64 like those of measured spectra, so ``1/T`` steps
        # are not rounded to float32.
        assert spectrum.token_tail.dtype == torch.float64
        assert spectrum.feature_tail.dtype == torch.float64

    def test_truncation_error_bounds(self, tensor: torch.Tensor) -> None:
        spectrum = Spectrum.from_tensor(tensor)
        r_token, r_feature = (
            axis.flatten()
            for axis in torch.meshgrid(torch.arange(49), torch.arange(25), indexing="ij")
        )
        error = spectrum.truncation_error(r_token, r_feature)
        assert float(error.min()) >= 0.0
        assert float(error.max()) <= 1.0
        assert float(
            spectrum.truncation_error(torch.tensor(48), torch.tensor(24))
        ) == pytest.approx(0.0, abs=1e-12)
        # Both tails are 1 at rank 0, so the sum is clamped to 1.
        assert float(spectrum.truncation_error(torch.tensor(0), torch.tensor(0))) == 1.0


class TestQuantisationNoise:
    def test_zero_bits_is_full_error(self, noise: QuantisationNoise) -> None:
        assert float(noise.of(torch.tensor(0))) == 1.0

    def test_decreasing_in_bits(self, noise: QuantisationNoise) -> None:
        values = noise.of(torch.tensor([0, 2, 4, 8])).tolist()
        assert values == sorted(values, reverse=True)
        assert len(set(values)) == 4
        # Squares of the measured relative errors (0.35, 0.11, 0.009) with slack.
        assert values[1] < 0.15
        assert values[3] < 1e-4

    def test_duplicate_widths_calibrate_once_each(self) -> None:
        assert QuantisationNoise.calibrate((8, 2, 2)) == QuantisationNoise.calibrate((2, 8))
        symmetric = QuantisationNoise.calibrate((2, 8))
        assert QuantisationNoise.calibrate((2, 8), symmetric=False) != symmetric

    def test_jolt_keeps_one_calibration_per_width(self) -> None:
        from kvfold.core import Jolt

        jolt = Jolt()
        assert jolt.noise(64) is jolt.noise(64)
        assert jolt.noise(32) is not jolt.noise(64)
        assert Jolt().noise(64) is not jolt.noise(64)

    def test_calibration_is_independent_of_global_rng(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(1)
        first = QuantisationNoise.calibrate((2, 4)).relative_mse
        torch.manual_seed(2)
        before = torch.get_rng_state()
        second = QuantisationNoise.calibrate((2, 4)).relative_mse
        assert second == first
        assert torch.equal(torch.get_rng_state(), before)

    def test_lookup_is_vectorised(self, noise: QuantisationNoise) -> None:
        bits = torch.tensor([[8, 0], [2, 4]])
        assert noise.of(bits).shape == (2, 2)


class TestMeasuredNoise:
    def test_relative_errors(self) -> None:
        source = torch.tensor([3.0, 4.0])
        table = QuantisationNoise.relative(
            {
                2: (source, torch.zeros(2)),
                4: (source, torch.tensor([3.0, 3.0])),
                8: (source, source * 3),
                16: (torch.zeros(2), torch.ones(2)),
            }
        )
        # 0 bits is full error; errors are clipped at 1; a silent source scores 0.
        assert table == {0: 1.0, 2: 1.0, 4: pytest.approx(1 / 25), 8: 1.0, 16: 0.0}

    def test_measure_clamps_pilot(self) -> None:
        pair = {2: (torch.ones(4), torch.zeros(4))}
        assert QuantisationNoise.measure(pair, pair, pilot=1.7).pilot == 1.0
        assert QuantisationNoise.measure(pair, pair, pilot=-0.2).pilot == 0.0

    def test_lookup(self) -> None:
        curve = {0: 1.0, 2: 0.5, 8: 0.01}
        assert QuantisationNoise.lookup(curve, torch.tensor([8, 0, 2])).tolist() == [0.01, 1.0, 0.5]

    def test_interpolates_log_noise_between_pilot_and_raw(self) -> None:
        noise = QuantisationNoise(
            relative_mse={0: 1.0, 4: 0.01}, raw_mse={0: 1.0, 4: 0.04}, pilot=0.2
        )
        bits = torch.tensor([4, 4, 4, 4, 0])
        truncation = torch.tensor([0.0, 0.2, 0.6, 1.0, 0.6], dtype=torch.float64)
        values = noise.of(bits, truncation).tolist()
        # Halfway in t between pilot and 1: geometric mean of 0.01 and 0.04.
        assert values == pytest.approx([0.01, 0.01, 0.02, 0.04, 1.0])

    def test_without_raw_curve_or_truncation_uses_residual(self) -> None:
        bits = torch.tensor([4])
        truncation = torch.tensor([1.0], dtype=torch.float64)
        residual_only = QuantisationNoise(relative_mse={0: 1.0, 4: 0.01})
        assert residual_only.of(bits, truncation).tolist() == [0.01]
        both = QuantisationNoise(relative_mse={0: 1.0, 4: 0.01}, raw_mse={0: 1.0, 4: 0.04})
        assert both.of(bits).tolist() == [0.01]

    def test_pilot_at_one_uses_raw(self) -> None:
        noise = QuantisationNoise(
            relative_mse={0: 1.0, 4: 0.01}, raw_mse={0: 1.0, 4: 0.04}, pilot=1.0
        )
        truncation = torch.tensor([0.0], dtype=torch.float64)
        assert noise.of(torch.tensor([4]), truncation).tolist() == [0.04]


class TestCostModel:
    def test_original(self) -> None:
        assert CostModel(element_bytes=4, factor_bytes=2).original((2, 3, 5)) == 120

    def test_factors_formula(self, cost: CostModel) -> None:
        bytes_ = cost.factors((2, 10, 8), torch.tensor([3, 0]), torch.tensor([4, 0]))
        assert bytes_.tolist() == [(2 * 3 * 4 + 10 * 3 + 8 * 4) * 2 + 4, 0]

    def test_zero_bit_residual_is_free(self, cost: CostModel) -> None:
        assert cost.residual((2, 10, 8), 0) == 0

    @pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("factor_dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize(
        ("symmetric", "per_channel", "group_size"),
        [(True, True, None), (False, True, None), (True, False, 8), (False, False, None)],
    )
    def test_matches_encoded_payload_bytes(
        self,
        input_dtype: torch.dtype,
        factor_dtype: torch.dtype,
        symmetric: bool,
        per_channel: bool,
        group_size: int | None,
    ) -> None:
        x = torch.randn(3, 37, 16, generator=torch.Generator().manual_seed(2)).to(input_dtype)
        jolt = Jolt(
            dtype=factor_dtype, symmetric=symmetric, per_channel=per_channel, group_size=group_size
        )
        model = jolt.cost_model(x)
        assert model.original((3, 37, 16)) == x.numel() * x.element_size()
        # Token ranks up to m * r_feature only: see the xfail below for larger ones.
        picks = itertools.product((0, 1, 5, 9), (0, 3, 16), (0, 2, 4, 8))
        for r_token, r_feature, bits in picks:
            if (r_token == 0) != (r_feature == 0) or (r_token == 0 and bits == 0):
                continue
            payload = jolt.encode_pick(x, "key", Pick(r_token, r_feature, bits, 0, 0.0))
            predicted = int(
                model.factors((3, 37, 16), torch.tensor(r_token), torch.tensor(r_feature))
            ) + model.residual((3, 37, 16), bits)
            assert predicted == payload.bytes_compressed, (r_token, r_feature, bits)

    def test_grid_offers_only_ranks_the_decomposition_can_store(
        self, noise: QuantisationNoise
    ) -> None:
        # PartialTucker caps r_token at m * r_feature; the grid must not offer
        # (and charge for) larger token ranks, so every candidate's cost is exact.
        x = torch.randn(3, 37, 16, generator=torch.Generator().manual_seed(2))
        jolt = Jolt()
        grid = CandidateGrid.build(
            Cell(shape=(3, 37, 16), spectrum=Spectrum.from_tensor(x)),
            jolt.cost_model(x),
            noise,
            RankGrid(),
        )
        assert bool((grid.r_token <= 3 * grid.r_feature.clamp(min=0)).all())
        for index in range(len(grid.cost)):
            pick = grid.pick(index)
            payload = jolt.encode_pick(x, "key", pick)
            assert payload.bytes_compressed == pick.cost_bytes


class TestRankGrid:
    def test_small_limits_are_dense(self) -> None:
        assert RankGrid().ranks(5) == [1, 2, 3, 4, 5]

    def test_unfactored_grid_has_no_ranks(self) -> None:
        assert RankGrid(factored=False).ranks(100) == []

    @pytest.mark.parametrize("limit", [33, 100, 1000, 4096])
    def test_large_limits_are_geometric_and_include_limit(self, limit: int) -> None:
        ranks = RankGrid().ranks(limit)
        assert ranks[:32] == list(range(1, 33))
        assert ranks[-1] == limit
        assert ranks == sorted(set(ranks))
        steps = [b / a for a, b in itertools.pairwise(ranks[32:-1])]
        # Above the dense region each step grows by at most growth (rounded up by one).
        assert all(step <= 1.125 + 1 / 32 for step in steps)


class TestCandidateGrid:
    def test_frontier_is_strictly_monotone(
        self, tensor: torch.Tensor, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cell = Cell(shape=(4, 48, 24), spectrum=Spectrum.from_tensor(tensor))
        grid = CandidateGrid.build(cell, cost, noise, RankGrid())
        assert grid.cost.numel() > 3
        assert bool((grid.cost[1:] > grid.cost[:-1]).all())
        assert bool((grid.error[1:] < grid.error[:-1]).all())

    def test_frontier_includes_plain_quantisation(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        grid = CandidateGrid.build(Cell(shape=(2, 64, 32)), cost, noise, RankGrid())
        plain = [
            grid.pick(index) for index in range(grid.cost.numel()) if int(grid.r_token[index]) == 0
        ]
        # On a flat spectrum low rank buys little, so plain quantisation (rank
        # (0, 0)) is on the frontier at every width and costs only its residual.
        assert [pick.bits for pick in plain] == [2, 4, 8]
        for pick in plain:
            assert pick.r_feature == 0
            assert pick.cost_bytes == cost.residual((2, 64, 32), pick.bits)

    def test_unfactored_grid_is_residual_only(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        grid = CandidateGrid.build(Cell(shape=(2, 64, 32)), cost, noise, RankGrid(factored=False))
        assert grid.r_token.tolist() == grid.r_feature.tolist() == [0, 0, 0]
        assert grid.bits.tolist() == [2, 4, 8]

    def test_cell_noise_overrides_shared_noise(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        silent = QuantisationNoise(relative_mse={0: 1.0, 2: 1e-12, 4: 1e-12, 8: 1e-12})
        cell = Cell(shape=(2, 64, 32), noise=silent)
        grid = CandidateGrid.build(cell, cost, noise, RankGrid(factored=False))
        # With near-zero noise the 2-bit residual dominates every wider one.
        assert grid.bits.tolist() == [2]

    def test_frontier_drops_dominated_and_tied_candidates(self) -> None:
        cost = torch.tensor([10, 5, 5, 20, 30])
        error = torch.tensor([0.5, 0.6, 0.4, 0.45, 0.1], dtype=torch.float64)
        ids = torch.arange(5)
        grid = CandidateGrid.frontier(ids, ids, ids, cost, error)
        # (5, 0.4) beats both (5, 0.6) and (10, 0.5); (20, 0.45) is dominated.
        assert grid.r_token.tolist() == [2, 4]

    def test_pick(self) -> None:
        grid = CandidateGrid(
            r_token=torch.tensor([2]),
            r_feature=torch.tensor([3]),
            bits=torch.tensor([4]),
            cost=torch.tensor([100]),
            error=torch.tensor([0.25], dtype=torch.float64),
        )
        assert grid.pick(0) == Pick(2, 3, 4, 100, 0.25)


class TestPlan:
    def test_properties(self) -> None:
        picks = [Pick(1, 1, 0, 30, 0.5), Pick(2, 2, 2, 70, 0.25)]
        plan = Plan(allocations=picks, total_bytes=100, original_bytes=400)
        assert plan.achieved_ratio == 4.0
        # Every cell counts equally: (0.5 + 0.25) / 2.
        assert plan.predicted_error == pytest.approx(0.375)
        assert list(plan) == picks
        assert len(plan) == 2

    def test_empty(self) -> None:
        assert Plan().achieved_ratio == 1.0
        assert Plan().predicted_error == 0.0


ALLOCATORS = [Bisect, Greedy]


class TestAllocator:
    @pytest.mark.parametrize("kind", ALLOCATORS)
    @pytest.mark.parametrize("ratio", [1.0, 0.5, -2.0])
    def test_rejects_ratios_that_cannot_compress(self, kind: type[Allocator], ratio: float) -> None:
        with pytest.raises(AllocatorInvalidTargetError):
            kind(ratio)

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_empty_cells_give_empty_plan(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        plan = kind(3.0).optimize([], cost, noise)
        assert len(plan) == 0
        assert plan.target_ratio == 3.0

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_infeasible_budget_raises(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        with pytest.raises(AllocatorNoFeasibleError):
            kind(1000.0).optimize([Cell(shape=(1, 4, 4))], cost, noise)

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_attempt_returns_infeasibility_instead_of_raising(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        outcome = kind(1000.0).attempt([Cell(shape=(1, 4, 4))], cost, noise)
        assert isinstance(outcome, AllocatorNoFeasibleError)
        assert outcome.target_ratio == 1000.0

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_attempt_matches_optimize_when_feasible(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cells = [Cell(shape=(2, 64, 32), spectrum=Spectrum.uniform(64, 32))]
        assert kind(4.0).attempt(cells, cost, noise) == kind(4.0).optimize(cells, cost, noise)

    @pytest.mark.parametrize("kind", ALLOCATORS)
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("ratio", [2.0, 3.0, 5.0])
    def test_respects_budget(
        self,
        kind: type[Allocator],
        seed: int,
        ratio: float,
        cost: CostModel,
        noise: QuantisationNoise,
    ) -> None:
        cells = RandomCells.draw(seed)
        plan = kind(ratio).optimize(cells, cost, noise)
        assert len(plan) == len(cells)
        assert plan.total_bytes == sum(pick.cost_bytes for pick in plan)
        assert plan.total_bytes <= plan.target_bytes
        assert plan.target_bytes == int(plan.original_bytes // ratio)
        assert plan.achieved_ratio >= ratio

    @pytest.mark.parametrize("kind", ALLOCATORS)
    @pytest.mark.parametrize("seed", range(4))
    def test_fill_leaves_no_affordable_improvement(
        self, kind: type[Allocator], seed: int, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cells = RandomCells.draw(seed)
        plan = kind(3.0).optimize(cells, cost, noise)
        slack = plan.target_bytes - plan.total_bytes
        for cell, pick in zip(cells, plan, strict=True):
            grid = CandidateGrid.build(cell, cost, noise, RankGrid())
            affordable = (grid.cost - pick.cost_bytes <= slack) & (grid.cost > pick.cost_bytes)
            assert not bool((affordable & (grid.error < pick.error)).any())

    @pytest.mark.parametrize("seed", range(12))
    def test_bisect_is_no_worse_than_greedy(
        self, seed: int, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cells = RandomCells.draw(seed, count=6)
        bisect = Bisect(3.0).optimize(cells, cost, noise)
        greedy = Greedy(3.0).optimize(cells, cost, noise)
        # Relative slack 1e-9 absorbs float64 summation order only.
        assert bisect.predicted_error <= greedy.predicted_error * (1 + 1e-9)

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_compressible_cell_frees_bytes_for_the_other(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        # A rank-1 cell needs few bytes; the allocator should spend them elsewhere.
        flat = Spectrum.from_tensor(torch.ones(2, 64, 32))
        easy = Cell(shape=(2, 64, 32), spectrum=flat)
        hard = Cell(shape=(2, 64, 32), spectrum=Spectrum.uniform(64, 32))
        easy_pick, hard_pick = kind(4.0).optimize([easy, hard], cost, noise).allocations
        assert hard_pick.cost_bytes > easy_pick.cost_bytes

    def test_empty_candidate_set_is_infeasible(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        allocator = Bisect(2.0, grid=RankGrid(factored=False))
        with pytest.raises(AllocatorNoFeasibleError):
            allocator.optimize([Cell(shape=(2, 64, 32), bits=(0,))], cost, noise)

    def test_greedy_starts_from_every_cheapest_candidate(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        grids = [CandidateGrid.build(cell, cost, noise, RankGrid()) for cell in RandomCells.draw(2)]
        assert Greedy(3.0).initial(grids, budget=0) == ([0] * len(grids), 0.0)

    def test_greedy_reports_zero_multiplier(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        plan = Greedy(3.0).optimize(RandomCells.draw(0), cost, noise)
        assert plan.lambda_star == 0.0

    def test_bisect_multiplier_is_positive(self, cost: CostModel, noise: QuantisationNoise) -> None:
        plan = Bisect(3.0).optimize(RandomCells.draw(0), cost, noise)
        assert 1e-24 <= plan.lambda_star <= 1e6

    def test_higher_ratio_costs_more_error(self, cost: CostModel, noise: QuantisationNoise) -> None:
        cells = RandomCells.draw(3)
        errors = [Bisect(ratio).optimize(cells, cost, noise).predicted_error for ratio in (2, 4, 8)]
        assert errors[0] < errors[1] < errors[2]

    def test_minimisers_span_the_frontier(self, cost: CostModel, noise: QuantisationNoise) -> None:
        grid = CandidateGrid.build(RandomCells.draw(1, count=1)[0], cost, noise, RankGrid())
        assert Bisect.minimisers([grid], 0.0) == [grid.cost.numel() - 1]
        assert Bisect.minimisers([grid], 1e12) == [0]


class TestEdgeContracts:
    """Boundary behaviour pinned down by mutation testing of the allocator."""

    def test_tails_are_scale_invariant_and_float64(self, tensor: torch.Tensor) -> None:
        reference = Spectrum.from_tensor(tensor)
        tiny = Spectrum.from_tensor(tensor * 1e-3)
        assert reference.token_tail.dtype == torch.float64
        assert tiny.feature_tail.dtype == torch.float64
        torch.testing.assert_close(tiny.token_tail, reference.token_tail)
        torch.testing.assert_close(tiny.feature_tail, reference.feature_tail)

    def test_empty_tail_is_float64_zeros(self) -> None:
        tail = Spectrum.tail(torch.zeros(3, dtype=torch.float64), 3)
        assert tail.dtype == torch.float64
        assert tail.tolist() == [0.0] * 4

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"symmetric": False},
            {"per_channel": False},
            {"per_channel": False, "group_size": 32},
        ],
    )
    def test_calibration_measures_the_documented_sample(
        self, monkeypatch: pytest.MonkeyPatch, options: dict[str, object]
    ) -> None:
        noise = QuantisationNoise.calibrate((2, 4), **options)  # type: ignore[arg-type]
        sample = torch.randn(4096, 128, generator=torch.Generator().manual_seed(0))
        energy = float((sample * sample).sum())
        for width in (2, 4):
            quantizer = IntQuantizer(bits=width, **options)  # type: ignore[arg-type]
            restored = quantizer.dequantize(quantizer.quantize(sample))
            expected = float(((sample - restored) ** 2).sum()) / energy
            assert noise.relative_mse[width] == pytest.approx(expected, rel=1e-12)

    def test_relative_error_of_low_energy_source(self) -> None:
        source = torch.tensor([0.3, 0.4])
        table = QuantisationNoise.relative({4: (source, source * 0.9)})
        assert table[4] == pytest.approx(0.01)

    def test_factors_are_free_when_either_rank_is_zero(self, cost: CostModel) -> None:
        bytes_ = cost.factors((2, 8, 4), torch.tensor([3, 0, 2]), torch.tensor([0, 3, 2]))
        assert bytes_[:2].tolist() == [0, 0]
        assert int(bytes_[2]) == (2 * 2 * 2 + 8 * 2 + 4 * 2) * 2 + CostModel.core_scale_bytes

    def test_rank_grid_steps(self) -> None:
        assert RankGrid(dense=2, growth=1.5).ranks(7) == [1, 2, 3, 5, 7]
        assert RankGrid(dense=2, growth=1.0).ranks(5) == [1, 2, 3, 4, 5]
        assert RankGrid(dense=4).ranks(4) == [1, 2, 3, 4]

    def test_candidates_respect_partial_tucker_caps(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        # One head, so r_token <= r_feature; T = 3 caps r_feature at 3 as well.
        cell = Cell(shape=(1, 3, 6), bits=(0, 2, 4, 8))
        r_token, r_feature, bits = (
            axis.flatten()
            for axis in torch.meshgrid(
                torch.arange(1, 4), torch.arange(1, 7), torch.tensor([0, 2, 4, 8]), indexing="ij"
            )
        )
        valid = (r_feature <= 3) & (r_token <= r_feature)
        everything = CandidateGrid.frontier(
            torch.cat([torch.zeros(3, dtype=torch.int64), r_token[valid]]),
            torch.cat([torch.zeros(3, dtype=torch.int64), r_feature[valid]]),
            torch.cat([torch.tensor([2, 4, 8]), bits[valid]]),
            torch.cat(
                [
                    torch.tensor([cost.residual(cell.shape, width) for width in (2, 4, 8)]),
                    cost.factors(cell.shape, r_token[valid], r_feature[valid])
                    + torch.tensor(
                        [cost.residual(cell.shape, int(width)) for width in bits[valid]]
                    ),
                ]
            ),
            torch.cat(
                [
                    noise.of(torch.tensor([2, 4, 8])),
                    Spectrum.uniform(3, 6).truncation_error(r_token[valid], r_feature[valid])
                    * noise.of(bits[valid]),
                ]
            ),
        )
        grid = CandidateGrid.build(cell, cost, noise, RankGrid())
        assert torch.equal(grid.cost, everything.cost)
        assert torch.equal(grid.r_token, everything.r_token)
        assert torch.equal(grid.r_feature, everything.r_feature)

    def test_frontier_breaks_cost_ties_by_error(self) -> None:
        ranks = torch.zeros(3, dtype=torch.int64)
        grid = CandidateGrid.frontier(
            ranks,
            ranks,
            torch.tensor([2, 4, 8]),
            torch.tensor([10, 10, 20]),
            torch.tensor([0.5, 0.25, 0.1]),
        )
        assert grid.bits.tolist() == [4, 8]

    def test_invalid_target_reports_the_minimum(self) -> None:
        with pytest.raises(AllocatorInvalidTargetError) as raised:
            Bisect(0.5)
        assert raised.value.minimum == 1.0

    def test_infeasible_error_reports_the_best_achievable_ratio(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cell = Cell(shape=(1, 4, 4))
        cheapest = int(CandidateGrid.build(cell, cost, noise, RankGrid()).cost[0])
        with pytest.raises(AllocatorNoFeasibleError) as raised:
            Bisect(1000.0).optimize([cell], cost, noise)
        assert raised.value.achieved_ratio == pytest.approx(cost.original(cell.shape) / cheapest)

    def test_empty_candidate_error_reports_ratio_one(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        allocator = Bisect(2.0, grid=RankGrid(factored=False))
        with pytest.raises(AllocatorNoFeasibleError) as raised:
            allocator.optimize([Cell(shape=(2, 64, 32), bits=(0,))], cost, noise)
        assert raised.value.achieved_ratio == 1.0

    @pytest.mark.parametrize("kind", ALLOCATORS)
    def test_budget_equal_to_the_cheapest_plan_is_feasible(
        self, kind: type[Allocator], cost: CostModel, noise: QuantisationNoise
    ) -> None:
        cell = Cell(shape=(2, 64, 32))
        cheapest = int(CandidateGrid.build(cell, cost, noise, RankGrid()).cost[0])
        ratio = cost.original(cell.shape) / cheapest
        plan = kind(ratio).optimize([cell], cost, noise)
        assert plan.total_bytes == cheapest

    def test_fill_reaches_the_best_affordable_candidate(
        self, cost: CostModel, noise: QuantisationNoise
    ) -> None:
        grid = CandidateGrid.build(RandomCells.draw(5, count=1)[0], cost, noise, RankGrid())
        for target in (3, grid.cost.numel() - 1):
            budget = int(grid.cost[target])
            assert Allocator.fill([grid], [0], budget) == [target]

    def test_bisect_multiplier_is_tight(self, cost: CostModel, noise: QuantisationNoise) -> None:
        cells = RandomCells.draw(4)
        grids = [CandidateGrid.build(cell, cost, noise, RankGrid()) for cell in cells]
        original = sum(cost.original(cell.shape) for cell in cells)
        budget = original // 3
        indices, multiplier = Bisect(3.0).initial(grids, budget)
        assert indices == Bisect.minimisers(grids, multiplier)

        def spend(chosen: list[int]) -> int:
            return sum(int(grid.cost[i]) for grid, i in zip(grids, chosen, strict=True))

        assert spend(indices) <= budget
        # A slightly smaller multiplier buys more bytes than the budget allows.
        assert spend(Bisect.minimisers(grids, multiplier * 0.99)) > budget


class TestRotation:
    def test_rank_zero_uses_the_raw_choice_and_factored_the_residual_choice(self) -> None:
        rotation = Rotation(raw={4: False}, residual={4: True, 2: False})
        assert not rotation.applies(Pick(0, 0, 4, 0, 0.0))
        assert rotation.applies(Pick(3, 3, 4, 0, 0.0))
        assert not rotation.applies(Pick(3, 3, 2, 0, 0.0))

    def test_unmeasured_widths_rotate(self) -> None:
        assert Rotation().applies(Pick(0, 0, 8, 0, 0.0))
        assert Cell(shape=(1, 4, 4)).rotation == Rotation()
