"""Tests for :mod:`kvfold.core.jl`: seeded orthonormal projections and their cache."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from kvfold.core.jl import Gaussian, Projection, ProjectionCache, Projector, Rademacher
from kvfold.errors import ShapeError

PROJECTORS = [Gaussian(), Rademacher()]


@pytest.fixture
def cache() -> ProjectionCache:
    """A fresh, empty cache."""
    return ProjectionCache()


class TestProjector:
    @pytest.mark.parametrize("projector", PROJECTORS, ids=["gaussian", "rademacher"])
    @pytest.mark.parametrize("size", [1, 7, 64])
    def test_square_projection_is_orthogonal(self, projector: Projector, size: int) -> None:
        matrix = projector.build(size, size, seed=3, device="cpu", dtype=torch.float32).matrix
        identity = torch.eye(size)
        # Orthonormalised in float64 and cast to float32: errors are ~1e-7 per entry.
        assert torch.allclose(matrix @ matrix.t(), identity, atol=1e-5)
        assert torch.allclose(matrix.t() @ matrix, identity, atol=1e-5)

    @pytest.mark.parametrize("projector", PROJECTORS, ids=["gaussian", "rademacher"])
    def test_wide_projection_has_orthonormal_rows(self, projector: Projector) -> None:
        matrix = projector.build(8, 32, seed=1, device="cpu", dtype=torch.float32).matrix
        assert matrix.shape == (8, 32)
        assert torch.allclose(matrix @ matrix.t(), torch.eye(8), atol=1e-5)

    @pytest.mark.parametrize("projector", PROJECTORS, ids=["gaussian", "rademacher"])
    def test_tall_projection_has_orthonormal_columns(self, projector: Projector) -> None:
        matrix = projector.build(32, 8, seed=1, device="cpu", dtype=torch.float32).matrix
        assert matrix.shape == (32, 8)
        assert torch.allclose(matrix.t() @ matrix, torch.eye(8), atol=1e-5)

    @pytest.mark.parametrize("projector", PROJECTORS, ids=["gaussian", "rademacher"])
    def test_same_seed_is_bitwise_deterministic(self, projector: Projector) -> None:
        first = projector.build(16, 16, seed=42, device="cpu", dtype=torch.float32)
        second = projector.build(16, 16, seed=42, device="cpu", dtype=torch.float32)
        other = projector.build(16, 16, seed=43, device="cpu", dtype=torch.float32)
        assert torch.equal(first.matrix, second.matrix)
        assert not torch.allclose(first.matrix, other.matrix, atol=1e-2)

    def test_distributions_differ_for_the_same_seed(self) -> None:
        gaussian = Gaussian().build(16, 16, seed=0, device="cpu", dtype=torch.float32)
        rademacher = Rademacher().build(16, 16, seed=0, device="cpu", dtype=torch.float32)
        assert gaussian.distribution == "gaussian"
        assert rademacher.distribution == "rademacher"
        assert not torch.allclose(gaussian.matrix, rademacher.matrix, atol=1e-2)

    def test_stream_is_a_deterministic_63_bit_mix(self) -> None:
        seeds = {Projector.stream(seed, 16, 16) for seed in range(64)}
        assert len(seeds) == 64
        assert all(0 <= value < 2**63 for value in seeds)
        assert Projector.stream(5, 16, 16) == Projector.stream(5, 16, 16)
        assert Projector.stream(5, 16, 16) != Projector.stream(5, 16, 8)
        assert Projector.stream(5, 16, 16) != Projector.stream(5, 8, 16)

    def test_rotation_is_decorrelated_from_the_raw_seed_stream(self) -> None:
        built = Gaussian().build(16, 16, seed=0, device="cpu", dtype=torch.float32).matrix
        raw = Gaussian().sample(16, 16, torch.Generator().manual_seed(0))
        naive = Projector.orthonormalise(raw)
        # A matrix drawn from torch.manual_seed(0) would equal the naive one.
        assert not torch.allclose(built, naive, atol=1e-2)

    def test_rademacher_samples_are_signs(self) -> None:
        raw = Rademacher().sample(32, 32, torch.Generator().manual_seed(0))
        assert set(torch.unique(raw).tolist()) == {-1.0, 1.0}

    def test_orthonormalise_fixes_signs_so_r_diagonal_is_positive(self) -> None:
        raw = torch.randn(12, 12, generator=torch.Generator().manual_seed(5))
        q = Projector.orthonormalise(raw)
        r = q.t().to(torch.float64) @ raw.to(torch.float64)
        assert bool((torch.diagonal(r) > 0).all())

    def test_orthonormalise_handles_zero_pivots(self) -> None:
        q = Projector.orthonormalise(torch.zeros(3, 3))
        assert torch.allclose(q @ q.t(), torch.eye(3), atol=1e-6)

    def test_build_honours_dtype(self) -> None:
        projection = Gaussian().build(4, 4, seed=0, device="cpu", dtype=torch.float64)
        assert projection.dtype == torch.float64
        assert projection.device == torch.device("cpu")
        assert projection.seed == 0


class TestProjection:
    @pytest.mark.parametrize("projector", PROJECTORS, ids=["gaussian", "rademacher"])
    def test_square_inverse_is_exact(self, projector: Projector) -> None:
        projection = projector.build(32, 32, seed=7, device="cpu", dtype=torch.float32)
        x = torch.randn(5, 9, 32, generator=torch.Generator().manual_seed(0))
        restored = projection.apply_inverse(projection.apply(x))
        # Two float32 matmuls over 32 terms: ~1e-6 relative.
        assert torch.allclose(restored, x, atol=1e-5)

    def test_apply_preserves_norm_for_square(self) -> None:
        projection = Gaussian().build(16, 16, seed=0, device="cpu", dtype=torch.float32)
        x = torch.randn(100, 16, generator=torch.Generator().manual_seed(1))
        assert torch.allclose(projection.apply(x).norm(dim=-1), x.norm(dim=-1), rtol=1e-5)

    def test_wide_inverse_is_a_pseudo_inverse(self) -> None:
        projection = Gaussian().build(8, 32, seed=2, device="cpu", dtype=torch.float32)
        y = torch.randn(10, 8, generator=torch.Generator().manual_seed(2))
        assert projection.apply_inverse(y).shape == (10, 32)
        assert torch.allclose(projection.apply(projection.apply_inverse(y)), y, atol=1e-5)

    def test_apply_rejects_wrong_trailing_dim(self) -> None:
        projection = Gaussian().build(8, 8, seed=0, device="cpu", dtype=torch.float32)
        with pytest.raises(ShapeError, match="trailing dim 9"):
            projection.apply(torch.zeros(2, 9))


class TestProjectionCache:
    def test_hit_returns_same_object(self, cache: ProjectionCache) -> None:
        first = cache.get_or_build(
            8, 8, distribution="gaussian", seed=1, device="cpu", dtype=torch.float32
        )
        second = cache.get_or_build(
            8, 8, distribution="gaussian", seed=1, device=torch.device("cpu"), dtype=torch.float32
        )
        assert first is second
        assert cache.info()["size"] == 1

    @pytest.mark.parametrize(
        "change",
        [
            {"seed": 2},
            {"distribution": "rademacher"},
            {"dtype": torch.float64},
            {"out_dim": 4},
        ],
    )
    def test_every_recipe_field_is_part_of_the_key(
        self, cache: ProjectionCache, change: dict[str, object]
    ) -> None:
        recipe: dict[str, object] = {
            "out_dim": 8,
            "in_dim": 8,
            "distribution": "gaussian",
            "seed": 1,
            "device": "cpu",
            "dtype": torch.float32,
        }
        base = cache.get_or_build(**recipe)  # type: ignore[arg-type]
        other = cache.get_or_build(**{**recipe, **change})  # type: ignore[arg-type]
        assert other is not base
        assert cache.info()["size"] == 2

    def test_cached_matrix_matches_direct_build(self, cache: ProjectionCache) -> None:
        cached = cache.get_or_build(
            16, 16, distribution="rademacher", seed=9, device="cpu", dtype=torch.float32
        )
        direct = Rademacher().build(16, 16, seed=9, device="cpu", dtype=torch.float32)
        assert torch.equal(cached.matrix, direct.matrix)

    def test_explicit_projector_overrides_distribution_lookup(self, cache: ProjectionCache) -> None:
        projection = cache.get_or_build(
            4,
            4,
            distribution="custom",  # type: ignore[arg-type]
            seed=0,
            device="cpu",
            dtype=torch.float32,
            projector=Rademacher(),
        )
        assert projection.distribution == "rademacher"

    def test_unknown_distribution_raises(self, cache: ProjectionCache) -> None:
        with pytest.raises(ValueError, match="unknown distribution 'cauchy'"):
            cache.get_or_build(
                4,
                4,
                distribution="cauchy",  # type: ignore[arg-type]
                seed=0,
                device="cpu",
                dtype=torch.float32,
            )
        assert cache.info()["size"] == 0

    def test_clear_empties_the_cache(self, cache: ProjectionCache) -> None:
        cache.get_or_build(4, 4, distribution="gaussian", seed=0, device="cpu", dtype=torch.float32)
        cache.clear()
        assert cache.info()["size"] == 0

    def test_concurrent_builds_share_one_projection(self, cache: ProjectionCache) -> None:
        workers = 16
        barrier = threading.Barrier(workers)

        def build(worker: int) -> Projection:
            barrier.wait()
            return cache.get_or_build(
                64,
                64,
                distribution="gaussian",
                seed=11,
                device="cpu",
                dtype=torch.float32,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(build, range(workers)))

        assert all(result is results[0] for result in results)
        assert cache.info()["size"] == 1

    def test_concurrent_distinct_keys_are_all_kept(self, cache: ProjectionCache) -> None:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda seed: cache.get_or_build(
                        16,
                        16,
                        distribution="gaussian",
                        seed=seed,
                        device="cpu",
                        dtype=torch.float32,
                    ),
                    range(32),
                )
            )
        assert cache.info()["size"] == 32
        assert [result.seed for result in results] == list(range(32))

    def test_jolt_shares_one_cache_across_its_codecs(self) -> None:
        from kvfold.core import Jolt

        jolt = Jolt(ratio=3.0)
        x = torch.randn(2, 32, 16, generator=torch.Generator().manual_seed(0))
        key, value = jolt.compress(x, x)
        jolt.restore(key, value)
        info = jolt.projections.info()
        # One rotation per side (key and value seeds), reused on restore.
        assert info["misses"] == 2
        assert info["hits"] > 0
        assert Jolt(ratio=3.0).projections is not jolt.projections


class TestProjectionCacheBounds:
    """The cache is a bounded LRU with accurate counters."""

    def test_evicts_least_recently_used_beyond_capacity(self) -> None:
        cache = ProjectionCache(capacity=2)
        options = {"distribution": "gaussian", "device": "cpu", "dtype": torch.float32}
        first = cache.get_or_build(4, 4, seed=1, **options)
        cache.get_or_build(4, 4, seed=2, **options)
        assert cache.get_or_build(4, 4, seed=1, **options) is first
        cache.get_or_build(4, 4, seed=3, **options)
        info = cache.info()
        assert info["size"] == 2
        assert (info["hits"], info["misses"]) == (1, 3)
        assert info["bytes"] == 2 * 4 * 4 * 4
        assert cache.get_or_build(4, 4, seed=1, **options) is first

    def test_capacity_one_keeps_only_the_latest(self) -> None:
        cache = ProjectionCache(capacity=1)
        options = {"distribution": "gaussian", "device": "cpu", "dtype": torch.float32}
        first = cache.get_or_build(4, 4, seed=1, **options)
        assert cache.get_or_build(4, 4, seed=1, **options) is first
        cache.get_or_build(4, 4, seed=2, **options)
        assert cache.info()["size"] == 1
        assert cache.get_or_build(4, 4, seed=1, **options) is not first
        assert (cache.info()["hits"], cache.info()["misses"]) == (1, 3)

    def test_rejects_non_positive_capacity(self) -> None:
        with pytest.raises(ValueError, match="capacity"):
            ProjectionCache(capacity=0)

    def test_clear_resets_counters(self) -> None:
        cache = ProjectionCache()
        cache.get_or_build(4, 4, distribution="gaussian", seed=0, device="cpu", dtype=torch.float32)
        cache.clear()
        assert cache.info() == {"size": 0, "capacity": 256, "hits": 0, "misses": 0, "bytes": 0}
