"""Tests for the allocator-driven compressors :class:`Jolt` and :class:`Flash`."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core import Bisect, Compressor, Flash, Greedy, Jolt, Pick
from kvfold.core.budget import RankGrid, Spectrum
from kvfold.core.quant import IntQuantizer
from kvfold.core.svd import Exact, Randomized
from kvfold.errors import AllocatorNoFeasibleError


@pytest.fixture
def kv() -> tuple[torch.Tensor, torch.Tensor]:
    """A ``(4, 96, 32)`` key/value pair with low-rank structure plus noise."""
    generator = torch.Generator().manual_seed(0)
    pair = []
    for _ in range(2):
        low = torch.einsum(
            "mr,tr,dr->mtd",
            torch.randn(4, 6, generator=generator),
            torch.randn(96, 6, generator=generator),
            torch.randn(32, 6, generator=generator),
        )
        pair.append(low + 0.05 * torch.randn(4, 96, 32, generator=generator))
    return pair[0], pair[1]


COMPRESSORS = [Jolt, Flash]


class TestJolt:
    @pytest.mark.parametrize("kind", COMPRESSORS)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_preserves_dtype_and_meets_ratio(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        kind: type[Jolt],
        dtype: torch.dtype,
        joint_ratio: Callable[..., float],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        key, value = (tensor.to(dtype) for tensor in kv)
        compressor = kind(ratio=3.0)
        payloads = compressor.compress(key, value)
        assert all(payload.dtype == dtype for payload in payloads)
        restored_key, restored_value = compressor.restore(*payloads)
        assert restored_key.dtype == restored_value.dtype == dtype
        assert restored_key.shape == key.shape
        assert joint_ratio(*payloads) >= 3.0
        # Rank-6 signal plus 5 % noise at 3x: measured ~0.01 even in bf16.
        assert relative_error(restored_key, key) < 0.05

    @pytest.mark.parametrize("kind", COMPRESSORS)
    def test_residual_free_path(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        kind: type[Jolt],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = kind(ratio=3.0, bits=(0,))
        key_payload, value_payload = compressor.compress(*kv)
        for payload in (key_payload, value_payload):
            assert payload.metadata["residual_bits"] == 0
            assert set(payload.data) == {"core", "core_scale", "u_token", "u_feature"}
        restored_key, _ = compressor.restore(key_payload, value_payload)
        # Low-rank factors alone still capture the rank-6 signal; noise is 5 %.
        assert relative_error(restored_key, kv[0]) < 0.1

    def test_zero_bit_pick_stores_factors_only(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        payload = Jolt().encode_pick(kv[0], "key", Pick(6, 6, 0, 0, 0.0))
        assert payload.metadata["residual_bits"] == 0
        assert payload.metadata["bits"] == 0
        assert set(payload.data) == {"core", "core_scale", "u_token", "u_feature"}
        # Rank (6, 6) captures the rank-6 signal; what remains is the 5 % noise.
        assert relative_error(Jolt().reconstruct(payload), kv[0]) < 0.1

    def test_error_decreases_as_ratio_relaxes(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        errors = []
        for ratio in (8.0, 4.0, 2.0):
            compressor = Jolt(ratio=ratio)
            errors.append(relative_error(compressor.restore(*compressor.compress(*kv))[0], kv[0]))
        assert errors[0] > errors[1] > errors[2]

    def test_residual_corrects_factor_cast_error(
        self, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        x = torch.randn(2, 40, 16, generator=torch.Generator().manual_seed(3))
        jolt = Jolt()
        without = jolt.encode_pick(x, "key", Pick(40, 16, 0, 0, 0.0))
        with_residual = jolt.encode_pick(x, "key", Pick(40, 16, 8, 0, 0.0))
        # Full-rank fp16 factors leave ~1e-3 cast error; an 8-bit residual of that
        # error shrinks it by about two orders of magnitude.
        assert (
            relative_error(Jolt().reconstruct(with_residual), x)
            < relative_error(Jolt().reconstruct(without), x) / 10
        )

    def test_rank_zero_pick_is_plain_quantisation(
        self, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        x = torch.randn(2, 40, 16, generator=torch.Generator().manual_seed(4))
        payload = Jolt().encode_pick(x, "key", Pick(0, 0, 8, 0, 0.0))
        assert "core" not in payload.data
        assert payload.metadata["r_token"] == payload.metadata["r_feature"] == 0
        # A rotated 8-bit quantiser on Gaussian data: ~0.009.
        assert relative_error(Jolt().reconstruct(payload), x) < 0.015

    def test_single_tensor_encode(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload = Jolt(ratio=3.0).encode(kv[0], "value")
        assert payload.bytes_original / payload.bytes_compressed >= 3.0
        assert Jolt().reconstruct(payload).shape == kv[0].shape

    def test_metadata(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload, _ = Jolt(ratio=3.0, dtype=torch.bfloat16).compress(*kv)
        meta = payload.metadata
        assert meta["core_dtype"] == "bfloat16"
        assert payload.data["core"].shape == (4, meta["r_token"], meta["r_feature"])
        assert 0.0 <= meta["token_tail_mass"] <= 1.0
        assert 0.0 <= meta["feature_tail_mass"] <= 1.0
        assert payload.data["core_scale"].dtype == torch.float32

    def test_core_scale_prevents_fp16_overflow(
        self, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        unit = torch.randn(2, 32, 16, generator=torch.Generator().manual_seed(5))
        large = unit * 1e5
        jolt = Jolt()
        pick = Pick(8, 8, 0, 0, 0.0)
        restored_unit = Jolt().reconstruct(jolt.encode_pick(unit, "key", pick))
        restored_large = Jolt().reconstruct(jolt.encode_pick(large, "key", pick))
        assert bool(torch.isfinite(restored_large).all())
        # Core entries near 1e5 * sqrt(n) overflow fp16 (max 65504) unless scaled;
        # with the float32 core scale the error is scale invariant (rank-only).
        assert relative_error(restored_large, large) == pytest.approx(
            relative_error(restored_unit, unit), rel=1e-3
        )

    def test_default_allocator_is_bisect_at_ratio(self) -> None:
        assert Jolt(ratio=4.0).allocator == Bisect(4.0)

    def test_custom_allocator(
        self, kv: tuple[torch.Tensor, torch.Tensor], joint_ratio: Callable[..., float]
    ) -> None:
        compressor = Jolt(ratio=3.0, allocator=Greedy(3.0))
        assert joint_ratio(*compressor.compress(*kv)) >= 3.0

    def test_infeasible_ratio_raises(self) -> None:
        tiny = torch.randn(1, 2, 2)
        with pytest.raises(AllocatorNoFeasibleError):
            Jolt(ratio=50.0).compress(tiny, tiny)

    @pytest.mark.parametrize("distribution", ["gaussian", "rademacher"])
    def test_residual_distribution_is_recorded(
        self, kv: tuple[torch.Tensor, torch.Tensor], distribution: str
    ) -> None:
        payload, _ = Jolt(ratio=2.0, bits=(8,), distribution=distribution).compress(*kv)  # type: ignore[arg-type]
        assert payload.metadata["residual_distribution"] == distribution

    def test_asymmetric_grouped_residual(
        self, kv: tuple[torch.Tensor, torch.Tensor], joint_ratio: Callable[..., float]
    ) -> None:
        compressor = Jolt(ratio=2.0, bits=(4,), symmetric=False, per_channel=False, group_size=8)
        payloads = compressor.compress(*kv)
        assert "residual_offset" in payloads[0].data
        assert joint_ratio(*payloads) >= 2.0

    @pytest.mark.parametrize("ratio", [2.5, 4.0, 6.0])
    def test_never_worse_than_residual_only_allocation(self, ratio: float) -> None:
        generator = torch.Generator().manual_seed(7)
        key = torch.randn(4, 64, 32, generator=generator)
        value = torch.randn(4, 64, 32, generator=generator)
        full = Jolt(ratio=ratio)
        plain = Jolt(ratio=ratio, allocator=Bisect(ratio, grid=RankGrid(factored=False)))
        full_payloads = full.compress(key, value)
        plain_payloads = plain.compress(key, value)
        assert all(p.metadata["r_token"] == 0 for p in plain_payloads)

        errors = [
            sum(
                Jolt().relative_error(x, payload) * float(x.square().sum())
                for x, payload in zip((key, value), payloads, strict=True)
            )
            for payloads in (full_payloads, plain_payloads)
        ]

        # encode_all measures both and keeps the better one; 1e-9 is float slack.
        assert errors[0] <= errors[1] * (1 + 1e-9)

    def test_relative_error_is_squared_and_measured(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        payload = Jolt().encode_pick(kv[0], "key", Pick(4, 4, 2, 0, 0.0))
        measured = relative_error(Jolt().reconstruct(payload), kv[0]) ** 2
        assert Jolt().relative_error(kv[0], payload) == pytest.approx(measured, rel=1e-4)

    def test_relative_error_of_silent_tensor_is_zero(self) -> None:
        silent = torch.zeros(1, 4, 4)
        payload = Jolt().encode_pick(silent, "key", Pick(1, 1, 0, 0, 0.0))
        assert Jolt().relative_error(silent, payload) == 0.0

    def test_summary(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload = Jolt().encode_pick(kv[0], "key", Pick(5, 3, 4, 0, 0.0))
        assert Jolt.summary(payload) == (5, 3, 4)

    def test_cells_measure_spectrum_and_noise(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        jolt = Jolt(bits=(0, 2, 8))
        key_cell, value_cell = jolt.cells({"key": kv[0], "value": kv[1]})
        assert (key_cell.kind, value_cell.kind) == ("key", "value")
        assert key_cell.shape == (4, 96, 32)
        assert key_cell.bits == (0, 2, 8)
        assert key_cell.spectrum is not None
        assert key_cell.noise is not None
        assert key_cell.noise.raw_mse is not None
        assert set(key_cell.noise.raw_mse) == {0, 2, 8}

    def test_calibrate_matches_codec_round_trip(
        self, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        jolt = Jolt(bits=(0, 4))
        spectrum = Spectrum.from_tensor(kv[0])
        noise, rotation = jolt.calibrate(kv[0], "key", spectrum)
        codec = jolt.codec(4, "key", rotation.raw[4])
        restored = codec.decode(codec.encode(kv[0]), (4, 96, 32))
        expected = float((kv[0] - restored).double().square().sum() / kv[0].double().square().sum())
        assert noise.raw_mse is not None
        assert noise.raw_mse[4] == pytest.approx(expected, rel=1e-6)
        # The pilot sits on the spectrum's truncation axis at ranks (T/8, dh/2).
        at = spectrum.truncation_error(torch.tensor([96 // 8]), torch.tensor([32 // 2]))
        assert noise.pilot == pytest.approx(float(at[0]))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_residual_only_prediction_is_exact_in_half_precision(self, dtype: torch.dtype) -> None:
        x = torch.randn(4, 64, 32, generator=torch.Generator().manual_seed(1)).to(dtype)
        jolt = Jolt(bits=(0, 8))
        noise, rotation = jolt.calibrate(x, "key", Spectrum.from_tensor(x))
        pick = Pick(0, 0, 8, 0, 0.0)
        payload = jolt.encode_pick(x, "key", pick, rotation.applies(pick))
        assert noise.raw_mse is not None
        assert noise.raw_mse[8] == pytest.approx(Jolt().relative_error(x, payload), rel=1e-6)

    def test_float16_with_large_norm_does_not_overflow(self) -> None:
        # Leading core entry is ~ ‖X‖ per head = 300 · sqrt(4096 · 16) ≈ 77000 > fp16 max.
        x = torch.full((1, 4096, 16), 300.0, dtype=torch.float16)
        x += torch.randn(x.shape, generator=torch.Generator().manual_seed(0)).half()
        for ratio in (3.0, 12.0):
            key, value = Jolt(ratio=ratio).compress(x, x)
            restored, _ = Jolt(ratio=ratio).restore(key, value)
            assert torch.isfinite(restored).all()
            assert Jolt().relative_error(x, key) < 1e-2

    def test_grouped_quantiser_on_head_dim_not_dividing_128(self) -> None:
        x = torch.randn(2, 32, 80, generator=torch.Generator().manual_seed(0))
        key, _ = Jolt(ratio=3.0, per_channel=False, group_size=40).compress(x, x)
        assert key.metadata["residual_group_size"] == 40

    def test_codec_settings(self) -> None:
        codec = Jolt(seed=3, distribution="rademacher", symmetric=False).codec(4, "value")
        assert codec.bits == 4
        assert codec.seed == 7
        assert codec.distribution == "rademacher"
        assert not codec.symmetric

    def test_tucker_strategy_is_exact(self) -> None:
        strategy = Jolt().tucker(torch.zeros(1, 4, 4))
        assert isinstance(strategy.token_decomposer, Exact)
        assert isinstance(strategy.feature_decomposer, Exact)


class TestFlash:
    @pytest.mark.parametrize(
        ("tokens", "ratio", "cap"),
        [
            (100, 3.0, 32),
            (100, 5.0, 64),
            (2048, 4.9, 64),
            (3200, 3.0, 100),
            (4096, 5.0, 128),
            (16384, 3.0, 512),
            (100000, 8.0, 512),
        ],
    )
    def test_default_cap(self, tokens: int, ratio: float, cap: int) -> None:
        assert Flash.default_cap(tokens, ratio) == cap

    def test_token_mode_is_randomised_with_cap(self) -> None:
        strategy = Flash(ratio=3.0, seed=4).tucker(torch.zeros(1, 3200, 8))
        assert strategy.token_decomposer == Randomized(seed=4, cap=100)
        assert isinstance(strategy.feature_decomposer, Exact)

    def test_explicit_cap_overrides_default(self) -> None:
        strategy = Flash(cap=7).tucker(torch.zeros(1, 3200, 8))
        assert strategy.token_decomposer == Randomized(seed=0, cap=7)

    def test_deterministic_per_seed(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        first = Flash(ratio=2.0, seed=1).compress(*kv)
        second = Flash(ratio=2.0, seed=1).compress(*kv)
        for left, right in zip(first, second, strict=True):
            assert left.metadata == right.metadata
            assert all(torch.equal(left.data[name], right.data[name]) for name in left.data)

    def test_seed_changes_payload(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        first, _ = Flash(ratio=2.0, bits=(8,), seed=1).compress(*kv)
        second, _ = Flash(ratio=2.0, bits=(8,), seed=2).compress(*kv)
        assert not torch.equal(first.data["residual_codes"], second.data["residual_codes"])

    def test_matches_jolt_on_short_context(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        jolt = Jolt(ratio=3.0)
        flash = Flash(ratio=3.0)
        jolt_error = relative_error(jolt.restore(*jolt.compress(*kv))[0], kv[0])
        flash_error = relative_error(flash.restore(*flash.compress(*kv))[0], kv[0])
        # Same allocation; the sketch either falls back to Exact or captures the
        # rank-6 range, so quality matches to within 10 %.
        assert flash_error <= jolt_error * 1.1 + 1e-6

    def test_is_registered_separately(self) -> None:
        assert Flash.method == "flash"
        assert issubclass(Flash, Jolt)


class TestRotationChoice:
    """JoLT measures, per cell and width, whether rotating before quantising helps."""

    def test_calibration_keeps_the_better_rotation_per_width(self) -> None:
        # Channels with scales spanning 1000x: per-channel scales already fit
        # them, and rotating mixes the large channels into every small one.
        scales = torch.logspace(0, 3, 32)
        x = torch.randn(4, 128, 32, generator=torch.Generator().manual_seed(0)) * scales
        jolt = Jolt(bits=(0, 4, 8))
        noise, rotation = jolt.calibrate(x, "key", Spectrum.from_tensor(x))
        assert rotation.raw == {4: False, 8: False}
        assert noise.raw_mse is not None
        for width in (4, 8):
            plain = IntQuantizer(bits=width)
            flat = x.reshape(-1, 32)
            restored = plain.dequantize(plain.quantize(flat))
            expected = float((flat - restored).square().sum() / flat.square().sum())
            assert noise.raw_mse[width] == pytest.approx(expected, rel=1e-5)

    def test_unrotated_payload_round_trips_through_decode(
        self, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(0))
        payload = Jolt().encode_pick(x, "key", Pick(0, 0, 8, 0, 0.0), rotate=False)
        assert payload.metadata["residual_rotate"] is False
        assert torch.equal(Compressor.decode(payload), Jolt().reconstruct(payload))
        assert relative_error(Compressor.decode(payload), x) < 0.01
