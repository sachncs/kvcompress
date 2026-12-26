"""Per-method behaviour of the baseline compressors: pass, casts, int, fp8 and low-rank."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core import Bf16, Float8, Float8Format, Fp16, Int2, Int4, Int8, IntQuant, Low, Pass
from kvfold.errors import DeviceError, DTypeError


@pytest.fixture
def kv() -> tuple[torch.Tensor, torch.Tensor]:
    """A ``(4, 64, 32)`` float32 key/value pair with signed values."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(4, 64, 32, generator=generator), torch.randn(4, 64, 32, generator=generator)


class TestPass:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_exact_identity(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        dtype: torch.dtype,
        joint_ratio: Callable[..., float],
    ) -> None:
        key, value = (tensor.to(dtype) for tensor in kv)
        compressor = Pass()
        payloads = compressor.compress(key, value)
        restored_key, restored_value = compressor.restore(*payloads)
        assert restored_key.dtype == dtype
        assert torch.equal(restored_key, key)
        assert torch.equal(restored_value, value)
        assert joint_ratio(*payloads) == 1.0


class TestFloatCast:
    @pytest.mark.parametrize(
        ("kind", "bound"),
        # Round-to-nearest relative error per element: 2^-11 (fp16), 2^-8 (bf16).
        [(Fp16, 2**-11), (Bf16, 2**-8)],
    )
    def test_halves_fp32(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        kind: type[Fp16 | Bf16],
        bound: float,
        joint_ratio: Callable[..., float],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = kind()
        payloads = compressor.compress(*kv)
        restored_key, _ = compressor.restore(*payloads)
        assert joint_ratio(*payloads) == 2.0
        assert payloads[0].data["value"].dtype == kind.storage_dtype
        assert restored_key.dtype == torch.float32
        assert relative_error(restored_key, kv[0]) < bound

    def test_fp16_on_fp16_input_is_lossless(
        self, kv: tuple[torch.Tensor, torch.Tensor], joint_ratio: Callable[..., float]
    ) -> None:
        key, value = (tensor.half() for tensor in kv)
        compressor = Fp16()
        payloads = compressor.compress(key, value)
        assert joint_ratio(*payloads) == 1.0
        assert torch.equal(compressor.restore(*payloads)[0], key)


class TestIntQuant:
    @pytest.mark.parametrize(
        ("kind", "bound"),
        # Measured on N(0, 1): 0.347, 0.105, 0.0071.
        [(Int2, 0.37), (Int4, 0.12), (Int8, 0.01)],
    )
    def test_ratio_and_error(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        kind: type[IntQuant],
        bound: float,
        joint_ratio: Callable[..., float],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = kind()
        payloads = compressor.compress(*kv)
        restored_key, _ = compressor.restore(*payloads)
        rows, features = 4 * 64, 32
        per_tensor = rows * features * kind.bits // 8 + 4 * features
        assert joint_ratio(*payloads) == pytest.approx(rows * features * 4 / per_tensor)
        assert restored_key.dtype == torch.float32
        assert relative_error(restored_key, kv[0]) < bound

    def test_error_decreases_with_width(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        errors = []
        for kind in (Int2, Int4, Int8):
            compressor = kind()
            errors.append(relative_error(compressor.restore(*compressor.compress(*kv))[0], kv[0]))
        assert errors[0] > errors[1] > errors[2]

    def test_asymmetric_stores_offset(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = Int4(symmetric=False)
        payload, _ = compressor.compress(*kv)
        assert "offset" in payload.data
        # Asymmetric 4-bit is within 10 % of symmetric (0.11 measured).
        assert relative_error(Int4().reconstruct(payload), kv[0]) < 0.12

    def test_group_layout(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = Int8(per_channel=False, group_size=8)
        payload, _ = compressor.compress(*kv)
        assert payload.data["scale"].numel() == 4 * 64 * 4
        assert payload.metadata["group_size"] == 8
        # Groups of 8 track local range better than per-channel (0.0071).
        assert relative_error(Int8().reconstruct(payload), kv[0]) < 0.01

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_restores_input_dtype(
        self, kv: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype
    ) -> None:
        key, value = (tensor.to(dtype) for tensor in kv)
        compressor = Int8()
        restored_key, _ = compressor.restore(*compressor.compress(key, value))
        assert restored_key.dtype == dtype


class TestFloat8:
    @pytest.mark.parametrize(
        ("variant", "fp8"),
        [("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)],
    )
    def test_relative_error_and_bitcast_codes(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        variant: str,
        fp8: torch.dtype,
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        compressor = Float8(variant=variant)  # type: ignore[arg-type]
        key_payload, value_payload = compressor.compress(*kv)
        codes = key_payload.data["codes"]
        assert codes.dtype == torch.uint8
        assert torch.equal(codes.view(fp8).view(torch.uint8), codes)
        restored_key, _ = compressor.restore(key_payload, value_payload)
        # Mantissa precision gives ~0.026 (e4m3) and ~0.052 (e5m2) on N(0, 1).
        # The old numeric uint8 cast dropped signs and fractions: error ~1.44.
        assert relative_error(restored_key, kv[0]) < 0.07

    def test_codes_preserve_sign(self) -> None:
        x = torch.tensor([[-2.0, -0.5, 0.5, 2.0]]).reshape(1, 1, 4)
        payload = Float8(per_channel=False).encode(x, "key")
        values = payload.data["codes"].view(torch.float8_e4m3fn).float()
        assert torch.equal(torch.sign(values.reshape(-1)), torch.tensor([-1.0, -1.0, 1.0, 1.0]))
        # Per-tensor scale maps 2.0 to 448; the e4m3 grid holds all four values.
        assert torch.allclose(Float8().reconstruct(payload), x)

    def test_ratio_on_fp32(
        self, kv: tuple[torch.Tensor, torch.Tensor], joint_ratio: Callable[..., float]
    ) -> None:
        payloads = Float8().compress(*kv)
        # 1 byte per element plus one float32 scale per channel.
        assert joint_ratio(*payloads) == pytest.approx(4 * 64 * 32 * 4 / (4 * 64 * 32 + 4 * 32))

    @pytest.mark.parametrize(
        ("per_channel", "group_size", "scales"), [(False, 8, 4 * 64 * 4), (False, None, 1)]
    )
    def test_scale_layouts(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        per_channel: bool,
        group_size: int | None,
        scales: int,
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        payload, _ = Float8(per_channel=per_channel, group_size=group_size).compress(*kv)
        assert payload.data["scale"].numel() == scales
        # e4m3 relative precision is independent of the scale granularity here.
        assert relative_error(Float8().reconstruct(payload), kv[0]) < 0.07

    def test_restores_input_dtype(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        key, value = (tensor.half() for tensor in kv)
        compressor = Float8()
        assert compressor.restore(*compressor.compress(key, value))[0].dtype == torch.float16

    def test_rejects_integer_input(self) -> None:
        with pytest.raises(DTypeError, match="floating-point"):
            Float8().encode(torch.ones(1, 2, 2, dtype=torch.int32), "key")

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS required")
    def test_rejects_mps(self) -> None:
        with pytest.raises(DeviceError):
            Float8().encode(torch.ones(1, 2, 2, device="mps"), "key")

    @pytest.mark.parametrize(("variant", "maximum"), [("e4m3", 448.0), ("e5m2", 57344.0)])
    def test_format_max(self, variant: str, maximum: float) -> None:
        assert Float8Format(variant).max == maximum

    def test_missing_torch_dtype_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delattr(torch, "float8_e5m2")
        with pytest.raises(DTypeError, match="float8_e5m2"):
            _ = Float8Format.E5M2.dtype


class TestLow:
    def test_float16_singular_values_do_not_overflow(self) -> None:
        # The top singular value is 300 · sqrt(4096 · 16) ≈ 77000 > float16 max.
        x = torch.full((1, 4096, 16), 300.0, dtype=torch.float16)
        key, value = Low(rank=1).compress(x, x)
        restored, _ = Low(rank=1).restore(key, value)
        assert torch.isfinite(restored).all()
        assert torch.allclose(restored.float(), x.float(), rtol=1e-2)

    def test_error_decreases_with_rank(
        self,
        kv: tuple[torch.Tensor, torch.Tensor],
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        errors = []
        for rank in (1, 4, 16, 32):
            compressor = Low(rank=rank)
            errors.append(relative_error(compressor.restore(*compressor.compress(*kv))[0], kv[0]))
        assert errors == sorted(errors, reverse=True)
        assert errors[0] > 0.9
        # Full rank: only fp16 rounding of the bases remains (~3e-4 measured).
        assert errors[-1] < 1e-3

    def test_rank_is_clamped_to_head_dim(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload, _ = Low(rank=500).compress(*kv)
        assert payload.metadata["rank"] == 32
        assert payload.data["s"].dtype == torch.float32
        assert payload.data["u"].dtype == torch.float16

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("ratio", [2.0, 3.0, 5.0])
    def test_ratio_mode_meets_target(
        self, dtype: torch.dtype, ratio: float, joint_ratio: Callable[..., float]
    ) -> None:
        generator = torch.Generator().manual_seed(1)
        key = torch.randn(8, 256, 128, generator=generator).to(dtype)
        value = torch.randn(8, 256, 128, generator=generator).to(dtype)
        compressor = Low(ratio=ratio)
        payloads = compressor.compress(key, value)
        assert joint_ratio(*payloads) >= ratio
        assert compressor.restore(*payloads)[0].dtype == dtype

    def test_rank_for_is_the_largest_fitting_rank(self) -> None:
        x = torch.zeros(8, 256, 128, dtype=torch.float16)
        compressor = Low(ratio=4.0)
        rank = compressor.rank_for(x)
        per_rank = (8 * 256 + 128) * 2 + 4
        budget = x.numel() * 2 / 4.0
        assert rank * per_rank <= budget < (rank + 1) * per_rank

    def test_explicit_rank_overrides_ratio(self) -> None:
        assert Low(ratio=100.0, rank=7).rank_for(torch.zeros(1, 4, 16)) == 7

    def test_tiny_budget_keeps_rank_one(self) -> None:
        assert Low(ratio=1e6).rank_for(torch.zeros(1, 4, 16)) == 1

    def test_restores_input_dtype(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        key, value = (tensor.bfloat16() for tensor in kv)
        compressor = Low(rank=8)
        assert compressor.restore(*compressor.compress(key, value))[0].dtype == torch.bfloat16
