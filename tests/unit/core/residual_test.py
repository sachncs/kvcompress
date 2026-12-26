"""Tests for :class:`kvfold.core.residual.ResidualCodec`."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core import Jolt, ResidualCodec

CODECS = [
    ResidualCodec(bits=2, seed=0),
    ResidualCodec(bits=4, seed=5, distribution="rademacher"),
    ResidualCodec(bits=8, seed=1, symmetric=False),
    ResidualCodec(bits=4, seed=2, per_channel=False, group_size=8),
    ResidualCodec(bits=2, seed=3, symmetric=False, per_channel=False),
]


@pytest.fixture
def residual() -> torch.Tensor:
    """A Gaussian residual of shape ``(4, 50, 32)``."""
    return torch.randn(4, 50, 32, generator=torch.Generator().manual_seed(0))


class TestMetadata:
    @pytest.mark.parametrize("codec", CODECS, ids=repr)
    def test_round_trip(self, codec: ResidualCodec) -> None:
        assert ResidualCodec.from_metadata(codec.metadata()) == codec

    def test_metadata_keys_are_prefixed(self) -> None:
        assert all(key.startswith("residual_") for key in ResidualCodec(bits=2, seed=0).metadata())

    @pytest.mark.parametrize("metadata", [{}, {"residual_bits": 0}, {"residual_bits": "0"}])
    def test_zero_bits_means_no_codec(self, metadata: dict[str, object]) -> None:
        assert ResidualCodec.from_metadata(metadata) is None


class TestEncodeDecode:
    @pytest.mark.parametrize("codec", CODECS, ids=repr)
    def test_stored_bytes_equals_encoded_bytes(
        self, codec: ResidualCodec, residual: torch.Tensor
    ) -> None:
        data = codec.encode(residual)
        encoded = sum(tensor.numel() * tensor.element_size() for tensor in data.values())
        assert codec.stored_bytes((4, 50, 32)) == encoded

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_offset_only_for_asymmetric(self, residual: torch.Tensor, symmetric: bool) -> None:
        data = ResidualCodec(bits=4, seed=0, symmetric=symmetric).encode(residual)
        assert ("residual_offset" in data) is not symmetric
        assert {"residual_codes", "residual_scale"} <= set(data)

    @pytest.mark.parametrize("codec", CODECS, ids=repr)
    def test_decode_returns_float32_of_shape(
        self, codec: ResidualCodec, residual: torch.Tensor
    ) -> None:
        restored = codec.decode(codec.encode(residual), (4, 50, 32))
        assert restored.shape == (4, 50, 32)
        assert restored.dtype == torch.float32

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_error_decreases_with_bits(
        self,
        residual: torch.Tensor,
        symmetric: bool,
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        errors = []
        for bits in (2, 4, 8):
            codec = ResidualCodec(bits=bits, seed=0, symmetric=symmetric)
            errors.append(
                relative_error(codec.decode(codec.encode(residual), (4, 50, 32)), residual)
            )
        assert errors[0] > errors[1] > errors[2]
        # The rotation is exactly invertible, so 8-bit error is quantisation-only
        # (~0.009 on Gaussian data); the pre-orthonormalisation bug left it near 1.
        assert errors[2] < 0.015

    def test_encode_accepts_half_precision(
        self, residual: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        codec = ResidualCodec(bits=8, seed=0)
        restored = codec.decode(codec.encode(residual.to(torch.float16)), (4, 50, 32))
        # fp16 input rounding (~5e-4) plus 8-bit quantisation (~0.009).
        assert relative_error(restored, residual) < 0.015

    def test_different_seeds_give_different_codes(self, residual: torch.Tensor) -> None:
        first = ResidualCodec(bits=4, seed=0).encode(residual)
        second = ResidualCodec(bits=4, seed=1).encode(residual)
        assert not torch.equal(first["residual_codes"], second["residual_codes"])

    def test_same_seed_is_deterministic(self, residual: torch.Tensor) -> None:
        first = ResidualCodec(bits=4, seed=7).encode(residual)
        second = ResidualCodec(bits=4, seed=7).encode(residual)
        assert all(torch.equal(first[key], second[key]) for key in first)

    def test_decoding_with_wrong_seed_fails(
        self, residual: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        data = ResidualCodec(bits=8, seed=0).encode(residual)
        wrong = ResidualCodec(bits=8, seed=1).decode(data, (4, 50, 32))
        # A mismatched rotation scrambles the vectors: error is ~sqrt(2), not ~0.01.
        assert relative_error(wrong, residual) > 1.0

    def test_rotation_is_orthogonal(self) -> None:
        matrix = ResidualCodec(bits=2, seed=4).rotation(24, torch.device("cpu"))
        assert torch.allclose(matrix @ matrix.t(), torch.eye(24), atol=1e-5)


class TestJoltSeeds:
    @pytest.mark.parametrize("seed", [0, 3])
    def test_cell_seed_separates_keys_and_values(self, seed: int) -> None:
        jolt = Jolt(seed=seed)
        assert jolt.cell_seed("key") == 2 * seed
        assert jolt.cell_seed("value") == 2 * seed + 1

    def test_payload_seeds_differ_between_key_and_value(self) -> None:
        generator = torch.Generator().manual_seed(1)
        key = torch.randn(4, 64, 32, generator=generator)
        value = torch.randn(4, 64, 32, generator=generator)
        key_payload, value_payload = Jolt(ratio=2.0, bits=(8,), seed=5).compress(key, value)
        assert key_payload.metadata["residual_seed"] == 10
        assert value_payload.metadata["residual_seed"] == 11
