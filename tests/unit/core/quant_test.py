"""Tests for :mod:`kvfold.core.quant`: bit packing, scale layouts and quantisation."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core.quant import BitPacker, IntQuantizer, QuantizedTensor, ScaleLayout


@pytest.fixture
def gaussian() -> torch.Tensor:
    """A large standard-normal sample of shape ``(4096, 64)``."""
    return torch.randn(4096, 64, generator=torch.Generator().manual_seed(0))


class TestBitPacker:
    @pytest.mark.parametrize("bits", [2, 4, 8])
    @pytest.mark.parametrize("length", [1, 3, 5, 7, 13, 64])
    def test_round_trip_for_lengths_not_divisible_by_per_byte(self, bits: int, length: int) -> None:
        packer = BitPacker(bits)
        generator = torch.Generator().manual_seed(bits * 100 + length)
        codes = torch.randint(0, 1 << bits, (6, length), generator=generator)

        packed = packer.pack(codes)

        assert packed.dtype == torch.uint8
        assert packed.shape == (6, packer.packed_length(length))
        assert torch.equal(packer.unpack(packed, length), codes)

    @pytest.mark.parametrize(
        ("bits", "length", "expected"),
        [(2, 1, 1), (2, 4, 1), (2, 5, 2), (4, 3, 2), (4, 8, 4), (8, 7, 7)],
    )
    def test_packed_length_is_ceiling_of_bits_over_eight(
        self, bits: int, length: int, expected: int
    ) -> None:
        assert BitPacker(bits).packed_length(length) == expected

    @pytest.mark.parametrize(("bits", "per_byte"), [(2, 4), (4, 2), (8, 1)])
    def test_per_byte(self, bits: int, per_byte: int) -> None:
        assert BitPacker(bits).per_byte == per_byte

    def test_packs_most_significant_slot_first(self) -> None:
        packed = BitPacker(2).pack(torch.tensor([[3, 0, 1, 2]]))
        assert packed.tolist() == [[0b11000110]]

    @pytest.mark.parametrize("bits", [0, 1, 3, 16])
    def test_rejects_unsupported_widths(self, bits: int) -> None:
        with pytest.raises(ValueError, match="bits must be 2, 4 or 8"):
            BitPacker(bits)

    def test_packs_leading_batch_dimensions(self) -> None:
        codes = torch.randint(0, 4, (2, 3, 9), generator=torch.Generator().manual_seed(1))
        packer = BitPacker(2)
        assert torch.equal(packer.unpack(packer.pack(codes), 9), codes)


class TestScaleLayout:
    @pytest.mark.parametrize(
        ("per_channel", "group_size", "expected"),
        [(True, None, 12), (False, 4, 30), (False, None, 1)],
    )
    def test_count(self, per_channel: bool, group_size: int | None, expected: int) -> None:
        assert ScaleLayout(per_channel, group_size).count(10, 12) == expected

    @pytest.mark.parametrize("group_size", [0, -3])
    def test_rejects_non_positive_group(self, group_size: int) -> None:
        with pytest.raises(ValueError, match="group_size must be positive"):
            ScaleLayout(per_channel=False, group_size=group_size)

    def test_blocks_rejects_indivisible_channels(self) -> None:
        with pytest.raises(ValueError, match="not divisible"):
            ScaleLayout(per_channel=False, group_size=5).blocks(torch.zeros(2, 12))

    def test_group_blocks_shape_and_reduce_dims(self) -> None:
        layout = ScaleLayout(per_channel=False, group_size=4)
        blocks = layout.blocks(torch.zeros(3, 12))
        assert blocks.shape == (3, 3, 4)
        assert layout.reduce_dims(blocks) == (2,)

    def test_per_tensor_reduces_every_dim(self) -> None:
        layout = ScaleLayout(per_channel=False)
        flat = torch.zeros(3, 12)
        assert layout.blocks(flat) is flat
        assert layout.reduce_dims(flat) == (0, 1)


class TestIntQuantizer:
    def test_symmetric_two_bit_uses_all_four_levels(self, gaussian: torch.Tensor) -> None:
        quantizer = IntQuantizer(bits=2)
        quantized = quantizer.quantize(gaussian)
        codes = quantizer.packer.unpack(quantized.codes, quantized.length)
        assert sorted(torch.unique(codes).tolist()) == [0, 1, 2, 3]

    @pytest.mark.parametrize("bits", [2, 4, 8])
    def test_symmetric_levels_are_odd_multiples_of_half_step(
        self, gaussian: torch.Tensor, bits: int
    ) -> None:
        quantizer = IntQuantizer(bits=bits)
        quantized = quantizer.quantize(gaussian)
        half_steps = quantizer.dequantize(quantized) / (quantized.scale / 2)
        nearest = torch.round(half_steps)
        # float32 division of a value built as (k + 0.5) * s; 1e-3 is far below 0.5.
        assert torch.allclose(half_steps, nearest, atol=1e-3)
        assert bool((nearest.remainder(2) == 1).all())
        assert float(nearest.abs().max()) <= quantizer.levels - 1

    @pytest.mark.parametrize("symmetric", [True, False])
    @pytest.mark.parametrize("bits", [2, 4, 8])
    def test_error_is_at_most_half_a_step_without_clipping(
        self, gaussian: torch.Tensor, symmetric: bool, bits: int
    ) -> None:
        quantizer = IntQuantizer(bits=bits, symmetric=symmetric, clip_search=False)
        quantized = quantizer.quantize(gaussian)
        error = (quantizer.dequantize(quantized) - gaussian).abs()
        # Without clipping every value lies inside the quantiser's range, so the
        # nearest level is within half a step; 1e-6 absorbs float32 rounding.
        assert bool((error <= quantized.scale / 2 + 1e-6).all())

    def test_asymmetric_round_trip_stores_offset(self) -> None:
        x = torch.rand(256, 16, generator=torch.Generator().manual_seed(2)) * 5 + 3
        quantizer = IntQuantizer(bits=8, symmetric=False)
        quantized = quantizer.quantize(x)
        assert quantized.offset.shape == quantized.scale.shape == (1, 16)
        # 8-bit codes over a span of ~5 give a step ~0.02; half a step bounds the error.
        assert float((quantizer.dequantize(quantized) - x).abs().max()) <= 5 / 255 / 2 + 1e-5

    def test_asymmetric_constant_input_is_exact(self) -> None:
        x = torch.full((8, 4), 2.5)
        quantizer = IntQuantizer(bits=4, symmetric=False)
        assert torch.equal(quantizer.dequantize(quantizer.quantize(x)), x)

    def test_symmetric_has_empty_offset(self, gaussian: torch.Tensor) -> None:
        assert IntQuantizer(bits=4).quantize(gaussian).offset.numel() == 0

    def test_group_layout(
        self, gaussian: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        quantizer = IntQuantizer(bits=4, per_channel=False, group_size=16)
        quantized = quantizer.quantize(gaussian)
        assert quantized.scale.shape == (4096, 4, 1)
        # Group scales track local ranges at least as well as per-channel 4-bit (0.12).
        assert relative_error(quantizer.dequantize(quantized), gaussian) < 0.12

    def test_group_layout_rejects_indivisible_channels(self, gaussian: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="not divisible"):
            IntQuantizer(bits=4, per_channel=False, group_size=7).quantize(gaussian)

    def test_per_tensor_layout(
        self, gaussian: torch.Tensor, relative_error: Callable[[torch.Tensor, torch.Tensor], float]
    ) -> None:
        quantizer = IntQuantizer(bits=8, per_channel=False)
        quantized = quantizer.quantize(gaussian)
        assert quantized.scale.numel() == 1
        # One 8-bit scale for N(0,1) data: measured 0.010, bound leaves 50 % slack.
        assert relative_error(quantizer.dequantize(quantized), gaussian) < 0.015

    def test_quantize_flattens_leading_dims(self) -> None:
        x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(3))
        quantizer = IntQuantizer(bits=8)
        quantized = quantizer.quantize(x)
        assert quantized.length == 8
        assert quantizer.dequantize(quantized).shape == (6, 8)

    @pytest.mark.parametrize("bits", [2, 4, 8])
    @pytest.mark.parametrize("symmetric", [True, False])
    @pytest.mark.parametrize(
        ("per_channel", "group_size", "columns"),
        [(True, None, 13), (False, 4, 12), (False, None, 9), (True, None, 64)],
    )
    def test_stored_bytes_equals_actual_bytes(
        self, bits: int, symmetric: bool, per_channel: bool, group_size: int | None, columns: int
    ) -> None:
        rows = 37
        quantizer = IntQuantizer(
            bits=bits, symmetric=symmetric, per_channel=per_channel, group_size=group_size
        )
        x = torch.randn(rows, columns, generator=torch.Generator().manual_seed(columns))
        quantized = quantizer.quantize(x)
        actual = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (quantized.codes, quantized.scale, quantized.offset)
        )
        assert quantizer.stored_bytes(rows, columns) == actual

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_clip_search_lowers_two_bit_error(
        self, gaussian: torch.Tensor, symmetric: bool
    ) -> None:
        def mse(quantizer: IntQuantizer) -> float:
            restored = quantizer.dequantize(quantizer.quantize(gaussian))
            return float(((restored - gaussian) ** 2).mean())

        clipped = mse(IntQuantizer(bits=2, symmetric=symmetric))
        absmax = mse(IntQuantizer(bits=2, symmetric=symmetric, clip_search=False))
        # Measured: clipping cuts 2-bit MSE by >= 2.5x on Gaussian data; require 2x.
        assert clipped < absmax / 2

    def test_clip_search_is_skipped_at_eight_bits(self, gaussian: torch.Tensor) -> None:
        with_search = IntQuantizer(bits=8).quantize(gaussian)
        without = IntQuantizer(bits=8, clip_search=False).quantize(gaussian)
        assert torch.equal(with_search.scale, without.scale)
        assert torch.equal(with_search.codes, without.codes)

    @pytest.mark.parametrize(
        ("bits", "symmetric", "bound"),
        # Measured on N(0, 1), per-channel, clip search on:
        # 2b 0.346/0.353, 4b 0.109/0.110, 8b 0.0086/0.0082.
        [
            (2, True, 0.37),
            (2, False, 0.37),
            (4, True, 0.12),
            (4, False, 0.12),
            (8, True, 0.01),
            (8, False, 0.01),
        ],
    )
    def test_relative_error_per_width(
        self,
        gaussian: torch.Tensor,
        bits: int,
        symmetric: bool,
        bound: float,
        relative_error: Callable[[torch.Tensor, torch.Tensor], float],
    ) -> None:
        quantizer = IntQuantizer(bits=bits, symmetric=symmetric)
        assert relative_error(quantizer.dequantize(quantizer.quantize(gaussian)), gaussian) < bound

    def test_levels(self) -> None:
        assert [IntQuantizer(bits=b).levels for b in (2, 4, 8)] == [4, 16, 256]

    def test_rejects_unsupported_width(self) -> None:
        with pytest.raises(ValueError, match="bits must be 2, 4 or 8"):
            IntQuantizer(bits=3)

    def test_dequantize_accepts_handbuilt_tensor(self) -> None:
        quantizer = IntQuantizer(bits=2)
        quantized = QuantizedTensor(
            codes=BitPacker(2).pack(torch.tensor([[0, 1, 2, 3]])),
            scale=torch.full((1, 4), 2.0),
            offset=torch.zeros(0),
            length=4,
        )
        assert quantizer.dequantize(quantized).tolist() == [[-3.0, -1.0, 1.0, 3.0]]


class TestEdgeContracts:
    """Boundary behaviour pinned down by mutation testing of the quantiser."""

    @pytest.mark.parametrize("bits", [2, 4, 8])
    def test_unpack_returns_int64_codes(self, bits: int) -> None:
        packer = BitPacker(bits)
        codes = torch.arange(10, dtype=torch.int64).remainder(1 << bits).reshape(2, 5)
        unpacked = packer.unpack(packer.pack(codes), 5)
        assert unpacked.dtype == torch.int64
        assert torch.equal(unpacked, codes)

    def test_group_of_one_channel_is_allowed(self) -> None:
        layout = ScaleLayout(per_channel=False, group_size=1)
        count = layout.count(3, 4)
        assert count == 12
        assert isinstance(count, int)

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_encoded_codes_are_int64(self, symmetric: bool) -> None:
        quantizer = IntQuantizer(bits=4, symmetric=symmetric, clip_search=False)
        blocks = torch.linspace(-1.0, 1.0, 16).reshape(2, 8)
        scale, offset = quantizer.step(blocks.amin(0, keepdim=True), blocks.amax(0, keepdim=True))
        assert quantizer.encode_codes(blocks, scale, offset).dtype == torch.int64

    def test_narrow_range_keeps_full_resolution(self) -> None:
        # Spans far below 1 must not be widened by the degenerate-span guard.
        x = torch.linspace(0.0, 0.01, 256).reshape(32, 8)
        quantizer = IntQuantizer(bits=8, symmetric=False)
        restored = quantizer.dequantize(quantizer.quantize(x))
        assert float((restored - x).abs().max()) <= 0.01 / 255

    @pytest.mark.parametrize("bits", [2, 4])
    def test_asymmetric_clip_search_picks_the_best_centred_ratio(self, bits: int) -> None:
        generator = torch.Generator().manual_seed(3)
        blocks = torch.randn(64, 8, generator=generator) + 2.0
        blocks[0] = 40.0  # an outlier row makes clipping worthwhile
        quantizer = IntQuantizer(bits=bits, symmetric=False)
        low = blocks.amin(0, keepdim=True)
        high = blocks.amax(0, keepdim=True)
        scale, offset = quantizer.fit(blocks, low, high, (0,))
        centre = (low + high) / 2
        errors = torch.stack(
            [
                quantizer.squared_error(
                    blocks,
                    *quantizer.step(
                        centre + (low - centre) * ratio, centre + (high - centre) * ratio
                    ),
                    (0,),
                )
                for ratio in IntQuantizer.clip_ratios
            ]
        )
        best = errors.min(dim=0).values
        torch.testing.assert_close(quantizer.squared_error(blocks, scale, offset, (0,)), best)
