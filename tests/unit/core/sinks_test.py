"""Tests for kvfold.core.sinks: attention-sink tokens stored exactly."""

from __future__ import annotations

import logging

import pytest
import torch

from kvfold.core import Compressor
from kvfold.core.sinks import Budget, Sinks
from kvfold.errors import MethodConfigError

SINK_TOKENS = (0, 9)


@pytest.fixture
def pair() -> tuple[torch.Tensor, torch.Tensor]:
    """Float16 ``(4, 64, 32)`` pair whose tokens 0 and 9 carry near-zero values."""
    generator = torch.Generator().manual_seed(7)
    key = torch.randn(4, 64, 32, generator=generator)
    value = torch.randn(4, 64, 32, generator=generator)
    for token in SINK_TOKENS:
        key[:, token] *= 8.0
        value[:, token] *= 0.01
    return key.half(), value.half()


class TestFind:
    def test_finds_tokens_with_small_values(self, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        assert Sinks.find(pair[1], 0.2).index.tolist() == list(SINK_TOKENS)

    def test_one_head_is_enough(self) -> None:
        value = torch.ones(3, 10, 4)
        value[1, 6] = 0.0
        assert Sinks.find(value, 0.2).index.tolist() == [6]

    def test_none_threshold_finds_nothing(self, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        assert Sinks.find(pair[1], None).count == 0

    def test_keeps_at_most_the_limit_smallest_first(self) -> None:
        value = torch.ones(2, 100, 4)
        value[1, 10:60] = torch.linspace(0.001, 0.05, 50).unsqueeze(-1)
        assert Sinks.find(value, 0.2).index.tolist() == [10, 11]

    def test_a_bimodal_head_cannot_claim_most_tokens(self) -> None:
        value = torch.ones(4, 512, 8)
        value[2, ::4] = 0.01
        assert Sinks.find(value, 0.2).count == 11

    def test_zero_values_have_no_sinks(self) -> None:
        assert Sinks.find(torch.zeros(2, 8, 4), 0.2).count == 0


class TestCompress:
    @pytest.mark.parametrize("method", ["int2", "int4", "int8", "jolt", "flash", "low"])
    def test_sink_rows_round_trip_exactly(
        self, pair: tuple[torch.Tensor, torch.Tensor], method: str
    ) -> None:
        compressor = Compressor.create(method)
        payloads = compressor.compress(*pair)
        restored = compressor.restore(*payloads)
        for original, output, payload in zip(pair, restored, payloads, strict=True):
            assert payload.data["sink_index"].tolist() == list(SINK_TOKENS)
            assert tuple(payload.shape) == tuple(original.shape)
            assert torch.equal(output[:, list(SINK_TOKENS)], original[:, list(SINK_TOKENS)])
            assert torch.equal(Compressor.decode(payload), output)

    @pytest.mark.parametrize("method", ["int2", "int4", "jolt", "low"])
    def test_sinks_remove_the_error_on_sink_tokens(
        self, pair: tuple[torch.Tensor, torch.Tensor], method: str
    ) -> None:
        def sink_error(sinks: float | None) -> float:
            compressor = Compressor.create(method, sinks=sinks)
            value = compressor.restore(*compressor.compress(*pair))[1].float()
            return float((value - pair[1].float())[:, list(SINK_TOKENS)].norm())

        assert sink_error(0.2) == 0.0
        assert sink_error(None) > 0.0

    @pytest.mark.parametrize("method", ["jolt", "flash", "low"])
    @pytest.mark.parametrize("ratio", [3.0, 6.0])
    def test_rate_flexible_methods_meet_the_ratio_including_sinks(
        self, pair: tuple[torch.Tensor, torch.Tensor], method: str, ratio: float
    ) -> None:
        compressor = Compressor.create(method, ratio=ratio)
        compressor.compress(*pair)
        assert compressor.history()[-1].compression_ratio >= ratio * 0.999

    def test_sink_bytes_are_counted(self, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        compressor = Compressor.create("int4")
        payload, _ = compressor.compress(*pair)
        rows = 4 * len(SINK_TOKENS) * 32 * 2 + len(SINK_TOKENS) * 4
        inner = sum(
            tensor.numel() * tensor.element_size()
            for name, tensor in payload.data.items()
            if not name.startswith("sink_")
        )
        assert payload.bytes_compressed == inner + rows
        assert payload.stats.bytes_compressed == payload.bytes_compressed

    def test_stats_record_the_sink_count(self, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        compressor = Compressor.create("int4")
        compressor.compress(*pair)
        assert compressor.history()[-1].extra["sinks"] == len(SINK_TOKENS)

    @pytest.mark.parametrize("method", ["fp8", "fp16", "bf16", "pass"])
    def test_relative_precision_methods_store_no_sinks(
        self, pair: tuple[torch.Tensor, torch.Tensor], method: str
    ) -> None:
        key_payload, value_payload = Compressor.create(method).compress(*pair)
        assert "sink_index" not in key_payload.data
        assert "sink_index" not in value_payload.data

    @pytest.mark.parametrize("sinks", [0.0, 1.0, -0.5, 2.0])
    def test_rejects_thresholds_outside_the_unit_interval(self, sinks: float) -> None:
        with pytest.raises(MethodConfigError, match="sinks"):
            Compressor.create("int4", sinks=sinks)


class TestBudget:
    def test_nothing_reserved_keeps_the_target(self) -> None:
        assert Budget(original=1000).ratio(4.0, 1000) == 4.0

    def test_reserved_bytes_tighten_the_rest(self) -> None:
        # 1000 bytes at 4x leave 250; the sinks take 50 of them, the rest get 200.
        assert Budget(original=1000, reserved=50).ratio(4.0, 950) == pytest.approx(950 / 200)

    def test_sinks_beyond_the_budget_fall_back_to_the_target(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="kvfold.core.sinks"):
            assert Budget(original=1000, reserved=400).ratio(4.0, 600) == 4.0
        assert "sinks use 400 of 250 budget bytes" in caplog.text
