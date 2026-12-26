"""Tests for the :class:`kvfold.core.Compressor` catalogue, payload envelope and stats."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import pytest
import torch

from kvfold import core
from kvfold.core import (
    FORMAT_VERSION,
    Compressor,
    Family,
    Flash,
    Float8,
    Int4,
    Jolt,
    Low,
    Pass,
    Payload,
    Stats,
)
from kvfold.errors import (
    CacheValidationError,
    MethodConfigError,
    SerializationError,
    ShapeError,
    UnsupportedMethodError,
)

METHODS = ("jolt", "flash", "low", "int2", "int4", "int8", "fp8", "fp16", "bf16", "pass")


@pytest.fixture
def kv() -> tuple[torch.Tensor, torch.Tensor]:
    """A ``(4, 64, 32)`` float32 key/value pair."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(4, 64, 32, generator=generator), torch.randn(4, 64, 32, generator=generator)


class TestExports:
    def test_every_public_name_is_importable(self) -> None:
        missing = [name for name in core.__all__ if not hasattr(core, name)]
        assert missing == []

    def test_unknown_attribute_raises(self) -> None:
        with pytest.raises(AttributeError, match="NotARealThing"):
            _ = core.NotARealThing  # type: ignore[attr-defined]


class TestCatalogue:
    def test_available_lists_exactly_the_builtins(self) -> None:
        assert set(Compressor.available()) == set(METHODS)
        assert len(Compressor.available()) == len(METHODS)

    @pytest.mark.parametrize("method", METHODS)
    def test_resolve_round_trips_method_name(self, method: str) -> None:
        assert Compressor.resolve(method).method == method

    @pytest.mark.parametrize(
        ("method", "family"),
        [
            ("jolt", Family.LOW_RANK),
            ("flash", Family.LOW_RANK),
            ("low", Family.LOW_RANK),
            ("int2", Family.QUANTISED),
            ("fp8", Family.QUANTISED),
            ("fp16", Family.CAST),
            ("bf16", Family.CAST),
            ("pass", Family.PASSTHROUGH),
        ],
    )
    def test_family(self, method: str, family: Family) -> None:
        assert Compressor.resolve(method).family is family

    def test_resolve_unknown_method(self) -> None:
        with pytest.raises(UnsupportedMethodError, match="nope"):
            Compressor.resolve("nope")

    def test_create_unknown_method(self) -> None:
        with pytest.raises(UnsupportedMethodError):
            Compressor.create("JOLT")

    def test_registering_a_taken_name_fails(self) -> None:
        before = dict(Compressor.catalogue)
        with pytest.raises(TypeError, match="already registered"):

            @dataclasses.dataclass(kw_only=True)
            class Impostor(Pass):
                method: ClassVar[str] = "int4"

        assert Compressor.catalogue == before

    def test_abstract_intermediates_are_not_registered(self) -> None:
        assert "IntQuant" not in {cls.__name__ for cls in Compressor.catalogue.values()}


class TestCreate:
    @pytest.mark.parametrize("method", METHODS)
    def test_defaults(self, method: str) -> None:
        compressor = Compressor.create(method)
        assert isinstance(compressor, Compressor.resolve(method))

    def test_options_are_applied(self) -> None:
        jolt = Compressor.create("jolt", ratio=4.0, bits=(8, 0, 8), seed=3)
        assert isinstance(jolt, Jolt)
        assert jolt.ratio == 4.0
        assert jolt.bits == (0, 8)
        assert jolt.seed == 3

    @pytest.mark.parametrize(
        ("method", "options"),
        [
            ("jolt", {"rank": 4}),
            ("pass", {"bits": 4}),
            ("int4", {"bits": 8}),
            ("fp16", {"dtype": torch.float16}),
        ],
    )
    def test_unknown_option(self, method: str, options: dict[str, object]) -> None:
        with pytest.raises(MethodConfigError, match="unknown field"):
            Compressor.create(method, **options)

    @pytest.mark.parametrize(
        ("method", "options"),
        [
            ("jolt", {"ratio": 0.5}),
            ("jolt", {"ratio": 1.0}),
            ("jolt", {"bits": (3,)}),
            ("jolt", {"bits": ()}),
            ("jolt", {"dtype": torch.int8}),
            ("jolt", {"distribution": "cauchy"}),
            ("flash", {"ratio": 0.5}),
            ("low", {"rank": 0}),
            ("low", {"ratio": 1.0}),
            ("fp8", {"variant": "e3m4"}),
            ("fp8", {"per_channel": True, "group_size": 4}),
        ],
    )
    def test_invalid_value(self, method: str, options: dict[str, object]) -> None:
        with pytest.raises(MethodConfigError):
            Compressor.create(method, **options)

    def test_int_rejects_non_positive_group_size_at_create(self) -> None:
        with pytest.raises(MethodConfigError):
            Compressor.create("int4", per_channel=False, group_size=0)

    @pytest.mark.parametrize(
        ("method", "fields"),
        [
            (
                "jolt",
                {
                    "ratio",
                    "bits",
                    "dtype",
                    "distribution",
                    "symmetric",
                    "per_channel",
                    "group_size",
                    "seed",
                    "allocator",
                },
            ),
            (
                "flash",
                {
                    "ratio",
                    "bits",
                    "dtype",
                    "distribution",
                    "symmetric",
                    "per_channel",
                    "group_size",
                    "seed",
                    "allocator",
                    "cap",
                },
            ),
            ("low", {"ratio", "rank", "dtype"}),
            ("int2", {"symmetric", "per_channel", "group_size"}),
            ("fp8", {"variant", "per_channel", "group_size"}),
            ("fp16", set()),
            ("pass", set()),
        ],
    )
    def test_options_list_init_fields(self, method: str, fields: set[str]) -> None:
        assert set(Compressor.options(method)) == fields

    def test_options_without_method_uses_the_class(self) -> None:
        assert set(Low.options()) == {"ratio", "rank", "dtype"}
        assert Compressor.options() == {}


class TestDecode:
    @pytest.mark.parametrize("method", METHODS)
    def test_payloads_carry_format_version(
        self, method: str, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        for payload in Compressor.create(method).compress(*kv):
            assert payload.metadata["format_version"] == FORMAT_VERSION
            assert payload.format_version == FORMAT_VERSION
            assert payload.method == method

    @pytest.mark.parametrize("method", METHODS)
    def test_decode_equals_restore(
        self, method: str, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        compressor = Compressor.create(method)
        key_payload, value_payload = compressor.compress(*kv)
        key, value = compressor.restore(key_payload, value_payload)
        assert torch.equal(Compressor.decode(key_payload), key)
        assert torch.equal(Compressor.decode(value_payload), value)

    @pytest.mark.parametrize("version", [0, 1, FORMAT_VERSION + 1])
    def test_rejects_wrong_format_version(
        self, version: int, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        payload, _ = Pass().compress(*kv)
        payload.metadata["format_version"] = version
        with pytest.raises(SerializationError, match=f"version {version}"):
            Compressor.decode(payload)

    def test_rejects_missing_format_version(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload, _ = Pass().compress(*kv)
        del payload.metadata["format_version"]
        assert payload.format_version == 0
        with pytest.raises(SerializationError):
            Compressor.decode(payload)

    def test_rejects_unknown_method(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload, _ = Pass().compress(*kv)
        payload.method = "zip"
        with pytest.raises(UnsupportedMethodError):
            Compressor.decode(payload)


class TestValidation:
    @pytest.mark.parametrize("method", ["jolt", "int4", "pass"])
    def test_shape_mismatch(self, method: str) -> None:
        with pytest.raises(CacheValidationError):
            Compressor.create(method).compress(torch.zeros(2, 8, 4), torch.zeros(2, 8, 5))

    @pytest.mark.parametrize("method", ["jolt", "int4", "pass"])
    def test_non_3d(self, method: str) -> None:
        with pytest.raises(ShapeError, match="3-D"):
            Compressor.create(method).compress(torch.zeros(8, 4), torch.zeros(8, 4))

    @pytest.mark.parametrize("method", ["jolt", "int4", "pass"])
    def test_empty_axis(self, method: str) -> None:
        with pytest.raises(ShapeError, match="zero-length"):
            Compressor.create(method).compress(torch.zeros(2, 0, 4), torch.zeros(2, 0, 4))


class TestHistory:
    @pytest.mark.parametrize("method", METHODS)
    def test_records_each_compress_call(
        self, method: str, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        compressor = Compressor.create(method)
        payloads = compressor.compress(*kv)
        compressor.compress(*kv)
        history = compressor.history()
        assert [stats.cell_count for stats in history] == [1, 2]
        assert history[0].bytes_original == 2 * kv[0].numel() * 4
        assert history[0].bytes_compressed == sum(payload.bytes_compressed for payload in payloads)

    def test_history_is_a_copy_and_clear_empties_it(
        self, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        compressor = Pass()
        compressor.compress(*kv)
        compressor.history().clear()
        assert len(compressor.history()) == 1
        compressor.clear_history()
        assert compressor.history() == []

    def test_jolt_records_picks_and_timing(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        compressor = Jolt(ratio=3.0)
        compressor.compress(*kv)
        (stats,) = compressor.history()
        assert stats.extra["target_ratio"] == 3.0
        assert len(stats.extra["key_pick"]) == 3
        assert len(stats.extra["value_pick"]) == 3
        assert stats.compress_ms > 0.0
        assert stats.compression_ratio >= 3.0

    def test_history_is_not_compared(self) -> None:
        used = Int4()
        used.compress(torch.ones(1, 2, 2), torch.ones(1, 2, 2))
        assert used == Int4()

    def test_estimate_size(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        compressor = Float8()
        payload, _ = compressor.compress(*kv)
        assert compressor.estimate_size(payload) == payload.bytes_compressed


class TestStats:
    def test_ratio_of_empty_record(self) -> None:
        assert Stats().compression_ratio == 1.0

    def test_to_dict_flattens_extra(self) -> None:
        stats = Stats(bytes_original=100, bytes_compressed=25, extra={"note": "x"})
        record = stats.to_dict()
        assert record["compression_ratio"] == 4.0
        assert record["note"] == "x"
        assert {
            "compress_ms",
            "restore_ms",
            "reconstruction_error",
            "cell_count",
            "error_bound",
        } <= set(record)


class TestPayload:
    def test_byte_accounting(self) -> None:
        payload = Payload(
            method="pass",
            shape=(2, 3, 4),
            dtype=torch.bfloat16,
            metadata={},
            data={
                "a": torch.zeros(5, dtype=torch.int8),
                "nested": [{"b": torch.zeros(3)}, (torch.zeros(2, dtype=torch.float16),)],
                "scalar": 7,
            },
        )
        assert payload.bytes_original == 24 * 2
        assert payload.bytes_compressed == 5 + 12 + 4
        assert len(Payload.iter_tensors(payload.data)) == 3

    def test_bytes_original_for_unlisted_dtype(self) -> None:
        payload = Payload(method="pass", shape=(4,), dtype=torch.complex64, metadata={}, data={})
        assert payload.bytes_original == 32

    def test_resident_bytes_count_shared_storage_once(self) -> None:
        base = torch.zeros(10)
        payload = Payload(
            method="pass",
            shape=(10,),
            dtype=torch.float32,
            metadata={},
            data={"a": base[:5], "b": base[5:]},
        )
        assert payload.bytes_compressed == 40
        assert payload.bytes_resident == 40

    def test_resident_bytes_include_whole_storage(self) -> None:
        base = torch.zeros(10)
        payload = Payload(
            method="pass", shape=(2,), dtype=torch.float32, metadata={}, data={"a": base[:2]}
        )
        assert payload.bytes_compressed == 8
        assert payload.bytes_resident == 40

    def test_package_stamps_stats(self, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
        payload, _ = Flash().compress(*kv)
        assert payload.stats.bytes_original == payload.bytes_original
        assert payload.stats.bytes_compressed == payload.bytes_compressed
