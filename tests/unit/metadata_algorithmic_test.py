"""Tests for cache metadata records and their serialisation."""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

from kvfold.core import Compressor
from kvfold.errors import SerializationError
from kvfold.store.metadata import LayerMeta, Meta


def cell(layer: int = 0, kind: str = "key", **overrides: object) -> LayerMeta:
    fields: dict[str, object] = {"layer": layer, "kind": kind, "m": 4, "tokens": 64, "dh": 32}
    fields.update(overrides)
    return LayerMeta(**fields)  # type: ignore[arg-type]


def test_layer_meta_roundtrip() -> None:
    lc = cell(
        5,
        r_token=16,
        r_feature=8,
        bits=4,
        core_dtype="float16",
        bytes_original=65536,
        bytes_compressed=8192,
        group_id=2,
        group_size=3,
    )
    assert LayerMeta.from_dict(lc.to_dict()) == lc


def test_layer_meta_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        cell().layer = 3  # type: ignore[misc]


def test_layer_meta_rejects_unknown_keys() -> None:
    data = cell().to_dict()
    data["seed"] = 0
    with pytest.raises(SerializationError, match="unknown LayerMeta keys"):
        LayerMeta.from_dict(data)


def test_layer_meta_rejects_missing_keys() -> None:
    data = cell().to_dict()
    del data["dh"]
    with pytest.raises(SerializationError, match="missing LayerMeta keys"):
        LayerMeta.from_dict(data)


def test_layer_meta_shape_and_ratio() -> None:
    assert cell(tokens=128, dh=64).shape == (4, 128, 64)
    assert cell(bytes_original=1000, bytes_compressed=500).compression_ratio == 2.0
    assert cell().compression_ratio == 1.0


def test_layer_meta_from_payload_jolt() -> None:
    compressor = Compressor.create("jolt", ratio=3.0)
    kp, _ = compressor.compress(torch.randn(2, 16, 8), torch.randn(2, 16, 8))
    meta = LayerMeta.from_payload(1, "key", kp, group_id=1, group_size=2)
    assert meta.shape == (2, 16, 8)
    assert meta.r_token == kp.metadata["r_token"]
    assert meta.bits == kp.metadata["bits"]
    assert meta.core_dtype == kp.metadata["core_dtype"]
    assert meta.bytes_compressed == kp.bytes_compressed
    assert meta.bytes_original == kp.bytes_original
    assert (meta.group_id, meta.group_size) == (1, 2)


def test_layer_meta_from_payload_without_ranks() -> None:
    kp, _ = Compressor.create("fp16").compress(torch.randn(2, 4, 8), torch.randn(2, 4, 8))
    meta = LayerMeta.from_payload(0, "key", kp)
    assert (meta.r_token, meta.r_feature, meta.bits, meta.core_dtype) == (0, 0, 0, None)


def test_meta_layer_lookup() -> None:
    meta = Meta(method="jolt", dtype="float16")
    meta.add_layer(cell(0, "key"))
    meta.add_layer(cell(0, "value"))
    meta.add_layer(cell(1, "key"))
    assert meta.layer(0).kind == "key"
    assert meta.layer(1).kind == "key"
    with pytest.raises(KeyError, match="no metadata for layer 99"):
        meta.layer(99)


def test_meta_add_layer_replaces() -> None:
    meta = Meta(method="jolt", dtype="float16")
    meta.add_layer(cell(bytes_compressed=100))
    meta.add_layer(cell(bytes_compressed=200))
    assert len(meta.layers) == 1
    assert meta.layer(0).bytes_compressed == 200


def test_meta_constructor_builds_index() -> None:
    meta = Meta(method="jolt", dtype="float16", layers=[cell(0, "key"), cell(0, "value")])
    assert meta.index == {(0, "key"): 0, (0, "value"): 1}


def test_meta_bytes_aggregates() -> None:
    meta = Meta(method="jolt", dtype="float16")
    meta.add_layer(cell(0, "key", bytes_original=1000, bytes_compressed=300))
    meta.add_layer(cell(0, "value", bytes_original=1000, bytes_compressed=500))
    assert meta.bytes_original() == 2000
    assert meta.bytes_compressed() == 800
    assert meta.compression_ratio() == 2.5


def test_meta_roundtrip_through_json() -> None:
    meta = Meta(
        method="flash",
        dtype="bfloat16",
        layer_groups=4,
        bits_allowed=(0, 2, 4, 8),
        extras={"calibration": "default"},
    )
    meta.add_layer(cell(3, r_token=16, r_feature=8, bits=4, core_dtype="float16"))
    data = json.loads(json.dumps(meta.to_dict()))
    assert data["schema_version"] == 2
    restored = Meta.from_dict(data)
    assert restored == meta
    assert restored.index == meta.index


@pytest.mark.parametrize("version", [None, 1, 3, "2"])
def test_meta_rejects_other_schema_versions(version: object) -> None:
    data = Meta(method="jolt", dtype="float16").to_dict()
    if version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = version
    with pytest.raises(SerializationError, match="schema version"):
        Meta.from_dict(data)


def test_meta_rejects_missing_method() -> None:
    data = Meta(method="jolt", dtype="float16").to_dict()
    del data["method"]
    with pytest.raises(SerializationError, match="method"):
        Meta.from_dict(data)


def test_meta_rejects_malformed_layer() -> None:
    data = Meta(method="jolt", dtype="float16", layers=[cell()]).to_dict()
    data["layers"][0]["bogus"] = 1
    with pytest.raises(SerializationError):
        Meta.from_dict(data)


def test_meta_drop_and_clear() -> None:
    meta = Meta(method="jolt", dtype="float16", layers=[cell(0), cell(1)])
    meta.drop_layer(0)
    assert meta.index == {(1, "key"): 0}
    meta.clear()
    assert meta.layers == []
    assert meta.index == {}


def test_meta_empty_defaults() -> None:
    meta = Meta(method="jolt", dtype="float16")
    assert meta.layers == []
    assert meta.compression_ratio() == 1.0
    assert meta.bits_allowed == (0, 2, 4, 8)
