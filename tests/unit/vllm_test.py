"""Tests for the Shape A vLLM bridge (export / import of compressed caches)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from kvfold.adapter.vllm import VllmBridge
from kvfold.core import FORMAT_VERSION, Jolt
from kvfold.errors import SerializationError


class FakeDynamicLayer:
    """Stand-in for transformers.cache_utils.DynamicLayer."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class FakeDynamicCache:
    """Stand-in for transformers.cache_utils.DynamicCache.

    Exposes ``.layers[i].keys`` and ``.layers[i].values`` like the real one.
    """

    def __init__(self, layers: list[FakeDynamicLayer]) -> None:
        self.layers = layers
        self.updates: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    def update(
        self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, cache_kwargs: object = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.updates.append((layer_idx, k, v))
        # Patch the layer in place (matches HF behaviour).
        self.layers[layer_idx].keys = k
        self.layers[layer_idx].values = v
        return k, v


class FakeModel:
    """Minimal HF-style model with a past_key_values cache."""

    def __init__(self, cache: FakeDynamicCache) -> None:
        self.past_key_values = cache


@pytest.fixture
def fake_model() -> Any:
    pytest.importorskip("safetensors")
    torch.manual_seed(0)
    layers = []
    for _ in range(3):
        k = torch.randn(2, 8, 16)
        v = torch.randn(2, 8, 16)
        layers.append(FakeDynamicLayer(k, v))
    cache = FakeDynamicCache(layers)
    return FakeModel(cache)


def blank_model(model: Any) -> FakeModel:
    """Return a model whose cache has the same layout as ``model`` but zeros."""
    layers = [
        FakeDynamicLayer(torch.zeros_like(layer.keys), torch.zeros_like(layer.values))
        for layer in model.past_key_values.layers
    ]
    return FakeModel(FakeDynamicCache(layers))


def write_cells(path: Path, tensors: dict[str, torch.Tensor], sidecar: dict[str, Any]) -> None:
    """Write a hand-made safetensors file and sidecar."""
    from safetensors.torch import save_file

    save_file(tensors, str(path))
    VllmBridge.sidecar_path(path).write_text(json.dumps(sidecar), encoding="utf-8")


def test_export_writes_safetensors_and_versioned_sidecar(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    meta = VllmBridge.export_kv(fake_model, out, method="flash", ratio=2.0)

    assert out.exists()
    sidecar = json.loads(VllmBridge.sidecar_path(out).read_text(encoding="utf-8"))
    assert sidecar["format_version"] == FORMAT_VERSION
    assert set(sidecar["cells"]) == {f"{i}/{kind}" for i in range(3) for kind in ("key", "value")}
    assert {entry.kind for entry in meta.layers} == {"key", "value"}
    assert meta.method == "flash"
    assert set(tmp_path.iterdir()) == {out, VllmBridge.sidecar_path(out)}


def test_export_uses_passed_compressor(fake_model: Any, tmp_path: Path) -> None:
    meta = VllmBridge.export_kv(fake_model, tmp_path / "kv.safetensors", compressor=Jolt(ratio=4.0))
    assert meta.method == "jolt"


def test_export_rejects_options_with_compressor(fake_model: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        VllmBridge.export_kv(
            fake_model, tmp_path / "kv.safetensors", compressor=Jolt(ratio=4.0), ratio=2.0
        )


def test_export_rejects_unknown_option(fake_model: Any, tmp_path: Path) -> None:
    from kvfold.errors import MethodConfigError

    with pytest.raises(MethodConfigError, match="layer_groups"):
        VllmBridge.export_kv(fake_model, tmp_path / "kv.safetensors", layer_groups=2)


def test_export_requires_cache(tmp_path: Path) -> None:
    class Bare:
        pass

    with pytest.raises(RuntimeError, match="could not locate"):
        VllmBridge.export_kv(Bare(), tmp_path / "kv.safetensors")


def test_export_is_atomic_when_serialisation_fails(
    fake_model: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing writer leaves neither a partial file nor a temporary behind."""
    import safetensors.torch

    def explode(tensors: object, filename: str) -> None:
        Path(filename).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", explode)
    out = tmp_path / "kv.safetensors"
    with pytest.raises(OSError, match="disk full"):
        VllmBridge.export_kv(fake_model, out, method="int8")
    assert list(tmp_path.iterdir()) == []


def test_export_keeps_previous_files_when_sidecar_fails(
    fake_model: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither target is replaced unless both files were written."""
    out = tmp_path / "kv.safetensors"
    VllmBridge.export_kv(fake_model, out, method="int8")
    before = out.read_bytes(), VllmBridge.sidecar_path(out).read_bytes()

    def explode(*args: object, **kwargs: object) -> str:
        raise TypeError("not serialisable")

    monkeypatch.setattr(json, "dumps", explode)
    with pytest.raises(TypeError, match="not serialisable"):
        VllmBridge.export_kv(fake_model, out, method="int4")
    assert (out.read_bytes(), VllmBridge.sidecar_path(out).read_bytes()) == before
    assert set(tmp_path.iterdir()) == {out, VllmBridge.sidecar_path(out)}


def test_available_returns_bool() -> None:
    assert isinstance(VllmBridge.available(), bool)


def test_resolve_cache_probes_attributes_in_order() -> None:
    class Model:
        kv_cache = "second"
        cache = "third"

    assert VllmBridge.resolve_cache(Model()) == "second"


@pytest.mark.parametrize(
    ("method", "options", "tolerance"),
    [("pass", {}, 0.0), ("int8", {}, 0.05), ("flash", {"ratio": 2.0}, 1.0)],
)
def test_round_trip_restores_kv(
    fake_model: Any, tmp_path: Path, method: str, options: dict[str, Any], tolerance: float
) -> None:
    out = tmp_path / "kv.safetensors"
    exported = VllmBridge.export_kv(fake_model, out, method=method, **options)
    target = blank_model(fake_model)

    imported = VllmBridge.import_kv(target, out)

    assert imported.method == exported.method
    assert len(imported.layers) == len(exported.layers)
    pairs = zip(fake_model.past_key_values.layers, target.past_key_values.layers, strict=True)
    for index, (original, restored) in enumerate(pairs):
        assert not torch.equal(restored.keys, restored.values), f"layer {index}: K is V"
        for before, after in ((original.keys, restored.keys), (original.values, restored.values)):
            error = float(torch.linalg.norm(before - after) / torch.linalg.norm(before))
            assert error <= tolerance, f"layer {index}: relative error {error:.3f}"


def test_import_rejects_mismatched_format_version(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    VllmBridge.export_kv(fake_model, out, method="pass")
    sidecar_path = VllmBridge.sidecar_path(out)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["format_version"] = FORMAT_VERSION + 1
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    target = blank_model(fake_model)

    with pytest.raises(SerializationError, match="format version"):
        VllmBridge.import_kv(target, out)
    assert all(torch.count_nonzero(layer.keys) == 0 for layer in target.past_key_values.layers)


def test_import_rejects_missing_format_version(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    write_cells(out, {"0/key/value": torch.ones(1)}, {"cells": {}, "cache": {}})
    with pytest.raises(SerializationError, match="format version"):
        VllmBridge.import_kv(fake_model, out)


def test_import_rejects_malformed_keys_before_mutation(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "malformed.safetensors"
    write_cells(
        out,
        {"not-a-cell": torch.ones(1)},
        {"format_version": FORMAT_VERSION, "cells": {}, "cache": {}},
    )
    original = [layer.keys.clone() for layer in fake_model.past_key_values.layers]

    with pytest.raises(SerializationError, match="malformed serialized tensor key"):
        VllmBridge.import_kv(fake_model, out)
    for layer, expected in zip(fake_model.past_key_values.layers, original, strict=True):
        assert torch.equal(layer.keys, expected)


def test_import_rejects_invalid_sidecar_layout(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    write_cells(out, {"0/key/value": torch.ones(1)}, {"format_version": FORMAT_VERSION})
    with pytest.raises(SerializationError, match="invalid cache metadata"):
        VllmBridge.import_kv(fake_model, out)


def test_import_rejects_incomplete_layer(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    VllmBridge.export_kv(fake_model, out, method="pass")
    from safetensors.torch import load_file, save_file

    tensors = {k: v for k, v in load_file(str(out)).items() if not k.startswith("1/value/")}
    save_file(tensors, str(out))
    with pytest.raises(SerializationError, match="layer 1 is missing"):
        VllmBridge.import_kv(blank_model(fake_model), out)


def test_import_non_strict_skips_bad_cells(fake_model: Any, tmp_path: Path) -> None:
    out = tmp_path / "kv.safetensors"
    VllmBridge.export_kv(fake_model, out, method="pass")
    from safetensors.torch import load_file, save_file

    tensors = load_file(str(out))
    tensors["junk"] = torch.ones(1)
    tensors.pop("2/key/value")
    save_file(tensors, str(out))
    target = blank_model(fake_model)

    VllmBridge.import_kv(target, out, strict=False)

    restored = target.past_key_values.layers
    assert torch.equal(restored[0].keys, fake_model.past_key_values.layers[0].keys)
    assert torch.count_nonzero(restored[2].keys) == 0
