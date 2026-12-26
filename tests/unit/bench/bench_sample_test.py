"""Tests for KvSample construction and loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from kvfold.bench import KvSample

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "kv" / "gpt2.safetensors"


def test_gaussian_is_deterministic() -> None:
    first = KvSample.gaussian(heads=2, length=4, head_dim=3, seed=1)
    second = KvSample.gaussian(heads=2, length=4, head_dim=3, seed=1)
    assert torch.equal(first.key, second.key)
    assert first.shape == (2, 4, 3)


def test_spectral_shape() -> None:
    sample = KvSample.spectral(heads=2, length=32, head_dim=8, key_ranks=(4, 4))
    assert sample.shape == (2, 32, 8)


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        KvSample("x", torch.zeros(1, 2, 3), torch.zeros(1, 2, 4))


def test_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "kv.safetensors"
    save_file(
        {"layer.3.key": torch.ones(1, 2, 2), "layer.3.value": torch.zeros(1, 2, 2)}, str(path)
    )
    (sample,) = KvSample.load(path)
    assert sample.name == "kv/layer3"
    assert sample.key.dtype == torch.float32


def test_load_rejects_incomplete_layer(tmp_path: Path) -> None:
    path = tmp_path / "kv.safetensors"
    save_file({"layer.0.key": torch.ones(1, 2, 2)}, str(path))
    with pytest.raises(ValueError, match="missing"):
        KvSample.load(path)


def test_gpt2_fixture_contract() -> None:
    samples = KvSample.load(FIXTURE, dtype=None)
    assert [s.name for s in samples] == ["gpt2/layer0", "gpt2/layer5", "gpt2/layer11"]
    for sample in samples:
        assert sample.shape == (12, 256, 64)
        assert sample.key.dtype == torch.float16
