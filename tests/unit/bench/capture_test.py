"""Tests for KvCapture with a fake model and, offline, with cached gpt2."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvfold.bench import KvCapture, KvSample


class FakeTokenizer:
    def __call__(self, text: str, return_tensors: str) -> SimpleNamespace:
        return SimpleNamespace(input_ids=torch.arange(len(text.split())).unsqueeze(0))


class FakeModel:
    """Returns a Transformers-style cache of 3 layers shaped (1, heads=2, T, 4)."""

    def __call__(self, input_ids: torch.Tensor, use_cache: bool) -> SimpleNamespace:
        length = input_ids.shape[1]
        layers = [
            SimpleNamespace(
                keys=torch.full((1, 2, length, 4), float(i)),
                values=torch.full((1, 2, length, 4), -float(i)),
            )
            for i in range(3)
        ]
        return SimpleNamespace(past_key_values=SimpleNamespace(layers=layers))


def make_capture(**options: object) -> KvCapture:
    return KvCapture(model=FakeModel(), tokenizer=FakeTokenizer(), model_id="fake", **options)


def test_capture_selects_layers_and_truncates(tmp_path: Path) -> None:
    snapshot = make_capture(layers=(0, 2), max_tokens=5).capture("a b c d e f g")
    assert set(snapshot.tensors) == {"layer.0.key", "layer.0.value", "layer.2.key", "layer.2.value"}
    assert snapshot.tensors["layer.2.key"].shape == (2, 5, 4)
    assert snapshot.tensors["layer.2.key"].dtype == torch.float16
    assert snapshot.provenance["prompt"] == "a b c d e f g"
    assert snapshot.provenance["prompt_source"] is None

    path = snapshot.save(tmp_path / "fake.safetensors")
    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar["layers"] == [0, 2]
    assert sidecar["torch"] == torch.__version__
    loaded = KvSample.load(path)
    assert [s.name for s in loaded] == ["fake/layer0", "fake/layer2"]
    assert float(loaded[1].value[0, 0, 0]) == -2.0


def test_capture_samples_and_default_prompt() -> None:
    snapshot = make_capture().capture()
    assert snapshot.provenance["prompt"] == KvCapture.default_prompt
    assert len(snapshot.samples()) == 3


def test_capture_rejects_missing_layer() -> None:
    with pytest.raises(ValueError, match="out of range"):
        make_capture(layers=(7,)).capture("x y")


@pytest.mark.integration
def test_capture_gpt2_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        capture = KvCapture.from_pretrained("gpt2", layers=(11,), max_tokens=16)
    except OSError as error:
        pytest.skip(f"gpt2 not cached: {error}")
    snapshot = capture.capture()
    assert snapshot.tensors["layer.11.key"].shape == (12, 16, 64)
    assert snapshot.provenance["revision"]
