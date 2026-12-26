"""Tests for the Typer CLI (CliRunner; HF commands use a stubbed generator)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import kvfold
from kvfold.cli import Cli, app

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "kv" / "gpt2.safetensors"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def fake_generate(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def generate(
        self: Cli, model_id: str, prompt: str, max_new: int, method: str, **settings: Any
    ) -> tuple[str, dict[str, Any]]:
        calls.append({"model": model_id, "method": method, **settings})
        return f"{prompt} ...", {"compress_calls": 1, "ratio": 3.0, "generate_ms": 10.0}

    monkeypatch.setattr(Cli, "generate", generate)
    return calls


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == kvfold.__version__


def test_log_level_configures_root_logger(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--log-level", "debug", "version"])
    assert result.exit_code == 0
    assert logging.getLogger().level == logging.DEBUG
    runner.invoke(app, ["--log-level", "WARNING", "version"])


def test_log_level_rejects_unknown(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--log-level", "LOUD", "version"])
    assert result.exit_code != 0


def test_validate_skip_hf(runner: CliRunner) -> None:
    result = runner.invoke(app, ["validate", "--skip-hf"])
    assert result.exit_code == 0, result.stdout
    assert "jolt round-trip rel error" in result.stdout
    assert "flash round-trip rel error" in result.stdout
    assert "kvfold validate: OK" in result.stdout


def test_validate_with_hf_uses_generator(runner: CliRunner, fake_generate: list) -> None:
    result = runner.invoke(app, ["validate"])
    assert result.exit_code == 0, result.stdout
    assert "HF smoke test: Hello ..." in result.stdout
    assert fake_generate == [{"model": "gpt2", "method": "flash", "ratio": 2.0}]


def test_benchmark_synthetic_writes_json(runner: CliRunner, tmp_path: Path) -> None:
    args = ["benchmark", "--suite", "memory", "--length", "16", "--head-dim", "8", "--heads", "2"]
    args += ["--method", "jolt", "--ratio", "2", "--output-dir", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert "== memory ==" in result.stdout
    data = json.loads((tmp_path / "memory.json").read_text())
    assert data["provenance"]["seed"] == 0
    assert data["parameters"]["samples"] == {"gaussian": [2, 16, 8]}


def test_benchmark_all_suites_on_captured_kv(runner: CliRunner) -> None:
    args = ["benchmark", "--kv", str(FIXTURE), "--method", "int8", "--iterations", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    for name in ("memory", "speed", "reconstruction"):
        assert f"== {name} ==" in result.stdout
    assert "gpt2/layer11" in result.stdout


def test_benchmark_rejects_unknown_suite(runner: CliRunner) -> None:
    result = runner.invoke(app, ["benchmark", "--suite", "nope"])
    assert result.exit_code != 0


def test_compress_converts_target_to_ratio(runner: CliRunner, fake_generate: list) -> None:
    result = runner.invoke(app, ["compress", "--model", "gpt2", "--target", "0.25"])
    assert result.exit_code == 0, result.stdout
    assert "Hello, my name is ..." in result.stdout
    assert fake_generate[0]["ratio"] == 4.0
    assert fake_generate[0]["cache_implementation"] == "dynamic"


def test_profile_reports_throughput(runner: CliRunner, fake_generate: list) -> None:
    result = runner.invoke(app, ["profile", "--max-new", "5", "--method", "jolt"])
    assert result.exit_code == 0, result.stdout
    assert "tokens_per_s" in result.stdout
    assert "500.00" in result.stdout
    assert fake_generate[0]["method"] == "jolt"


def test_perplexity_command(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from kvfold.paper.perplexity import PerplexityBenchmark

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=32))
    monkeypatch.setattr(PerplexityBenchmark, "load_model", lambda self: model.eval())
    monkeypatch.setattr(
        PerplexityBenchmark, "load_chunks", lambda self: [torch.randint(0, 32, (8,))]
    )
    output = tmp_path / "ppl.json"
    args = [
        "perplexity",
        "--method",
        "int8",
        "--ratio",
        "1",
        "--ratio",
        "2",
        "--output",
        str(output),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert "== perplexity ==" in result.stdout
    assert len(json.loads(output.read_text())["results"]) == 2


def test_capture_command(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kvfold.bench.capture import KvCapture, KvSnapshot

    seen: dict[str, Any] = {}

    class Stub:
        def capture(self, prompt: str | None) -> KvSnapshot:
            import torch

            seen["prompt"] = prompt
            tensors = {"layer.0.key": torch.zeros(1, 2, 2), "layer.0.value": torch.zeros(1, 2, 2)}
            return KvSnapshot(tensors, {"model_id": "stub", "layers": [0]})

    def from_pretrained(model_id: str, **options: Any) -> Stub:
        seen.update(model=model_id, **options)
        return Stub()

    monkeypatch.setattr(KvCapture, "from_pretrained", staticmethod(from_pretrained))
    output = tmp_path / "kv.safetensors"
    args = ["capture", "--output", str(output), "--layer", "0", "--max-tokens", "8"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert output.exists()
    assert seen["layers"] == [0]
    assert seen["max_tokens"] == 8
    assert seen["prompt"] is None


def test_help_lists_methods(runner: CliRunner) -> None:
    result = runner.invoke(app, ["compress", "--help"])
    assert result.exit_code == 0
    assert "jolt" in result.stdout
    assert "--target" in result.stdout
