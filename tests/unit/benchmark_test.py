"""Tests for the shared benchmark contract: provenance, contenders, JSON, tables."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from kvfold.bench import Column, Contender, KvSample, MemoryBenchmark, Provenance, Reporter


def test_provenance_records_runtime() -> None:
    provenance = Provenance.capture(7, benchmark="x")
    assert provenance.seed == 7
    assert provenance.torch
    assert provenance.device in {"cpu", "cuda"}
    assert provenance.extra == {"benchmark": "x"}
    assert set(provenance.to_dict()) >= {"git_commit", "created", "python"}


def test_contender_uses_rate_knob_when_present() -> None:
    jolt = Contender.at_ratio("jolt", 4.0, head_dim=64)
    assert jolt.label == "jolt@4x"
    assert jolt.target == 4.0
    assert jolt.compressor.ratio == 4.0  # type: ignore[attr-defined]


def test_contender_fixed_rate_method_ignores_ratio() -> None:
    int4 = Contender.at_ratio("int4", 4.0, head_dim=64)
    assert int4.label == "int4"
    assert int4.target is None


def test_lineup_deduplicates_fixed_rate_methods() -> None:
    labels = [c.label for c in Contender.lineup(("jolt", "int8"), (2.0, 3.0), head_dim=16)]
    assert labels == ["jolt@2x", "int8", "jolt@3x"]


def test_standard_rejects_mixed_head_dims() -> None:
    samples = [
        KvSample.gaussian(heads=1, length=8, head_dim=4),
        KvSample.gaussian(heads=1, length=8, head_dim=8),
    ]
    with pytest.raises(ValueError, match="head_dim"):
        MemoryBenchmark.standard(samples)


def test_to_json_includes_provenance_parameters_and_results(tmp_path: Path) -> None:
    sample = KvSample.gaussian(heads=2, length=16, head_dim=8)
    bench = MemoryBenchmark.standard([sample], methods=("jolt",), ratios=(2.0,), seed=3)
    path = bench.to_json(tmp_path / "nested" / "memory.json")
    data = json.loads(path.read_text())
    assert data["benchmark"] == "memory"
    assert data["provenance"]["seed"] == 3
    assert data["parameters"]["contenders"] == ["jolt@2x"]
    assert [row["label"] for row in data["results"]] == ["pass", "jolt@2x"]


def test_reporter_renders_columns_and_missing_values() -> None:
    stream = io.StringIO()
    Reporter(stream).table(
        "t", [Column("a", "A", 4, align="<"), Column("b", "B", 6, ".1f")], [{"a": "x", "b": None}]
    )
    lines = stream.getvalue().splitlines()
    assert lines[0] == "== t =="
    assert lines[1] == "A         B"
    assert lines[3] == "x         -"
