"""Tests for the memory, speed and reconstruction benchmarks (tiny shapes)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from kvfold.bench import (
    KvSample,
    MemoryBenchmark,
    Plotter,
    ReconstructionBenchmark,
    Reporter,
    SpeedBenchmark,
    Timer,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "kv" / "gpt2.safetensors"


@pytest.fixture
def sample() -> KvSample:
    return KvSample.gaussian(heads=2, length=32, head_dim=16)


def test_memory_includes_pass_baseline(sample: KvSample) -> None:
    results = MemoryBenchmark.standard([sample], methods=("jolt", "low"), ratios=(2.0,)).run()
    by_label = {r.label: r for r in results}
    assert by_label["pass"].ratio_achieved == pytest.approx(1.0)
    assert by_label["jolt@2x"].bytes_compressed < by_label["pass"].bytes_compressed
    assert by_label["low@2x"].ratio_target == 2.0


def test_speed_records_timing_statistics(sample: KvSample) -> None:
    bench = SpeedBenchmark.standard(
        [sample], methods=("int8",), timer=Timer(warmup=0, iterations=2)
    )
    (result,) = bench.run()
    assert result.compress.min_ms <= result.compress.max_ms
    assert result.restore.std_ms >= 0
    stream = io.StringIO()
    bench.report(Reporter(stream))
    assert "int8" in stream.getvalue()
    assert bench.parameters()["iterations"] == 2


def test_timer_requires_two_iterations() -> None:
    with pytest.raises(ValueError, match="iterations"):
        Timer(iterations=1)


def test_reconstruction_orders_lossless_below_lossy(sample: KvSample) -> None:
    results = ReconstructionBenchmark.standard([sample], methods=("pass", "int2")).run()
    by_label = {r.label: r for r in results}
    assert by_label["pass"].rel_err_k == 0.0
    assert by_label["int2"].rel_err_k > 0.0


def test_reconstruction_on_real_gpt2_kv() -> None:
    samples = KvSample.load(FIXTURE)[:1]
    results = ReconstructionBenchmark.standard(samples, methods=("jolt",), ratios=(2.0,)).run()
    assert results[0].sample == "gpt2/layer0"
    assert results[0].rel_err_k < 0.05


def test_fixed_rate_contenders_get_a_matched_byte_jolt_rerun() -> None:
    samples = KvSample.load(FIXTURE)[:1]
    bench = ReconstructionBenchmark.standard(samples, methods=("pass", "int4", "flash"))
    by_label = {r.label: r for r in bench.run()}
    # Lossless and rate-controlled contenders are not matched.
    assert {"jolt=pass", "jolt=flash@2x"}.isdisjoint(by_label)
    matched, baseline = by_label["jolt=int4"], by_label["int4"]
    assert matched.method == "jolt"
    assert matched.ratio_achieved >= baseline.ratio_achieved * 0.999
    combined = [(row.rel_err_k**2 + row.rel_err_v**2) / 2 for row in (matched, baseline)]
    assert combined[0] <= combined[1]
    assert bench.parameters()["matched"] == "jolt"


def test_matched_reruns_can_be_disabled(sample: KvSample) -> None:
    bench = ReconstructionBenchmark.standard([sample], methods=("int4",), matched=None)
    assert [r.label for r in bench.run()] == ["int4"]


def test_relative_error_of_zero_tensor() -> None:
    import torch

    zero = torch.zeros(2, 2)
    assert ReconstructionBenchmark.relative_error(zero, zero) == 0.0


def test_plot_returns_false_without_charts(sample: KvSample, tmp_path: Path) -> None:
    bench = SpeedBenchmark.standard(
        [sample], methods=("int8",), timer=Timer(warmup=0, iterations=2)
    )
    assert bench.plot(Plotter(), tmp_path / "x.png") is False


def test_memory_plot_is_skipped_or_written(sample: KvSample, tmp_path: Path) -> None:
    bench = MemoryBenchmark.standard([sample], methods=("int8",))
    written = bench.plot(Plotter(), tmp_path / "memory.png")
    assert written is Plotter.available()
    assert (tmp_path / "memory.png").exists() is written
