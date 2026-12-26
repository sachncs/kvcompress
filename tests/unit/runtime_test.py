"""Tests for the runtime profiler, seed context and lazy package exports."""

from __future__ import annotations

import pytest
import torch

import kvfold.runtime
from kvfold.runtime.profile import CallRecord, Profile
from kvfold.runtime.seed import Seed


def test_profiler_records() -> None:
    p = Profile()
    with p.record("compress", bytes_in=100):
        pass
    s = p.summary()
    assert s["compress"]["count"] == 1
    assert s["compress"]["bytes_in"] == 100


def test_profiler_aggregate() -> None:
    p = Profile()
    for _ in range(3):
        with p.record("op", bytes_in=10, bytes_out=2):
            pass
    s = p.summary()
    assert s["op"]["count"] == 3
    assert s["op"]["bytes_in"] == 30
    assert s["op"]["bytes_out"] == 6
    assert s["op"]["mean_ms"] == pytest.approx(s["op"]["total_ms"] / 3)


def test_profiler_records_failed_calls() -> None:
    p = Profile()
    with pytest.raises(RuntimeError), p.record("boom"):
        raise RuntimeError("fail")
    assert [r.name for r in p.records] == ["boom"]


def test_profiler_disabled() -> None:
    p = Profile(enabled=False)
    with p.record("op"):
        pass
    assert p.records == []


def test_profiler_reset() -> None:
    p = Profile()
    with p.record("op"):
        pass
    p.reset()
    assert p.records == []


def test_call_record_to_dict() -> None:
    record = CallRecord("x", 1.5, 3, 4)
    assert record.to_dict() == {"name": "x", "duration_ms": 1.5, "bytes_in": 3, "bytes_out": 4}


def test_runtime_lazy_exports() -> None:
    assert kvfold.runtime.Profile is Profile
    assert kvfold.runtime.Seed is Seed
    with pytest.raises(AttributeError, match="no attribute 'Pool'"):
        kvfold.runtime.Pool  # noqa: B018


def test_seed_restores_cpu_rng_state() -> None:
    torch.manual_seed(123)
    before = torch.get_rng_state()
    with Seed(999):
        torch.randn(4)
    assert torch.equal(before, torch.get_rng_state())


def test_seed_is_reproducible_inside_context() -> None:
    with Seed(7):
        first = torch.randn(4)
    with Seed(7):
        second = torch.randn(4)
    assert torch.equal(first, second)


def test_generator_is_seeded_and_independent_of_global_state() -> None:
    before = torch.get_rng_state()
    a = torch.randn(4, generator=Seed(5).generator())
    b = torch.randn(4, generator=Seed(5).generator("cpu"))
    assert torch.equal(a, b)
    assert torch.equal(before, torch.get_rng_state())
    assert not torch.equal(a, torch.randn(4, generator=Seed(6).generator()))


def test_generator_falls_back_to_cpu_for_other_devices() -> None:
    assert Seed(0).generator("meta").device.type == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA fallback")
def test_cuda_generator_without_cuda_falls_back_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="kvfold.runtime.seed"):
        generator = Seed(0).generator("cuda")
    assert generator.device.type == "cpu"
    assert "CUDA unavailable" in caplog.text


def test_seed_repr() -> None:
    assert repr(Seed(3)) == "Seed(value=3)"
