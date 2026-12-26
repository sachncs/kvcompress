"""Tests for the runtime profiler and lazy package exports."""

from __future__ import annotations

import pytest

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
    with pytest.raises(AttributeError):
        kvfold.runtime.Pool  # noqa: B018
