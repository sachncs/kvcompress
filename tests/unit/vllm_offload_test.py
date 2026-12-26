"""Tests for the Shape B vLLM KV-offload handler.

The data-path methods (:meth:`compress_block`, :meth:`decompress_block`)
are version-agnostic and tested here without vLLM by injecting a stub
base class. The vLLM surface (:class:`OffloadSupport` probes and the
runtime import path) is also exercised end-to-end.
"""

from __future__ import annotations

import threading

import pytest
import torch

from kvfold import Jolt, Pass
from kvfold.adapter.vllm_offload import EvictPool, Offload, OffloadSupport
from kvfold.errors import VLLMAPIDriftError


def test_offload_support_available_returns_bool() -> None:
    assert isinstance(OffloadSupport.available(), bool)


def test_module_imports_without_vllm() -> None:
    """The module must import on systems without vLLM."""
    import kvfold.adapter.vllm_offload  # noqa: F401


def test_vllm_version_probe_is_optional() -> None:
    """The optional adapter must remain importable without vLLM."""
    installed = OffloadSupport.installed_version()
    assert installed is None or isinstance(installed, str)


def test_unsupported_vllm_surface_fails_before_handler_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """An imported but incompatible API must produce a typed error."""

    class DriftedBase:
        def transfer_async(self) -> None:
            pass

    monkeypatch.setattr(OffloadSupport, "base_class", staticmethod(lambda: DriftedBase))
    monkeypatch.setattr(OffloadSupport, "installed_version", staticmethod(lambda: "0.19.1"))
    with pytest.raises(VLLMAPIDriftError, match="get_finished"):
        Offload(compressor=Pass())


def test_unsupported_vllm_version_fails_early(monkeypatch: pytest.MonkeyPatch) -> None:
    """A known unsupported major version must not be used accidentally."""

    class ExpectedBase:
        def transfer_async(self) -> None:
            pass

        def get_finished(self) -> None:
            pass

        def wait(self) -> None:
            pass

    monkeypatch.setattr(OffloadSupport, "base_class", staticmethod(lambda: ExpectedBase))
    monkeypatch.setattr(OffloadSupport, "installed_version", staticmethod(lambda: "1.2.0"))
    with pytest.raises(VLLMAPIDriftError, match="outside supported range"):
        Offload(compressor=Pass())


def test_handler_attributes() -> None:
    """The handler exposes the expected public attributes."""
    comp = Jolt(ratio=3.0)
    handler = Offload(compressor=comp)
    assert handler.name == "jolt-offload"
    assert hasattr(handler, "compress_block")
    assert hasattr(handler, "decompress_block")
    assert hasattr(handler, "transfer_async")
    assert hasattr(handler, "get_finished")
    assert hasattr(handler, "wait")
    # Default pool is thread-safe.
    assert isinstance(handler.eviction_pool, EvictPool)


def test_handler_instantiation_with_real_vllm() -> None:
    """When vLLM is installed, the handler imports the real base ABC
    and binds it into the MRO via __getattr__ forwarding.
    """
    pytest.importorskip("vllm")
    comp = Jolt(ratio=3.0)
    handler = Offload(compressor=comp)
    assert handler.name == "jolt-offload"
    assert handler.base_class is not None


def test_handler_instantiation_without_vllm() -> None:
    """Data-path construction succeeds without vLLM; only base-class
    forwarding methods raise when vLLM is absent."""
    import builtins

    from kvfold import Jolt

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("vllm") or "vllm" in name:
            raise ImportError(f"simulated missing module: {name}")
        return real_import(name, *args, **kwargs)

    comp = Jolt(ratio=3.0)
    builtins.__import__ = fake_import
    try:
        handler = Offload(compressor=comp)
        assert handler.base_class is None
        with pytest.raises(AttributeError):
            handler.some_vllm_only_method()
    finally:
        builtins.__import__ = real_import


def test_thread_safe_pool_round_trip() -> None:
    """Concurrent put/get across multiple threads must not corrupt state."""
    pool = EvictPool()
    n_threads = 16
    n_layers = 32

    barrier = threading.Barrier(n_threads)

    def worker(thread_id: int) -> None:
        barrier.wait()
        for layer in range(n_layers):
            pool.put(layer, "key", (thread_id, layer))
            pool.put(layer, "value", (thread_id, layer + 1000))
            assert pool.get(layer, "key") is not None
            assert pool.get(layer, "value") is not None

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Every layer has both K and V set.
    for layer in range(n_layers):
        snap = pool.get_layer(layer)
        assert "key" in snap
        assert "value" in snap


def test_compress_decompress_round_trip_separates_kv() -> None:
    """Regression: compress_block must not store K as both K and V."""
    comp = Pass()
    handler = Offload(compressor=comp)
    # vLLM's standard layout: (num_layers, num_kv, T, dh).
    torch.manual_seed(0)
    num_layers, tokens, dh = 2, 4, 8
    key_orig = torch.randn(num_layers, tokens, dh)
    value_orig = torch.randn(num_layers, tokens, dh)
    block = torch.stack([key_orig, value_orig], dim=1)  # (num_layers, 2, T, dh)
    stored = handler.compress_block(block)
    assert len(stored) == 2 * num_layers
    for layer in range(num_layers):
        assert (layer, "key") in stored
        assert (layer, "value") in stored
        # K and V payloads must differ (pass keeps them distinct).
        assert not torch.equal(
            stored[(layer, "key")].data["value"],
            stored[(layer, "value")].data["value"],
        )
    # Restore each layer; K and V come back distinct.
    for layer in range(num_layers):
        key, value = handler.decompress_block(layer)
        assert torch.allclose(key, key_orig[layer])
        assert torch.allclose(value, value_orig[layer])
        # K != V across the originals.
        assert not torch.equal(key, value)


def test_compress_block_handles_tuple_input() -> None:
    """Accepts ``(key_block, value_block)`` tuple as well as the 4-D tensor."""
    comp = Pass()
    handler = Offload(compressor=comp)
    torch.manual_seed(0)
    key_orig = torch.randn(2, 4, 8)
    value_orig = torch.randn(2, 4, 8)
    stored = handler.compress_block((key_orig, value_orig))
    assert len(stored) == 4
    for layer in range(2):
        key, value = handler.decompress_block(layer)
        assert torch.allclose(key, key_orig[layer])
        assert torch.allclose(value, value_orig[layer])


def test_compress_block_rejects_unknown_layout() -> None:
    """A 3-D block (no layer axis) must raise loudly, not silently store."""
    comp = Pass()
    handler = Offload(compressor=comp)
    bad = torch.randn(2, 4, 8)  # no layer axis
    with pytest.raises(ValueError, match="unsupported block type"):
        handler.compress_block(bad)


def test_decompress_block_returns_list_of_tuples_for_list_input() -> None:
    """vLLM may pass a list of layer indices; we return one (K, V) per layer."""
    comp = Pass()
    handler = Offload(compressor=comp)
    torch.manual_seed(0)
    key_orig = torch.randn(3, 4, 8)
    value_orig = torch.randn(3, 4, 8)
    block = torch.stack([key_orig, value_orig], dim=1)
    handler.compress_block(block)
    out = handler.decompress_block([0, 2])
    assert len(out) == 2
    key0, value0 = out[0]
    key2, value2 = out[1]
    assert torch.allclose(key0, key_orig[0])
    assert torch.allclose(value0, value_orig[0])
    assert torch.allclose(key2, key_orig[2])
    assert torch.allclose(value2, value_orig[2])


def test_transfer_async_records_job_completion() -> None:
    """A successful transfer_async enqueues a finished job; get_finished drains."""
    comp = Pass()
    handler = Offload(compressor=comp)

    class FakeSpec:
        def __init__(self, blocks: list[int]) -> None:
            self.blocks = blocks

    src = FakeSpec([0, 1])
    dst = FakeSpec([0, 1])
    ok = handler.transfer_async(7, (src, dst))
    assert ok is True
    finished = handler.get_finished()
    assert len(finished) == 1
    job_id, success = finished[0]
    assert job_id == 7
    assert success is True
    # get_finished drains.
    assert handler.get_finished() == []


def test_transfer_async_records_failure_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transfer_async that raises still enqueues a (job_id, success=False)."""
    comp = Pass()
    handler = Offload(compressor=comp)

    def boom(src: object, dst: object) -> None:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(handler, "run_transfer", boom)
    ok = handler.transfer_async(99, (None, None))
    assert ok is False
    assert handler.get_finished() == [(99, False)]


def test_wait_returns_when_jobs_finish() -> None:
    """``wait`` polls and returns once all requested job IDs are in
    the finished list."""
    comp = Pass()
    handler = Offload(compressor=comp)

    handler.finished_jobs.append((1, True))
    handler.finished_jobs.append((2, True))
    handler.wait({1, 2})  # returns immediately


def test_wait_times_out_on_missing_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """``wait`` returns on timeout instead of looping forever."""
    import time

    handler = Offload(compressor=Pass())
    ticks = iter(range(0, 10**6, 1000))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(time, "monotonic", lambda: float(next(ticks)))
    handler.wait({999})
