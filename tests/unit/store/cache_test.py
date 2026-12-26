"""Tests for Cache and Pool."""

from __future__ import annotations

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from kvfold.core import Compressor
from kvfold.errors import CacheMissingLayerError
from kvfold.store.compress import Cache
from kvfold.store.manager import Pool
from kvfold.store.metadata import LayerMeta, Meta
from kvfold.store.ports import CacheBackend

# Options keeping every lossy method well inside the 0.5 error bound on Gaussian
# input: the round-trip tests exercise cache plumbing, not compression quality.
LOSSY_OPTIONS: dict[str, dict[str, float]] = {
    "jolt": {"ratio": 3.0},
    "flash": {"ratio": 3.0},
    "low": {"ratio": 1.5, "rank": 16},
}


@pytest.fixture
def comp() -> Compressor:
    return Compressor.create("fp16")


@pytest.fixture
def kv() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 8, 16, generator=generator), torch.randn(2, 8, 16, generator=generator)


def test_store_and_retrieve(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    k_hat, v_hat = cache.retrieve(0)
    assert k_hat.shape == kv[0].shape
    assert v_hat.shape == kv[1].shape
    assert cache.metadata().dtype == "torch.float32"


def test_store_4d_input_normalizes(comp: Compressor) -> None:
    cache = Cache(compressor=comp)
    k = torch.randn(2, 4, 8, 16)
    cache.store(layer=0, key=k, value=k.clone())
    k_hat, _ = cache.retrieve(0)
    assert k_hat.shape == (8, 8, 16)


def test_cache_moves_reconstructed_tensors_to_requested_device(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp, device="cpu")
    cache.store(layer=0, key=kv[0], value=kv[1])
    key, value = cache.retrieve(0)
    assert key.device.type == "cpu"
    assert value.device.type == "cpu"


def test_normalize_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        Cache.normalize(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4))
    with pytest.raises(ValueError, match="unsupported K/V rank"):
        Cache.normalize(torch.zeros(2, 3), torch.zeros(2, 3))


def test_clear(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.clear()
    assert 0 not in cache
    assert len(cache) == 0
    assert cache.metadata().layers == []


def test_evict_layer(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.store(layer=1, key=kv[0], value=kv[1])
    cache.evict_layer(0)
    cache.evict_layer(42)
    assert 0 not in cache
    assert 1 in cache
    assert set(cache.metadata().index) == {(1, "key"), (1, "value")}


def test_max_layers_lru(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp, max_layers=2)
    for layer in range(3):
        cache.store(layer=layer, key=kv[0], value=kv[1])
    assert list(cache.layers()) == [1, 2]
    assert {entry.layer for entry in cache.metadata().layers} == {1, 2}


def test_retrieve_refreshes_lru(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp, max_layers=2)
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.store(layer=1, key=kv[0], value=kv[1])
    cache.retrieve(0)
    cache.store(layer=2, key=kv[0], value=kv[1])
    assert list(cache.layers()) == [0, 2]


def test_restore_refreshes_lru(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp, max_layers=2)
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.store(layer=1, key=kv[0], value=kv[1])
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.store(layer=2, key=kv[0], value=kv[1])
    assert list(cache.layers()) == [0, 2]


def test_replacing_layer_does_not_duplicate_metadata(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp, max_layers=1)
    cache.store(layer=0, key=kv[0], value=kv[1])
    cache.store(layer=0, key=kv[0] * 2, value=kv[1] * 2)
    assert len(cache.metadata().layers) == 2
    cache.store(layer=1, key=kv[0], value=kv[1])
    assert set(cache.metadata().index) == {(1, "key"), (1, "value")}


def test_store_records_group_but_no_seed(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp)
    cache.store(3, kv[0], kv[1], group_id=2, group_size=4)
    entry = cache.metadata().layer(3)
    assert (entry.group_id, entry.group_size) == (2, 4)
    assert "seed" not in entry.to_dict()


def test_store_rejects_removed_parameters(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp)
    with pytest.raises(TypeError):
        cache.store(0, kv[0], kv[1], seed=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        cache.store(0, kv[0], kv[1], bits=(4,))  # type: ignore[call-arg]


def test_memory_accounting(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    used = cache.memory_used()
    assert used == cache.memory_original() // 2
    assert cache.memory_resident() >= used
    assert cache.compression_ratio() == pytest.approx(2.0)


@pytest.mark.parametrize("method", ["jolt", "int4", "fp16", "pass"])
def test_memory_used_equals_payload_bytes(
    method: str, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=Compressor.create(method, **LOSSY_OPTIONS.get(method, {})))
    for layer in range(3):
        cache.store(layer, kv[0], kv[1])
    expected = sum(
        cache.payload(layer, kind).bytes_compressed
        for layer in cache.layers()
        for kind in ("key", "value")
    )
    assert cache.memory_used() == expected
    assert cache.metadata().bytes_compressed() == expected
    assert cache.stats()["bytes_compressed"] == expected


def test_stats(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    s = cache.stats()
    assert s["n_layers"] == 1
    assert s["bytes_resident"] >= s["bytes_compressed"]
    assert s["method"] == "fp16"


def test_layers_iterator(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    for i in range(3):
        cache.store(layer=i, key=kv[0], value=kv[1])
    assert list(cache.layers()) == [0, 1, 2]


def test_payload_access(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    assert cache.payload(0, "key").method == "fp16"
    assert cache.payload(0, "value").shape == tuple(kv[1].shape)
    with pytest.raises(ValueError, match="kind"):
        cache.payload(0, "weird")


def test_missing_layer_raises(comp: Compressor) -> None:
    cache = Cache(compressor=comp)
    with pytest.raises(CacheMissingLayerError) as info:
        cache.retrieve(7)
    assert info.value.layer == 7
    with pytest.raises(CacheMissingLayerError):
        cache.payload(7, "key")
    with pytest.raises(CacheMissingLayerError):
        cache.entry(7)


def test_pool_missing_layer_raises(comp: Compressor) -> None:
    pool = Pool(compressor=comp)
    with pytest.raises(CacheMissingLayerError):
        pool.retrieve(3)
    with pytest.raises(CacheMissingLayerError):
        pool.payload(3, "value")


def test_failed_metadata_preparation_preserves_existing_layer(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = Cache(compressor=comp)
    cache.store(layer=0, key=kv[0], value=kv[1])
    original = cache.entries[0]

    def fail(*args: object, **kwargs: object) -> LayerMeta:
        raise ValueError("malformed payload metadata")

    monkeypatch.setattr(LayerMeta, "from_payload", fail)
    with pytest.raises(ValueError, match="malformed payload"):
        cache.store(layer=0, key=kv[0], value=kv[1])
    assert cache.entries[0] is original


def test_metadata_is_an_independent_snapshot(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp)
    cache.store(0, kv[0], kv[1])
    snapshot = cache.metadata()
    assert isinstance(snapshot, Meta)
    snapshot.clear()
    assert len(cache.metadata().layers) == 2


@pytest.mark.parametrize("method", Compressor.available())
def test_round_trip_every_method(method: str) -> None:
    generator = torch.Generator().manual_seed(1)
    key = torch.randn(4, 32, 16, generator=generator)
    value = torch.randn(4, 32, 16, generator=generator)
    cache = Cache(compressor=Compressor.create(method, **LOSSY_OPTIONS.get(method, {})))
    cache.store(0, key, value)
    k_hat, v_hat = cache.retrieve(0)
    assert k_hat.shape == key.shape
    assert v_hat.shape == value.shape
    if method == "pass":
        assert torch.equal(k_hat, key)
        assert torch.equal(v_hat, value)
    else:
        assert float((k_hat - key).norm() / key.norm()) < 0.5
        assert float((v_hat - value).norm() / value.norm()) < 0.5
    assert cache.metadata().layer(0).shape == tuple(key.shape)


def test_jolt_metadata_carries_ranks() -> None:
    # Low-rank input, so the allocator factorises rather than coding the
    # residual alone (which it correctly prefers for Gaussian noise).
    generator = torch.Generator().manual_seed(0)
    basis = torch.randn(2, 32, 2, generator=generator)
    key = basis @ torch.randn(2, 2, 16, generator=generator)
    value = basis @ torch.randn(2, 2, 16, generator=generator)
    cache = Cache(compressor=Compressor.create("jolt", ratio=3.0))
    cache.store(0, key, value)
    entry = cache.metadata().layer(0)
    payload = cache.payload(0, "key")
    assert entry.r_token == payload.metadata["r_token"] > 0
    assert entry.r_feature == payload.metadata["r_feature"] > 0
    assert entry.bits > 0
    assert entry.core_dtype is not None


def test_cache_serializes_concurrent_store_and_retrieve(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp)
    barrier = threading.Barrier(16)

    def worker(layer: int) -> None:
        barrier.wait()
        for _ in range(5):
            cache.store(layer, kv[0], kv[1])
            cache.retrieve(layer)

    # ``result()`` re-raises any worker failure in the test thread.
    with ThreadPoolExecutor(max_workers=16) as pool:
        for future in [pool.submit(worker, layer) for layer in range(16)]:
            future.result()
    assert len(cache) == 16
    assert len(cache.metadata().index) == 32
    assert cache.memory_used() == cache.metadata().bytes_compressed()


def test_cache_concurrent_eviction_keeps_metadata_consistent(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    cache = Cache(compressor=comp, max_layers=4)
    barrier = threading.Barrier(8)

    def worker(offset: int) -> None:
        barrier.wait()
        for i in range(10):
            layer = (offset + i) % 8
            cache.store(layer, kv[0], kv[1])
            with contextlib.suppress(CacheMissingLayerError):
                cache.retrieve(layer)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(worker, offset) for offset in range(8)]:
            future.result()
    assert len(cache) == 4
    meta = cache.metadata()
    assert {entry.layer for entry in meta.layers} == set(cache.layers())


def test_pool_store_retrieve_clear(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    pool = Pool(compressor=comp)
    pool.store(0, kv[0], kv[1])
    k, _ = pool.retrieve(0)
    assert k.shape == kv[0].shape
    assert 0 in pool
    pool.clear()
    assert len(pool) == 0
    assert pool.live_layers == []


def test_pool_accepts_injected_backend(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    backend = Cache(compressor=comp)
    pool = Pool(compressor=comp, backend=backend)
    pool.store(0, kv[0], kv[1], group_id=1, group_size=2)
    assert pool.cache is backend
    assert pool.live_layers == [0]
    assert backend.metadata().layer(0).group_id == 1


def test_pool_can_back_another_pool(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    inner: CacheBackend = Pool(compressor=comp)
    outer = Pool(compressor=comp, backend=inner)
    outer.store(0, kv[0], kv[1])
    assert 0 in inner
    assert outer.payload(0, "key").method == "fp16"


def test_pool_evict_layer(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    pool = Pool(compressor=comp)
    pool.store(0, kv[0], kv[1])
    pool.evict_layer(0)
    assert 0 not in pool
    assert pool.live_layers == []


def test_pool_stats(comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]) -> None:
    pool = Pool(compressor=comp)
    pool.store(0, kv[0], kv[1])
    s = pool.stats()
    assert s["live_layers"] == [0]
    assert pool.memory_used() > 0
    assert pool.memory_resident() >= pool.memory_used()
    assert pool.memory_original() > 0
    assert pool.compression_ratio() >= 1.0
    assert pool.metadata().method == "fp16"


def test_pool_live_layers_matches_lru_eviction(
    comp: Compressor, kv: tuple[torch.Tensor, torch.Tensor]
) -> None:
    pool = Pool(compressor=comp, max_layers=1)
    pool.store(0, kv[0], kv[1])
    pool.store(1, kv[0], kv[1])
    assert pool.live_layers == [1]
    assert list(pool.layers()) == [1]


# Metadata-index consistency regressions (B-01: clear() resets the index;
# B-02: eviction rebuilds it).


def test_clear_resets_index() -> None:
    meta = Meta(method="pass", dtype="float32")
    meta.add_layer(LayerMeta(layer=3, kind="key", m=1, tokens=4, dh=4))
    cache = Cache(compressor=Compressor.create("pass"), metadata=meta)
    cache.store(0, torch.randn(1, 4, 4), torch.randn(1, 4, 4))
    cache.clear()
    assert meta.index == {}
    assert meta.layers == []


def test_evict_keeps_index_consistent() -> None:
    cache = Cache(compressor=Compressor.create("pass"))
    for layer in range(2):
        cache.store(layer, torch.randn(1, 4, 4), torch.randn(1, 4, 4))
    cache.evict_layer(0)
    assert cache.meta.index == {(1, "key"): 0, (1, "value"): 1}


def test_drop_layer_rebuilds_index() -> None:
    meta = Meta(method="pass", dtype="float32")
    for layer, kind in [(0, "key"), (0, "value"), (1, "key"), (1, "value")]:
        meta.add_layer(LayerMeta(layer=layer, kind=kind, m=1, tokens=4, dh=4))
    meta.drop_layer(0)
    assert meta.index == {(1, "key"): 0, (1, "value"): 1}
