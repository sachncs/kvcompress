"""Regression tests: the metadata index stays consistent with stored layers.

Covers:
- B-01: clear() must reset meta.index.
- B-02: evict_layer() / LRU eviction must rebuild the index.
"""

from __future__ import annotations

import torch

from kvfold.core import Compressor
from kvfold.store.compress import Cache
from kvfold.store.metadata import LayerMeta, Meta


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
