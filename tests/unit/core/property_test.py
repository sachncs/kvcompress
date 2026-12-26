"""Hypothesis property tests over every registered compressor.

Invariants checked for every method in :meth:`Compressor.available`:

* restore preserves shape and dtype and the byte accounting is exact;
* the same seed and input give bit-identical payloads;
* payloads survive a safetensors/JSON round trip and decode to exactly what
  :meth:`Compressor.restore` returns;
* allocating methods meet their target ratio whenever it is feasible.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from safetensors.torch import load, save

from kvfold.core import Compressor, Payload
from kvfold.errors import AllocatorNoFeasibleError

METHODS = sorted(Compressor.available())
ALLOCATING = ("jolt", "flash")

SETTINGS = settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@st.composite
def kv_pairs(draw: st.DrawFn) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded Gaussian key/value pairs, ``m ∈ [1, 4]``, ``T ∈ [2, 40]``, ``dh ∈ [2, 32]``."""
    shape = (
        draw(st.integers(min_value=1, max_value=4)),
        draw(st.integers(min_value=2, max_value=40)),
        draw(st.integers(min_value=2, max_value=32)),
    )
    dtype = draw(st.sampled_from([torch.float32, torch.float16]))
    generator = torch.Generator().manual_seed(draw(st.integers(min_value=0, max_value=2**16)))
    return (
        torch.randn(*shape, generator=generator).to(dtype),
        torch.randn(*shape, generator=generator).to(dtype),
    )


@pytest.mark.parametrize("method", METHODS)
@SETTINGS
@given(pair=kv_pairs())
def test_restore_matches_shape_dtype_and_byte_count(
    method: str, pair: tuple[torch.Tensor, torch.Tensor]
) -> None:
    options = {"ratio": 2.0} if method in ALLOCATING else {}
    compressor = Compressor.create(method, **options)
    try:
        payloads = compressor.compress(*pair)
    except AllocatorNoFeasibleError:
        return
    restored = compressor.restore(*payloads)
    for original, payload, output in zip(pair, payloads, restored, strict=True):
        assert output.shape == original.shape
        assert output.dtype == original.dtype
        assert bool(torch.isfinite(output).all())
        tensors = [value for value in payload.data.values() if isinstance(value, torch.Tensor)]
        assert payload.bytes_compressed == sum(t.numel() * t.element_size() for t in tensors)
        assert payload.bytes_original == original.numel() * original.element_size()


@pytest.mark.parametrize("method", ALLOCATING)
@SETTINGS
@given(
    pair=kv_pairs(),
    ratio=st.floats(min_value=1.1, max_value=8.0),
    bits=st.sampled_from([(0, 2, 4, 8), (0, 8), (2, 4), (8,), (0,)]),
)
def test_joint_ratio_meets_target_when_feasible(
    method: str,
    pair: tuple[torch.Tensor, torch.Tensor],
    ratio: float,
    bits: tuple[int, ...],
    joint_ratio: Callable[..., float],
) -> None:
    compressor = Compressor.create(method, ratio=ratio, bits=bits)
    try:
        payloads = compressor.compress(*pair)
    except AllocatorNoFeasibleError:
        return
    # The cost model is exact (or conservative), so only float rounding of the
    # budget can shave the ratio: 0.1 % covers it.
    assert joint_ratio(*payloads) >= ratio * 0.999


class Build:
    """Compressor construction and payload transport shared by the invariants."""

    @staticmethod
    def options(method: str, seed: int) -> dict[str, object]:
        """Options for ``method``: a feasible ratio for allocators, ``seed`` where seeded."""
        fields = Compressor.options(method)
        options: dict[str, object] = {"ratio": 2.0} if method in ALLOCATING else {}
        if "seed" in fields:
            options["seed"] = seed
        return options

    @staticmethod
    def through_safetensors(payload: Payload) -> Payload:
        """Rebuild ``payload`` after a safetensors + JSON round trip of its contents.

        Mirrors :meth:`kvfold.adapter.vllm.VllmBridge.export_kv`: tensors go
        through safetensors, scalar metadata through JSON.
        """
        blob = save({name: tensor.contiguous() for name, tensor in payload.data.items()})
        return Payload(
            method=payload.method,
            shape=tuple(payload.shape),
            dtype=payload.dtype,
            metadata=json.loads(json.dumps(payload.metadata)),
            data=dict(load(blob)),
        )


@pytest.mark.parametrize("method", METHODS)
@SETTINGS
@given(pair=kv_pairs(), seed=st.integers(min_value=0, max_value=2**31 - 1))
def test_same_seed_gives_identical_payloads(
    method: str, pair: tuple[torch.Tensor, torch.Tensor], seed: int
) -> None:
    first = Compressor.create(method, **Build.options(method, seed))
    second = Compressor.create(method, **Build.options(method, seed))
    try:
        expected = first.compress(*pair)
    except AllocatorNoFeasibleError:
        return
    actual = second.compress(*pair)
    for want, got in zip(expected, actual, strict=True):
        assert got.metadata == want.metadata
        assert got.data.keys() == want.data.keys()
        for name, tensor in want.data.items():
            assert torch.equal(got.data[name], tensor), (method, name)


@pytest.mark.parametrize("method", METHODS)
@SETTINGS
@given(pair=kv_pairs())
def test_payload_survives_safetensors_round_trip(
    method: str, pair: tuple[torch.Tensor, torch.Tensor]
) -> None:
    compressor = Compressor.create(method, **Build.options(method, 0))
    try:
        payloads = compressor.compress(*pair)
    except AllocatorNoFeasibleError:
        return
    restored = compressor.restore(*payloads)
    for payload, expected in zip(payloads, restored, strict=True):
        transported = Build.through_safetensors(payload)
        assert transported.bytes_compressed == payload.bytes_compressed
        decoded = Compressor.decode(transported)
        assert decoded.dtype == expected.dtype
        assert torch.equal(decoded, expected), method
