"""Hypothesis property tests over every registered compressor."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from kvfold.core import Compressor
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
