"""Tests for :class:`kvfold.runtime.seed.Seed`."""

from __future__ import annotations

import torch

from kvfold.runtime.seed import Seed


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


def test_repr() -> None:
    assert repr(Seed(3)) == "Seed(value=3)"
