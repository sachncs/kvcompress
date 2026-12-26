"""Tests for the lazy-export ``__getattr__`` of :mod:`kvfold.runtime`.

The core package's exports are covered by ``tests/unit/core/registry_test.py``.
"""

from __future__ import annotations

import pytest


def test_runtime_lazily_exports_profile() -> None:
    from kvfold.runtime import Profile
    from kvfold.runtime.profile import Profile as Direct

    assert Profile is Direct


def test_runtime_lazily_exports_seed() -> None:
    from kvfold.runtime import Seed
    from kvfold.runtime.seed import Seed as Direct

    assert Seed is Direct


def test_runtime_unknown_name_raises() -> None:
    from kvfold import runtime

    with pytest.raises(AttributeError, match="no attribute 'PhantomSymbol'"):
        _ = runtime.PhantomSymbol
