"""Tests for the lazy-export ``__getattr__`` in ``kvfold.adapter``.

The adapter package resolves its integrations on first access so importing it
does not pull in optional dependencies.
"""

from __future__ import annotations

import pytest

import kvfold.adapter as adapter_package


@pytest.mark.parametrize("name", sorted(adapter_package.LAZY_EXPORTS))
def test_lazy_exports_resolve_to_named_classes(name: str) -> None:
    value = getattr(adapter_package, name)
    assert isinstance(value, type)
    assert value.__name__ == name


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute"):
        adapter_package.__getattr__("NoSuchSymbol")


def test_lazy_exports_cached_after_first_lookup() -> None:
    first = adapter_package.HF
    assert adapter_package.__dict__["HF"] is first
    assert adapter_package.HF is first


def test_package_exports_lazy_names() -> None:
    assert set(adapter_package.LAZY_EXPORTS) <= set(adapter_package.__all__)
