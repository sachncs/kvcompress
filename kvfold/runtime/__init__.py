"""Runtime helpers: profiling and reproducible randomness.

Imports are lazy so optional runtime helpers do not become hard dependencies
of the core package.

* :class:`~kvfold.runtime.profile.Profile` times named calls for the
  benchmark suite.
* :class:`~kvfold.runtime.seed.Seed` pins torch RNG state and hands out
  seeded generators.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kvfold.runtime.profile import Profile
    from kvfold.runtime.seed import Seed

LAZY_EXPORTS = {
    "Profile": ("kvfold.runtime.profile", "Profile"),
    "Seed": ("kvfold.runtime.seed", "Seed"),
}

__all__ = ["Profile", "Seed"]


def __getattr__(name: str) -> Any:
    """Import a public runtime class on first access."""
    if name not in LAZY_EXPORTS:
        raise AttributeError(f"module 'kvfold.runtime' has no attribute {name!r}")
    module_name, attr = LAZY_EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value
