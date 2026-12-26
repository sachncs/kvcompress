"""Runtime helpers: profiling and reproducible randomness.

Imports are lazy so optional runtime helpers do not become hard dependencies
of the core package.

* :class:`~kvfold.runtime.profile.Profile` times named calls for the
  benchmark suite.
* :class:`~kvfold.runtime.seed.Seed` pins torch RNG state and hands out
  seeded generators.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kvfold.lazy import LazyExports

if TYPE_CHECKING:
    from kvfold.runtime.profile import Profile
    from kvfold.runtime.seed import Seed

EXPORTS = LazyExports(
    "kvfold.runtime",
    {
        "Profile": ("kvfold.runtime.profile", "Profile"),
        "Seed": ("kvfold.runtime.seed", "Seed"),
    },
)

__all__ = ["Profile", "Seed"]


def __getattr__(name: str) -> Any:
    """Resolve a lazy export (PEP 562); see :class:`LazyExports`.

    Raises:
        AttributeError: if ``kvfold.runtime`` does not export ``name``.
    """
    return EXPORTS.resolve(name, globals())
