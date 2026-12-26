"""Lifecycle contract shared by framework adapters.

An adapter installs a framework patch with :meth:`Adapter.enable`, removes it
with :meth:`Adapter.disable` and reports its lifecycle through
:meth:`Adapter.state`. Adapters are context managers: entering enables the
patch and leaving disables it.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from types import TracebackType
from typing import Self

__all__ = ["Adapter", "AdapterState"]


@dataclass(frozen=True)
class AdapterState:
    """Immutable lifecycle snapshot of an adapter.

    Attributes:
        name: framework the adapter integrates with.
        enabled: whether the adapter's patch is currently installed.
    """

    name: str
    enabled: bool


class Adapter(abc.ABC):
    """Abstract base for framework adapters."""

    @abc.abstractmethod
    def enable(self) -> None:
        """Install the adapter's patch."""

    @abc.abstractmethod
    def disable(self) -> None:
        """Remove the adapter's patch and restore original behaviour."""

    @abc.abstractmethod
    def state(self) -> AdapterState:
        """Return an immutable snapshot of the adapter's lifecycle."""

    def __enter__(self) -> Self:
        """Enable the adapter and return it."""
        self.enable()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Disable the adapter."""
        self.disable()
