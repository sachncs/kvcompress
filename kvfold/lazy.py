"""Lazy package exports and optional dependencies.

Packages whose public names live in modules with heavy or optional
dependencies (Transformers, vLLM) export them through a module-level
``__getattr__`` (PEP 562) that delegates to one :class:`LazyExports`.
:class:`OptionalModule` asks whether such a dependency is installed
without importing it to find out.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import logging
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LazyExports:
    """Names a package exports on first access instead of at import.

    Attributes:
        package: dotted name of the exporting package, for error messages.
        targets: exported name -> ``(module, attribute)`` that provides it.
    """

    package: str
    targets: Mapping[str, tuple[str, str]]

    def resolve(self, name: str, namespace: MutableMapping[str, Any]) -> Any:
        """Import ``name``, cache it in ``namespace`` and return it.

        Args:
            name: the attribute requested from the package.
            namespace: the package's ``globals()``, so later lookups skip
                this method.

        Returns:
            The exported object.

        Raises:
            AttributeError: if the package does not export ``name``.
        """
        target = self.targets.get(name)
        if target is None:
            raise AttributeError(f"module {self.package!r} has no attribute {name!r}")
        module, attribute = target
        log.debug("kvfold: importing %s.%s for %s", module, attribute, self.package)
        value = getattr(importlib.import_module(module), attribute)
        namespace[name] = value
        return value

    def __iter__(self) -> Iterator[str]:
        """Iterate over the exported names."""
        return iter(self.targets)


@dataclass(frozen=True)
class OptionalModule:
    """A module kvfold uses only when it is installed.

    Attributes:
        name: dotted module path, e.g. ``"vllm.v1.kv_offload.worker.worker"``.
    """

    name: str

    @property
    def distribution(self) -> str:
        """The installed distribution that provides the top-level package."""
        return self.name.partition(".")[0]

    def present(self) -> bool:
        """``True`` when every package on the dotted path can be found.

        Each prefix is checked in turn, so a missing parent package reads as
        absent instead of raising the way ``find_spec("a.b")`` does when
        ``a`` is not installed.
        """
        parts = self.name.split(".")
        prefixes = (".".join(parts[: depth + 1]) for depth in range(len(parts)))
        found = all(importlib.util.find_spec(prefix) is not None for prefix in prefixes)
        if not found:
            log.debug("kvfold: optional module %s is not installed", self.name)
        return found

    def load(self) -> ModuleType | None:
        """Import and return the module, or ``None`` when it is not installed."""
        return importlib.import_module(self.name) if self.present() else None

    def version(self) -> str | None:
        """The installed distribution's version, or ``None`` when it is absent."""
        installed = {entry.metadata["Name"].lower() for entry in importlib.metadata.distributions()}
        if self.distribution.lower() not in installed:
            log.debug("kvfold: distribution %s is not installed", self.distribution)
            return None
        return importlib.metadata.version(self.distribution)
