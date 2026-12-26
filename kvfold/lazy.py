"""Lazy package exports.

Packages whose public names live in modules with heavy or optional
dependencies (Transformers, vLLM) export them through a module-level
``__getattr__`` (PEP 562) that delegates to one :class:`LazyExports`.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass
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
