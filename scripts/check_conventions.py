"""Enforce kvfold's naming and structure conventions.

Fails on:

* any definition or attribute assignment of a name with a leading underscore
  (``_x``, ``self._x``, ``def _f``, ``class _C``, ``import a as _b``,
  ``__x``); dunders (``__init__``) and the throwaway ``_`` are allowed;
* any module-level ``def`` inside the ``kvfold`` package other than
  ``__getattr__`` and functions decorated with ``@triton.jit``;
* any ``try`` statement inside the ``kvfold`` package. Check the condition
  up front, return the failure as a value (``Allocator.attempt``), or
  register cleanup with ``contextlib.ExitStack``.

Usage::

    python scripts/check_conventions.py [PATH ...]   # default: kvfold
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Violation:
    """One convention breach.

    Attributes:
        path: file containing the breach.
        line: 1-based line number.
        message: description of the breach.
    """

    path: str
    line: int
    message: str

    def __str__(self) -> str:
        """Return ``path:line: message``."""
        return f"{self.path}:{self.line}: {self.message}"


class ConventionChecker:
    """Checks Python sources for leading-underscore names, free functions and ``try``.

    Args:
        package: directory name whose files may not define module-level functions.
    """

    allowed_functions = frozenset({"__getattr__"})

    def __init__(self, package: str = "kvfold") -> None:
        """Initialise the checker."""
        self.package = package

    @staticmethod
    def is_private(name: str | None) -> bool:
        """Return ``True`` for ``_x``/``__x`` names; dunders and ``_`` are public."""
        if not name or not name.startswith("_") or name == "_":
            return False
        return not (name.startswith("__") and name.endswith("__") and len(name) > 4)

    @staticmethod
    def is_triton_jit(decorator: ast.expr) -> bool:
        """Return ``True`` for ``@triton.jit`` and ``@triton.jit(...)``."""
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return (
            isinstance(target, ast.Attribute)
            and target.attr == "jit"
            and isinstance(target.value, ast.Name)
            and target.value.id == "triton"
        )

    def in_package(self, path: str) -> bool:
        """Return ``True`` if ``path`` lies inside the checked package."""
        return self.package in Path(path).parts

    def names(self, tree: ast.AST) -> Iterator[tuple[int, str, str]]:
        """Yield ``(line, kind, name)`` for every name the tree defines or assigns."""
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                yield node.lineno, kind, node.name
            elif isinstance(node, ast.arg):
                yield node.lineno, "argument", node.arg
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                yield node.lineno, "variable", node.id
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                yield node.lineno, "attribute", node.attr
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    yield node.lineno, "import", bound
            elif isinstance(node, ast.ExceptHandler) and node.name:
                yield node.lineno, "exception", node.name

    def module_functions(
        self, tree: ast.Module
    ) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
        """Yield functions defined at module level, including inside top-level if/try."""
        pending: list[ast.stmt] = list(tree.body)
        while pending:
            node = pending.pop(0)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield node
            elif isinstance(node, ast.If):
                pending.extend([*node.body, *node.orelse])
            elif isinstance(node, ast.Try):
                pending.extend([*node.body, *node.orelse, *node.finalbody])
                for handler in node.handlers:
                    pending.extend(handler.body)

    def check_source(self, source: str, path: str = "<string>") -> list[Violation]:
        """Return every violation in ``source``.

        Args:
            source: Python source text.
            path: file name used in messages and to decide package membership.
        """
        tree = ast.parse(source, filename=path)
        violations = [
            Violation(path, line, f"leading-underscore {kind} name {name!r}")
            for line, kind, name in self.names(tree)
            if self.is_private(name)
        ]
        if self.in_package(path):
            violations.extend(
                Violation(path, node.lineno, f"module-level function {node.name!r}")
                for node in self.module_functions(tree)
                if node.name not in self.allowed_functions
                and not any(self.is_triton_jit(item) for item in node.decorator_list)
            )
            violations.extend(
                Violation(path, node.lineno, "try statement")
                for node in ast.walk(tree)
                if isinstance(node, (ast.Try, ast.TryStar))
            )
        return sorted(violations, key=lambda violation: violation.line)

    def check_paths(self, paths: Sequence[Path]) -> list[Violation]:
        """Return violations in every ``*.py`` file under ``paths``."""
        files = sorted(
            {file for path in paths for file in ([path] if path.is_file() else path.rglob("*.py"))}
        )
        return [
            violation
            for file in files
            for violation in self.check_source(file.read_text(encoding="utf-8"), str(file))
        ]

    def main(self, argv: Sequence[str]) -> int:
        """Print violations for ``argv`` paths (default ``kvfold``); return exit status."""
        violations = self.check_paths([Path(arg) for arg in argv] or [Path(self.package)])
        for violation in violations:
            print(violation)
        print(f"conventions: {len(violations)} violation(s)" if violations else "conventions: ok")
        return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(ConventionChecker().main(sys.argv[1:]))
