"""Validate relative Markdown links in repository documentation."""

from __future__ import annotations

import re
import sys
from pathlib import Path


class DocLinkChecker:
    """Finds relative Markdown links whose targets do not exist.

    Args:
        root: repository root to scan for ``*.md`` files.
    """

    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    skip_prefixes = ("http://", "https://", "mailto:", "tel:", "#", "<")
    skip_dirs = frozenset({".venv", "node_modules", "dist"})

    def __init__(self, root: Path) -> None:
        """Initialise the checker for ``root``."""
        self.root = root

    def broken(self) -> list[str]:
        """Return ``file -> target`` for every unresolved relative link."""
        failures = []
        for path in sorted(self.root.rglob("*.md")):
            if self.skip_dirs.intersection(path.parts):
                continue
            for raw in self.link_pattern.findall(path.read_text(encoding="utf-8")):
                target = raw.strip().strip("<>").split("#", 1)[0]
                if (
                    target
                    and not target.startswith(self.skip_prefixes)
                    and not (path.parent / target).resolve().exists()
                ):
                    failures.append(f"{path.relative_to(self.root)} -> {raw}")
        return failures

    def run(self) -> int:
        """Print the result and return a process exit status."""
        failures = self.broken()
        if failures:
            print("Broken documentation links:")
            print("\n".join(f"- {failure}" for failure in failures))
            return 1
        print("Documentation links: ok")
        return 0


if __name__ == "__main__":
    sys.exit(DocLinkChecker(Path(__file__).resolve().parent.parent).run())
