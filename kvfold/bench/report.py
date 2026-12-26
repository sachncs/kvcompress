"""Plain-text tables for benchmark results."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Column:
    """One table column.

    Attributes:
        field: result attribute shown in the column.
        header: column title.
        width: column width in characters.
        spec: format spec applied to the value (e.g. ``".4f"``).
        align: ``"<"`` (left) or ``">"`` (right).
    """

    field: str
    header: str
    width: int
    spec: str = ""
    align: str = ">"

    def heading(self) -> str:
        """Return the padded column title."""
        return f"{self.header:{self.align}{self.width}}"

    def cell(self, value: Any) -> str:
        """Return ``value`` formatted and padded; ``None`` renders as ``-``."""
        if value is None:
            return f"{'-':{self.align}{self.width}}"
        return f"{value:{self.align}{self.width}{self.spec}}"


class Reporter:
    """Writes benchmark tables to a text stream.

    This is the one place benchmark output is written for humans; library
    code otherwise reports through :mod:`logging`.

    Args:
        stream: destination stream; ``None`` resolves ``sys.stdout`` at write
            time so captured or redirected output is honoured.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        """Initialise the reporter with an optional stream."""
        self.stream = stream

    def write(self, text: str) -> None:
        """Write one line of text."""
        target = self.stream if self.stream is not None else sys.stdout
        target.write(text + "\n")

    def table(
        self, title: str, columns: Sequence[Column], rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Write a titled table with one line per row.

        Args:
            title: heading printed above the table.
            columns: columns to render, in order.
            rows: mappings from column field to value.
        """
        log.debug("rendering table %r: %d columns, %d rows", title, len(columns), len(rows))
        header = " ".join(column.heading() for column in columns)
        self.write(f"== {title} ==")
        self.write(header)
        self.write("-" * len(header))
        for row in rows:
            self.write(" ".join(column.cell(row.get(column.field)) for column in columns))
