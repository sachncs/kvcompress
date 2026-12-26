"""Charts for benchmark results (requires the optional ``bench`` extra)."""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kvfold.bench.memory import MemoryResult
    from kvfold.bench.reconstruction import ReconstructionResult

log = logging.getLogger(__name__)


class Plotter:
    """Saves benchmark results as PNG bar charts.

    Each chart method returns ``False`` without raising when matplotlib is not
    installed, so benchmarks that only need JSON still complete.

    Args:
        dpi: resolution of saved figures.
    """

    def __init__(self, dpi: int = 120) -> None:
        """Initialise the plotter."""
        self.dpi = dpi

    @staticmethod
    def available() -> bool:
        """Return ``True`` if matplotlib is importable."""
        return importlib.util.find_spec("matplotlib") is not None

    def pyplot(self) -> Any:
        """Return ``matplotlib.pyplot`` on the non-interactive backend, or ``None``."""
        if not self.available():
            log.warning("matplotlib is not installed; skipping chart")
            return None
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt

    def save(self, figure: Any, path: str | Path) -> None:
        """Write ``figure`` to ``path`` and release it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(path, dpi=self.dpi)
        log.info("wrote chart %s", path)

    def memory(self, results: Sequence[MemoryResult], path: str | Path) -> bool:
        """Bar chart of compressed bytes per contender.

        Returns:
            ``True`` if the chart was written.
        """
        plt = self.pyplot()
        if plt is None:
            return False
        figure, axes = plt.subplots(figsize=(8, 4))
        labels = [f"{r.sample}\n{r.label}" for r in results]
        axes.bar(range(len(results)), [r.bytes_compressed for r in results])
        axes.set_xticks(range(len(results)))
        axes.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        axes.set_ylabel("Bytes (compressed)")
        axes.set_title("Memory benchmark")
        self.save(figure, path)
        plt.close(figure)
        return True

    def reconstruction(self, results: Sequence[ReconstructionResult], path: str | Path) -> bool:
        """Log-scale bar chart of key and value relative errors per contender.

        Returns:
            ``True`` if the chart was written.
        """
        plt = self.pyplot()
        if plt is None:
            return False
        figure, axes = plt.subplots(figsize=(8, 4))
        width = 0.4
        positions = list(range(len(results)))
        axes.bar(
            [x - width / 2 for x in positions], [r.rel_err_k for r in results], width, label="K"
        )
        axes.bar(
            [x + width / 2 for x in positions], [r.rel_err_v for r in results], width, label="V"
        )
        axes.set_xticks(positions)
        axes.set_xticklabels(
            [f"{r.sample}\n{r.label}" for r in results], rotation=45, ha="right", fontsize=7
        )
        axes.set_ylabel("Relative Frobenius error")
        axes.set_yscale("log")
        axes.set_title("Reconstruction fidelity")
        axes.legend()
        self.save(figure, path)
        plt.close(figure)
        return True
