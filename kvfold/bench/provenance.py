"""Reproducibility metadata recorded alongside every benchmark artefact."""

from __future__ import annotations

import dataclasses
import datetime
import logging
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Provenance:
    """Where, when and with what a benchmark result was produced.

    Attributes:
        seed: RNG seed the benchmark used.
        torch: installed PyTorch version.
        device: device the measurements ran on (``cpu``, ``cuda`` or ``mps``).
        python: Python interpreter version.
        platform: operating-system platform string.
        cuda: CUDA toolkit version PyTorch was built against, if any.
        threads: PyTorch intra-op thread count.
        git_commit: commit hash of the source checkout, if available.
        created: UTC timestamp in ISO-8601 format.
        extra: free-form benchmark-specific annotations.
    """

    seed: int
    torch: str
    device: str
    python: str
    platform: str
    cuda: str | None
    threads: int
    git_commit: str | None
    created: str
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def capture(cls, seed: int, *, device: str | None = None, **extra: Any) -> Provenance:
        """Snapshot the current runtime environment.

        Args:
            seed: RNG seed the benchmark uses.
            device: device override; defaults to CUDA when available, else CPU.
            **extra: additional annotations stored under ``extra``.

        Returns:
            A frozen provenance record.
        """
        return cls(
            seed=seed,
            torch=torch.__version__,
            device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
            python=sys.version.split()[0],
            platform=platform.platform(),
            cuda=torch.version.cuda,
            threads=torch.get_num_threads(),
            git_commit=cls.git_head(),
            created=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            extra=dict(extra),
        )

    @staticmethod
    def git_head() -> str | None:
        """Return the commit hash of the checkout containing kvfold, if any."""
        git = shutil.which("git")
        if git is None:
            log.debug("git is not installed; provenance omits the commit")
            return None
        completed = subprocess.run(
            [git, "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            log.debug("kvfold is not in a git checkout: %s", completed.stderr.strip())
            return None
        return completed.stdout.strip() or None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping."""
        return dataclasses.asdict(self)
