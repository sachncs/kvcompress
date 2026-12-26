"""Reproducible randomness for kvfold's random components.

:class:`Seed` is a context manager that seeds the global torch RNG for its
body and restores the previous CPU and CUDA states on exit, so randomised
work never leaks into surrounding code. :meth:`Seed.generator` returns a
private seeded :class:`torch.Generator` for callers that should not touch
global state at all.
"""

from __future__ import annotations

import logging

import torch

__all__ = ["Seed"]

log = logging.getLogger(__name__)


class Seed:
    """Seed source and RNG-state guard.

    Example::

        with Seed(0):
            a = torch.randn(4)  # deterministic given seed 0
        b = torch.randn(4)  # original RNG state, unaffected

    Attributes:
        value: The seed.
        saved_cpu: CPU RNG state captured on entry, or ``None`` outside
            the context.
        saved_cuda: CUDA RNG states captured on entry, keyed by device.
    """

    def __init__(self, value: int = 0) -> None:
        """Initialise the seed.

        Args:
            value: Seed applied on entry and by :meth:`generator`.
        """
        self.value = int(value)
        self.saved_cpu: torch.Tensor | None = None
        self.saved_cuda: dict[torch.device, torch.Tensor] = {}

    def generator(self, device: torch.device | str = "cpu") -> torch.Generator:
        """Return a fresh generator seeded with :attr:`value`.

        Args:
            device: Requested device. A CUDA generator is returned when the
                device is CUDA and CUDA is available; otherwise a CPU
                generator is returned and the caller handles transfer.

        Returns:
            A new seeded generator independent of the global RNG.
        """
        target = torch.device(device)
        if target.type != "cuda":
            target = torch.device("cpu")
        elif not torch.cuda.is_available():
            log.warning("CUDA unavailable; seeding a CPU generator instead of %s", target)
            target = torch.device("cpu")
        generator = torch.Generator(device=target)
        generator.manual_seed(self.value)
        return generator

    def __enter__(self) -> Seed:
        """Capture RNG states and seed the global RNG."""
        self.saved_cpu = torch.get_rng_state()
        self.saved_cuda = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                device = torch.device(f"cuda:{i}")
                self.saved_cuda[device] = torch.cuda.get_rng_state(device)
        torch.manual_seed(self.value)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Restore the RNG states captured on entry."""
        if self.saved_cpu is not None:
            torch.set_rng_state(self.saved_cpu)
        for device, state in self.saved_cuda.items():
            torch.cuda.set_rng_state(state, device)
        self.saved_cpu = None
        self.saved_cuda = {}

    def __repr__(self) -> str:
        """Return ``Seed(value=...)``."""
        return f"Seed(value={self.value})"
