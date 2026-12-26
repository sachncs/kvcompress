"""Shared fixtures for the compression-core tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kvfold.core import Payload


class Measure:
    """Error and size metrics shared by the core tests."""

    @staticmethod
    def relative_error(restored: torch.Tensor, reference: torch.Tensor) -> float:
        """Relative Frobenius error of ``restored`` against ``reference`` in float32."""
        difference = restored.float() - reference.float()
        return float(torch.linalg.norm(difference) / torch.linalg.norm(reference.float()))

    @staticmethod
    def joint_ratio(*payloads: Payload) -> float:
        """``Σ bytes_original / Σ bytes_compressed`` over ``payloads``."""
        original = sum(payload.bytes_original for payload in payloads)
        return original / sum(payload.bytes_compressed for payload in payloads)


@pytest.fixture
def relative_error() -> Callable[[torch.Tensor, torch.Tensor], float]:
    """Relative Frobenius error ``‖restored - reference‖ / ‖reference‖``."""
    return Measure.relative_error


@pytest.fixture
def joint_ratio() -> Callable[..., float]:
    """Joint compression ratio of a set of payloads."""
    return Measure.joint_ratio
