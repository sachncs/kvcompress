"""Parity of ``PartialTucker.reconstruct(backend="triton")`` with the einsum path.

The parity test needs CUDA and Triton and is skipped otherwise; without them
the Triton backend must refuse loudly rather than fall back silently.
"""

from __future__ import annotations

import pytest
import torch

from kvfold.core.tucker import PartialTucker, Tucker
from kvfold.errors import KernelNotAvailableError
from kvfold.kernel.triton.tucker import TritonTucker

AVAILABLE = TritonTucker.available()


@pytest.fixture
def factors() -> Tucker:
    """Random Tucker factors for an ``(8, 128, 64)`` tensor on CUDA when available."""
    device = torch.device("cuda") if AVAILABLE else torch.device("cpu")
    generator = torch.Generator().manual_seed(0)
    return Tucker(
        core=torch.randn(8, 16, 16, generator=generator).to(device),
        u_token=torch.randn(128, 16, generator=generator).to(device),
        u_feature=torch.randn(64, 16, generator=generator).to(device),
    )


@pytest.mark.skipif(AVAILABLE, reason="checks behaviour without Triton + CUDA")
def test_triton_backend_without_kernel_raises(factors: Tucker) -> None:
    with pytest.raises(KernelNotAvailableError):
        PartialTucker.reconstruct(factors, (8, 128, 64), backend="triton")


@pytest.mark.gpu
@pytest.mark.skipif(not AVAILABLE, reason="CUDA + Triton required")
def test_triton_kernel_matches_torch(factors: Tucker) -> None:
    reference = PartialTucker.reconstruct(factors, (8, 128, 64), backend="torch")
    fused = PartialTucker.reconstruct(factors, (8, 128, 64), backend="triton")
    assert fused.shape == (8, 128, 64)
    # float32 accumulation in a different order: 1e-5 relative is generous.
    error = float(torch.linalg.norm(fused - reference) / torch.linalg.norm(reference))
    assert error < 1e-5
