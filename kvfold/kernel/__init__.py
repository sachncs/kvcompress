"""Accelerated kernels.

PyTorch is always the reference path; :mod:`kvfold.kernel.triton` adds an
optional fused Tucker reconstruction used by
``PartialTucker.reconstruct(..., backend="triton")``.
"""

__all__: list[str] = []
