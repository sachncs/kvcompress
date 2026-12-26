"""kvfold: plug-and-play KV cache compression for decoder-only LLMs.

Implements JoLT (partial Tucker factors, a rotated quantised residual and a
rate-distortion allocator), its randomised variant Flash, and quantisation,
cast and low-rank baselines.

The compression core is imported eagerly (it only needs PyTorch) so every
built-in compressor is registered on import. Integrations that pull in
Transformers or vLLM are exposed lazily through :func:`__getattr__`.

The library never configures logging handlers; it attaches a
:class:`logging.NullHandler` to the ``kvfold`` logger and leaves output
configuration to applications (the CLI exposes ``--log-level``).
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from kvfold.core import (
    FORMAT_VERSION,
    Bf16,
    Bisect,
    Compressor,
    Family,
    Flash,
    Float8,
    Fp16,
    Greedy,
    Int2,
    Int4,
    Int8,
    Jolt,
    Low,
    Pass,
    Payload,
    Stats,
)

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.3.0"

LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Compression": ("kvfold.api", "Compression"),
    "CompressionStats": ("kvfold.adapter.base", "CompressionStats"),
    "TargetMemory": ("kvfold.api", "TargetMemory"),
    "HF": ("kvfold.adapter.huggingface", "HF"),
    "Cache": ("kvfold.store.compress", "Cache"),
    "Pool": ("kvfold.store.manager", "Pool"),
    "Meta": ("kvfold.store.metadata", "Meta"),
    "LayerMeta": ("kvfold.store.metadata", "LayerMeta"),
}


def __getattr__(name: str) -> Any:
    """Import optional integrations on first attribute access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'kvfold' has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = [  # noqa: PLE0604
    "FORMAT_VERSION",
    "Bf16",
    "Bisect",
    "Compressor",
    "Family",
    "Flash",
    "Float8",
    "Fp16",
    "Greedy",
    "Int2",
    "Int4",
    "Int8",
    "Jolt",
    "Low",
    "Pass",
    "Payload",
    "Stats",
    "__version__",
    *LAZY_EXPORTS,
]
