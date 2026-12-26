"""Serving-framework adapters.

Integrations that import Transformers or vLLM machinery are resolved lazily
through module ``__getattr__`` so importing this package stays cheap.
"""

from __future__ import annotations

from typing import Any

from kvfold.adapter.base import Adapter, AdapterState, CompressionStats
from kvfold.lazy import LazyExports

EXPORTS = LazyExports(
    "kvfold.adapter",
    {
        "HF": ("kvfold.adapter.huggingface", "HF"),
        "VllmBridge": ("kvfold.adapter.vllm", "VllmBridge"),
        "EvictPool": ("kvfold.adapter.vllm_offload", "EvictPool"),
        "Offload": ("kvfold.adapter.vllm_offload", "Offload"),
        "OffloadSupport": ("kvfold.adapter.vllm_offload", "OffloadSupport"),
    },
)


def __getattr__(name: str) -> Any:
    """Resolve a lazy export (PEP 562); see :class:`LazyExports`.

    Raises:
        AttributeError: if ``kvfold.adapter`` does not export ``name``.
    """
    return EXPORTS.resolve(name, globals())


__all__ = ["Adapter", "AdapterState", "CompressionStats", *EXPORTS]  # noqa: PLE0604
