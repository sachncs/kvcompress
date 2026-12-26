"""Serving-framework adapters.

Integrations that import Transformers or vLLM machinery are resolved lazily
through module ``__getattr__`` so importing this package stays cheap.
"""

from __future__ import annotations

import importlib
from typing import Any

from kvfold.adapter.base import Adapter, AdapterState, CompressionStats

LAZY_EXPORTS: dict[str, str] = {
    "HF": "kvfold.adapter.huggingface",
    "VllmBridge": "kvfold.adapter.vllm",
    "EvictPool": "kvfold.adapter.vllm_offload",
    "Offload": "kvfold.adapter.vllm_offload",
    "OffloadSupport": "kvfold.adapter.vllm_offload",
}


def __getattr__(name: str) -> Any:
    """Import an integration on first attribute access."""
    module = LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'kvfold.adapter' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


__all__ = ["Adapter", "AdapterState", "CompressionStats", *LAZY_EXPORTS]  # noqa: PLE0604
