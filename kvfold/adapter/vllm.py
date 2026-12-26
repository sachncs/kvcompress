"""vLLM integration, Shape A: export and import compressed KV caches.

:class:`VllmBridge` compresses a model's live KV cache to disk and loads it
back, so a user can run a vLLM offline batch, save the compressed cache with
:meth:`VllmBridge.export_kv` and reload it in another process or deployment
with :meth:`VllmBridge.import_kv`.

On disk a cache is a safetensors file holding one tensor per
``{layer}/{kind}/{name}`` cell, plus a JSON sidecar at ``path + ".meta.json"``
carrying :data:`kvfold.core.FORMAT_VERSION`, the cache metadata and the
per-cell payload metadata. Both files are written atomically.

This workflow is user-driven; for scheduler integration see
:mod:`kvfold.adapter.vllm_offload`. Only ``safetensors`` is required, not
vLLM itself.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import torch

from kvfold.core import FORMAT_VERSION, Compressor, Payload
from kvfold.errors import SerializationError
from kvfold.store.compress import Cache
from kvfold.store.metadata import Meta

__all__ = ["VllmBridge"]

log = logging.getLogger(__name__)


class VllmBridge:
    """Export and import compressed KV caches of HF/vLLM-style models."""

    SIDECAR_SUFFIX: ClassVar[str] = ".meta.json"
    """Suffix appended to the safetensors path to name the metadata sidecar."""

    CACHE_ATTRIBUTES: ClassVar[tuple[str, ...]] = ("past_key_values", "kv_cache", "cache")
    """Model attributes probed, in order, for the live KV cache."""

    KINDS: ClassVar[tuple[str, ...]] = ("key", "value")
    """Payload kinds stored per layer."""

    @staticmethod
    def available() -> bool:
        """Return ``True`` if vLLM is importable on this system."""
        return importlib.util.find_spec("vllm") is not None

    @classmethod
    def resolve_cache(cls, model: Any) -> Any:
        """Locate the live ``DynamicCache``-like cache on ``model``.

        Args:
            model: HF or vLLM-style model object.

        Returns:
            The first non-``None`` attribute in :attr:`CACHE_ATTRIBUTES`.

        Raises:
            RuntimeError: if no cache can be located.
        """
        for name in cls.CACHE_ATTRIBUTES:
            cache = getattr(model, name, None)
            if cache is not None:
                return cache
        raise RuntimeError(
            "could not locate a KV cache on the model; expected "
            "model.past_key_values, model.kv_cache, or model.cache"
        )

    @classmethod
    def sidecar_path(cls, path: str | os.PathLike[str]) -> Path:
        """Return the metadata sidecar path for a safetensors ``path``."""
        return Path(f"{os.fspath(path)}{cls.SIDECAR_SUFFIX}")

    @classmethod
    def export_kv(
        cls,
        model: Any,
        path: str | os.PathLike[str],
        *,
        method: str = "flash",
        compressor: Compressor | None = None,
        **options: Any,
    ) -> Meta:
        """Compress the model's live KV cache and write it to ``path``.

        Args:
            model: object whose cache exposes ``layers[i].keys``/``.values``.
            path: destination safetensors path.
            method: compressor name, used when ``compressor`` is ``None``.
            compressor: pre-built compressor; overrides ``method``/``options``.
            **options: compressor options forwarded to
                :meth:`Compressor.create`.

        Returns:
            The metadata of the saved cache.

        Raises:
            RuntimeError: if no KV cache is found on the model.
            ValueError: if ``options`` are given together with ``compressor``.
            ImportError: if safetensors is not installed.
        """
        from safetensors.torch import save_file

        source = cls.resolve_cache(model)
        if compressor is None:
            compressor = Compressor.create(method, **options)
        elif options:
            raise ValueError("pass compressor options or a compressor, not both")

        cache = Cache(compressor=compressor)
        for layer_idx, layer in enumerate(source.layers):
            cache.store(layer_idx, layer.keys, layer.values)
            log.debug("export_kv: compressed layer %d", layer_idx)

        tensors: dict[str, torch.Tensor] = {}
        cells: dict[str, dict[str, Any]] = {}
        stored = list(cache.layers())
        for layer_idx in stored:
            for kind in cls.KINDS:
                payload = cache.payload(layer_idx, kind)
                for name, tensor in payload.data.items():
                    tensors[f"{layer_idx}/{kind}/{name}"] = tensor.contiguous()
                cells[f"{layer_idx}/{kind}"] = {
                    "method": payload.method,
                    "shape": list(payload.shape),
                    "dtype": str(payload.dtype),
                    "metadata": {
                        key: value.tolist() if hasattr(value, "tolist") else value
                        for key, value in payload.metadata.items()
                    },
                }

        meta = cache.metadata()
        sidecar = {"format_version": FORMAT_VERSION, "cache": meta.to_dict(), "cells": cells}
        target = Path(path)
        cls.write_atomic(
            {
                target: lambda tmp: save_file(tensors, str(tmp)),
                cls.sidecar_path(target): lambda tmp: tmp.write_text(
                    json.dumps(sidecar, indent=2, default=str), "utf-8"
                ),
            }
        )
        log.info(
            "export_kv: wrote %d layers (%d bytes) to %s",
            len(stored),
            sum(tensor.numel() * tensor.element_size() for tensor in tensors.values()),
            target,
        )
        return meta

    @staticmethod
    def discard(staged: dict[Path, Path]) -> None:
        """Remove the temporary files of a :meth:`write_atomic` that failed."""
        log.error("kvfold: writing %s failed; removing temporary files", list(staged))
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)

    @staticmethod
    def write_atomic(writers: dict[Path, Callable[[Path], object]]) -> None:
        """Write a set of files so that none is replaced unless all succeed.

        Each file is first written to a temporary sibling, then every
        temporary is moved over its target with ``os.replace``.

        Args:
            writers: mapping of final path to a callable that writes the
                complete file at the temporary path it receives.

        Raises:
            Exception: whatever a writer raises; every temporary file is
                removed and no target is touched.
        """
        staged: dict[Path, Path] = {}
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(VllmBridge.discard, staged)
            for target, write in writers.items():
                descriptor, raw = tempfile.mkstemp(
                    dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
                )
                os.close(descriptor)
                staged[target] = Path(raw)
                write(staged[target])
            cleanup.pop_all()
        for target, temporary in staged.items():
            os.replace(temporary, target)

    @classmethod
    def import_kv(cls, model: Any, path: str | os.PathLike[str], *, strict: bool = True) -> Meta:
        """Load a compressed cache from ``path`` into the model's cache.

        The sidecar is validated and every cell decoded before the model's
        cache is touched, so a malformed file never leaves it half-written.

        Args:
            model: HF or vLLM-style model with a writable cache.
            path: source safetensors path written by :meth:`export_kv`.
            strict: reject malformed cells instead of skipping them. Disable
                only for best-effort recovery.

        Returns:
            The metadata of the loaded cache.

        Raises:
            SerializationError: if the files are malformed or were written by
                an incompatible kvfold version.
            RuntimeError: if no KV cache is found on the model.
            ImportError: if safetensors is not installed.
        """
        from safetensors.torch import load_file

        destination = cls.resolve_cache(model)
        sidecar_path = cls.sidecar_path(path)
        sidecar = json.loads(sidecar_path.read_text("utf-8"))
        version = sidecar.get("format_version")
        if version != FORMAT_VERSION:
            raise SerializationError(
                f"unsupported serialized cache format version {version!r} "
                f"(expected {FORMAT_VERSION})",
                hint="re-export the cache with the current kvfold version",
            )
        cells = sidecar.get("cells")
        if not isinstance(cells, dict) or not isinstance(sidecar.get("cache"), dict):
            raise SerializationError(
                f"invalid cache metadata in {str(sidecar_path)!r}",
                hint="re-export the cache with the current kvfold version",
            )

        grouped = cls.group_cells(load_file(os.fspath(path)), strict=strict)
        restored: dict[int, dict[str, torch.Tensor]] = {}
        for (layer_idx, kind), data in grouped.items():
            cell = cells.get(f"{layer_idx}/{kind}")
            if cell is None:
                cls.reject(strict, f"missing cell metadata for {layer_idx}/{kind}")
                continue
            payload = Payload(
                method=str(cell["method"]),
                shape=tuple(int(size) for size in cell["shape"]),
                dtype=getattr(torch, str(cell["dtype"]).removeprefix("torch.")),
                metadata=dict(cell.get("metadata", {})),
                data=data,
            )
            restored.setdefault(layer_idx, {})[kind] = Compressor.decode(payload)

        layers = getattr(destination, "layers", None)
        loaded = 0
        for layer_idx, states in sorted(restored.items()):
            if set(states) != set(cls.KINDS):
                cls.reject(strict, f"layer {layer_idx} is missing a key or value payload")
                continue
            if layers is not None and layer_idx < len(layers):
                layers[layer_idx].keys = states["key"]
                layers[layer_idx].values = states["value"]
            else:
                destination.update(states["key"], states["value"], layer_idx)
            loaded += 1
        log.info("import_kv: loaded %d layers from %s", loaded, os.fspath(path))
        return Meta.from_dict(sidecar["cache"])

    @classmethod
    def group_cells(
        cls, tensors: dict[str, torch.Tensor], *, strict: bool
    ) -> dict[tuple[int, str], dict[str, torch.Tensor]]:
        """Group ``{layer}/{kind}/{name}`` tensors by ``(layer, kind)``.

        Raises:
            SerializationError: on a malformed key when ``strict``.
        """
        grouped: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        for key, tensor in tensors.items():
            parts = key.split("/", 2)
            if len(parts) != 3:
                cls.reject(strict, f"malformed serialized tensor key {key!r}")
                continue
            layer, kind, name = parts
            if kind not in cls.KINDS:
                cls.reject(strict, f"unknown serialized tensor kind {kind!r} in {key!r}")
                continue
            if not layer.isdigit():
                cls.reject(strict, f"non-integer serialized layer {layer!r} in {key!r}")
                continue
            grouped.setdefault((int(layer), kind), {})[name] = tensor
        return grouped

    @staticmethod
    def reject(strict: bool, message: str) -> None:
        """Raise for a malformed cell when ``strict``, otherwise log and skip.

        Raises:
            SerializationError: when ``strict``.
        """
        if strict:
            raise SerializationError(message, hint="use a cache produced by VllmBridge.export_kv")
        log.warning("import_kv: skipping malformed data: %s", message)
