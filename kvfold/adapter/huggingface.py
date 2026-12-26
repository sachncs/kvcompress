"""Hugging Face adapter: model-scoped interception of the KV cache.

The adapter wraps the model's Transformers cache-preparation hook so only that
model's cache creation is scoped to the compressor. End users reach it through
:meth:`kvfold.api.Compression.enable`.

The installed ``DynamicCache`` subclass owns only metadata and compressed
payloads. It never calls the parent's ``update`` implementation, which would
retain complete K/V tensors in ``DynamicLayer.keys`` and ``DynamicLayer.values``.
Updated tensors are reconstructed and concatenated only for the current
attention operation, then the persistent cache is compressed immediately.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from typing import Any, ClassVar

import torch

from kvfold.adapter.base import Adapter, AdapterState, CompressionStats
from kvfold.core import Compressor
from kvfold.errors import KVCompressError, TransformersCompatibilityError
from kvfold.lazy import OptionalModule
from kvfold.store.manager import Pool

__all__ = ["HF"]

log = logging.getLogger(__name__)


class HF(Adapter):
    """Adapter that wires a :class:`~kvfold.core.Compressor` into an HF model.

    The adapter owns a :class:`~kvfold.store.manager.Pool` holding the
    compressed payloads (created by :meth:`enable`) and remembers every
    side effect of :meth:`enable` so :meth:`disable` restores the model
    exactly.

    Attributes:
        model: the patched Transformers model.
        compressor: compressor applied to every cache update.
        cache_implementation: generation-config cache implementation to set.
        device: device the pool keeps tensors on.
        stats: optional session counters updated on every compress/restore.
        manager: payload pool, present while enabled.
        enabled: whether the patch is installed.
    """

    PREPARE_CACHE_HOOK: ClassVar[str] = "_prepare_cache_for_generation"
    """Name of the Transformers model hook that builds the generation cache."""

    CACHE_IMPLEMENTATIONS: ClassVar[tuple[str, ...]] = ("dynamic", "dynamic_full")
    """Generation-config cache implementations served by the compressed cache."""

    LIFECYCLE_LOCK: ClassVar[threading.RLock] = threading.RLock()
    """Process-wide lock serialising enable/disable and cache construction."""

    INSTALLED: ClassVar[weakref.WeakKeyDictionary[object, HF]] = weakref.WeakKeyDictionary()
    """Active adapters keyed weakly by model so GC can reclaim both."""

    def __init__(
        self,
        *,
        model: Any,
        compressor: Compressor,
        cache_implementation: str = "dynamic",
        device: torch.device | str | None = None,
        stats: CompressionStats | None = None,
    ) -> None:
        """Initialise the adapter without touching the model.

        Args:
            model: Transformers ``PreTrainedModel`` (or a compatible object).
            compressor: compressor applied to every cache update.
            cache_implementation: ``"dynamic"`` or ``"dynamic_full"``.
            device: device for stored tensors; inferred from the model's first
                parameter, falling back to CPU, when ``None``.
            stats: optional counters updated on every compress/restore.

        Raises:
            ValueError: if ``cache_implementation`` is not supported.
        """
        if cache_implementation not in self.CACHE_IMPLEMENTATIONS:
            raise ValueError(
                "cache_implementation must be 'dynamic' or 'dynamic_full'; "
                f"got {cache_implementation!r}"
            )
        self.model = model
        self.compressor = compressor
        self.cache_implementation = cache_implementation
        self.device = self.infer_device(model, device)
        self.stats = stats
        self.manager: Pool | None = None
        self.enabled = False
        self.original_cache_implementation: str | None = None
        self.cache_implementation_existed = False
        self.original_prepare_cache: Any = None
        self.prepare_cache_wrapper: Any = None
        self.cache_class: type | None = None

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @classmethod
    def is_active(cls, model: object) -> bool:
        """Return ``True`` if an :class:`HF` adapter is enabled on ``model``."""
        return model in cls.INSTALLED

    @staticmethod
    def infer_device(model: Any, device: torch.device | str | None) -> torch.device:
        """Resolve the storage device: explicit, then model parameter, then CPU."""
        if device is not None:
            return torch.device(device)
        parameters = getattr(model, "parameters", None)
        if callable(parameters):
            first = next(iter(parameters()), None)
            if first is not None:
                return torch.device(first.device)
        return torch.device("cpu")

    @staticmethod
    def resolve_dynamic_cache() -> type:
        """Resolve and validate the Transformers cache contract before mutation.

        Returns:
            The Transformers ``DynamicCache`` class.

        Raises:
            TransformersCompatibilityError: if the installed Transformers does
                not expose a usable ``DynamicCache``.
        """
        cache_utils = OptionalModule("transformers.cache_utils").load()
        if cache_utils is None:
            raise TransformersCompatibilityError(
                "Transformers cache utilities are unavailable",
                hint="install a supported transformers>=4.45,<5 release",
            )
        dynamic_cache = getattr(cache_utils, "DynamicCache", None)
        if not isinstance(dynamic_cache, type):
            raise TransformersCompatibilityError(
                "Transformers does not expose a DynamicCache class",
                hint="install a supported transformers>=4.45,<5 release",
            )
        missing = [
            name
            for name in ("update", "__getitem__")
            if not callable(getattr(dynamic_cache, name, None))
        ]
        if missing:
            raise TransformersCompatibilityError(
                f"Transformers DynamicCache is missing required methods: {', '.join(missing)}",
                hint="upgrade or pin transformers to a supported release",
            )
        return dynamic_cache

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def state(self) -> AdapterState:
        """Return an immutable lifecycle snapshot."""
        return AdapterState(name="huggingface", enabled=self.enabled)

    def enable(self) -> None:
        """Install the cache hook and create the payload pool.

        Every side effect is recorded so a failure halfway through is rolled
        back before the error propagates.

        Raises:
            RuntimeError: if this adapter, or another one, is already enabled
                on the model.
            TransformersCompatibilityError: if Transformers or the model lacks
                the required cache API.
        """
        with self.LIFECYCLE_LOCK:
            self.enable_locked()

    def enable_locked(self) -> None:
        """Perform :meth:`enable` while holding :attr:`LIFECYCLE_LOCK`."""
        if self.enabled:
            raise RuntimeError("kvfold: adapter is already enabled; disable it first.")
        if self.is_active(self.model):
            raise RuntimeError(
                "kvfold: another adapter is already installed on this model; disable it first."
            )
        with contextlib.ExitStack() as undo:
            undo.callback(self.abandon)
            self.install()
            undo.pop_all()
        log.info(
            "kvfold: enabled %s compression on %s",
            self.compressor.method,
            type(self.model).__name__,
        )

    def abandon(self) -> None:
        """Roll back a partial :meth:`install` that raised."""
        log.error("kvfold: enable failed on %s; rolling back", type(self.model).__name__)
        self.rollback()

    def install(self) -> None:
        """Apply every enable side effect; the caller rolls back on failure."""
        dynamic_cache_cls = self.resolve_dynamic_cache()
        self.manager = Pool(compressor=self.compressor, device=self.device)
        config = getattr(self.model, "generation_config", None)
        if config is not None:
            self.cache_implementation_existed = hasattr(config, "cache_implementation")
            self.original_cache_implementation = getattr(config, "cache_implementation", None)
            config.cache_implementation = self.cache_implementation
        self.cache_class = self.build_cache_class(dynamic_cache_cls)
        self.install_cache_hook(self.cache_class)
        self.enabled = True
        self.INSTALLED[self.model] = self

    def rollback(self) -> None:
        """Undo whatever side effects :meth:`install` completed before failing."""
        self.uninstall_cache_hook()
        self.restore_cache_implementation()
        self.manager = None

    def disable(self) -> None:
        """Restore the original cache hook and generation configuration.

        The operation is idempotent and serialised with other lifecycle
        transitions.
        """
        with self.LIFECYCLE_LOCK:
            self.disable_locked()

    def disable_locked(self) -> None:
        """Perform :meth:`disable` while holding :attr:`LIFECYCLE_LOCK`."""
        if not self.enabled:
            return
        self.restore_cache_implementation()
        self.uninstall_cache_hook()
        self.enabled = False
        self.INSTALLED.pop(self.model, None)
        log.info("kvfold: disabled compression on %s", type(self.model).__name__)

    def restore_cache_implementation(self) -> None:
        """Put ``generation_config.cache_implementation`` back as it was."""
        config = getattr(self.model, "generation_config", None)
        if config is None:
            return
        if self.cache_implementation_existed:
            config.cache_implementation = self.original_cache_implementation
        elif hasattr(config, "cache_implementation"):
            delattr(config, "cache_implementation")

    # ------------------------------------------------------------------
    # Cache hook
    # ------------------------------------------------------------------

    def new_cache(self) -> Any:
        """Instantiate a fresh compressed cache (clearing the adapter's pool).

        Raises:
            KVCompressError: if compression is not enabled.
        """
        if not self.enabled or self.cache_class is None:
            raise KVCompressError("compression is not enabled", hint="call enable() first")
        return self.cache_class(config=getattr(self.model, "config", None))

    def install_cache_hook(self, cache_cls: type) -> None:
        """Wrap the model's cache-preparation hook so it builds ``cache_cls``.

        The Transformers generation module's ``DynamicCache`` symbol is
        swapped only for the duration of this model's cache construction.

        Raises:
            TransformersCompatibilityError: if the model has no cache hook.
        """
        original = getattr(self.model, self.PREPARE_CACHE_HOOK, None)
        if not callable(original):
            raise TransformersCompatibilityError(
                f"model does not expose {self.PREPARE_CACHE_HOOK}",
                hint="use a supported transformers>=4.45,<5 model implementation",
            )
        import transformers.generation.utils as generation_utils

        lock = self.LIFECYCLE_LOCK

        def prepare_cache(*args: Any, **kwargs: Any) -> Any:
            with lock, contextlib.ExitStack() as restore:
                previous = getattr(generation_utils, "DynamicCache", None)
                generation_utils.__dict__["DynamicCache"] = cache_cls

                def put_back() -> None:
                    if getattr(generation_utils, "DynamicCache", None) is cache_cls:
                        generation_utils.__dict__["DynamicCache"] = previous

                restore.callback(put_back)
                return original(*args, **kwargs)

        self.original_prepare_cache = original
        self.prepare_cache_wrapper = prepare_cache
        self.model.__dict__[self.PREPARE_CACHE_HOOK] = prepare_cache
        log.debug("kvfold: installed model-scoped cache hook on %s", type(self.model).__name__)

    def uninstall_cache_hook(self) -> None:
        """Restore the model's original cache-preparation hook."""
        if self.prepare_cache_wrapper is None:
            return
        if getattr(self.model, self.PREPARE_CACHE_HOOK, None) is self.prepare_cache_wrapper:
            self.model.__dict__.pop(self.PREPARE_CACHE_HOOK, None)
            if getattr(self.model, self.PREPARE_CACHE_HOOK, None) != self.original_prepare_cache:
                self.model.__dict__[self.PREPARE_CACHE_HOOK] = self.original_prepare_cache
        self.prepare_cache_wrapper = None
        self.original_prepare_cache = None

    # ------------------------------------------------------------------
    # Compressed DynamicCache
    # ------------------------------------------------------------------

    def build_cache_class(self, dynamic_cache_cls: type) -> type:
        """Return a ``DynamicCache`` subclass backed by this adapter's pool.

        Args:
            dynamic_cache_cls: the Transformers ``DynamicCache`` class.

        Returns:
            A subclass that stores only compressed payloads and reconstructs
            K/V on demand.
        """
        adapter = self

        class CompressedCache(dynamic_cache_cls):  # type: ignore[valid-type,misc]
            """DynamicCache-compatible cache with compressed backing storage."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                # One pool backs one live cache: a new cache (each generate()
                # call builds one) must not inherit the previous one's layers.
                if adapter.manager is not None:
                    adapter.manager.clear()
                self.kvfold_lengths: dict[int, int] = {}
                self.kvfold_cumulative_lengths: dict[int, int] = {}
                self.kvfold_shapes: dict[int, tuple[int, ...]] = {}
                # Keep layer objects as framework metadata, but never let them
                # own the persistent K/V tensors.
                for layer in self.layers:
                    layer.keys = None
                    layer.values = None
                    layer.is_initialized = False

            def ensure_layer(self, layer_idx: int) -> Any:
                """Return the framework layer object for ``layer_idx``."""
                if layer_idx < len(self.layers):
                    return self.layers[layer_idx]
                if self.layer_class_to_replicate is None:
                    raise IndexError(f"cache has no layer {layer_idx}")
                while len(self.layers) <= layer_idx:
                    self.layers.append(self.layer_class_to_replicate())
                return self.layers[layer_idx]

            def stored_states(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
                """Reconstruct the stored K/V of ``layer_idx``, if any."""
                if adapter.manager is None or layer_idx not in adapter.manager:
                    return None
                states = adapter.manager.retrieve(layer_idx)
                shape = self.kvfold_shapes.get(layer_idx)
                if shape is not None and states[0].dim() != len(shape):
                    states = (states[0].reshape(shape), states[1].reshape(shape))
                if adapter.stats is not None:
                    adapter.stats.record_decompress()
                return states

            def store_states(
                self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
            ) -> None:
                """Compress and persist the K/V of ``layer_idx``."""
                if adapter.manager is None:
                    return
                adapter.manager.store(layer_idx, key_states, value_states)
                log.debug(
                    "kvfold: stored layer %d with shape %s", layer_idx, tuple(key_states.shape)
                )
                if adapter.stats is not None:
                    adapter.stats.record_compress(
                        bytes_original=adapter.manager.memory_original(),
                        bytes_compressed=adapter.manager.memory_used(),
                        bytes_resident=adapter.manager.memory_resident(),
                    )

            def update(
                self,
                key_states: torch.Tensor,
                value_states: torch.Tensor,
                layer_idx: int,
                cache_kwargs: dict[str, Any] | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                """Append K/V while keeping only compressed persistent state.

                Args:
                    key_states: keys of this layer's new tokens.
                    value_states: values of this layer's new tokens.
                    layer_idx: index of the layer being updated.
                    cache_kwargs: Transformers' optional cache kwargs.

                Returns:
                    The full keys and values for the current attention step.
                """
                layer = self.ensure_layer(layer_idx)
                if adapter.manager is None:
                    keys, values = super().update(key_states, value_states, layer_idx, cache_kwargs)
                    return keys, values

                previous = self.stored_states(layer_idx)
                if previous is None:
                    full_keys, full_values = key_states, value_states
                    cumulative_length = key_states.shape[-2]
                else:
                    old_keys, old_values = previous
                    full_keys = torch.cat((old_keys, key_states), dim=-2)
                    full_values = torch.cat((old_values, value_states), dim=-2)
                    cumulative_length = (
                        self.kvfold_cumulative_lengths[layer_idx] + key_states.shape[-2]
                    )

                # Match DynamicSlidingWindowLayer: return the current window,
                # but persist only window-1 states for the next update.
                if getattr(layer, "is_sliding", False):
                    window = int(layer.sliding_window)
                    stored_keys = full_keys[..., -window + 1 :, :]
                    stored_values = full_values[..., -window + 1 :, :]
                else:
                    stored_keys, stored_values = full_keys, full_values

                self.store_states(layer_idx, stored_keys, stored_values)
                self.kvfold_lengths[layer_idx] = stored_keys.shape[-2]
                self.kvfold_cumulative_lengths[layer_idx] = cumulative_length
                self.kvfold_shapes[layer_idx] = tuple(stored_keys.shape)
                return full_keys, full_values

            def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                states = self.stored_states(layer_idx)
                if states is None:
                    raise KeyError(f"cache has no compressed layer {layer_idx}")
                return states

            def __iter__(self) -> Any:
                for layer_idx in range(len(self)):
                    yield self[layer_idx]

            def __len__(self) -> int:
                return len(self.kvfold_lengths)

            def get_seq_length(self, layer_idx: int = 0) -> int:
                """Return the number of tokens seen by ``layer_idx``."""
                return self.kvfold_cumulative_lengths.get(layer_idx, 0)

            def get_max_cache_shape(self, layer_idx: int = 0) -> int:
                """Return the sliding window size, or ``-1`` when unbounded."""
                if layer_idx < len(self.layers) and getattr(
                    self.layers[layer_idx], "is_sliding", False
                ):
                    return int(self.layers[layer_idx].sliding_window)
                return -1

            def get_mask_sizes(
                self, cache_position: torch.Tensor, layer_idx: int
            ) -> tuple[int, int]:
                """Return the attention-mask ``(kv_length, kv_offset)``."""
                query_length = cache_position.shape[0]
                layer = self.ensure_layer(layer_idx)
                if getattr(layer, "is_sliding", False):
                    window = int(layer.sliding_window)
                    cumulative = self.get_seq_length(layer_idx)
                    return (
                        min(cumulative, window - 1) + query_length,
                        max(cumulative - window + 1, 0),
                    )
                return self.get_seq_length(layer_idx) + query_length, 0

            def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
                """Return reconstructed K/V tuples for every layer."""
                return tuple(self[layer_idx] for layer_idx in range(len(self)))

            def reset(self) -> None:
                """Drop every stored layer."""
                if adapter.manager is not None:
                    adapter.manager.clear()
                self.kvfold_lengths.clear()
                self.kvfold_cumulative_lengths.clear()
                self.kvfold_shapes.clear()

            def crop(self, max_length: int) -> None:
                """Truncate every layer to ``max_length`` tokens."""
                for layer_idx in list(self.kvfold_lengths):
                    keys, values = self[layer_idx]
                    limit = max_length
                    if limit < 0:
                        limit = self.get_seq_length(layer_idx) - abs(limit)
                    if keys.shape[-2] > limit:
                        self.store_states(layer_idx, keys[..., :limit, :], values[..., :limit, :])
                        self.kvfold_lengths[layer_idx] = limit
                        self.kvfold_cumulative_lengths[layer_idx] = limit

            def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
                """Reorder the batch axis for beam search."""
                for layer_idx in list(self.kvfold_lengths):
                    keys, values = self[layer_idx]
                    selected_keys = keys.index_select(0, beam_idx.to(keys.device))
                    selected_values = values.index_select(0, beam_idx.to(values.device))
                    self.store_states(layer_idx, selected_keys, selected_values)
                    self.kvfold_shapes[layer_idx] = tuple(selected_keys.shape)

            def batch_repeat_interleave(self, repeats: int) -> None:
                """Repeat every batch entry ``repeats`` times."""
                for layer_idx in list(self.kvfold_lengths):
                    keys, values = self[layer_idx]
                    repeated_keys = keys.repeat_interleave(repeats, dim=0)
                    repeated_values = values.repeat_interleave(repeats, dim=0)
                    self.store_states(layer_idx, repeated_keys, repeated_values)
                    self.kvfold_shapes[layer_idx] = tuple(repeated_keys.shape)

            def batch_select_indices(self, indices: torch.Tensor) -> None:
                """Keep only the batch entries at ``indices``."""
                for layer_idx in list(self.kvfold_lengths):
                    keys, values = self[layer_idx]
                    selected_keys = keys[indices, ...]
                    selected_values = values[indices, ...]
                    self.store_states(layer_idx, selected_keys, selected_values)
                    self.kvfold_shapes[layer_idx] = tuple(selected_keys.shape)

        return CompressedCache
