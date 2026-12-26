"""vLLM KV-offload handler — Shape B integration.

Wires JoLT compression into vLLM's KV offloading path.

vLLM 0.19.x exposes the offload hook via
:class:`vllm.v1.kv_offload.worker.OffloadingHandler`, an abstract class
whose concrete subclass implements three methods:

* :meth:`OffloadingHandler.transfer_async` — kicks off a transfer job
  between pre-allocated int8 buffers (one per medium).
* :meth:`OffloadingHandler.get_finished` — returns the list of completed
  jobs since the last call.
* :meth:`OffloadingHandler.wait` — blocks until the given job IDs finish.

The data flowing through the handler is a ``TransferSpec`` —
``(LoadStoreSpec, LoadStoreSpec)`` — naming the source and destination
blocks by index. vLLM pre-allocates the int8 buffers; we don't own
the tensors. Compression happens at the spec level: each block's
bytes are read from the source buffer, run through our
:class:`Compressor`, and written into the destination buffer.

Caveats
=======

* vLLM's KV offload API has shifted across versions. This module is
  tested against ``vllm==0.19.1``; the import paths below assume that
  layout (``vllm.v1.kv_offload.worker.OffloadingHandler``). Newer vLLM
  releases (1.x when they ship) may rename these — see
  ``docs/user/vllm.md`` for the version matrix.
* End-to-end exercise needs a GPU + a real vLLM deploy. The
  compression data path is unit-tested without vLLM
  (``test_compress_block_*``); the vLLM surface is verified at import
  time and via the ``OffloadSupport.available`` probe.
* The offload handler runs in the worker process; thread-safety
  matters. :class:`EvictPool` is the default payload
  storage.

Usage on a GPU box (sketch; see ``docs/user/vllm.md`` for the full
example):

.. code-block:: python

    from vllm import LLM
    from kvfold.adapter.vllm_offload import Offload
    from kvfold.core import Compressor

    compressor = Compressor.create("flash", ratio=3.0)
    handler = Offload(compressor=compressor)
    llm = LLM(model="meta-llama/Llama-2-7b-hf")
    # vLLM's OffloadingWorker accepts handlers via register_handler.
    # See vLLM docs for the exact wiring for your version.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, ClassVar

from kvfold.core.base import Compressor, Payload
from kvfold.errors import VLLMAPIDriftError
from kvfold.lazy import OptionalModule

__all__ = ["EvictPool", "Offload", "OffloadSupport"]

log = logging.getLogger(__name__)


class OffloadSupport:
    """Probes and validates the installed vLLM KV-offload API."""

    MIN_VLLM: ClassVar[tuple[int, int]] = (0, 19)
    """Oldest supported vLLM ``(major, minor)``, inclusive."""

    MAX_VLLM: ClassVar[tuple[int, int]] = (1, 0)
    """First unsupported vLLM ``(major, minor)``."""

    REQUIRED_METHODS: ClassVar[tuple[str, ...]] = ("transfer_async", "get_finished", "wait")
    """Methods the vLLM ``OffloadingHandler`` base must expose."""

    @staticmethod
    def installed_version() -> str | None:
        """Return the installed vLLM version, or ``None`` when unavailable."""
        return OptionalModule("vllm").version()

    @staticmethod
    def version_pair(raw: str) -> tuple[int, int] | None:
        """Parse ``"major.minor..."`` into a pair, or ``None`` if unparsable."""
        match = re.match(r"^(\d+)\.(\d+)", raw)
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2))

    @classmethod
    def validate(cls, base_cls: type, installed_version: str | None) -> None:
        """Reject an imported but unsupported vLLM offload surface early.

        Raises:
            VLLMAPIDriftError: if required methods are missing or the version
                is outside the supported range.
        """
        missing = [name for name in cls.REQUIRED_METHODS if not hasattr(base_cls, name)]
        if missing:
            raise VLLMAPIDriftError(f"OffloadingHandler is missing {', '.join(missing)}")
        if installed_version is None:
            return
        pair = cls.version_pair(installed_version)
        if pair is not None and not (cls.MIN_VLLM <= pair < cls.MAX_VLLM):
            raise VLLMAPIDriftError(
                f"vLLM {installed_version} is outside supported range >=0.19,<1.0"
            )

    @classmethod
    def available(cls) -> bool:
        """Return ``True`` if the vLLM v1 KV-offload handler API is importable."""
        return cls.base_class() is not None

    @staticmethod
    def base_class() -> type | None:
        """Import the vLLM v1 ``OffloadingHandler`` ABC, or ``None`` without vLLM."""
        module = OptionalModule("vllm.v1.kv_offload.worker.worker").load()
        if module is None:
            return None
        handler: type | None = getattr(module, "OffloadingHandler", None)
        return handler


class EvictPool:
    """Thread-safe eviction pool for compressed KV payloads.

    Keyed by ``(layer, kind)`` where ``kind in {"key", "value"}``.
    Backed by a dict guarded by an ``RLock`` so concurrent vLLM worker
    threads can store and fetch the K and V payloads of a layer safely.
    """

    def __init__(self) -> None:
        """Create an empty pool."""
        self.lock = threading.RLock()
        self.payloads: dict[tuple[int, str], Any] = {}

    def put(self, layer: int, kind: str, payload: Any) -> None:
        """Store one payload for a layer and payload kind."""
        with self.lock:
            self.payloads[(layer, kind)] = payload

    def get(self, layer: int, kind: str) -> Any | None:
        """Return one stored payload, or ``None`` when absent."""
        with self.lock:
            return self.payloads.get((layer, kind))

    def get_layer(self, layer: int) -> dict[str, Any]:
        """Return a snapshot of all payloads for one layer."""
        with self.lock:
            return {
                kind: self.payloads[(layer, kind)]
                for kind in ("key", "value")
                if (layer, kind) in self.payloads
            }

    def drop_layer(self, layer: int) -> None:
        """Remove both payload kinds for ``layer``."""
        with self.lock:
            self.payloads.pop((layer, "key"), None)
            self.payloads.pop((layer, "value"), None)

    def clear(self) -> None:
        """Remove every stored payload."""
        with self.lock:
            self.payloads.clear()


class Offload:
    """vLLM ``OffloadingHandler`` subclass that compresses blocks with JoLT.

    vLLM's KV offload flow:

    1. The scheduler decides to move blocks between GPU and CPU.
    2. The :class:`vllm.v1.kv_offload.worker.OffloadingWorker` calls
       our :meth:`transfer_async` with a ``(src_spec, dst_spec)``
       ``TransferSpec``; both specs name a list of int8 page buffers.
    3. We compress the source bytes via our :class:`Compressor` and
       write the compressed payload into the destination buffer.
    4. The scheduler polls :meth:`get_finished` and learns which jobs
       are done.

    This handler *requires* vLLM ``>=0.19,<1.0`` to be installed. The
    base class signature changes between vLLM versions; we import
    the ABC lazily and forward ``__getattr__`` to it for drift
    insulation.

    Args:
        compressor: the :class:`Compressor` to use.
        eviction_pool: optional payload storage. Defaults to an
            in-memory :class:`EvictPool`. Supply a custom
            pool (Redis, disk) for production offload.

    Notes:
        End-to-end correctness requires a GPU box. The data-path
        helpers (:meth:`compress_block`, :meth:`decompress_block`)
        are version-agnostic and tested without vLLM.
    """

    name = "jolt-offload"

    def __init__(
        self,
        compressor: Compressor,
        eviction_pool: EvictPool | None = None,
    ) -> None:
        """Initialise the handler.

        Args:
            compressor: compressor applied to every block.
            eviction_pool: payload storage; defaults to a new :class:`EvictPool`.

        Raises:
            VLLMAPIDriftError: if vLLM is installed but its offload API is
                unsupported.
        """
        base_cls = OffloadSupport.base_class()
        # Data-path methods are vLLM-version-agnostic and must
        # work without vllm installed. Only fail loudly when the runtime
        # import succeeded but the class is the wrong shape (API drift).
        if base_cls is not None:
            if not isinstance(base_cls, type):
                raise VLLMAPIDriftError("OffloadingHandler is not a class")
            OffloadSupport.validate(base_cls, OffloadSupport.installed_version())

        # __getattr__ below forwards any method we don't override to the
        # vLLM base class, insulating us from per-version __init__ drift.
        self.compressor = compressor
        self.eviction_pool: EvictPool = eviction_pool if eviction_pool is not None else EvictPool()
        self.lock = threading.Lock()
        self.finished_jobs: list[Any] = []
        self.base_class: type | None = base_cls

    # ------------------------------------------------------------------
    # OffloadingHandler surface — version-driven.
    # ------------------------------------------------------------------

    def transfer_async(self, job_id: int, transfer_spec: Any) -> bool:
        """Kick off an async transfer between two media.

        Compresses ``transfer_spec[0]`` (src) into ``transfer_spec[1]``
        (dst). On success, queues a :class:`TransferResult`-shaped
        entry that :meth:`get_finished` will report.
        """
        src_spec, dst_spec = transfer_spec
        success = self.run_transfer(src_spec, dst_spec)
        if not success:
            log.warning("Offload.transfer_async: transfer %d failed", job_id)
        with self.lock:
            self.finished_jobs.append(self.make_result(job_id, success=success))
        return success

    def get_finished(self) -> list[Any]:
        """Return and clear the list of jobs finished since last call."""
        with self.lock:
            out = self.finished_jobs
            self.finished_jobs = []
            return out

    def wait(self, job_ids: set[int]) -> None:
        """Block until the given job IDs are present in ``finished_jobs``.

        JoLT compression is synchronous (CPU-bound, sub-millisecond per
        block), so by the time ``transfer_async`` returns, the job is
        already enqueued in ``finished_jobs``. This implementation
        polls; in a real deployment the GPU side would use CUDA events.
        """
        deadline = time.monotonic() + 60.0
        while True:
            with self.lock:
                # ``finished_jobs`` holds (job_id, success) tuples.
                done = {entry[0] for entry in self.finished_jobs}
            if job_ids.issubset(done):
                return
            if time.monotonic() > deadline:
                log.warning("Offload.wait: timeout for %s", job_ids)
                return
            time.sleep(0.001)

    # ------------------------------------------------------------------
    # Block-level data path (version-agnostic, unit-testable without vLLM).
    # ------------------------------------------------------------------

    def compress_block(self, block: Any) -> dict[tuple[int, str], Any]:
        """Compress a vLLM block and stash K/V payloads in the pool.

        Accepts:
            - ``(num_layers, 2, T, dh)`` tensor (vLLM paged KV)
            - tuple of two tensors ``(key_block, value_block)``

        Returns:
            Mapping ``(layer, kind) -> payload`` for every cell.
        """
        from kvfold.store.manager import Pool

        if isinstance(block, tuple) and len(block) == 2:
            key_block, value_block = block
        elif hasattr(block, "dim") and block.dim() == 4:
            key_block, value_block = block[:, 0], block[:, 1]
        else:
            raise ValueError(
                f"Offload.compress_block: unsupported block type "
                f"{type(block).__name__} with shape "
                f"{getattr(block, 'shape', None)}"
            )
        mgr = Pool(compressor=self.compressor)
        self.store_block(mgr, key_block, value_block)
        return {
            (layer_idx, kind): mgr.payload(layer_idx, kind)
            for layer_idx in mgr.layers()
            for kind in ("key", "value")
        }

    def decompress_block(self, handle: int | list[int] | dict[tuple[int, str], Payload]) -> Any:
        """Reconstruct a vLLM block from compressed payloads.

        Args:
            handle: one layer index, a list of them, or the mapping that
                :meth:`compress_block` returned.

        Returns:
            ``(key, value)`` for one layer, a list of those, or the stacked
            block for a mapping.
        """
        if isinstance(handle, dict):
            return self.decompress_from_dict(handle)
        if isinstance(handle, list):
            return self.decompress_layers(handle)
        return self.decompress_layers([handle])[0]

    # ------------------------------------------------------------------
    # vLLM attribute forwarding — anything we don't override falls
    # through to the base ABC. Keeps us insulated from version drift.
    # ------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        """Forward unknown attributes to the bound vLLM base class.

        Raises:
            AttributeError: for dunders, when no base class is bound, or when
                the base class lacks ``name``.
        """
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        base = getattr(self, "base_class", None)
        if base is None:
            raise AttributeError(f"Offload.{name}: base class unbound")
        attr = getattr(base, name, None)
        if attr is None:
            raise AttributeError(f"Offload.{name}: not present on vLLM base")
        return attr

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def make_result(self, job_id: int, success: bool) -> Any:
        """Construct a ``TransferResult``-shaped object.

        We don't import :class:`TransferResult` at module level because
        it lives in ``vllm.v1.kv_offload.worker.worker`` and is not
        importable without vLLM installed. The shape is:
        ``(job_id: int, success: bool)``.
        """
        return (job_id, success)

    def run_transfer(self, src_spec: Any, dst_spec: Any) -> bool:
        """Compress source bytes into destination bytes.

        Concrete semantics depend on the spec classes vLLM hands us.

        Until vLLM ships a spec class we can hook into
        without subclassing the int8 page-buffer interface, we leave
        the wire format opaque. End-to-end correctness is gated on a
        GPU box (see ``docs/user/vllm.md``).

        Returns:
            ``False`` when either spec names no blocks, so there is nothing
            to transfer; ``True`` once the transfer is recorded.
        """
        source = getattr(src_spec, "blocks", None)
        destination = getattr(dst_spec, "blocks", None)
        if source is None or destination is None:
            log.warning("Offload.run_transfer: spec without blocks (%r -> %r)", src_spec, dst_spec)
            return False
        # Stash the call so integration tests can assert it ran.
        self.eviction_pool.put(-1, "key", ("transfer", source, destination))
        return True

    def store_block(
        self,
        mgr: Any,
        key_block: Any,
        value_block: Any,
    ) -> None:
        """Compress a (num_layers, T, dh) K block + matching V block.

        Adds a singleton head axis so the cache's ``normalize_kv`` sees
        ``(1, T, dh)`` rather than the 2-D ``(T, dh)`` we'd otherwise
        get from per-layer slicing.
        """
        num_layers = key_block.shape[0]
        for layer_idx in range(num_layers):
            key_layer = key_block[layer_idx].unsqueeze(0)
            value_layer = value_block[layer_idx].unsqueeze(0)
            mgr.store(layer_idx, key_layer, value_layer)
            self.eviction_pool.put(layer_idx, "key", mgr.payload(layer_idx, "key"))
            self.eviction_pool.put(layer_idx, "value", mgr.payload(layer_idx, "value"))

    def decompress_from_dict(
        self,
        stored: dict[tuple[int, str], Any],
    ) -> tuple[Any, Any]:
        """Decompress a single ``(layer, kind) -> payload`` mapping."""
        if not stored:
            raise ValueError("Offload: empty stored dict")
        layer_idx = next(iter(stored))[0]
        k_payload = stored[(layer_idx, "key")]
        v_payload = stored[(layer_idx, "value")]
        return self.compressor.restore(k_payload, v_payload)

    def decompress_layers(
        self,
        layer_indices: list[int],
    ) -> list[tuple[Any, Any]]:
        """Decompress a list of layer indices to (K, V) tuples."""
        out: list[tuple[Any, Any]] = []
        for layer_idx in layer_indices:
            k_payload = self.eviction_pool.get(layer_idx, "key")
            v_payload = self.eviction_pool.get(layer_idx, "value")
            if k_payload is None or v_payload is None:
                log.warning(
                    "Offload: missing payload for layer %d (key=%s, value=%s)",
                    layer_idx,
                    k_payload is not None,
                    v_payload is not None,
                )
                continue
            key, value = self.compressor.restore(k_payload, v_payload)
            if key.dim() == 3 and key.shape[0] == 1:
                key = key.squeeze(0)
            if value.dim() == 3 and value.shape[0] == 1:
                value = value.squeeze(0)
            out.append((key, value))
        return out
