"""Error hierarchy for kvfold.

Every exception raised by the library inherits from :class:`KVCompressError`.
Each class carries a stable machine-readable :attr:`KVCompressError.code` and
an optional human-readable hint describing how to resolve the failure, so
callers can catch ``KVCompressError`` for every library failure or target a
specific subclass.

Hierarchy::

    KVCompressError
    ├── CacheError
    │   ├── CacheValidationError
    │   └── CacheMissingLayerError
    ├── SerializationError
    ├── AllocatorError
    │   ├── AllocatorNoFeasibleError
    │   └── AllocatorInvalidTargetError
    ├── TransformersCompatibilityError
    ├── VLLMError
    │   └── VLLMAPIDriftError
    ├── MethodError
    │   ├── UnsupportedMethodError
    │   └── MethodConfigError
    ├── ShapeError
    ├── DTypeError
    ├── DeviceError
    └── KernelError
        └── KernelNotAvailableError
"""

from __future__ import annotations

from typing import ClassVar


class KVCompressError(Exception):
    """Base class for every error raised by kvfold.

    Attributes:
        code: stable machine-readable identifier of the error class.
        message: human-readable description of the failure.
        hint: optional suggestion for resolving the failure.
    """

    code: ClassVar[str] = "kvfold_error"

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        """Initialise the error.

        Args:
            message: human-readable description of the failure.
            hint: optional suggestion for resolving the failure.
        """
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        """Return the message, followed by the hint when one is set."""
        if self.hint is None:
            return self.message
        return f"{self.message} (hint: {self.hint})"

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-serialisable representation of this error."""
        return {"code": self.code, "message": self.message, "hint": self.hint}


class CacheError(KVCompressError):
    """Compressed-cache storage failures."""

    code: ClassVar[str] = "cache_error"


class CacheValidationError(CacheError):
    """Key/value shapes do not match the cache contract."""

    code: ClassVar[str] = "cache_validation_error"

    def __init__(self, layer: int, expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
        """Initialise the error.

        Args:
            layer: layer index being stored, or ``-1`` when unknown.
            expected: expected tensor shape.
            actual: received tensor shape.
        """
        super().__init__(
            f"layer {layer}: expected shape {tuple(expected)}, got {tuple(actual)}",
            hint="check that the tensors passed to the cache match its layout",
        )
        self.layer = layer
        self.expected = tuple(expected)
        self.actual = tuple(actual)


class CacheMissingLayerError(CacheError):
    """Requested layer is not present in the cache."""

    code: ClassVar[str] = "cache_missing_layer_error"

    def __init__(self, layer: int) -> None:
        """Initialise the error.

        Args:
            layer: the missing layer index.
        """
        super().__init__(f"layer {layer} not present in cache")
        self.layer = layer


class SerializationError(KVCompressError):
    """Serialised cache data is missing, malformed, or incompatible."""

    code: ClassVar[str] = "serialization_error"


class AllocatorError(KVCompressError):
    """Byte-budget allocation failures."""

    code: ClassVar[str] = "allocator_error"


class AllocatorNoFeasibleError(AllocatorError):
    """Candidate grid is too coarse for the requested compression ratio."""

    code: ClassVar[str] = "allocator_no_feasible_error"

    def __init__(self, target_ratio: float, achieved_ratio: float) -> None:
        """Initialise the error.

        Args:
            target_ratio: the requested compression ratio.
            achieved_ratio: the best ratio the candidate grid can reach.
        """
        super().__init__(
            f"target ratio {target_ratio:.3f} not reachable; best achievable {achieved_ratio:.3f}",
            hint="widen the candidate grid (more bits, more token ranks) or lower the target ratio",
        )
        self.target_ratio = target_ratio
        self.achieved_ratio = achieved_ratio


class AllocatorInvalidTargetError(AllocatorError):
    """Target ratio is outside the supported range."""

    code: ClassVar[str] = "allocator_invalid_target_error"

    def __init__(self, target_ratio: float, *, minimum: float = 1.0) -> None:
        """Initialise the error.

        Args:
            target_ratio: the requested compression ratio.
            minimum: the smallest supported ratio.
        """
        super().__init__(
            f"target ratio {target_ratio:.3f} must be >= {minimum:.3f}",
            hint="compression ratios below 1.0 mean expansion, not compression",
        )
        self.target_ratio = target_ratio
        self.minimum = minimum


class TransformersCompatibilityError(KVCompressError):
    """Installed Transformers does not expose kvfold's required cache API."""

    code: ClassVar[str] = "transformers_compatibility_error"


class VLLMError(KVCompressError):
    """vLLM integration failures."""

    code: ClassVar[str] = "vllm_error"


class VLLMAPIDriftError(VLLMError):
    """Installed vLLM does not expose the expected API surface."""

    code: ClassVar[str] = "vllm_api_drift_error"

    def __init__(self, detail: str) -> None:
        """Initialise the error.

        Args:
            detail: what is missing or unsupported in the installed vLLM.
        """
        super().__init__(
            f"unsupported vLLM API: {detail}",
            hint="install a vLLM release in the supported range (>=0.19,<1.0)",
        )
        self.detail = detail


class MethodError(KVCompressError):
    """Compressor-method dispatch failures."""

    code: ClassVar[str] = "method_error"


class UnsupportedMethodError(MethodError):
    """Requested compression method is not registered."""

    code: ClassVar[str] = "unsupported_method_error"

    def __init__(self, method: str, supported: tuple[str, ...]) -> None:
        """Initialise the error.

        Args:
            method: the requested method name.
            supported: every registered method name.
        """
        super().__init__(
            f"unknown method {method!r}; supported: {', '.join(supported)}",
            hint=f"pick one of {list(supported)} or register a custom compressor",
        )
        self.method = method
        self.supported = tuple(supported)


class MethodConfigError(MethodError, ValueError):
    """Method configuration is invalid."""

    code: ClassVar[str] = "method_config_error"

    def __init__(self, method: str, field: str, message: str) -> None:
        """Initialise the error.

        Args:
            method: the method being configured.
            field: the offending option name(s).
            message: why the option is invalid.
        """
        super().__init__(
            f"invalid config for method {method!r}: {field}: {message}",
            hint=f"see Compressor.options({method!r}) for valid fields",
        )
        self.method = method
        self.field = field
        self.detail = message


class ShapeError(KVCompressError):
    """Tensor shape contract violated."""

    code: ClassVar[str] = "shape_error"


class DTypeError(KVCompressError):
    """Tensor dtype is not supported in this context."""

    code: ClassVar[str] = "dtype_error"


class DeviceError(KVCompressError):
    """Tensor device is not supported in this context."""

    code: ClassVar[str] = "device_error"


class KernelError(KVCompressError):
    """Acceleration kernel failures."""

    code: ClassVar[str] = "kernel_error"


class KernelNotAvailableError(KernelError):
    """Requested kernel backend is not available in this environment."""

    code: ClassVar[str] = "kernel_not_available_error"

    def __init__(self, backend: str, required: str) -> None:
        """Initialise the error.

        Args:
            backend: the requested kernel backend.
            required: the dependency the backend needs.
        """
        super().__init__(
            f"kernel backend {backend!r} requires {required}, which is not available",
            hint=f"install {required} or switch to backend='torch'",
        )
        self.backend = backend
        self.required = required
