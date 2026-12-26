# Error policy

Library code separates caller-correctable contract failures from runtime
failures:

- `kvfold.errors.KVCompressError` subclasses are structured, actionable
  library errors. They carry a stable `code` (a `ClassVar`), a `message` and an
  optional `hint`, render as `message (hint: ...)` and serialise with
  `to_dict()`. Handle them at an application boundary.
- Invalid shapes, dtypes, devices, method configuration, cache state, and
  compatibility are fatal for the current operation and raise.
- Optional acceleration and integration probes may return unavailable/skip
  results before activation, but an explicitly requested backend raises a typed
  availability or compatibility error.
- Recoverable benchmark/integration failures may be reported by the command
  runner with context; library compression paths must not silently downgrade or
  swallow exceptions.

When adding an error, include the method/layer where available, tensor shape,
dtype, device, and the corrective action. Never catch `BaseException` in
rollback or request handling; process-control exceptions must propagate.

## Hierarchy

| Error | Raised when |
|---|---|
| `UnsupportedMethodError` | `Compressor.create`/`resolve`/`decode` meets an unregistered method |
| `MethodConfigError` | an option is unknown or its value invalid |
| `ShapeError`, `CacheValidationError` | tensors are not 3-D, have an empty axis, or K and V shapes differ |
| `DTypeError`, `DeviceError` | e.g. FP8 on non-float input or on Apple MPS |
| `AllocatorNoFeasibleError`, `AllocatorInvalidTargetError` | the ratio cannot be met, or is `<= 1` |
| `SerializationError` | a payload, metadata record or exported cache has the wrong version or is malformed |
| `CacheMissingLayerError` | a layer that was never stored (or was evicted) is requested |
| `TransformersCompatibilityError` | the model lacks the cache hook the adapter needs |
| `VLLMAPIDriftError` | the installed vLLM's offload API does not match the supported range |
| `KernelNotAvailableError` | the Triton backend is requested without Triton |

```python
from kvfold import Compressor
from kvfold.errors import KVCompressError, UnsupportedMethodError

try:
    Compressor.create("lowrank")
except UnsupportedMethodError as error:
    assert isinstance(error, KVCompressError)
    print(error.to_dict()["code"], "|", error.hint)
```
