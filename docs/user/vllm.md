# vLLM

kvfold has two vLLM integrations. Neither has been verified end to end on a
GPU deployment; treat them as experimental and test them against your vLLM
version.

## Export and import: `VllmBridge`

`kvfold.adapter.vllm.VllmBridge` compresses a model's live KV cache to disk
and loads it back, for example to warm-start another worker. It needs only
`safetensors`, not vLLM.

- `VllmBridge.export_kv(model, path, *, method="flash", compressor=None,
  **options)` compresses every layer of the cache found at
  `model.past_key_values`, `model.kv_cache` or `model.cache` (each layer must
  expose `.keys` and `.values`) and writes `path` (safetensors, one tensor per
  `{layer}/{kind}/{name}`) plus a JSON sidecar `path + ".meta.json"`. Both
  files are written to temporary names and moved into place atomically.
- `VllmBridge.import_kv(model, path, *, strict=True)` validates the sidecar's
  `format_version` (must equal `kvfold.FORMAT_VERSION`), decodes every cell,
  and only then writes the tensors into the model's cache, so a malformed
  file never leaves the cache half-written. It raises `SerializationError`
  on version mismatch or malformed cells (with `strict=False` malformed cells
  are skipped).

A self-contained round trip with a stand-in model:

```python
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from kvfold.adapter.vllm import VllmBridge


def toy_model(layers: int) -> SimpleNamespace:
    cache_layers = [
        SimpleNamespace(keys=torch.randn(1, 2, 32, 16), values=torch.randn(1, 2, 32, 16))
        for _ in range(layers)
    ]
    return SimpleNamespace(past_key_values=SimpleNamespace(layers=cache_layers))


source, target = toy_model(2), toy_model(2)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "kv.safetensors"
    meta = VllmBridge.export_kv(source, path, method="int8")
    assert VllmBridge.sidecar_path(path).exists()
    VllmBridge.import_kv(target, path)

restored = target.past_key_values.layers[0].keys
original = source.past_key_values.layers[0].keys
print(restored.shape, float((restored - original.reshape(restored.shape)).abs().max()))
```

## Offload handler: `Offload`

`kvfold.adapter.vllm_offload.Offload` implements the three methods of vLLM's
`OffloadingHandler` (`transfer_async`, `get_finished`, `wait`) and compresses
blocks with any `Compressor` as they move between GPU and host memory.
`OffloadSupport` probes the installed vLLM:

```python
from kvfold.adapter.vllm_offload import OffloadSupport

print(OffloadSupport.available(), OffloadSupport.installed_version())
print(OffloadSupport.MIN_VLLM, OffloadSupport.MAX_VLLM)  # supported range [min, max)
```

Constructing the handler on a machine with an unsupported vLLM raises
`VLLMAPIDriftError`; without vLLM the block-level data path
(`compress_block`, `decompress_block`) still works and is what the unit tests
exercise.

```python-skip
from kvfold import Compressor
from kvfold.adapter.vllm_offload import Offload

handler = Offload(Compressor.create("flash", ratio=3.0))
# Register the handler with vLLM's offloading worker for your vLLM version.
```

See [GPU verification](../dev/gpu.md) for the manual hardware checks.
