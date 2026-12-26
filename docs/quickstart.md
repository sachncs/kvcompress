# Quickstart

## Install

```bash
pip install kvfold
```

## Compress a model's cache during generation

`Compression.enable` patches one model's generation cache; leaving the `with`
block (or calling `session.disable()`) restores it exactly.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvfold import Compression

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
inputs = tokenizer("Once upon a time", return_tensors="pt")

with Compression.enable(model, "jolt", ratio=3.0) as session, torch.no_grad():
    output = model.generate(
        **inputs, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    snapshot = session.stats.snapshot()

print(tokenizer.decode(output[0]))
print(snapshot["compress_calls"], f"{snapshot['ratio']:.2f}x")
```

Give exactly one of:

- `target_memory`: the fraction of the uncompressed cache to keep
  (`0.25` means 4x), or
- `ratio`: the compression ratio (`4.0`).

`TargetMemory` performs the conversion and validation:

```python
from kvfold import TargetMemory

assert TargetMemory(0.25).ratio == 4.0
```

A ratio of exactly `1.0` selects the `pass` compressor.

## Compress tensors without a model

```python
import torch

from kvfold import Compressor

torch.manual_seed(0)
key = torch.randn(4, 64, 32)
value = torch.randn(4, 64, 32)

for method, options in [("jolt", {"ratio": 4.0}), ("int4", {}), ("low", {"ratio": 4.0})]:
    compressor = Compressor.create(method, **options)
    key_payload, value_payload = compressor.compress(key, value)
    key_hat, _ = compressor.restore(key_payload, value_payload)
    error = float((key - key_hat).norm() / key.norm())
    ratio = key_payload.bytes_original / key_payload.bytes_compressed
    print(f"{method:5s} key ratio {ratio:5.2f}x  key error {error:.3f}")
```

Payloads are self-describing, so `Compressor.decode(payload)` rebuilds a tensor
without knowing which compressor produced it:

```python
import torch

from kvfold import Compressor

x = torch.randn(2, 16, 8)
key_payload, _ = Compressor.create("int8").compress(x, x)
restored = Compressor.decode(key_payload)
assert restored.shape == x.shape
```

## Inspect the options

```python
from kvfold import Compressor

print(Compressor.available())
print(sorted(Compressor.options("jolt")))
```

Unknown options raise `MethodConfigError`; unknown methods raise
`UnsupportedMethodError` (both in `kvfold.errors`).

## Verify the install

```bash
kvfold version
kvfold validate --skip-hf     # synthetic round trip, no model download
kvfold validate               # also generates with GPT-2 under compression
```

## Next

- [Concepts](user/concepts.md) explains Tucker factors, the rotated residual
  and the allocator.
- [Choosing a ratio](user/performance_guide.md) covers trade-offs.
- [Measured results](research/results.md) shows what to expect on real K/V.
