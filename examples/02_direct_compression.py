"""02 — Direct compression without Hugging Face.

Builds a compressor by name, round-trips one layer's K/V, then stores the same
layer in a compressed :class:`~kvfold.store.compress.Cache`.
"""

import torch

from kvfold.core import Compressor
from kvfold.store.compress import Cache

if __name__ == "__main__":
    torch.manual_seed(0)
    key = torch.randn(8, 256, 64)  # (heads, T, head_dim)
    value = torch.randn(8, 256, 64)

    compressor = Compressor.create("jolt", ratio=2.0)
    key_payload, value_payload = compressor.compress(key, value)
    key_hat, _ = compressor.restore(key_payload, value_payload)
    print(f"JoLT round-trip rel err K: {float((key - key_hat).norm() / key.norm()):.4f}")
    print(f"  original K+V bytes:   {key_payload.bytes_original + value_payload.bytes_original}")
    print(
        f"  compressed K+V bytes: {key_payload.bytes_compressed + value_payload.bytes_compressed}"
    )

    # Any payload can also be decoded without the instance that produced it.
    assert torch.equal(Compressor.decode(key_payload), key_hat)

    cache = Cache(compressor=compressor)
    cache.store(0, key, value)
    cached_key, _ = cache.retrieve(0)
    print(f"  cache compression:    {cache.compression_ratio():.2f}x")
    print(f"  cache rel err K:      {float((key - cached_key).norm() / key.norm()):.4f}")
