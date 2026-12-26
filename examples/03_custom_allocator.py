"""03 — Choosing the budget allocator.

JoLT spends its byte budget with an allocator. ``Bisect`` (the default) solves
the rate-distortion Lagrangian; ``Greedy`` spends bytes on the best marginal
gain. Both are passed as the ``allocator`` option.
"""

import torch

from kvfold.core import Bisect, Compressor, Greedy

if __name__ == "__main__":
    torch.manual_seed(0)
    key = torch.randn(8, 128, 32).cumsum(dim=1)  # correlated along tokens
    value = torch.randn(8, 128, 32).cumsum(dim=1)

    for allocator in (Bisect(3.0), Greedy(3.0)):
        compressor = Compressor.create("jolt", ratio=3.0, allocator=allocator)
        key_payload, value_payload = compressor.compress(key, value)
        key_hat, _ = compressor.restore(key_payload, value_payload)
        error = float((key - key_hat).norm() / key.norm())
        meta = key_payload.metadata
        print(
            f"{type(allocator).__name__:<7} ranks=({meta['r_token']}, {meta['r_feature']}) "
            f"bits={meta['bits']} rel err K={error:.4f}"
        )
