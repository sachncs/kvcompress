# Reproducibility contract

JoLT's rotations and Flash's sketches use private `torch.Generator`s seeded
from the compressor's `seed` option (rotation seeds are additionally mixed
with SplitMix64), so they do not depend on, or disturb, the global
`torch.manual_seed` stream. The property tests assert that the same seed and
input give bit-identical payloads on one machine.

For a fixed input tensor, method configuration, seed, device, PyTorch version,
and thread count, kvfold's randomized compressors are expected to produce
equivalent payload metadata and numerically equivalent reconstructions within
the method's tolerance. This is a same-environment contract; byte-identical
payloads across PyTorch, CUDA, or GPU architectures are not promised.

To record an experiment:

```python
import torch

from kvfold import Compressor

torch.manual_seed(0)
torch.set_num_threads(1)
compressor = Compressor.create("flash", ratio=3.0, seed=0)
```

Also record Python, PyTorch, CUDA, device, dtype, tensor shape, method,
configuration, seed, and thread count. `kvfold.bench.Provenance` records the
seed, versions, platform, device, thread count and git commit in every
benchmark JSON artefact automatically.

For strict CUDA experiments, enable the relevant PyTorch deterministic
settings and expect a performance trade-off. The repository's CPU tests do
not certify CUDA determinism or Triton parity; those require the GPU release
lane described in `gpu.md`.
