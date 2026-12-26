# GPU verification

The default test suite runs on CPU; Apple MPS has an integration lane
(`pytest -m mps`). CUDA, Triton and vLLM paths have **no recorded hardware
run** and are verified manually on a CUDA machine with the steps below. The
self-hosted workflow `.github/workflows/gpu.yaml` runs the same commands.

On MPS, Flash's randomised SVD and spectrum measurement fall back to CPU
because MPS lacks the needed LAPACK kernels, and FP8 is explicitly
unsupported.

## Triton kernel

`kvfold/kernel/triton/tucker.py` implements the fused Tucker reconstruction
used by `PartialTucker.reconstruct(..., backend="triton")`; it compiles on
first use.

```bash
pip install "kvfold[triton]"
python -m pytest -m gpu -v
python -m pytest tests/unit/kernel_test.py -m gpu -v
```

The parity tests compare the Triton and PyTorch backends.

## vLLM offload handler

```bash
pip install "kvfold[vllm]"
python -m pytest tests/unit/vllm_offload_test.py -v
```

Tests that need a real vLLM install are skipped without it; an end-to-end run
inside a vLLM offloading worker has not been recorded.

## Timings

```bash
kvfold benchmark --suite speed --length 4096 --head-dim 128 --ratio 3 --iterations 10 \
    --output-dir results/gpu
```

The benchmark has no `--device` option yet and its samples are created on
the CPU, so this measures CPU time. GPU timings need a small script that
moves `KvSample` tensors to the device first; do not publish GPU speed-ups
without such a recorded run.

## Reporting

If a check fails on hardware, open an issue with the `gpu-verification`
label and attach the output plus GPU, CUDA, driver and PyTorch versions.
