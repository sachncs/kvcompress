# Research notes

- [Algorithm walkthrough](algorithm.md): JoLT step by step against the code,
  including the rotation fix, the exact cost model, per-cell noise
  calibration and the closed-loop check.
- [Measured results](results.md): reconstruction error, memory and speed on
  captured GPT-2 K/V, with provenance and an honest reading.
- [Attention sinks](sinks.md): why perplexity disagreed with reconstruction
  error, and how storing sink tokens exactly fixes it for every method.
- [Extending JoLT](extending.md): the variation points (decomposer,
  allocator, rotation, storage backend) and how to use them.

The method is described in
[Krishnan & Schulz (2026), arXiv:2607.12550](https://arxiv.org/abs/2607.12550).
This implementation follows its structure (partial Tucker, a rotated
quantised residual, a Lagrangian allocator) but differs in details that are
documented in the walkthrough: an exact byte model, noise calibrated with the
real codec on each cell, rank `(0, 0)` as a candidate, a closed-loop fallback,
and per-layer (not cross-layer) allocation. Numbers in these docs are
measurements of this code, not reproductions of the paper's tables.
