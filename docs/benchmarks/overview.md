# Benchmarks

`kvfold.bench` measures compressors on K/V tensors; `kvfold.paper` measures
perplexity with a full model.

| Benchmark | Class | Measures | Default sample |
|---|---|---|---|
| memory | `MemoryBenchmark` | payload and resident bytes, achieved ratio (always includes `pass`) | Gaussian |
| speed | `SpeedBenchmark` | compress and restore wall time: mean, std, 95% CI, min, max | Gaussian |
| reconstruction | `ReconstructionBenchmark` | relative Frobenius error of K and V | `KvSample.spectral` |
| perplexity | `kvfold.paper.PerplexityBenchmark` | WikiText-2 perplexity per ratio | a Hugging Face model |

Every benchmark records a `Provenance` (seed, torch and Python versions,
platform, device, thread count, git commit, timestamp) in its JSON artefact.

## Samples

`KvSample` is a named `(key, value)` pair of shape `(m, T, dh)`:

- `KvSample.gaussian(heads, length, head_dim, seed)`: i.i.d. normal data.
  It has a flat spectrum, which is the worst case for low-rank methods.
- `KvSample.spectral(...)`: synthetic K/V with prescribed token and feature
  ranks.
- `KvSample.load(path)`: tensors captured from a real model by
  `kvfold capture` / `KvCapture` (one `layer.{i}.key` / `layer.{i}.value`
  per layer, plus a JSON provenance sidecar).

Prefer captured K/V: synthetic spectra flatter or sharper than real caches
make low-rank methods look worse or better than they are.

## Using the classes

```python
from kvfold.bench import KvSample, ReconstructionBenchmark, Reporter

samples = KvSample.load("tests/fixtures/kv/gpt2.safetensors")[:1]
bench = ReconstructionBenchmark.standard(samples, methods=["jolt", "int4"], ratios=[4.0])
bench.run()
bench.report(Reporter())
artefact = bench.to_dict()          # provenance, parameters, results
print(artefact["provenance"]["platform"])
```

Fixed-rate methods (casts, quantisers) ignore the ratio and appear once;
methods with a `ratio` option get it; `low` gets it as a ratio too.

## Interpreting results

- **Memory**: `bytes_compressed` is the sum of every tensor in the two
  payloads, `bytes_resident` the allocator-visible storage. They agree for all
  built-in methods on CPU.
- **Speed**: wall time on the machine that ran it, including JoLT's
  calibration. Compare within one JSON file only.
- **Reconstruction**: relative Frobenius error per tensor. To compare methods
  with one number, weight K and V by their energy (see
  [Measured results](../research/results.md#combined-error)).

See [Running](running.md) for the commands and
[Measured results](../research/results.md) for the committed numbers.
