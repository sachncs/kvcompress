# Algorithm walkthrough

This page follows one layer through `Jolt.compress` and back, citing the code
that does each step. Paths are relative to the repository root. Shapes:
`m` merged heads, `T` tokens, `dh` head dimension; a *cell* is one layer's
keys or values.

## Overview

`Jolt.encode_all` (`kvfold/core/jolt.py`) does four things for the layer's K
and V together:

1. **Measure** each cell: its mode spectra and its quantisation noise, using
   the real residual codec (`Jolt.cells`, `Jolt.calibrate`).
2. **Allocate** `(r_token, r_feature, bits)` per cell, minimising the
   sum of the cells' predicted relative squared errors under the byte budget, with an exact
   cost model (`Allocator.optimize` in `kvfold/core/budget.py`).
3. **Encode** each cell: partial Tucker factors in their storage dtype, then
   the residual against those stored factors (`Jolt.encode_pick`).
4. **Verify**: compare the measured error with the best residual-only
   allocation at the same budget, and keep the better (closed loop).

## 1. Partial Tucker factors

`PartialTucker.decompose` (`kvfold/core/tucker.py`) is sequentially truncated
HOSVD with the head mode pinned to identity:

1. SVD of the feature unfolding `(m·T, dh)`, keep `U_d` (`dh × rd`);
2. project, `P = X ×₃ U_dᵀ` of shape `(m, T, rd)`;
3. SVD of the token unfolding of `P`, `(T, m·rd)`, keep `U_T` (`T × rT`);
4. core `G = P ×₂ U_Tᵀ` of shape `(m, rT, rd)`.

Ranks are clamped to what the unfoldings can carry: `rd ≤ min(dh, m·T)` and
`rT ≤ min(T, m·rd)`. Reconstruction is
`einsum("mar,ta,dr->mtd", G, U_T, U_d)` (an optional Triton kernel does the
same).

`Flash` (`kvfold/core/flash.py`) changes only step 3: the token SVD uses
`Randomized` (`kvfold/core/svd.py`), a seeded Halko-Martinsson-Tropp sketch
with oversampling 10 and two power iterations, with a QR after *every*
multiplication. Without that re-orthonormalisation each power step squares the
condition number and float32 loses the weaker directions. Ranks above `cap`,
or sketches as wide as the matrix, fall back to the exact SVD.

## 2. The rotated residual

`ResidualCodec` (`kvfold/core/residual.py`) stores `R = X - X_hat`:

```text
encode: flat = R.reshape(m·T, dh);  y = flat @ Πᵀ;  codes, scales = quantise(y)
decode: y_hat = dequantise(codes, scales);  R_hat = y_hat @ Π
```

### The rotation is orthonormal

`Projector.build` (`kvfold/core/jl.py`) samples a raw `dh × dh` matrix
(Gaussian or Rademacher), then `Projector.orthonormalise` takes the Q factor
of its QR decomposition in float64 and flips column signs so that `diag(R)` is
positive, which makes `Π` a unique function of the seed. Because `Π` is
orthogonal, `Πᵀ` is its exact inverse and the codec's only error is the
quantiser's.

!!! warning "Fixed bug"
    Before commit `5964ba0` the projection was an unnormalised Gaussian
    matrix decoded with its transpose. `ΠᵀΠ` was then the identity plus O(1)
    noise, so the residual round trip had a relative error near 1.0 at
    *every* bit width: the stored residual added error instead of removing
    it. JoLT numbers produced before 0.3 are not meaningful.

### Seeds are decorrelated from user RNG

`Projector.stream` mixes `(salt, seed, out_dim, in_dim)` with SplitMix64 to
derive the generator seed. A rotation drawn straight from
`torch.manual_seed(seed)` would come from the same stream users seed their own
data with (seed 0 is everyone's default), so the rotation could be a function
of the very tensor it rotates. Keys use seed `2·seed`, values `2·seed + 1`
(`Jolt.cell_seed`). Each `Jolt` instance memoises its matrices in its own
bounded LRU (`Jolt.projections`, a `ProjectionCache` of 256 entries), shared
by encoding and `restore`; only the seed is stored in the payload.

```python
import torch

from kvfold.core import ResidualCodec

torch.manual_seed(0)
residual = torch.randn(4, 64, 32)
rotation = ResidualCodec(bits=8, seed=0).rotation(32, torch.device("cpu"))
assert torch.allclose(rotation @ rotation.T, torch.eye(32), atol=1e-5)

for bits in (2, 4, 8):
    codec = ResidualCodec(bits=bits, seed=0)
    restored = codec.decode(codec.encode(residual), (4, 64, 32))
    error = float((residual - restored).norm() / residual.norm())
    print(bits, round(error, 4))  # falls steeply with bit width
```

### The quantiser

`IntQuantizer` (`kvfold/core/quant.py`) quantises along the last axis with
one scale per channel by default:

- **Symmetric mid-rise.** Levels are `(k + 0.5)·s` for
  `k ∈ [-2^(b-1), 2^(b-1) - 1]`: all `2^b` levels are used (2-bit codes get
  four levels, not three) and no zero-point is stored.
- **Clip search for `b ≤ 4`.** For each scale group the quantiser tries 13
  clipping ratios from 1.0 down to 0.2 of the absolute maximum and keeps the
  one with the smallest squared error. Absmax scaling wastes most of a 2-bit
  budget on rare outliers.
- **Packing.** `BitPacker` packs 2- and 4-bit codes into `uint8`, and
  `IntQuantizer.stored_bytes(rows, columns)` returns exactly the bytes the
  packed codes and float32 scales occupy.

## 3. The cost model is exact

`CostModel` (`kvfold/core/budget.py`) counts, for a candidate
`(rT, rd, b)` on a cell `(m, T, dh)`:

```text
factors  = (m·rT·rd + T·rT + dh·rd) · factor_bytes + 4      (0 when rT·rd = 0)
residual = IntQuantizer(b).stored_bytes(m·T, dh)              (0 when b = 0)
```

The `+ 4` is the float32 `core_scale`. These are the same formulas the encoder
uses, so `Pick.cost_bytes` equals `Payload.bytes_compressed` exactly:

```python
import torch

from kvfold import Jolt

torch.manual_seed(0)
x = torch.randn(4, 64, 32)
jolt = Jolt(ratio=3.0)
cells = jolt.cells({"key": x})
plan = jolt.allocator.optimize(cells, jolt.cost_model(x), jolt.noise(x.shape[-1]))
pick = plan.allocations[0]
payload = jolt.encode_pick(x, "key", pick)
assert payload.bytes_compressed == pick.cost_bytes
print(pick, f"{plan.achieved_ratio:.3f}x")
```

!!! warning "Fixed bug"
    In 0.2 the allocator charged `(bits // 8) · m · T · dh` bytes for the
    residual, which is **zero** for 2- and 4-bit residuals, so plans overshot
    their budgets. The 0.3 model also counts scales and the core scale.

### Candidates

`CandidateGrid.build` enumerates token and feature ranks from `RankGrid`
(every rank up to 32, then geometric steps of 1.125, always including the
maximum) times every allowed width. It drops ranks `PartialTucker` would clamp
(`rd > m·T` or `rT > m·rd`), since they would be charged for factors never
stored, and adds rank `(0, 0)` with every nonzero width: the residual
quantiser alone. Each cell's candidates are then pruned to the Pareto
frontier of (cost, predicted error).

## 4. Error prediction, calibrated on the cell

`Spectrum.from_tensor` measures the energy fraction outside the top `r`
singular vectors of the token and feature unfoldings, `tail_T(r)` and
`tail_d(r)`. The predicted truncation error is
`t(rT, rd) = min(1, tail_T(rT) + tail_d(rd))`.

The residual's noise depends on what is being quantised, so `Jolt.calibrate`
measures it with the real codec on each cell:

- **raw** noise: code `X` itself at each width and cast the decoded tensor
  back to `X`'s dtype, exactly as a rank `(0, 0)` payload decodes. This
  makes it exact for that candidate (truncation fraction `t = 1`) in every
  input precision.
- **residual** noise: code the residual of a pilot truncation at
  `(T/8, dh/2)`. The pilot's fraction is `t(rT, rd)` at the pilot's ranks,
  on the same axis the interpolation below uses. Real residuals are spikier
  than Gaussian data, so a Gaussian calibration would underestimate this
  noise.

`QuantisationNoise.of` interpolates `log ε²(b)` linearly in `t` between the
pilot fraction (residual curve) and `t = 1` (raw curve); below the pilot the
residual curve applies. A candidate's predicted relative squared error is
`t(rT, rd) · ε²(b, t)` with `ε²(0) = 1`.

Allocators minimise `Σ error`, the sum of each cell's *relative* squared
error, so K and V count equally whatever their norms. An earlier version
weighted each error by the cell's energy `‖X‖²`. On Llama-family models,
where the keys' norm far exceeds the values', that gave the values almost no
bytes. TinyLlama's WikiText-2 perplexity at 8x was 1313 with energy weights,
26100 with `√energy` weights, and 18.9 with equal weights (baseline 9.96).
Attention reads K through a softmax and V linearly, so a relative error in
either one matters regardless of its scale.

## 5. Search

The budget is `floor(bytes_original / ratio · (1 + 1e-9))` for the layer's K
and V together.

- **`Bisect`** (default) bisects `log10 λ` over `[-24, 6]` for 80 steps,
  finding the smallest `λ` whose per-cell minimisers of
  `error + λ · cost` fit the budget; then `Allocator.fill` spends the
  leftover bytes on the upgrade with the best error drop per byte,
  repeatedly, until nothing fits.
- **`Greedy`** starts from every cell's cheapest candidate and only runs the
  same fill.

If even the cheapest candidates exceed the budget the allocator raises
`AllocatorNoFeasibleError`.

The allocation is **per layer**: `Jolt.compress` passes one layer's K and V
cells. Nothing shares bytes across layers.

## 6. Encoding against the stored factors

`Jolt.encode_pick`:

1. factorises at the picked ranks in float32, whatever the input dtype. The
   core's leading entry is about `‖X‖` per head, which can exceed float16's
   range;
2. divides the core by `core_scale = max |G|` (float32) and casts core and
   bases to `dtype` (float16 by default), so the stored factors cannot
   overflow;
3. reconstructs `X_hat` from the **stored** (cast) factors (`Jolt.expand`)
   and codes `R = X - X_hat` with the cell's codec, so the residual corrects
   the cast error too.

Decoding (`Jolt.reconstruct`) is the float32 Tucker reconstruction from the
stored factors plus the decoded residual, cast back to the input dtype.

## 7. The closed loop

After encoding, `encode_all` measures the payloads' actual summed relative
squared error. It then re-runs the allocator with
`RankGrid(factored=False)`, i.e. only rank `(0, 0)` candidates. Their
predicted errors are exact, because rank `(0, 0)` uses the raw noise measured
by running the codec on `X` itself. If that residual-only allocation is
better than what was measured, JoLT re-encodes with it and logs the switch at
INFO.

### Rotate or not, per cell

Rotation helps a spiky residual and the values of every model measured, but
it hurts tensors whose channels already have very different, stable scales.
Per-channel scales fit those directly, and rotating mixes the large channels
into the small ones. TinyLlama's keys (RoPE) are the measured case: at 8
bits their error is 0.0063 to 0.0077 unrotated against 0.0069 to 0.0114
rotated. Rotation costs no bytes, only a metadata flag. `Jolt.calibrate`
therefore codes every width both ways, once on `X` and once on the pilot
residual, keeps the lower error, and records the choice in the cell's
`Rotation`. The payload stores it as `residual_rotate`.

Consequently **JoLT is never worse than plain per-channel integer
quantisation at equal bytes**: its rank `(0, 0)` candidates include it, and
the closed loop compares against their exactly measured errors. A plain
quantiser rarely lands on a round ratio: `int4` on fp16 reaches 3.99x, not
4x, because of its scales. So "JoLT at 4x against int4" gives the quantiser
slightly more memory. The reconstruction benchmark therefore also runs JoLT
at each quantiser's exact byte count (rows labelled `jolt=int4`; see
[Measured results](results.md)).

## What is not implemented

- Cross-layer or layer-group allocation (0.2's layer-group option was removed).
- Learned rotations: the rotation is random and seeded, and the only
  data-dependent decision is whether to apply it.
- Fused attention on compressed factors; attention always sees reconstructed
  tensors.
