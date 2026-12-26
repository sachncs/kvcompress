"""Rate-distortion contract of the public compressors.

These tests pin the behaviour a user relies on, independent of internals:

* the requested ratio is honoured for K and V together (never exceeded,
  and not wasted);
* error does not fall as compression rises;
* at equal or fewer bytes, JoLT is at least as accurate as every quantisation
  and low-rank baseline;
* ``Compressor.decode`` reproduces ``restore`` from the payload alone.

They run on synthetic tensors and on every captured cache in
``tests/fixtures/kv`` (GPT-2 and TinyLlama, see
``scripts/capture_kv_fixtures.py``). TinyLlama keys carry RoPE, whose
per-channel scales make rotation before quantising lose to plain integer
quantisation; JoLT must still not lose at equal bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from kvfold.core import Compressor

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "kv"
RATIOS = (2.0, 4.0, 8.0)


@dataclass(frozen=True)
class Outcome:
    """Joint K/V compression result.

    Attributes:
        ratio: ``Σ bytes_original / Σ bytes_compressed`` over K and V.
        error: root mean of the K and V squared relative errors, the
            quantity JoLT's allocator minimises (each tensor counts equally).
    """

    ratio: float
    error: float

    @classmethod
    def measure(cls, compressor: Compressor, key: torch.Tensor, value: torch.Tensor) -> Outcome:
        """Compress, restore and score ``(key, value)``."""
        key_payload, value_payload = compressor.compress(key, value)
        key_hat, value_hat = compressor.restore(key_payload, value_payload)
        original = key_payload.bytes_original + value_payload.bytes_original
        compressed = key_payload.bytes_compressed + value_payload.bytes_compressed
        squared = [
            float((x.double() - x_hat.double()).square().sum() / x.double().square().sum())
            for x, x_hat in ((key, key_hat), (value, value_hat))
        ]
        return cls(ratio=original / compressed, error=(sum(squared) / 2) ** 0.5)


class Inputs:
    """Named ``(key, value)`` pairs the contract is checked on."""

    @staticmethod
    def synthetic() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Gaussian and low-rank-plus-noise caches, fp16, shape ``(8, 256, 64)``."""
        generator = torch.Generator().manual_seed(0)
        pairs = {}
        for name, rank in (("gaussian", None), ("lowrank", 8)):
            sides = []
            for _ in range(2):
                if rank is None:
                    x = torch.randn(8, 256, 64, generator=generator)
                else:
                    tokens = torch.randn(8, 256, rank, generator=generator)
                    features = torch.randn(8, rank, 64, generator=generator)
                    noise = torch.randn(8, 256, 64, generator=generator)
                    x = tokens @ features / rank**0.5 + 0.05 * noise
                sides.append(x.half())
            pairs[name] = (sides[0], sides[1])
        return pairs

    @staticmethod
    def captured() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Real layers from every captured fixture, named ``<model>-layer<n>``."""
        from safetensors.torch import load_file

        pairs = {}
        for path in sorted(FIXTURES.glob("*.safetensors")):
            tensors = load_file(str(path))
            layers = sorted({name.split(".")[1] for name in tensors if name.startswith("layer.")})
            for layer in layers:
                pairs[f"{path.stem}-layer{layer}"] = (
                    tensors[f"layer.{layer}.key"],
                    tensors[f"layer.{layer}.value"],
                )
        return pairs

    @classmethod
    def all(cls) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Synthetic plus real inputs."""
        return {**cls.synthetic(), **cls.captured()}


INPUTS = Inputs.all()


@pytest.fixture(params=sorted(INPUTS), scope="module")
def pair(request: pytest.FixtureRequest) -> tuple[torch.Tensor, torch.Tensor]:
    """One named ``(key, value)`` pair."""
    return INPUTS[request.param]


@pytest.mark.parametrize("method", ["jolt", "flash"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_requested_ratio_is_met_without_waste(
    pair: tuple[torch.Tensor, torch.Tensor], method: str, ratio: float
) -> None:
    """Joint ratio lands in ``[ratio, 1.05 · ratio]``.

    The lower bound is the byte budget; the 5% upper slack is the discreteness
    of the rank grid, measured at < 2.5% on GPT-2.
    """
    outcome = Outcome.measure(Compressor.create(method, ratio=ratio), *pair)
    assert outcome.ratio >= ratio * 0.999
    assert outcome.ratio <= ratio * 1.05


@pytest.mark.parametrize("method", ["jolt", "flash"])
def test_error_does_not_fall_as_compression_rises(
    pair: tuple[torch.Tensor, torch.Tensor], method: str
) -> None:
    """Doubling the ratio never makes the reconstruction better."""
    errors = [
        Outcome.measure(Compressor.create(method, ratio=ratio), *pair).error
        for ratio in (*RATIOS, 16.0)
    ]
    assert errors == sorted(errors)


@pytest.mark.parametrize(
    ("baseline", "options"),
    [
        ("int8", {}),
        ("fp8", {}),
        ("int4", {}),
        ("int2", {}),
        ("low", {"ratio": 4.0}),
        ("low", {"ratio": 8.0}),
    ],
)
def test_jolt_dominates_baselines_at_equal_bytes(
    pair: tuple[torch.Tensor, torch.Tensor], baseline: str, options: dict[str, float]
) -> None:
    """JoLT given the baseline's ratio is at least as accurate (2% slack for rounding).

    Both sides store sinks compressed: exact sink rows trade Frobenius error
    for perplexity, which this contract does not measure.
    """
    reference = Outcome.measure(Compressor.create(baseline, sinks=None, **options), *pair)
    jolt = Outcome.measure(Compressor.create("jolt", ratio=reference.ratio, sinks=None), *pair)
    assert jolt.ratio >= reference.ratio * 0.999
    assert jolt.error <= reference.error * 1.02


@pytest.mark.parametrize("method", sorted(Compressor.available()))
def test_decode_matches_restore(pair: tuple[torch.Tensor, torch.Tensor], method: str) -> None:
    """The payload alone is enough to reconstruct, bit for bit."""
    compressor = Compressor.create(method)
    key_payload, value_payload = compressor.compress(*pair)
    key_hat, value_hat = compressor.restore(key_payload, value_payload)
    assert torch.equal(Compressor.decode(key_payload), key_hat)
    assert torch.equal(Compressor.decode(value_payload), value_hat)
    assert key_hat.dtype == pair[0].dtype
    assert key_hat.shape == pair[0].shape
