"""K/V tensors that benchmarks measure: synthetic or captured from a real model."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from safetensors.torch import load_file

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KvSample:
    """One layer's key and value tensors, each shaped ``(heads, T, head_dim)``.

    Attributes:
        name: label used in benchmark results (e.g. ``gpt2/layer5``).
        key: key tensor.
        value: value tensor with the same shape as ``key``.
    """

    name: str
    key: torch.Tensor
    value: torch.Tensor

    tensor_pattern: ClassVar[re.Pattern[str]] = re.compile(r"^layer\.(\d+)\.(key|value)$")

    def __post_init__(self) -> None:
        """Validate that key and value are matching 3-D tensors.

        Raises:
            ValueError: if the shapes differ or are not 3-D.
        """
        if self.key.dim() != 3 or self.key.shape != self.value.shape:
            raise ValueError(
                f"key/value must share a (heads, T, head_dim) shape; "
                f"got {tuple(self.key.shape)} and {tuple(self.value.shape)}"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        """The ``(heads, T, head_dim)`` shape shared by key and value."""
        heads, length, head_dim = self.key.shape
        return int(heads), int(length), int(head_dim)

    @property
    def head_dim(self) -> int:
        """Per-head feature dimension."""
        return self.shape[2]

    @staticmethod
    def tensor_name(layer: int, kind: str) -> str:
        """Return the safetensors entry name for ``layer``'s ``kind`` tensor."""
        return f"layer.{layer}.{kind}"

    @classmethod
    def gaussian(
        cls, *, heads: int = 8, length: int = 1024, head_dim: int = 128, seed: int = 0
    ) -> KvSample:
        """Return i.i.d. standard-normal K/V (a worst case for low-rank methods).

        Args:
            heads: merged head count.
            length: token count.
            head_dim: per-head feature dimension.
            seed: generator seed.
        """
        generator = torch.Generator().manual_seed(seed)
        shape = (heads, length, head_dim)
        return cls(
            name="gaussian",
            key=torch.randn(shape, generator=generator),
            value=torch.randn(shape, generator=generator),
        )

    @classmethod
    def spectral(
        cls,
        *,
        heads: int = 8,
        length: int = 1024,
        head_dim: int = 128,
        key_ranks: tuple[int, int] = (228, 101),
        value_ranks: tuple[int, int] = (563, 126),
        seed: int = 0,
    ) -> KvSample:
        """Return K/V whose mode spectra mimic Mistral-7B layer 15 (paper Table 2).

        The default ``(token, feature)`` ranks are the paper's ranks at 10%
        error. The core has ``1/i`` decay on both modes so high-index
        components carry little energy.

        Args:
            heads: merged head count.
            length: token count.
            head_dim: per-head feature dimension.
            key_ranks: ``(token, feature)`` ranks of the key tensor.
            value_ranks: ``(token, feature)`` ranks of the value tensor.
            seed: generator seed.
        """
        generator = torch.Generator().manual_seed(seed)
        key = cls.low_rank(generator, heads, length, head_dim, key_ranks)
        value = cls.low_rank(generator, heads, length, head_dim, value_ranks)
        return cls(name="spectral", key=key, value=value)

    @staticmethod
    def low_rank(
        generator: torch.Generator,
        heads: int,
        length: int,
        head_dim: int,
        ranks: tuple[int, int],
    ) -> torch.Tensor:
        """Sample a Tucker tensor with ``1/i`` core decay and O(1) Frobenius norm."""
        rank_t, rank_d = min(ranks[0], length), min(ranks[1], head_dim)
        token_basis = torch.randn(length, rank_t, generator=generator) / length**0.5
        feature_basis = torch.randn(head_dim, rank_d, generator=generator) / head_dim**0.5
        decay_t = 1.0 / torch.arange(1, rank_t + 1, dtype=torch.float32)
        decay_d = 1.0 / torch.arange(1, rank_d + 1, dtype=torch.float32)
        core = torch.randn(heads, rank_t, rank_d, generator=generator)
        core = core * decay_t[None, :, None] * decay_d[None, None, :]
        return torch.einsum("har,ta,dr->htd", core, token_basis, feature_basis)

    @classmethod
    def load(cls, path: str | Path, *, dtype: torch.dtype | None = None) -> list[KvSample]:
        """Load every layer from a safetensors file written by :class:`KvCapture`.

        Args:
            path: ``.safetensors`` file with ``layer.{i}.key``/``layer.{i}.value`` entries.
            dtype: cast tensors to this dtype; ``None`` keeps the stored dtype.

        Returns:
            One sample per layer, ordered by layer index.

        Raises:
            ValueError: if the file has no layer entries or a layer is incomplete.
        """
        path = Path(path)
        tensors = load_file(str(path))
        layers: dict[int, dict[str, torch.Tensor]] = {}
        for name, tensor in tensors.items():
            match = cls.tensor_pattern.match(name)
            if match is None:
                continue
            layers.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
        if not layers:
            raise ValueError(f"{path} contains no layer.<i>.key/value tensors")
        samples = []
        for layer in sorted(layers):
            pair = layers[layer]
            if set(pair) != {"key", "value"}:
                raise ValueError(f"{path}: layer {layer} is missing a key or value tensor")
            key, value = pair["key"], pair["value"]
            if dtype is not None:
                key, value = key.to(dtype), value.to(dtype)
            samples.append(cls(name=f"{path.stem}/layer{layer}", key=key, value=value))
        log.info("loaded %d K/V layers from %s", len(samples), path)
        return samples
