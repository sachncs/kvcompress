"""Attention-sink tokens, stored exactly beside a compressed payload.

A few tokens per layer receive a large share of attention while carrying a
value vector far smaller than the rest: the first token of a sequence, and
often delimiters such as a heading's ``=``. Every quantiser and low-rank code
gives such a token an error larger than the token itself, and because
attention concentrates on it that error dominates the layer's output. On
TinyLlama 1.1B, int2 reaches WikiText-2 perplexity 708 with sinks compressed
and 12.0 with them stored exactly (``docs/research/sinks.md``).

Sinks are found from the values alone, so no queries are needed at encode
time: a token is a sink when its value norm in some head is below
``threshold`` times that head's median value norm. Some heads have many small
values (a bimodal norm distribution), so at most :attr:`Sinks.limit` of the
tokens are kept, the smallest first; that bounds the bytes sinks can take.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import torch

if TYPE_CHECKING:
    from kvfold.core.base import Payload

__all__ = ["Budget", "Sinks"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Budget:
    """Bytes of a key/value pair, and how many of them sinks already use.

    Rate-flexible compressors aim their remaining tokens at the ratio that
    makes the whole pair, sinks included, meet the requested ratio.

    Attributes:
        original: uncompressed bytes of the full key and value tensors.
        reserved: bytes the exact sink rows and their index occupy.
    """

    original: int = 0
    reserved: int = 0

    def ratio(self, target: float, rest: int) -> float:
        """Ratio for ``rest`` uncompressed bytes so the total meets ``target``.

        Args:
            target: requested ratio for the whole pair.
            rest: uncompressed bytes of the tokens that are not sinks.

        Returns:
            ``target`` when nothing is reserved; otherwise the stricter ratio
            the remaining tokens need. When the sinks alone exceed the budget,
            ``target`` is returned and the pair lands above its budget.
        """
        if self.reserved == 0:
            return target
        available = self.original / target - self.reserved
        if available <= 0:
            log.warning(
                "sinks use %d of %d budget bytes; compressing the rest at %.3fx",
                self.reserved,
                int(self.original / target),
                target,
            )
            return target
        return max(target, rest / available)


@dataclass(frozen=True)
class Sinks:
    """Token positions of one key/value pair that are stored exactly.

    Attributes:
        index: sorted token positions, shape ``(n,)``.
    """

    index: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    prefix: ClassVar[str] = "sink_"
    limit: ClassVar[float] = 0.02
    """Largest fraction of a layer's tokens kept as sinks (rounded up)."""

    @classmethod
    def find(cls, value: torch.Tensor, threshold: float | None) -> Sinks:
        """Find tokens whose value norm in some head is below ``threshold`` x the median.

        Args:
            value: value tensor of shape ``(m, T, dh)``.
            threshold: fraction of the per-head median value norm; ``None``
                finds none.

        Returns:
            The sinks: at most ``ceil(limit * T)`` tokens, those whose
            smallest norm ratio across heads is lowest.
        """
        if threshold is None:
            return cls()
        norms = value.to(torch.float32).norm(dim=-1)
        median = norms.median(dim=-1, keepdim=True).values
        ratio = torch.where(median > 0, norms / median, torch.inf)
        score = ratio.min(dim=0).values
        candidates = score.argsort()[: math.ceil(cls.limit * score.numel())]
        index = candidates[score[candidates] < threshold].sort().values
        if index.numel():
            log.debug("sinks at tokens %s of %d", index.tolist(), int(value.shape[1]))
        return cls(index)

    @property
    def count(self) -> int:
        """Number of sink tokens."""
        return int(self.index.numel())

    def keep(self, tokens: int, device: torch.device) -> torch.Tensor:
        """Boolean mask over ``tokens`` positions that is ``False`` at the sinks."""
        mask = torch.ones(tokens, dtype=torch.bool, device=device)
        mask[self.index.to(device)] = False
        return mask

    def rest(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` without the sink tokens, shape ``(m, T - n, dh)``."""
        if self.count == 0:
            return x
        return x[:, self.keep(int(x.shape[1]), x.device)].contiguous()

    def bytes(self, x: torch.Tensor) -> int:
        """Bytes the sink rows of ``x`` and their index occupy."""
        if self.count == 0:
            return 0
        rows = self.count * int(x.shape[0]) * int(x.shape[2]) * x.element_size()
        return rows + self.count * torch.int32.itemsize

    def attach(self, payload: Payload, x: torch.Tensor) -> Payload:
        """Return ``payload`` for the full ``x``, carrying its sink rows exactly."""
        if self.count == 0:
            return payload
        index = self.index.to(x.device)
        data = {
            **payload.data,
            f"{self.prefix}index": index.to(torch.int32),
            f"{self.prefix}rows": x[:, index].contiguous(),
        }
        whole = dataclasses.replace(payload, shape=tuple(x.shape), data=data)
        whole.stats = dataclasses.replace(
            payload.stats,
            bytes_original=whole.bytes_original,
            bytes_compressed=whole.bytes_compressed,
        )
        return whole

    @classmethod
    def detach(cls, payload: Payload) -> tuple[Payload, Sinks, torch.Tensor | None]:
        """Split a payload into the compressed part, its sinks and their rows.

        Returns:
            The payload of the non-sink tokens, the sinks, and the exact rows
            (``None`` when the payload has no sinks).
        """
        index = payload.data.get(f"{cls.prefix}index")
        if index is None:
            return payload, cls(), None
        rows = payload.data[f"{cls.prefix}rows"]
        data = {
            name: tensor for name, tensor in payload.data.items() if not name.startswith(cls.prefix)
        }
        heads, tokens, features = (int(size) for size in payload.shape)
        inner = dataclasses.replace(
            payload, shape=(heads, tokens - int(index.numel()), features), data=data
        )
        return inner, cls(index.to(torch.long)), rows

    def merge(self, rest: torch.Tensor, rows: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Scatter the decoded non-sink tokens and the exact sink rows into ``shape``."""
        whole = rest.new_empty(shape)
        keep = self.keep(int(shape[1]), rest.device)
        whole[:, keep] = rest
        whole[:, self.index.to(rest.device)] = rows.to(device=rest.device, dtype=rest.dtype)
        return whole
