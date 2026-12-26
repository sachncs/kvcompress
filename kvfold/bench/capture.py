"""Capture real per-layer K/V tensors from a Hugging Face causal LM.

Captured tensors are written to safetensors (``layer.{i}.key`` and
``layer.{i}.value``, each ``(heads, T, head_dim)``) with a JSON provenance
sidecar, and read back by :meth:`kvfold.bench.sample.KvSample.load`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import torch
from safetensors.torch import save_file

from kvfold.bench.sample import KvSample

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KvSnapshot:
    """Captured K/V tensors and the provenance needed to regenerate them.

    Attributes:
        tensors: ``layer.{i}.key`` / ``layer.{i}.value`` to ``(heads, T, head_dim)`` tensor.
        provenance: model id, revision, prompt, seed and library versions.
    """

    tensors: dict[str, torch.Tensor]
    provenance: dict[str, Any]

    @staticmethod
    def sidecar(path: str | Path) -> Path:
        """Return the JSON sidecar path for a ``.safetensors`` file."""
        return Path(path).with_suffix(".json")

    def save(self, path: str | Path) -> Path:
        """Write the tensors and the JSON sidecar next to them.

        Args:
            path: destination ``.safetensors`` file.

        Returns:
            The safetensors path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        contiguous = {name: tensor.contiguous() for name, tensor in self.tensors.items()}
        save_file(contiguous, str(path), metadata={"model_id": str(self.provenance["model_id"])})
        self.sidecar(path).write_text(
            json.dumps(self.provenance, indent=2) + "\n", encoding="utf-8"
        )
        log.info("wrote %d tensors to %s", len(contiguous), path)
        return path

    def samples(self, *, dtype: torch.dtype | None = None) -> list[KvSample]:
        """Return the snapshot as one :class:`KvSample` per layer."""
        layers = self.provenance["layers"]
        model_id = str(self.provenance["model_id"])
        result = []
        for layer in layers:
            key = self.tensors[KvSample.tensor_name(layer, "key")]
            value = self.tensors[KvSample.tensor_name(layer, "value")]
            if dtype is not None:
                key, value = key.to(dtype), value.to(dtype)
            result.append(KvSample(name=f"{model_id}/layer{layer}", key=key, value=value))
        return result


@dataclass
class KvCapture:
    """Runs a causal LM on a prompt and collects its per-layer K/V cache.

    Attributes:
        model: a causal LM whose forward accepts ``use_cache=True`` and returns
            ``past_key_values``.
        tokenizer: tokenizer matching ``model``.
        model_id: identifier recorded in the provenance.
        revision: model revision or commit hash, if known.
        layers: layer indices to keep; ``None`` keeps every layer.
        max_tokens: truncate the token axis to this length; ``None`` keeps all.
        dtype: storage dtype of the captured tensors.
        seed: RNG seed set before the forward pass.
    """

    default_prompt: ClassVar[str] = (
        "It was the best of times, it was the worst of times, it was the age of "
        "wisdom, it was the age of foolishness, it was the epoch of belief, it was "
        "the epoch of incredulity, it was the season of Light, it was the season of "
        "Darkness, it was the spring of hope, it was the winter of despair, we had "
        "everything before us, we had nothing before us, we were all going direct to "
        "Heaven, we were all going direct the other way--in short, the period was so "
        "far like the present period, that some of its noisiest authorities insisted "
        "on its being received, for good or for evil, in the superlative degree of "
        "comparison only. There were a king with a large jaw and a queen with a plain "
        "face, on the throne of England; there were a king with a large jaw and a "
        "queen with a fair face, on the throne of France. In both countries it was "
        "clearer than crystal to the lords of the State preserves of loaves and "
        "fishes, that things in general were settled for ever. It was the year of Our "
        "Lord one thousand seven hundred and seventy-five. Spiritual revelations were "
        "conceded to England at that favoured period, as at this. Mrs. Southcott had "
        "recently attained her five-and-twentieth blessed birthday, of whom a "
        "prophetic private in the Life Guards had heralded the sublime appearance by "
        "announcing that arrangements were made for the swallowing up of London and "
        "Westminster."
    )
    prompt_source: ClassVar[str] = "Charles Dickens, A Tale of Two Cities (1859), Book 1, Ch. 1"

    model: Any
    tokenizer: Any
    model_id: str
    revision: str | None = None
    layers: Sequence[int] | None = None
    max_tokens: int | None = None
    dtype: torch.dtype = torch.float16
    seed: int = 0
    device: str = field(default="cpu")

    @classmethod
    def from_pretrained(
        cls, model_id: str, *, revision: str | None = None, **options: Any
    ) -> KvCapture:
        """Load ``model_id`` and its tokenizer with Transformers.

        Args:
            model_id: Hugging Face model id or local path.
            revision: model revision to load; recorded in the provenance.
            **options: further :class:`KvCapture` fields.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
        model.eval()
        commit = getattr(model.config, "_commit_hash", None)
        return cls(
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            revision=commit or revision,
            **options,
        )

    @staticmethod
    def layer_pairs(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return ``(key, value)`` per layer from a Transformers cache or legacy tuple."""
        if hasattr(cache, "layers"):
            return [(layer.keys, layer.values) for layer in cache.layers]
        return [(pair[0], pair[1]) for pair in cache]

    def capture(self, prompt: str | None = None) -> KvSnapshot:
        """Run the model on ``prompt`` and return the selected layers' K/V.

        Args:
            prompt: input text; defaults to :attr:`default_prompt`.

        Returns:
            The captured tensors with their provenance.

        Raises:
            ValueError: if a requested layer does not exist.
        """
        text = self.default_prompt if prompt is None else prompt
        torch.manual_seed(self.seed)
        input_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        if self.max_tokens is not None:
            input_ids = input_ids[:, : self.max_tokens]
        with torch.no_grad():
            output = self.model(input_ids, use_cache=True)
        pairs = self.layer_pairs(output.past_key_values)
        layers = list(range(len(pairs))) if self.layers is None else list(self.layers)
        missing = [layer for layer in layers if not 0 <= layer < len(pairs)]
        if missing:
            raise ValueError(f"layers {missing} out of range for {len(pairs)}-layer model")
        tensors: dict[str, torch.Tensor] = {}
        for layer in layers:
            key, value = pairs[layer]
            tensors[KvSample.tensor_name(layer, "key")] = key[0].to("cpu", self.dtype)
            tensors[KvSample.tensor_name(layer, "value")] = value[0].to("cpu", self.dtype)
        heads, length, head_dim = tensors[KvSample.tensor_name(layers[0], "key")].shape
        provenance = {
            "model_id": self.model_id,
            "revision": self.revision,
            "prompt": text,
            "prompt_source": self.prompt_source if prompt is None else None,
            "tokens": int(length),
            "layers": layers,
            "shape": [int(heads), int(length), int(head_dim)],
            "dtype": str(self.dtype).removeprefix("torch."),
            "seed": self.seed,
            "torch": torch.__version__,
            "transformers": self.transformers_version(),
        }
        log.info("captured %d layers of %s at T=%d", len(layers), self.model_id, length)
        return KvSnapshot(tensors=tensors, provenance=provenance)

    @staticmethod
    def transformers_version() -> str | None:
        """Return the installed Transformers version, if any."""
        try:
            import transformers
        except ImportError:
            log.debug("transformers is not installed; provenance omits its version")
            return None
        return str(transformers.__version__)
