r"""Regenerate the captured K/V fixtures in ``tests/fixtures/kv/`` from cached models.

``gpt2.safetensors`` (layers 0, 5, 11) and ``tinyllama.safetensors``
(TinyLlama 1.1B Chat v1.0, layers 0, 10, 21), 256 tokens each, with JSON
provenance next to them. Both models must already be in the local Hugging
Face cache.

Usage::

    HF_HUB_OFFLINE=1 uv run --frozen --with sentencepiece --with protobuf \
        python scripts/capture_kv_fixtures.py
"""

from pathlib import Path

from kvfold.bench.capture import KvCapture

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "kv"
MODELS = {
    "gpt2": ("gpt2", (0, 5, 11)),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", (0, 10, 21)),
}

if __name__ == "__main__":
    for name, (model_id, layers) in MODELS.items():
        capture = KvCapture.from_pretrained(model_id, layers=layers, max_tokens=256)
        capture.capture().save(FIXTURES / f"{name}.safetensors")
