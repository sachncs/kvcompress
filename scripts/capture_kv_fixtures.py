"""Regenerate ``tests/fixtures/kv/gpt2.safetensors`` from the cached ``gpt2`` model.

Usage::

    HF_HUB_OFFLINE=1 uv run --frozen python scripts/capture_kv_fixtures.py
"""

from pathlib import Path

from kvfold.bench.capture import KvCapture

if __name__ == "__main__":
    KvCapture.from_pretrained("gpt2", layers=(0, 5, 11), max_tokens=256).capture().save(
        Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "kv" / "gpt2.safetensors"
    )
