"""Golden snapshots of every registered compressor on fixed inputs.

Each snapshot pins, per method, input and ``kind``, the payload's
``bytes_compressed`` exactly and a reconstruction checksum (sum and sum of
squares, rounded to six significant digits). Checksums are compared with a
tolerance rather than as bit hashes so the suite survives BLAS/LAPACK
differences across platforms while still catching any change in what a method
stores or how it decodes.

Regenerate ``tests/fixtures/golden.json`` after an intentional change with::

    KVFOLD_UPDATE_GOLDEN=1 uv run --frozen python -m pytest tests/unit/core/golden_test.py
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from kvfold.core import Compressor

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
GOLDEN = FIXTURES / "golden.json"
UPDATE = os.environ.get("KVFOLD_UPDATE_GOLDEN") == "1"
METHODS = Compressor.available()


class Inputs:
    """The fixed key/value pairs every method is snapshotted on."""

    @staticmethod
    def seeded() -> tuple[torch.Tensor, torch.Tensor]:
        """Seeded Gaussian ``(2, 16, 8)`` float32 key/value pair."""
        generator = torch.Generator().manual_seed(1234)
        return (
            torch.randn(2, 16, 8, generator=generator),
            torch.randn(2, 16, 8, generator=generator),
        )

    @staticmethod
    def gpt2() -> tuple[torch.Tensor, torch.Tensor]:
        """Layer 5 of the captured GPT-2 cache, ``(12, 256, 64)`` float16."""
        tensors = load_file(str(FIXTURES / "kv" / "gpt2.safetensors"))
        return tensors["layer.5.key"], tensors["layer.5.value"]


INPUTS: dict[str, Callable[[], tuple[torch.Tensor, torch.Tensor]]] = {
    "seeded_2x16x8_f32": Inputs.seeded,
    "gpt2_layer5_f16": Inputs.gpt2,
}


class Snapshot:
    """Compute, store and compare golden records."""

    @staticmethod
    def significant(value: float, digits: int = 6) -> float:
        """Round ``value`` to ``digits`` significant digits."""
        return float(f"{value:.{digits - 1}e}")

    @classmethod
    def record(cls, method: str, source: str) -> dict[str, dict[str, Any]]:
        """Compress ``source`` with ``method`` and summarise both payloads."""
        key, value = INPUTS[source]()
        compressor = Compressor.create(method)
        payloads = compressor.compress(key, value)
        restored = compressor.restore(*payloads)
        summary: dict[str, dict[str, Any]] = {}
        for kind, payload, output in zip(("key", "value"), payloads, restored, strict=True):
            wide = output.double()
            summary[kind] = {
                "bytes_compressed": payload.bytes_compressed,
                "sum": cls.significant(float(wide.sum())),
                "sum_sq": cls.significant(float(wide.square().sum())),
                "sum_abs": cls.significant(float(wide.abs().sum())),
            }
        return summary

    @staticmethod
    def load() -> dict[str, Any]:
        """Return the stored snapshots (empty when the file does not exist yet)."""
        if not GOLDEN.exists():
            return {}
        data: dict[str, Any] = json.loads(GOLDEN.read_text())
        return data

    @classmethod
    def save(cls, method: str, source: str, entry: dict[str, dict[str, Any]]) -> None:
        """Write ``entry`` into the golden file, keeping keys sorted."""
        data = cls.load()
        data.setdefault(method, {})[source] = entry
        ordered = {name: dict(sorted(data[name].items())) for name in sorted(data)}
        GOLDEN.write_text(json.dumps(ordered, indent=2) + "\n")


@pytest.mark.parametrize("source", sorted(INPUTS))
@pytest.mark.parametrize("method", METHODS)
def test_matches_golden_snapshot(method: str, source: str) -> None:
    actual = Snapshot.record(method, source)
    if UPDATE:
        Snapshot.save(method, source, actual)
        return
    expected = Snapshot.load().get(method, {}).get(source)
    assert expected is not None, (
        f"no golden snapshot for {method}/{source}; regenerate with KVFOLD_UPDATE_GOLDEN=1"
    )
    for kind in ("key", "value"):
        want, got = expected[kind], actual[kind]
        assert got["bytes_compressed"] == want["bytes_compressed"], (method, source, kind)
        # The signed sum cancels towards zero, so its tolerance scales with the
        # L1 mass rather than with the sum itself.
        assert math.isclose(got["sum"], want["sum"], rel_tol=5e-5, abs_tol=5e-5 * want["sum_abs"])
        assert math.isclose(got["sum_sq"], want["sum_sq"], rel_tol=5e-5)
        assert math.isclose(got["sum_abs"], want["sum_abs"], rel_tol=5e-5)


@pytest.mark.skipif(UPDATE, reason="the snapshot file is being regenerated")
def test_golden_file_covers_exactly_the_registered_methods() -> None:
    data = Snapshot.load()
    assert sorted(data) == sorted(METHODS)
    for method, entries in data.items():
        assert sorted(entries) == sorted(INPUTS), method
