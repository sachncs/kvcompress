"""Compression algorithms and supporting linear algebra.

Importing this package defines, and therefore registers, every built-in
compressor; :meth:`Compressor.available` lists them afterwards.
"""

from __future__ import annotations

from kvfold.core.base import FORMAT_VERSION, Compressor, Family, Payload, Stats
from kvfold.core.budget import (
    Allocator,
    Bisect,
    Cell,
    CostModel,
    Greedy,
    Pick,
    Plan,
    QuantisationNoise,
    Spectrum,
)
from kvfold.core.flash import Flash
from kvfold.core.float8 import Float8, Float8Format
from kvfold.core.float_cast import Bf16, FloatCast, Fp16
from kvfold.core.identity import Pass
from kvfold.core.int_quant import Int2, Int4, Int8, IntQuant
from kvfold.core.jolt import Jolt
from kvfold.core.low import Low
from kvfold.core.quant import BitPacker, IntQuantizer, QuantizedTensor, ScaleLayout
from kvfold.core.residual import ResidualCodec
from kvfold.core.svd import Decomposer, Decomposition, Exact, Randomized
from kvfold.core.tucker import ModeUnfolding, PartialTucker, Tucker

__all__ = [
    "FORMAT_VERSION",
    "Allocator",
    "Bf16",
    "Bisect",
    "BitPacker",
    "Cell",
    "Compressor",
    "CostModel",
    "Decomposer",
    "Decomposition",
    "Exact",
    "Family",
    "Flash",
    "Float8",
    "Float8Format",
    "FloatCast",
    "Fp16",
    "Greedy",
    "Int2",
    "Int4",
    "Int8",
    "IntQuant",
    "IntQuantizer",
    "Jolt",
    "Low",
    "ModeUnfolding",
    "PartialTucker",
    "Pass",
    "Payload",
    "Pick",
    "Plan",
    "QuantisationNoise",
    "QuantizedTensor",
    "Randomized",
    "ResidualCodec",
    "ScaleLayout",
    "Spectrum",
    "Stats",
    "Tucker",
]
