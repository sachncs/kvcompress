"""Benchmark contract shared by every measurement in :mod:`kvfold.bench`."""

from __future__ import annotations

import abc
import dataclasses
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar

import torch

from kvfold.bench.provenance import Provenance
from kvfold.bench.report import Column, Reporter
from kvfold.bench.sample import KvSample
from kvfold.core import Compressor, Payload

if TYPE_CHECKING:
    from kvfold.bench.plot import Plotter

log = logging.getLogger(__name__)

ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class Contender:
    """A labelled compressor entered into a benchmark.

    Attributes:
        label: name shown in results (e.g. ``jolt@3x``).
        compressor: configured compressor instance.
        target: target compression ratio, or ``None`` for fixed-rate methods.
    """

    label: str
    compressor: Compressor
    target: float | None = None

    @property
    def method(self) -> str:
        """Registered method name of the compressor."""
        return self.compressor.method

    @classmethod
    def at_ratio(cls, method: str, ratio: float, head_dim: int, **options: Any) -> Contender:
        """Configure ``method`` to aim at ``ratio`` where it has a rate knob.

        Methods with a ``ratio`` option receive it directly; methods with a
        ``rank`` option get ``head_dim / ratio``; fixed-rate methods (casts,
        quantisers) ignore ``ratio``.

        Args:
            method: registered method name.
            ratio: target compression ratio.
            head_dim: per-head feature dimension of the data to compress.
            **options: further compressor options.
        """
        fields = Compressor.options(method)
        if "ratio" in fields:
            options.setdefault("ratio", ratio)
        elif "rank" in fields:
            options.setdefault("rank", max(1, round(head_dim / ratio)))
        else:
            return cls(label=method, compressor=Compressor.create(method, **options))
        return cls(
            label=f"{method}@{ratio:g}x",
            compressor=Compressor.create(method, **options),
            target=ratio,
        )

    @classmethod
    def lineup(
        cls, methods: Sequence[str], ratios: Sequence[float], head_dim: int
    ) -> list[Contender]:
        """Return each method at each ratio, dropping duplicate fixed-rate entries."""
        seen: dict[str, Contender] = {}
        for ratio in ratios:
            for method in methods:
                contender = cls.at_ratio(method, ratio, head_dim)
                seen.setdefault(contender.label, contender)
        return list(seen.values())

    def compress(self, sample: KvSample) -> tuple[Payload, Payload]:
        """Compress ``sample``'s key and value."""
        return self.compressor.compress(sample.key, sample.value)


@dataclass(kw_only=True)
class Benchmark(abc.ABC, Generic[ResultT]):
    """A measurement that produces a list of result dataclasses.

    Subclasses implement :meth:`measure`; :meth:`run` wraps it with seeding,
    provenance capture and logging.

    Attributes:
        seed: RNG seed applied before measuring.
        results: results of the most recent :meth:`run`.
        provenance: environment snapshot of the most recent :meth:`run`.
    """

    name: ClassVar[str]
    columns: ClassVar[tuple[Column, ...]]

    seed: int = 0
    results: list[ResultT] = field(default_factory=list, init=False, repr=False)
    provenance: Provenance | None = field(default=None, init=False, repr=False)

    @abc.abstractmethod
    def measure(self) -> list[ResultT]:
        """Perform the measurement and return one result per case."""

    def parameters(self) -> dict[str, Any]:
        """Return the benchmark configuration recorded in its JSON artefact."""
        return {}

    def run(self) -> list[ResultT]:
        """Run the benchmark, record provenance and return its results."""
        log.info("benchmark %s: starting", self.name)
        self.provenance = Provenance.capture(self.seed, benchmark=self.name)
        torch.manual_seed(self.seed)
        self.results = self.measure()
        log.info("benchmark %s: finished %d cases", self.name, len(self.results))
        return self.results

    def ensure_results(self) -> list[ResultT]:
        """Return the stored results, running the benchmark first if needed."""
        if self.provenance is None:
            self.run()
        return self.results

    def to_dict(self) -> dict[str, Any]:
        """Return the benchmark artefact: provenance, parameters and results."""
        results = self.ensure_results()
        provenance = self.provenance.to_dict() if self.provenance is not None else None
        return {
            "benchmark": self.name,
            "provenance": provenance,
            "parameters": self.parameters(),
            "results": [dataclasses.asdict(result) for result in results],  # type: ignore[call-overload]
        }

    def to_json(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` as JSON, creating parent directories.

        Returns:
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        log.info("benchmark %s: wrote %s", self.name, path)
        return path

    def row(self, result: ResultT) -> dict[str, Any]:
        """Return the flat mapping of ``result`` that :meth:`report` tabulates."""
        row: dict[str, Any] = dataclasses.asdict(result)  # type: ignore[call-overload]
        return row

    def report(self, reporter: Reporter) -> None:
        """Write the results as a table."""
        rows = [self.row(result) for result in self.ensure_results()]
        reporter.table(self.name, self.columns, rows)

    def plot(self, plotter: Plotter, path: str | Path) -> bool:
        """Draw the results to ``path``; returns ``False`` if there is no chart.

        The base benchmark has no chart, so ``plotter`` is never consulted.
        """
        del plotter
        log.info("benchmark %s has no chart; not writing %s", self.name, path)
        return False


@dataclass(kw_only=True)
class KvBenchmark(Benchmark[ResultT]):
    """A benchmark that compresses K/V samples with a lineup of contenders.

    Attributes:
        samples: K/V tensors to compress, synthetic or captured from a model.
        contenders: compressors under test.
    """

    default_methods: ClassVar[tuple[str, ...]] = ("jolt", "flash", "low")
    default_ratios: ClassVar[tuple[float, ...]] = (3.0,)

    samples: Sequence[KvSample]
    contenders: Sequence[Contender]

    @classmethod
    def synthetic(cls, *, heads: int, length: int, head_dim: int, seed: int) -> KvSample:
        """Return this benchmark's default synthetic sample."""
        return KvSample.gaussian(heads=heads, length=length, head_dim=head_dim, seed=seed)

    @classmethod
    def standard(
        cls,
        samples: Sequence[KvSample],
        *,
        methods: Sequence[str] | None = None,
        ratios: Sequence[float] | None = None,
        seed: int = 0,
        **options: Any,
    ) -> Self:
        """Build the benchmark with its default method lineup.

        Args:
            samples: K/V tensors to compress; must share a head dimension.
            methods: method names; defaults to :attr:`default_methods`.
            ratios: target ratios; defaults to :attr:`default_ratios`.
            seed: RNG seed.
            **options: further fields of the concrete benchmark.

        Raises:
            ValueError: if ``samples`` is empty or mixes head dimensions.
        """
        head_dims = {sample.head_dim for sample in samples}
        if len(head_dims) != 1:
            raise ValueError(f"samples must share one head_dim; got {sorted(head_dims)}")
        contenders = Contender.lineup(
            methods or cls.default_methods, ratios or cls.default_ratios, head_dims.pop()
        )
        return cls(samples=samples, contenders=contenders, seed=seed, **options)

    def parameters(self) -> dict[str, Any]:
        """Return sample shapes and contender labels."""
        return {
            "samples": {sample.name: list(sample.shape) for sample in self.samples},
            "contenders": [contender.label for contender in self.contenders],
        }
