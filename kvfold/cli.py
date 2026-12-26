"""kvfold command-line interface.

Commands:

* ``kvfold version`` — print the installed version.
* ``kvfold validate`` — round-trip synthetic K/V and, unless ``--skip-hf``,
  generate with GPT-2 under compression.
* ``kvfold benchmark`` — memory, speed and reconstruction benchmarks on
  synthetic or captured K/V.
* ``kvfold perplexity`` — paper Table 1 perplexity sweep.
* ``kvfold profile`` — generate with compression and report throughput and stats.
* ``kvfold compress`` — generate from one prompt with compression enabled.
* ``kvfold capture`` — save a model's per-layer K/V to safetensors.

``--log-level`` (before the command) configures logging; this is the only
place kvfold configures logging handlers.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import typer

from kvfold import __version__
from kvfold.api import Compression, TargetMemory
from kvfold.bench.base import KvBenchmark
from kvfold.bench.capture import KvCapture
from kvfold.bench.memory import MemoryBenchmark
from kvfold.bench.plot import Plotter
from kvfold.bench.reconstruction import ReconstructionBenchmark
from kvfold.bench.report import Column, Reporter
from kvfold.bench.sample import KvSample
from kvfold.bench.speed import SpeedBenchmark, Timer
from kvfold.core import Compressor

log = logging.getLogger(__name__)


class Cli:
    """Typer commands bound to a shared :class:`Reporter`.

    Args:
        reporter: destination of tables; defaults to standard output.

    Attributes:
        app: the Typer application with every command registered.
    """

    suites: tuple[type[KvBenchmark[Any]], ...] = (
        MemoryBenchmark,
        SpeedBenchmark,
        ReconstructionBenchmark,
    )
    methods_help = "compression method: " + ", ".join(Compressor.available())

    def __init__(self, reporter: Reporter | None = None) -> None:
        """Build the Typer app and register the bound commands."""
        self.reporter = reporter or Reporter()
        self.app = typer.Typer(
            help="kvfold — KV cache compression for decoder-only LLMs",
            no_args_is_help=True,
        )
        self.app.callback()(self.configure)
        for command in (
            self.version,
            self.validate,
            self.benchmark,
            self.perplexity,
            self.profile,
            self.compress,
            self.capture,
        ):
            self.app.command()(command)

    def configure(
        self,
        log_level: str = typer.Option(
            "WARNING", "--log-level", help="DEBUG, INFO, WARNING, ERROR or CRITICAL"
        ),
    ) -> None:
        """Configure logging for every command."""
        level = logging.getLevelName(log_level.upper())
        if not isinstance(level, int):
            raise typer.BadParameter(f"unknown log level {log_level!r}")
        logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", force=True)

    def version(self) -> None:
        """Print the kvfold version."""
        typer.echo(__version__)

    def validate(
        self,
        skip_hf: bool = typer.Option(False, help="Skip the Hugging Face smoke test"),
        model: str = typer.Option("gpt2", help="HF model id for the smoke test"),
    ) -> None:
        """Round-trip synthetic K/V and optionally generate with a small model."""
        typer.echo(f"kvfold {__version__}")
        sample = KvSample.gaussian(heads=4, length=32, head_dim=16)
        for method in ("jolt", "flash"):
            compressor = Compressor.create(method, ratio=2.0)
            key_hat, _ = compressor.restore(*compressor.compress(sample.key, sample.value))
            error = ReconstructionBenchmark.relative_error(sample.key, key_hat)
            typer.echo(f"  {method} round-trip rel error: {error:.4f}")
            if error > 1.0:
                typer.echo("  FAIL")
                raise typer.Exit(code=1)
        if not skip_hf:
            text, _ = self.generate(model, "Hello", 5, "flash", ratio=2.0)
            typer.echo(f"  HF smoke test: {text}")
        typer.echo("kvfold validate: OK")

    def benchmark(
        self,
        suite: str = typer.Option("all", help="all, memory, speed or reconstruction"),
        kv: Path | None = typer.Option(
            None, help="safetensors K/V from `kvfold capture`; synthetic when omitted"
        ),
        methods: list[str] | None = typer.Option(None, "--method", help="repeatable"),
        ratios: list[float] | None = typer.Option(None, "--ratio", help="repeatable"),
        heads: int = typer.Option(8, help="synthetic head count"),
        length: int = typer.Option(1024, help="synthetic token count"),
        head_dim: int = typer.Option(128, help="synthetic head dimension"),
        warmup: int = typer.Option(1, help="speed warm-up calls"),
        iterations: int = typer.Option(5, help="speed timed calls"),
        seed: int = typer.Option(0, help="RNG seed"),
        output_dir: Path | None = typer.Option(None, help="write <suite>.json here"),
        plot: bool = typer.Option(False, help="also write <suite>.png (needs matplotlib)"),
    ) -> None:
        """Run the memory, speed and reconstruction benchmarks."""
        chosen = [cls for cls in self.suites if suite in ("all", cls.name)]
        if not chosen:
            names = ", ".join(cls.name for cls in self.suites)
            raise typer.BadParameter(f"unknown suite {suite!r}; choose all, {names}")
        loaded = KvSample.load(kv) if kv is not None else None
        for cls in chosen:
            samples = loaded or [
                cls.synthetic(heads=heads, length=length, head_dim=head_dim, seed=seed)
            ]
            options: dict[str, Any] = {}
            if cls is SpeedBenchmark:
                options["timer"] = Timer(warmup=warmup, iterations=iterations)
            bench = cls.standard(samples, methods=methods, ratios=ratios, seed=seed, **options)
            bench.run()
            bench.report(self.reporter)
            if output_dir is not None:
                bench.to_json(output_dir / f"{cls.name}.json")
                if plot:
                    bench.plot(Plotter(), output_dir / f"{cls.name}.png")

    def perplexity(
        self,
        model: str = typer.Option("gpt2", help="HF model id"),
        method: str = typer.Option("jolt", help=methods_help),
        ratios: list[float] = typer.Option([1.0, 2.0, 3.0, 4.0], "--ratio", help="repeatable"),
        length: int = typer.Option(1024, help="tokens per chunk"),
        max_chunks: int | None = typer.Option(None, help="limit evaluated chunks"),
        seed: int = typer.Option(0, help="RNG seed"),
        output: Path | None = typer.Option(None, help="JSON output path"),
    ) -> None:
        """Measure WikiText-2 perplexity at each compression ratio (paper Table 1)."""
        from kvfold.paper.perplexity import PerplexityBenchmark

        bench = PerplexityBenchmark(
            model_id=model,
            ratios=ratios,
            method=method,
            sequence_length=length,
            max_chunks=max_chunks,
            seed=seed,
        )
        bench.run()
        bench.report(self.reporter)
        if output is not None:
            bench.to_json(output)

    def profile(
        self,
        model: str = typer.Option("gpt2", help="HF model id"),
        method: str = typer.Option("flash", help=methods_help),
        ratio: float = typer.Option(3.0, help="compression ratio"),
        prompt: str = typer.Option("The quick brown fox jumps over the lazy dog", help="prompt"),
        max_new: int = typer.Option(20, help="tokens to generate"),
    ) -> None:
        """Generate with compression enabled and report throughput and cache stats."""
        _, stats = self.generate(model, prompt, max_new, method, ratio=ratio)
        stats["tokens_per_s"] = max_new * 1000 / stats["generate_ms"]
        columns = [
            Column(name, name, max(12, len(name)), ".2f" if isinstance(value, float) else "")
            for name, value in stats.items()
        ]
        self.reporter.table(f"profile {model} {method}@{ratio:g}x", columns, [stats])

    def compress(
        self,
        model: str = typer.Option(..., help="HF model id"),
        method: str = typer.Option("flash", help=methods_help),
        target: float = typer.Option(0.33, help="target memory fraction (e.g. 0.25)"),
        prompt: str = typer.Option("Hello, my name is", help="prompt text"),
        max_new: int = typer.Option(20, help="tokens to generate"),
        cache_implementation: str = typer.Option("dynamic", help="dynamic or dynamic_full"),
    ) -> None:
        """Generate from one prompt with compression and print the text and stats."""
        text, stats = self.generate(
            model,
            prompt,
            max_new,
            method,
            ratio=TargetMemory(target).ratio,
            cache_implementation=cache_implementation,
        )
        typer.echo(text)
        typer.echo(json.dumps(stats, indent=2))

    def capture(
        self,
        output: Path = typer.Option(..., help="destination .safetensors path"),
        model: str = typer.Option("gpt2", help="HF model id"),
        layers: list[int] | None = typer.Option(None, "--layer", help="repeatable; default all"),
        max_tokens: int | None = typer.Option(None, help="truncate the token axis"),
        prompt: str | None = typer.Option(None, help="prompt text; default public-domain text"),
        seed: int = typer.Option(0, help="RNG seed"),
    ) -> None:
        """Capture per-layer K/V from a model into safetensors plus a JSON sidecar."""
        capture = KvCapture.from_pretrained(
            model, layers=layers or None, max_tokens=max_tokens, seed=seed
        )
        path = capture.capture(prompt).save(output)
        typer.echo(f"wrote {path}")

    def generate(
        self, model_id: str, prompt: str, max_new: int, method: str, **settings: Any
    ) -> tuple[str, dict[str, Any]]:
        """Generate greedily from ``prompt`` with compression enabled.

        Args:
            model_id: HF model id.
            prompt: input text.
            max_new: tokens to generate.
            method: compressor name.
            **settings: forwarded to :meth:`Compression.enable`.

        Returns:
            The decoded text and the compression stats plus ``generate_ms``.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id)
        model.eval()
        encoded = tokenizer(prompt, return_tensors="pt")
        with Compression.enable(model, method, **settings) as session, torch.no_grad():
            start = time.perf_counter()
            output = model.generate(
                **encoded,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000
            stats: dict[str, Any] = dict(session.stats.snapshot())
        stats["generate_ms"] = elapsed_ms
        log.debug("generated %d tokens in %.1f ms", max_new, elapsed_ms)
        return tokenizer.decode(output[0]), stats


app = Cli().app

if __name__ == "__main__":
    app()
