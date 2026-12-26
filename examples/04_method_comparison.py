"""04 — Comparing methods on real GPT-2 K/V.

Captures three layers of GPT-2's KV cache for a fixed prompt, then runs the
reconstruction and memory benchmarks on them and prints the tables.
"""

from kvfold.bench import KvCapture, MemoryBenchmark, ReconstructionBenchmark, Reporter

if __name__ == "__main__":
    capture = KvCapture.from_pretrained("gpt2", layers=(0, 5, 11), max_tokens=256)
    samples = capture.capture().samples()
    reporter = Reporter()
    methods = ("jolt", "flash", "low", "int4", "fp8")
    ReconstructionBenchmark.standard(samples, methods=methods, ratios=(3.0,)).report(reporter)
    MemoryBenchmark.standard(samples, methods=("jolt", "low"), ratios=(2.0, 4.0)).report(reporter)
