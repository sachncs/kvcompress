"""Execute every ```python block in README.md and docs/**/*.md.

Each block runs in a fresh namespace with the repository root as the working
directory and ``HF_HUB_OFFLINE=1``, so documentation examples cannot rot
silently. Fences other than ``python`` (``python-skip``, ``text``, ``bash``)
are not executed; use ``python-skip`` for code that needs a model other than
the locally cached GPT-2, a GPU or network access.

Blocks that load GPT-2 run only when it is already in the local Hugging Face
cache and are skipped otherwise. The compressor catalogue is restored after
every block, so examples that define and register a compressor do not leak
into other tests.
"""

from __future__ import annotations

import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest


@dataclass(frozen=True)
class DocBlock:
    """One executable code block of a Markdown file.

    Attributes:
        path: the Markdown file, relative to the repository root.
        line: 1-based line of the opening fence.
        source: the code inside the fence.
    """

    path: Path
    line: int
    source: str

    @property
    def label(self) -> str:
        """Readable pytest id, e.g. ``docs/quickstart.md:12``."""
        return f"{self.path.as_posix()}:{self.line}"

    @property
    def needs_gpt2(self) -> bool:
        """Whether the block loads the GPT-2 model or tokenizer."""
        return 'from_pretrained("gpt2")' in self.source


class DocCorpus:
    """Finds the documentation files and their executable blocks."""

    root: ClassVar[Path] = Path(__file__).resolve().parents[2]
    fence: ClassVar[re.Pattern[str]] = re.compile(r"^```python[ \t]*$")
    close: ClassVar[re.Pattern[str]] = re.compile(r"^```[ \t]*$")

    @classmethod
    def files(cls) -> list[Path]:
        """``README.md`` and every Markdown file under ``docs/``."""
        return [cls.root / "README.md", *sorted((cls.root / "docs").rglob("*.md"))]

    @classmethod
    def blocks(cls) -> list[DocBlock]:
        """Every ```python block, in file order."""
        found = []
        for path in cls.files():
            lines = path.read_text(encoding="utf-8").splitlines()
            index = 0
            while index < len(lines):
                if cls.fence.match(lines[index]):
                    start = index
                    index += 1
                    body = []
                    while index < len(lines) and not cls.close.match(lines[index]):
                        body.append(lines[index])
                        index += 1
                    found.append(
                        DocBlock(
                            path=path.relative_to(cls.root),
                            line=start + 1,
                            source="\n".join(body) + "\n",
                        )
                    )
                index += 1
        return found

    @staticmethod
    def gpt2_cached() -> bool:
        """Whether GPT-2's weights are already in the local Hugging Face cache."""
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return False
        weights = ("model.safetensors", "pytorch_model.bin")
        return any(isinstance(try_to_load_from_cache("gpt2", name), str) for name in weights)


BLOCKS = DocCorpus.blocks()


class TestDocBlocks:
    """Runs each documentation code block as a script."""

    def test_corpus_has_blocks(self) -> None:
        """The extractor finds the README quick start and the docs examples."""
        paths = {block.path.as_posix() for block in BLOCKS}
        assert "README.md" in paths
        assert "docs/quickstart.md" in paths

    @pytest.mark.parametrize("block", BLOCKS, ids=[block.label for block in BLOCKS])
    def test_block_executes(self, block: DocBlock, monkeypatch: pytest.MonkeyPatch) -> None:
        """The block runs to completion without raising."""
        if block.needs_gpt2 and not DocCorpus.gpt2_cached():
            pytest.skip("GPT-2 is not in the local Hugging Face cache")
        from kvfold.core import Compressor

        monkeypatch.chdir(DocCorpus.root)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        constants = sys.modules.get("huggingface_hub.constants")
        if constants is not None:
            # The hub reads the variable once at import; patch the live flag too.
            monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
        catalogue = dict(Compressor.catalogue)
        # A real, registered module so dataclasses and pickling can resolve it.
        module = types.ModuleType("docblock")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        # Leading newlines make traceback line numbers match the Markdown file;
        # dont_inherit keeps this file's ``from __future__`` flags out of the block.
        source = "\n" * block.line + block.source
        code = compile(source, str(DocCorpus.root / block.path), "exec", dont_inherit=True)
        try:
            exec(code, module.__dict__)
        finally:
            Compressor.catalogue.clear()
            Compressor.catalogue.update(catalogue)
