"""Tests for scripts/check_conventions.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_conventions.py"


@pytest.fixture(scope="module")
def module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_conventions", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def messages(module: ModuleType, source: str, path: str = "kvfold/x.py") -> list[str]:
    return [str(v) for v in module.ConventionChecker().check_source(source, path)]


@pytest.mark.parametrize(
    "source",
    [
        "_CONST = 1\n",
        "def _helper():\n    pass\n",
        "class _Hidden:\n    pass\n",
        "class A:\n    def __init__(self):\n        self._lock = 1\n",
        "import os as _os\n",
        "from os import _exit\n",
        "class A:\n    __mangled = 1\n",
        "class A:\n    def f(self, _unused):\n        pass\n",
    ],
)
def test_flags_leading_underscore_names(module: ModuleType, source: str) -> None:
    found = messages(module, source, "scripts/x.py")
    assert len(found) == 1
    assert "leading-underscore" in found[0]
    assert found[0].startswith("scripts/x.py:")


def test_allows_dunders_and_throwaway(module: ModuleType) -> None:
    source = (
        "__all__ = []\n"
        "class A:\n    def __init__(self):\n        for _ in range(2):\n            pass\n"
        "def __getattr__(name):\n    return name\n"
    )
    assert messages(module, source) == []


def test_flags_module_level_functions_only_in_package(module: ModuleType) -> None:
    source = "def helper():\n    pass\n"
    assert messages(module, source) == ["kvfold/x.py:1: module-level function 'helper'"]
    assert messages(module, source, "scripts/x.py") == []


def test_finds_functions_nested_in_top_level_blocks(module: ModuleType) -> None:
    source = "if True:\n    def helper():\n        pass\n"
    assert messages(module, source) == ["kvfold/x.py:2: module-level function 'helper'"]


@pytest.mark.parametrize(
    "handler",
    ["except ValueError:", "finally:", "except* ValueError:"],
)
def test_flags_try_only_in_package(module: ModuleType, handler: str) -> None:
    source = f"class A:\n    def f(self):\n        try:\n            pass\n        {handler}\n"
    source += "            pass\n"
    assert messages(module, source) == ["kvfold/x.py:3: try statement"]
    assert messages(module, source, "scripts/x.py") == []


def test_allows_triton_jit(module: ModuleType) -> None:
    source = (
        "import triton\n"
        "@triton.jit\ndef kernel(x):\n    pass\n"
        "@triton.jit(debug=True)\ndef other(x):\n    pass\n"
    )
    assert messages(module, source) == []


def test_main_reports_paths(
    module: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "kvfold"
    package.mkdir()
    (package / "ok.py").write_text("class A:\n    value = 1\n")
    (package / "bad.py").write_text("_x = 1\n")
    assert module.ConventionChecker().main([str(package)]) == 1
    out = capsys.readouterr().out
    assert f"{package / 'bad.py'}:1:" in out
    assert module.ConventionChecker().main([str(package / "ok.py")]) == 0
