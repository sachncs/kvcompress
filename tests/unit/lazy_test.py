"""Tests for kvfold.lazy.OptionalModule."""

from __future__ import annotations

import json

from kvfold.lazy import OptionalModule


class TestOptionalModule:
    def test_installed_module_loads(self) -> None:
        module = OptionalModule("json.decoder")
        assert module.present()
        assert module.load() is json.decoder

    def test_missing_parent_reads_as_absent(self) -> None:
        module = OptionalModule("kvfold_no_such_package.child.grandchild")
        assert not module.present()
        assert module.load() is None
        assert module.version() is None

    def test_missing_child_of_installed_package_reads_as_absent(self) -> None:
        assert OptionalModule("json.no_such_submodule").load() is None

    def test_version_comes_from_the_top_level_distribution(self) -> None:
        import torch

        assert OptionalModule("torch.nn.functional").distribution == "torch"
        version = OptionalModule("torch").version()
        assert version is not None
        assert torch.__version__.startswith(version.split("+")[0])
