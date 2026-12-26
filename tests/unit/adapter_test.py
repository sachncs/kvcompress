"""Tests for the model-scoped Hugging Face adapter."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import kvfold.adapter as adapter_package
from kvfold.adapter.base import CompressionStats
from kvfold.adapter.huggingface import HF
from kvfold.api import Compression, TargetMemory
from kvfold.core import Compressor


class FakeModel:
    """Minimal model-like object for adapter testing."""

    def __init__(self, model_type: str = "llama", has_cache_impl: bool = True) -> None:
        from transformers import PretrainedConfig

        self.config = PretrainedConfig(num_hidden_layers=2)
        self.config.model_type = model_type

        class GenConfig:
            pass

        self.generation_config = GenConfig()
        if has_cache_impl:
            self.generation_config.cache_implementation = None

    def _prepare_cache_for_generation(self, *args: object, **kwargs: object) -> object:
        """Provide the supported Transformers cache-construction hook."""
        from transformers.generation import utils

        return utils.DynamicCache


def test_enable_on_fake_model() -> None:
    model = FakeModel("llama")
    session = Compression.enable(model, "flash", ratio=2.0)
    try:
        assert isinstance(session, Compression)
        assert session.model is model
    finally:
        session.disable()


def test_enable_disables() -> None:
    model = FakeModel("mistral")
    session = Compression.enable(model, "jolt", ratio=3.0)
    session.disable()
    # No assertion on internal state; just that it doesn't raise.


def test_hf_adapter_exposes_polymorphic_lifecycle_state() -> None:
    adapter = HF(model=FakeModel("llama"), compressor=Compressor.create("jolt", ratio=2.0))
    assert adapter.state().enabled is False
    with adapter as entered:
        assert entered.state().enabled is True
        assert entered.state().name == "huggingface"
    assert adapter.state().enabled is False


def test_hf_uses_model_scoped_cache_hook_when_available() -> None:
    import transformers.generation.utils as generation_utils

    model = FakeModel("llama")

    def prepare_cache(*args: object, **kwargs: object) -> object:
        return generation_utils.DynamicCache

    model._prepare_cache_for_generation = prepare_cache
    original = model._prepare_cache_for_generation
    session = Compression.enable(model, "pass", ratio=1.0)
    try:
        scoped_class = model._prepare_cache_for_generation()
        assert scoped_class is not generation_utils.DynamicCache
    finally:
        session.disable()
    assert model._prepare_cache_for_generation is original


def test_hf_cache_keeps_framework_layers_metadata_only() -> None:
    """The model-facing cache must not retain decompressed K/V tensors."""
    model = FakeModel("llama")
    session = Compression.enable(model, "pass", target_memory=1.0)
    try:
        cache = model._prepare_cache_for_generation()()
        key = torch.randn(1, 2, 8, 4)
        value = torch.randn_like(key)
        cache.update(key, value, layer_idx=0)
        cache.update(key[..., :2, :], value[..., :2, :], layer_idx=0)
        assert cache.layers[0].keys is None
        assert cache.layers[0].values is None
        assert cache.get_seq_length(0) == 10
        assert cache.get_mask_sizes(torch.arange(2), 0) == (12, 0)
        assert cache.get_max_cache_shape(0) == -1
        assert cache.to_legacy_cache()[0][0].shape[-2] == 10

        cache.reorder_cache(torch.tensor([0]))
        cache.batch_repeat_interleave(1)
        cache.batch_select_indices(torch.tensor([0]))
        cache.crop(4)
        assert cache.get_seq_length(0) == 4
        cache.reset()
        assert len(cache) == 0
    finally:
        session.disable()


def test_two_model_scoped_adapters_can_coexist() -> None:
    import transformers.generation.utils as generation_utils

    def add_hook(model: FakeModel) -> FakeModel:
        def prepare_cache(*args: object, **kwargs: object) -> object:
            return generation_utils.DynamicCache

        model._prepare_cache_for_generation = prepare_cache
        return model

    first = Compression.enable(add_hook(FakeModel("llama")), "pass", ratio=1.0)
    second = Compression.enable(add_hook(FakeModel("mistral")), "pass", ratio=1.0)
    try:
        assert first.active is True
        assert second.active is True
    finally:
        second.disable()
        first.disable()


def test_enable_without_target_uses_compressor_default() -> None:
    model = FakeModel("llama")
    with Compression.enable(model, "jolt") as session:
        assert session.adapter.compressor.ratio == Compressor.create("jolt").ratio
    with Compression.enable(model, "int4") as session:
        assert session.adapter.compressor.method == "int4"


def test_models_without_scoped_cache_hook_fail_clearly() -> None:
    """Do not fall back to process-wide Transformers monkey-patching."""
    from kvfold.errors import TransformersCompatibilityError

    class UnsupportedModel:
        class Config:
            model_type = "unknown"

        class GenConfig:
            pass

        config = Config()
        generation_config = GenConfig()

    with pytest.raises(TransformersCompatibilityError, match="_prepare_cache"):
        Compression.enable(UnsupportedModel(), "pass", ratio=1.0)


def test_target_memory_converts_fraction_to_ratio() -> None:
    assert TargetMemory(0.25).ratio == 4.0
    assert TargetMemory(1).ratio == 1.0


@pytest.mark.parametrize("value", ["25%", True, None])
def test_target_memory_rejects_non_numeric(value: object) -> None:
    with pytest.raises(TypeError, match="numeric fraction"):
        TargetMemory(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -0.5, 1.5])
def test_target_memory_rejects_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        TargetMemory(value)


def test_target_memory_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        TargetMemory(0.5).fraction = 0.25  # type: ignore[misc]


def test_enable_rejects_both_target_and_ratio() -> None:
    with pytest.raises(ValueError, match="at most one"):
        Compression.enable(FakeModel("llama"), "flash", target_memory=0.5, ratio=2.0)


def test_ratio_one_selects_passthrough() -> None:
    with Compression.enable(FakeModel("llama"), "flash", ratio=1.0) as session:
        assert session.adapter.compressor.method == "pass"


def test_enable_forwards_ratio_and_options_to_compressor() -> None:
    with Compression.enable(FakeModel("llama"), "jolt", ratio=3.0, seed=7) as session:
        compressor = session.adapter.compressor
        assert compressor.method == "jolt"
        assert compressor.ratio == 3.0
        assert compressor.seed == 7


def test_enable_skips_ratio_for_fixed_rate_methods() -> None:
    with Compression.enable(FakeModel("llama"), "int4", target_memory=0.25) as session:
        assert session.adapter.compressor.method == "int4"


def test_context_manager_disables_on_exit() -> None:
    model = FakeModel("llama")
    with Compression.enable(model, "pass", ratio=1.0) as session:
        assert session.active is True
        assert HF.is_active(model) is True
    assert session.active is False
    assert HF.is_active(model) is False


def test_context_manager_disables_on_error() -> None:
    model = FakeModel("llama")
    with pytest.raises(RuntimeError, match="boom"), Compression.enable(model, "pass", ratio=1.0):
        raise RuntimeError("boom")
    assert HF.is_active(model) is False


def test_stats_are_updated_by_cache() -> None:
    model = FakeModel("llama")
    with Compression.enable(model, "pass", ratio=1.0) as session:
        cache = model._prepare_cache_for_generation()()
        key = torch.randn(1, 2, 8, 4)
        cache.update(key, torch.randn_like(key), layer_idx=0)
        cache.update(key[..., :1, :], torch.randn_like(key[..., :1, :]), layer_idx=0)
        snapshot = session.stats.snapshot()
    assert snapshot["compress_calls"] == 2
    assert snapshot["decompress_calls"] == 1
    assert snapshot["bytes_original"] > 0


def test_session_stats_snapshot() -> None:
    model = FakeModel("qwen2")
    session = Compression.enable(model, "flash", target_memory=0.33)
    try:
        d = session.stats.snapshot()
        assert "compress_calls" in d
        assert "ratio" in d
    finally:
        session.disable()


def test_compression_stats_snapshot_is_atomic() -> None:
    stats = CompressionStats()
    stats.record_compress(bytes_original=100, bytes_compressed=40, bytes_resident=48)
    stats.record_decompress()
    assert stats.snapshot() == {
        "compress_calls": 1,
        "decompress_calls": 1,
        "bytes_original": 100,
        "bytes_compressed": 40,
        "bytes_resident": 48,
        "ratio": 2.5,
        "memory_saved_bytes": 60,
    }


def test_enable_unknown_method_raises() -> None:
    from kvfold.errors import UnsupportedMethodError

    model = FakeModel("llama")
    with pytest.raises(UnsupportedMethodError, match="not-a-method"):
        Compression.enable(model, "not-a-method", ratio=2.0)


def test_invalid_cache_implementation_fails_early() -> None:
    with pytest.raises(ValueError, match="cache_implementation"):
        Compression.enable(FakeModel("llama"), "flash", ratio=2.0, cache_implementation="static")


def test_missing_transformers_cache_api_fails_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers.cache_utils as cu

    from kvfold.adapter import huggingface as hf_module
    from kvfold.errors import TransformersCompatibilityError

    original = cu.DynamicCache
    monkeypatch.setattr(cu, "DynamicCache", None)
    adapter = hf_module.HF(
        model=FakeModel("llama"), compressor=Compressor.create("flash", ratio=2.0)
    )
    with pytest.raises(TransformersCompatibilityError, match="DynamicCache"):
        adapter.enable()
    assert not hasattr(adapter.model.generation_config, "cache_implementation")
    monkeypatch.setattr(cu, "DynamicCache", original)


def test_enable_rejects_unknown_method_kwargs() -> None:
    """Typos in method-specific options fail instead of being ignored."""
    from kvfold.errors import MethodConfigError

    model = FakeModel("llama")
    with pytest.raises(MethodConfigError, match="not_a_real_option"):
        Compression.enable(model, "flash", ratio=2.0, not_a_real_option=True)


def test_enable_disables_leak_free_when_no_prior_attr() -> None:
    """``disable()`` must not leave ``cache_implementation="dynamic"``
    behind on a generation_config that didn't have the attribute.
    """
    model = FakeModel("llama", has_cache_impl=False)
    session = Compression.enable(model, "flash", ratio=2.0)
    assert model.generation_config.cache_implementation == "dynamic"
    session.disable()
    assert not hasattr(model.generation_config, "cache_implementation")


def test_enable_restores_prior_cache_implementation() -> None:
    """When the user pre-set ``cache_implementation``, ``disable()``
    must restore it exactly."""

    class GenConfig:
        cache_implementation = "static"

    class Model:
        class Config:
            model_type = "llama"

        config = Config()
        generation_config = GenConfig()

        def _prepare_cache_for_generation(self, *args: object, **kwargs: object) -> object:
            from transformers.generation import utils

            return utils.DynamicCache

    model = Model()
    session = Compression.enable(model, "flash", ratio=2.0)
    assert model.generation_config.cache_implementation == "dynamic"
    session.disable()
    assert model.generation_config.cache_implementation == "static"


def test_double_enable_raises_runtime_error() -> None:
    """A second ``enable_compression`` on the same model raises
    ``RuntimeError`` instead of silently no-oping.
    """
    model = FakeModel("llama")
    first = Compression.enable(model, "flash", ratio=2.0)
    try:
        with pytest.raises(RuntimeError, match="already"):
            Compression.enable(model, "jolt", ratio=3.0)
    finally:
        first.disable()


def test_second_model_can_use_a_scoped_hook_concurrently() -> None:
    first = Compression.enable(FakeModel("llama"), "flash", ratio=2.0)
    second = Compression.enable(FakeModel("mistral"), "flash", ratio=2.0)
    try:
        assert first.active is True
        assert second.active is True
    finally:
        second.disable()
        first.disable()


def test_session_is_active_property() -> None:
    model = FakeModel("llama")
    session = Compression.enable(model, "flash", ratio=2.0)
    assert session.active is True
    session.disable()
    assert session.active is False


def test_disable_is_idempotent() -> None:
    """Calling ``disable()`` twice doesn't raise."""
    model = FakeModel("llama")
    session = Compression.enable(model, "flash", ratio=2.0)
    session.disable()
    session.disable()  # no-op
    assert session.active is False


# The adapter package resolves its integrations on first access so importing it
# does not pull in optional dependencies.


@pytest.mark.parametrize("name", sorted(adapter_package.LAZY_EXPORTS))
def test_lazy_exports_resolve_to_named_classes(name: str) -> None:
    value = getattr(adapter_package, name)
    assert isinstance(value, type)
    assert value.__name__ == name


def test_lazy_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute"):
        adapter_package.__getattr__("NoSuchSymbol")


def test_lazy_exports_cached_after_first_lookup() -> None:
    first = adapter_package.HF
    assert adapter_package.__dict__["HF"] is first
    assert adapter_package.HF is first


def test_package_exports_lazy_names() -> None:
    assert set(adapter_package.LAZY_EXPORTS) <= set(adapter_package.__all__)


def test_session_cache_requires_enabled_compression() -> None:
    from kvfold.errors import KVCompressError

    adapter = HF(model=FakeModel("llama"), compressor=Compressor.create("int8"))
    with pytest.raises(KVCompressError, match="not enabled"):
        adapter.new_cache()


def test_each_new_cache_starts_empty() -> None:
    """A cache must not inherit the previous cache's compressed layers."""
    with Compression.enable(FakeModel("llama"), "int8") as session:
        first = session.cache()
        key = torch.randn(1, 2, 8, 4)
        first.update(key, torch.randn_like(key), layer_idx=0)
        assert 0 in session.adapter.manager
        second = session.cache()
        assert len(second) == 0
        assert 0 not in session.adapter.manager
        with pytest.raises(KeyError, match="no compressed layer 1"):
            second[1]


def test_cache_iterates_and_crops_from_the_end() -> None:
    with Compression.enable(FakeModel("llama"), "pass", ratio=1.0) as session:
        cache = session.cache()
        key = torch.randn(1, 2, 8, 4)
        cache.update(key, torch.randn_like(key), layer_idx=0)
        assert [keys.shape[-2] for keys, _ in cache] == [8]
        cache.crop(-3)
        assert cache.get_seq_length(0) == 5


def test_fixed_rate_method_ignores_ratio_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    with (
        caplog.at_level("WARNING", logger="kvfold.api"),
        Compression.enable(FakeModel("llama"), "int8", ratio=4.0) as session,
    ):
        assert session.adapter.compressor.method == "int8"
    assert "fixed rate" in caplog.text
