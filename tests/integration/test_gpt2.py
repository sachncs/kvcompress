"""Integration tests: Compression.enable on GPT-2."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.integration
def test_gpt2_identity_matches_baseline(gpt2_model_with_pad) -> None:
    """With pass-through compressor, output should match uncompressed exactly."""
    from kvfold import Compression

    tok, model = gpt2_model_with_pad
    ids = tok.encode("The quick brown fox", return_tensors="pt")

    with torch.no_grad():
        baseline = model.generate(
            ids, max_new_tokens=10, do_sample=False, pad_token_id=tok.eos_token_id
        )

    session = Compression.enable(model, "pass", target_memory=1.0)
    try:
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=10, do_sample=False, pad_token_id=tok.eos_token_id
            )
        assert torch.equal(baseline, out), "pass should produce identical output"
    finally:
        session.disable()


@pytest.mark.integration
def test_gpt2_flash_runs(gpt2_model_with_pad) -> None:
    """Flash compression on GPT-2 should run without error."""
    from kvfold import Compression

    tok, model = gpt2_model_with_pad
    ids = tok.encode("The quick brown fox", return_tensors="pt")

    session = Compression.enable(model, "flash", ratio=3.0)
    try:
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=15,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        assert out.shape[1] == ids.shape[1] + 15
        s = session.stats.snapshot()
        assert s["compress_calls"] > 0
        assert s["bytes_original"] > 0
        assert s["bytes_compressed"] > 0
    finally:
        session.disable()


@pytest.mark.integration
def test_gpt2_disable_restores_behavior(gpt2_model_with_pad) -> None:
    """After disable, the model returns to the original generation path."""
    from kvfold import Compression

    tok, model = gpt2_model_with_pad
    ids = tok.encode("Hello world", return_tensors="pt")

    with torch.no_grad():
        baseline_before = model.generate(
            ids, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id
        )

    session = Compression.enable(model, "flash", ratio=2.0)
    with torch.no_grad():
        out_compressed = model.generate(
            ids, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id
        )
    session.disable()

    with torch.no_grad():
        out_baseline = model.generate(
            ids, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id
        )

    assert out_compressed.shape == baseline_before.shape
    assert torch.equal(out_baseline, baseline_before), "disable did not restore baseline behavior"


@pytest.mark.integration
def test_gpt2_method_switch(gpt2_model_with_pad) -> None:
    """Switching between methods should be supported."""
    from kvfold import Compression

    tok, model = gpt2_model_with_pad
    ids = tok.encode("Hello", return_tensors="pt")

    for method in ("pass", "flash"):
        session = Compression.enable(model, method, ratio=3.0)
        try:
            with torch.no_grad():
                out = model.generate(
                    ids,
                    max_new_tokens=3,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            assert out.shape[1] == ids.shape[1] + 3
        finally:
            session.disable()
