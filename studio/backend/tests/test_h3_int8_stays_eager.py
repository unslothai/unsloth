# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 int8 LoRA trains eager: the trainer quantizes with torchao weight-only int8, which cannot trace.

``_should_compile`` answers True for int8 because the DiT trainer builds the traceable W8A8 base by default; the H3
trainer never does, so asking it wrapped every block over an untraceable Int8Tensor and reported compiled=True for a
run that fell back to eager at step 1.
"""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


class _Blocks:
    def __init__(self):
        self.calls: list[dict] = []

    def compile_repeated_blocks(self, **kw):
        self.calls.append(kw)


def _cfg(**kw):
    base = dict(
        compile_transformer = "auto", train_steps = 1000, resume_from = None, output_dir = "/tmp/h3"
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def cuda_compile(monkeypatch):
    """A Linux CUDA host with a supported nf4 compile stack, so only the precision decides."""
    from core.training import diffusion_dit_trainer as dit

    monkeypatch.setattr(dit, "_compile_toolchain_missing", lambda: None)
    monkeypatch.setattr(dit, "_nf4_compile_supported", lambda: True)
    monkeypatch.setattr(dit, "_pin_reduction_choices", lambda _kw: None)


def test_the_shared_gate_still_says_compile_for_int8(cuda_compile):
    """The premise: the DiT gate answers for its W8A8 base, so the H3 trainer must not ask it for int8."""
    from core.training.diffusion_dit_trainer import _int8_w8a8, _should_compile
    assert _should_compile(_cfg(), False, "cuda", "int8") == _int8_w8a8(_cfg())


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_h3_int8_never_wraps_the_blocks(cuda_compile, mode):
    from core.training.diffusion_h3_trainer import _compile_h3_transformer

    blocks = _Blocks()
    events: list[dict] = []
    assert (
        _compile_h3_transformer(
            blocks, _cfg(compile_transformer = mode), "cuda", events.append, "int8"
        )
        is False
    )
    assert blocks.calls == []
    assert events == []


@pytest.mark.parametrize("precision, fullgraph", [("bf16", True), ("nf4", False)])
def test_h3_bf16_and_nf4_still_compile(cuda_compile, precision, fullgraph):
    from core.training.diffusion_h3_trainer import _compile_h3_transformer

    blocks = _Blocks()
    assert (
        _compile_h3_transformer(blocks, _cfg(), "cuda", lambda *_a, **_k: None, precision) is True
    )
    assert len(blocks.calls) == 1
    assert blocks.calls[0]["fullgraph"] is fullgraph
    assert blocks.calls[0]["dynamic"] is True


def test_h3_short_nf4_run_stays_eager_as_before(cuda_compile):
    from core.training.diffusion_h3_trainer import _compile_h3_transformer

    blocks = _Blocks()
    assert (
        _compile_h3_transformer(blocks, _cfg(train_steps = 10), "cuda", lambda *_a, **_k: None, "nf4")
        is False
    )
    assert blocks.calls == []


def test_h3_compile_off_and_cpu_stay_eager(cuda_compile):
    from core.training.diffusion_h3_trainer import _compile_h3_transformer
    for cfg, device in ((_cfg(compile_transformer = "off"), "cuda"), (_cfg(), "cpu")):
        blocks = _Blocks()
        assert _compile_h3_transformer(blocks, cfg, device, lambda *_a, **_k: None, "bf16") is False
        assert blocks.calls == []


# --- end to end on the tiny release: the model_load_completed event ------------------------------------------------


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    from test_h3_train_trim import _needs_tiny_stack

    _needs_tiny_stack()
    from _minimax_h3_video_tiny import make_tiny_h3_video_release

    return make_tiny_h3_video_release(tmp_path_factory.mktemp("h3") / "release")


def _run(release, tmp_path, monkeypatch, precision):
    import transformers

    proc = transformers.AutoProcessor.from_pretrained(str(release / "processor"))
    if not hasattr(proc, "create_mm_token_type_ids"):
        pytest.skip("this transformers' Qwen3VLProcessor has no create_mm_token_type_ids")
    from _minimax_h3_video_tiny import write_clip
    from core.training import diffusion_dit_trainer as dit
    from core.training import diffusion_h3_trainer as h3
    from core.training.diffusion_train_common import DiffusionLoraConfig

    compile_calls: list[str] = []
    quantized: list[str] = []

    def fake_compile(
        transformer,
        cfg,
        base_is_bnb,
        device,
        on_event,
        base_precision = "nf4",
        *a,
        **kw,
    ):
        # Stands in for a CUDA host where the shared gate says compile.
        compile_calls.append(base_precision)
        return True

    monkeypatch.setattr(dit, "_maybe_compile_transformer", fake_compile)
    monkeypatch.setattr(
        dit, "_int8_quantize_base", lambda _t, family, device = None: quantized.append(family)
    )
    monkeypatch.setattr(dit, "_dynamo_compile_counters", lambda: {})
    monkeypatch.setattr(dit, "_compile_engagement_warning", lambda *_a, **_k: None)
    monkeypatch.setattr(h3, "_dataset_canvas", lambda _p, _s: (64, 64))
    (tmp_path / "clips").mkdir()
    clip = write_clip(tmp_path / "clips" / "0.mp4", seed = 0)
    cfg = DiffusionLoraConfig(
        base_model = str(release),
        model_family = "minimax-h3",
        data_dir = str(tmp_path / "clips"),
        output_dir = str(tmp_path / "out"),
        mixed_precision = "bf16",
        resolution = 768,
        cond_cache_dir = str(tmp_path / "cc"),
        train_steps = 1,
        base_precision = precision,
        seed = 0,
    ).normalized()
    events: list[dict] = []
    torch.manual_seed(0)
    h3._train_h3(
        cfg,
        [(str(clip), "a cat")],
        random.Random(0),
        "cpu",
        torch.float32,
        events.append,
        lambda: False,
        lambda: True,
    )
    done = [e for e in events if e.get("type") == "model_load_completed"]
    assert len(done) == 1, events
    return done[0], compile_calls, quantized


def test_h3_int8_reports_compiled_false(release, tmp_path, monkeypatch):
    done, compile_calls, quantized = _run(release, tmp_path, monkeypatch, "int8")
    assert quantized == ["minimax-h3"]
    assert compile_calls == []
    assert done["compiled"] is False
    assert done["base_precision"] == "int8"


def test_h3_bf16_still_reports_the_compile(release, tmp_path, monkeypatch):
    done, compile_calls, quantized = _run(release, tmp_path, monkeypatch, "bf16")
    assert quantized == []
    assert compile_calls == ["bf16"]
    assert done["compiled"] is True
