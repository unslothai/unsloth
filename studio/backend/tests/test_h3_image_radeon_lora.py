# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image with a LoRA on Radeon: merged into the hosted int8 DiT, on Linux and with Windows' torchao stub."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_h3_image_hosted_int8_lora as L  # noqa: E402
from test_h3_image_rdna_w8a8 import (  # noqa: E402
    GROUP,
    KILL_ENVS,
    REPO,
    _fake_rocm,
    _hadamard,
    _stub_torchao,
    _write_hosted,
)

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_rdna as R  # noqa: E402
from core.inference import diffusion_prequant as prequant  # noqa: E402
from core.inference.diffusion import DiffusionBackend  # noqa: E402

release = L.release
HEADS, HEAD_DIM = int(L.CFG["num_attention_heads"]), int(L.CFG["attention_head_dim"])
on_both = pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in (*KILL_ENVS, "UNSLOTH_DIFFUSION_HOSTED_INT8_LORA"):
        monkeypatch.delenv(env, raising = False)


@on_both
@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
@pytest.mark.parametrize("make, planned", [(L._studio, "int8"), (L._modulation, None)])
def test_the_plan_with_a_lora_reads_the_int8_file(
    tmp_path, monkeypatch, arch, stubbed, make, planned
):
    _fake_rocm(monkeypatch, arch = arch)
    _stub_torchao(monkeypatch, stubbed)
    L._hub(monkeypatch, make(tmp_path / "x.safetensors"))
    plan = DiffusionBackend.__new__(DiffusionBackend)._h3_image_plan_with_loras
    assert plan(L.FAM, "int8", [("me/style", 0.8)], "tok") == planned
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOSTED_INT8_LORA", "0")
    assert plan(L.FAM, "int8", [("me/style", 0.8)], "tok") is None


@pytest.fixture
def radeon(release, monkeypatch, tmp_path):
    """``load(lora path or None, quant)`` through the RDNA route on the CPU; ``fetched`` lists the patterns asked for."""
    root, te = release
    hosted = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    ref, rotated = _write_hosted(hosted, REPO)
    fetched = []
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *_a, **_k: str(hosted))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *_a, **_k: cls.load_config(str(root), subfolder = "transformer"),
    )
    monkeypatch.setattr(h3i, "_rdna_reason", lambda *_a, **_k: R.RDNA_H3_IMAGE_W8A8_REASON)
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *_a, **_k: ("int8", "int8 requested"))
    monkeypatch.setattr(h3i, "_hub_files", lambda _r, p, **_k: fetched.append(tuple(p)) or root)

    def released(*_a, **_k):
        raise RuntimeError("released DiT")

    monkeypatch.setattr(h3i, "load_h3_image_transformer", released)

    def load(path):
        return h3i.load_minimax_h3_image_pipeline(
            REPO,
            device = "cpu",
            dtype = torch.bfloat16,
            text_encoder = te.to(torch.bfloat16),
            loras = [(path, 0.5)] if path else [],
            _pre_staged = True,
        )

    load.ref, load.rotated, load.fetched = ref, set(rotated), fetched
    return load


@on_both
@pytest.mark.parametrize("make", [L._studio, L._ai_toolkit, L._kohya])
def test_a_load_merges_the_lora_into_the_native_linears(
    radeon, monkeypatch, tmp_path, make, stubbed
):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, stubbed)
    path = make(tmp_path / "x.safetensors")
    pipe = radeon(path)
    assert tuple(h3i.H3_IMAGE_DENSE_DIT_PATTERNS) not in radeon.fetched
    assert pipe._unsloth_h3_report.layout == "hosted_native_w8a8_rdna"
    deltas = h3i.native_lora_deltas(h3i.read_lora_deltas([(path, 0.5)]), HEADS, HEAD_DIM)
    assert pipe._unsloth_h3_lora_layers == len(deltas) > 0

    def dense(w, name):
        if name not in radeon.rotated:
            return w
        return (w.reshape(w.shape[0], -1, GROUP) @ _hadamard(GROUP)).reshape(w.shape)

    for name, (codes, scale, _bias) in radeon.ref.items():
        module = pipe.transformer.get_submodule(name)
        native = hasattr(module, "weight_q")
        if name not in deltas:
            if native:
                assert torch.equal(module.weight_q, codes), name
                assert torch.equal(module.weight_scale.view(torch.float32), scale.reshape(-1)), name
            continue
        got = (
            module.weight_q.float() * module.weight_scale.view(torch.float32).reshape(-1, 1)
            if native
            else module.weight.detach().float()
        )
        want = dense(codes.float() * scale.reshape(-1, 1), name)
        want = want + sum(s * b @ a for a, b, s in deltas[name])
        assert (dense(got, name) - want).norm() / want.norm() < 0.025, name


@on_both
def test_a_lora_that_does_not_fit_is_named_before_any_released_file(
    radeon, monkeypatch, tmp_path, stubbed
):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, stubbed)
    bad = L._factors("transformer_blocks.0.attn.to_q", L.ATTN, L.HIDDEN // 2, 9)
    with pytest.raises(ValueError, match = "transformer_blocks.0.attn.to_q"):
        radeon(L._file(tmp_path / "x.safetensors", bad))
    assert tuple(h3i.H3_IMAGE_DENSE_DIT_PATTERNS) not in radeon.fetched


def test_int8_without_torchao_refuses_a_lora_the_file_cannot_take(radeon, monkeypatch, tmp_path):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, True)
    path = L._modulation(tmp_path / "x.safetensors")
    with pytest.raises(RuntimeError, match = "this LoRA trains layers"):
        radeon(path)
    # the stage before it fetches nothing: no 66 GB for a load that is refused
    from utils import hf_xet_fallback

    fetched, said = [], []
    monkeypatch.setattr(
        hf_xet_fallback,
        "hf_hub_download_with_xet_fallback",
        lambda _r, name, *_a, **_k: fetched.append(name),
    )
    h3i.stage_minimax_h3_image_downloads(
        REPO,
        device = "cpu",
        transformer_quant = "int8",
        loras = [(path, 0.5)],
        include_te = False,
        listings = {REPO: {"transformer/model-00001.safetensors": 1}},
        on_dit_source = said.append,
    )
    assert fetched == said == []


def test_the_merge_leaves_the_mapped_file_alone():
    from core.inference import diffusion_lora_quant_merge as merge

    gen = torch.Generator().manual_seed(3)
    codes = torch.randint(-127, 128, (8, 16), dtype = torch.int8, generator = gen)
    scale = torch.rand(8, 1, generator = gen) / 100
    kept = codes.clone(), scale.clone()
    parts = {n + ".weight": prequant.HostedInt8Parts(codes, scale) for n in ("a", "b")}
    term = (torch.randn(2, 16, generator = gen), torch.randn(8, 2, generator = gen), 0.5)
    assert merge.merge_parts_(parts, {"b": [term]}, {"b": GROUP}, "cpu", "cpu") == 1
    assert parts["a.weight"].qdata is codes
    assert torch.equal(codes, kept[0]) and torch.equal(scale, kept[1])
    assert parts["b.weight"].scale.shape == (8, 1)
    assert not torch.equal(parts["b.weight"].qdata, codes)
