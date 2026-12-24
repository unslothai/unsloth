# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A card without bf16 computes MOSS-Image, Krea-2 and Qwen-Image in float32. The download plan asks for the text
encoder with the card's float16 and the loader with the family's float32: both must give the same answer, the hosted
int8 encoder when the dense one does not fit host RAM."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_vl")

import core.inference.diffusion as D  # noqa: E402
import core.inference.diffusion_small_host as sh  # noqa: E402
import core.inference.diffusion_te_prequant as tpq  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from core.inference.diffusion_precision import AutoTeQuant  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_te_int8_convrot import INT8_NAME, _container, _load, int8_file  # noqa: E402, F401

SWITCH = "UNSLOTH_TE_INT8_FP32"
GIB = 1024
HOST_31 = (31 * GIB, 28 * GIB)
HOST_256 = (256 * GIB, 240 * GIB)
CARD = types.SimpleNamespace(device = "cuda", dtype = torch.float16)
LOADER = types.SimpleNamespace(device = "cuda", dtype = torch.float32)
FAMILIES = (
    "moss-image",
    "krea-2",
    "qwen-image",
    "qwen-image-layered",
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in (SWITCH, "UNSLOTH_TE_INT8_FP16", sh.HOST_RAM_LIMIT_ENV, sh.SMALL_HOST_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sh, "host_commit_mib", lambda: None)
    monkeypatch.setattr(sh, "resolve_snapshot_dir", lambda repo, cache_dir = None: None)


def _host(monkeypatch, reading):
    monkeypatch.setattr(sh, "host_ram_mib", lambda: reading)


def _file(name, mode, target):
    fam = detect_family("", override = name)
    src = tpq.te_prequant_sources_for_base(fam, fam.base_repo, te_quant_mode = mode, target = target)
    return getattr(src.get("text_encoder"), "filename", None)


@pytest.mark.parametrize("name", FAMILIES)
def test_plan_and_loader_take_the_int8_encoder_when_the_dense_one_does_not_fit(monkeypatch, name):
    _host(monkeypatch, HOST_31)
    hosted = tpq.TE_INT8_CONVROT_FILES[name]["text_encoder"][1]
    assert _file(name, AutoTeQuant("int8"), CARD) == hosted
    assert _file(name, AutoTeQuant("int8"), LOADER) == hosted


@pytest.mark.parametrize("name", FAMILIES)
def test_plan_and_loader_keep_the_dense_encoder_when_it_fits(monkeypatch, name):
    _host(monkeypatch, HOST_256)
    for target in (CARD, LOADER):
        assert _file(name, AutoTeQuant("int8"), target) is None
        # an explicit request is the user's choice
        assert _file(name, "int8", target) is not None


def test_the_dense_encoder_is_priced_in_float32(monkeypatch):
    _host(monkeypatch, HOST_31)
    fam = detect_family("", override = "krea-2")
    fits, why = tpq.dense_fp16_encoder_fits_host(fam, fam.base_repo, ("transformer",))
    assert fits is True and "float32" in why
    dense = int(why.split("~")[1].split(" ")[0])
    assert dense > 2 * 8000  # the 8.9 GB bf16 encoder, widened


@pytest.mark.parametrize("value, reading, takes", [("0", HOST_31, False), ("1", HOST_256, True)])
def test_the_switch_wins(monkeypatch, value, reading, takes):
    _host(monkeypatch, reading)
    monkeypatch.setenv(SWITCH, value)
    for target in (CARD, LOADER):
        assert (_file("krea-2", AutoTeQuant("int8"), target) is not None) is takes
    assert (_file("krea-2", "int8", CARD) is not None) is takes
    reason = tpq.explicit_int8_fp8_fallback_reason(
        detect_family("", override = "krea-2"), LOADER, "x"
    )
    assert (f"{SWITCH}=0" in reason) is not takes


def test_other_families_and_cards_are_unchanged(monkeypatch):
    _host(monkeypatch, HOST_31)
    # computed in float16 there, and not validated in it
    assert _file("flux.3-klein", "int8", CARD) is None
    # computed in float32 and served by the same file, but not rendered on a T4
    for name in ("qwen-image-edit", "hunyuanimage-2.1"):
        for target in (CARD, LOADER):
            assert _file(name, "int8", target) is _file(name, AutoTeQuant("int8"), target) is None
    monkeypatch.setenv(SWITCH, "0")
    assert _file("qwen-image-2.1", AutoTeQuant("int8"), CARD) is not None
    bf16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    assert not tpq.int8_convrot_te_runs_fp16(detect_family("", override = "krea-2"), bf16)


@pytest.mark.parametrize("card", ["amd", "gtx16"])
def test_amd_and_gtx_16_cards_without_bf16_keep_the_dense_encoder(monkeypatch, card):
    _host(monkeypatch, HOST_31)
    backend = "rocm" if card == "amd" else "cuda"
    if card == "gtx16":
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_a: "NVIDIA GeForce GTX 1660")
    for name in FAMILIES:
        for dtype in (torch.float16, torch.float32):
            target = types.SimpleNamespace(device = "cuda", dtype = dtype, backend = backend)
            assert _file(name, "int8", target) is _file(name, AutoTeQuant("int8"), target) is None
    assert not tpq._int8_convrot_only("int8", target)


def test_the_planner_settles_one_pick_for_the_whole_load(monkeypatch):
    monkeypatch.setattr(D, "resolve_diffusion_device_target", lambda ordinal = None: CARD)
    _host(monkeypatch, HOST_31)
    fam = detect_family("", override = "krea-2")
    stub = types.SimpleNamespace(_pipeline_planned_denoiser_scheme = lambda fam, **k: None)
    pick, _supplied = D.DiffusionBackend._te_fp16_pick(
        stub,
        fam,
        fam.base_repo,
        "pipeline",
        {"repo_id": fam.base_repo},
        AutoTeQuant("int8"),
        (),
        False,
    )
    assert pick is True
    _host(monkeypatch, HOST_256)  # RAM freed between the download and the load
    with tpq.fp16_te_pick_scope(pick):
        assert _file("krea-2", AutoTeQuant("int8"), LOADER) is not None


@pytest.mark.parametrize("mode", ["int8", AutoTeQuant("int8")])
def test_memory_is_budgeted_for_the_int8_file(monkeypatch, mode):
    _host(monkeypatch, HOST_31)
    monkeypatch.setattr(tpq, "te_prequant_sources_confirmed", lambda *a, **k: True)
    fam = detect_family("", override = "moss-image")
    scale = tpq.te_prequant_budget_scale(fam, te_quant_mode = mode, target = LOADER, base = fam.base_repo)
    assert scale == tpq.te_int8_convrot_budget_scale(fam)


def test_a_float32_encoder_keeps_its_bf16_weights_stored_and_computes_the_same(
    monkeypatch,
    int8_file,  # noqa: F811
):
    # The stored bf16 weights widen through diffusers' hooks. Backend CI has no diffusers; the VAE seam guard job does
    # and sets this, so a skip there fails.
    if os.environ.get("UNSLOTH_TE_INT8_FP32_TEST_REQUIRE") != "1":
        pytest.importorskip("diffusers.hooks")
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class

    _reference, state, path = int8_file
    for key, tensor in list(state.items()):
        if tensor.dtype == torch.float32 and not key.endswith(".weight_scale"):
            state[key] = tensor.to(torch.bfloat16)
    path = _container(path.parent, INT8_NAME, state, tpq.TE_PREQUANT_FORMAT_INT8_CONVROT, "int8")
    # never fake torch.cuda.is_available here: a first diffusers import under it fails and leaves duplicate classes
    monkeypatch.setattr(tpq, "_keeps_bf16_weights_mapped", lambda: False)
    widened = _load(path)
    monkeypatch.setattr(tpq, "_keeps_bf16_weights_mapped", lambda: True)
    stored = _load(path)
    assert stored.dtype == widened.dtype == torch.float32
    dense = [
        m
        for m in stored.modules()
        if type(m) in (torch.nn.Linear, torch.nn.Embedding) and m.weight.dtype == torch.bfloat16
    ]
    assert dense and not any(p.dtype == torch.bfloat16 for p in widened.parameters())
    assert any(isinstance(m, _int8_convrot_linear_class()) for m in stored.modules())
    ids = torch.arange(1, 13).reshape(1, -1)
    with torch.no_grad():
        a = widened(input_ids = ids, output_hidden_states = True).hidden_states
        b = stored(input_ids = ids, output_hidden_states = True).hidden_states
    assert all(x.dtype == torch.float32 and torch.equal(x, y) for x, y in zip(a, b))
