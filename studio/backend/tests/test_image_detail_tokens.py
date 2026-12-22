# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Muse Glimmer pictures: --image-max-tokens is raised only inside the encoder reserve a plan already holds."""

from __future__ import annotations

import os

import pytest

from core.inference import llama_cpp as L

from . import _sidecar_fit_helpers as h

MIB = 1 << 20
BF16, Q8, Q4 = 3852786720, 2055298080, 1664293824
SHARE = L.LlamaCppBackend._MMPROJ_VRAM_SAFETY - 1.0
GOLDEN = os.path.join(os.path.dirname(__file__), "fixtures", "launch_plan", "golden.txt")


def _tokens(
    size,
    ctx = 200000,
    kind = "muse-glimmer-1.5",
    args = None,
    env = None,
):
    return L._image_detail_tokens(
        kind, size, ctx, reserve_share = SHARE, extra_args = args, env = env or {}
    )


@pytest.mark.parametrize(
    "size, want", [(BF16, 4096), (Q8, 2048), (Q4, 2048), (MIB, None), (0, None)]
)
def test_largest_step_inside_the_reserve(size, want):
    assert _tokens(size) == want
    if want:
        assert dict(L._IMAGE_DETAIL_STEPS)[want] * MIB <= size * SHARE


def test_shared_memory_gpus_stop_at_the_middle_step():
    kw = dict(reserve_share = SHARE, shared_memory = True, env = {})
    assert L._image_detail_tokens("muse-glimmer-1.5", BF16, 200000, **kw) == 2048
    assert L._image_detail_tokens("muse-glimmer-1.5", MIB, 200000, **kw) is None


def test_both_muse_glimmer_projectors_and_no_other():
    assert _tokens(BF16, kind = "muse-glimmer") == 4096
    for kind in ("qwen3vl_merger", "gemma4v", "pixtral", "", None):
        assert _tokens(BF16, kind = kind) is None


@pytest.mark.parametrize("ctx, want", [(16384, 4096), (16383, 3072), (8192, 2048), (8191, None)])
def test_a_picture_keeps_to_a_quarter_of_the_chat(ctx, want):
    assert _tokens(BF16, ctx = ctx) == want


@pytest.mark.parametrize("value", ["0", "off", "False", " no "])
def test_kill_switch(value):
    assert _tokens(BF16, env = {"UNSLOTH_IMAGE_DETAIL": value}) is None


def test_the_users_own_limit_wins():
    assert _tokens(BF16, args = ["--image-max-tokens", "1024"]) is None
    assert _tokens(BF16, args = ["--image-min-tokens=256"]) is None
    assert _tokens(BF16, env = {"LLAMA_ARG_IMAGE_MAX_TOKENS": "1024"}) is None


def test_builds_without_the_lower_cap_are_left_alone(tmp_path):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF nothing here")
    assert L._build_caps_image_tokens(str(server)) is False
    capped = tmp_path / "capped" / "llama-server"
    capped.parent.mkdir()
    capped.write_bytes(b"\x7fELF %s: image max tokens is capped to %d by default\0")
    assert L._build_caps_image_tokens(str(capped)) is True


def test_the_cap_is_found_in_the_linked_picture_library(tmp_path):
    names = {
        "llama-server": b"libllama-server-impl.so\0",
        "libllama-server-impl.so": b"libmtmd.so.1\0libllama.so.1\0",
        "libllama.so.1": b"core",
        "libmtmd.so.1": b"image max tokens is capped to %d by default\0",
    }
    for name, raw in names.items():
        (tmp_path / name).write_bytes(b"\x7fELF" + raw)
    assert L._build_caps_image_tokens(str(tmp_path / "llama-server")) is True
    (tmp_path / "libmtmd.so.1").write_bytes(b"\x7fELF an older build")
    assert L._build_caps_image_tokens(str(tmp_path / "llama-server")) is False


def test_plans_differ_only_in_the_picture_limit():
    """Golden cells: the raise changes no other launch value, and never touches a --fit or text-only load."""
    with open(GOLDEN, encoding = "utf-8") as f:
        rows = dict(line.rstrip("\n").split("  ", 1) for line in f if "|px_lib" in line)
    raised = {k: v for k, v in rows.items() if k.endswith("|px_lib")}
    assert raised
    for key, plan in raised.items():
        if "muse" not in key:
            assert " img=" not in plan
            continue
        parts = plan.split(" ")
        img = [p for p in parts if p.startswith("img=")]
        assert [p for p in parts if p not in img] == rows[key + "_off"].split(" ")
        assert bool(img) == ("fit=off" in parts)
        assert " img=" not in rows[key + "_txt"]
        assert " img=1500" in rows[key + "_user"]


def test_a_shared_memory_plan_gets_the_middle_step():
    with open(GOLDEN, encoding = "utf-8") as f:
        rows = dict(line.rstrip("\n").split("  ", 1) for line in f if "|gb10_px" in line)
    (key,) = [k for k in rows if k.endswith("|gb10_px")]
    assert " img=2048" in rows[key]
    assert rows[key].replace(" img=2048", "") == rows[key + "_off"]


def _vision_spawns(tmp_path, monkeypatch, **kw):
    """Every argv of a planned one-card Muse Glimmer vision load."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    backend, gguf = h.cuda_backend(tmp_path)
    projector = tmp_path / "mmproj-BF16.gguf"
    projector.write_bytes(b"GGUF")
    backend._select_gpus = lambda *a, **k: ([0], False)
    backend._resolve_launch_mmproj_path = lambda **_k: str(projector)
    backend._mmproj_vram_bytes = lambda _path: BF16
    monkeypatch.setattr(
        "utils.models.gguf_metadata.read_mmproj_vision_projector_type",
        lambda _path: "muse-glimmer-1.5",
    )
    monkeypatch.setattr(L, "_build_caps_image_tokens", lambda _binary: True)
    monkeypatch.delenv("UNSLOTH_IMAGE_DETAIL", raising = False)
    return h.spawns(
        backend,
        gguf,
        mmproj_path = str(projector),
        is_vision = True,
        n_ctx = 65536,
        **kw,
    )


def _vram_oom(i, cmd):
    return ("ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer",)


@pytest.mark.parametrize(
    "is_retry, code, stdout",
    [
        (lambda cmd: h.last(cmd, "--flash-attn") == "off", -11, lambda i, cmd: ()),
        (lambda cmd: h.last(cmd, "--fit") == "on", 1, _vram_oom),
        (lambda cmd: "--no-mmproj-offload" in cmd, 1, _vram_oom),
    ],
    ids = ["no-flash-attention", "fit-on", "cpu-projector"],
)
def test_a_retry_goes_back_to_the_builds_cap(tmp_path, monkeypatch, is_retry, code, stdout):
    monkeypatch.setitem(h.CAPS, "supports_no_mmproj_offload", True)
    cmds = _vision_spawns(
        tmp_path,
        monkeypatch,
        crash = lambda i, cmd: None if is_retry(cmd) else code,
        healthy = lambda i, cmd: is_retry(cmd),
        stdout = stdout,
    )
    assert h.last(cmds[0], "--image-max-tokens") == "4096"
    assert is_retry(cmds[-1]) and "--mmproj" in cmds[-1]
    assert "--image-max-tokens" not in cmds[-1]


def test_a_retry_keeps_the_users_own_limit(tmp_path, monkeypatch):
    cmds = _vision_spawns(
        tmp_path,
        monkeypatch,
        crash = lambda i, cmd: None if i else 1,
        healthy = lambda i, cmd: i > 0,
        stdout = _vram_oom,
        extra_args = ("--image-max-tokens", "1500"),
    )
    assert len(cmds) > 1
    assert all(h.last(c, "--image-max-tokens") == "1500" for c in cmds)
