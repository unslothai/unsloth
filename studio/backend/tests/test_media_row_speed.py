# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``slow_media_rows`` of ``/api/system``: the model lists' "(Slow)" follows the kernels a card really gets."""

import ast
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_gguf_compile as gguf_compile
from core.inference import diffusion_gguf_int8 as gi8
from core.inference import diffusion_gguf_w8a8 as w8a8
from core.inference import diffusion_native_w8a8_cuda as native
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_speed
from core.inference import media_row_speed as speed
from core.inference import rocm_bf16
from core.inference.diffusion_families import detect_family

_CATALOG = (
    Path(__file__).resolve().parents[2]
    / "frontend/src/features/model-picker/components/model-selector/model-catalog.ts"
)
_BNB = "unsloth/z-image-turbo-unsloth-bnb-4bit"


def _target(backend = "cuda", dtype = torch.bfloat16):
    return types.SimpleNamespace(device = "cuda", torch_device = "cuda:0", backend = backend, dtype = dtype)


def _groups(name, end):
    """The (kind, repo) rows of each model of a catalog constant."""
    source = _CATALOG.read_text(encoding = "utf-8")
    body = source[source.index(f"export const {name}") : source.index(end)]
    call = re.compile(r"\b(bf16\w+|fp8Pipeline|bnb4bit|gguf)\(\s*\"([^\"]+)\"")
    return [call.findall(group) for group in body.split("canonicalId:")[1:]]


@pytest.fixture(autouse = True)
def _ampere(monkeypatch):
    for name in (gi8.GGUF_INT8_ENV, w8a8.GGUF_W8A8_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (8, 6))
    # The card is what these tests vary, not whether this machine has Triton and a compiler.
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)


def test_rtx_30_and_newer_name_the_int8_ggufs_and_the_slow_bitsandbytes_file():
    rows = speed.slow_media_rows(_target())
    fast = {r.lower() for r in (*speed.IMAGE_GGUF_ROWS, *speed.VIDEO_GGUF_ROWS)}
    assert rows == {**dict.fromkeys(fast, False), _BNB: True}


def test_ryzen_ai_max_names_only_what_was_measured(monkeypatch):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1151")
    rows = speed.slow_media_rows(_target("rocm"))
    assert set(rows.values()) == {False}
    assert {"unsloth/flux-3-image-klein-gguf", "unsloth/ltx-2.5-gguf"} <= set(rows)
    assert not {"unsloth/qwen-image-2512-gguf", "unsloth/qwen-image-edit-2511-gguf", _BNB} & set(
        rows
    )


def test_a_radeon_r9700_names_only_the_ltx_videos(monkeypatch):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1201")
    assert set(speed.slow_media_rows(_target("rocm"))) == {r.lower() for r in speed.VIDEO_GGUF_ROWS}


@pytest.mark.parametrize("mib, rows", [(16304, {"unsloth/ltx-2.5-gguf": False}), (8176, {})])
def test_an_rx_9060_xt_names_only_ltx_25_and_only_with_16_gb(monkeypatch, mib, rows):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1200")
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    card = types.SimpleNamespace(total_memory = mib << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_a: card)
    assert speed.slow_media_rows(_target("rocm")) == rows


def test_t4_other_radeons_and_a_switched_off_kernel_keep_the_old_labels(monkeypatch):
    assert speed.slow_media_rows(_target(dtype = torch.float16)) == {}
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1100")
    assert speed.slow_media_rows(_target("rocm")) == {}
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
    monkeypatch.setenv(w8a8.GGUF_W8A8_ENV, "0")
    assert speed.slow_media_rows(_target()) == {}


def _kernels_on(backend):
    """What the kernels' own modules say about the environment."""
    if not gguf_compile._enabled(gguf_compile._ENV_COMPILE_DEQUANT):
        return False
    if backend == "rocm":
        return not (
            rdna.rdna_triton_disabled()
            or diffusion_speed.rocm_compile_switched_off(_target("rocm"))
        )
    return not native.eager_disabled() and all(native.load_switches())


@pytest.mark.parametrize(
    "backend, switch", [(b, name) for b, names in speed.SWITCHES.items() for name in names]
)
def test_any_switch_that_stops_the_kernels_brings_the_old_labels_back(monkeypatch, backend, switch):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1151")
    assert _kernels_on(backend) and speed.slow_media_rows(_target(backend))
    monkeypatch.setenv(switch, "0")
    assert not _kernels_on(backend) and speed.slow_media_rows(_target(backend)) == {}


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_a_pc_without_a_compiler_keeps_the_old_labels(monkeypatch, backend):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1151")
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: False)
    assert speed.slow_media_rows(_target(backend)) == {}


# In INT8 too, but not timed against the model's 16-bit row on an NVIDIA card: they keep the list's "(Slow)".
_INT8_BUT_NOT_TIMED = {
    "unsloth/Qwen-Image-GGUF",
    "unsloth/FLUX.1-schnell-GGUF",
    "unsloth/FLUX.1-dev-GGUF",
    "unsloth/FLUX.1-Kontext-dev-GGUF",
}


def test_every_listed_gguf_with_int8_kernels_is_asked_about():
    """A model that joins the INT8 route, or a new row of one that is on it, must not stay "(Slow)"."""
    rows = [g for g in _groups("IMAGE_CATALOG", "export const VIDEO_CATALOG") if len(g) > 1]
    listed = {repo for group in rows for kind, repo in group if kind == "gguf"}
    assert len(listed) > 10
    taken = {
        repo
        for repo in listed
        if gi8.takes(detect_family(repo), _target(), f"{repo}-Q4_K_M.gguf", repo)
    }
    assert taken - _INT8_BUT_NOT_TIMED == set(speed.IMAGE_GGUF_ROWS)
    assert _INT8_BUT_NOT_TIMED <= taken
    videos = {repo for g in _groups("VIDEO_CATALOG", "export const AUDIO_CATALOG") for _, repo in g}
    assert set(speed.VIDEO_GGUF_ROWS) <= videos


def test_the_slow_bitsandbytes_file_and_its_gguf_belong_to_one_model():
    groups = _groups("IMAGE_CATALOG", "export const VIDEO_CATALOG")
    for bnb, gguf in speed.SLOW_BNB_ROWS.items():
        assert any({("bnb4bit", bnb), ("gguf", gguf)} <= set(group) for group in groups)


def _main_function(name, namespace):
    """The real body of a function of ``main.py``."""
    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding = "utf-8")
    node = next(
        n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    exec(ast.get_source_segment(source, node), namespace)  # noqa: S102
    return namespace[name]


def test_a_radeon_without_dense_quant_still_gets_its_labels():
    namespace = {
        "_probe_dense_quant_supported": lambda: False,
        "_probe_slow_media_rows": lambda: {"a": False},
        "_probe_media_cards": dict,
    }
    assert _main_function("_refresh_dense_quant_capability", namespace)() is False
    assert namespace["_slow_media_rows"] == {"a": False}


@pytest.mark.parametrize(
    "cards, expected",
    [
        ([{"a": False, "b": True}], {"a": False, "b": True}),
        ([{"a": False, "b": True}, {"a": False}], {"a": False}),
        ([{"a": False}, {}], {}),
    ],
)
def test_a_pc_with_two_cards_names_only_what_both_agree_on(monkeypatch, cards, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    device = types.ModuleType("core.inference.diffusion_device")
    device.resolve_diffusion_device_target = lambda ordinal = None: ordinal or 0
    monkeypatch.setitem(sys.modules, "core.inference.diffusion_device", device)
    monkeypatch.setattr(speed, "slow_media_rows", lambda ordinal: cards[ordinal])
    assert _main_function("_probe_slow_media_rows", {})() == expected
