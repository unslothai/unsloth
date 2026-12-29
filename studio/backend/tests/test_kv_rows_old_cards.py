# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Cards that run code older than Turing have no kernel that reads a prompt through K/V row lists."""

import json
import sys

import pytest

from core.inference.llama_cpp import LlamaCppBackend

ROWS = {"LLAMA_KV_ROWS_DISABLE": "1"}
KERNEL = {"GGML_CUDA_FA_VEC_Q": "0"}
LEGACY = [50, 52, 60, 61]


def _build(
    tmp_path,
    gpu = "cuda",
    sms = LEGACY,
):
    suffix = ".dll" if sys.platform == "win32" else ".so"
    prefix = "" if sys.platform == "win32" else "lib"
    for name in ("ggml-base", f"ggml-{gpu}"):
        (tmp_path / f"{prefix}{name}{suffix}").write_bytes(b"")
    if sms is not None:
        info = {"supported_sms": [str(s) for s in sms]}
        (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(json.dumps(info))
    binary = tmp_path / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    binary.write_bytes(b"")
    return str(binary)


@pytest.fixture(autouse = True)
def _plain_host(monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(LlamaCppBackend, "_MIG_DEVICE_SNAPSHOT", None, raising = False)


def _smi(monkeypatch, sms):
    """nvidia-smi rows, card i with uuid GPU-<i>; an SM of None is a card that reports no capability."""
    from utils.hardware import nvidia

    cap = {i: "[N/A]" if sm is None else f"{sm // 10}.{sm % 10}" for i, sm in sms.items()}

    def rows(fields, **_kwargs):
        value = {"index": str, "compute_cap": cap.get, "uuid": lambda i: f"GPU-{i}"}
        return [[value[f](i) for f in fields.split(",")] for i in sms]

    monkeypatch.setattr(nvidia, "query_rows", rows)
    nvidia._uuid_mask_cache.clear()


def _env(
    monkeypatch,
    binary,
    sms,
    ids = None,
    env = None,
    args = (),
    **kwargs,
):
    _smi(monkeypatch, sms)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", **(env or {})}
    got = backend._old_card_attention_spawn_env([binary, "-m", "m.gguf", *args], env, ids, **kwargs)
    if got is None:
        return None
    assert got.pop("CUDA_DEVICE_ORDER") == env["CUDA_DEVICE_ORDER"]
    return got


def _sms(monkeypatch, sms):
    value = None if sms is None else frozenset(sms)
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_cuda_sms", staticmethod(lambda binary = None: value)
    )


@pytest.mark.parametrize("sm", [50, 52, 60])
@pytest.mark.parametrize("sms", [LEGACY, None])
def test_without_8_bit_dot_product_the_kernel_goes(tmp_path, monkeypatch, sm, sms):
    binary = _build(tmp_path)
    _sms(monkeypatch, sms)
    assert _env(monkeypatch, binary, {0: sm}, env = {"KEEP": "1"}) == {"KEEP": "1", **KERNEL}


@pytest.mark.parametrize("sm", [75, 80, 86, 89, 90, 120])
def test_turing_and_newer_keep_row_lists(tmp_path, monkeypatch, sm):
    binary = _build(tmp_path)
    _sms(monkeypatch, [75, 80, 86, 89, 90, 120])
    assert _env(monkeypatch, binary, {0: sm}) is None


def test_new_card_on_the_legacy_build_runs_pascal_code(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, {0: 86}) == ROWS


def test_one_old_card_among_several_is_enough(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    caps = {0: 86, 1: 61}
    assert _env(monkeypatch, binary, caps) == ROWS
    assert _env(monkeypatch, binary, caps, (0, 1)) == ROWS
    assert _env(monkeypatch, binary, caps, (1,)) == ROWS
    assert _env(monkeypatch, binary, caps, (0,)) is None


@pytest.mark.parametrize(
    ("sm", "sms"), [(61, LEGACY), (61, None), (70, [70, 75, 80, 86, 89]), (70, None)]
)
def test_pascal_and_volta_only_drop_the_lists(tmp_path, monkeypatch, sm, sms):
    binary = _build(tmp_path)
    _sms(monkeypatch, sms)
    assert _env(monkeypatch, binary, {0: sm}) == ROWS


def test_four_pascal_cards(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, dict.fromkeys(range(4), 61), (0, 1, 2, 3)) == ROWS


def test_other_backends_and_cpu_loads_keep_row_lists(tmp_path, monkeypatch):
    _sms(monkeypatch, None)
    for gpu in ("vulkan", "hip"):
        (tmp_path / gpu).mkdir()
        assert _env(monkeypatch, _build(tmp_path / gpu, gpu = gpu), {0: 61}) is None
    binary = _build(tmp_path)
    assert _env(monkeypatch, binary, {0: 61}, ()) is None
    assert _env(monkeypatch, binary, {0: 61}, cpu_only = True) is None


def test_unknown_card_or_own_setting_is_left_alone(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, {}) is None
    assert _env(monkeypatch, binary, {0: 61}, (3,)) is None
    assert _env(monkeypatch, binary, {0: 61}, env = ROWS) is None
    assert _env(monkeypatch, binary, {0: 61}, env = KERNEL) is None
    on = {"GGML_CUDA_FA_VEC_Q": "1"}
    assert _env(monkeypatch, binary, {0: 60}, env = on) == {**on, **ROWS}


def test_a_card_the_package_has_no_code_for_does_not_count(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [75, 80, 86, 89, 90, 120])
    assert _env(monkeypatch, binary, {0: 61, 1: 86}) is None
    assert _env(monkeypatch, binary, {0: 61}) is None


@pytest.mark.parametrize("new", [75, 86, 120])
def test_visible_devices_mask_names_the_cards(tmp_path, monkeypatch, new):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86, 120])
    cards = {0: new, 1: 61}
    for mask, want in {"0": None, "1": ROWS, "1,0": ROWS, "GPU-0": None, "GPU-1": ROWS}.items():
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _env(monkeypatch, binary, cards) == want, mask
    for mask in ("", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _env(monkeypatch, binary, {0: 61}) is None


@pytest.mark.parametrize("mask", ["0", "1", "0,1", "GPU-0", "GPU-1"])
@pytest.mark.parametrize("ids", [None, (0,), (1,)])
def test_mask_in_cuda_order_counts_only_when_every_card_is_old(tmp_path, monkeypatch, mask, ids):
    binary = _build(tmp_path)
    _sms(monkeypatch, [50, 60, 61, 75, 86])
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    env = {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}
    assert _env(monkeypatch, binary, {0: 86, 1: 61}, ids, env = env) is None
    assert _env(monkeypatch, binary, {0: 61, 1: 61}, ids, env = env) == ROWS
    assert _env(monkeypatch, binary, {0: 60, 1: 60}, ids, env = env) == KERNEL


def test_unreadable_mask_beside_a_new_card(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-gone")
    assert _env(monkeypatch, binary, {0: 86, 1: 61}) is None


@pytest.mark.parametrize(
    ("args", "env", "want"),
    [
        (["--device", "CUDA0"], {}, None),
        (["--device", "CUDA1"], {}, ROWS),
        (["--device", "CUDA0,CUDA1"], {}, ROWS),
        ([], {"LLAMA_ARG_DEVICE": "CUDA0"}, None),
        (["--split-mode", "none", "--main-gpu", "0"], {}, None),
        (["--split-mode", "none", "--main-gpu", "1"], {}, ROWS),
        (["--device", "CUDA1,CUDA0", "--split-mode", "none", "--main-gpu", "1"], {}, None),
        (["--device", "CUDA0", "--spec-draft-device", "CUDA1"], {}, ROWS),
        (["--device", "CUDA1"], {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, None),
        (["--device", "Other0"], {}, None),
    ],
)
def test_named_device_beside_an_old_card(tmp_path, monkeypatch, args, env, want):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    assert _env(monkeypatch, binary, {0: 86, 1: 61}, args = args, env = env) == want


def test_named_device_counts_in_the_childs_order(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    cards = {0: 86, 1: 61}
    assert _env(monkeypatch, binary, cards, (1, 0), args = ["--device", "CUDA1"]) is None
    assert _env(monkeypatch, binary, cards, (1, 0), args = ["--device", "CUDA0"]) == ROWS


def test_card_without_a_reported_capability(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    assert _env(monkeypatch, binary, {0: None}) is None
    assert _env(monkeypatch, binary, {0: None, 1: 86}) is None
    assert _env(monkeypatch, binary, {0: None, 1: 61}) == ROWS


def test_both_launch_paths_ask():
    import inspect

    from core.inference import llama_cpp
    assert inspect.getsource(llama_cpp).count("= self._old_card_attention_spawn_env(") == 2
