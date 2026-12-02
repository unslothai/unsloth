# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402,F401
    _GIB,
    _cache_launch,
    _discrete_linux_host,
    _has_moe_cache,
    _moe_cache_host,
    _ubatch_values,
    _write_gguf,
    llama_cpp_module,
)


def _spy_shares(monkeypatch):
    seen = []
    original = llama_cpp_module._moe_resident_expert_share

    def spy(shortfall, expert_bytes):
        share = original(shortfall, expert_bytes)
        seen.append(share)
        return share

    monkeypatch.setattr(llama_cpp_module, "_moe_resident_expert_share", spy)
    return seen


def _set_env(monkeypatch, env):
    for name in ("LLAMA_ARG_FIT_TARGET", "MTMD_BACKEND_DEVICE", "LLAMA_ARG_MMPROJ_OFFLOAD"):
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--fit-target", "0,6000"], {}),
        (["-fitt=0/6000"], {}),
        ([], {"LLAMA_ARG_FIT_TARGET": "0,6000"}),
        # Last wins for device 0: a later list rewrites entry 0.
        (["--fit-target", "6000", "--fit-target", "0,6000"], {}),
    ],
    ids = ["argv", "short_slash", "env", "single_then_list"],
)
def test_a_per_device_fit_target_prices_the_selected_cards_entry(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    """llama.cpp reads only margins_s[0] (common/fit.cpp): device 0's margin applies, not the max."""
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert seen and seen[-1] == pytest.approx(0.597917, abs = 1e-3), seen
    assert _has_moe_cache(cmd), cmd


def test_the_selected_cards_own_entry_is_honoured(tmp_path, _moe_cache_host, monkeypatch):
    _set_env(monkeypatch, {})
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = ["--fit-target", "6000,0"])

    assert seen and seen[-1] == pytest.approx(0.207292, abs = 1e-3), seen
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--fit-target", "0,6000", "--device", "CUDA0,CUDA1"],
        ["--fit-target", "0,6000", "--rpc", "127.0.0.1:50052"],
    ],
    ids = ["two_devices_named", "rpc_device_first"],
)
def test_a_per_device_fit_target_without_a_provable_index_is_unpriced(
    tmp_path, _moe_cache_host, monkeypatch, extra_args
):
    """A two-device list or an RPC server (RPC devices come first) means entry 0 may not be this card."""
    _set_env(monkeypatch, {})
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert all(share is None for share in seen), seen
    assert not _has_moe_cache(cmd), cmd


def _projector_launch(
    tmp_path,
    monkeypatch,
    extra_args,
    projector_gib = 6,
):
    real_launch = placement._launch

    def launch(backend, gguf, **kwargs):
        projector = _write_gguf(gguf.parent / "mmproj.gguf", architecture = "clip")
        backend._resolve_launch_mmproj_path = lambda **_kw: str(projector)
        backend._mmproj_vram_bytes = lambda path: int(projector_gib * _GIB) if path else 0
        return real_launch(backend, gguf, **kwargs)

    monkeypatch.setattr(placement, "_launch", launch)
    return _cache_launch(tmp_path, is_vision = True, extra_args = list(extra_args))


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--mmproj-offload", "--mmproj-device", "none"], {}),
        (["--mmproj-offload", "-mmdev=none"], {}),
        ([], {"LLAMA_ARG_MMPROJ_OFFLOAD": "1", "MTMD_BACKEND_DEVICE": "none"}),
        (["--mmproj-device", "none"], {"LLAMA_ARG_MMPROJ_OFFLOAD": "1"}),
        (["--no-mmproj-offload"], {}),
    ],
    ids = [
        "argv_none_last",
        "short_none_last",
        "env_pair",
        "argv_none_over_env_offload",
        "no_offload",
    ],
)
def test_a_projector_that_resolves_to_host_ram_is_not_charged_to_the_card(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    """Last placement token wins (env, then argv); device none clears mmproj_use_gpu (common/arg.cpp)."""
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _projector_launch(tmp_path, monkeypatch, extra_args)

    assert "--mmproj" in cmd, cmd
    assert seen and seen[-1] == pytest.approx(0.53125, abs = 1e-3), seen
    assert _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--mmproj-device", "none", "--mmproj-offload"], {}),
        (["--mmproj-offload"], {"MTMD_BACKEND_DEVICE": "none"}),
    ],
    ids = ["offload_after_none", "argv_offload_over_env_none"],
)
def test_a_projector_turned_back_on_is_charged_to_the_card(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _projector_launch(tmp_path, monkeypatch, extra_args)

    assert "--mmproj" in cmd, cmd
    assert seen and seen[-1] == pytest.approx(0.0, abs = 1e-3), seen
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--no-mmproj-offload", "--mmproj-device", "CUDA0"], {}),
        (["--mmproj-device", "CUDA0"], {"LLAMA_ARG_MMPROJ_OFFLOAD": "0"}),
        # A CPU name never starts: parse_device_list rejects CPU devices.
        (["--no-mmproj-offload", "--mmproj-device", "CPU"], {}),
    ],
    ids = [
        "argv_named_after_no_offload",
        "argv_named_over_env_no_offload",
        "argv_cpu_after_no_offload",
    ],
)
def test_a_named_projector_device_after_offload_off_is_unpriced(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    """Abstention on a named device must not depend on a projector size that offload-off zeroed."""
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _projector_launch(tmp_path, monkeypatch, extra_args)

    assert "--mmproj" in cmd, cmd
    assert not seen, seen
    assert cmd[cmd.index("--ubatch-size") + 1] == "2048", cmd
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "launch, extra_args, env",
    [
        (dict(ram_gib = 26), ["--fit-target", "0"], {}),
        (dict(ram_gib = 26), ["--fit-target", "0,16384"], {}),
        (dict(ram_gib = 26), [], {"LLAMA_ARG_FIT_TARGET": "0,16384"}),
        (
            dict(ram_gib = 14, size_gib = 8, expert_gib = 4, memory = [(0, 13_000, 16_000)]),
            ["--fit-target", "1024"],
            {},
        ),
        (
            dict(ram_gib = 14, size_gib = 8, expert_gib = 4, memory = [(0, 13_000, 16_000)]),
            ["--fit-target", "1024,4096"],
            {},
        ),
        (
            dict(ram_gib = 14, size_gib = 8, expert_gib = 4, memory = [(0, 13_000, 16_000)]),
            [],
            {"LLAMA_ARG_FIT_TARGET": "1024,4096"},
        ),
    ],
    ids = [
        "single_0",
        "list_0_16384",
        "env_list_0_16384",
        "single_1024",
        "list_1024_4096",
        "env_list_1024_4096",
    ],
)
def test_the_cache_admission_charges_the_selected_cards_entry(
    tmp_path, _moe_cache_host, monkeypatch, launch, extra_args, env
):
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args, **launch)

    assert seen and seen[-1] is not None, seen
    assert _has_moe_cache(cmd), cmd


def _adapter(tmp_path, gib):
    (tmp_path / "launch").mkdir(exist_ok = True)
    path = tmp_path / f"adapter_{gib}.gguf"
    with open(path, "wb") as fh:
        fh.truncate(int(gib * _GIB))
    return str(path)


@pytest.mark.parametrize(
    "flag, gib",
    [("--lora", 4), ("--control-vector", 1), ("--lora", None)],
    ids = ["lora_4gib", "control_vector_1gib", "unreadable_lora"],
)
def test_a_pass_through_adapter_leaves_the_share_unpriced(
    tmp_path, _moe_cache_host, monkeypatch, flag, gib
):
    """Adapter tensors land on the base layers' buffers after the split is sized
    (llama-adapter.cpp), so which experts they displace is unknown: abstain."""
    _set_env(monkeypatch, {})
    path = _adapter(tmp_path, gib or 0)
    if gib is None:
        path += ".missing"
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path / "launch", extra_args = [flag, path])

    assert all(share is None for share in seen), seen
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert not _has_moe_cache(cmd), cmd


def test_an_empty_adapter_keeps_the_share(tmp_path, _moe_cache_host, monkeypatch):
    _set_env(monkeypatch, {})
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path / "launch", extra_args = ["--lora", _adapter(tmp_path, 0)])

    assert seen and seen[-1] == pytest.approx(0.53125, abs = 1e-3), seen
    assert _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--fit-target", "foo"], {}),
        (["--fit-target", "foo"], {"LLAMA_ARG_FIT_TARGET": "1024"}),
        (["-fitt=0,foo"], {}),
        (["--fit-target", "-512"], {}),
        ([], {"LLAMA_ARG_FIT_TARGET": "foo"}),
        ([], {"LLAMA_ARG_FIT_TARGET": "-512"}),
    ],
    ids = ["argv", "argv_over_env", "argv_list", "argv_negative", "env", "env_negative"],
)
def test_an_unreadable_fit_target_leaves_the_share_unpriced(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    """std::stoull throws on "foo" and wraps "-512" (common/arg.cpp): falling back to Studio's
    value or the env would price a margin the child never applies."""
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert all(share is None for share in seen), seen
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [(["--fit-target", "1024"], {}), ([], {"LLAMA_ARG_FIT_TARGET": "1024"}), ([], {})],
    ids = ["argv", "env", "unset"],
)
def test_a_readable_fit_target_keeps_the_share(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    _set_env(monkeypatch, env)
    seen = _spy_shares(monkeypatch)
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert seen and seen[-1] == pytest.approx(0.53125, abs = 1e-3), seen
    assert _has_moe_cache(cmd), cmd


def test_a_launch_with_nothing_spilled_says_so(tmp_path, _moe_cache_host, monkeypatch):
    """Share 1.0 skips the raise with its own reason, not a "100% -> 100%" movement."""
    lines = []
    monkeypatch.setattr(
        llama_cpp_module.logger,
        "info",
        lambda msg, *a, **kw: lines.append(msg % a if a else msg),
    )
    monkeypatch.setattr(llama_cpp_module, "_moe_resident_expert_share", lambda *_a: 1.0)
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 14_000, 32_000)])

    assert "2048" not in _ubatch_values(cmd), cmd
    assert any("keeps every routed expert on the GPU" in line for line in lines), lines
    assert not any("resident share" in line for line in lines), lines


def test_a_zero_layer_drafter_with_gpu_tensor_overrides_is_unpriced(
    tmp_path, _moe_cache_host, monkeypatch
):
    """A GPU -otd keeps drafter weights on the card whatever -ngld says, so the share abstains."""
    _set_env(monkeypatch, {})
    _cmd, cpu = placement._drafter_cache_launch(
        tmp_path / "cpu", monkeypatch, ["-ngld", "0", "-otd", ".*=CPU"]
    )
    assert cpu and cpu[-1] is not None, cpu

    cmd, seen = placement._drafter_cache_launch(
        tmp_path / "gpu", monkeypatch, ["-ngld", "0", "-otd", ".*=CUDA0"]
    )
    assert all(share is None for share in seen), seen
    assert not _has_moe_cache(cmd), cmd
