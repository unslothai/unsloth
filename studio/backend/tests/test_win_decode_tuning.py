# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import ctypes
import inspect
import sys
import types

import pytest

from core.inference import llama_cpp as L
from utils import subprocess_compat as SC

WIN = dict(platform = "win32", backend = "cuda", full_offload = True, n_gpus = 1, geforce = True)


def keepalive(env, **over):
    kw = dict(WIN)
    kw.update(over)
    return L._win_cuda_keepalive_value(env, **kw)


def test_keepalive_default_on_for_one_windows_cuda_gpu():
    assert L._WIN_CUDA_KEEPALIVE_DEFAULT is True
    assert keepalive({}) == "1"


@pytest.mark.parametrize("value", ["0", "off", "OFF", "false", "no", " 0 "])
def test_keepalive_kill_switch(value):
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: value}) is None


@pytest.mark.parametrize("value", ["", "1", "on", "yes", "garbage"])
def test_keepalive_non_off_values_keep_default(value):
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: value}) == "1"


@pytest.mark.parametrize(
    "over",
    [
        dict(platform = "linux"),
        dict(platform = "darwin"),
        dict(backend = "vulkan"),
        dict(backend = "rocm"),
        dict(backend = "sycl"),
        dict(backend = "unified"),
        dict(backend = "metal"),
        dict(full_offload = False),
        dict(n_gpus = 0),
        dict(n_gpus = 2),
    ],
)
def test_keepalive_gates(over):
    assert keepalive({}, **over) is None


@pytest.mark.parametrize("over", [dict(platform = "linux"), dict(full_offload = False), dict(n_gpus = 2)])
@pytest.mark.parametrize("geforce", [True, False])
def test_keepalive_opt_in_keeps_the_other_gates(over, geforce):
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: "1"}, geforce = geforce, **over) is None


def test_keepalive_default_skips_non_geforce_cards():
    assert keepalive({}, geforce = False) is None
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: "auto"}, geforce = False) is None


@pytest.mark.parametrize("value", ["1", "on", "ON", "true", "yes", " 1 "])
def test_keepalive_explicit_opt_in_on_any_card(value):
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: value}, geforce = False) == "1"


@pytest.mark.parametrize("value", ["0", "off"])
def test_keepalive_kill_switch_on_any_card(value):
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: value}, geforce = False) is None


@pytest.mark.parametrize(
    "name, geforce",
    [
        ("NVIDIA GeForce RTX 5090", True),
        ("NVIDIA GeForce RTX 4090 Laptop GPU", True),
        ("NVIDIA GeForce RTX 3060", True),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", False),
        ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", False),
        ("NVIDIA RTX 6000 Ada Generation", False),
        ("NVIDIA RTX A6000", False),
        ("Quadro RTX 8000", False),
        ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", False),
        ("NVIDIA L40S", False),
    ],
)
def test_keepalive_card_class(name, geforce):
    assert bool(L._WIN_CUDA_KEEPALIVE_GPU_RE.search(name.lower())) is geforce


@pytest.mark.parametrize(
    "name, geforce",
    [
        ("NVIDIA GeForce RTX 5090", True),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", False),
    ],
)
def test_keepalive_card_class_without_torch(monkeypatch, name, geforce):
    monkeypatch.setitem(sys.modules, "torch", None)
    B = L.LlamaCppBackend
    monkeypatch.setattr(B, "_cuda_device_info", staticmethod(lambda: [("", False, 32 << 30, name)]))
    monkeypatch.setattr(B, "_resolve_visible_physical_ids", staticmethod(lambda: None))
    assert (
        B._all_selected_gpus_match(L._WIN_CUDA_KEEPALIVE_GPU_RE, [0], need_torch = False) is geforce
    )
    assert B._all_selected_gpus_match(L._WIN_CUDA_KEEPALIVE_GPU_RE, [0]) is False


def test_keepalive_card_class_wired_to_selected_gpus():
    src = inspect.getsource(L)
    call = src.index("_win_keepalive = _win_cuda_keepalive_value(\n")
    seg = src[call : call + 400]
    assert "LlamaCppBackend._all_selected_gpus_match(" in seg
    assert "_WIN_CUDA_KEEPALIVE_GPU_RE, gpu_indices, need_torch = False" in seg


@pytest.mark.parametrize("user", ["0", "1", ""])
def test_keepalive_user_value_wins(user):
    assert keepalive({L._GGML_CUDA_KEEPALIVE_ENV: user}) is None


def test_keepalive_default_off_switch(monkeypatch):
    monkeypatch.setattr(L, "_WIN_CUDA_KEEPALIVE_DEFAULT", False)
    assert keepalive({}) is None
    assert keepalive({L._WIN_CUDA_KEEPALIVE_ENV: "1"}) == "1"


def test_keepalive_wired_inside_windows_full_offload_block():
    src = inspect.getsource(L)
    block = src.index('env.setdefault("OMP_WAIT_POLICY", "PASSIVE")')
    head = src.rindex('if sys.platform == "win32" and full_offload_tuning_active:', 0, block)
    call = src.index("_win_cuda_keepalive_value(\n", block)
    assert head < block < call
    seg = src[block : call + 1400]
    assert "backend = self._mtp_draft_gpu_backend(binary)" in seg
    assert "env[_GGML_CUDA_KEEPALIVE_ENV] = _win_keepalive" in seg
    # still inside the same Windows block: nothing dedents back to the block's own level in between
    lines = src[head:call].splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    assert all(not ln.strip() or len(ln) - len(ln.lstrip()) > indent for ln in lines[1:])


def _cuda_lib(
    tmp_path,
    *names,
    lib = "ggml-cuda.dll",
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    (tmp_path / lib).write_bytes(b"x\0" + b"".join(n.encode() + b"\0" for n in names))
    return tmp_path


@pytest.fixture
def pause_lib(tmp_path):
    return _cuda_lib(tmp_path, "GGML_CUDA_KEEPALIVE", L._GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV)


def pause(env, lib_dir):
    return L._win_cuda_keepalive_prompt_pause_value(env, lib_dir = lib_dir)


def test_keepalive_prompt_pause_default_on_with_a_pause_build(pause_lib):
    assert L._WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_DEFAULT is True
    assert pause({}, pause_lib) == "1"


@pytest.mark.parametrize("lib", ["ggml-cuda.dll", "libggml-cuda.so", "libggml-cuda.so.0"])
def test_keepalive_prompt_pause_library_names(tmp_path, lib):
    assert pause({}, _cuda_lib(tmp_path, L._GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV, lib = lib)) == "1"


def test_keepalive_prompt_pause_needs_the_build_to_read_it(tmp_path):
    assert pause({}, _cuda_lib(tmp_path / "old", "GGML_CUDA_KEEPALIVE")) is None
    # the name inside a longer string (a log line) is not the getenv literal
    assert (
        pause({}, _cuda_lib(tmp_path / "log", "(GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=0 disables)"))
        is None
    )
    wrong = _cuda_lib(tmp_path / "wrong", L._GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV, lib = "llama.dll")
    assert pause({}, wrong) is None
    assert pause({}, None) is None
    assert pause({}, tmp_path / "missing") is None


@pytest.mark.parametrize("value", ["0", "off", "OFF", "false", "no", " 0 "])
def test_keepalive_prompt_pause_kill_switch(pause_lib, value):
    assert pause({L._WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV: value}, pause_lib) is None


@pytest.mark.parametrize("value", ["", "1", "on", "yes", "garbage"])
def test_keepalive_prompt_pause_non_off_values_keep_default(pause_lib, value):
    assert pause({L._WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV: value}, pause_lib) == "1"


@pytest.mark.parametrize("user", ["0", "1", ""])
def test_keepalive_prompt_pause_user_value_wins(pause_lib, user):
    assert pause({L._GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV: user}, pause_lib) is None


def test_keepalive_prompt_pause_default_off_switch(pause_lib, monkeypatch):
    monkeypatch.setattr(L, "_WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_DEFAULT", False)
    assert pause({}, pause_lib) is None
    assert pause({L._WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV: "1"}, pause_lib) == "1"


def test_keepalive_prompt_pause_is_off_by_default_on_qwen4(pause_lib):
    value = lambda env, arch: L._win_cuda_keepalive_prompt_pause_value(
        env, lib_dir = pause_lib, architecture = arch
    )
    assert value({}, "qwen4exp") is None
    for arch in ("gemma4", "qwen35", "inkling2", None):
        assert value({}, arch) == "1"
    # the Studio switch still turns it on
    assert value({L._WIN_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV: "1"}, "qwen4exp") == "1"


def test_keepalive_prompt_pause_wired_only_with_our_keepalive():
    src = inspect.getsource(L)
    ours = src.index("env[_GGML_CUDA_KEEPALIVE_ENV] = _win_keepalive")
    guard = src.rindex("if _win_keepalive is not None:", 0, ours)
    call = src.index("_win_cuda_keepalive_prompt_pause_value(\n", ours)
    put = src.index("env[_GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV] = _win_ka_pause", call)
    assert guard < ours < call < put
    assert "lib_dir = _llama_lib_dir(binary) if binary else None" in src[call:put]
    lines = src[guard:put].splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    assert all(not ln.strip() or len(ln) - len(ln.lstrip()) > indent for ln in lines[1:])
    assert src.count("[_GGML_CUDA_KEEPALIVE_PROMPT_PAUSE_ENV] =") == 1


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin"])
def test_no_power_throttle_only_windows(platform):
    assert L._win_no_power_throttle_wanted({}, platform = platform) is False


def test_no_power_throttle_default_and_switch(monkeypatch):
    assert L._WIN_NO_POWER_THROTTLE_DEFAULT is True
    assert L._win_no_power_throttle_wanted({}, platform = "win32") is True
    assert (
        L._win_no_power_throttle_wanted({L._WIN_NO_POWER_THROTTLE_ENV: "1"}, platform = "win32")
        is True
    )
    for v in ("0", "off", "false", "no"):
        assert (
            L._win_no_power_throttle_wanted({L._WIN_NO_POWER_THROTTLE_ENV: v}, platform = "win32")
            is False
        )
    monkeypatch.setattr(L, "_WIN_NO_POWER_THROTTLE_DEFAULT", False)
    assert L._win_no_power_throttle_wanted({}, platform = "win32") is False
    assert (
        L._win_no_power_throttle_wanted({L._WIN_NO_POWER_THROTTLE_ENV: "1"}, platform = "win32")
        is True
    )


def test_no_power_throttle_child_calls_helper_on_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_windows_disable_power_throttling", lambda p: calls.append(p) or 0x5)
    proc = types.SimpleNamespace(pid = 42)
    assert L._win_no_power_throttle_child(proc, {L._WIN_NO_POWER_THROTTLE_ENV: "1"}) == 0x5
    assert L._win_no_power_throttle_child(proc, {}) == 0x5  # on by default
    assert calls == [proc, proc]
    monkeypatch.setattr(L, "_WIN_NO_POWER_THROTTLE_DEFAULT", False)
    assert L._win_no_power_throttle_child(proc, {}) == 0
    assert calls == [proc, proc]
    assert L._win_no_power_throttle_child(proc, {L._WIN_NO_POWER_THROTTLE_ENV: "0"}) == 0
    assert calls == [proc, proc]


def test_no_power_throttle_child_never_raises(monkeypatch):
    monkeypatch.setattr(L.sys, "platform", "win32")

    def boom(_p):
        raise OSError("no")

    monkeypatch.setattr(L, "_windows_disable_power_throttling", boom)
    assert (
        L._win_no_power_throttle_child(
            types.SimpleNamespace(pid = 1), {L._WIN_NO_POWER_THROTTLE_ENV: "1"}
        )
        == 0
    )


def test_no_power_throttle_child_off_windows_is_noop(monkeypatch):
    monkeypatch.setattr(L.sys, "platform", "linux")
    monkeypatch.setattr(
        L, "_windows_disable_power_throttling", lambda p: pytest.fail("called off Windows")
    )
    assert L._win_no_power_throttle_child(types.SimpleNamespace(pid = 1), {}) == 0


def test_both_llama_server_spawns_opt_out():
    src = inspect.getsource(L)
    assert src.count("_win_no_power_throttle_child(_spawned, env)") == 1
    assert src.count("_win_no_power_throttle_child(_spawned, _attempt_env)") == 1
    for needle in (
        "_win_no_power_throttle_child(_spawned, env)",
        "_win_no_power_throttle_child(_spawned, _attempt_env)",
    ):
        i = src.index(needle)
        assert "self._process = _spawned" in src[i - 400 : i]


def test_helper_off_windows_returns_zero(monkeypatch):
    monkeypatch.setattr(SC.sys, "platform", "linux")
    assert SC.windows_disable_power_throttling(types.SimpleNamespace(_handle = 1)) == 0


class _FakeKernel32:
    def __init__(self, accept):
        self.accept = accept
        self.seen = []
        outer = self

        class _Fn:
            argtypes = None
            restype = None

            def __call__(self, handle, cls, pstate, size):
                st = ctypes.cast(pstate, ctypes.POINTER(ctypes.c_ulong * 3)).contents
                outer.seen.append((cls, st[0], st[1], st[2], size))
                return 1 if st[1] in outer.accept else 0

        self.SetProcessInformation = _Fn()


@pytest.mark.parametrize("accept, want", [({0x5, 0x1}, 0x5), ({0x1}, 0x1), (set(), 0)])
def test_helper_masks_on_windows(monkeypatch, accept, want):
    k32 = _FakeKernel32(accept)
    monkeypatch.setattr(SC.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error = False: k32, raising = False)
    assert SC.windows_disable_power_throttling(types.SimpleNamespace(_handle = 1234)) == want
    from ctypes import wintypes

    # ProcessPowerThrottling, version 1, both bits, state 0; 12 bytes on Windows (ULONG is 8 bytes on LP64 hosts)
    assert k32.seen[0] == (4, 1, 0x5, 0, 3 * ctypes.sizeof(wintypes.ULONG))
    if want != 0x5:
        assert k32.seen[1][2] == 0x1


def test_helper_without_handle(monkeypatch):
    monkeypatch.setattr(SC.sys, "platform", "win32")
    assert SC.windows_disable_power_throttling(object()) == 0


@pytest.mark.skipif(sys.platform != "win32", reason = "real SetProcessInformation call")
def test_helper_real_child_on_windows():
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert SC.windows_disable_power_throttling(child) in (0x5, 0x1)
    finally:
        child.kill()
        child.wait()


@pytest.mark.skipif(sys.platform != "win32", reason = "real GetProcessInformation readback")
def test_default_launch_opts_real_child_out_on_windows(monkeypatch):
    import ctypes
    import subprocess
    from ctypes import wintypes

    monkeypatch.delenv(L._WIN_NO_POWER_THROTTLE_ENV, raising = False)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert L._win_no_power_throttle_child(child, {}) in (0x5, 0x1)

        class State(ctypes.Structure):
            _fields_ = [(n, wintypes.ULONG) for n in ("Version", "ControlMask", "StateMask")]

        k32 = ctypes.WinDLL("kernel32", use_last_error = True)
        get_info = k32.GetProcessInformation
        get_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        get_info.restype = wintypes.BOOL
        state = State(1, 0, 0)
        # ProcessPowerThrottling = 4
        if get_info(
            wintypes.HANDLE(int(child._handle)), 4, ctypes.byref(state), ctypes.sizeof(state)
        ):
            assert state.ControlMask & 0x1 and not state.StateMask & 0x1
    finally:
        child.kill()
        child.wait()


def test_widened_retry_turns_studio_keepalive_off(monkeypatch):
    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.delenv(L._CUDA_KEEPALIVE_OFF_SWITCH, raising = False)

    def off(env, ours):
        return L._cuda_keepalive_off_env(
            env, gpu_backend = "cuda", n_devices = 1, studio_keepalive = ours
        )

    wide = {"CUDA_VISIBLE_DEVICES": "0,1", L._GGML_CUDA_KEEPALIVE_ENV: "1"}
    assert off(wide, True)[L._GGML_CUDA_KEEPALIVE_ENV] == "0"
    # a user value stands
    assert off(wide, False) is None
    assert off({**wide, L._GGML_CUDA_KEEPALIVE_ENV: "2"}, True) is None
    # one visible card keeps Studio's value
    assert off({**wide, "CUDA_VISIBLE_DEVICES": "1"}, True) is None


def test_spawn_passes_studio_keepalive_flag():
    src = inspect.getsource(L)
    assert src.count("studio_keepalive = _win_keepalive_ours") == 1
    assert src.count("_win_keepalive_ours = True") == 1
    assert src.index("_win_keepalive_ours = False") < src.index("_win_keepalive_ours = True")
