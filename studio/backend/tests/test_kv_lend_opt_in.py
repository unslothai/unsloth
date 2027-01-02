# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import dataclasses
import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

ENV = "LLAMA_KV_LEND"
SWITCH = "UNSLOTH_KV_LEND"
CACHE = ["--moe-cache-mib", "auto"]
G12 = ["-c", "133888", "-np", "2", "--fit", "on", *CACHE]
I12 = ["-c", "54784", "-np", "1", "--fit", "on", *CACHE]
I8 = ["-c", "98560", "-np", "1", "--fit", "on", "--load-mode", "none", *CACHE]
I16 = ["-c", "74752", "-np", "2", "--kv-unified", "--fit", "on", *CACHE]
FREE12 = (12015,)


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.env, raising = False)
        monkeypatch.delenv(row.switch, raising = False)
    _clear()
    yield
    _clear()


# KEEP is the last growth fix's log text; the build before it only has KEEP_OLD.
KEEP = b"%s: KV lend: a MoE cache of %.2f MiB leaves only %.2f MiB of device memory free, %.2f MiB are kept"
KEEP_OLD = b"%s: KV lend: growth failed: %u -> %u cells do not fit"
KEPT = b"%s: KV lend: MoE cache kept (LLAMA_KV_LEND_KEEP): %zu of %zu experts stay"


def _build(
    tmp_path: Path,
    marker: bool = True,
    keep: bool = True,
    kept: bool = False,
) -> str:
    # LLAMA_KV_LEND_COMPACT alone (no NUL right after the name) is not the switch.
    keys = (
        [ENV, "LLAMA_KV_LEND_COMPACT"] if marker else ["LLAMA_KV_LEND_COMPACT", "LLAMA_KV_UNIFIED"]
    )
    data = b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
    data += (KEEP if keep else KEEP_OLD) + b"\0" + (KEPT + b"\0") * kept
    (tmp_path / "libllama.so.1.1.1").write_bytes(data)
    (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _run(
    binary,
    args,
    env = None,
    arch = "gemma4",
    backend = "cuda",
    n_gpus = 1,
    free = FREE12,
    model = "m.gguf",
    **kw,
):
    env = {} if env is None else env
    cmd = [binary, "-m", model, *args]
    done = lc._pin_opt_in_env(
        cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus, gpu_free_mib = free, **kw
    )
    return [d for d in done if d == ENV], env


def test_measured_12gb_plan_gets_the_measured_cells(tmp_path):
    done, env = _run(_build(tmp_path), G12)
    assert done == [ENV] and env[ENV] == "20480"
    assert int(env[ENV]) < int(G12[1])


@pytest.mark.parametrize("arch", ["inkling2", "inkling2_loop"])
def test_inkling_2_lends_on_16gb_cuda(tmp_path, arch):
    binary = _build(tmp_path)
    # 12 GB is not measured on the build with the growth fix.
    assert _run(binary, I12, arch = arch) == ([], {})
    assert _run(binary, I16, arch = arch, free = FREE16)[1][ENV] == "20480"
    assert _run(binary, I16, arch = arch, free = FREE24) == ([], {})
    assert _run(binary, I16, arch = arch, backend = "rocm", free = FREE16) == ([], {})


INKLING_SETS = {
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "20480",
}
INKLING_Q3 = [
    "-m", "Inkling-2-Mini-UD-Q3_K_XL.gguf", "-c", "145920", "--parallel", "2", "--kv-unified", "--fit", "on",
    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--load-mode", "none", *CACHE,
    "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
]  # fmt: skip


def test_inkling_2_lends_on_16gb_under_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_windows", lambda: True)
    binary = _build(tmp_path, kept = True)

    def lent(
        extra = (),
        free = 14500,
        arch = "inkling2_loop",
        sm = 120,
        **kw,
    ):
        return _run(binary, [*INKLING_Q3, *extra], arch = arch, free = (free,), cuda_sm = sm, **kw)[1]

    want = {ENV: "40960", **INKLING_SETS}
    assert lent() == {}  # a llama.cpp that frees the logits too soon
    _repaired(binary)
    # With pictures: the encoder is in RAM there.
    assert lent(["--mmproj", "mmproj-F16.gguf", "--no-mmproj-offload"]) == want
    assert lent() == lent(arch = "inkling2") == lent(["--ubatch-size", "512"]) == want
    assert lent(free = 14337) == lent(free = 15360) == lent(["-c", "81920"]) == want
    for extra in (
        ["-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf"], ["-c", "81664"], ["--parallel", "4"], ["--parallel", "1"],
        ["--cache-type-v", "f16"], ["--no-kv-unified"], ["--fit", "off"], ["--ubatch-size", "1024"],
        ["--spec-draft-n-max", "3"], ["--spec-type", "ngram-mod"], ["--load-mode", "mmap"],
        ["--moe-cache-mib", "4096"],
    ):  # fmt: skip
        assert lent(extra) == {}, extra
    assert (
        lent(sm = 86)
        == lent(sm = 89)
        == lent(free = 14336)
        == lent(backend = "rocm")
        == lent(n_gpus = 2)
        == {}
    )
    # A card with nothing on it: a context typed by the user lends as before.
    assert lent(free = 15361) == {ENV: "20480", SHARE: "0"}
    monkeypatch.setenv(SWITCH, "0")
    assert lent() == {}
    monkeypatch.delenv(SWITCH)
    monkeypatch.setattr(lc, "_x86_64_windows", lambda: False)
    assert lent() == {}


def test_inkling_2_lends_on_a_16gb_rtx_50_beside_a_desktop(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_x86_64_windows", lambda: False)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    binary = _build(tmp_path, kept = True)

    def lent(
        extra = (),
        free = 14463,
        arch = "inkling2_loop",
        sm = 120,
        link = 15.754,
        **kw,
    ):
        kw |= {"cuda_sm": sm, "link_gbps": link}
        return _run(
            binary,
            [*INKLING_Q3, "-c", "152064", "--fit-target", "640", *extra],
            arch = arch,
            free = (free,),
            **kw,
        )[1]

    want = {ENV: "40960", **INKLING_SETS}
    assert lent() == {}  # a llama.cpp that frees the logits too soon
    _repaired(binary)
    assert lent(["--mmproj", "mmproj-F16.gguf", "--no-mmproj-offload"]) == want
    assert lent() == lent(arch = "inkling2") == lent(["--ubatch-size", "512"]) == want
    assert lent(free = 14337) == lent(free = 15360) == want
    assert lent(["-c", "131073"]) == lent(["-c", "163840"]) == want
    for extra in (
        ["-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf"], ["-c", "131072"], ["-c", "163841"], ["--parallel", "4"],
        ["--parallel", "1"], ["--cache-type-v", "f16"], ["--no-kv-unified"], ["--fit", "off"],
        ["--ubatch-size", "1024"], ["--spec-draft-n-max", "3"], ["--spec-type", "ngram-mod"],
        ["--load-mode", "mmap"], ["--moe-cache-mib", "4096"], ["--fit-target", "1024"],
    ):  # fmt: skip
        assert lent(extra) == {}, extra
    assert lent(sm = 89) == lent(sm = 86) == lent(free = 14336) == lent(link = 7.877) == {}
    assert lent(backend = "rocm") == lent(n_gpus = 2) == {}
    # A card with nothing on it: a context typed by the user lends as before.
    assert lent(free = 15361)[ENV] == "20480"
    # Switched on by hand, it still needs the card that was measured.
    monkeypatch.setenv(SWITCH, "on")
    assert lent() == want and lent(sm = 89).get(ENV) != "40960"
    monkeypatch.setenv(SWITCH, "0")
    assert lent() == {}
    monkeypatch.delenv(SWITCH)
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "off")
    assert lent() == {}
    monkeypatch.delenv("UNSLOTH_MEASURED_RESERVE")
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert lent() == {}
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert lent() == {}


@pytest.mark.parametrize(
    "free, on",
    [((6656,), False), ((6657,), True), ((7877,), True), ((8192,), True), ((8193,), False)],
)
def test_inkling_2_lends_on_8gb_cuda(tmp_path, free, on):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    old, new = _build(old), _build(new, kept = True)
    run = lambda binary, args = I8, **kw: _run(binary, args, arch = "inkling2_loop", free = free, **kw)[1]
    assert run(old) == ({ENV: "20480", SHARE: "0"} if on else {})
    assert run(new) == (KEPT_SET if on else {})
    assert run(new, backend = "rocm") == run(new, n_gpus = 2) == {}
    assert run(new, ["-c", "32768", "--load-mode", "none", *CACHE]) == {}
    # Memory-mapped experts upload too slowly to earn the growth back.
    mapped = [a for a in I8 if a not in ("--load-mode", "none")]
    assert run(old, mapped) == run(new, mapped) == run(new, [*mapped, "--mlock"]) == {}


INK12 = [
    "-c",
    "155904",
    "--parallel",
    "1",
    "--ubatch-size",
    "2048",
    "--fit",
    "on",
    "--load-mode",
    "none",
]
INK12 += ["--spec-type", "ngram-mod", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", *CACHE]


def _but(flag, value):
    args = [*INK12]
    args[args.index(flag) + 1] = value
    return args


def _ink12(
    binary,
    args = INK12,
    model = "Inkling-2-Mini-UD-Q3_K_XL.gguf",
    **kw,
):
    launch = {
        "backend": "cuda",
        "n_gpus": 1,
        "gpu_free_mib": (11741,),
        "cuda_sm": 120,
        "link_gbps": 15.754,
        **kw,
    }
    env = dict(launch.pop("env", {}))
    done = lc._pin_opt_in_env(
        [binary, "-m", model, *args], env, architecture = "inkling2_loop", **launch
    )
    return env if ENV in done else {}


def test_inkling_2_lends_on_a_12gb_rtx_40_or_50(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    old, new = _build(tmp_path / "old", kept = True), _repaired(_build(tmp_path / "new", kept = True))
    lent = {ENV: "20480", **dict(lc._KV_LEND_KEEP_SETS)}
    assert _ink12(new) == _ink12(new, cuda_sm = 89) == lent and _ink12(old) == {}
    free = {mib: _ink12(new, gpu_free_mib = (mib,)) for mib in (11264, 11265, 12288, 12289)}
    assert free == {11264: {}, 11265: lent, 12288: lent, 12289: {}}
    ctx = {n: _ink12(new, _but("-c", n)) for n in ("131071", "131072", "163840", "163841")}
    assert ctx == {"131071": {}, "131072": lent, "163840": lent, "163841": {}}
    # Not timed: another card, two cards, Radeon.
    for other in (
        {"cuda_sm": 86},
        {"cuda_sm": None},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"link_gbps": 7.877},
        {"link_gbps": None},
    ):
        assert _ink12(new, **other) == {}, other
    assert _ink12(new, model = "Inkling-2-Mini-UD-Q4_K_XL.gguf") == {}
    for flag, value in (
        ("--parallel", "2"),
        ("--ubatch-size", "1024"),
        ("--cache-type-k", "f16"),
        ("--cache-type-v", "f16"),
        ("--load-mode", "mmap"),
        ("--spec-type", "ngram-mod,draft-dflash"),
    ):
        assert _ink12(new, _but(flag, value)) == {}, (flag, value)
    # A lending setting of the user's own stays alone.
    assert _ink12(new, env = {f"{ENV}_STEP": "4096"}) == {}


@pytest.mark.parametrize("name", ["_x86_64_linux", "_is_wsl"])
def test_inkling_2_on_12gb_lends_on_native_linux_only(tmp_path, linux, monkeypatch, name):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    binary = _repaired(_build(tmp_path, kept = True))
    assert _ink12(binary)
    monkeypatch.setattr(lc, name, lambda: name == "_is_wsl")
    assert _ink12(binary) == {}


def test_inkling_2_on_12gb_keeps_its_switch(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    binary = _repaired(_build(tmp_path, kept = True))
    monkeypatch.setenv(SWITCH, "off")
    assert _ink12(binary) == {}


@pytest.mark.parametrize("arch", ["qwen4exp", "nemochonk", "qwen35moe", "qwen3moe", None])
def test_unmeasured_archs_are_left_alone(tmp_path, arch):
    done, env = _run(_build(tmp_path), G12, arch = arch)
    assert done == [] and ENV not in env


@pytest.mark.parametrize(
    "free",
    [
        (6656,),
        (8193,),
        (10240,),
        (9800,),
        (13313,),
        (14500,),
        (15360,),
        (17409,),
        (23000,),
        (31000,),
        None,
        (),
        (11800, 11800),
    ],
)
def test_outside_the_measured_card_class_is_left_alone(tmp_path, free):
    done, env = _run(_build(tmp_path), G12, free = free)
    assert done == [] and ENV not in env


@pytest.mark.parametrize("free", [(6657,), (7841,), (8192,)])
def test_8gb_class_needs_the_kept_cache(tmp_path, free):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    # Without KEEP, a reply after a long chat is slower than without the cache.
    assert _run(_build(old), [*G12, "--load-mode", "none"], free = free) == ([], {})
    binary = _build(new, kept = True)
    pinned = [*G12, "--load-mode", "none"]
    assert _run(binary, pinned, free = free)[1] == {ENV: "8192", **dict(lc._KV_LEND_KEEP_SETS)}
    assert _run(binary, G12, free = free) == ([], {})
    assert _run(binary, pinned, free = free, arch = "nemochonk") == ([], {})


@pytest.mark.parametrize("free", [(10241,), (11264,), (12000,), (13312,)])
def test_12gb_class_edges(tmp_path, free):
    assert _run(_build(tmp_path), G12, free = free)[0] == [ENV]


@pytest.mark.parametrize(
    "args, env",
    [
        (["-c", "133888"], {}),
        (["-c", "133888", "--moe-cache-mib", "0"], {}),
        (["-c", "133888", *CACHE, "--moe-cache-mib", "0"], {}),
        (["-c", "133888", "-ot", "exps=CPU"], {}),
        (["-c", "40959", *CACHE], {}),  # the lent start would be over half the context
        (["-c", "20480", *CACHE], {}),
        (["-c", "0", *CACHE], {}),
        (CACHE, {}),
        (["-c", "x", *CACHE], {}),
    ],
)
def test_small_context_or_no_cache_is_left_alone(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert done == [] and out == env


@pytest.mark.parametrize(
    "args, env",
    [
        (["-c", "40960", *CACHE], {}),
        (["--ctx-size=133888", "--moe-cache-mib=auto"], {}),
        (["-c", "8192", *CACHE, "-c", "133888"], {}),
        ([], {"LLAMA_ARG_CTX_SIZE": "133888", "LLAMA_ARG_MOE_CACHE_MIB": "auto"}),
        (["-c", "133888", "--moe-cache-mib", "4096"], {}),
    ],
)
def test_context_and_cache_spellings(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert done == [ENV] and out[ENV] == "20480"


def test_build_without_the_marker_is_left_alone(tmp_path):
    base = {"PATH": "/usr/bin"}
    done, env = _run(_build(tmp_path, marker = False), G12, env = dict(base))
    assert done == [] and env == base


@pytest.mark.parametrize("value", ["0", "", "1", "8192", "65536"])
def test_user_value_wins(tmp_path, value):
    done, env = _run(_build(tmp_path), G12, env = {ENV: value})
    assert done == [] and env == {ENV: value}


@pytest.mark.parametrize(
    "backend", ["rocm", "metal", "vulkan", "cpu", "sycl", "unified", "unknown"]
)
def test_other_backends_are_left_alone(tmp_path, backend):
    done, env = _run(_build(tmp_path), G12, backend = backend)
    assert done == [] and ENV not in env


def test_multi_gpu_and_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    assert _run(binary, G12, n_gpus = 2)[0] == []
    monkeypatch.setenv(SWITCH, "off")
    assert _run(binary, G12)[0] == []
    monkeypatch.setenv(SWITCH, "0")
    assert _run(binary, G12)[0] == []
    # =on lifts backend, GPU-count and card-class gates, never build, arch, cache or context checks.
    monkeypatch.setenv(SWITCH, "on")
    assert _run(binary, G12, backend = "vulkan", n_gpus = 2, free = (23000,))[0] == [ENV]
    assert _run(binary, ["-c", "133888"])[0] == []
    assert _run(binary, ["-c", "16384", *CACHE])[0] == []
    assert _run(binary, G12, arch = "qwen4exp")[0] == []
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _run(_build(stock, marker = False), G12)[0] == []


def _backend(
    arch = "gemma4",
    gpu = "cuda",
    free = FREE12,
):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = arch
    b._mtp_draft_gpu_backend = lambda binary: gpu
    b._detected_gpu_free_mib = free
    return b


def test_spawn_env_uses_the_planned_free_vram_and_copies(tmp_path):
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *G12]
    out = _backend()._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin"} and out is not None and out[ENV] == "20480"
    assert (_backend(free = (14500,))._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend(free = None)._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend(gpu = "rocm")._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend()._pin_opt_in_spawn_env(cmd, base, (0, 1)) or {}).get(ENV) is None
    assert (_backend()._pin_opt_in_spawn_env(cmd, base, (0,), cpu_only = True) or {}).get(ENV) is None
    # A backend object from before this field (no load yet) stays closed.
    b = _backend()
    del b._detected_gpu_free_mib
    assert (b._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None


def test_spawn_env_without_the_marker_is_none(tmp_path):
    cmd = [_build(tmp_path, marker = False), "-m", "m.gguf", *G12]
    for arch in ("gemma4", "nemochonk"):
        assert _backend(arch)._pin_opt_in_spawn_env(cmd, {"PATH": "/usr/bin"}, (0,)) is None


def test_row_reads_the_switch_in_libllama():
    kept, row = [r for r in lc._PIN_OPT_INS if r.env == ENV][:2]
    for r, cells in ((kept, "8192"), (row, "20480")):
        assert r.globs == lc._LLAMA_LIB_GLOBS and r.value == cells and r.switch == SWITCH
    assert int(row.value) == lc._KV_LEND_CELLS and int(kept.value) == lc._KV_LEND_KEEP_CELLS


SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"
KEPT_SET = {
    ENV: "8192",
    SHARE: "0",
    f"{ENV}_KEEP": "2",
    f"{ENV}_SHRINK": "1",
    f"{ENV}_SHRINK_FIRST": "1",
    f"{ENV}_STEP": "8192",
}


def test_lending_launch_turns_studios_shared_compute_buffers_off(tmp_path, monkeypatch):
    # llama.cpp turns lending off under LLAMA_SHARE_COMPUTE_BUFFERS=1.
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1", "PATH": "/usr/bin"})
    assert done == [ENV] and env == {ENV: "20480", SHARE: "0", "PATH": "/usr/bin"}


def test_lending_launch_opts_out_of_the_shared_by_default_builds(tmp_path, monkeypatch):
    # llama.cpp v1.2.0 shares draft compute buffers when unset, which the =1 check cannot see.
    monkeypatch.delenv(SHARE, raising = False)
    binary = _build(tmp_path)
    for arch, args, free in (
        ("gemma4", G12, FREE12),
        ("nemochonk", N24, FREE24),
    ):
        done, env = _run(binary, args, arch = arch, free = free)
        assert done == [ENV] and env == {ENV: "20480", SHARE: "0"}, (arch, free)
    done, env = _run(binary, G12, free = (14500,))
    assert done == [] and env == {}


def test_users_shared_compute_buffers_keep_lending_off(tmp_path, monkeypatch):
    monkeypatch.setenv(SHARE, "1")
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1"})
    assert done == [] and env == {SHARE: "1"}
    # =on never overrides the user's own value.
    monkeypatch.setenv(SWITCH, "on")
    _clear()
    done, env = _run(
        _build(tmp_path / "on" if (tmp_path / "on").mkdir() is None else tmp_path),
        G12,
        env = {SHARE: "1"},
    )
    assert done == [] and env == {SHARE: "1"}


@pytest.mark.parametrize("value", ["0", "", "2"])
def test_other_shared_buffer_values_are_kept(tmp_path, monkeypatch, value):
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: value})
    assert done == [ENV] and env == {ENV: "20480", SHARE: value}


@pytest.mark.parametrize(
    "kw", [{"backend": "rocm"}, {"free": (14500,)}, {"arch": "qwen4exp"}, {"n_gpus": 2}]
)
def test_shared_buffers_stay_when_lending_is_not_set(tmp_path, monkeypatch, kw):
    # The Gemma ROCm 16 GB Auto launch shares buffers and keeps them while it is not lending.
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1"}, **kw)
    assert done == [] and env == {SHARE: "1"}


def test_spawn_env_drops_shared_buffers_on_a_copy(tmp_path, monkeypatch):
    monkeypatch.delenv(SHARE, raising = False)
    base = {"PATH": "/usr/bin", SHARE: "1"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *G12]
    out = _backend()._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin", SHARE: "1"}
    assert out is not None and out[ENV] == "20480" and out[SHARE] == "0"


def test_row_drops_only_the_shared_buffers_switch():
    kept, row = [r for r in lc._PIN_OPT_INS if r.env == ENV][:2]
    assert row.drops == kept.drops == ((SHARE, "1"),) and lc._SHARE_COMPUTE_BUFFERS_ENV == SHARE
    assert row.sets == ((SHARE, "0"),) and {ENV: kept.value, **dict(kept.sets)} == KEPT_SET
    others = [r for r in lc._PIN_OPT_INS if r.env != ENV]
    assert all(r.drops == () and SHARE not in dict(r.sets) for r in others)


G16 = ["-c", "139776", "-np", "2", "--fit", "on", *CACHE]
Q16 = ["-c", "172032", "-np", "2", "--fit", "on", *CACHE]
N24 = ["-c", "514560", "-np", "2", "--fit", "on", *CACHE]
FREE16 = (16236,)
FREE24 = (24100,)


Q4KXL = ["-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]


@pytest.mark.parametrize("free", [(11961,), (15361,), (15754,), FREE16, (17408,), (23000,), FREE24])
@pytest.mark.parametrize(
    "args", [Q16, ["-c", "65536", *CACHE], ["-c", "131072", "-np", "1", *CACHE]]
)
def test_qwen4_on_cuda_lends_on_the_measured_rtx_30_launch_only(tmp_path, args, free):
    assert _run(_build(tmp_path), [*Q4KXL, *args], arch = "qwen4exp", free = free) == ([], {})


@pytest.mark.parametrize(
    "free, on", [((15360,), 0), ((15361,), 1), (FREE16, 1), ((17409,), 0), (FREE24, 0)]
)
def test_qwen4_q4_k_xl_lends_on_16gb_rocm(tmp_path, free, on):
    binary = _build(tmp_path)
    kw = dict(arch = "qwen4exp", backend = "rocm", free = free)
    assert _run(binary, [*Q4KXL, *Q16], **kw)[0] == [ENV] * on
    # Other quants are unmeasured on ROCm.
    assert _run(binary, ["-m", "Qwen4-35B-A3B-UD-IQ3_XXS.gguf", *Q16], **kw)[0] == []


@pytest.mark.parametrize(
    "free, on", [((15360,), 0), ((15361,), 1), ((15909,), 1), ((17408,), 1), (FREE24, 0)]
)
def test_gemma_lends_on_16gb_cuda_not_rocm(tmp_path, free, on):
    binary = _build(tmp_path, kept = True)
    done, env = _run(binary, G16, free = free)
    assert done == [ENV] * on
    if on:
        assert env == KEPT_SET
    # On RX 9060 XT the growth costs too much prompt time to earn back.
    assert _run(binary, G16, backend = "rocm", free = free) == ([], {})


def test_gemma_does_not_lend_on_16gb_when_a_growth_empties_the_cache(tmp_path):
    binary = _build(tmp_path)
    shared = {SHARE: "1"}
    assert _run(binary, G16, free = FREE16) == ([], {})
    assert _run(binary, G16, env = dict(shared), free = FREE16) == ([], shared)
    assert _run(binary, G12)[1] == {ENV: "20480", SHARE: "0"}
    assert _run(binary, I16, arch = "inkling2", free = FREE16)[1] == {ENV: "20480", SHARE: "0"}


@pytest.mark.parametrize("value", ["0", " 0 ", ""])
def test_a_user_who_turns_keep_off_does_not_lend_on_16gb_gemma(tmp_path, value):
    off = {f"{ENV}_KEEP": value}
    binary = _build(tmp_path, kept = True)
    assert _run(binary, G16, env = dict(off), free = FREE16) == ([], off)
    assert _run(binary, G12, env = dict(off)) == ([ENV], {**off, ENV: "20480", SHARE: "0"})


@pytest.mark.parametrize(
    "free, on", [((10240,), 0), ((10241,), 1), (FREE12, 1), ((13312,), 1), ((13313,), 0)]
)
def test_gemma_on_12gb_keeps_the_cache_when_the_build_can(tmp_path, free, on):
    binary = _build(tmp_path, kept = True)
    assert _run(binary, G12, free = free) == ([ENV] * on, KEPT_SET if on else {})
    assert _run(binary, G12, backend = "rocm", free = free) == ([], {})


G10 = ["-c", "119040", "-np", "1", "--fit", "on", "--load-mode", "none", *CACHE]
RTX3080 = dict(free = (9928,), model = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)


@pytest.mark.parametrize(
    "free, on", [((8704,), 0), ((8705,), 1), ((9500,), 1), ((9928,), 1), ((10240,), 1)]
)
def test_gemma_on_10gb_lends_with_the_kept_cache(tmp_path, linux, free, on):
    done, env = _run(_build(tmp_path, kept = True), G10, **{**RTX3080, "free": free})
    assert (done, env) == (([ENV], KEPT_SET) if on else ([], {}))


def test_gemma_on_10gb_needs_a_build_that_keeps_the_cache(tmp_path, linux):
    assert _run(_build(tmp_path), G10, **RTX3080) == ([], {})


def test_gemma_on_10gb_lends_only_with_the_measured_quant(tmp_path, linux):
    other = {**RTX3080, "model": "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf"}
    assert _run(_build(tmp_path, kept = True), G10, **other) == ([], {})


def test_gemma_on_10gb_stays_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert _run(_build(tmp_path, kept = True), G10, **RTX3080) == ([], {})


@pytest.mark.parametrize(
    "args",
    [
        [*G10, "--spec-type", "draft-mtp", "--model-draft", "d.gguf"],
        [*G10, "--spec-type", "draft-dflash", "--model-draft", "d.gguf"],
        ["-c", "119040", "--fit", "on", "--load-mode", "mmap", *CACHE],
        ["-c", "32768", "--fit", "on", "--load-mode", "none", *CACHE],
        ["-c", "119040", "--fit", "on", "--load-mode", "none"],
    ],
)
def test_gemma_on_10gb_lends_only_as_measured(tmp_path, linux, args):
    assert _run(_build(tmp_path, kept = True), args, **RTX3080) == ([], {})


def test_the_switch_turns_10gb_lending_off(tmp_path, linux, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert _run(_build(tmp_path, kept = True), G10, **RTX3080) == ([], {})


def test_rocm_16gb_gemma_keeps_sharing_compute_buffers(tmp_path, monkeypatch):
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G16, env = {SHARE: "1"}, backend = "rocm", free = FREE16)
    assert done == [] and env == {SHARE: "1"}


@pytest.mark.parametrize(
    "free, on",
    [((22528,), False), ((23500,), True), (FREE24, True), ((24577,), False), (FREE16, False)],
)
def test_nemochonk_24gb_class(tmp_path, free, on):
    assert _run(_build(tmp_path), N24, arch = "nemochonk", free = free)[0] == ([ENV] if on else [])


def test_nemochonk_is_one_cuda_card(tmp_path):
    binary = _build(tmp_path)
    assert _run(binary, N24, arch = "nemochonk", backend = "rocm", free = FREE24)[0] == []
    assert _run(binary, N24, arch = "nemochonk", free = FREE24, n_gpus = 2)[0] == []


@pytest.mark.parametrize("arch, args, free", [("gemma4", G12, FREE12), ("nemochonk", N24, FREE24)])
def test_every_lending_plan_needs_the_growth_fix(tmp_path, monkeypatch, arch, args, free):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    old = _build(old, keep = False)
    assert _run(old, args, arch = arch, free = free) == ([], {})
    assert _run(_build(new), args, arch = arch, free = free)[1] == {ENV: "20480", SHARE: "0"}
    monkeypatch.setenv(SWITCH, "on")
    assert _run(old, args, arch = arch, free = free) == ([], {})


def test_every_lend_row_keeps_the_shared_conditions():
    rows = [r for r in lc._PIN_OPT_INS if r.env == ENV]
    inkling = rows.pop(next(i for i, r in enumerate(rows) if r.when is lc._inkling2_16gb_lends))
    assert inkling.archs == lc._INKLING2_ARCHS and inkling.cuda_sms == {120}
    assert inkling.switch == SWITCH and inkling.single_gpu and inkling.value == "40960"
    assert inkling.free_mib == (14336, 15360) and dict(inkling.sets) == INKLING_SETS
    assert inkling.drops == ((SHARE, "1"),)
    assert inkling.markers == (lc._KV_LEND_FREE_KEEP_MARKER, lc._KV_LEND_KEEP_MARKER)
    linux = rows.pop(next(i for i, r in enumerate(rows) if r.when is lc._inkling2_16gb_linux_lends))
    assert linux.measured_card_only and linux.min_link_gbps == lc._PCIE_4_X8_GBPS
    for name in (
        "archs",
        "backends",
        "switch",
        "value",
        "free_mib",
        "sets",
        "drops",
        "markers",
        "cuda_sms",
    ):
        assert getattr(linux, name) == getattr(inkling, name), name
    assert linux.single_gpu
    # RTX 40: only the launch that a nearly empty card is planned with.
    rtx40 = rows.pop(next(i for i, r in enumerate(rows) if r.when is lc._inkling2_16gb_linux_lends))
    assert rtx40.cuda_sms == {89} and rtx40.free_mib == (14699, 15360)
    assert rtx40 == dataclasses.replace(linux, cuda_sms = rtx40.cuda_sms, free_mib = rtx40.free_mib)
    ink12 = rows.pop(next(i for i, r in enumerate(rows) if r.when is lc._inkling2_12gb_lends))
    assert ink12.archs == lc._INKLING2_ARCHS and ink12.cuda_sms == {89, 120} and ink12.single_gpu
    assert (ink12.free_mib, ink12.value, ink12.switch) == ((11264, 12288), "20480", SWITCH)
    assert ink12.sets == lc._KV_LEND_KEEP_SETS and ink12.drops == ((SHARE, "1"),)
    assert [(r.archs, r.backends, r.free_mib) for r in rows] == [
        (lc._GEMMA4_ARCHS, frozenset({"cuda"}), (10240, 13312)),
        (lc._GEMMA4_ARCHS, frozenset({"cuda"}), (10240, 13312)),
        (lc._GEMMA4_ARCHS, frozenset({"cuda"}), (6656, 8192)),
        (lc._GEMMA4_ARCHS, frozenset({"cuda"}), (8704, 10240)),
        (lc._GEMMA4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._INKLING2_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (14336, 15360)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (14336, 15360)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (21760, 24576)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (21760, 24576)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (29696, 33792)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (22528, 24576)),
        (lc._QWEN4_ARCHS, frozenset({"cuda"}), (7168, 8192)),
        (lc._INKLING2_ARCHS, frozenset({"cuda"}), (6656, 8192)),
        (lc._INKLING2_ARCHS, frozenset({"cuda"}), (6656, 8192)),
        (lc._QWEN4_ARCHS, frozenset({"rocm"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"rocm"}), (15360, 17408)),
        (lc._QWEN4_ARCHS, frozenset({"rocm"}), (15360, 17408)),
        (lc._NEMOCHONK_ARCHS, frozenset({"cuda"}), (22528, 24576)),
        (lc._NEMOCHONK_ARCHS, frozenset({"cuda"}), (17408, 22528)),
        (lc._NEMOCHONK_ARCHS, frozenset({"cuda"}), (14336, 17408)),
        (lc._NEMOCHONK_ARCHS, frozenset({"cuda"}), (24576, 30720)),
    ]
    slow = rows.pop(8)
    assert slow.switch == SWITCH and slow.value == "8192" and slow.single_gpu
    assert slow.when is lc._qwen4_16gb_can_lend_slow and slow.cuda_sms == {120}
    assert slow.drops == ((SHARE, "1"),) and slow.sets == lc._QWEN4_16GB_LEND_SLOW_SETS
    one_pass = next(r for r in lc._PIN_OPT_INS if r.when is lc._qwen4_one_pass_prompts)
    for name in ("free_mib", "cuda_sms", "min_link_gbps", "max_link_gbps", "table_in_ram"):
        assert getattr(slow, name) == getattr(one_pass, name), name
    assert (one_pass.env, one_pass.value) in slow.sets and set(one_pass.sets) <= set(slow.sets)
    flashnext = rows.pop(10)
    assert flashnext.when is lc._flashnext_lends and flashnext.cuda_sms == {89}
    assert flashnext.switch == SWITCH and flashnext.value == "20480" and flashnext.single_gpu
    assert flashnext.drops == ((SHARE, "1"),) and flashnext.min_link_gbps == 31.0
    assert flashnext.sets == (*lc._KV_LEND_KEEP_SETS, ("LLAMA_KV_LEND_REPLY_ROOM", "1024"))
    for sm in (86, 120, 89, 120):
        other = rows.pop(10)
        assert other == dataclasses.replace(
            flashnext, free_mib = other.free_mib, cuda_sms = frozenset({sm})
        )
    nemochonk_32gb, nemochonk_16gb = rows.pop(), rows.pop()
    assert nemochonk_32gb == dataclasses.replace(
        nemochonk_16gb, when = lc._nemochonk_lends_32gb, free_mib = (24576, 30720)
    )
    assert nemochonk_16gb.switch == SWITCH and nemochonk_16gb.value == "20480"
    assert nemochonk_16gb.single_gpu and nemochonk_16gb.drops == ((SHARE, "1"),)
    assert nemochonk_16gb.when is lc._nemochonk_lends_16gb
    assert nemochonk_16gb.sets == lc._KV_LEND_KEEP_SETS[:-1]
    assert nemochonk_16gb.markers == (lc._KV_LEND_FREE_KEEP_MARKER, lc._KV_LEND_KEEP_MARKER)
    small = rows.pop(11)
    assert small.when is lc._qwen4_8gb_lends and small.cuda_sms == {89, 120}
    nemochonk_held = rows.pop()
    assert nemochonk_held == dataclasses.replace(
        rows[-1], free_mib = (17408, 22528), when = lc._nemochonk_lends_24gb_held
    )
    windows, q4_k_m = rows.pop(14), rows.pop(14)
    assert windows == dataclasses.replace(rows[13], when = lc._kv_lend_windows_q4_k_m_launch)
    assert q4_k_m.when is lc._kv_lend_q4_k_m_launch and q4_k_m.hip_archs == {"gfx1200"}
    assert q4_k_m == dataclasses.replace(rows[13], when = q4_k_m.when, hip_archs = q4_k_m.hip_archs)
    q4_rtx50 = rows.pop(6)
    assert q4_rtx50.switch == SWITCH and q4_rtx50.cuda_sms == {120} and q4_rtx50.value == "8192"
    assert q4_rtx50.when is lc._qwen4_16gb_can_lend and q4_rtx50.single_gpu
    assert q4_rtx50.drops == ((SHARE, "1"),) and q4_rtx50.sets == lc._QWEN4_16GB_LEND_SETS
    held = rows.pop(6)
    room = (("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "288"), ("GGML_CUDA_GRAPH_RESERVE_MIB", "224"))
    assert held.sets == (*q4_rtx50.sets, *room) and held.cuda_sms == {120}
    assert held.when is lc._qwen4_16gb_can_lend_f16
    assert (held.drops, held.value) == (q4_rtx50.drops, q4_rtx50.value)
    fast, fast_held = rows.pop(6), rows.pop(6)
    assert fast.when is lc._qwen4_16gb_can_lend_fast and fast.cuda_sms == {120}
    assert fast_held.when is lc._qwen4_16gb_can_lend_fast_f16
    assert fast_held == dataclasses.replace(fast, when = fast_held.when, free_mib = fast_held.free_mib)
    assert fast.sets == (*lc._QWEN4_16GB_LEND_FAST_SETS, *room)
    assert fast.min_link_gbps > q4_rtx50.max_link_gbps == held.max_link_gbps
    assert (fast.drops, fast.value) == (q4_rtx50.drops, q4_rtx50.value)
    rtx30 = rows.pop(6)
    assert rtx30.switch == SWITCH and rtx30.cuda_sms == {86} and rtx30.value == "40960"
    assert rtx30.single_gpu and rtx30.drops == ((SHARE, "1"),)
    assert rtx30.sets == (*lc._KV_LEND_KEEP_SETS, ("LLAMA_KV_LEND_REPLY_ROOM", "1024"))
    when = {
        lc._KV_LEND_FREE_MIB_8: lc._kv_lend_keep_pinned_launch,
        lc._KV_LEND_FREE_MIB_10: lc._kv_lend_10gb_launch,
    }
    for i in (6, 4, 3, 2, 0):
        kept = rows.pop(i)
        assert kept.when is when.get(kept.free_mib, lc._kv_lend_keep_launch)
        assert kept.value == "8192"
        assert kept.switch == SWITCH and kept.single_gpu and kept.drops == ((SHARE, "1"),)
        assert kept.markers == (lc._KV_LEND_FREE_KEEP_MARKER, lc._KV_LEND_KEEP_MARKER)
        assert kept.sets == lc._KV_LEND_KEEP_SETS
    for r in rows:
        assert r.switch == SWITCH and r.value == "20480" and r.single_gpu
        q4 = r.archs == lc._QWEN4_ARCHS
        small = r.free_mib == lc._KV_LEND_FREE_MIB_8
        assert r.when is (
            lc._kv_lend_q4_k_xl_launch
            if q4
            else lc._kv_lend_pinned_launch
            if small
            else lc._kv_lend_launch
        )
        assert r.drops == ((SHARE, "1"),)
        assert r.sets == ((SHARE, "0"),) and r.markers == (lc._KV_LEND_FREE_KEEP_MARKER,)


@pytest.mark.parametrize(
    "line",
    [
        "0.03.825.855 I kv_lend_init: KV lend: on, 20480 of 172032 cells allocated, 1965.62 MiB of device KV lent",
        "0.03.900.001 I kv_lend_init: KV lend off: not a target context (draft / MTP context) (LLAMA_KV_LEND=20480)",
        "I kv_lend_init: KV lend off: shared compute buffers (LLAMA_SHARE_COMPUTE_BUFFERS=1) are not audited",
        "kv_lend_init: KV lend: on, 20480 of 139776 cells allocated",
    ],
)
def test_kv_lend_status_lines_are_recognised(line):
    assert lc._kv_lend_status_line(line)


@pytest.mark.parametrize(
    "line",
    [
        "0.06.054.683 I kv_lend_measure_compute: KV lend: device compute buffers 491.68 MiB at 20480 cells",
        "0.09.000.000 I kv_lend_grow: KV lend: growth 1 (sequence state restore, need 24311): 20480 -> 40960",
        "please explain KV lend: on and off",
        "user: kv_lend_init: KV lend: on",
        "",
    ],
)
def test_other_lines_are_not_kv_lend_status(line):
    assert not lc._kv_lend_status_line(line)


def test_forced_lending_prefers_the_row_measured_on_this_card(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    old, new = _build(old), _build(new, kept = True)
    for free in (FREE16, FREE12, FREE24):
        assert _run(new, G16, free = free)[1] == KEPT_SET
        assert _run(old, G16, free = free)[1] == {ENV: "20480", SHARE: "0"}


PRESERVE = "LLAMA_SHARED_LOGITS_PRESERVE"
DRAFTER = ["--spec-type", "draft-mtp", "--model-draft", "d.gguf"]
KEEP_LAUNCHES = {
    "gemma 8 GB": ([*G12, *DRAFTER, "--load-mode", "none"], {"free": (7841,)}),
    "gemma 10 GB, no drafter": (G10, RTX3080),
    "gemma 12 GB": ([*G12, *DRAFTER], {}),
    "gemma 12 GB, no drafter": (G12, {}),
    "gemma 16 GB": ([*G16, *DRAFTER], {"free": FREE16}),
    "inkling 8 GB": (I8, {"free": (7841,), "arch": "inkling2"}),
}


def _repaired(binary: str) -> str:
    lib = Path(binary).with_name("libllama.so.1.1.1")
    lib.write_bytes(lib.read_bytes() + b"LLAMA_KV_LEND_DRAFT\0")
    _clear()
    return binary


@pytest.mark.parametrize("name", KEEP_LAUNCHES)
def test_kept_cache_leaves_the_logits_save_out_until_the_build_is_repaired(tmp_path, linux, name):
    args, kw = KEEP_LAUNCHES[name]
    binary = _build(tmp_path, kept = True)
    env = _run(binary, args, **kw)[1]
    assert env[f"{ENV}_KEEP"] == "2" and env[SHARE] == "0"
    cmd = [binary, "-m", "m.gguf", *args]
    assert lc._kv_lend_logits_env(cmd, env) == {**env, PRESERVE: "0"}
    for own in ("0", "1"):
        assert lc._kv_lend_logits_env(cmd, {**env, PRESERVE: own}) is None
    assert lc._kv_lend_logits_env([_repaired(binary), *cmd[1:]], env) is None


def test_shared_compute_buffers_lose_the_kept_cache_instead(tmp_path, monkeypatch):
    cmd = [_build(tmp_path, kept = True), "-m", "m.gguf", *G12]
    env = {ENV: "8192", f"{ENV}_KEEP": "2", f"{ENV}_STEP": "8192"}
    for share in ({}, {SHARE: "1"}):
        assert lc._kv_lend_logits_env(cmd, {**env, **share}) == {
            ENV: "8192",
            f"{ENV}_STEP": "8192",
            **share,
        }
    monkeypatch.setenv(f"{ENV}_KEEP", "2")
    assert lc._kv_lend_logits_env(cmd, env) is None


def test_launches_without_the_kept_cache_are_left_alone(tmp_path):
    cmd = [_build(tmp_path, kept = True), "-m", "m.gguf", *G12]
    for env in (
        {},
        {SHARE: "0"},
        {ENV: "20480", SHARE: "0"},
        {ENV: "8192", f"{ENV}_KEEP": "0", SHARE: "0"},
        {ENV: "0", f"{ENV}_KEEP": "2", SHARE: "0"},
        {ENV: "x", f"{ENV}_KEEP": "2", SHARE: "0"},
    ):
        assert lc._kv_lend_logits_env(cmd, env) is None, env


@pytest.mark.skipif(sys.platform == "win32", reason = "the stand-in server is a shell script")
def test_a_retried_launch_gets_it_too(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    binary, seen = _build(tmp_path, kept = True), tmp_path / "seen"
    Path(binary).write_text(f'#!/bin/sh\necho "${PRESERVE}" > "{seen}"\n')
    Path(binary).chmod(0o755)
    env = {**os.environ, ENV: "8192", f"{ENV}_KEEP": "2", SHARE: "0"}
    b = lc.LlamaCppBackend()
    try:
        assert b._start_llama_process([binary, "-m", "m.gguf"], env, child_gpu_physical_ids = None)
        b._process.wait(30)
    finally:
        b._kill_process()
    assert seen.read_text().strip() == "0"


def test_stored_launches_with_the_kept_cache_carry_it():
    """Only the libraries made for the tests lack the repair, so only their launches turn the other switch off."""
    import _launch_plan_harness as H

    golden = Path(__file__).parent / "fixtures" / "launch_plan" / "golden.txt"
    rows = [
        r.split(" env=") for r in golden.read_text(encoding = "utf-8").splitlines() if f"{ENV}=" in r
    ]
    kept = [cell for cell, env in rows if f"{ENV}_KEEP=" in env]
    stub = [
        cell
        for cell in kept
        if H.PROFILES.get(cell.split("  ")[0].rsplit("|", 1)[1], {}).get("pin_oi_lib")
    ]
    assert len(kept) > len(stub) > 0
    assert [cell for cell, env in rows if f"{PRESERVE}=0" in env] == stub


def test_a_release_without_the_repair_still_gets_it(tmp_path):
    """b13656-mix-852f67f and earlier free the logits too soon."""
    import json

    import _launch_plan_harness as H

    H.needs_fork()
    release = json.loads(json.dumps(H.load_release()))
    marker = lc._KV_LEND_SAMPLED_MARKER.decode()
    for group in release["strings"]:
        group["has"] = [name for name in group["has"] if marker not in name]
    assert release != H.load_release()
    old = tmp_path / "older_release.json"
    old.write_text(json.dumps(release), encoding = "utf-8")
    cells = [f"cuda-{system}|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto" for system in ("linux", "win")]
    new, older = H.plan_variants(
        tmp_path / "plans",
        [(cells, {}, {"LAUNCH_PLAN_RELEASE": path}) for path in ("1", str(old))],
    )
    for cell in cells:
        env, was = new[cell][0]["env_added"], older[cell][0]["env_added"]
        assert env[f"{ENV}_KEEP"] == was[f"{ENV}_KEEP"] and PRESERVE not in env
        assert was[PRESERVE] == "0"
        assert new[cell][2] == older[cell][2]


def test_a_plan_without_the_expert_cache_is_made_again_with_the_larger_micro_batch():
    seen = []

    class _Backend:
        _serial_load_lock = contextlib.nullcontext()
        _cancel_event = threading.Event()

        @lc._plan_again_for_lent_context
        def load(
            self,
            intent,
            load_cancel_event = None,
        ):
            seen.append(getattr(lc._LENT_CONTEXT_PLAN, "no_nemochonk", False))
            if not seen[-1]:
                raise lc._LentContextPlan(nemochonk = lc._FORMER_LAUNCH)
            return "started"

    assert _Backend().load(None) == "started"
    assert seen == [False, True] and lc._LENT_CONTEXT_PLAN.no_nemochonk is False


def test_what_the_smaller_micro_batch_of_nemochonk_must_bring():
    lent = {"LLAMA_KV_LEND": "20480"}
    cmd = ["llama-server", "--moe-cache-mib", "auto"]
    assert lc._nemochonk_launch_pays(cmd, lent)
    assert not lc._nemochonk_launch_pays(cmd, {})
    assert not lc._nemochonk_launch_pays([*cmd, "--moe-cache-mib", "3840"], lent)


def _planned(
    former,
    longer,
    own_cache_ram = False,
):
    seen = []

    class _Backend:
        _serial_load_lock = contextlib.nullcontext()
        _cancel_event = threading.Event()

        @lc._plan_again_for_lent_context
        def load(
            self,
            intent,
            load_cancel_event = None,
        ):
            was = lc._LENT_CONTEXT_PLAN.no_nemochonk if seen else False
            ctx, cache = (
                former if was else longer(getattr(lc._LENT_CONTEXT_PLAN, "nemochonk_ctx", 0))
            )
            seen.append(ctx)
            cmd = [
                "llama-server",
                "-c",
                str(ctx),
                "--cache-ram",
                str(cache),
                "--moe-cache-mib",
                "auto",
            ]
            again = lc._nemochonk_plan_again(
                cmd, {"LLAMA_KV_LEND": "20480"}, not was, own_cache_ram
            )
            if again is not None:
                raise again
            return ctx, cache

    return _Backend().load(None), seen


def test_the_longer_context_of_one_chat_gives_way_for_saved_chats():
    def longer(at_full, step = 150):
        return lambda limit: (
            limit or 291072,
            at_full + (291072 - (limit or 291072)) // 31744 * step,
        )

    assert _planned((37120, 4000), longer(1024)) == ((291072, 1024), [291072])
    assert _planned((37120, 2287), longer(1010))[0] == (259328, 1160)
    assert _planned((37120, 1818), longer(424))[0] == (164096, 1024)
    assert _planned((37120, 1818), longer(423))[0] == (37120, 1818)
    assert _planned((37120, 700), longer(700))[0] == (291072, 700)
    assert _planned((37120, 0), longer(0))[0] == (291072, 0)
    assert _planned((131072, 3000), lambda _limit: (131072, 500))[0] == (131072, 3000)
    assert _planned((37120, 0), longer(0), own_cache_ram = True) == ((291072, 0), [291072])


def test_one_chat_on_a_24gb_card_keeps_its_launch_without_the_short_drafter_head():
    cmd = ["llama-server", "-c", "441344", "--moe-cache-mib", "auto"]
    lends = {"LLAMA_KV_LEND": "20480"}
    head, back = {"LLAMA_MTP_DRAFT_HEAD_NEMOCHONK": "1"}, {"LLAMA_KV_LEND_KEEP": "2"}
    for parts, stays in (
        ({}, False),
        (head, False),
        (back, False),
        ({**head, "LLAMA_KV_LEND_KEEP": "0"}, False),
        ({**head, **back}, True),
    ):
        again = lc._nemochonk_plan_again(cmd, {**lends, **parts}, True, False, True)
        assert (again is None) is stays, parts
        assert lc._nemochonk_plan_again(cmd, {**lends, **parts}, True, False) is None
    assert again is None
