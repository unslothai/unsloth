# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import inspect
import os
import pickle
import subprocess
import sys
import types

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "_triton_dual_issue.py")
_SPEC = importlib.util.spec_from_file_location("_triton_dual_issue_under_test", _PATH)
D = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(D)


@pytest.mark.parametrize(
    "pair, repaired",
    [
        (
            "v_dual_mov_b32 v6, v4 :: v_dual_mov_b32 v7, v2",
            ["v_mov_b32_e32 v6, v4", "v_mov_b32_e32 v7, v2"],
        ),
        (
            "v_dual_add_f32 v1, 1.0, v3 :: v_dual_cndmask_b32 v2, v8, v5",
            ["v_add_f32_e32 v1, 1.0, v3", "v_cndmask_b32_e32 v2, v8, v5, vcc_lo"],
        ),
        (
            "v_dual_fmamk_f32 v1, 2.0, 0x40000000, v3 :: v_dual_mul_f32 v4, 4.0, v5",
            ["v_fmamk_f32 v1, 2.0, 0x40000000, v3", "v_mul_f32_e32 v4, 4.0, v5"],
        ),
        (
            "v_dual_mov_b32 v3, v5 :: v_dual_mov_b32 v2, v3",
            ["v_mov_b32_e32 v2, v3", "v_mov_b32_e32 v3, v5"],
        ),
        (
            "v_dual_mov_b32 v4, v7 :: v_dual_fmac_f32 v9, v3, v4",
            ["v_fmac_f32_e32 v9, v3, v4", "v_mov_b32_e32 v4, v7"],
        ),
    ],
)
def test_an_unsafe_pair_becomes_two_instructions(pair, repaired):
    text, split, waits = D.split_unsafe_pairs(f"\ts_nop 0\n\t{pair}        ; note\n\ts_endpgm")
    assert text.split("\n") == ["\ts_nop 0", *("\t" + line for line in repaired), "\ts_endpgm"]
    assert (split, waits) == (1, 0)
    assert D.split_unsafe_pairs(text) == (text, 0, 0)


@pytest.mark.parametrize(
    "pair",
    [
        "v_dual_mov_b32 v6, v4 :: v_dual_mov_b32 v7, v3",
        "v_dual_mov_b32 v6, v4 :: v_dual_mov_b32 v7, v4",
        "v_dual_mov_b32 v1, 0 :: v_dual_mov_b32 v2, s4",
        "v_dual_cndmask_b32 v2, 0, v2 :: v_dual_add_nc_u32 v1, v1, v5",
        "v_dual_add_f32 v2, v1, v4 :: v_dual_add_f32 v1, v4, v1",  # same parity only across slots: safe
    ],
)
def test_a_safe_pair_stays(pair):
    assert D.split_unsafe_pairs(f"\t{pair}") == (f"\t{pair}", 0, 0)


@pytest.mark.parametrize(
    "pair",
    [
        "v_dual_mov_b32 v2, v5 :: v_dual_add_nc_u32 v5, v7, v2",  # each half reads the other's result
        "v_dual_new_f32 v2, v5 :: v_dual_mov_b32 v3, v7",
    ],
)
def test_a_pair_that_cannot_be_split_gets_a_wait(pair):
    text = f"\ts_waitcnt_depctr 0xfff\n\t{pair}"
    assert D.split_unsafe_pairs(f"\t{pair}") == (text, 0, 1)


def _backend():
    class Backend:
        def __init__(self, arch):
            self.target = types.SimpleNamespace(arch = arch)

        @staticmethod
        def make_amdgcn(src, metadata, options):
            return src

        def hash(self):
            return self.target.arch

        def add_stages(self, stages, options):
            stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)

    return Backend


@pytest.mark.parametrize(
    "arch, affected",
    [
        ("gfx1100", True),
        ("gfx1151", True),
        ("gfx1201", False),
        ("gfx1030", False),
        ("gfx942", False),
    ],
)
def test_only_affected_chips_change_code_and_cache_key(monkeypatch, arch, affected):
    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", raising = False)
    backend = _backend()
    assert D.install(backend) and D.install(backend)
    pair = "\tv_dual_mov_b32 v6, v4 :: v_dual_mov_b32 v7, v2"
    made = backend(arch).make_amdgcn(pair, {}, types.SimpleNamespace(arch = arch))
    assert (made != pair) is affected and D.affected_arch(arch + ":xnack-") is affected
    assert backend(arch).hash() == (arch + "-dual-issue-1" if affected else arch)


def test_the_switch_and_an_unknown_backend_leave_everything(monkeypatch):
    backend = _backend()
    make = backend.make_amdgcn
    monkeypatch.setenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", "0")
    assert not D.install(backend) and backend.make_amdgcn is make
    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX")
    assert not D.install(types.SimpleNamespace())


@pytest.mark.parametrize("arch, lines", [("gfx1151", 1), ("gfx1100", 1), ("gfx1201", 0)])
@pytest.mark.parametrize("change", ["no function", "arguments", "not called", "bytes"])
def test_a_triton_it_does_not_know_says_so_in_one_line(monkeypatch, capsys, change, arch, lines):
    import torch

    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = arch)
    )
    backend = _backend()
    if change == "no function":
        del backend.make_amdgcn
    elif change == "arguments":
        backend.make_amdgcn = staticmethod(lambda module, options: "")
    elif change == "not called":
        backend.add_stages = lambda self, stages, options: None
    else:
        backend.make_amdgcn = staticmethod(lambda src, metadata, options: b"")
    hash = backend.hash
    assert D.install(backend) is (change == "bytes")
    if change == "bytes":
        for _ in range(2):
            backend(arch).make_amdgcn("", {}, types.SimpleNamespace(arch = arch))
    else:
        assert backend.hash is hash
    said = capsys.readouterr().out
    assert said.count("Unsloth:") == said.count("\n") == lines


def test_the_installed_triton_is_one_it_knows(monkeypatch):
    pytest.importorskip("triton")
    from triton.backends import backends

    if "amd" not in backends:
        pytest.skip("this Triton has no AMD part")
    real = backends["amd"].compiler
    backend = type("Backend", (real,), {})
    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", raising = False)
    already = getattr(real.make_amdgcn, "_unsloth_dual_issue", False)
    assert D.install(backend)
    assert already or "make_amdgcn" in vars(backend)


def test_a_torch_compile_worker_repairs_before_it_compiles():
    backends = pytest.importorskip("triton.backends").backends
    if "amd" not in backends:
        pytest.skip("this Triton has no AMD part")
    probe = (
        "getattr(__import__('triton.backends', fromlist = ['x']).backends['amd']"
        ".compiler.make_amdgcn, '_unsloth_dual_issue', False)"
    )
    # Like torch's worker: a fresh process that knows only the pickled task.
    worker = "import pickle, sys; print(pickle.load(sys.stdin.buffer)(sys.argv[1]), 'unsloth' in sys.modules)"
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_TRITON_DUAL_ISSUE_FIX"}
    said = [
        subprocess.run(
            [sys.executable, "-c", worker, probe],
            input = pickle.dumps(task),
            capture_output = True,
            env = env,
            timeout = 300,
        ).stdout.split()
        for task in (eval, D._RepairedTask(eval))
    ]
    assert said == [[b"False", b"False"], [b"True", b"False"]]


def test_torch_compile_gets_the_repair_only_on_affected_cards(monkeypatch):
    async_compile = pytest.importorskip("torch._inductor.async_compile")
    pytest.importorskip("unsloth_zoo.torch_config")
    config = pytest.importorskip("torch.compiler.config")
    task = async_compile._worker_compile_triton
    task = getattr(task, "task", task)
    monkeypatch.setattr(async_compile, "_worker_compile_triton", task)
    monkeypatch.setattr(config, "cache_key_tag", "")
    monkeypatch.setenv("TORCH_COMPILE_CACHE_KEY_TAG", "")
    monkeypatch.setenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", "0")
    assert not D.install_in_torch_compile(["gfx1151"])
    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX")
    assert not D.install_in_torch_compile(["gfx1201", "gfx942", ""])
    assert async_compile._worker_compile_triton is task and config.cache_key_tag == ""
    for _ in range(2):
        assert D.install_in_torch_compile(["gfx1201", "gfx1151"])
        assert async_compile._worker_compile_triton.task is task
        assert config.cache_key_tag == "unsloth/dual-issue-1"
    # torch must still look the task up under this name.
    submit = inspect.unwrap(async_compile.AsyncCompile.triton).__code__
    assert "_worker_compile_triton" in D._names(submit)


@pytest.mark.parametrize(
    "arch, flagged", [("gfx1100", True), ("gfx1151", True), ("gfx1201", False)]
)
def test_the_hip_kernels_are_built_without_dual_instructions(monkeypatch, arch, flagged):
    H = pytest.importorskip("unsloth.kernels.hip_runtime")
    seen = {}

    class Library:
        def __getattr__(self, name):
            return lambda *args: 0

    monkeypatch.delenv("UNSLOTH_TRITON_DUAL_ISSUE_FIX", raising = False)
    monkeypatch.setattr(H, "library", lambda kind: Library())
    monkeypatch.setattr(H, "arch", lambda index: arch)
    monkeypatch.setattr(
        H, "_build", lambda source, options: seen.setdefault("options", options) and b"code"
    )
    H.function({}, "key", 0, "kernel", "source", {"BF16": True})
    assert ("-amdgpu-enable-vopd=0" in seen["options"]) is flagged
