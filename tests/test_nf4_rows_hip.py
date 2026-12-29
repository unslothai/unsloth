# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ctypes
import importlib
import os
import subprocess
import sys
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    """Fresh copies in a package of their own: importing unsloth patches transformers."""
    root = "_nf4_rows_hip_under_test"
    for name in [n for n in sys.modules if n.startswith(root)]:
        del sys.modules[name]
    for name, folder in ((root, ("unsloth",)), (f"{root}.kernels", ("unsloth", "kernels"))):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [os.path.join(ROOT, *folder)]
    return importlib.import_module(f"{root}.kernels.nf4_rows_hip")


def _state(
    N,
    K,
    nested = True,
    **changes,
):
    device = torch.device("cuda", 0)
    state = types.SimpleNamespace(
        quant_type = "nf4",
        blocksize = 64,
        shape = (N, K),
        nested = nested,
        absmax = types.SimpleNamespace(device = device),
        state2 = types.SimpleNamespace(blocksize = 256) if nested else None,
    )
    for name, value in changes.items():
        setattr(state, name, value)
    return state


def _input(
    rows,
    K,
    dtype = torch.bfloat16,
):
    return types.SimpleNamespace(
        dtype = dtype, device = torch.device("cuda", 0), shape = (rows, K), numel = lambda: rows * K
    )


@pytest.mark.parametrize(
    "rows, N, K, dtype, changes, takes",
    [
        (1, 1024, 2560, torch.bfloat16, {}, True),
        (512, 1024, 2560, torch.float16, {}, True),
        (513, 1024, 2560, torch.bfloat16, {}, False),
        (512, 8192, 2048, torch.bfloat16, {}, True),
        (4, 1024, 2560, torch.float32, {}, False),
        (4, 1024, 2592, torch.bfloat16, {}, False),
        (4, 1024, 2560, torch.bfloat16, {"quant_type": "fp4"}, False),
        (4, 1024, 2560, torch.bfloat16, {"blocksize": 128}, False),
        (4, 1024, 2560, torch.bfloat16, {"state2": types.SimpleNamespace(blocksize = 128)}, False),
    ],
)
def test_which_calls_it_takes(monkeypatch, rows, N, K, dtype, changes, takes):
    H = _load()
    monkeypatch.setattr(H.H, "arch", lambda index: "gfx1151")
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)
    assert H.applies(_input(rows, K, dtype), _state(N, K, **changes)) is takes


def test_other_cards_keep_dequantize(monkeypatch):
    H = _load()
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)
    for arch in ("gfx1030", "gfx90a", "gfx1100", "gfx1201"):
        monkeypatch.setattr(H.H, "arch", lambda index, arch = arch: arch)
        assert not H.applies(_input(4, 2560), _state(1024, 2560))
    monkeypatch.setattr(H.H, "arch", lambda index: "gfx1151")
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert not H.applies(_input(4, 2560), _state(1024, 2560))


def test_work_groups_fit_the_weight():
    H = _load()
    for gfx in (11, 12):
        for bf16 in (True, False):
            for rows in (1, 8, 9, 32, 33, 128, 129, 512):
                for N, K in ((32, 64), (896, 1536), (1024, 2560), (9728, 2560)):
                    row_tiles, column_tiles, split = H._config(rows, N, K, gfx, bf16)
                    assert split * 2 <= max(2, K // 64) or split == 1
                    assert row_tiles * column_tiles <= (8 if bf16 else 4)


def _radeon():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return name.split(":")[0].startswith(("gfx110", "gfx115", "gfx120"))


@pytest.mark.gpu
@pytest.mark.skipif(not _radeon(), reason = "needs a Radeon of the RDNA 3 family or newer")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("N, K", [(32, 64), (1000, 448), (1024, 2560), (2560, 1024)])
def test_products_match_float64(monkeypatch, N, K, nested, dtype):
    H = _load()
    monkeypatch.setattr(H, "_ENV", "all")
    g = torch.Generator().manual_seed(N + K)
    levels = torch.linspace(-1, 1, 16)
    levels[7] = 0.0
    packed = torch.randint(0, 256, (N * K // 2,), dtype = torch.uint8, generator = g)
    codes = torch.stack([packed >> 4, packed & 15], 1).reshape(-1, 64).long()
    blocks = N * K // 64
    if nested:
        absmax = torch.randint(0, 256, (blocks,), dtype = torch.uint8, generator = g)
        code2 = torch.linspace(-1, 1, 256)
        absmax2 = torch.rand(-(blocks // -256), generator = g) * 0.01
        offset = torch.tensor(0.05)
        scales = code2[absmax.long()] * absmax2.repeat_interleave(256)[:blocks] + offset
        parts = (absmax, code2, absmax2, offset)
    else:
        scales = torch.rand(blocks, generator = g) * 0.05
        parts = (scales, None, None, None)
    W = (levels[codes].double() * scales.double()[:, None]).reshape(N, K).cuda()
    parts = [None if t is None else t.cuda() for t in parts]
    bias = torch.randn(N, generator = g).to(dtype).cuda()
    for rows in (1, 2, 7, 8, 9, 31, 33, 100, 129, 512):
        X = torch.randn(rows, K, generator = g).to(dtype).cuda()
        want = X.double() @ W.t()
        got = H.nf4_rows(X, packed.cuda(), *parts, levels.cuda(), N)
        limit = 4e-3 if dtype is torch.bfloat16 else 6e-4
        error = (got.double() - want).norm(dim = 1) / want.norm(dim = 1)
        assert error.max() < limit, (rows, error.max())
        with_bias = H.nf4_rows(X, packed.cuda(), *parts, levels.cuda(), N, bias = bias)
        want = want + bias.double()
        assert ((with_bias.double() - want).norm() / want.norm()) < limit


def test_a_failed_compile_leaves_todays_path_with_one_line(monkeypatch, capsys):
    H = _load()
    monkeypatch.setattr(H.H, "arch", lambda index: "gfx1151")
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)

    def refused(*args, **kwargs):
        raise OSError("no hiprtc library")

    monkeypatch.setattr(H, "nf4_rows", refused)
    x = torch.zeros(2, 128, dtype = torch.bfloat16)
    state = _state(64, 128, nested = False, absmax = torch.zeros(128), code = torch.zeros(16))
    assert H.applies(_input(2, 128), _state(64, 128))
    assert H.nf4_linear(x, torch.zeros(4096, dtype = torch.uint8), state) is None
    printed = capsys.readouterr().out
    assert printed.count("\n") == 1 and "no hiprtc library" in printed
    assert not H.applies(_input(2, 128), _state(64, 128))


def test_a_kept_launch_changes_only_input_and_output(monkeypatch):
    H = _load()
    kernels = sys.modules[H.__name__.rpartition(".")[0]]
    cuda = importlib.import_module(f"{kernels.__name__}.nf4_lora_rows_cuda")
    monkeypatch.setattr(cuda, "_stream", lambda: 7)
    monkeypatch.setattr(H.H, "arch", lambda index: "gfx1151")
    monkeypatch.setattr(H.H, "function", lambda *args: "kernel")
    seen = []

    def launch(function, *sizes, stream, pointers, extra):
        kinds = H._ARGUMENTS
        values = [ctypes.cast(p, ctypes.POINTER(k))[0] for p, k in zip(pointers, kinds)]
        seen.append((function, sizes, stream, values))
        return 0

    class Library:
        @staticmethod
        def hipModuleLaunchKernel(*args):
            return launch(*args[:8], stream = args[8], pointers = args[9], extra = args[10])

    monkeypatch.setattr(H.H, "library", lambda kind: Library)
    tensors = [torch.zeros(4) for _ in range(5)]
    state = types.SimpleNamespace(shape = (1000, 2048))
    device = torch.device("cuda", 0)
    plan, rows, _ = H.base_plan(5, state, device, torch.bfloat16, 11, None, tensors)
    plan(21, 31, 1000, 2048, rows, None)
    plan(22, 32, 1000, 2048, rows, None)
    same = [11, *(t.data_ptr() for t in tensors), None]
    assert [s[3] for s in seen] == [
        [21, *same, 31, 5, 1000, 2048, 1],
        [22, *same, 32, 5, 1000, 2048, 1],
    ]
    assert seen[0][:3] == ("kernel", (1, 32, 1, 256, 1, 1, 0), 7) and H.STATS["calls"] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not _radeon(), reason = "needs a Radeon of the RDNA 3 family or newer")
@pytest.mark.parametrize("switch", ["1", "0"])
def test_the_next_token_repeats_the_launch(switch):
    code = """
import os
import unsloth, torch
import bitsandbytes as bnb
from unsloth.kernels import nf4_rows_hip as H, utils as U

on = os.environ["UNSLOTH_SHIM_ROWS"] == "1"
count = lambda: U.SHIM_ROWS_STATS["one"]
for dtype in (torch.bfloat16, torch.float16):
    for biased in (False, True):
        kind = dict(bias = biased, compute_dtype = dtype, quant_type = "nf4")
        layer = lambda: bnb.nn.Linear4bit(1152, 1024, **kind).to(dtype).cuda()
        lin, other = layer(), layer()
        for M in (2, 4, 8, 9, 100, 512):
            X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
            buffer = torch.empty(M, 1, 1024, dtype = dtype, device = "cuda")
            with torch.inference_mode():
                state = lin.weight.quant_state
                want = H.nf4_linear(X[:, 0], lin.weight, state, lin.bias).view(M, 1, 1024)
                lin(X)
                start = count()
                got = [lin(X), U.fast_linear_forward(lin, X), U.fast_linear_forward(lin, X, out = buffer)]
                got.append(bnb.matmul_4bit(X, lin.weight.t(), state, bias = lin.bias))
                repeated = count() - start
                assert repeated == (4 if on else 0), (M, repeated)
                assert got[2].data_ptr() == buffer.data_ptr()
                if on or not biased:
                    assert all(torch.equal(y, want) for y in got), (dtype, biased, M)
                else:  # the long way adds the bias after rounding
                    far = max(float((y.float() - want.float()).norm() / want.float().norm()) for y in got)
                    assert far < 5e-3, (dtype, M, far)
            with torch.no_grad():
                short = U.shim_one_launch_again(X, lin.weight, state, lin.bias)
                assert on == (short is not None)
                assert U.shim_one_launch_again(X, other.weight, state, lin.bias) is None
                wrong = U.shim_one_launch_again(X[..., ::2], lin.weight, state, lin.bias)
                assert wrong is None
            assert U.shim_one_launch_again(X, lin.weight, state, lin.bias) is None  # gradients on
        with torch.inference_mode():
            want = H.nf4_linear(X[:, 0], other.weight, other.weight.quant_state, lin.bias)
        lin.weight = other.weight
        with torch.no_grad():
            assert torch.equal(lin(X).view(want.shape), want)
            assert torch.equal(lin(X).view(want.shape), want)
assert not H._FAILED
"""
    env = dict(
        os.environ,
        UNSLOTH_BNB_SHIM = "1",
        UNSLOTH_SHIM_ROWS = switch,
        PYTHONPATH = os.pathsep.join(sys.path),
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env)
    assert run.returncode == 0, run.stderr[-3000:]
