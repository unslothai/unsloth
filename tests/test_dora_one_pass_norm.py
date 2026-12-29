# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA one pass row norm vs float64; subprocess since TRITON_INTERPRET must precede triton."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
import torch

pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import importlib.util, itertools, sys, types, torch
    root = sys.argv[1]
    # Load unsloth/kernels/dora_norm.py and its relative imports without the package __init__ (needs a GPU).
    for name, path in (("pkg", root + "/unsloth"), ("pkg.kernels", root + "/unsloth/kernels")):
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module
    from packaging.version import Version
    zoo, zoo_utils = types.ModuleType("unsloth_zoo"), types.ModuleType("unsloth_zoo.utils")
    zoo.__path__, zoo_utils.Version, zoo.utils = [], Version, zoo_utils
    sys.modules.update({"unsloth_zoo": zoo, "unsloth_zoo.utils": zoo_utils})
    spec = importlib.util.spec_from_file_location(
        "pkg.kernels.dora_norm", root + "/unsloth/kernels/dora_norm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.__file__.startswith(root), mod.__file__

    limit_16bit = mod.MAX_RANK_16BIT
    mod.MAX_RANK_16BIT = mod.MAX_RANK  # the limits are about speed: every rank must be right
    torch.manual_seed(0)
    code, scaling, cases = torch.linspace(-1, 1, 16), 1.7, 0
    shapes = ((48, 128, 1, None), (70, 192, 5, (32, 64, 2, 4, 16)), (48, 192, 21, (64, 128, 2, 4, 8)))
    for (N, K, rank, forced), nested, wtype in itertools.product(
        shapes, (True, False), (torch.bfloat16, torch.float16)
    ):
        mod._FORCED = forced
        blocks = N * K // 64
        packed = torch.randint(0, 256, (N * K // 2, 1), dtype = torch.uint8)
        if nested:
            absmax = torch.randint(0, 256, (blocks,), dtype = torch.uint8)
            code2, absmax2 = torch.linspace(-1, 1, 256), torch.rand(-(-blocks // 256)) * 0.01
            offset = torch.tensor([0.02])
            scale = code2[absmax.long()] * absmax2[torch.arange(blocks) // 256] + offset
            state = (absmax, code, offset, absmax2, code2, 64, 256, wtype)
        else:
            scale = torch.rand(blocks) * 0.05
            state = (scale, code, None, None, None, 64, 0, wtype)
        b = packed.view(-1).long()
        dense = code[torch.stack((b >> 4, b & 15), 1).view(-1)] * scale.repeat_interleave(64)
        if wtype is torch.bfloat16:  # the interpreter truncates to bf16, a GPU rounds
            dense = (dense.view(torch.int32) >> 16 << 16).view(torch.float32)
        dense = dense.to(wtype).view(N, K)
        A, B = torch.randn(rank, K) * 0.03, torch.randn(N, rank) * 0.03
        B[:3] = 0  # as at the first step
        expected = (dense.double() + scaling * B.double() @ A.double()).norm(dim = 1)
        for weight, nf4 in ((packed, state), (dense, None)):
            out = mod.dora_row_norm(weight, A, B, scaling, torch.float32, nf4)
            error = ((out.double() - expected) / expected).abs().max().item()
            assert error < 1e-6, (N, K, rank, nested, wtype, nf4 is None, error)
            cases += 1

    # Not for this kernel: a rank above the limit, an absmax block across two rows, a float32 weight.
    mod.MAX_RANK_16BIT = limit_16bit
    for weight, nf4, big in ((packed, state, mod.MAX_RANK + 1), (dense, None, limit_16bit + 1)):
        ones = torch.ones(big, K), torch.ones(N, big)
        assert mod.dora_row_norm(weight, *ones, 1.0, torch.float32, nf4) is None
    odd = (torch.ones(48), code, None, None, None, 64, 0, torch.bfloat16)
    packed = torch.zeros((32 * 96 // 2, 1), dtype = torch.uint8)
    assert mod.dora_row_norm(packed, torch.ones(2, 96), torch.ones(32, 2), 1.0, torch.float32, odd) is None
    assert mod.dora_row_norm(dense.float(), A, B, 1.0, torch.float32) is None
    print("CASES", cases)
    """
)


def test_one_pass_norm_matches_float64():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(ROOT)],
        capture_output = True,
        text = True,
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        timeout = 900,
        cwd = ROOT,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    assert "CASES 24" in proc.stdout, proc.stdout


@pytest.fixture
def dora_mod(monkeypatch):
    ops = torch.ops.unsloth.__dict__
    monkeypatch.setitem(ops, "_dora_norm_impl", ops.get("_dora_norm_impl"))
    path = ROOT / "unsloth" / "kernels" / "dora.py"
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_one_pass", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its optimizer hook stays registered and must be importable
    spec.loader.exec_module(mod)
    return mod


def _call(mod, device = "cuda"):
    # The kernel is a stand-in here, so a tensor that only reports its device is enough.
    class Weight:
        pass

    weight = Weight()
    weight.device = torch.device(device)
    sizes, tensors = [64, 256], ["absmax", "code", "offset", "absmax2", "code2"]
    packed = (tensors, sizes, torch.bfloat16)
    return mod._one_pass_norm(None, "A", "B", weight, 2.0, torch.float32, packed), weight


def test_packed_state_reaches_the_kernel_in_its_order(dora_mod, monkeypatch):
    seen = []
    monkeypatch.setattr(dora_mod, "triton", object())
    monkeypatch.setattr(dora_mod, "_ROW_NORM", lambda *args: seen.append(args) or "norm")
    norm, weight = _call(dora_mod)
    assert norm == "norm" and dora_mod.STATS["one_pass"] == 1
    state = ("absmax", "code", "offset", "absmax2", "code2", 64, 256, torch.bfloat16)
    assert seen == [(weight, "A", "B", 2.0, torch.float32, state)]


def test_switch_cpu_and_failure_keep_the_factored_norm(dora_mod, monkeypatch):
    def broken(*args):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(dora_mod, "triton", object())
    monkeypatch.setattr(dora_mod, "_ROW_NORM", broken)
    assert _call(dora_mod, "cpu")[0] is None
    monkeypatch.setattr(dora_mod, "_ONE_PASS_NORM", False)
    assert _call(dora_mod)[0] is None
    monkeypatch.setattr(dora_mod, "_ONE_PASS_NORM", True)
    with pytest.warns(UserWarning, match = "one pass norm failed"):
        assert _call(dora_mod)[0] is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _call(dora_mod)[0] is None  # not tried again
    assert dora_mod.STATS["one_pass"] == 0


@pytest.mark.parametrize(
    "capability, rows", [((7, 0), 0), ((7, 5), 32), ((8, 0), 64), ((9, 0), 64)]
)
def test_rows_per_program_by_card_generation(monkeypatch, capability, rows):
    pytest.importorskip("unsloth")
    import unsloth.kernels.dora_norm as dora_norm

    asked, launched = [], []
    dora_norm._rows_per_program.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device = None: asked.append(device) or capability
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: torch.no_grad())
    monkeypatch.setattr(torch, "empty", lambda *a, **k: torch.zeros(()))
    monkeypatch.setattr(
        dora_norm,
        "launch",
        lambda kernel, grid, args, n, constants, *a, **k: launched.append((grid, constants)),
    )

    class OnCard(torch.Tensor):
        device = torch.device("cuda", 0)

    weight = torch.zeros(4096, 256, dtype = torch.float16).as_subclass(OnCard)
    A, B = torch.zeros(16, 256), torch.zeros(4096, 16)
    out = [dora_norm.dora_row_norm(weight, A, B, 1.0, torch.float32) for _ in range(2)]
    if rows:
        grid, constants = launched[0]
        assert constants["BLOCK_N"] == rows and grid[0] == 4096 // rows
    else:
        assert out == [None, None] and not launched  # the caller takes the factored norm
    assert len(asked) == 1
    dora_norm._rows_per_program.cache_clear()
