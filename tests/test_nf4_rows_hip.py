# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The one pass 4-bit kernel for AMD Radeon (unsloth/kernels/nf4_rows_hip.py): which calls it takes (anywhere), and
its products against a float64 reference (on a Radeon it supports)."""

import importlib.util
import os
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    path = os.path.join(ROOT, "unsloth", "kernels", "nf4_rows_hip.py")
    spec = importlib.util.spec_from_file_location("_nf4_rows_hip_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        (256, 4096, 2560, torch.bfloat16, {}, True),
        (257, 4096, 2560, torch.bfloat16, {}, False),
        (4, 1024, 2560, torch.float32, {}, False),
        (4, 1024, 2592, torch.bfloat16, {}, False),
        (4, 1024, 2560, torch.bfloat16, {"quant_type": "fp4"}, False),
        (4, 1024, 2560, torch.bfloat16, {"blocksize": 128}, False),
        (4, 1024, 2560, torch.bfloat16, {"state2": types.SimpleNamespace(blocksize = 128)}, False),
    ],
)
def test_which_calls_it_takes(monkeypatch, rows, N, K, dtype, changes, takes):
    H = _load()
    monkeypatch.setattr(H, "_arch", lambda index: "gfx1151")
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)
    assert H.applies(_input(rows, K, dtype), _state(N, K, **changes)) is takes


def test_other_cards_keep_dequantize(monkeypatch):
    H = _load()
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)
    for arch in ("gfx1030", "gfx90a", "gfx1100", "gfx1201"):
        monkeypatch.setattr(H, "_arch", lambda index, arch = arch: arch)
        assert not H.applies(_input(4, 2560), _state(1024, 2560))
    monkeypatch.setattr(H, "_arch", lambda index: "gfx1151")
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
                    # More than 8 accumulators do not fit the registers.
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
        # One rounding of the levels to 16 bit and one of the result.
        limit = 4e-3 if dtype is torch.bfloat16 else 6e-4
        error = (got.double() - want).norm(dim = 1) / want.norm(dim = 1)
        assert error.max() < limit, (rows, error.max())
        with_bias = H.nf4_rows(X, packed.cuda(), *parts, levels.cuda(), N, bias = bias)
        want = want + bias.double()
        assert ((with_bias.double() - want).norm() / want.norm()) < limit


def test_kept_programs_are_checked(monkeypatch, tmp_path):
    H = _load()
    built = []
    monkeypatch.setenv("UNSLOTH_NF4_ROWS_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        H, "_compile", lambda options: built.append(options) or b"\x7fELF" + bytes(99)
    )
    version = ["9.0"]
    monkeypatch.setattr(H, "_compiler_version", lambda: version[0])
    build = lambda arch = "gfx1151": H._build(arch, 11, True, (1, 2, 8))
    program = build()
    assert build() == program and len(built) == 1
    (kept,) = tmp_path.iterdir()
    data = kept.read_bytes()
    for damaged in (data[:-1], data[:40] + b"?" + data[41:], b""):  # cut short, changed, empty
        kept.write_bytes(damaged)
        assert build() == program
        assert kept.read_bytes() == data
    assert len(built) == 4
    build("gfx1150")
    version[0] = "9.1"
    build()
    assert len(built) == 6 and len(list(tmp_path.iterdir())) == 3


def test_a_failed_compile_leaves_todays_path_with_one_line(monkeypatch, capsys):
    H = _load()
    monkeypatch.setattr(H, "_arch", lambda index: "gfx1151")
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
    assert not H.applies(_input(2, 128), _state(64, 128))  # not tried again
