# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from tests import _cuda_on_cpu as H
import pytest

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda

from unsloth.kernels import cuda_runtime as C, packed_experts_cuda as P

pytest.importorskip("unsloth_zoo.gguf_kernels")
from unsloth_zoo.gguf_kernels.reference import dequantize_reference
from unsloth_zoo.gguf_kernels.testing import random_packed

GPU = has_real_cuda() and torch.version.cuda is not None
KINDS = sorted(P.TYPES)


def _nvrtc():
    try:
        return C.library("nvrtc")
    except OSError:
        return None


@pytest.mark.parametrize("capability, bf16", [(75, 0), (86, 1), (89, 0), (120, 1)])
@pytest.mark.parametrize("share", [1, 4])
@pytest.mark.parametrize("kind, wide", [(k, 0) for k in KINDS] + [(k, 1) for k in sorted(P.UNITS)])
def test_the_kernel_builds(capability, bf16, share, kind, wide):
    if torch.version.cuda is None or _nvrtc() is None:
        pytest.skip("this torch brings no NVRTC")
    values, size = P.TYPES[kind]
    defines = {
        "FLOATS": 1,
        "BF16": bf16,
        "TYPE": kind,
        "QK": values,
        "BS": size,
        "WN": 4,
        "SPLIT": 4,
        "S": share,
        "ACT": 1,
        "WIDE": wide,
    }
    assert len(C._compile(P._SOURCE, C.options_for(capability, defines))) > 1000


def _check(
    kind,
    rows,
    dtype,
    device,
    *,
    with_addend = False,
    config = None,
    n = 9,
    N = 104,
    K = 512,
    half = None,
):
    g = torch.Generator().manual_seed(kind + rows)
    packed = torch.stack(
        [random_packed(kind, N, K, seed = e + kind, special = False).reshape(-1) for e in range(n)]
    )
    dense = torch.stack(
        [dequantize_reference(p.reshape(N, -1), kind, (N, K), torch.float32) for p in packed]
    ).double()
    expert = (
        torch.randint(0, n, (rows,), generator = g).sort().values
    )  # some experts have no row, some more than four
    counts = torch.bincount(expert, minlength = n).int()
    x = torch.randn(rows, K, generator = g).to(dtype)
    addend = torch.randn(rows, N, generator = g).to(dtype) if with_addend else None
    want = torch.einsum("mk,mnk->mn", x.double(), dense[expert])
    if with_addend:
        want += addend.double()
    out = torch.full((rows, N), float("nan"), dtype = dtype, device = device)
    move = lambda t: None if t is None else H.aligned(t).to(device)
    packed = packed.reshape(n, N, -1)
    if half is not None:  # one half of a stack whose other half has longer rows
        width = packed.shape[-1]
        both = torch.randint(256, (n, 2 * N, -(-(width + 48) // 16) * 16), dtype = torch.uint8)
        both[:, half * N : (half + 1) * N, :width] = packed
        packed = move(both)[:, half * N : (half + 1) * N, :width]
        assert not packed.is_contiguous()
    else:
        packed = move(packed)
    assert P.grouped_rows(
        move(x), packed, kind, (n, N, K), counts.to(device), move(addend), out, config
    ), P._FAILED
    once = want.to(dtype)
    assert (out.cpu() == once).float().mean() > 0.99
    assert (out.cpu().double() - want).norm() < 1.001 * (once.double() - want).norm()


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(P, "_FAILED", [])
    monkeypatch.setattr(P.E, "_READY", {})
    monkeypatch.setattr(P.E, "_KERNELS", {})


@pytest.fixture(params = [False, True], ids = ["by_code", "by_unit"])
def reads(request, monkeypatch):
    monkeypatch.setattr(P, "_ENV", "1")
    monkeypatch.setattr(P, "WIDE_CARDS", {C.arch(0) if GPU else 120} if request.param else set())
    if request.param:  # larger cards keep the other kernel by default
        processors = C.processors
        monkeypatch.setattr(
            C, "processors", lambda index: min(processors(index), P.WIDE_PROCESSORS)
        )


@pytest.mark.skipif(not H.AVAILABLE, reason = "needs g++ on Linux")
@pytest.mark.parametrize(
    "rows, dtype, with_addend, config",
    [(20, "bfloat16", False, (4, 4, 4)), (9, "float16", True, (2, 2, 1))],
)
@pytest.mark.parametrize("kind", KINDS)
def test_the_product_is_rounded_once(
    fresh, reads, monkeypatch, tmp_path, kind, rows, dtype, with_addend, config
):
    H.install(monkeypatch, tmp_path, C)
    _check(kind, rows, getattr(torch, dtype), "cpu", with_addend = with_addend, config = config)


@pytest.mark.skipif(not H.AVAILABLE, reason = "needs g++ on Linux")
@pytest.mark.parametrize("half", [0, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_a_half_of_a_stack_is_read_where_it_lies(fresh, reads, monkeypatch, tmp_path, kind, half):
    H.install(monkeypatch, tmp_path, C)
    _check(kind, 20, torch.bfloat16, "cpu", config = (4, 4, 2), half = half)


def test_a_half_with_unaligned_rows_is_declined(fresh):
    x = H.aligned(torch.zeros(4, 256, dtype = torch.bfloat16))
    both = H.aligned(torch.zeros(3, 32, 66, dtype = torch.uint8))
    counts, out = torch.tensor([4, 0, 0], dtype = torch.int32), torch.zeros(4, 16, dtype = x.dtype)
    assert P._run(x, both[:, :16], 16, (3, 16, 256), counts, None, out, (4, 1, 1)) is False


@pytest.mark.skipif(not GPU, reason = "needs an NVIDIA GPU")
@pytest.mark.parametrize("half", [0, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_a_half_on_a_card(fresh, reads, kind, half):
    dtype = torch.bfloat16 if C.arch(0) >= 80 else torch.float16
    _check(kind, 64, dtype, "cuda", n = 64, N = 768, K = 2048, half = half)


@pytest.mark.skipif(not GPU, reason = "needs an NVIDIA GPU")
@pytest.mark.parametrize("rows", [1, 10, 20, 64, 160, 256])
@pytest.mark.parametrize("K", [512, 2048])
@pytest.mark.parametrize("kind", KINDS)
def test_on_a_card(fresh, reads, kind, K, rows):
    dtype = torch.bfloat16 if C.arch(0) >= 80 else torch.float16
    _check(kind, rows, dtype, "cuda", with_addend = rows % 20 == 0, n = 64, N = 768, K = K)


@pytest.mark.parametrize(
    "kind, rows, K, experts, capability, taken",
    [
        (12, 32, 2048, 256, 120, True),
        (
            12,
            64,
            2048,
            256,
            120,
            False,
        ),  # today's kernel reads those rows at the speed of the memory
        (12, 128, 512, 256, 120, True),
        (14, 256, 2048, 256, 86, True),
        (14, 256, 2816, 128, 86, False),  # two rows for every expert
        (8, 16, 2048, 256, 89, True),
        (8, 10, 2560, 512, 89, False),
        (8, 160, 2560, 512, 120, False),
        (8, 64, 512, 256, 89, False),
        (8, 64, 512, 256, 86, True),
        (23, 160, 2560, 512, 90, False),  # not timed there
        (13, 160, 2560, 512, 120, False),
        (13, 10, 2560, 512, 120, True),
        (13, 80, 2560, 512, 86, True),
        (13, 256, 512, 256, 120, False),  # slower once a tenth of the experts takes 60%
        (6, 40, 4096, 512, 86, False),
        (6, 40, 4096, 512, 120, True),
        (2, 80, 4096, 512, 86, True),
        (29, 10, 4096, 512, 89, True),
        (29, 40, 4096, 512, 89, False),
        (22, 10, 4096, 512, 89, True),
        (21, 10, 4096, 512, 86, True),
        (29, 10, 4096, 512, 86, True),
        (16, 12, 4096, 8, 86, True),
        (16, 13, 4096, 8, 86, False),
        (16, 96, 4096, 8, 86, False),
        (19, 128, 5120, 16, 86, False),
        (10, 512, 2880, 32, 86, False),
        (11, 8, 2816, 128, 86, True),
        (29, 80, 4096, 512, 89, True),
        (1000, 20, 2048, 256, 120, False),
    ],
)
def test_it_takes_what_it_does_faster(monkeypatch, kind, rows, K, experts, capability, taken):
    monkeypatch.setattr(P, "_FAILED", [])
    monkeypatch.setattr(P, "_ENV", "1")
    monkeypatch.setattr(C, "arch", lambda index: capability)
    monkeypatch.setattr(C, "processors", lambda index: 34)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(P.E, "is_rocm_torch", lambda _: False)
    x = H.aligned(torch.empty(rows, K, dtype = torch.bfloat16))
    assert P.takes(x, kind, (experts, 1024, K)) is taken
    monkeypatch.setattr(P, "_ENV", "0")
    assert P.takes(x, kind, (experts, 1024, K)) is False


@pytest.mark.skipif(not H.AVAILABLE, reason = "needs g++ on Linux")
@pytest.mark.parametrize("kind, rows", [(22, 1), (22, 12), (29, 1), (29, 24)])
@pytest.mark.parametrize("processors, taken", [(34, True), (84, True), (85, False), (128, False)])
def test_long_rows_on_rtx_40_in_a_chain_of_layers(
    fresh, monkeypatch, tmp_path, kind, rows, processors, taken
):
    H.install(monkeypatch, tmp_path, C)
    monkeypatch.setattr(P, "_ENV", "1")
    monkeypatch.setattr(C, "arch", lambda index: 89)
    monkeypatch.setattr(C, "processors", lambda index: processors)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(P.E, "is_rocm_torch", lambda _: False)
    ready, wide = P.E._ready, []
    monkeypatch.setattr(
        P.E,
        "_ready",
        lambda i, name, defines, *a: wide.append(defines["WIDE"]) or ready(i, name, defines, *a),
    )
    n, K = 32, 3072
    counts = torch.bincount(torch.arange(rows), minlength = n).int()
    x = H.aligned(torch.randn(rows, K).to(torch.bfloat16))
    for layer in range(3):
        assert P.takes(x, kind, (n, K, K)) is taken
        if taken:
            packed = H.aligned(random_packed(kind, n * K, K, seed = layer, special = False))
            out = H.aligned(torch.empty(rows, K, dtype = x.dtype))
            assert P.grouped_rows(x, packed, kind, (n, K, K), counts, None, out), P._FAILED
            x = H.aligned(out / out.float().std().to(out.dtype))
    assert wide == [True] * (6 if taken else 0)


@pytest.mark.parametrize(
    "rows, processors, share",
    [(1, 28, 1), (12, 28, 1), (16, 28, 2), (16, 82, 1), (24, 82, 1), (32, 28, 4)]
    + [(32, 82, 0), (48, 82, 0), (64, 82, 4), (64, 84, 4), (512, 82, 4)],
)
def test_rows_share_a_block_where_enough_blocks_are_left(rows, processors, share):
    for capability in (86, 89):
        assert P._share(rows, processors, 19, capability) == share
    assert P._share(rows, processors, 16, 120) == (1 if rows <= 24 else share)
    assert P._share(rows, processors, 19, 120) == (1 if rows <= 24 else 0)


@pytest.mark.skipif(not H.AVAILABLE, reason = "needs g++ on Linux")
@pytest.mark.parametrize(
    "cards, processors, wide", [({120}, 28, 1), ({120}, 82, 0), ({120}, 170, 0), (set(), 28, 0)]
)
def test_which_way_the_blocks_are_read(fresh, monkeypatch, tmp_path, cards, processors, wide):
    H.install(monkeypatch, tmp_path, C)
    monkeypatch.setattr(C, "processors", lambda index: processors)
    monkeypatch.setattr(P, "_ENV", "1")
    monkeypatch.setattr(P, "WIDE_CARDS", cards)
    ready, seen = P.E._ready, []
    monkeypatch.setattr(
        P.E,
        "_ready",
        lambda i, name, defines, *a: seen.append(defines) or ready(i, name, defines, *a),
    )
    _check(16, 32, torch.bfloat16, "cpu")
    assert [int(d["WIDE"]) for d in seen] == [wide, wide]


def test_every_layout_divides_the_columns():
    for kind in KINDS:
        for K in (128, 256, 512, 2048, 5120):
            for rows in (1, 16, 64, 160, 512):
                for capability in (86, 120):
                    groups, warps, share = P._config(rows, K, kind, capability)
                    assert warps == 1 or K // 64 >= 2 * warps
                    # One block's shared memory: 48 KB at most.
                    assert groups * 8 * warps * 4 * share * 4 + 2048 < 48 * 1024
