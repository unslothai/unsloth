# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""The int8 TMA kernels are launched thousands of times per step: what a launch may skip, and what it must still see."""

import gc
import itertools
import types
import weakref

import pytest
import torch

pytest.importorskip("triton")
from unsloth.kernels import fp8_lora
from unsloth.kernels import int8_lora as IL
from unsloth.kernels import triton_launch as TL

if IL.TensorDescriptor is None:
    pytest.skip("this Triton has no TensorDescriptor", allow_module_level = True)


class _Kernel:
    """Stands for a compiled kernel: counts Triton's own launches and the short ones."""

    constexprs = ()

    def __init__(self, n_args = None):
        self.bound, self.runs, self.n_args = [], [], n_args
        run = lambda *args: self.runs.append(args[9:])
        self.compiled = types.SimpleNamespace(run = run, function = 0, packed_metadata = b"")

    def __getitem__(self, grid):
        def go(*args, **kwargs):
            names = [k for k in kwargs if k not in ("enable_fp_fusion", "num_warps", "num_stages")]
            self.arg_names = [f"a{i}" for i in range(len(args))] + names
            self.bound.append(args)
            return self.compiled

        return go


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setattr(TL, "_ENABLED", True)
    monkeypatch.setattr(TL, "_HIP", False)
    monkeypatch.setattr(TL, "_raw_stream", lambda index: 0)
    monkeypatch.setattr(TL, "_hooks_set", lambda: False)
    monkeypatch.setattr(TL, "_CACHE", {})
    monkeypatch.setattr(TL, "_KERNELS", {})
    return TL


@pytest.fixture
def tma_card(monkeypatch, launcher):
    monkeypatch.setattr(IL, "_FAST_KERNELS", True)
    monkeypatch.setattr(IL, "_ROCM", False)
    monkeypatch.setattr(IL, "_MULTI_GPU", False)
    monkeypatch.setattr(IL, "_TRITON", (3, 9, 0))
    monkeypatch.setattr(IL, "_sm_count", lambda index: 170)
    monkeypatch.setattr(IL, "_TMA_LARGE_CARD_ROWS", 0)
    monkeypatch.setattr(IL, "_arch", lambda device, arch = IL._arch_for((12, 0)): arch)
    monkeypatch.setattr(IL, "_TMA_STATE", {("fwd", None): True, ("dgrad", None): True})
    monkeypatch.setattr(IL, "_TMA_FIELDS", {})
    monkeypatch.setattr(IL, "_FAST_DGRAD_OFF", set())
    monkeypatch.setattr(fp8_lora, "_fast_launch", TL.launch)
    kernels = types.SimpleNamespace(fwd = _Kernel(), dgrad = _Kernel())
    monkeypatch.setattr(IL, "_int8_mm_tma_kernel", kernels.fwd)
    monkeypatch.setattr(IL, "_int8_dgrad_fast_kernel", kernels.dgrad)
    return kernels


def _forward(
    M,
    N,
    K,
    R,
    dtype,
    transposed = False,
    padding = 0,
):
    x, w = torch.zeros(M, K, dtype = torch.int8), torch.zeros(N, K, dtype = torch.int8)
    A = torch.zeros(M, R + padding, dtype = dtype)[:, :R]
    B = torch.zeros(N, R, dtype = dtype).t() if transposed else torch.zeros(R, N, dtype = dtype)
    return IL._mm_lora(x, torch.ones(M), w, torch.ones(N), A, B, 2.0, dtype)


def _gradient(
    M,
    N,
    K,
    R,
    dtype,
    transposed = False,
    padding = 0,
):
    y, w = torch.zeros(M, N, dtype = torch.int8), torch.zeros(K, N, dtype = torch.int8)
    A = torch.zeros(M, R + padding, dtype = dtype)[:, :R]
    B = torch.zeros(K, R, dtype = dtype).t() if transposed else torch.zeros(R, K, dtype = dtype)
    return IL._dgrad_mm(y, torch.ones(M), w, None, dtype, lora = (A, B, 2.0))


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sliced", [False, True])
def test_the_descriptor_is_the_one_triton_makes(monkeypatch, dtype, sliced):
    monkeypatch.setattr(IL, "_TMA_FIELDS", {})
    for rows in (96, 200):  # the first one is Triton's, the second one is not
        t = torch.zeros(rows, 384, dtype = dtype)
        t = t[:, :256] if sliced else t
        desc, ref = (
            IL._tma_descriptor(t, (128, 64)),
            IL.TensorDescriptor.from_tensor(t, [128, 64]),
        )
        assert type(desc) is type(ref) and desc.base is t
        assert {k: v for k, v in vars(desc).items() if k != "base"} == {
            k: v for k, v in vars(ref).items() if k != "base"
        }


def test_what_is_kept_does_not_hold_the_first_tensor(monkeypatch):
    monkeypatch.setattr(IL, "_TMA_FIELDS", {})
    t = torch.zeros(256, 256, dtype = torch.int8)
    ref = weakref.ref(t)
    IL._tma_descriptor(t, (128, 64))
    del t
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("call, name", [(_forward, "fwd"), (_gradient, "dgrad")])
def test_a_repeated_launch_looks_only_at_the_short_key(monkeypatch, tma_card, call, name):
    kernel = getattr(tma_card, name)
    for _ in range(2):
        call(200, 256, 384, 8, torch.bfloat16)
    bound, runs = len(kernel.bound), len(kernel.runs)
    monkeypatch.setattr(TL, "_number_key", lambda arg: pytest.fail("looked at every argument"))
    monkeypatch.setattr(IL, "_capability", lambda device: pytest.fail("asked the card again"))
    call(200, 256, 384, 8, torch.bfloat16)
    assert len(kernel.bound) == bound and len(kernel.runs) == runs + 1


@pytest.mark.parametrize("call, name", [(_forward, "fwd"), (_gradient, "dgrad")])
def test_the_short_key_tells_apart_what_triton_tells_apart(monkeypatch, tma_card, call, name):
    """Two calls with one short key must have one full key, else a kernel made for other sizes would run."""
    seen, launch = {}, TL.launch

    def spy(kernel, grid, args, n_tensors, constexprs, index, same, **options):
        full = (
            tuple(constexprs.items()),
            tuple(options.items()),
            tuple(TL._number_key(arg) for arg in args[n_tensors:]),
        )
        short = (same, tuple(map(TL._tensor_key, args[:n_tensors])))
        assert same is not None and seen.setdefault(short, full) == full
        return launch(kernel, grid, args, n_tensors, constexprs, index, same, **options)

    monkeypatch.setattr(fp8_lora, "_fast_launch", spy)
    sizes = itertools.product(
        (1, 16, 17, 200),
        (128, 256),
        (256, 384),
        (1, 8, 16, 40),
        (torch.bfloat16, torch.float16),
        (False, True),
        (0, 8),
    )
    for size in sizes:
        call(*size)
    assert len(set(seen.values())) > 20
    assert len(TL._CACHE) <= TL._MAX_ENTRIES


def test_the_kept_entries_stay_bounded(monkeypatch, launcher):
    monkeypatch.setattr(TL, "_MAX_ENTRIES", 50)
    kernel, x = _Kernel(), torch.zeros(8)
    for n in range(2, 400):
        for _ in range(2):
            TL.launch(kernel, (1,), (x, n), 1, {"A": 1}, 0, (n,), num_warps = 4)
        assert len(TL._CACHE) <= 52
    assert all(len(run) == 3 for run in kernel.runs)  # x, n and A


@pytest.mark.parametrize("state, asked", [(None, 1), (True, 0), (False, 0)])
def test_the_card_is_asked_until_it_has_passed(monkeypatch, tma_card, state, asked):
    monkeypatch.setattr(IL, "_TMA_STATE", {} if state is None else {("fwd", None): state})
    calls = []
    monkeypatch.setattr(IL, "_capability", lambda device: calls.append(1) or (9, 0))
    monkeypatch.setattr(IL, "_int8_mm_lora_kernel", _Kernel())
    _forward(200, 256, 384, 8, torch.bfloat16)
    assert len(calls) == asked
    assert bool(tma_card.fwd.bound) == (state is True)


@pytest.mark.parametrize("state", [None, True])
@pytest.mark.parametrize("spoil", ["address", "pitch"])
@pytest.mark.parametrize(
    "call, name", [("fwd", "_int8_mm_lora_kernel"), ("dgrad", "_int8_dgrad_kernel")]
)
def test_a_tensor_tma_cannot_read_takes_the_kernel_without_it(
    monkeypatch, tma_card, call, name, spoil, state
):
    """Only for that call: the card keeps its TMA kernels."""
    M, dtype = 64, torch.bfloat16
    codes = {
        "address": torch.zeros(M * 256 + 1, dtype = torch.int8)[1:].view(M, 256),
        "pitch": torch.zeros(M, 264, dtype = torch.int8)[:, :256],
    }[spoil]
    good, w = torch.zeros(M, 256, dtype = torch.int8), torch.zeros(256, 256, dtype = torch.int8)
    L, Rm, ones = torch.zeros(M, 8, dtype = dtype), torch.zeros(8, 256, dtype = dtype), torch.ones(256)
    monkeypatch.setattr(IL, name, _Kernel())
    monkeypatch.setattr(IL, "_close", lambda out, ref: True)
    monkeypatch.setattr(IL, "_capability", lambda device: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(IL, "_TMA_STATE", {} if state is None else {(call, None): True})
    run = (
        (lambda x: IL._mm_lora(x, ones[:M], w, ones, L, Rm, 2.0, dtype))
        if call == "fwd"
        else (lambda x: IL._dgrad_mm(x, ones[:M], w, None, dtype, lora = (L, Rm, 2.0)))
    )
    IL.reset_int8_lora_stats()
    run(codes)
    assert IL.INT8_LORA_STATS["fwd_tma" if call == "fwd" else "dgrad_tma"] == 0
    for _ in range(2):
        run(good)
    assert IL.INT8_LORA_STATS["fwd_tma" if call == "fwd" else "dgrad_tma"] == 2
    assert IL._TMA_STATE[(call, None)] is True
    IL.reset_int8_lora_stats()


def test_an_empty_tensor_gets_no_descriptor(monkeypatch):
    monkeypatch.setattr(IL, "_TMA_FIELDS", {})
    for rows in (0, 64, 0):
        t = torch.zeros(rows, 128, dtype = torch.int8)
        if rows:
            IL._tma_descriptor(t, (128, 64))
        else:
            with pytest.raises(IL._Unreadable):
                IL._tma_descriptor(t, (128, 64))


@pytest.fixture
def chosen(monkeypatch, tma_card):
    """What is launched: the real kernel's name, its grid, constants and options (one compiled kernel each)."""
    names = ("_int8_mm_kernel", "_int8_mm_lora_kernel", "_int8_mm_tma_kernel")
    names += ("_int8_dgrad_kernel", "_int8_dgrad_fast_kernel")
    of = {}
    for name in names:
        kernel = _Kernel()
        of[id(kernel)] = name
        monkeypatch.setattr(IL, name, kernel)
    seen = []

    def spy(
        kernel,
        grid,
        args,
        n_tensors,
        constexprs,
        index,
        same = None,
        **options,
    ):
        seen.append((of[id(kernel)], grid, tuple(constexprs.items()), tuple(options.items())))

    monkeypatch.setattr(fp8_lora, "_fast_launch", spy)
    monkeypatch.setattr(IL, "_TMA_LARGE_CARD_ROWS", 512)
    monkeypatch.setattr(IL, "_capability", lambda device: (12, 0))

    def launched(
        rows,
        fast = True,
        sms = 170,
    ):
        monkeypatch.setattr(IL, "_FAST_KERNELS", fast)
        monkeypatch.setattr(IL, "_sm_count", lambda index: sms)
        seen.clear()
        for call in (_forward, _gradient):
            call(rows, 256, 384, 8, torch.bfloat16)
        x, w = torch.zeros(rows, 384, dtype = torch.int8), torch.zeros(256, 384, dtype = torch.int8)
        IL._mm(x, torch.ones(rows), w, torch.ones(256), None, torch.bfloat16)
        IL._dgrad_mm(x, torch.ones(rows), w, None, torch.bfloat16)
        return list(seen)

    return launched


@pytest.mark.parametrize("sms", [84, 170])  # RTX 5080, RTX 5090
@pytest.mark.parametrize("rows", [1, 100, 200, 400, 511])
def test_few_rows_on_a_large_card_launch_the_earlier_kernels(chosen, rows, sms):
    """Kernel, grid, constants and options are those of UNSLOTH_INT8_LORA_FAST_KERNELS=0."""
    launches = chosen(rows, sms = sms)
    assert launches == chosen(rows, fast = False, sms = sms) and len(launches) == 4
    assert not any("tma" in name or "fast" in name for name, *_ in launches)


@pytest.mark.parametrize("rows, sms", [(512, 170), (1024, 170), (4096, 84), (200, 36), (1, 70)])
def test_more_rows_or_a_smaller_card_keep_tma(chosen, rows, sms):
    names = [name for name, *_ in chosen(rows, sms = sms)]
    fwd, dgrad = "_int8_mm_tma_kernel", "_int8_dgrad_fast_kernel"
    assert names == [fwd, dgrad, fwd, dgrad]


def test_cards_without_tma_keep_their_fast_gradient(monkeypatch, chosen):
    """An RTX 3090 has 82 SMs, an RTX 4090 has 128."""
    monkeypatch.setattr(IL, "_TMA_STATE", {})
    monkeypatch.setattr(IL, "_fast_dgrad_ok", lambda device: True)
    for cap, sms in (((8, 6), 82), ((8, 9), 128)):
        monkeypatch.setattr(IL, "_capability", lambda device: cap)
        names = [name for name, *_ in chosen(200, sms = sms)]
        assert names[1] == names[3] == "_int8_dgrad_fast_kernel"


def test_a_row_length_never_changes_its_kernel_within_a_run(chosen):
    """Mixed rows need both sets, and each kernel is made once: nothing is compiled again when lengths alternate."""
    what = lambda launches: [(name, constants, options) for name, _, constants, options in launches]
    lengths = [1024, 200, 511, 512, 80, 700, 400]
    first = {rows: what(chosen(rows)) for rows in lengths}
    for rows in lengths * 3 + lengths[::-1]:
        assert what(chosen(rows)) == first[rows]
    made = {kernel for kernels in first.values() for kernel in kernels}
    earlier = {kernel for rows in lengths for kernel in what(chosen(rows, fast = False))}
    assert len(earlier) == 4 and len(made) == 8 and earlier < made
