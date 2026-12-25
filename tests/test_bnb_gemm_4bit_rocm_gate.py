# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes' fused 4-bit matmul for small decode batches: on ROCm only for the measured gfx1151 (2 to 512 rows,
where bitsandbytes itself fuses), matched by arch name (ROCm reports gfx versions as capabilities), bf16 included,
UNSLOTH_BNB_GEMM_4BIT=0 off."""

import functools
import types

import pytest
import torch

U = pytest.importorskip("unsloth.kernels.utils")


def _device(
    monkeypatch,
    hip,
    arch = None,
    capability = None,
):
    monkeypatch.setattr(U, "_is_rocm_torch", lambda _torch: hip)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: types.SimpleNamespace(gcnArchName = arch),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.delenv("UNSLOTH_BNB_GEMM_4BIT", raising = False)


@pytest.mark.parametrize(
    "arch, ok",
    [
        ("gfx1151", True),
        ("gfx1151:sramecc-:xnack-", True),
        ("gfx1100", False),
        ("gfx942:sramecc+:xnack-", False),
        ("gfx1201", False),
    ],
)
def test_rocm_arch_name(monkeypatch, arch, ok):
    # gfx1151 reports capability (11, 5); the CUDA table must not be what decides.
    _device(monkeypatch, True, arch, (7, 5))
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


@pytest.mark.parametrize("capability, ok", [((7, 5), True), ((8, 0), False), ((11, 5), False)])
def test_cuda_capability_table_unchanged(monkeypatch, capability, ok):
    _device(monkeypatch, False, "gfx1151", capability)
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


def test_env_forces_any_arch(monkeypatch):
    _device(monkeypatch, True, "gfx1100", None)
    monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", "1")
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0))


def _setup(
    monkeypatch,
    hip,
    arch,
    capability,
    env = None,
):
    _device(monkeypatch, hip, arch, capability)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", None)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_DTYPES", (torch.float16,))
    monkeypatch.setattr(U, "bnb", types.SimpleNamespace())
    monkeypatch.setattr(
        torch.ops, "bitsandbytes", types.SimpleNamespace(gemm_4bit = object()), raising = False
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with torch.no_grad():
        # A CPU tensor: the lazy setup runs, then the device check declines.
        assert not U._bnb_gemm_4bit_ok(torch.zeros(2, 1, 64, dtype = torch.bfloat16), None, None)
    return U._BNB_GEMM_4BIT, U._BNB_GEMM_4BIT_DTYPES


def test_setup_on_gfx1151_takes_bf16(monkeypatch):
    on, dtypes = _setup(monkeypatch, True, "gfx1151", (11, 5))
    assert on and torch.bfloat16 in dtypes and torch.float16 in dtypes


def test_setup_off_on_other_rocm_archs(monkeypatch):
    on, _ = _setup(monkeypatch, True, "gfx1100", (11, 0))
    assert not on


def test_kill_switch(monkeypatch):
    on, _ = _setup(monkeypatch, True, "gfx1151", (11, 5), env = "0")
    assert not on


def test_cuda_t4_dtypes_unchanged(monkeypatch):
    on, dtypes = _setup(monkeypatch, False, None, (7, 5))
    assert on and dtypes == (torch.float16,)


def _rule(
    monkeypatch,
    capability,
    env = None,
):
    _device(monkeypatch, False, None, capability)
    props = types.SimpleNamespace(gcnArchName = None, memory_clock_rate = 6251000, memory_bus_width = 192)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    return U._bnb_gemm_4bit_device_rule(torch.device("cuda", 0))


def test_sm89_takes_64_bf16_rows_and_follows_bitsandbytes(monkeypatch):
    assert _rule(monkeypatch, (8, 9)) == (64, True, True)


@pytest.mark.parametrize(
    "clock_khz, bus_bits, ok",
    [
        (6251000, 192, True),  # L4, 300 GB/s
        (8501000, 128, True),  # RTX 4060 Ti class, 272 GB/s
        (10501000, 384, False),  # RTX 4090, 1008 GB/s: unmeasured
        (9001000, 384, False),  # L40S, 864 GB/s
        (None, None, False),  # torch without the fields
        (0, 0, False),
    ],
)
def test_sm89_only_with_low_memory_bandwidth(monkeypatch, clock_khz, bus_bits, ok):
    _device(monkeypatch, False, None, (8, 9))
    props = types.SimpleNamespace(gcnArchName = None)
    if clock_khz is not None:
        props.memory_clock_rate, props.memory_bus_width = clock_khz, bus_bits
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


@pytest.mark.parametrize(
    "name, ok",
    [
        ("NVIDIA GeForce RTX 5090", True),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", False),
    ],
)
def test_sm120_geforce_only(monkeypatch, name, ok):
    _device(monkeypatch, False, None, (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


def test_sm120_rule_caps_at_8_rows(monkeypatch):
    # RTX 5090: +6.6% end to end at batch 8, -1.1% at 16; bitsandbytes' own choice is followed (smaller cards).
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 5090")
    assert _rule(monkeypatch, (12, 0)) == (8, True, True)


@pytest.mark.parametrize("capability", [(12, 0), (8, 6)])
def test_forced_on_non_geforce_gets_the_other_rule(monkeypatch, capability):
    # UNSLOTH_BNB_GEMM_4BIT=1 on an RTX PRO 6000 / A10: the generic 16-row rule, not the GeForce one.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda *a: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    )
    assert _rule(monkeypatch, capability, env = "1") == U._BNB_GEMM_4BIT_OTHER_RULE
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 5080")
    forced = _rule(monkeypatch, capability, env = "1")
    assert forced == (U._BNB_GEMM_4BIT_ARCH_RULES[capability][0], True, False)


def test_t4_rule_unchanged(monkeypatch):
    assert _rule(monkeypatch, (7, 5)) == (16, False, False)
    assert U._BNB_GEMM_4BIT_SHIM_ROWS == 16


def test_env_on_other_arch_keeps_16_rows_any_dtype(monkeypatch):
    assert _rule(monkeypatch, (8, 0), env = "1") == (16, True, False)
    # =1 on a table arch: every shape fused, as before
    assert _rule(monkeypatch, (8, 9), env = "1") == (64, True, False)


class _X:
    def __init__(self, rows, K, dtype):
        self.shape, self.dtype, self.is_cuda = (rows, 1, K), dtype, True
        self.device = torch.device("cuda", 0)

    def numel(self):
        return self.shape[0] * self.shape[-1]

    def data_ptr(self):
        return 0


def _state(N, K):
    return types.SimpleNamespace(
        absmax = types.SimpleNamespace(device = torch.device("cuda", 0)),
        quant_type = "nf4",
        shape = (N, K),
        blocksize = 64,
        nested = False,
    )


@pytest.mark.parametrize(
    "rule, rows, dtype, picks, ok",
    [
        ((64, True, True), 64, torch.bfloat16, True, True),
        ((64, True, True), 65, torch.bfloat16, True, False),  # above the arch's rows
        (
            (64, True, True),
            8,
            torch.bfloat16,
            False,
            False,
        ),  # bitsandbytes would dequantize: Unsloth does
        ((64, True, True), 8, torch.float16, True, True),
        ((16, False, False), 8, torch.bfloat16, True, False),  # T4: fp16 only
        ((16, False, False), 17, torch.float16, True, False),
        ((16, False, False), 16, torch.float16, False, True),  # T4 never asks
    ],
)
def test_rows_dtype_and_bitsandbytes_choice(monkeypatch, rule, rows, dtype, picks, ok):
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_DTYPES", (torch.float16,))
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_rule", lambda device: rule)
    monkeypatch.setattr(U, "_shim_rows_declined", lambda X, W = None: False)
    asked = []
    monkeypatch.setattr(U, "_bnb_picks_fused", lambda X, q, r: asked.append(r) or picks)
    W = types.SimpleNamespace(device = torch.device("cuda", 0), data_ptr = lambda: 0)
    with torch.no_grad():
        assert bool(U._bnb_gemm_4bit_ok(_X(rows, 4096, dtype), W, _state(1024, 4096))) is ok
    assert asked == ([rows] if rule[2] and rows <= rule[0] else [])


def test_bitsandbytes_choice_is_asked_once_per_row_count(monkeypatch):
    import sys

    calls = []
    fake = types.SimpleNamespace(
        _gemm_4bit_use_custom_fn = lambda idx, dtype, M, N, K: calls.append((M, N, K)) or M <= 32
    )
    mods = {
        "bitsandbytes": types.ModuleType("bitsandbytes"),
        "bitsandbytes.backends": types.ModuleType("bitsandbytes.backends"),
        "bitsandbytes.backends.cuda": types.ModuleType("bitsandbytes.backends.cuda"),
    }
    mods["bitsandbytes.backends.cuda"].ops = fake
    mods["bitsandbytes.backends.cuda.ops"] = fake
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    q = _state(12288, 4096)
    x = _X(8, 4096, torch.bfloat16)
    assert U._bnb_picks_fused(x, q, 8) and U._bnb_picks_fused(x, q, 8)
    assert not U._bnb_picks_fused(x, q, 64)
    assert U._bnb_picks_fused(_X(8, 4096, torch.float16), q, 8)
    assert calls == [(8, 12288, 4096), (64, 12288, 4096), (8, 12288, 4096)]


def test_bitsandbytes_without_a_choice_function_dequantizes(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules, "bitsandbytes.backends.cuda", types.ModuleType("bitsandbytes.backends.cuda")
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes.backends.cuda.ops", None)
    assert not U._bnb_picks_fused(_X(8, 4096, torch.bfloat16), _state(1024, 4096), 8)


def test_declined_inputs_stop_before_any_pointer(monkeypatch):
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_shim_rows_declined", lambda X, W = None: True)
    x = _X(8, 4096, torch.float16)

    def no_pointer():
        raise RuntimeError("Cannot access data pointer of Tensor")

    x.data_ptr = no_pointer
    W = types.SimpleNamespace(device = torch.device("cuda", 0), data_ptr = no_pointer)
    with torch.no_grad():
        assert not U._bnb_gemm_4bit_ok(x, W, _state(1024, 4096))


def test_forward_ad_is_declined():
    import torch.autograd.forward_ad as fwAD

    x = torch.randn(2, 4)
    assert not U._shim_rows_declined(x)
    with fwAD.dual_level():
        assert U._shim_rows_declined(x)


def test_memory_clock_read_on_the_asked_device(monkeypatch):
    # memory_clock_rate reads the current device: switch only to a GPU that already has a CUDA context.
    current = [0]
    contexts = {0: True, 1: True, 2: False}
    clocks = {0: 6251000, 1: 10501000, 2: 6251000}
    entered = []

    class _Dev(torch.cuda.device):
        def __enter__(self):
            entered.append(self.idx)
            self.prev, current[0] = current[0], self.idx

        def __exit__(self, *a):
            current[0] = self.prev

    class _Props:
        memory_bus_width = 192

        @property
        def memory_clock_rate(self):
            return clocks[current[0]]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    # CPU-only torch builds (the CPU CI shards) have no _cuda_hasPrimaryContext; the routing is still tested there.
    monkeypatch.setattr(torch._C, "_cuda_hasPrimaryContext", lambda i: contexts[i], raising = False)
    monkeypatch.setattr(torch.cuda, "device", _Dev)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: _Props())
    for first in (0, 1):
        current[0] = first
        assert round(U._memory_gbs(torch.device("cuda", 0))) == 300
        assert round(U._memory_gbs(1)) == 504
        assert U._memory_gbs(2) is None
        assert current[0] == first
    assert 2 not in entered


def test_bitsandbytes_choice_is_cached_per_device(monkeypatch):
    import sys

    calls = []
    fake = types.SimpleNamespace(
        _gemm_4bit_use_custom_fn = lambda idx, dtype, M, N, K: calls.append(idx) or idx == 1
    )
    mods = {
        "bitsandbytes": types.ModuleType("bitsandbytes"),
        "bitsandbytes.backends": types.ModuleType("bitsandbytes.backends"),
        "bitsandbytes.backends.cuda": types.ModuleType("bitsandbytes.backends.cuda"),
    }
    mods["bitsandbytes.backends.cuda"].ops = fake
    mods["bitsandbytes.backends.cuda.ops"] = fake
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    q = _state(4096, 4096)
    x0, x1 = _X(32, 4096, torch.bfloat16), _X(32, 4096, torch.bfloat16)
    x1.device = torch.device("cuda", 1)
    assert not U._bnb_picks_fused(x0, q, 32)
    assert U._bnb_picks_fused(x1, q, 32)
    assert not U._bnb_picks_fused(x0, q, 32)
    assert calls == [0, 1]


@pytest.mark.parametrize(
    "clock_khz, rule", [(6251000, (64, True, False)), (10501000, (16, True, False))]
)
def test_forced_on_keeps_16_rows_on_fast_sm89(monkeypatch, clock_khz, rule):
    _device(monkeypatch, False, None, (8, 9))
    props = types.SimpleNamespace(
        gcnArchName = None, memory_clock_rate = clock_khz, memory_bus_width = 192
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", "1")
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    assert U._bnb_gemm_4bit_device_rule(torch.device("cuda", 0)) == rule


def test_function_modes_are_declined():
    from torch.overrides import TorchFunctionMode

    class _Mode(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    x = torch.randn(2, 4)
    with _Mode():
        assert U._shim_rows_declined(x)
    # `with torch.device(...)` is a function mode too, but dispatches nothing the kernels would bypass.
    with torch.device("cpu"):
        assert not U._shim_rows_declined(x)


def test_fake_weight_is_declined():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.randn(2, 4)
    w = FakeTensorMode().from_tensor(torch.empty(8, 1, dtype = torch.uint8))
    assert not U._shim_rows_declined(x, torch.empty(8, 1, dtype = torch.uint8))
    assert U._shim_rows_declined(x, w)

    # bitsandbytes' Params4bit is a Parameter subclass with a real pointer
    class _Params4bit(torch.nn.Parameter):
        pass

    real = _Params4bit(torch.empty(8, 1, dtype = torch.uint8), requires_grad = False)
    # a Parameter around a wrapper subclass (DTensor, a fake tensor) keeps that subclass's type
    assert U._shim_rows_declined(x, torch.nn.Parameter(w, requires_grad = False))
    assert not U._shim_rows_declined(x, real)
    assert not U._shim_rows_declined(x, torch.nn.Parameter(torch.empty(8, 1), requires_grad = False))


def test_gate_reads_no_pointer_under_a_function_mode_or_of_a_fake_weight(monkeypatch):
    from torch.overrides import TorchFunctionMode
    from torch._subclasses.fake_tensor import FakeTensorMode

    class _Observe(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            if func is torch.Tensor.data_ptr:
                raise AssertionError("data_ptr under a function mode")
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_rule", lambda device: (16, True, False))
    x = torch.zeros(8, 1, 256, dtype = torch.float16)
    q = types.SimpleNamespace(
        absmax = x, quant_type = "nf4", shape = (128, 256), blocksize = 64, nested = False
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    with torch.no_grad():
        with _Observe():
            assert not U._bnb_gemm_4bit_ok(x, x, q)
        fake_w = FakeTensorMode().from_tensor(torch.empty(1024, 1, dtype = torch.uint8))
        assert not U._bnb_gemm_4bit_ok(x, fake_w, q)


def test_cold_scan_keeps_a_context_free_sm89_card(monkeypatch):
    # GPU 0 is off the table, GPU 1 an L4 without a CUDA context yet: the process gate must stay open for it.
    _device(monkeypatch, False, None, None)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda d: (8, 0) if d in (0, None) else (8, 9)
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(U, "_memory_gbs", lambda device: None)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", None)
    monkeypatch.setattr(U, "bnb", object())
    monkeypatch.setattr(torch.ops.bitsandbytes, "gemm_4bit", object(), raising = False)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: False)
    with torch.no_grad():
        U._bnb_gemm_4bit_ok(torch.zeros(8, 1, 256), None, None)
    assert U._BNB_GEMM_4BIT is True
    assert not U._bnb_gemm_4bit_arch_ok(1)


@pytest.mark.parametrize(
    "name, ok",
    [
        ("NVIDIA GeForce RTX 3090", True),
        ("NVIDIA GeForce RTX 3060", True),
        ("NVIDIA A10", False),
        ("NVIDIA RTX A6000", False),
    ],
)
def test_sm86_geforce_only(monkeypatch, name, ok):
    _device(monkeypatch, False, None, (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


@pytest.mark.parametrize("name, on", [("NVIDIA GeForce RTX 3090", True), ("NVIDIA A10", False)])
def test_sm86_setup_turns_on_only_for_geforce(monkeypatch, name, on):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    assert _setup(monkeypatch, False, None, (8, 6))[0] is on
    if on:
        monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
        assert U._bnb_gemm_4bit_device_rule(torch.device("cuda", 0)) == (16, True, True)


def test_sm86_kill_switch_and_stand_in_stay_off(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 3090")
    assert _setup(monkeypatch, False, None, (8, 6), env = "0")[0] is False
    # fast_linear_forward's stand-in rows branch runs only where the rule does not follow bitsandbytes.
    monkeypatch.delenv("UNSLOTH_BNB_GEMM_4BIT", raising = False)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    assert U._bnb_gemm_4bit_device_rule(torch.device("cuda", 0))[2]


def _bnb_cuda_ops():
    """bitsandbytes' CUDA backend ops, or skip. importorskip only catches ImportError: on a CPU-only torch the module
    raises AttributeError (torch._C has no _cuda_getCurrentRawStream) at import."""
    try:
        import bitsandbytes.backends.cuda.ops as ops
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"bitsandbytes CUDA backend not importable here: {exc!r}")
    return ops


@pytest.mark.parametrize(
    "N, K, rows, ok",
    [
        (9728, 2560, 16, True),  # Qwen3-4B MLP on an RTX 3090: fused
        (2688, 1344, 4, True),
        (2688, 1344, 8, False),  # small weight: bitsandbytes would dequantize, Unsloth does
    ],
)
def test_sm86_follows_bitsandbytes_on_small_shapes(monkeypatch, N, K, rows, ok):
    ops = _bnb_cuda_ops()
    if not hasattr(ops, "_gpu_dispatch_props"):
        pytest.skip("bitsandbytes without the sm86 heuristic")
    monkeypatch.setattr(ops, "_gpu_dispatch_props", lambda index: (82, 8, 6))
    # The CUDA heuristic with a cache of its own: the shared one may already hold the host GPU's answers for these
    # shapes and must not keep the fake RTX 3090's, and a ROCm build binds _gemm_4bit_use_custom_fn to its own.
    custom_cuda = getattr(
        ops._gemm_4bit_use_custom_cuda, "__wrapped__", ops._gemm_4bit_use_custom_cuda
    )
    monkeypatch.setattr(ops, "_gemm_4bit_use_custom_fn", functools.cache(custom_cuda))
    _device(monkeypatch, False, None, (8, 6))
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_shim_rows_declined", lambda X, W = None: False)
    W = types.SimpleNamespace(device = torch.device("cuda", 0), data_ptr = lambda: 0)
    with torch.no_grad():
        assert bool(U._bnb_gemm_4bit_ok(_X(rows, K, torch.bfloat16), W, _state(N, K))) is ok


@pytest.mark.parametrize(
    "num_sms, N, K, rows, ok",
    [
        (170, 2048, 1024, 8, True),  # RTX 5090: bitsandbytes fuses every shape up to 8 rows
        (170, 1536, 1536, 5, True),
        (48, 2048, 1024, 8, False),  # RTX 5070: Qwen3-0.6B q_proj, bitsandbytes would dequantize
        (36, 1536, 1536, 5, False),  # RTX 5060 Ti: Qwen2.5-1.5B q_proj
        (30, 9728, 2560, 8, True),  # large weight: fused
    ],
)
def test_sm120_follows_bitsandbytes_on_small_shapes(monkeypatch, num_sms, N, K, rows, ok):
    ops = _bnb_cuda_ops()
    if not hasattr(ops, "_gpu_dispatch_props"):
        pytest.skip("bitsandbytes without the sm120 heuristic")
    monkeypatch.setattr(ops, "_gpu_dispatch_props", lambda index: (num_sms, 12, 0))
    custom_cuda = getattr(
        ops._gemm_4bit_use_custom_cuda, "__wrapped__", ops._gemm_4bit_use_custom_cuda
    )
    monkeypatch.setattr(ops, "_gemm_4bit_use_custom_fn", functools.cache(custom_cuda))
    _device(monkeypatch, False, None, (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 5070")
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_shim_rows_declined", lambda X, W = None: False)
    W = types.SimpleNamespace(device = torch.device("cuda", 0), data_ptr = lambda: 0)
    with torch.no_grad():
        assert bool(U._bnb_gemm_4bit_ok(_X(rows, K, torch.bfloat16), W, _state(N, K))) is ok


def test_sm86_small_shapes_use_their_own_heuristic_cache(monkeypatch):
    """The sm86 case neither reads the shared heuristic (a host GPU's cached answer, or the ROCm heuristic a HIP
    build binds there) nor leaves the fake RTX 3090's answers in the real CUDA cache."""
    ops = _bnb_cuda_ops()
    if not hasattr(ops, "_gpu_dispatch_props"):
        pytest.skip(reason = "bitsandbytes < 0.50 has no sm86 heuristic (_gpu_dispatch_props)")
    monkeypatch.setattr(ops, "_gemm_4bit_use_custom_fn", lambda *a: False)
    before = ops._gemm_4bit_use_custom_cuda.cache_info().currsize
    with pytest.MonkeyPatch.context() as mp:
        test_sm86_follows_bitsandbytes_on_small_shapes(mp, 9728, 2560, 16, True)
    assert ops._gemm_4bit_use_custom_cuda.cache_info().currsize == before


def _rocm_rule(
    monkeypatch,
    arch,
    env = None,
):
    _device(monkeypatch, True, arch, (11, 5))
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    return U._bnb_gemm_4bit_device_rule(torch.device("cuda", 0))


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1151:sramecc-:xnack-"])
def test_gfx1151_rule_follows_bitsandbytes_up_to_512_rows(monkeypatch, arch):
    # bitsandbytes 0.51 fuses there and wins up to its 512-row cap; 0.50 fuses only up to 8 and dequantizes slower than
    # Unsloth above that, so its own choice decides.
    assert _rocm_rule(monkeypatch, arch) == (512, True, True)
    assert U._BNB_GEMM_4BIT_MAX_ROWS >= 512


def test_gfx1151_forced_fuses_every_shape(monkeypatch):
    assert _rocm_rule(monkeypatch, "gfx1151", env = "1") == (512, True, False)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201", "gfx942:sramecc+:xnack-"])
def test_other_rocm_archs_forced_keep_the_other_rule(monkeypatch, arch):
    assert (
        _rocm_rule(monkeypatch, arch, env = "1") == U._BNB_GEMM_4BIT_OTHER_RULE == (16, True, False)
    )


def test_cuda_rules_unchanged_by_the_rocm_rule():
    assert U._BNB_GEMM_4BIT_ARCH_RULES == {
        (7, 5): (16, False, False),
        (8, 6): (16, True, True),
        (8, 9): (64, True, True),
        (12, 0): (8, True, True),
    }


@pytest.mark.parametrize(
    "rows, picks, ok",
    [
        (2, True, True),
        (16, True, True),
        (17, True, True),  # above the old 16-row limit
        (512, True, True),
        (513, True, False),  # above bitsandbytes' own cap: never asked
        (17, False, False),  # bitsandbytes 0.50 would dequantize: Unsloth does
        (8, False, False),
    ],
)
def test_gfx1151_rows_and_bitsandbytes_choice(monkeypatch, rows, picks, ok):
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_DTYPES", (torch.float16, torch.bfloat16))
    monkeypatch.setattr(U, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(U, "_shim_rows_declined", lambda X, W = None: False)
    _device(monkeypatch, True, "gfx1151", (11, 5))
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_RULE", {})
    asked = []
    monkeypatch.setattr(U, "_bnb_picks_fused", lambda X, q, r: asked.append(r) or picks)
    W = types.SimpleNamespace(device = torch.device("cuda", 0), data_ptr = lambda: 0)
    with torch.no_grad():
        assert (
            bool(U._bnb_gemm_4bit_ok(_X(rows, 2560, torch.bfloat16), W, _state(9728, 2560))) is ok
        )
    assert asked == ([rows] if rows <= 512 else [])


def test_bitsandbytes_choice_honours_its_row_cap(monkeypatch):
    # bitsandbytes 0.50 on ROCm dequantizes above 256 rows whatever its per-arch heuristic says.
    import sys

    calls = []
    fake = types.SimpleNamespace(
        _gemm_4bit_use_custom_fn = lambda idx, dtype, M, N, K: calls.append(M) or True,
        _gemm_4bit_custom_max_m = 256,
    )
    mods = {
        "bitsandbytes": types.ModuleType("bitsandbytes"),
        "bitsandbytes.backends": types.ModuleType("bitsandbytes.backends"),
        "bitsandbytes.backends.cuda": types.ModuleType("bitsandbytes.backends.cuda"),
    }
    mods["bitsandbytes.backends.cuda"].ops = fake
    mods["bitsandbytes.backends.cuda.ops"] = fake
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    q = _state(9728, 2560)
    assert U._bnb_picks_fused(_X(256, 2560, torch.bfloat16), q, 256)
    assert not U._bnb_picks_fused(_X(257, 2560, torch.bfloat16), q, 257)
    assert calls == [256]
