# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

from tests import _cuda_on_cpu as H
import pytest

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda

from unsloth.kernels import cuda_runtime as C, nf4_experts_cuda as E

GPU = has_real_cuda() and torch.version.cuda is not None
ON_CPU = pytest.mark.skipif(not H.AVAILABLE, reason = "needs g++ on Linux")
ACTIVATIONS = {
    0: None,
    1: torch.nn.functional.silu,
    2: lambda v: torch.nn.functional.gelu(v, approximate = "tanh"),
    3: torch.nn.functional.gelu,
}
_TILES = [(4, 4, 4), (8, 2, 4), (8, 4, 1), (2, 8, 2)]


def _nvrtc():
    try:
        return C.library("nvrtc")
    except OSError:
        return None


@pytest.mark.parametrize("capability, bf16", [(75, 0), (80, 1), (86, 1), (89, 0), (120, 1)])
@pytest.mark.parametrize("share", [1, 4])
@pytest.mark.parametrize("gate, act", [(1, 0), (1, 1), (1, 2), (1, 3), (0, 0)])
@pytest.mark.parametrize("stacked", [0, 1, 2])
def test_the_kernels_build(capability, bf16, share, gate, act, stacked):
    if torch.version.cuda is None or _nvrtc() is None:
        pytest.skip("this torch brings no NVRTC")
    defines = {
        "GATE": gate,
        "BF16": bf16,
        "ACT": act,
        "INTERLEAVED": int(stacked > 0),
        "STACKED": stacked,
        "NESTED": int(stacked > 0),
        "DENSE_RW": int(stacked == 0),
        "WN": 4,
        "SPLIT": 8,
        "S": share,
    }
    source = E._SPOTS_SOURCE if stacked == 2 else E._SOURCE
    assert ("spots" in source) is (
        stacked == 2
    )  # a new text compiles and caches every kernel again
    assert len(C._compile(source, C.options_for(capability, defines))) > 1000


def _levels():
    values = [0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5627, 0.7230, 1.0]
    return torch.tensor([-1.0, *(-v for v in values[7:0:-1]), *values[:8]])


def _experts(n, N, K, nested, stacked, g, device):
    """Random 4-bit experts as moe_routed's table has them, and their values in float64."""
    size = N * K // 64
    codes = torch.randint(0, 256, (n, N, K // 2), dtype = torch.uint8, generator = g)
    if nested:
        scale = torch.randint(0, 256, (n, size), dtype = torch.uint8, generator = g)
        code2 = (torch.rand(256, generator = g) - 0.5).to(device)
        per = n * size if stacked else size
        absmax2 = torch.rand(1 if stacked else n, -(-per // 256), generator = g) * 0.1
        offset = torch.rand(1 if stacked else n, generator = g) * 0.1
        rows = scale.reshape(len(absmax2), -1)
        real = (
            code2.cpu()[rows.long()] * absmax2.repeat_interleave(256, 1)[:, : rows.shape[1]]
            + offset[:, None]
        )
    else:
        scale = real = torch.rand(n, size, generator = g) * 0.2
        code2, absmax2, offset = scale, scale, torch.zeros(n)
    levels = _levels()
    nibbles = torch.stack((codes >> 4, codes & 15), -1).reshape(n, N, K).long()
    dense = levels[nibbles].double() * real.double().reshape(n, N, K // 64).repeat_interleave(64, 2)
    codes, scale, absmax2, offset, dense = (
        H.aligned(t).to(device) for t in (codes, scale, absmax2, offset, dense)
    )
    table = {
        "w": codes,
        "a": scale,
        "a2": absmax2,
        "c2": code2.to(device),
        "off": offset,
        "lut": levels.to(device),
        "N": N,
        "K": K,
        "blocksize": 64,
        "blocksize2": 256,
        "nested": nested,
        "stacked": stacked,
    }
    if stacked == 2:  # only the scales are in one stack
        apart = [H.aligned(codes[e].cpu().clone()).to(device) for e in reversed(range(n))][::-1]
        home = torch.zeros(n + n % 2, dtype = torch.int64)
        home = H.aligned(home).to(device)
        for e, at in enumerate(apart):
            home[e] = (at.data_ptr() - home.data_ptr() - e * (N * K // 2)) // 16
        codes.fill_(0)
        table.update(w = home.view(torch.uint8), spots = home, keep = apart)
    if not stacked:
        address = lambda t: torch.tensor([row.data_ptr() for row in t], device = device)
        table["keep"] = [codes, scale, absmax2, code2]
        table.update(w = address(codes), a = address(scale), a2 = address(absmax2 if nested else scale))
        table["c2"] = address([table["c2"]] * n if nested else scale)
    return table, dense


def _case(
    gate,
    tokens,
    top_k,
    dtype,
    *,
    nested,
    stacked,
    lora,
    bias,
    device,
    N,
    K,
    n = 7,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    table, dense = _experts(n, N, K, nested, stacked, g, device)
    idx = torch.stack([torch.randperm(n, generator = g)[:top_k] for _ in range(tokens)]).reshape(-1)
    slots = len(idx)
    x = torch.randn((tokens, K) if gate else (slots, K), generator = g).to(
        dtype if gate else torch.float32
    )
    each = (x.repeat_interleave(top_k, 0) if gate else x).double().to(device)
    want = torch.einsum("pk,pnk->pn", each, dense[idx.to(device)])
    adapters = None
    if lora is not None:
        B, down = torch.randn(n, 5, N, generator = g).to(lora), torch.randn(slots, 5, generator = g)
        want += 0.7 * torch.einsum("pr,prn->pn", down.double(), B[idx].double()).to(device)
        adapters = (
            B.to(device),
            down.to(device),
            0.7,
            5,
            (B.stride(0), B.stride(2), B.stride(1)),
            0,
        )
    shift = None
    if bias is not None:
        shift = torch.randn(n, N, generator = g).to(bias).to(device)
        want += shift[idx.to(device)].double()
    return SimpleNamespace(
        x = H.aligned(x).to(device),
        idx = idx.to(device),
        table = table,
        want = want,
        lora = adapters,
        bias = shift,
        slots = slots,
        g = g,
    )


def _gate_up(
    case,
    dtype,
    act,
    interleaved,
    config = None,
):
    N, device = case.table["N"], case.idx.device
    out = torch.full((case.slots, N // 2), float("nan"), device = device)
    tokens = case.x.shape[0]
    assert E.gate_up(
        case.x,
        case.idx,
        case.table,
        case.slots // tokens,
        case.lora,
        case.bias,
        4 if case.bias is not None else 0,
        1.702,
        1.5,
        out,
        act,
        interleaved,
        config,
    ), E._FAILED
    want = case.want
    gate, up = (
        (want[:, 0::2], want[:, 1::2]) if interleaved else (want[:, : N // 2], want[:, N // 2 :])
    )
    if act == 0:
        gate, up = gate.clamp(max = 1.5), up.clamp(-1.5, 1.5)
        want = (up + 1) * gate * torch.sigmoid(1.702 * gate)
    else:
        want = ACTIVATIONS[act](gate) * up
    assert (out - want).norm() < 1e-6 * want.norm()


def _down(
    case,
    dtype,
    top_k,
    dense_rw,
    config = None,
):
    N, tokens = case.table["N"], case.slots // top_k
    rw = (
        torch.rand((tokens, 7 if dense_rw else top_k), generator = case.g)
        .to(dtype)
        .to(case.idx.device)
    )
    out = torch.full((tokens, N), float("nan"), dtype = dtype, device = case.idx.device)
    assert E.down(
        case.x,
        case.idx,
        rw,
        dense_rw,
        case.table,
        top_k,
        case.lora,
        case.bias,
        4 if case.bias is not None else 0,
        out,
        config,
    ), E._FAILED
    share = rw.gather(1, case.idx.view(tokens, top_k)) if dense_rw else rw
    want = (case.want * share.double().reshape(-1, 1)).view(tokens, top_k, N).sum(1)
    exact = (want.to(dtype).double() - want).norm()
    assert (out.double() - want).norm() < 1.001 * exact
    assert (out == want.to(dtype)).float().mean() > 0.98


@pytest.fixture
def everywhere(monkeypatch):
    """Kernels for every card and size, on the graphics card where there is one, else on the CPU."""
    monkeypatch.setattr(E, "_ENV", "all")
    monkeypatch.setattr(E, "_FAILED", [])
    monkeypatch.setattr(E, "_READY", {})
    monkeypatch.setattr(E, "_KERNELS", {})


CASES = [
    # act, interleaved, tokens, top_k, dtype, nested, stacked, LoRA, bias
    (1, False, 6, 4, "bfloat16", True, True, None, None),
    (1, False, 1, 4, "bfloat16", True, True, "float32", "float32"),
    (2, True, 9, 4, "float16", False, True, "float32", None),
    (0, True, 5, 3, "bfloat16", True, False, "bfloat16", "bfloat16"),
    (3, False, 12, 4, "float16", False, False, None, "float16"),
    (1, False, 2, 4, "bfloat16", True, True, "float16", None),
    (1, False, 6, 4, "bfloat16", True, 2, "float32", None),
    (2, True, 2, 4, "float16", False, 2, None, "float32"),
]


def _build(case, gate, device, N, K):
    act, interleaved, tokens, top_k, dtype, nested, stacked, lora, bias = case
    kind = lambda name: None if name is None else getattr(torch, name)
    return _case(
        gate,
        tokens,
        top_k,
        kind(dtype),
        nested = nested,
        stacked = stacked,
        lora = kind(lora),
        bias = kind(bias),
        device = device,
        N = N,
        K = K,
    )


@ON_CPU
@pytest.mark.parametrize("config", _TILES)
@pytest.mark.parametrize("case", CASES)
def test_gate_and_up_are_the_float64_product(everywhere, monkeypatch, tmp_path, case, config):
    H.install(monkeypatch, tmp_path, C)
    _gate_up(_build(case, True, "cpu", 80, 704), getattr(torch, case[4]), case[0], case[1], config)


@ON_CPU
@pytest.mark.parametrize("config", [*_TILES, (2, 4, 0), (4, 1, 0), None])
@pytest.mark.parametrize("dense_rw", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_down_is_the_float64_sum_rounded_once(
    everywhere, monkeypatch, tmp_path, case, dense_rw, config
):
    if config and config[2] == 0 and not case[6]:
        pytest.skip("one launch per token is for stacked experts")
    H.install(monkeypatch, tmp_path, C)
    _down(_build(case, False, "cpu", 104, 320), getattr(torch, case[4]), case[3], dense_rw, config)


@ON_CPU
@pytest.mark.parametrize("config", [(4, 4, 1), (8, 2, 4), (2, 4, 0)])
@pytest.mark.parametrize("case", [case for case in CASES if case[7] and case[6]])
def test_a_lora_as_peft_stores_it(everywhere, monkeypatch, tmp_path, case, config):
    """One row and rank of all experts lie next to each other, and the slots run beside each other."""
    H.install(monkeypatch, tmp_path, C)
    monkeypatch.setattr(E, "_TURN", (1, 1))
    for gate in (True, False):
        built = _build(case, gate, "cpu", 80, 320)
        B, h, scale, rank, _, kind = built.lora
        n, _, N = B.shape
        built.lora = B.permute(2, 1, 0).contiguous(), h, scale, rank, (1, rank * n, n), kind
        if gate:
            if config[2]:
                _gate_up(built, getattr(torch, case[4]), case[0], case[1], config)
        else:
            _down(built, getattr(torch, case[4]), case[3], False, config)


@pytest.mark.parametrize(
    "capability, gate, tokens, top_k, N, K, beside, runs, slots_read_together",
    [
        # Qwen4: 256 experts of 2048 x 512
        (86, True, 1, 8, 1024, 2048, 0, False, 1),
        (86, True, 1, 8, 1024, 2048, 256, False, 1),
        (120, True, 1, 8, 1024, 2048, 256, False, 1),
        (86, True, 2, 8, 1024, 2048, 0, False, 2),
        (86, True, 4, 8, 1024, 2048, 0, False, 4),
        (89, True, 2, 8, 1024, 2048, 0, True, 2),
        (86, True, 16, 8, 1024, 2048, 256, True, 4),
        (86, False, 1, 8, 2048, 512, 0, False, 0),
        (86, False, 8, 8, 2048, 512, 256, True, 4),
        # Flash: 512 experts of 2560 x 640
        (86, False, 2, 10, 2560, 640, 0, True, 0),
        (86, False, 2, 10, 2560, 640, 512, False, 0),
        (89, False, 4, 10, 2560, 640, 512, False, 4),
        (120, False, 4, 10, 2560, 640, 512, True, 4),
        (120, False, 2, 8, 2048, 512, 0, True, 0),
        (120, False, 2, 8, 2816, 704, 0, True, 2),
        (120, False, 4, 8, 2048, 512, 0, True, 4),
        (89, False, 1, 8, 2048, 512, 256, False, 0),
        (89, False, 1, 8, 2048, 512, 1, True, 0),
        (89, False, 8, 8, 2048, 512, 256, True, 4),
        # DeepSeek-V4.1: 5120 x 2304
        (86, True, 1, 6, 4608, 5120, 0, False, 1),
        (120, True, 1, 6, 4608, 5120, 0, True, 1),
        (120, False, 1, 6, 5120, 2304, 0, True, 1),
        # tiny experts
        (120, True, 4, 4, 128, 256, 0, False, 4),
    ],
)
def test_the_calls_it_was_faster_for(
    monkeypatch, capability, gate, tokens, top_k, N, K, beside, runs, slots_read_together
):
    monkeypatch.setattr(E, "_ENV", "1")
    config = E._config(gate, tokens, N, K, capability, not gate)
    assert config[2] == slots_read_together
    assert E._pays(gate, tokens, tokens * top_k, N, K, capability, config[2] == 0, beside) is runs


@pytest.mark.skipif(not GPU, reason = "needs an NVIDIA GPU")
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("N, K", [(1024, 2048), (1408, 2816), (5760, 2880)])
def test_on_a_card(everywhere, case, N, K):
    if case[4] == "bfloat16" and C.arch(0) < 80:
        pytest.skip("this card has no bfloat16")
    dtype = getattr(torch, case[4])
    before = E.STATS["calls"]
    _gate_up(_build(case, True, "cuda", N, K), dtype, case[0], case[1])
    for dense_rw in (False, True):
        _down(_build(case, False, "cuda", K, N // 2 // 64 * 64), dtype, case[3], dense_rw)
    assert E.STATS["calls"] == before + 3


def _x(K = 2048):
    return torch.empty(16, K)


@pytest.mark.parametrize(
    "change, taken",
    [
        ({}, True),
        ({"env": "0"}, False),
        ({"arch": 90}, False),  # not timed there
        ({"arch": 90, "env": "all"}, True),
        ({"blocksize": 128}, False),
        ({"slots": E.MAX_SLOTS + 1}, False),
        ({"K": 2048 + 32}, False),
        ({"failed": True}, False),
    ],
)
def test_what_it_takes(monkeypatch, change, taken):
    monkeypatch.setattr(E, "_ENV", change.get("env", "1"))
    monkeypatch.setattr(E, "_FAILED", [1] if "failed" in change else [])
    monkeypatch.setattr(E.C, "arch", lambda index: change.get("arch", 120))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(E, "is_rocm_torch", lambda _: False)
    K = change.get("K", 2048)
    table = {
        "blocksize": change.get("blocksize", 64),
        "K": K,
        "N": 1024,
        "nested": True,
        "blocksize2": 256,
        "w": H.aligned(torch.empty(64)),
    }
    x = H.aligned(torch.empty(16, K))
    assert E.takes(table, change.get("slots", 128), x) is taken


@ON_CPU
def test_a_kernel_that_does_not_build_leaves_the_old_way(everywhere, monkeypatch, tmp_path, capsys):
    H.install(monkeypatch, tmp_path, C)

    def broken(*args):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(C, "function", broken)
    case = _build(CASES[0], True, "cpu", 80, 704)
    out = torch.zeros(case.slots, 40)
    call = lambda: E.gate_up(
        case.x, case.idx, case.table, 4, None, None, 0, 1.0, 1.0, out, 1, False
    )
    assert call() is False and not out.any()
    assert "no compiler" in capsys.readouterr().out
    assert not E.takes(case.table, case.slots, case.x)


@ON_CPU
def test_no_module_is_loaded_inside_a_graph_capture(everywhere, monkeypatch, tmp_path):
    H.install(monkeypatch, tmp_path, C)
    case = _build(CASES[0], True, "cpu", 80, 704)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out = torch.zeros(case.slots, 40)
    before = dict(E.STATS)
    call = lambda: E.gate_up(
        case.x, case.idx, case.table, 4, None, None, 0, 1.0, 1.0, out, 1, False
    )
    assert call() is False and not E._FAILED
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert call() is True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert call() is True  # built by now
    assert E.STATS == {"calls": before["calls"] + 2, "refused": before["refused"] + 1}
