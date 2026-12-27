# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed GGUF weight (+ LoRA) in one launch on NVIDIA (unsloth/kernels/gguf_lora_rows_cuda.py)."""

import contextlib
import gc
import inspect
import types
import weakref

import pytest
import torch

import unsloth  # noqa: F401
from real_accelerator import has_real_cuda
from unsloth.kernels import gguf_generic_decode as D
from unsloth.kernels import gguf_lora_rows_cuda as G

formats = pytest.importorskip("unsloth_zoo.gguf_kernels.formats")
CARD = has_real_cuda() and torch.version.cuda is not None
card = pytest.mark.skipif(not CARD, reason = "NVIDIA CUDA")
DTYPE = torch.bfloat16 if CARD and torch.cuda.get_device_capability()[0] >= 8 else torch.float16


@contextlib.contextmanager
def _recorded_step():
    """As inside a one-token step that generate() replays as a CUDA graph."""
    state = pytest.importorskip("unsloth_zoo.decode_graph_state")
    with state.graph_generate(), state.graph_decode_step(), D._hooked_step():
        yield


def _packed(
    ggml_type,
    N,
    K,
    device = "cpu",
):
    from unsloth_zoo.gguf_kernels.testing import random_packed
    packed = random_packed(ggml_type, N, K, seed = ggml_type, special = False)
    return packed.reshape(N, -1).contiguous().to(device)


def _exact(packed, ggml_type, N, K):
    from unsloth_zoo.gguf_kernels.reference import dequantize_reference
    return dequantize_reference(packed.cpu(), ggml_type, (N, K), torch.float32).double()


def test_block_sizes():
    assert {t: formats.GGML_BLOCK[t] for t in G.TYPES} == G.TYPES


@pytest.mark.parametrize(
    "capability, M, N, K, ggml_type, lora, takes",
    (
        # Q8_0 of NemoChonk and Qwen 3.8 was slower in one launch.
        (120, 1, 9216, 3072, 8, False, False),
        (120, 4, 9216, 3072, 8, False, False),
        (120, 4, 9216, 3072, 8, True, False),
        (120, 16, 10240, 2560, 8, True, False),
        (89, 32, 12288, 3072, 8, True, False),
        (120, 4, 512, 2560, 8, True, True),
        (86, 4, 12288, 3072, 8, True, True),
        # Types that cost work to decode pay at almost every size, not at 32 rows.
        (120, 1, 9216, 3072, 12, True, True),
        (120, 8, 12288, 3072, 13, False, True),
        (120, 32, 9216, 3072, 12, False, False),
        (89, 1, 9216, 3072, 14, False, False),
        (89, 16, 9216, 3072, 14, True, True),
        # Not timed: another card, longer rows.
        (75, 4, 512, 2560, 12, True, False),
        (100, 4, 512, 2560, 12, True, False),
        (120, 4, 4096, 14336, 12, True, False),
    ),
)
def test_only_what_was_faster_takes_one_launch(
    monkeypatch, capability, M, N, K, ggml_type, lora, takes
):
    monkeypatch.setattr(G, "_ENV", "1")
    assert G._pays(M, N, K, ggml_type, lora, capability) is takes
    monkeypatch.setattr(G, "_ENV", "all")
    assert G._pays(M, N, K, ggml_type, lora, capability)


def test_every_card_and_type_has_its_limits():
    assert set(G._LIMITS) == {
        (card, kind, lora) for card in G._ROWS for kind in G.TYPES for lora in (False, True)
    }
    for cells in G._LIMITS.values():
        assert len(cells) == 4 and all(c is None or (len(c) == 4 and c[0] < c[1]) for c in cells)


@pytest.mark.parametrize(
    "capability, N, K, ggml_type, lora, rows",
    (
        (120, 3072, 3072, 8, True, ((2, 16),)),
        (120, 9216, 3072, 8, True, ()),
        (120, 9216, 3072, 12, True, ((1, 16),)),
        (120, 512, 3072, 12, True, ((1, 32),)),
        (89, 8192, 2560, 23, True, ((1, 8), (17, 32))),
        (89, 9216, 3072, 23, True, ((2, 8), (17, 32))),
    ),
)
def test_a_layer_asks_only_for_the_rows_that_pay(
    monkeypatch, capability, N, K, ggml_type, lora, rows
):
    monkeypatch.setattr(G, "_ENV", "1")
    monkeypatch.setattr(G, "_most_rows", lambda index: 32)
    monkeypatch.setattr(G.C, "arch", lambda index: capability)
    assert G.rows_that_pay(N, K, ggml_type, lora, 0) == rows
    assert D._lora_rows(0, ggml_type, N, K, 16) == rows
    monkeypatch.setattr(G, "_most_rows", lambda index: 0)
    assert D._lora_rows(0, ggml_type, N, K, 16) == ()


def test_a_card_that_was_not_timed_keeps_its_route(monkeypatch):
    if not hasattr(G._most_rows, "__wrapped__"):
        pytest.fail("_most_rows is cached")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(G, "is_rocm_torch", lambda t: False)
    for env, arch, rows in (
        ("1", 86, 32),
        ("1", 89, 32),
        ("1", 120, 32),
        ("1", 75, 0),
        ("8", 75, 8),
        ("0", 86, 0),
    ):
        monkeypatch.setattr(G, "_ENV", env)
        monkeypatch.setattr(G.C, "arch", lambda index, arch = arch: arch)
        assert G._most_rows.__wrapped__(0) == rows


@pytest.mark.parametrize(
    "M, N, K, config",
    (
        (4, 4096, 4096, (1, 8, 0, 1, 1)),
        (4, 8192, 2048, (1, 8, 0, 1, 1)),
        (4, 8192, 256, (1, 2, 0, 1, 1)),
        (16, 8192, 2048, (2, 4, 0, 0, 2)),
        (16, 4096, 4096, (2, 8, 0, 1, 2)),
        (16, 512, 2048, (1, 8, 0, 0, 2)),
    ),
)
def test_tiles(M, N, K, config):
    assert G._layout(M, N, K, 1, 86, 82) == (config, 1)


@pytest.mark.parametrize(
    "M, N, K, config",
    (
        (4, 10240, 2560, (1, 8, 0, 1, 1)),
        (1, 2560, 10240, (1, 12, 0, 1, 1)),
        (16, 512, 2560, (1, 12, 0, 0, 2)),
        (4, 256, 512, (1, 4, 0, 0, 1)),
    ),
)
def test_tiles_on_rtx_50(M, N, K, config):
    assert G._layout(M, N, K, 1, 120, 36) == (config, 1)


def test_a_layer_is_launched_with_its_own_card_current(monkeypatch):
    inside, seen = [], []

    class Current:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            inside.append(self.index)

        def __exit__(self, *error):
            inside.pop()

    monkeypatch.setattr(torch.cuda, "device", Current)
    monkeypatch.setattr(G, "takes", lambda rows, index: True)
    monkeypatch.setattr(G, "_fits", lambda *a: True)
    monkeypatch.setattr(G.C, "arch", lambda index: 86)
    monkeypatch.setattr(G.C, "processors", lambda index: 82)
    monkeypatch.setattr(G.NF4, "_rows", lambda X, K: True)
    monkeypatch.setattr(torch, "empty", lambda shape, **k: X)
    X = types.SimpleNamespace(
        device = types.SimpleNamespace(type = "cuda", index = 1),
        dtype = torch.float16,
        shape = (4, 1, 2048),
        dim = lambda: 3,
        data_ptr = lambda: 64,
        stride = lambda i: 2048,
    )
    W = types.SimpleNamespace(data_ptr = lambda: 128)
    monkeypatch.setattr(
        G, "_prepare", lambda index, *a: lambda *b: seen.append((index, list(inside)))
    )
    G.packed_lora_linear(X, W, 8, 512, None, None, 0.0, None, None, {})
    assert seen == [(1, [1])]


def _lora_layer(
    ggml_type,
    N,
    K,
    device,
    rank = 16,
):
    from peft import LoraConfig
    from peft.tuners.lora.layer import Linear
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    base = UnslothGGUFLinear.from_packed(
        _packed(ggml_type, N, K, device), ggml_type, K, N, compute_dtype = DTYPE
    )
    layer = Linear(
        base, "default", config = LoraConfig(r = rank, lora_alpha = 2 * rank), r = rank, lora_alpha = 2 * rank
    )
    torch.manual_seed(1)
    torch.nn.init.normal_(layer.lora_A["default"].weight, std = K**-0.5)
    torch.nn.init.normal_(layer.lora_B["default"].weight, std = 1e-2)
    return layer.to(device).eval()


def test_the_operator_without_a_card_is_peft_s_layer(monkeypatch):
    layer = _lora_layer(8, 96, 256, "cpu")
    x = torch.randn(3, 1, 256, dtype = torch.float32)
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        out = D._lora_op(x, layer.base_layer.weight_packed, 8, 96, A, B, 2.0, None)
    want = (
        x[:, 0].double()
        @ (_exact(layer.base_layer.weight_packed, 8, 96, 256) + 2 * (B.double() @ A.double())).t()
    )
    torch.testing.assert_close(out[:, 0].double(), want, rtol = 1e-4, atol = 1e-4)


def test_zoo_asks_the_kernel_for_a_few_rows_only(monkeypatch):
    from unsloth_zoo.gguf_kernels import ops

    if not hasattr(ops, "ONE_LAUNCH"):
        pytest.skip("an unsloth_zoo before unsloth-zoo#4451 has no hook")
    monkeypatch.setattr(ops, "ONE_LAUNCH", [(lambda index, t, N, K: 4, lambda *a: None)])
    assert ops._one_launch_rows(0, 8, 96, 256) == 4


@card
@pytest.mark.parametrize("ggml_type", sorted(G.TYPES))
@pytest.mark.parametrize("rows, rank", ((1, 16), (4, 0), (4, 16), (9, 40), (32, 8)))
@pytest.mark.parametrize("N, K", ((512, 2048), (1000, 4096), (8192, 256)))
def test_products_are_rounded_once(ggml_type, rows, rank, N, K):
    packed = _packed(ggml_type, N, K, "cuda")
    torch.manual_seed(rows)
    x = torch.randn(rows, K, device = "cuda", dtype = DTYPE)
    A = (torch.randn(rank, K, device = "cuda") / K**0.5).to(DTYPE) if rank else None
    B = (torch.randn(N, rank, device = "cuda") * 1e-2).to(DTYPE) if rank else None
    out = G.gguf_lora_rows(x, packed, ggml_type, N, A, B, 0.75)
    want = x.double().cpu() @ _exact(packed, ggml_type, N, K).t()
    if rank:
        want += 0.75 * (x.double() @ A.double().t() @ B.double().t()).cpu()
    once = (want.to(DTYPE).double() - want).norm()
    assert (out.double().cpu() - want).norm() <= 1.1 * once + 1e-5 * want.norm()


@card
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("ggml_type", (8, 12))
def test_peft_layers_take_it_plain_and_compiled(monkeypatch, compiled, ggml_type):
    monkeypatch.setattr(G, "_ENV", "32")
    G._most_rows.cache_clear()
    layer = _lora_layer(ggml_type, 512, 2048, "cuda")
    D.keep_lora_casts(torch.nn.ModuleList([layer]))
    run = torch.compile(layer) if compiled else layer
    before = dict(D.GGUF_GENERIC_DECODE_STATS)
    x = torch.randn(4, 1, 2048, device = "cuda", dtype = DTYPE)
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    exact = _exact(layer.base_layer.weight_packed, ggml_type, 512, 2048)
    for step in range(2):
        with torch.no_grad(), _recorded_step():
            out = run(x)
            want = x[:, 0].double().cpu() @ (exact + 2 * (B.double() @ A.double()).cpu()).t()
            assert (out[:, 0].double().cpu() - want).norm() < 5e-3 * want.norm()
            B.mul_(1.5)  # a training step between two generates: no old adapter is used
    assert D.GGUF_GENERIC_DECODE_STATS["lora"] - before["lora"] == 2
    G._most_rows.cache_clear()


@card
@pytest.mark.skipif(not has_real_cuda() or torch.cuda.device_count() < 2, reason = "needs two cards")
def test_a_layer_on_another_card_than_the_current_one(monkeypatch):
    monkeypatch.setattr(G, "_ENV", "32")
    G._most_rows.cache_clear()
    assert torch.cuda.current_device() == 0
    layer = _lora_layer(12, 512, 2048, "cuda:1")
    D.keep_lora_casts(torch.nn.ModuleList([layer]))
    before, x = G.STATS["calls"], torch.randn(4, 1, 2048, device = "cuda:1", dtype = DTYPE)
    with torch.no_grad(), _recorded_step():
        out, base = layer(x), layer.base_layer(x)
    exact = _exact(layer.base_layer.weight_packed, 12, 512, 2048)
    A, B = (part["default"].weight.double().cpu() for part in (layer.lora_A, layer.lora_B))
    for got, weight in ((out, exact + 2 * B @ A), (base, exact)):
        want = x[:, 0].double().cpu() @ weight.t()
        assert (
            got.device.index == 1 and (got[:, 0].double().cpu() - want).norm() < 5e-3 * want.norm()
        )
    assert G.STATS["calls"] - before == 2 and torch.cuda.current_device() == 0
    G._most_rows.cache_clear()


_RANK = """
import sys, torch
import unsloth
from unsloth.kernels import gguf_lora_rows_cuda as G
from unsloth_zoo.gguf_kernels.reference import dequantize_reference
from unsloth_zoo.gguf_kernels.testing import random_packed
rank = int(sys.argv[1]); torch.cuda.set_device(rank % torch.cuda.device_count()); torch.manual_seed(rank)
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
packed = random_packed(12, 512, 2048, seed = rank, special = False).reshape(512, -1).contiguous()
x = torch.randn(4, 2048, dtype = dtype)
want = x.double() @ dequantize_reference(packed, 12, (512, 2048), torch.float32).double().t()
for _ in range(20):
    got = G.gguf_lora_rows(x.cuda(), packed.cuda(), 12, 512).double().cpu()
    assert (got - want).norm() < 5e-3 * want.norm()
print("RANK", rank, "ok")
"""


@card
def test_processes_that_build_the_kernel_at_the_same_time(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(
        os.environ, UNSLOTH_CUDA_CACHE_DIR = str(tmp_path), PYTHONPATH = os.pathsep.join(sys.path)
    )
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", _RANK, str(r)], env = env, stdout = subprocess.PIPE, text = True
        )
        for r in range(4)
    ]
    assert ["ok" in p.communicate(timeout = 600)[0] for p in ranks] == [True] * 4


def _reordered(ggml_type, N, K, device, dtype):
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    order = torch.randperm(K, generator = torch.Generator().manual_seed(2))
    layer = UnslothGGUFLinear.from_packed(
        _packed(ggml_type, N, K, device),
        ggml_type,
        K,
        N,
        input_permutation = order.to(device),
        compute_dtype = dtype,
    )
    return layer.eval(), _exact(layer.weight_packed, ggml_type, N, K)[:, torch.argsort(order)]


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("ggml_type", (8, 14, 23))
def test_reordered_inputs_are_read_from_the_packed_weight(monkeypatch, ggml_type, compiled):
    """Generation reorders the inputs and unpacks nothing; the error stays the unpacked product's."""
    from unsloth.models import gguf_packed as P

    device, dtype = ("cuda", DTYPE) if CARD else ("cpu", torch.bfloat16)
    N, K = 256, 512
    layer, W = _reordered(ggml_type, N, K, device, dtype)
    x = torch.randn(4, 1, K, generator = torch.Generator().manual_seed(3)).to(device, dtype)
    want = x.double().cpu() @ W.T
    error = lambda y: ((y.double().cpu() - want).norm() / want.norm()).item()  # noqa: E731
    with torch.no_grad(), _recorded_step():
        today = P._cached_matmul(
            x, layer.weight_packed, ggml_type, (N, K), layer.input_inverse, None, False
        )
        run = torch.compile(layer, backend = "aot_eager") if compiled else layer
        if not compiled:
            monkeypatch.setattr(P, "_effective_weight", None)
        y = run(x)
    assert y.shape == (4, 1, N) and error(y) <= 1.5 * error(today) + 1e-4


@pytest.mark.parametrize("ggml_type", (8, 12, 23))
def test_a_lora_on_reordered_inputs_takes_one_launch(monkeypatch, ggml_type):
    monkeypatch.setattr(G, "_ENV", "1")
    device, dtype = ("cuda", DTYPE) if CARD else ("cpu", torch.float32)
    N, K = 512, 1024
    layer, W = _reordered(ggml_type, N, K, device, dtype)
    A = torch.randn(16, K, device = device) / K**0.5
    B = torch.randn(N, 16, device = device) * 1e-2
    x = torch.randn(4, 1, K, device = device, dtype = dtype)
    run = lambda: D._lora_op(  # noqa: E731
        x, layer.weight_packed, ggml_type, N, A, B, 2.0, None, layer.input_permutation
    )
    before = D.GGUF_GENERIC_DECODE_STATS["lora"]
    with torch.no_grad(), _recorded_step():
        for _ in range(2):  # the second round with a trained adapter
            want = (
                x[:, 0].double().cpu()
                @ (W + 2 * (B.to(dtype).double() @ A.to(dtype).double()).cpu()).T
            )
            assert (run()[:, 0].double().cpu() - want).norm() / want.norm() < 5e-3
            A.mul_(-3)
    assert D.GGUF_GENERIC_DECODE_STATS["lora"] - before == (2 if CARD else 0)


def test_a_layer_moved_to_another_device_gets_a_new_buffer():
    kept, order = {}, torch.randperm(8)
    for device in ("cpu", "meta", "cpu"):
        A = torch.ones(4, 8, device = device)
        assert D._reordered(A, order.to(device), kept).device == A.device
    assert len(kept) == 1


def test_only_recorded_steps_take_the_one_launch_route(monkeypatch):
    monkeypatch.setattr(G, "_most_rows", lambda index: 32)
    monkeypatch.setattr(G.C, "arch", lambda index: 120)
    asked = lambda: D._base_rows(0, 12, 512, 2048)  # noqa: E731
    assert asked() == 0
    with _recorded_step():
        assert asked() == 32
    assert asked() == 0
    layer = _lora_layer(12, 512, 2048, "cpu")
    layer.__dict__[D._ROWS] = {"default": ((1, 32),)}
    x = types.SimpleNamespace(dim = lambda: 3, shape = (4, 1, 2048), is_cuda = True, dtype = DTYPE)
    x.device = torch.device("cpu")
    took = []
    monkeypatch.setattr(D, "_lora_op", lambda *a: took.append(1))
    with torch.no_grad():
        for hooked in (False, True, False):
            with _recorded_step() if hooked else contextlib.nullcontext():
                D._with_lora(layer, x)
            assert len(took) == int(hooked or bool(took))
    assert took == [1]


def _python_calls(run):
    import sys

    calls = []

    def note(frame, event, arg):
        if event == "call":
            calls.append((frame.f_code.co_filename, frame.f_code.co_qualname))

    sys.setprofile(note)
    try:
        out = run()
    finally:
        sys.setprofile(None)
    return calls, out


@pytest.mark.parametrize("fails", (False, True))
def test_every_other_step_calls_what_it_always_called(fails):
    """The hooks exist only during a recorded step, also after one that raised."""
    from peft.tuners.lora.layer import Linear

    from unsloth.models import gguf_packed as P

    ops = pytest.importorskip("unsloth_zoo.gguf_kernels.ops")
    layer = _lora_layer(8, 96, 256, "cpu")
    x = torch.randn(3, 1, 256, dtype = torch.float32)
    forward = Linear.forward
    with torch.no_grad():
        layer(x)
        calls, out = _python_calls(lambda: layer(x))
        with contextlib.suppress(ZeroDivisionError):
            with _recorded_step(), D._hooked_step():  # two generate() calls at once
                assert Linear.forward is not forward and P.IN_RECORDED_STEP[0]
                if fails:
                    raise ZeroDivisionError
        again, same = _python_calls(lambda: layer(x))
    assert Linear.forward is forward and not P.IN_RECORDED_STEP[0]
    assert getattr(ops, "ONE_LAUNCH", [None])[0] is None
    assert again == calls and torch.equal(out, same)
    assert not any("gguf_generic_decode" in path for path, _ in calls)


@pytest.mark.parametrize("lora", (False, True))
def test_a_compiled_layer_has_a_version_of_its_own_for_recorded_steps(lora):
    """Dynamo misses that a class got another forward."""
    layer = _lora_layer(8, 96, 256, "cpu")
    if not lora:
        layer = layer.base_layer
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph

    run = torch.compile(layer, backend = backend)
    x = torch.randn(3, 1, 256, dtype = torch.float32)
    with torch.no_grad():
        for hooked, count in ((False, 1), (True, 2), (False, 2), (True, 2)):
            with _recorded_step() if hooked else contextlib.nullcontext():
                run(x)
            assert len(graphs) == count


@pytest.mark.parametrize("gap", (False, True))
@pytest.mark.parametrize("dynamic", (None, True))
def test_a_block_stays_whole_and_plain_steps_keep_their_code(monkeypatch, dynamic, gap):
    """A block split at the hook lost its check for a recorded step, so plain steps ran the pieces. Row counts
    between two paying ranges keep PEFT's forward."""
    monkeypatch.setattr(G, "_ENV", "1")
    monkeypatch.setattr(G, "_most_rows", lambda index: 32)
    monkeypatch.setattr(G.C, "arch", lambda index: 89)
    ranges = D._lora_rows(0, 23, 8192, 2560 if gap else 1280, 16)
    assert ranges == (((1, 8), (17, 32)) if gap else ((1, 32),))
    source = inspect.getsource(D._with_lora)
    assert source.count("or not x.is_cuda") == 1  # the one check a CPU answers differently
    monkeypatch.setattr(D, "_with_lora", D._with_lora)
    exec(compile(source.replace("or not x.is_cuda", ""), D.__file__, "exec"), D.__dict__)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = _lora_layer(12, 256, 512, "cpu")
            self.down = _lora_layer(12, 512, 256, "cpu")
            self.out = _lora_layer(12, 256, 512, "cpu").base_layer

        def forward(self, x):
            small = lambda y: (y.float() / y.float().abs().amax()).to(x.dtype)  # noqa: E731
            y = small(torch.nn.functional.gelu(small(self.up(small(x))).float()))
            return self.out(small(self.down(y)))

    block, graphs = Block().eval(), []
    for layer in (block.up, block.down):
        layer.__dict__[D._ROWS] = {"default": ranges}

    def backend(graph, inputs):
        graphs.append(sum("gguf_lora_step" in str(node.target) for node in graph.graph.nodes))
        return graph

    run = torch.compile(block, backend = backend, dynamic = dynamic)
    with torch.no_grad():
        for rows in (4, 3, 12, 20):
            count = 0 if gap and rows == 12 else 2
            x = torch.randn(rows, 1, 512, dtype = DTYPE)
            plain, before = run(x), len(graphs)
            with _recorded_step():
                run(x)
            assert graphs[before:] in ([count], [])  # one graph, both layers in it
            assert graphs[before:] == [0] or count
            for layer in (block.up, block.down):
                D._own_launches(layer.base_layer)
            taken, again = len(graphs), run(x)
            assert len(graphs) == taken
            assert plain.isfinite().all() and torch.equal(again, plain)
    assert 2 in graphs


@pytest.mark.parametrize("compiled", (False, True))
def test_every_reordered_layer_of_a_chain_takes_one_launch_and_the_trained_lora(
    monkeypatch, compiled
):
    source = inspect.getsource(D._with_lora)
    assert source.count("or not x.is_cuda") == 1
    monkeypatch.setattr(D, "_with_lora", D._with_lora)
    exec(compile(source.replace("or not x.is_cuda", ""), D.__file__, "exec"), D.__dict__)
    order = torch.randperm(256, generator = torch.Generator().manual_seed(2))
    chain = torch.nn.Sequential(*(_lora_layer(12, 256, 256, "cpu") for _ in range(4))).eval()
    for layer in chain:
        layer.base_layer._set_input_permutation(order)
        layer.base_layer.compute_dtype = torch.bfloat16
        layer.__dict__[D._ROWS] = {"default": ((1, 32),)}
        D._own_launches(layer.base_layer)
    taken = []

    def backend(graph, inputs):
        nodes = sum("gguf_lora_step" in str(node.target) for node in graph.graph.nodes)
        return lambda *args: taken.append(nodes) or graph(*args)

    if not compiled:
        real = D._lora_op
        monkeypatch.setattr(D, "_lora_op", lambda *args: taken.append(1) or real(*args))
    run = torch.compile(chain, backend = backend) if compiled else chain
    x = torch.randn(4, 1, 256, dtype = torch.bfloat16) * 1e-3
    with torch.no_grad():
        for _ in range(2):
            want = x.double()
            for layer in chain:
                A, B = (
                    part["default"].weight.bfloat16().double()
                    for part in (layer.lora_A, layer.lora_B)
                )
                W = layer.base_layer.dequantize_weight(torch.float32).double()
                want = want @ (W + layer.scaling["default"] * (B @ A)).T
            taken.clear()
            with _recorded_step():
                y = run(x)
            assert taken == ([4] if compiled else [1] * 4)
            assert (y.double() - want).norm() < 0.03 * want.norm()
            for layer in chain:
                layer.lora_A["default"].weight.mul_(-3)


def test_a_model_without_packed_layers_gets_no_hook(monkeypatch):
    monkeypatch.setattr(D, "_available", lambda: True)
    plain, packed = torch.nn.ModuleList([torch.nn.Linear(4, 4)]), _lora_layer(8, 96, 256, "cpu")
    for model, hooked in ((plain, False), (packed, True)):
        D.prepare(model)
        with D.recorded_step(model):
            assert D._HOOKED[0] is hooked
    assert not D._HOOKED[0]


def test_generate_opens_the_scope_around_its_one_token_steps(monkeypatch):
    """Without the scope every layer silently takes a slower route."""
    from unsloth.models import vision

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace()
            self.layers = torch.nn.ModuleList(_lora_layer(8, 256, 256, "cpu") for _ in range(3))

        def forward(self, input_ids = None):
            hooked = D._HOOKED[0] and D.in_recorded_step()
            return [
                hooked and type(layer).forward.__wrapped__ is D._TODAY[0] for layer in self.layers
            ]

    monkeypatch.setattr(D, "_available", lambda: True)
    monkeypatch.setattr(vision._generic_decode_graphs, "decode_step", lambda *a: None)
    model, ids = Model().eval(), torch.zeros(2, 5, dtype = torch.long)
    with torch.no_grad(), vision._GraphDecodeSteps(model):
        for length, taken in ((5, False), (1, True), (5, False), (1, True)):
            assert model(input_ids = ids[:, :length]) == [taken] * 3
    assert model(input_ids = ids[:, :1]) == [False] * 3


def test_a_deleted_model_frees_its_launches(monkeypatch):
    """A LoRA launch holds card memory. Every layer of a chain takes the kernel, with its own launches."""
    taken = []

    def kernel(rows, packed, ggml_type, N, A, B, scale, bias, out, kept):
        kept.setdefault("scratch", torch.zeros(1))
        taken.append(kept)
        return torch.nn.functional.linear(rows, torch.zeros(N, rows.shape[-1], dtype = rows.dtype))

    source = inspect.getsource(D._lora_op._init_fn).split("\n", 1)[1]
    assert source.count("if x.is_cuda:") == 1
    scope = {**D.__dict__, "G": types.SimpleNamespace(packed_lora_linear = kernel)}
    exec(source.replace("if x.is_cuda:", "if True:"), scope)
    layers = torch.nn.ModuleList(_lora_layer(12, 256, 256, "cpu") for _ in range(4))
    for layer in layers:
        D._own_launches(layer.base_layer)
    before, x = len(D._KEPT), torch.randn(2, 1, 256)
    for _ in range(2):
        for layer in layers:
            A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            packed = layer.base_layer.weight_packed
            scope["_lora_op"](x, packed, 12, 256, A, B, 2.0, None)
    assert [id(kept) for kept in taken] == 2 * [
        id(layer.base_layer.__dict__["_unsloth_lora_rows"]) for layer in layers
    ]
    assert len(set(map(id, taken))) == 4 and len(D._KEPT) == before
    scratch = [weakref.ref(kept["scratch"]) for kept in taken]
    del layers, layer, A, B, packed, taken[:]
    gc.collect()
    assert all(ref() is None for ref in scratch)


@pytest.mark.skipif(torch.version.cuda is None, reason = "needs a torch built for NVIDIA")
def test_fast_language_models_call_the_kernel():
    from unsloth.kernels import utils as U
    assert U._gguf_lora_linear is G.gguf_lora_linear and U._fp8_lora_linear is None


def test_training_keeps_one_route_for_reordered_inputs():
    """A checkpoint's first forward has no gradients but must match its recompute."""
    device, dtype = ("cuda", DTYPE) if CARD else ("cpu", torch.bfloat16)
    layer, _ = _reordered(8, 256, 512, device, dtype)
    layer.train()
    x = torch.randn(4, 7, 512, generator = torch.Generator().manual_seed(3)).to(device, dtype)
    with torch.no_grad():
        first = layer(x)
    assert torch.equal(first, layer(x.requires_grad_()))
