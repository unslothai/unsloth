# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")

pytest.importorskip("accelerate")
from diffusers import LTX2VideoTransformer3DModel  # noqa: E402

from core.inference import diffusion_gguf_compile as gc  # noqa: E402
from core.inference import diffusion_gguf_exact as ex  # noqa: E402

T = gguf.GGMLQuantizationType
pytestmark = pytest.mark.skipif(
    not gc._torch_supports_fused_q8_0(torch.__version__),
    reason = "the GGUF forward patch needs torch >= 2.7",
)


@pytest.fixture
def w8(monkeypatch):
    from core.inference import diffusion_gguf_w8a8 as mod

    monkeypatch.delenv(mod.GGUF_W8A8_ENV, raising = False)
    # eager dequant: the compiled one is covered by test_diffusion_gguf_compile
    monkeypatch.setattr(gc, "_guard", lambda compiled, eager, logger: eager)
    gc.uninstall_all()
    ex.install_exact_dequant()
    assert gc.install_compiled_dequant() is True
    monkeypatch.setattr(mod, "_card_ready", lambda *_a: True)
    mod._STATE.update(calls = 0, shared = 0, gelu = 0)
    mod._SLOT.codes = None
    yield mod
    gc.uninstall_all()
    ex.uninstall_exact_dequant()


def _packed(
    out,
    k,
    bias = True,
    seed = 0,
):
    """A Q8_0 GGUFLinear and the bf16 weight it unpacks to."""
    rng = np.random.default_rng(seed)
    raw = gguf.quants.quantize((rng.standard_normal((out, k)) * 0.05).astype(np.float32), T.Q8_0)
    lin = gguf_utils.GGUFLinear(k, out, bias = bias, compute_dtype = torch.bfloat16)
    lin.weight = gguf_utils.GGUFParameter(torch.from_numpy(raw.copy()), quant_type = T.Q8_0)
    if bias:
        lin.bias = torch.nn.Parameter(torch.randn(out), requires_grad = False)
    dense = torch.from_numpy(gguf.quants.dequantize(raw, T.Q8_0)).to(torch.bfloat16)
    return lin, dense


def _x(
    rows,
    k,
    batch = 1,
):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(batch, rows, k, generator = g) * 3).to(torch.bfloat16)


@pytest.mark.parametrize("bias", [True, False])
def test_the_forward_equals_the_int8_linear_of_the_unpacked_weight(w8, bias):
    from core.inference.diffusion_native_w8a8_cuda import reference, reference_gemm

    lin, dense = _packed(1024, 512, bias)
    x = _x(1100, 512, batch = 2)
    with torch.no_grad():
        stock = lin(x)
        assert w8.call_count() == 0
        setattr(lin, w8._MARK, w8.MIN_ROWS)
        out = lin(x)
    assert w8.call_count() == 1
    wq, ws = reference(dense, 256)
    xq, xs = reference(x.reshape(-1, 512), 256)
    b = lin.bias.to(torch.bfloat16) if bias else None
    assert torch.equal(out.reshape(-1, 1024), reference_gemm(xq, wq, xs, ws, b))
    assert float((out.float() - stock.float()).norm() / stock.float().norm()) < 0.02
    assert isinstance(lin.weight, gguf_utils.GGUFParameter)


def test_calls_the_kernels_cannot_take_keep_the_bf16_multiply(w8, monkeypatch):
    lin, dense = _packed(1024, 512)
    setattr(lin, w8._MARK, w8.MIN_ROWS)
    short = _x(w8.MIN_ROWS - 1, 512)
    with torch.no_grad():
        want = torch.nn.functional.linear(short, dense, lin.bias.to(torch.bfloat16))
        assert torch.equal(lin(short), want)
        with torch.autocast("cpu", dtype = torch.bfloat16):
            lin(_x(1100, 512))
    lin(_x(1100, 512).requires_grad_())
    monkeypatch.setattr(w8, "_card_ready", lambda *_a: False)
    with torch.no_grad():
        lin(_x(1100, 512))
    assert w8.call_count() == 0


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = torch.nn.ModuleDict({"to_q": _packed(512, 512)[0]})
        self.audio_attn1 = torch.nn.ModuleDict({"to_q": _packed(512, 512)[0]})
        self.audio_to_video_attn = torch.nn.ModuleDict({"to_q": _packed(512, 512)[0]})
        self.ff = torch.nn.ModuleList([_packed(1024, 512)[0], torch.nn.Linear(512, 512)])
        self.gate = _packed(32, 512)[0]


def _dit():
    dit = torch.nn.Module()
    dit.transformer_blocks = torch.nn.ModuleList([_Block()])
    dit.adaln_single = _packed(1024, 512)[0]
    return dit


def test_the_real_ltx25_denoiser_marks_the_480_linears_of_the_hosted_int8_file(w8):
    with torch.device("meta"):
        dit = LTX2VideoTransformer3DModel(
            num_layers = 48, use_prompt_embeddings = False, ff_bias = False, gated_attn = True
        )
        linears = [n for n, m in dit.named_modules() if type(m) is torch.nn.Linear]
        packed = gguf_utils.GGUFParameter(torch.empty(1), quant_type = T.Q4_K)
        gguf_utils._replace_with_gguf_linear(
            dit, torch.bfloat16, {f"{n}.weight": packed for n in linears}
        )
    for module in dit.modules():
        if isinstance(module, gguf_utils.GGUFLinear):
            module.weight = gguf_utils.GGUFParameter(torch.empty(1), quant_type = T.Q4_K)
    assert w8.mark(dit, "ltx-2.5") == 480 and w8.whole(dit)
    names = {n.split(".", 2)[2] for n, m in dit.named_modules() if getattr(m, w8._MARK, False)}
    qkvo = ("to_q", "to_k", "to_v", "to_out.0")
    assert names == {f"attn{i}.{p}" for i in (1, 2) for p in qkvo} | {"ff.net.0.proj", "ff.net.2"}


def _attention(processor = "LTX2AudioVideoAttnProcessor"):
    attn = torch.nn.Module()
    for i, name in enumerate(("to_q", "to_k", "to_v")):
        attn.add_module(name, _packed(512, 512, seed = i)[0])
    attn.processor = type(processor, (), {})()
    return attn


@pytest.mark.parametrize(
    "processor, order",
    [
        ("LTX2AudioVideoAttnProcessor", ("to_q", "to_k", "to_v")),
        ("FusedQKRopeLTX2PerturbedAttnProcessor", ("to_v", "to_q", "to_k")),
    ],
)
def test_q_k_v_round_one_input_once_and_let_it_go(w8, processor, order):
    attn = _attention(processor)
    for name in order:
        setattr(getattr(attn, name), w8._MARK, w8.MIN_ROWS)
    x, other = _x(1100, 512), _x(1100, 512) * 2
    with torch.no_grad():
        alone = [getattr(attn, n)(x) for n in order]
        assert w8._STATE["shared"] == 0
        w8._mark_shared(attn)
        together = [getattr(attn, n)(x) for n in order]
        assert w8._STATE["shared"] == 2
        assert w8._SLOT.codes is None
        # cross-attention: another tensor is never answered with the held codes
        getattr(attn, order[0])(x)
        crossed = getattr(attn, order[1])(other)
        getattr(attn, order[2])(other)
    assert all(torch.equal(a, b) for a, b in zip(alone, together))
    assert not torch.equal(crossed, together[1])
    assert w8._STATE["shared"] == 3 and w8._SLOT.codes is None
    with torch.no_grad():
        getattr(attn, order[0])(x)
    kept = w8._SLOT.codes[1]
    assert len(kept) == 1
    del x
    assert kept == []


def test_the_gelu_moves_into_the_multiply_only_when_the_card_does_it(w8, monkeypatch):
    from core.inference import diffusion_native_w8a8_cuda as cuda_rotq
    from diffusers.models.activations import GELU

    def layer(approximate = "tanh"):
        act = GELU(8, 8, approximate = approximate)
        act.proj = _packed(1024, 512)[0]
        setattr(act.proj, w8._MARK, w8.MIN_ROWS)
        return act

    act, x = layer(), _x(1100, 512)
    with torch.no_grad():
        want, plain = act(x), act.proj(x)
        w8._fold_gelu(act)
        assert isinstance(act, GELU) and type(act) is not GELU
        assert torch.equal(act(x), want) and w8._STATE["gelu"] == 0
        monkeypatch.setitem(cuda_rotq._STATE["act"], None, True)
        folded = act(x)
        assert w8._STATE["gelu"] == 1
        assert torch.equal(folded, cuda_rotq.gelu_reference(act.proj(x)))
        assert float((folded.float() - want.float()).norm() / want.float().norm()) < 2e-3
        assert torch.equal(act.proj(x), plain)
        inner = act.proj
        act.proj = torch.nn.Module()
        act.proj.forward = lambda t: inner(t) + 1
        assert torch.equal(act(x), act.gelu(inner(x) + 1)) and w8._STATE["gelu"] == 1
    exact = layer("none")
    w8._fold_gelu(exact)
    assert type(exact) is GELU


@pytest.mark.parametrize(
    "family, ff_bias", [("ltx-2.5", False), ("ltx-2", True)]
)  # LTX-2.3 has the bias
def test_a_small_real_ltx_denoiser_renders_the_same_latents_in_int8(
    w8, monkeypatch, family, ff_bias
):
    from core.inference.video_ltx25_qk_rope import install_ltx2_fused_qk_rope

    torch.manual_seed(0)
    dit = LTX2VideoTransformer3DModel(
        in_channels = 16,
        out_channels = 16,
        num_attention_heads = 8,
        attention_head_dim = 64,
        cross_attention_dim = 512,
        audio_in_channels = 16,
        audio_out_channels = 16,
        audio_num_attention_heads = 2,
        audio_attention_head_dim = 32,
        audio_cross_attention_dim = 64,
        num_layers = 2,
        caption_channels = 512,
        use_prompt_embeddings = False,
        ff_bias = ff_bias,
        gated_attn = True,
        perturbed_attn = True,
    ).eval()
    dit = dit.to(torch.bfloat16)
    for block in dit.transformer_blocks:
        for name, lin in list(block.named_modules()):
            if type(lin) is not torch.nn.Linear or lin.in_features % 32:
                continue
            raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), T.Q8_0)
            packed = gguf_utils.GGUFLinear(
                lin.in_features,
                lin.out_features,
                bias = lin.bias is not None,
                compute_dtype = torch.bfloat16,
            )
            packed.weight = gguf_utils.GGUFParameter(
                torch.from_numpy(raw.copy()), quant_type = T.Q8_0
            )
            packed.bias = lin.bias
            parent, _, leaf = name.rpartition(".")
            setattr(block.get_submodule(parent), leaf, packed)
    install_ltx2_fused_qk_rope(types.SimpleNamespace(transformer = dit))
    g = torch.Generator().manual_seed(3)
    bf = dict(generator = g, dtype = torch.bfloat16)
    rows = w8.MIN_ROWS
    call = dict(
        hidden_states = torch.randn(1, 4 * 9 * 9, 16, **bf),
        audio_hidden_states = torch.randn(1, 10, 16, **bf),
        encoder_hidden_states = torch.randn(1, rows, 512, **bf),
        audio_encoder_hidden_states = torch.randn(1, rows, 64, **bf),
        timestep = torch.full((1, 4 * 9 * 9), 500.0),
        audio_timestep = torch.full((1, 10), 500.0),
        sigma = torch.tensor([500.0]),
        audio_sigma = torch.tensor([500.0]),
        num_frames = 4,
        height = 9,
        width = 9,
        fps = 24.0,
        audio_num_frames = 10,
        return_dict = False,
    )
    with torch.no_grad():
        want = dit(**call)[0]
        assert w8.call_count() == 0
        assert family in w8.FAMILIES and w8.mark(dit, family) == 20
        out = dit(**call)[0]
    assert w8.call_count() == 20 and w8._STATE["shared"] == 4 and w8._SLOT.codes is None
    assert float((out.float() - want.float()).norm() / want.float().norm()) < 0.05

    # a render stopped mid-step must not keep the denoiser alive
    import gc as collector
    import weakref

    def stop(*_a):
        raise RuntimeError("stopped")

    dit.transformer_blocks[1].ff.register_forward_pre_hook(stop)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "stopped"):
        dit(**call)
    gone = weakref.ref(dit.transformer_blocks[0])
    del dit, block, lin, packed, parent
    collector.collect()
    assert gone() is None


def test_a_kernel_that_fails_in_a_render_hands_over_to_the_older_ones(w8, monkeypatch):
    from core.inference import diffusion_gguf_rotq_triton as rotq

    lin, _ = _packed(1024, 512)
    setattr(lin, w8._MARK, w8.MIN_ROWS)
    x = _x(300, 512)
    with torch.no_grad():
        want = lin(x)
        monkeypatch.setattr(rotq, "_READY", {None: frozenset({("Q8_0", 512), ("bf16", 512)})})
        monkeypatch.setattr(
            rotq, "_launch", lambda *_a: (_ for _ in ()).throw(RuntimeError("driver"))
        )
        assert torch.equal(lin(x), want)
        assert rotq._READY[None] == frozenset()

        def full(*_a):
            raise torch.cuda.OutOfMemoryError("full")

        monkeypatch.setattr(rotq, "_READY", {None: frozenset({("Q8_0", 512)})})
        monkeypatch.setattr(rotq, "_launch", full)
        with pytest.raises(torch.cuda.OutOfMemoryError):  # the render's own retry decides
            lin(x)
        assert rotq._READY[None]


_INTERPRETED = """
import types
import torch, triton.language as tl
from triton.language.extra import libdevice
libdevice.rint = lambda x: tl.floor(x + 0.5)
from core.inference import diffusion_gguf_rotq_triton as rq
torch.cuda.device = lambda *_a: __import__("contextlib").nullcontext()
for name in ("bf16", *rq._FORMATS):
    for k in (512, 3840, 8192, 12032):
        assert rq._matches(name, k, torch.device("cpu")), (name, k)
print("ALL MATCH")
"""


def test_the_kernel_equals_the_rotation_of_the_unpacked_weight_in_every_format():
    import os
    import pathlib
    import subprocess
    import sys

    pytest.importorskip("triton")
    backend = pathlib.Path(gc.__file__).resolve().parents[2]
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "PYTHONPATH": os.pathsep.join([str(backend), *sys.path]),
        "CUDA_VISIBLE_DEVICES": "",
    }
    run = subprocess.run(
        [sys.executable, "-c", _INTERPRETED], env = env, capture_output = True, text = True, timeout = 600
    )
    assert "ALL MATCH" in run.stdout, run.stderr[-3000:]


def test_other_families_take_their_own_table_types_and_rows(w8, monkeypatch):
    from core.inference import diffusion_transformer_quant as tq

    monkeypatch.setitem(tq._INT8_FAMILY_CONVROT, "some-image", (256, ("to_q", "to_out")))
    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList([torch.nn.Module()])
    for name in ("to_q", "to_out", "proj"):
        dit.blocks[0].add_module(name, _packed(512, 512)[0])
    assert w8.mark(dit, "some-image", types = ("Q4_K",)) == 0
    assert w8.mark(dit, "some-image", types = ("Q8_0",), min_rows = 40) == 2
    assert not getattr(dit.blocks[0].proj, w8._MARK, 0)
    with torch.no_grad():
        dit.blocks[0].to_out(_x(39, 512))
        assert w8.call_count() == 0
        dit.blocks[0].to_out(_x(40, 512))
    assert w8.call_count() == 1


def _install(
    w8,
    monkeypatch,
    *,
    cap = (8, 6),
    requested = None,
    ready = True,
    dit = None,
    **target,
):
    from core.inference import diffusion_native_w8a8_cuda as cuda_rotq

    from core.inference import diffusion_gguf_rotq_triton as rotq

    asked = []
    monkeypatch.setattr(rotq, "start_builds", lambda linears, index: None)
    monkeypatch.setattr(rotq, "prepare", lambda linears, index, builds = None: ("Q8_0",))
    monkeypatch.setattr(cuda_rotq, "eager_route_ready", lambda index: asked.append(index) or ready)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    fields = dict(device = "cuda", backend = "cuda", dtype = torch.bfloat16, torch_device = "cuda:1")
    dit = dit if dit is not None else _dit()
    n = w8.install(
        dit,
        types.SimpleNamespace(name = "ltx-2.5"),
        types.SimpleNamespace(**{**fields, **target}),
        requested = requested,
    )
    return n, [name for name, m in dit.named_modules() if getattr(m, w8._MARK, False)], asked


def test_install_marks_the_linears_of_the_int8_build_only(w8, monkeypatch):
    count, names, asked = _install(w8, monkeypatch)
    assert names == ["transformer_blocks.0.attn1.to_q", "transformer_blocks.0.ff.0"]
    assert count == 2 and asked == [1]


@pytest.mark.parametrize(
    "case",
    [
        dict(requested = "off"),
        dict(requested = "none"),
        dict(backend = "rocm"),  # no chip name: test_diffusion_gguf_w8a8_radeon has the measured ones
        dict(device = "mps"),
        dict(dtype = torch.float16),
        dict(cap = (10, 0)),  # B200: INT8 measured slower than bf16
        dict(ready = False),
        dict(cap = (12, 0), ready = False),  # RTX 50 whose kernel checks fail
    ],
)
def test_other_loads_keep_the_bf16_multiply(w8, monkeypatch, case):
    assert _install(w8, monkeypatch, **case)[:2] == (0, [])


@pytest.mark.parametrize("cap", [(8, 9), (12, 0)])  # RTX 40, RTX 50
def test_measured_cards_take_the_int8_multiply(w8, monkeypatch, cap):
    count, marked = _install(w8, monkeypatch, cap = cap)[:2]
    assert count and len(marked) == count


def test_the_checks_start_with_the_load_only_when_it_will_multiply_in_int8(w8, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(gc, "is_forward_patched", lambda: False)
    card = dict(device = "cuda", backend = "cuda", dtype = torch.bfloat16, torch_device = "cuda:0")

    def spec(
        name = "ltx-2.5",
        requested = None,
        **target,
    ):
        return w8.early_build_spec(
            types.SimpleNamespace(name = name), types.SimpleNamespace(**{**card, **target}), requested
        )

    assert spec() == {"act_int8": True, "rot_group": 256}
    assert spec(requested = "none") is None and spec(name = "wan2.2") is None
    assert spec(device = "cpu") is None and spec(dtype = torch.float16) is None
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "0")
    assert spec() is None


@pytest.mark.parametrize("cap, waits", [((8, 6), True), ((8, 9), False)])
def test_no_converter_compiles_beside_a_latency_race(w8, monkeypatch, cap, waits):
    """RTX 30 times two kernels in its checks; a card with its own table entry only compares numbers."""
    from core.inference import diffusion_gguf_rotq_triton as rotq

    order = []
    pool = types.SimpleNamespace(
        shutdown = lambda wait, **_k: order.append("built" if wait else "end")
    )
    dit = _dit()
    fake = lambda index: order.append("checked") or None  # noqa: E731
    with monkeypatch.context() as m:
        m.setattr(w8, "_multiply_refusal", fake)
        _install(w8, m, cap = cap, dit = dit)
        order.clear()
        m.setattr(rotq, "start_builds", lambda linears, index: pool)
        w8.install(
            dit,
            types.SimpleNamespace(name = "ltx-2.5"),
            types.SimpleNamespace(
                device = "cuda", backend = "cuda", dtype = torch.bfloat16, torch_device = "cuda:0"
            ),
        )
    assert order == (["built", "checked", "end"] if waits else ["checked", "end"])


@pytest.fixture
def rtx30(monkeypatch):
    from core.inference import diffusion_int8_gemm as g8
    from core.inference import diffusion_native_w8a8_cuda as cuda_rotq

    launched = []

    def launch(
        a,
        w,
        xs,
        ws,
        bias,
        tile,
        native = False,
        act = 0,
    ):
        launched.append((tile, act))
        out = cuda_rotq.reference_gemm(a, w, xs, ws, bias)
        return cuda_rotq.gelu_reference(out) if act else out

    def cases(index, tile = None):
        a = torch.randint(-127, 128, (33, 256), dtype = torch.int8)
        yield a, a, torch.ones(33, 1) * 1e-3, torch.ones(33) * 1e-3, None, tile

    state = {**cuda_rotq._STATE, "eager_gemm": {}, "gemm": {0: False}}
    monkeypatch.setattr(cuda_rotq, "_STATE", state)
    monkeypatch.setattr(cuda_rotq, "eager_ready", lambda index: True)
    monkeypatch.setattr(cuda_rotq, "_persisted", lambda index, slot, probe, decode = None: probe())
    monkeypatch.setattr(cuda_rotq, "_gemm_probe_cases", cases)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 6))
    monkeypatch.setattr(g8, "_triton38_sm8x", lambda cap: False)
    monkeypatch.setattr(g8, "_UNLISTED_PROBE", {0: True})
    monkeypatch.setattr(g8, "_unlisted_tile", lambda index: (128, 128, 64, 8, 4, 4))
    monkeypatch.setattr(g8, "_launch", launch)
    return types.SimpleNamespace(g8 = g8, cuda_rotq = cuda_rotq, launched = launched, launch = launch)


def test_an_rtx_30_card_runs_the_exact_kernel_its_latency_check_dropped(w8, monkeypatch, rtx30):
    monkeypatch.setattr(w8, "_TILES", {})
    count, _, asked = _install(w8, monkeypatch, cap = (8, 6), ready = False, torch_device = "cuda:0")
    assert count == 2 and asked == [0]
    assert w8._TILES == {0: ((128, 128, 64, 8, 4, 4), True)}
    assert "compiled layers keep cuBLAS" in w8._multiply_name(
        types.SimpleNamespace(torch_device = "cuda:0")
    )
    assert rtx30.cuda_rotq._STATE["gemm"] == {0: False}

    rtx30.cuda_rotq._STATE["eager_gemm"].clear()
    monkeypatch.setattr(rtx30.g8, "_launch", lambda *a, **k: rtx30.launch(*a, **k) + 1)
    assert _install(w8, monkeypatch, cap = (8, 6), ready = False, torch_device = "cuda:0")[0] == 0


def test_a_card_with_its_own_table_entry_never_takes_that_route(monkeypatch, rtx30):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    assert rtx30.cuda_rotq.eager_gemm_tile(0) == (None, False) and rtx30.launched == []


def test_the_multiply_uses_the_cards_own_tile_and_survives_its_failure(w8, monkeypatch, rtx30):
    lin, _ = _packed(1024, 512)
    setattr(lin, w8._MARK, w8.MIN_ROWS)
    x = _x(300, 512)
    with torch.no_grad():
        want = lin(x)
        rtx30.launched.clear()
        monkeypatch.setattr(w8, "_TILES", {None: ((1, 2, 3), True)})
        assert torch.equal(lin(x), want) and rtx30.launched == [((1, 2, 3), 0)]

        def broken(*_a, **_k):
            raise RuntimeError("driver")

        monkeypatch.setattr(rtx30.g8, "_launch", broken)
        assert torch.equal(lin(x), want)
    assert w8._TILES[None] == w8._NO_TILE


def test_the_converters_compile_beside_the_multiplys_checks(monkeypatch):
    """Compile first and without a launch, check after; a pair the card passed before is not built again."""
    import threading

    from core.inference import diffusion_gguf_rotq_triton as rotq

    built, checked = [], []

    class Kernel:
        def warmup(self, *_args, grid, **options):
            assert threading.current_thread() is not threading.main_thread()
            built.append((options["TY"], options["NG"] * 256))

    kernels = types.SimpleNamespace(
        gguf_rotq_i8 = Kernel(), triton = types.SimpleNamespace(cdiv = lambda a, b: 1)
    )
    monkeypatch.setattr(rotq, "_kernels", lambda: kernels)
    monkeypatch.setattr(rotq, "_READY", {0: frozenset({("bf16", 512)})})
    monkeypatch.setattr(
        rotq, "_matches", lambda name, k, device: checked.append((name, k)) or name == "bf16"
    )
    monkeypatch.setattr(torch.cuda, "device", lambda index: __import__("contextlib").nullcontext())
    real, empty = torch.device, torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, device = None, **k: empty(*a, **k))
    linears = [_packed(512, 512)[0], _packed(512, 1024)[0]]
    pool = rotq.start_builds(linears, 0)
    assert rotq.prepare(linears, 0, pool) == ()
    assert sorted(built) == [(0, 1024), (8, 512), (8, 1024)]
    assert sorted(checked) == [("Q8_0", 512), ("Q8_0", 1024), ("bf16", 1024)]
    assert rotq._READY[0] == {("bf16", 512), ("bf16", 1024)} and real("cuda", 0).index == 0


def test_the_kill_switch_and_other_families(w8, monkeypatch):
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "0")
    assert _install(w8, monkeypatch)[0] == 0
    monkeypatch.delenv(w8.GGUF_W8A8_ENV)
    assert w8.install(_dit(), types.SimpleNamespace(name = "wan2.2-ti2v-5b"), None) == 0


@pytest.mark.parametrize(
    "rows, k, parts",
    [
        (131072, 16384, [131072]),
        (133760, 16384, [131072, 2688]),
        (139808, 15360, [139808]),
        (147456, 15360, [139808, 7648]),
        (400000, 12288, [174760, 174760, 50480]),
        (0, 16384, [0]),
    ],
)
def test_a_very_large_input_is_converted_in_parts_the_32_bit_offsets_reach(
    monkeypatch, rows, k, parts
):
    """133,760 x 16,384: a 601-frame 1280 x 704 clip with guidance; 147,456 x 15,360: 32 FLUX.1 pictures."""
    from core.inference import diffusion_gguf_rotq_triton as rotq

    launches, tensors = [], []

    class Kernel:
        def __getitem__(self, grid):
            def run(raw, half, word, q, s, n, **options):
                assert raw.shape[0] == q.shape[0] == s.shape[0] == n
                assert n * k <= 2**31
                launches.append((raw.storage_offset(), q.storage_offset(), s.storage_offset(), n))
                tensors.append((raw, q, s))

            return run

    cdiv = types.SimpleNamespace(cdiv = lambda a, b: -(-a // b))
    monkeypatch.setattr(
        rotq, "_kernels", lambda: types.SimpleNamespace(gguf_rotq_i8 = Kernel(), triton = cdiv)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a: contextlib.nullcontext())
    x = torch.empty((rows, k), dtype = torch.bfloat16, device = "meta")
    q, s = rotq._launch(x, rotq._BF16, 2 * rotq._GROUP, k)
    assert q.shape == (rows, k) and s.shape == (rows,)
    starts = [sum(parts[:i]) for i in range(len(parts))]
    assert launches == [(at * k, at * k, at, n) for at, n in zip(starts, parts)]
    assert all(at * 4 % 16 == 0 for at in starts)  # the fp32 scales: else Triton compiles again
    if len(parts) == 1:  # no views: they cost host time in every layer
        assert all(a is b for a, b in zip(tensors[0], (x, q, s)))


@pytest.mark.parametrize("name", ["Q4_K", "Q8_0"])
def test_a_very_large_packed_weight_is_split_by_its_bytes(monkeypatch, name):
    """A Q8_0 row takes 272 bytes for 256 values, and the kernel counts both in 32 bits."""
    from core.inference import diffusion_gguf_rotq_triton as rotq

    fmt, nbytes = rotq._FORMATS[name]
    rows, k = 124928, 16384
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda raw, *_a, **_o: launches.append(tuple(raw.shape))

    cdiv = types.SimpleNamespace(cdiv = lambda a, b: -(-a // b))
    monkeypatch.setattr(
        rotq, "_kernels", lambda: types.SimpleNamespace(gguf_rotq_i8 = Kernel(), triton = cdiv)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a: contextlib.nullcontext())
    raw = torch.empty((rows, k // rotq._GROUP * nbytes), dtype = torch.uint8, device = "meta")
    rotq._launch(raw, fmt, nbytes, k)
    assert sum(n for n, _ in launches) == rows
    assert all(n * max(width, k) <= 2**31 for n, width in launches)
    assert len(launches) == (2 if name == "Q8_0" else 1)
