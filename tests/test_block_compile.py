# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One compiled region per decoder layer (unsloth/models/_block_compile.py).

CPU: sequence dims (not widths) are marked dynamic, rebound globals resolve, and a block that
fails to compile retries with flex_attention outside, then keeps the stock forward.
GPU: compiled Qwen3 and Qwen3.5 layers match the stock forward and gradients with no graph break
(Qwen3.5's fla kernel runs as the opaque op inside the block).
"""

import functools
import importlib.util
import os
import sys
import threading
import types

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")

_DIR = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models")


@pytest.fixture(scope = "module", autouse = True)
def _zoo_before_patches():
    # Its first import keeps torch.compile for good, so it must not run while a test has that patched.
    try:
        import unsloth_zoo.temporary_patches  # noqa: F401
    except Exception:
        pass


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    # Other test modules set these process-wide (e.g. UNSLOTH_COMPILE_DISABLE=1 at import).
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


needs_compiled_blocks = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 7),
    reason = "torch 2.6 cannot trace a module that was loaded twice; blocks are compiled from torch 2.7 on",
)


def _load(name = "_block_compile"):
    # By file path: importing the unsloth package needs an accelerator.
    spec = importlib.util.spec_from_file_location(f"_u{name}", os.path.join(_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mark_seq_dynamic_skips_widths(monkeypatch):
    M = _load()
    marked = []
    monkeypatch.setattr(
        torch._dynamo, "maybe_mark_dynamic", lambda t, d: marked.append((t.dim(), d))
    )
    L = 16
    hidden = torch.zeros(2, L, L)  # hidden size equal to the sequence length
    mask4d = torch.zeros(2, 1, L, L)
    mask2d = torch.zeros(2, L)
    mrope_ids = torch.zeros(3, 2, L, dtype = torch.long)
    M._mark_seq_dynamic(L, (hidden, {"m": mask4d}, [mask2d, "x", None], mrope_ids))
    assert sorted(marked) == [(2, 1), (3, 1), (3, 2), (4, 2), (4, 3)]


def test_mark_batch_dynamic_marks_dim0_only(monkeypatch):
    M = _load()
    marked = []
    monkeypatch.setattr(
        torch._dynamo, "maybe_mark_dynamic", lambda t, d: marked.append((t.dim(), d))
    )
    B, L = 4, 16
    hidden = torch.zeros(B, L, 8)
    mask4d = torch.zeros(B, 1, L, L)
    pos = torch.zeros(1, L, dtype = torch.long)  # broadcast over the batch: not marked
    scale = torch.zeros(B)  # 1D: not marked
    M._mark_batch_dynamic(B, (hidden, {"m": mask4d}, [pos, scale, "x", None]))
    assert sorted(marked) == [(3, 0), (4, 0)]


@pytest.mark.parametrize("dynamic_batch", ["1", "0"])
def test_batch_change_does_not_recompile(monkeypatch, dynamic_batch):
    """An uneven last batch recompiled every compiled block (+8 graphs, 40 s on a 4-bit Qwen3-0.6B, B200)."""
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE_DYNAMIC_BATCH", dynamic_batch)
    M = _load()
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()

    class BatchDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            position_ids = None,
            **kwargs,
        ):
            out = self.proj(hidden_states) + position_ids[..., None].to(hidden_states.dtype)
            return out * attention_mask[:, 0, :, :1]

    M._wrap(BatchDecoderLayer, {})
    layer = BatchDecoderLayer().train()

    def step(B, L):
        x = torch.randn(B, L, 8, requires_grad = True)
        mask = torch.ones(B, 1, L, L)
        pos = torch.arange(L)[None].expand(B, -1)
        layer(x, attention_mask = mask, position_ids = pos).sum().backward()

    step(4, 16)
    step(4, 24)  # sequence dim is dynamic: no recompile
    before = counter.frame_count
    step(3, 20)  # uneven last batch
    step(6, 12)
    extra = counter.frame_count - before
    torch._dynamo.reset()
    if dynamic_batch == "1":
        assert extra == 0
    else:
        assert extra >= 1  # the control: without the batch mark the batch change recompiles


@torch.compiler.disable
def _toy_moe_tune(width):
    return float(width) / 8


class ToyMoeExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 8
        self.gate_up_proj = torch.nn.Parameter(torch.randn(8, 8))
        self.down_proj = torch.nn.Parameter(torch.randn(8, 8))

    def forward(self, x):
        if not hasattr(self, "_unsloth_moe_configs"):
            self._unsloth_moe_configs = None
        if self._unsloth_moe_configs is None:
            self._unsloth_moe_configs = _toy_moe_tune(x.shape[-1])
        return (x @ self.gate_up_proj) * self._unsloth_moe_configs


def _fake_zoo_triton_backend(monkeypatch, triton_forward):
    zoo = {"__name__": "unsloth_zoo.temporary_patches.moe_utils"}
    exec("def forward_moe_backend(self, *args):\n    return None\n", zoo)
    zoo.update(
        select_moe_backend = lambda: "unsloth_triton",
        forward_triton_grouped_gemm = triton_forward,
        _gate_up_is_interleaved = lambda experts: "GptOss" in type(experts).__name__,
    )
    fake = types.ModuleType(zoo["__name__"])
    fake.get_forward_moe_backend = lambda: zoo["forward_moe_backend"]
    for name in ("unsloth_zoo", "unsloth_zoo.temporary_patches"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)


def test_moe_configs_settle_before_the_first_trace(monkeypatch):
    M = _load()
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    warmed = []

    def triton_forward(experts, x, index, weights):
        warmed.append((experts, tuple(x.shape), tuple(index.shape)))
        return experts(x)

    _fake_zoo_triton_backend(monkeypatch, triton_forward)
    torch._dynamo.reset()

    class ToyMoeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = types.SimpleNamespace(top_k = 2)
            self.experts = ToyMoeExperts()

    class ToyMoeDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = ToyMoeBlock()

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            **kwargs,
        ):
            return hidden_states + self.mlp.experts(hidden_states)

    M._wrap(ToyMoeDecoderLayer, {})
    layers = [ToyMoeDecoderLayer().train() for _ in range(2)]

    def step():
        for layer in layers:
            x = torch.randn(2, 16, 8, requires_grad = True)
            layer(x, attention_mask = torch.ones(2, 1, 16, 16)).sum().backward()

    step()
    first = counter.frame_count
    step()
    torch._dynamo.reset()
    assert counter.frame_count == first
    assert warmed == [(layer.mlp.experts, (1, 8), (1, 2)) for layer in layers]


def test_moe_warmup_skips_experts_the_triton_forward_does_not_take(monkeypatch):
    M = _load()
    warmed = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, *args: warmed.append(experts))

    class GptOssExperts(ToyMoeExperts):
        pass

    packed = ToyMoeExperts()
    packed.gate_up_proj = torch.nn.Parameter(
        torch.zeros(8, 8, dtype = torch.uint8), requires_grad = False
    )
    plain = ToyMoeExperts()
    layer = torch.nn.Module()
    for i, experts in enumerate((GptOssExperts(), packed, plain)):
        block = torch.nn.Module()
        block.gate = types.SimpleNamespace(top_k = 2)
        block.experts = experts
        layer.add_module(f"block{i}", block)
    M._warm_moe_configs(layer, torch.randn(2, 4, 8))
    assert warmed == [plain]


def _fake_zoo_experts_interface(monkeypatch, has_fallback = True):
    """zoo's experts interface: dense stacks without expert LoRA take transformers' grouped_mm."""
    name = "unsloth_zoo.temporary_patches.moe_experts_interface"
    interface = types.ModuleType(name)
    stacks = ("gate_up_proj", "down_proj")

    def with_lora(experts):
        return any(experts.__dict__.get("_unsloth_lora_" + n) is not None for n in stacks)

    interface.UNSLOTH_EXPERTS_IMPLEMENTATION = "unsloth"
    interface._TRANSFORMERS_GROUPED_MM = lambda *args: None
    interface._TRANSFORMERS_GROUPED_MM_HAS_FALLBACK = has_fallback
    interface._grouped_mm_supported = lambda: False
    interface._dense_experts_without_expert_lora = lambda experts: not with_lora(experts)
    interface._dense_standard_with_expert_lora = with_lora
    interface._dense_standard_experts = lambda experts: True
    monkeypatch.setitem(sys.modules, name, interface)
    return interface


class _InterfaceExperts(ToyMoeExperts):
    """An experts class on the transformers experts interface (a wrapped forward), set to zoo's implementation."""

    def __init__(self, dtype = torch.float32):
        super().__init__()
        self.config = types.SimpleNamespace(_experts_implementation = "unsloth")
        self.to(dtype)

    @functools.wraps(ToyMoeExperts.forward)
    def forward(self, x):
        return ToyMoeExperts.forward(self, x)


def _moe_layer(*experts):
    layer = torch.nn.Module()
    for i, module in enumerate(experts):
        block = torch.nn.Module()
        block.gate = types.SimpleNamespace(top_k = 2)
        block.experts = module
        layer.add_module(f"block{i}", block)
    return layer


@pytest.mark.parametrize("has_fallback", [True, False])
def test_moe_warmup_skips_dense_experts_without_expert_lora(monkeypatch, has_fallback):
    """Attention-only LoRA and full finetuning run transformers' grouped_mm on dense experts: the warmup must not
    autotune the Triton MoE kernels (a cold autotune allocates a full synthetic expert bank) the run never uses."""
    M = _load()
    warmed = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, *args: warmed.append(experts))
    _fake_zoo_experts_interface(monkeypatch, has_fallback = has_fallback)
    dense = _InterfaceExperts()
    lora = _InterfaceExperts()
    lora.__dict__["_unsloth_lora_gate_up_proj"] = object()
    legacy = ToyMoeExperts()  # not on the experts interface: its own forward may take Triton
    M._warm_moe_configs(_moe_layer(dense, lora, legacy), torch.randn(2, 4, 8))
    if has_fallback:
        assert warmed == [lora, legacy]
    else:
        # No grouped_mm on this card and no transformers fallback: the dense experts take Triton as well.
        assert warmed == [dense, lora, legacy]


def test_moe_warmup_settles_the_dtype_the_expert_lora_route_casts_to(monkeypatch):
    """Under autocast the expert LoRA route casts activations to the expert stack dtype before the Triton forward,
    and traced calls cannot re-select the configs: the warmup must tune that dtype, not the block input's."""
    M = _load()
    seen = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, x, *args: seen.append(x.dtype))
    _fake_zoo_experts_interface(monkeypatch)
    lora = _InterfaceExperts(torch.float32)
    lora.__dict__["_unsloth_lora_gate_up_proj"] = object()
    with torch.autocast("cpu", dtype = torch.bfloat16):
        M._warm_moe_configs(_moe_layer(lora), torch.randn(2, 4, 8, dtype = torch.bfloat16))
    assert seen == [torch.float32]
    seen.clear()
    lora = _InterfaceExperts(torch.float32)
    lora.__dict__["_unsloth_lora_gate_up_proj"] = object()
    M._warm_moe_configs(_moe_layer(lora), torch.randn(2, 4, 8, dtype = torch.bfloat16))
    assert seen == [torch.bfloat16]  # no autocast: no cast, the input dtype reaches the kernels


class PeftStackExperts(torch.nn.Module):
    """3-D expert stacks on the experts interface, for PEFT target_parameters (ParamWrapper)."""

    def __init__(self, dtype = torch.float32):
        super().__init__()
        self.hidden_dim = 8
        self.config = types.SimpleNamespace(_experts_implementation = "unsloth")
        self.gate_up_proj = torch.nn.Parameter(torch.randn(2, 16, 8, dtype = dtype))
        self.down_proj = torch.nn.Parameter(torch.randn(2, 8, 8, dtype = dtype))

    def _forward(self, x):
        return x

    @functools.wraps(_forward)
    def forward(self, x):
        return x


def _peft_moe_layer(target_parameters, dtype = torch.float32):
    peft = pytest.importorskip("peft")
    block = torch.nn.Module()
    block.gate = types.SimpleNamespace(top_k = 2)
    block.experts = PeftStackExperts(dtype)
    layer = torch.nn.Module()
    layer.mlp = block
    layer.q_proj = torch.nn.Linear(8, 8)
    model = torch.nn.Module()
    model.layer = layer
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], target_parameters = target_parameters)
    peft_model = peft.get_peft_model(model, config)
    layer = peft_model.base_model.model.layer
    assert (type(layer.mlp.experts).__name__ == "ParamWrapper") == bool(target_parameters)
    return layer, M_experts(layer)


def M_experts(layer):
    module = layer.mlp.experts
    while not isinstance(module, PeftStackExperts):
        module = module.base_layer
    return module


@pytest.mark.parametrize("expert_lora", [True, False])
def test_moe_warmup_sees_peft_expert_lora_outside_its_forward(monkeypatch, expert_lora):
    """PEFT's ParamWrapper stashes the expert LoRA on the experts only inside its own forward, so the warmup (before
    the block call) must read it from the wrapper: expert LoRA runs the Triton kernels and needs its configs set
    before the first trace (else a graph break, then a recompile), attention-only LoRA runs grouped_mm."""
    M = _load()
    warmed = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, *args: warmed.append(experts))
    _fake_zoo_experts_interface(monkeypatch)
    targets = ["gate_up_proj", "down_proj"] if expert_lora else []
    layer, experts = _peft_moe_layer(targets)
    assert "_unsloth_lora_gate_up_proj" not in experts.__dict__
    M._warm_moe_configs(layer, torch.randn(2, 4, 8))
    assert warmed == ([experts] if expert_lora else [])


def test_moe_warmup_tunes_the_cast_dtype_of_peft_expert_lora(monkeypatch):
    M = _load()
    seen = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, x, *args: seen.append(x.dtype))
    _fake_zoo_experts_interface(monkeypatch, has_fallback = False)
    layer, _ = _peft_moe_layer(["gate_up_proj", "down_proj"], torch.float32)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        M._warm_moe_configs(layer, torch.randn(2, 4, 8, dtype = torch.bfloat16))
    assert seen == [torch.float32]


def test_moe_warmup_keeps_the_input_dtype_off_the_experts_interface(monkeypatch):
    """Experts patched straight to zoo's MoE backend (no interface wrapper) do not cast under autocast."""
    M = _load()
    seen = []
    _fake_zoo_triton_backend(monkeypatch, lambda experts, x, *args: seen.append(x.dtype))
    _fake_zoo_experts_interface(monkeypatch, has_fallback = False)
    layer, experts = _peft_moe_layer(["gate_up_proj", "down_proj"], torch.float32)
    experts.config._experts_implementation = "eager"
    with torch.autocast("cpu", dtype = torch.bfloat16):
        M._warm_moe_configs(layer, torch.randn(2, 4, 8, dtype = torch.bfloat16))
    assert seen == [torch.bfloat16]


class _MaskDecoderLayer(torch.nn.Module):
    """SDPA over a mask that transformers drops (None) for an unpadded micro batch."""

    def __init__(self, causal = True):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)
        self.self_attn = types.SimpleNamespace(is_causal = causal)
        self.causal = causal

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        **kwargs,
    ):
        q = self.proj(hidden_states)[:, None]
        if attention_mask is None:
            out = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal = self.causal)
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q, q, q, attn_mask = attention_mask
            )
        return out[:, 0]


def _compile_counter(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()
    return counter


def _padded_mask(
    lengths,
    L,
    causal = True,
):
    keep = torch.arange(L)[None] < torch.tensor(lengths)[:, None]
    base = torch.ones(L, L, dtype = torch.bool)
    if causal:
        base = base.tril()
    return base[None, None] & keep[:, None, None, :]


@pytest.mark.parametrize("causal", [True, False], ids = ["causal", "bidirectional"])
def test_unpadded_batch_reuses_the_masked_graph(monkeypatch, causal):
    """Padded vs unpadded micro batches must not flip mask/None and recompile."""
    M = _load()
    counter = _compile_counter(monkeypatch)
    M._wrap(_MaskDecoderLayer, {})
    layer = _MaskDecoderLayer(causal).train()
    reference = _MaskDecoderLayer(causal).train()
    reference.load_state_dict(layer.state_dict())

    def step(lengths, L, padded):
        x = torch.randn(len(lengths), L, 8)
        mask = _padded_mask(lengths, L, causal) if padded else None
        xs = x.clone().requires_grad_()
        out = layer(xs, attention_mask = mask)
        out.square().sum().backward()
        xr = x.clone().requires_grad_()
        ref = _MaskDecoderLayer.forward.__wrapped__(reference, xr, attention_mask = mask)
        ref.square().sum().backward()
        torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-5)
        torch.testing.assert_close(xs.grad, xr.grad, rtol = 1e-5, atol = 1e-5)

    step([16, 12], 16, True)
    step([20, 17], 20, True)
    before = counter.frame_count
    step([24, 24], 24, False)
    step([18, 9], 18, True)
    step([14, 14], 14, False)
    extra = counter.frame_count - before
    torch._dynamo.reset()
    assert extra == 0


def test_mask_rebuilt_only_after_a_mask_was_seen(monkeypatch):
    M = _load()
    layer = _MaskDecoderLayer().train()
    hidden = torch.zeros(2, 6, 8)
    assert M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"] is None
    layer.self_attn = types.SimpleNamespace()
    M._normalise_mask(layer, hidden, {"attention_mask": _padded_mask([6, 4], 6)})
    assert M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"] is None
    M._normalise_mask(layer, hidden, {"attention_mask": torch.tensor([[1] * 6, [1] * 4 + [0] * 2])})
    rebuilt = M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]
    assert rebuilt.dtype == torch.long and rebuilt.shape == (2, 6) and bool((rebuilt == 1).all())
    # transformers expands its 4D mask (a view) and dynamo guards the base: the rebuilt mask is a view too.
    layer.self_attn = types.SimpleNamespace(is_causal = True)
    M._normalise_mask(
        layer, hidden, {"attention_mask": _padded_mask([6, 4], 6).expand(2, -1, 6, 6)}
    )
    rebuilt = M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]
    assert rebuilt._base is not None and rebuilt._base.shape == rebuilt.shape
    assert torch.equal(rebuilt, torch.ones(6, 6, dtype = torch.bool).tril().expand(2, 1, 6, 6))
    M._normalise_mask(layer, hidden, {"attention_mask": _padded_mask([6, 4], 6).contiguous()})
    assert (
        M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]._base is None
    )
    padding = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])[:, None, None, :].clone()
    for causal, want in ((False, torch.ones(2, 1, 6, 6, dtype = torch.bool)), (True, None)):
        layer = _MaskDecoderLayer().train()
        layer.self_attn = types.SimpleNamespace(is_causal = causal)
        M._MATERIALISED[0] = None
        M._normalise_mask(layer, hidden, {"attention_mask": padding.expand(2, 1, 6, 6)})
        rebuilt = M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]
        assert rebuilt is None if want is None else torch.equal(rebuilt, want)
    # Batch size 1: the rebuilt causal mask owns its storage (no 2D base dynamo would guard as a view).
    layer = _MaskDecoderLayer().train()
    layer.self_attn = types.SimpleNamespace(is_causal = True)
    M._MATERIALISED[0] = None
    one = torch.zeros(1, 6, 8)
    M._normalise_mask(layer, one, {"attention_mask": _padded_mask([6], 6).contiguous()})
    rebuilt = M._normalise_mask(layer, one, {"attention_mask": None})["attention_mask"]
    assert rebuilt._base is None and torch.equal(
        rebuilt, torch.ones(6, 6, dtype = torch.bool).tril()[None, None]
    )
    assert (
        M._normalise_mask(layer, one, {"attention_mask": None, "is_causal": False})[
            "attention_mask"
        ]
        is None
    )
    layer = _MaskDecoderLayer().train()
    M._MATERIALISED[0] = None
    M._normalise_mask(layer, hidden, {"attention_mask": torch.tensor([[1], [0]]).expand(2, 6)})
    rebuilt = M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]
    assert torch.equal(rebuilt, torch.ones(2, 6, dtype = torch.long))


def test_rebind_globals_resolves():
    M = _load()
    ns = {"__name__": "not_a_registered_module", "OFFSET": 3}
    exec("def f(x):\n    return x + OFFSET\n", ns)
    f = M._rebind_globals(ns["f"])
    assert f is not ns["f"] and f(1) == 4
    assert sys.modules[f.__module__].__dict__ is f.__globals__
    g = M._rebind_globals(f)
    assert g is f  # already owned by a registered module
    exec("def h():\n    global OFFSET\n    OFFSET += 1\n", ns)
    assert M._rebind_globals(ns["h"]) is ns["h"]  # a copied namespace would miss the write


def test_rebind_reaches_a_forward_inside_a_wrapper_closure():
    # Qwen4 PLE: forward = deprecate_kwarg(<compiled-cache forward>) whose globals name a module lacking the helper.
    M = _load()
    name = "unsloth_test_fake_modeling_rebind_closure"
    registered = types.ModuleType(name)
    registered.torch = torch
    sys.modules[name] = registered
    try:
        ns = {"__name__": name, "torch": torch}
        exec(
            "def helper(self, x):\n    return x * 2 + 1\n"
            "def forward(self, x):\n    return helper(self, x)\n",
            ns,
        )

        def deprecate(func):
            @functools.wraps(func)
            def wrapped_func(*args, **kwargs):
                return func(*args, **kwargs)

            return wrapped_func

        class Sub(torch.nn.Module):
            pass

        Sub.forward = deprecate(ns["forward"])

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sub = Sub()

            def forward(self, x):
                return self.sub(x) + 1

        layer, x = Layer(), torch.arange(3.0)
        expected = layer(x)
        for cls in {type(m) for m in layer.modules()}:
            M._rebind_class(cls)
        # Torch >= 2.14 resolves the stale globals itself: check the rebind, not only the compile.
        inner = Sub.forward.__closure__[0].cell_contents
        assert inner is not ns["forward"]
        assert sys.modules[inner.__module__].__dict__ is inner.__globals__
        assert Sub.forward.__wrapped__ is inner  # functools.wraps metadata follows the rebind
        torch._dynamo.reset()
        out = torch.compile(layer, backend = "eager", fullgraph = True)(x)
        assert torch.equal(out, expected)
    finally:
        sys.modules.pop(name, None)
        torch._dynamo.reset()


def _generated_forward(name):
    # A compiled-cache forward whose globals name a registered module lacking its helper, behind deprecate_kwarg.
    registered = types.ModuleType(name)
    registered.torch = torch
    sys.modules[name] = registered
    ns = {"__name__": name, "torch": torch}
    exec(
        "def helper(self, x):\n    return x * 2 + 1\n"
        "def forward(self, x):\n    return helper(self, x)\n",
        ns,
    )

    def deprecate(func):
        @functools.wraps(func)
        def wrapped_func(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapped_func

    return deprecate(ns["forward"]), ns["forward"]


def test_checkpoint_wrapper_unwraps_to_the_rebound_forward():
    # transformers >= 5.23 wraps forward in forward_with_checkpointing; _wrap compiles its __wrapped__.
    M = _load()
    name = "unsloth_test_fake_modeling_ckpt_wrapped"
    try:
        _, stock = _generated_forward(name)

        def checkpointing(func):
            @functools.wraps(func)
            def forward_with_checkpointing(self, *args, **kwargs):
                return func(self, *args, **kwargs)

            return forward_with_checkpointing

        class Layer(torch.nn.Module):
            pass

        Layer.forward = checkpointing(stock)
        M._rebind_class(Layer)
        assert M._is_hf_checkpoint_wrapper(Layer.forward)
        unwrapped = Layer.forward.__wrapped__
        assert unwrapped is Layer.forward.__closure__[0].cell_contents
        assert unwrapped is not stock
        assert sys.modules[unwrapped.__module__].__dict__ is unwrapped.__globals__
    finally:
        sys.modules.pop(name, None)


def test_accelerate_hook_follows_a_rebound_decoder_forward(monkeypatch):
    # The rebind replaces the decoder's class forward before the block wraps it; accelerate's _old_forward
    # still holds the load-time one and must be repointed, or the layer runs stock (no block, no checkpoint).
    hooks = pytest.importorskip("accelerate.hooks")
    M = _load()
    name = "unsloth_test_fake_modeling_hooked_decoder"
    try:
        forward, _ = _generated_forward(name)

        class HookedDecoderLayer(torch.nn.Module):
            pass

        HookedDecoderLayer.forward = forward
        layer = HookedDecoderLayer()
        hooks.add_hook_to_module(layer, hooks.ModelHook())
        monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(M, "_layers", lambda model: [(model, True)])
        monkeypatch.setattr(M, "_torch_supported", lambda: True)
        monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)
        assert M.patch_block_compile(layer) == ["HookedDecoderLayer"]
        assert layer._old_forward.__func__ is HookedDecoderLayer.forward
        assert HookedDecoderLayer.forward.__dict__.get("_unsloth_block_before") is forward
        torch.testing.assert_close(layer(torch.arange(3.0)), torch.arange(3.0) * 2 + 1)
    finally:
        sys.modules.pop(name, None)


def test_accelerate_hooks_inside_the_block_follow_rebound_forwards(monkeypatch):
    # dispatch_model hooks every submodule holding weights (attention, MLP, experts, norms), not just the
    # decoder: their _old_forward holds the load-time forward the rebind replaced.
    hooks = pytest.importorskip("accelerate.hooks")
    M = _load()
    name = "unsloth_test_fake_modeling_hooked_inner"
    try:
        forward, _ = _generated_forward(name)

        class HookedInner(torch.nn.Module):
            pass

        HookedInner.forward = forward

        class InnerHookedDecoderLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = HookedInner()

            def forward(self, x):
                return self.inner(x)

        layer = InnerHookedDecoderLayer()
        hooks.add_hook_to_module(layer.inner, hooks.ModelHook())
        monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(M, "_layers", lambda model: [(model, True)])
        monkeypatch.setattr(M, "_torch_supported", lambda: True)
        monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)
        assert M.patch_block_compile(layer) == ["InnerHookedDecoderLayer"]
        assert HookedInner.forward is not forward
        stale = layer.inner._old_forward.__func__
        assert stale is HookedInner.forward
        torch.testing.assert_close(layer(torch.arange(3.0)), torch.arange(3.0) * 2 + 1)
    finally:
        sys.modules.pop(name, None)


def _patch_env(monkeypatch, M):
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_layers", lambda model: [(model, True)])
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)


def test_inner_hooks_of_a_second_model_hooked_before_the_first_patch(monkeypatch):
    # Two device-map models loaded before either is patched: the second's inner hooks hold the load-time forward
    # the first patch already replaced, so its own patch sees no change in the class forward.
    hooks = pytest.importorskip("accelerate.hooks")
    M = _load()
    name = "unsloth_test_fake_modeling_hooked_inner_twice"
    try:
        forward, _ = _generated_forward(name)

        class TwiceInner(torch.nn.Module):
            pass

        TwiceInner.forward = forward

        class TwiceDecoderLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = TwiceInner()

            def forward(self, x):
                return self.inner(x)

        first, second = TwiceDecoderLayer(), TwiceDecoderLayer()
        for layer in (first, second):
            hooks.add_hook_to_module(layer.inner, hooks.ModelHook())
        _patch_env(monkeypatch, M)
        assert M.patch_block_compile(first) == ["TwiceDecoderLayer"]
        M.patch_block_compile(second)
        assert TwiceInner.forward is not forward
        assert second.inner._old_forward.__func__ is TwiceInner.forward
        torch.testing.assert_close(second(torch.arange(3.0)), torch.arange(3.0) * 2 + 1)
    finally:
        sys.modules.pop(name, None)


def test_hooked_linear4bit_inside_a_block_follows_the_nf4_forward(monkeypatch):
    # dispatch_model hooks each Linear4bit inside a block; _nf4_in_blocks replaces Linear4bit.forward afterwards.
    hooks = pytest.importorskip("accelerate.hooks")
    bnb = pytest.importorskip("bitsandbytes")
    M = _load()
    Linear4bit = bnb.nn.Linear4bit
    monkeypatch.setattr(Linear4bit, "forward", Linear4bit.forward)  # restored after the test

    def nf4_in_blocks():
        current = Linear4bit.forward

        @functools.wraps(current)
        def forward(self, x, *args, **kwargs):
            return current(self, x, *args, **kwargs)

        forward._unsloth_block_nf4 = True
        Linear4bit.forward = forward

    monkeypatch.setattr(M, "_nf4_in_blocks", nf4_in_blocks)

    class Nf4DecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Linear4bit(8, 8, bias = False)

        def forward(self, x):
            return self.proj(x)

    layer = Nf4DecoderLayer()
    hooks.add_hook_to_module(layer.proj, hooks.ModelHook())
    _patch_env(monkeypatch, M)
    assert M.patch_block_compile(layer) == ["Nf4DecoderLayer"]
    assert getattr(Linear4bit.forward, "_unsloth_block_nf4", False)
    assert layer.proj._old_forward.__func__ is Linear4bit.forward


def test_rebind_keeps_the_compiled_wrapper_of_an_inlined_forward():
    M = _load()
    ns = {"__name__": "not_a_registered_module_inline", "torch": torch}
    exec("def fwd(self, x):\n    return x + 1\n", ns)
    compiled = torch.compile(ns["fwd"], backend = "eager")

    class Sub(torch.nn.Module):
        pass

    Sub.forward = compiled
    M._rebind_class(Sub)
    dispatch = Sub.__dict__["forward"]
    assert dispatch._unsloth_block_inline
    assert any(c.cell_contents is compiled for c in dispatch.__closure__)


def test_rebind_leaves_a_wrapper_that_writes_its_cells():
    M = _load()
    ns = {"__name__": "not_a_registered_module_cells", "OFFSET": 3}
    exec("def f(x):\n    return x + OFFSET\n", ns)
    inner = ns["f"]

    def counting():
        calls = 0

        def wrapper(x):
            nonlocal calls
            calls += 1
            return inner(x)

        return wrapper

    w = counting()
    assert M._rebind_globals(w) is w


class _Boom(torch._dynamo.exc.TorchDynamoException):
    pass


def _toy_class():
    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return self.proj(hidden_states) + hidden_states

    return ToyDecoderLayer


@pytest.mark.parametrize("fails_in", [("full",), ("full", "split")])
def test_compile_failure_falls_back(monkeypatch, fails_in):
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            mode = {M._FULL: "full", M._SPLIT: "split"}[M._IN_BLOCK[0]]
            calls.append(mode)
            if mode in fails_in:
                raise _Boom("lowering failed")
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    original = cls.forward
    M._wrap(cls, {})
    layer = cls()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        want = original(layer, x)
        got = layer(x)
        torch.testing.assert_close(got, want)
        layer(x)
    if fails_in == ("full",):
        assert layer._unsloth_block_mode == M._SPLIT
        # Grad-mode trial (full fails, split), then the no-grad call twice.
        assert calls == ["full", "split", "split", "split"]
    else:
        assert layer._unsloth_block_mode == M._OFF
        assert calls == ["full", "split"]  # then the stock forward, never compiled again
    # A sibling of the same kind starts where this layer ended, without retrying what failed.
    calls.clear()
    with torch.no_grad():
        cls()(x)
    assert calls == (["split", "split"] if fails_in == ("full",) else [])
    # Eval keeps the stock forward (logits equal transformers bit for bit).
    calls.clear()
    sibling = cls().eval()
    sibling(x)
    assert calls == []


def test_compile_failure_is_counted_and_warned_once(monkeypatch, capsys):
    M = _load()
    fail = [True]

    class _Inner(RuntimeError):
        pass

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            if fail[0]:
                e = torch._dynamo.exc.BackendCompilerFailed.__new__(
                    torch._dynamo.exc.BackendCompilerFailed
                )
                Exception.__init__(e, "backend='inductor' raised:\nmore")
                e.inner_exception = _Inner("Cannot access data pointer of Tensor\ndetail")
                raise e
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layers = [cls().train() for _ in range(3)]
    x = torch.randn(2, 4, 8, requires_grad = True)
    for _ in range(2):
        for layer in layers:
            layer(x).sum().backward()
    out = capsys.readouterr().out
    cause = "_Inner: Cannot access data pointer of Tensor"
    warnings = [
        line for line in out.splitlines() if "Warning: ToyDecoderLayer block compile" in line
    ]
    assert len(warnings) == 1 and cause in warnings[0], out
    stats = M.get_block_compile_stats()["ToyDecoderLayer"]
    assert stats == {
        "compiled": 0,
        "in_parts": 0,
        "fallback": 3,
        "skipped": 0,
        "recompile_limit": 0,
        "compile_error": 0,
        "causes": {cause: 3},
    }
    assert all(layer._unsloth_block_mode == M._OFF for layer in layers)

    fail[0] = False
    ok = _toy_class()
    ok.__name__ = ok.__qualname__ = "OkDecoderLayer"
    M._wrap(ok, {})
    good = [ok().train() for _ in range(2)]
    for _ in range(3):
        for layer in good:
            layer(x).sum().backward()
    assert M.get_block_compile_stats()["OkDecoderLayer"] == {
        "compiled": 2,
        "in_parts": 0,
        "fallback": 0,
        "skipped": 0,
        "recompile_limit": 0,
        "compile_error": 0,
        "causes": {},
    }
    assert "Warning" not in capsys.readouterr().out
    M.reset_block_compile_stats()
    assert M.get_block_compile_stats() == {}


@pytest.mark.parametrize("decorated", [False, True])
def test_a_layer_compiled_only_in_parts_is_not_counted_as_compiled(monkeypatch, capsys, decorated):
    """Dynamo gives a layer up without an error when it breaks where it cannot resume; its parts still compile."""
    import contextlib
    import functools

    M = _load()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda fn, **k: real_compile(fn, backend = "eager", dynamic = False)
    )
    monkeypatch.setattr(M, "_mark_seq_dynamic", lambda *a, **k: None)
    monkeypatch.setattr(M, "_mark_batch_dynamic", lambda *a, **k: None)
    torch._dynamo.reset()

    @contextlib.contextmanager
    def region():
        yield

    def broken(self, hidden_states):
        with region():
            torch._dynamo.graph_break()
            return self.proj(hidden_states)

    counts = {}
    for name in ("Whole", "Broken"):
        cls = _toy_class()
        cls.__name__ = cls.__qualname__ = f"{name}PartsDecoderLayer"
        if name == "Broken":
            cls.forward = broken
        if decorated:
            inner = cls.forward
            cls.forward = functools.wraps(inner)(lambda *a, _f = inner, **k: _f(*a, **k))
        M._wrap(cls, {})
        layers = [cls().train() for _ in range(2)]
        for _ in range(2):
            for layer in layers:
                layer(torch.randn(2, 4, 8, requires_grad = True)).sum().backward()
        stats = M.get_block_compile_stats()[cls.__name__]
        counts[name] = stats["compiled"], stats["in_parts"]
        assert stats["fallback"] == stats["compile_error"] == 0
    assert counts == {"Whole": (2, 0), "Broken": (0, 2)}
    out = capsys.readouterr().out
    assert out.count("could not be compiled as one region") == 1 and "WholeParts" not in out


def test_reset_stats_forgets_layers_counted_before():
    M = _load()
    layer = torch.nn.Linear(2, 2)
    M._count_layer(layer, "compiled")
    M.reset_block_compile_stats()
    M._count_layer(layer, "fallback", "boom")
    assert M.get_block_compile_stats()["Linear"] == {
        "compiled": 0,
        "in_parts": 0,
        "fallback": 1,
        "skipped": 0,
        "recompile_limit": 0,
        "compile_error": 0,
        "causes": {"boom": 1},
    }
    M.reset_block_compile_stats()


def test_recompile_limit_fallback_is_counted_and_warned(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT", "1")
    M = _load()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(
            fn,
            backend = "eager",
            fullgraph = False,
            dynamic = False,
            **{k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")},
        ),
    )
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    monkeypatch.setattr(config, name, 1)
    monkeypatch.setattr(M, "_mark_seq_dynamic", lambda *a, **k: None)
    monkeypatch.setattr(M, "_mark_batch_dynamic", lambda *a, **k: None)
    torch._dynamo.reset()
    cls = _toy_class()
    cls.__name__ = cls.__qualname__ = "LimitDecoderLayer"
    M._wrap(cls, {})
    layer = cls().train()
    for length in (4, 5, 6, 7):
        x = torch.randn(2, length, 8, requires_grad = True)
        layer(x).sum().backward()
    torch._dynamo.reset()
    stats = M.get_block_compile_stats()["LimitDecoderLayer"]
    assert stats["recompile_limit"] >= 1 and stats["compiled"] == 1, stats
    out = capsys.readouterr().out
    assert out.count("Warning: LimitDecoderLayer block compile hit the Dynamo") == 1, out


def test_recompile_limit_reached_mid_step_keeps_the_recompute_on_the_forward_graph(monkeypatch):
    # Layers past the limit run eager, forward and recompute alike; a recompute on another graph raises CheckpointError.
    # The backward runs in a thread of its own, as CUDA's does.
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT", "2")
    M = _load()
    real_compile, graphs = torch.compile, []

    def backend(gm, inputs):
        from torch._dynamo.backends.debugging import aot_eager_decomp_partition
        graphs.append(gm)
        return aot_eager_decomp_partition(gm, inputs)

    def compile(fn, **kwargs):
        kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
        return real_compile(fn, backend = backend, **kept)

    monkeypatch.setattr(torch, "compile", compile)
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    monkeypatch.setattr(config, name, 2)

    class LimitStepDecoderLayer(torch.nn.Module):
        def __init__(self, power):
            super().__init__()
            self.power, self.up, self.down = power, torch.nn.Linear(8, 16), torch.nn.Linear(16, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            up = self.up(hidden_states)
            # A string: Dynamo makes an integer that differs by layer dynamic instead of compiling again.
            return hidden_states + self.down(torch.tanh(up) * up.sigmoid() ** int(self.power))

    original = LimitStepDecoderLayer.forward
    torch._dynamo.reset()
    M._wrap(LimitStepDecoderLayer, {})
    layers = [LimitStepDecoderLayer(power).train() for power in "23452345"]
    errors = []

    def backward(loss):
        try:
            loss.backward()
        except Exception as e:
            errors.append(e)

    try:
        for length in (5, 7, 9):
            x = torch.randn(2, length, 8, requires_grad = True)
            h = x
            for layer in layers:
                layer.zero_grad()
                h = checkpoint(layer, h, use_reentrant = False)
            thread = threading.Thread(target = backward, args = (h.square().sum(),))
            thread.start()
            thread.join()
            assert not errors
            ref = x_ref = x.detach().requires_grad_()
            for layer in layers:
                ref = original(layer, ref)
            grad = torch.autograd.grad(ref.square().sum(), [x_ref, layers[3].up.weight])
            torch.testing.assert_close(x.grad, grad[0])
            torch.testing.assert_close(layers[3].up.weight.grad, grad[1])
    finally:
        torch._dynamo.reset()
    assert M.get_block_compile_stats()["LimitStepDecoderLayer"]["recompile_limit"] >= 1
    assert len(graphs) == 2


def test_recompile_limit_in_a_frame_inside_the_block_is_counted(capsys):
    """A function the block calls after a graph break is its own Dynamo frame: its limit hit still makes
    that block run eager, so it counts for the running block."""
    M = _load()
    M.reset_block_compile_stats()
    M._RUNNING_BLOCK[0] = "InnerLimitDecoderLayer"
    try:
        M._note_recompile_limit(
            test_recompile_limit_in_a_frame_inside_the_block_is_counted.__code__, "recompile_limit"
        )
    finally:
        M._RUNNING_BLOCK[0] = None
    M._note_recompile_limit(
        test_recompile_limit_in_a_frame_inside_the_block_is_counted.__code__, "recompile_limit"
    )
    stats = M.get_block_compile_stats()
    assert stats["InnerLimitDecoderLayer"]["recompile_limit"] == 1, stats
    assert "Warning: InnerLimitDecoderLayer block compile hit the Dynamo" in capsys.readouterr().out
    M.reset_block_compile_stats()


def test_failed_recompile_is_counted_and_warned_once(monkeypatch, capsys):
    M = _load()
    real_compile = torch.compile
    compiles = []

    def flaky_backend(gm, example_inputs):
        compiles.append(len(compiles))
        if len(compiles) > 1:
            raise RuntimeError("CantSplit: recompile failed")
        return gm.forward

    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(
            fn, backend = flaky_backend, fullgraph = False, dynamic = False
        ),
    )
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", True)
    monkeypatch.setattr(M, "_mark_seq_dynamic", lambda *a, **k: None)
    monkeypatch.setattr(M, "_mark_batch_dynamic", lambda *a, **k: None)
    torch._dynamo.reset()
    cls = _toy_class()
    cls.__name__ = cls.__qualname__ = "FlakyDecoderLayer"
    stock = cls.forward
    M._wrap(cls, {})
    layer = cls().train()
    try:
        for length in (4, 5, 6):
            x = torch.randn(2, length, 8, requires_grad = True)
            out = layer(x)
            torch.testing.assert_close(out, stock(layer, x))
            out.sum().backward()
    finally:
        torch._dynamo.reset()
    assert len(compiles) > 1
    stats = M.get_block_compile_stats()["FlakyDecoderLayer"]
    assert stats["compiled"] == 1 and stats["compile_error"] >= 1, stats
    assert stats["causes"].get("RuntimeError: CantSplit: recompile failed", 0) >= 1, stats
    printed = capsys.readouterr().out
    assert printed.count("Warning: FlakyDecoderLayer block failed to recompile") == 1, printed
    M._note_suppressed_error(RuntimeError("elsewhere"))
    assert (
        M.get_block_compile_stats()["FlakyDecoderLayer"]["compile_error"] == stats["compile_error"]
    )


def test_dense_failure_does_not_demote_moe_layers_of_the_same_class(monkeypatch):
    M = _load()
    tried = []

    class DenseMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    class SparseMoeBlock(DenseMLP):
        pass

    def fake_compile(fn, **kwargs):
        def compiled(self, *args, **kw):
            tried.append(type(self.mlp).__name__)
            if isinstance(self.mlp, SparseMoeBlock):
                return fn(self, *args, **kw)
            raise _Boom("dense lowering failed")

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class MixedDecoderLayer(torch.nn.Module):
        def __init__(self, moe):
            super().__init__()
            self.mlp = SparseMoeBlock() if moe else DenseMLP()

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return self.mlp(hidden_states) + hidden_states

    M._wrap(MixedDecoderLayer, {})
    dense, moe = MixedDecoderLayer(False).train(), MixedDecoderLayer(True).train()
    x = torch.randn(2, 4, 8, requires_grad = True)
    dense(x).sum().backward()
    moe(x).sum().backward()
    assert dense._unsloth_block_mode == M._OFF
    assert "SparseMoeBlock" in tried and moe._unsloth_block_mode != M._OFF
    stats = M.get_block_compile_stats()["MixedDecoderLayer"]
    assert stats["compiled"] == 1 and stats["fallback"] == 1


@pytest.mark.parametrize(
    "fullgraph, suppress",
    [(True, False), (False, False), (False, True)],
    ids = ["fullgraph", "default", "suppress_errors"],
)
def test_outer_compile_owns_the_block(monkeypatch, fullgraph, suppress):
    """Enclosing compile: no maybe_mark_dynamic or nested compile, one graph, stock output and grads."""
    from torch._dynamo.utils import counters

    M = _load()
    real_compile = torch.compile
    inner = []

    def eager_compile(fn, **kwargs):
        compiled = real_compile(fn, backend = "eager", fullgraph = False, dynamic = None)

        def call(*args, **kw):
            inner.append(1)
            return compiled(*args, **kw)

        return call

    monkeypatch.setattr(torch, "compile", eager_compile)
    cls = _toy_class()
    original = cls.forward
    M._wrap(cls, {})
    monkeypatch.setattr(torch, "compile", real_compile)
    torch.manual_seed(0)
    layer = cls().train()
    x = torch.randn(2, 4, 8)

    xr = x.clone().requires_grad_()
    original(layer, xr).sum().backward()
    want = [xr.grad] + [p.grad.clone() for p in layer.parameters()]
    layer.zero_grad(set_to_none = True)

    torch._dynamo.reset()
    counters.clear()
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", suppress)
    outer = torch.compile(layer, backend = "aot_eager", fullgraph = fullgraph)
    xc = x.clone().requires_grad_()
    outer(xc).sum().backward()
    got = [xc.grad] + [p.grad for p in layer.parameters()]
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w)
    assert inner == []
    assert dict(counters["graph_break"]) == {}
    assert counters["stats"]["unique_graphs"] == 1
    torch._dynamo.reset()

    layer(x.clone().requires_grad_()).sum().backward()
    assert inner


@pytest.mark.parametrize("fullgraph", [True, False], ids = ["fullgraph", "default"])
def test_compiled_region_flag_only_in_own_block(monkeypatch, fullgraph):
    """_IN_COMPILED_REGION marks Unsloth's own block compile (a graph break is legal there), not the block
    traced inside a user's compile, which also sets _IN_BLOCK (unsloth_zoo's sparse flex reads it)."""
    M = _load()
    real_compile = torch.compile

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states):
            # Flags read where the zoo reads them: inside the traced layer.
            in_block = float(M._IN_BLOCK[0] != M._OFF)
            region = float(M._IN_COMPILED_REGION[0])
            return self.proj(hidden_states) + in_block + 10 * region

    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = "eager", fullgraph = False, dynamic = None),
    )
    original = ToyDecoderLayer.forward
    M._wrap(ToyDecoderLayer, {})
    monkeypatch.setattr(torch, "compile", real_compile)
    torch.manual_seed(0)
    layer = ToyDecoderLayer().train()
    x = torch.randn(2, 4, 8)
    stock = original(layer, x).detach()

    torch._dynamo.reset()
    torch.testing.assert_close(layer(x).detach(), stock + 11)  # Unsloth's block: both flags
    torch._dynamo.reset()
    outer = torch.compile(layer, backend = "eager", fullgraph = fullgraph)
    torch.testing.assert_close(outer(x).detach(), stock + 1)  # user's compile: _IN_BLOCK only
    torch._dynamo.reset()
    assert M._IN_BLOCK[0] == M._OFF and M._IN_COMPILED_REGION[0] is False


def _install_blocks(M, model, monkeypatch):
    """patch_block_compile on CPU with an eager inner compile, restored at teardown."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    for cls in {type(m) for m in model.modules()}:
        for key, value in list(cls.__dict__.items()):
            if callable(value):
                monkeypatch.setattr(cls, key, value)
    for key in ("sdpa", "flex_attention"):
        if key in ALL_ATTENTION_FUNCTIONS:
            monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, key, ALL_ATTENTION_FUNCTIONS[key])
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    monkeypatch.setattr(config, name, getattr(config, name))
    real_compile = torch.compile
    inner = []

    def eager_compile(fn, **kwargs):
        compiled = real_compile(fn, backend = "eager", fullgraph = False, dynamic = None)

        def call(*args, **kw):
            inner.append(1)
            return compiled(*args, **kw)

        return call

    real_available = torch.cuda.is_available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # the install gate only
    monkeypatch.setattr(torch, "compile", eager_compile)
    assert M.patch_block_compile(model)
    monkeypatch.setattr(torch, "compile", real_compile)
    monkeypatch.setattr(torch.cuda, "is_available", real_available)
    return inner


@pytest.mark.parametrize("fp8_first", [False, True])
def test_fp8_precision_options_are_per_instance_and_reused(monkeypatch, fp8_first):
    import copy

    # The per-instance FP8 region only exists when the class region elides casts (opted out).
    monkeypatch.setenv("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS", "0")
    M = _load()

    class PrecisionDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    plain, fp8 = PrecisionDecoderLayer(), PrecisionDecoderLayer()
    fp8.proj._unsloth_fp8_lora = object()
    options = []

    def compile(fn, **kwargs):
        precision = kwargs["options"].get("emulate_precision_casts", False)
        options.append(precision)

        def run(*args, **kw):
            return fn(*args, **kw) + int(precision)

        return run

    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_layers", lambda model: [(model, True)])
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)
    original = PrecisionDecoderLayer.forward
    for layer in (fp8, plain) if fp8_first else (plain, fp8):
        M.patch_block_compile(layer)
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(plain(x), original(plain, x))
    torch.testing.assert_close(fp8(x), original(fp8, x) + 1)
    assert "forward" not in plain.__dict__
    assert not M._COMPILE_OPTIONS.get("emulate_precision_casts", False)
    assert options == [False, True]
    forward = fp8.forward
    M.patch_block_compile(fp8)
    assert fp8.forward is forward and options == [False, True]
    twin = copy.deepcopy(fp8)
    assert twin.forward.__self__ is twin
    torch.testing.assert_close(twin(x), original(twin, x) + 1)
    fp8.eval()
    torch.testing.assert_close(fp8(x), original(fp8, x))


def test_fp8_layers_share_the_class_region_when_it_keeps_casts(monkeypatch):
    import torch._inductor.config as inductor_config

    if not hasattr(inductor_config, "emulate_precision_casts"):
        pytest.skip("torch without emulate_precision_casts")
    monkeypatch.delenv("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS", raising = False)
    M = _load()

    class CastsDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    plain, fp8 = CastsDecoderLayer(), CastsDecoderLayer()
    fp8.proj._unsloth_fp8_lora = object()
    options = []

    def compile(fn, **kwargs):
        options.append(kwargs["options"].get("emulate_precision_casts", False))
        return fn

    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_layers", lambda model: [(model, True)])
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)
    for layer in (fp8, plain):
        M.patch_block_compile(layer)
    assert M._COMPILE_OPTIONS["emulate_precision_casts"] is True
    assert options == [True]
    assert "forward" not in fp8.__dict__ and "forward" not in plain.__dict__


def _outer_loss(
    model,
    ids,
    fullgraph,
    backend = "aot_eager",
):
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    model.zero_grad(set_to_none = True)
    loss = torch.compile(model, backend = backend, fullgraph = fullgraph)(
        input_ids = ids, labels = ids, use_cache = False
    ).loss
    loss.backward()
    return loss.detach(), dict(counters["graph_break"]), counters["stats"]["unique_graphs"]


def _stock_modeling(monkeypatch, name):
    """Reload stock modeling classes: zoo patches swap Qwen MoE experts for a compiler-disabled loop."""
    import importlib

    module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
    saved = dict(module.__dict__)
    importlib.reload(module)

    def restore():
        module.__dict__.clear()
        module.__dict__.update(saved)

    return module, restore


def _tiny_qwen3_moe(request, monkeypatch):
    from transformers import AutoModelForCausalLM

    _, restore = _stock_modeling(monkeypatch, "qwen3_moe")
    request.addfinalizer(restore)
    try:
        # batched_mm: the stock grouped_mm / eager expert loops break on their own (data dependent).
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            dtype = torch.float32,
            experts_implementation = "batched_mm",
        )
    except Exception as e:  # offline without the cached repo
        pytest.skip(f"tiny Qwen3-MoE unavailable: {e}")
    return model.train()


@pytest.mark.parametrize("fullgraph", [True, False], ids = ["fullgraph", "default"])
def test_outer_compile_traces_decode_aware_moe(request, monkeypatch, fullgraph):
    """Qwen3-MoE sparse block is disable_unless_decode: an enclosing compile needs the same flag."""
    import unsloth_zoo.temporary_patches.utils as zoo_utils

    M = _load()
    torch.manual_seed(0)
    model = _tiny_qwen3_moe(request, monkeypatch)
    ids = torch.randint(0, 100, (2, 8))
    want = model(input_ids = ids, labels = ids, use_cache = False).loss.detach()
    block = type(model.model.layers[0].mlp)
    monkeypatch.setattr(
        block,
        "forward",
        zoo_utils.torch_compiler_disable_unless_decode(recursive = True)(block.forward),
    )
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    inner = _install_blocks(M, model, monkeypatch)
    assert not any(l.__dict__.get("_unsloth_block_moe_may_move") for l in model.model.layers)
    loss, breaks, graphs = _outer_loss(model, ids, fullgraph)
    torch.testing.assert_close(loss, want)
    assert breaks == {} and graphs == 1 and inner == []
    assert zoo_utils.UNSLOTH_DECODE_COMPILE[0] is False and M._IN_BLOCK[0] == M._OFF
    torch._dynamo.reset()


def test_outer_compile_keeps_selective_experts_eager(request, monkeypatch):
    """Selective dequant under an enclosing compile still moves 4-bit experts out (one break)."""
    M = _load()
    torch.manual_seed(0)
    model = _tiny_qwen3_moe(request, monkeypatch)
    ids = torch.randint(0, 100, (2, 8))
    want = model(input_ids = ids, labels = ids, use_cache = False).loss.detach()

    class Params4bit(torch.nn.Parameter):
        pass

    experts_cls = type(model.model.layers[0].mlp.experts)
    for layer in model.model.layers:
        experts = layer.mlp.experts
        experts._parameters["gate_up_proj"] = Params4bit(experts.gate_up_proj.data)
    seen = []
    original = experts_cls.forward

    def spy(self, *args, **kwargs):
        seen.append(torch.compiler.is_compiling())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(experts_cls, "forward", spy)
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    inner = _install_blocks(M, model, monkeypatch)
    loss, breaks, _ = _outer_loss(model, ids, fullgraph = False)
    torch.testing.assert_close(loss, want)
    assert seen and not any(seen) and inner == []
    assert all(l.__dict__["_unsloth_block_moe_done"] for l in model.model.layers)
    assert all(getattr(l.mlp.experts, "_unsloth_block_outside", False) for l in model.model.layers)
    assert all(l.__dict__.get("_unsloth_block_moe_may_move") for l in model.model.layers)
    torch._dynamo.reset()


def _fla_present():
    import importlib.util
    import sys

    if sys.modules.get("fla") is not None:
        return True
    try:
        return importlib.util.find_spec("fla") is not None
    except (ImportError, ValueError):
        return False


def test_outer_compile_prepares_gdn_eagerly(request, monkeypatch):
    """GDN first reached under an enclosing compile runs _prepare_gdn eagerly; later traces stay whole."""
    from transformers import AutoModelForCausalLM

    M = _load()
    _, restore = _stock_modeling(monkeypatch, "qwen3_next")
    request.addfinalizer(restore)
    torch.manual_seed(0)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/tiny-random-Qwen3NextForCausalLM",
            dtype = torch.float32,
            experts_implementation = "batched_mm",
        ).train()
    except Exception as e:
        pytest.skip(f"tiny Qwen3-Next unavailable: {e}")
    if _fla_present():
        # The stock GDN op then resolves to fla (installed or vendored), which is compiler-disabled.
        pytest.skip("stock GDN op resolves to fla")
    ids = torch.randint(0, 100, (2, 8))
    want = model(input_ids = ids, labels = ids, use_cache = False).loss.detach()
    calls = []
    prepare = M._prepare_gdn

    def spy(layer, hidden_states):
        calls.append(torch.compiler.is_compiling())
        return prepare(layer, hidden_states)

    monkeypatch.setattr(M, "_prepare_gdn", spy)
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    inner = _install_blocks(M, model, monkeypatch)
    assert any(hasattr(l, "linear_attn") for l in model.model.layers)
    assert M._GDN_OP[0] is None
    # backend "eager": stock Qwen3-Next fails aot_eager on CPU with or without blocks (a GDN view).
    loss, _, _ = _outer_loss(model, ids, fullgraph = False, backend = "eager")
    torch.testing.assert_close(loss, want)
    assert calls == [False] and M._GDN_OP[0] is not None and inner == []
    loss, breaks, graphs = _outer_loss(model, ids, fullgraph = True, backend = "eager")
    torch.testing.assert_close(loss, want)
    assert breaks == {} and graphs == 1 and calls == [False]
    torch._dynamo.reset()


def test_stop_recomputation_does_not_demote(monkeypatch):
    """#14063: checkpoint early-stop is control flow; demoting on it raised CheckpointError."""
    from torch.utils.checkpoint import _StopRecomputationError

    M = _load()

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise _StopRecomputationError()

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    with pytest.raises(_StopRecomputationError):
        layer(torch.randn(2, 4, 8, requires_grad = True))
    assert layer._unsloth_block_mode == M._FIRST_MODE
    assert layer.__dict__.get("_unsloth_block_checked", 0) == 0


def test_checkpoint_error_does_not_demote(monkeypatch):
    """A forward / recompute mismatch must surface, not rerun the block in a lower mode."""
    from torch.utils.checkpoint import CheckpointError

    M = _load()

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise CheckpointError(
                "A different number of tensors was saved during the original forward and recomputation."
            )

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    with pytest.raises(CheckpointError):
        layer(torch.randn(2, 4, 8, requires_grad = True))
    assert layer._unsloth_block_mode == M._FIRST_MODE
    assert layer.__dict__.get("_unsloth_block_checked", 0) == 0


def test_cache_calls_keep_the_stock_forward(monkeypatch):
    from transformers.cache_utils import DynamicCache

    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class CacheLayerDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            past_key_value = None,
            **kwargs,
        ):
            return self.proj(hidden_states)

    M._wrap(CacheLayerDecoderLayer, {})
    layer = CacheLayerDecoderLayer()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        layer(x, past_key_value = DynamicCache())
        layer(x, DynamicCache())
        layer(x, past_key_values = DynamicCache())
    assert calls == []
    with torch.no_grad():
        layer(x)
    assert calls  # no cache: compiled


@pytest.mark.parametrize("key", ["packed_seq_lengths", "prefix_seg_info"])
def test_unsloth_host_metadata_calls_keep_the_stock_forward(monkeypatch, key):
    """Host-read packed lengths / PrefixGrouper tables recompiled a block at every new length."""
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class UnslothDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    UnslothDecoderLayer.forward.__module__ = "unsloth.models.llama"
    M._wrap(UnslothDecoderLayer, {})
    layer = UnslothDecoderLayer()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        layer(x, **{key: object()})
    assert calls == []
    with torch.no_grad():
        layer(x, **{key: None})
    assert calls  # no host metadata: compiled


def test_prefix_grouper_table_keeps_the_stock_forward_on_transformers_layers(monkeypatch):
    """prefix_grouper_hf passes the table through transformers-native layers too (Qwen3-MoE)."""
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class Qwen3MoeDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    Qwen3MoeDecoderLayer.forward.__module__ = "transformers.models.qwen3_moe.modeling_qwen3_moe"
    M._wrap(Qwen3MoeDecoderLayer, {})
    layer = Qwen3MoeDecoderLayer().train()
    x = torch.randn(1, 4, 8)
    layer(x, prefix_seg_info = object())
    assert calls == []
    layer(x, prefix_seg_info = None)
    assert calls  # no table: compiled


def test_packed_stock_forward_says_blocks_run_uncompiled(monkeypatch, capsys):
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)

    class PackedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    PackedDecoderLayer.forward.__module__ = "unsloth.models.llama"
    M._wrap(PackedDecoderLayer, {})
    layer = PackedDecoderLayer().train()
    x = torch.randn(1, 4, 8)
    layer(x)
    layer(x, packed_seq_lengths = None)
    assert "uncompiled" not in capsys.readouterr().out
    layer(x, packed_seq_lengths = torch.tensor([2, 2]))
    layer(x, packed_seq_lengths = torch.tensor([1, 3]))
    out = capsys.readouterr().out
    assert out.count("packed / padding-free rows run each transformer block uncompiled") == 1


def test_compiled_block_flags_packed_attention(monkeypatch):
    """hf_packed_attention runs packed rows outside the graph only while a block's compiled call
    runs: set there, restored after, never on the stock forward."""
    M = _load()
    packed_mod = types.ModuleType(M._PACKED_MODULE)
    packed_mod.IN_COMPILED_BLOCK = [False]
    monkeypatch.setitem(sys.modules, M._PACKED_MODULE, packed_mod)
    seen = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            seen.append(packed_mod.IN_COMPILED_BLOCK[0])
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        layer(x)
    assert seen and all(seen)
    assert packed_mod.IN_COMPILED_BLOCK == [False]
    seen.clear()
    layer.eval()(x)  # stock forward
    assert seen == [] and packed_mod.IN_COMPILED_BLOCK == [False]
    # Without the module (never imported) the block still runs.
    monkeypatch.delitem(sys.modules, M._PACKED_MODULE)
    layer.train()
    with torch.no_grad():
        layer(x)
    assert M._NO_PACKED == [False]


def test_gemma4_band_fast_path_in_blocks(monkeypatch):
    M = _load()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    scans, routed, plain_calls = [], [], []
    band = types.ModuleType("fake_banded_attention")
    band._mask_is_plain_band = lambda mask, S, w: scans.append((S, w)) or True
    zoo = types.ModuleType("fake_flash_sliding")

    def plain(module, q, k, v, mask, **kw):
        plain_calls.append(mask)
        return "plain", None

    def router(module, q, k, v, mask, **kw):
        routed.append(mask)
        return "router", None

    router._unsloth_gemma4_flash = True
    router.__module__ = zoo.__name__
    zoo._ORIG_SDPA = [plain]
    monkeypatch.setitem(sys.modules, band.__name__, band)
    monkeypatch.setitem(sys.modules, zoo.__name__, zoo)
    monkeypatch.setattr(M, "_BAND_MODULE", band.__name__)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", router)
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    assert wrapped is not router
    # Carries zoo's marker, so zoo's patch on a later model load does not wrap it again
    # with it as the fallback (that loop recursed forever).
    assert wrapped._unsloth_gemma4_flash
    M._gemma4_router_hook()
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is wrapped

    class Gemma4TextAttention(torch.nn.Module):
        is_sliding, sliding_window, is_causal = True, 64, True

    layer = torch.nn.Module()
    layer.self_attn = attn = Gemma4TextAttention()
    short, long = torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 96, 96)
    M._precheck_band(layer, 32, (), {"attention_mask": short})
    M._precheck_band(layer, 96, (long,), {})
    assert scans == [(32, 64)]  # longer than the window: never scanned
    assert (short._unsloth_block_band, long._unsloth_block_band) == (True, False)

    q = torch.randn(1, 2, 32, 16)
    assert wrapped(attn, q, q, q, short)[0] == "router"  # eager: the stock router
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M._IN_BLOCK[0] = M._FULL
    try:
        out, _ = wrapped(attn, q, q, q, short, scaling = 0.25)
        want = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal = True, scale = 0.25)
        torch.testing.assert_close(out, want.transpose(1, 2))
        ql = torch.randn(1, 2, 96, 16)
        assert wrapped(attn, ql, ql, ql, long)[0] == "plain"
    finally:
        M._IN_BLOCK[0] = M._OFF
    assert routed == [short] and plain_calls == [long]


def _fake_gemma4_router_stack(M, monkeypatch, scans):
    """zoo's gemma-4 router wrapped by another router from a module without _ORIG_SDPA (unsloth's
    head_dim 512 kernel is installed on top at load, before the block hook runs)."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    band = types.ModuleType("fake_banded_attention_2")
    band._mask_is_plain_band = lambda mask, S, w: scans.append((S, w)) or bool(
        getattr(mask, "_ok", True)
    )
    zoo = types.ModuleType("fake_flash_sliding_2")
    top_mod = types.ModuleType("fake_large_head_2")
    calls = {"plain": [], "top": []}

    def plain(module, q, k, v, mask, **kw):
        calls["plain"].append(mask)
        return "plain", None

    def top(module, q, k, v, mask, **kw):
        calls["top"].append(mask)
        return "top", None

    top._unsloth_gemma4_flash = True  # forwarded sentinels, like the real wrappers do
    top.__module__ = top_mod.__name__
    zoo._ORIG_SDPA = [plain]
    for mod in (band, zoo, top_mod):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(M, "_BAND_MODULE", band.__name__)
    monkeypatch.setattr(M, "_FLASH_MODULE", zoo.__name__)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", top)
    return calls, top


def test_gemma4_hook_installs_beneath_a_wrapping_router(monkeypatch):
    M = _load()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    scans = []
    calls, top = _fake_gemma4_router_stack(M, monkeypatch, scans)
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    assert wrapped is not top and wrapped._unsloth_block_band and M._BAND_CHECK[0] is not None


def test_gemma4_global_layer_mask_gets_a_causal_verdict(monkeypatch):
    M = _load()
    scans = []
    _fake_gemma4_router_stack(M, monkeypatch, scans)
    M._gemma4_router_hook()

    class Gemma4TextAttention(torch.nn.Module):
        is_sliding, sliding_window, head_dim = False, None, 512

    layer = torch.nn.Module()
    layer.self_attn = Gemma4TextAttention()
    plain_causal, padded = torch.zeros(1, 1, 96, 96), torch.zeros(1, 1, 96, 96)
    padded._ok = False
    M._precheck_band(layer, 96, (plain_causal,), {})
    M._precheck_band(layer, 96, (), {"attention_mask": padded})
    assert scans == [(96, 96), (96, 96)]
    assert plain_causal._unsloth_plain_causal is True and padded._unsloth_plain_causal is False
    assert plain_causal._unsloth_block_long_band is False


def test_global_interval_mask_passes_current_bounds_into_one_graph(monkeypatch):
    mod = _load()

    class Gemma4TextAttention:
        head_dim, is_sliding, is_causal = 512, False, True

    layer = types.SimpleNamespace(self_attn = Gemma4TextAttention())
    hidden = torch.zeros(2, 12, 8)
    rebuilt = torch.ones(2, 1, 12, 12, dtype = torch.bool).tril()
    setattr(rebuilt, mod._PLAIN_CAUSAL_ATTR, False)
    setattr(rebuilt, mod._MATERIALISED_ATTR, True)
    mask = torch.ones(2, 1, 12, 12, dtype = torch.bool).tril()
    setattr(mask, mod._PLAIN_CAUSAL_ATTR, False)
    kwargs = {"attention_mask": mask}
    kernel = types.SimpleNamespace(
        _PATCHED = [True],
        _enabled = lambda: True,
        _SELF_CHECK = {("cpu", hidden.dtype): True},
        _is_capturing = lambda device: False,
        intervals_from_mask = lambda mask, batch, length, _rows: (
            torch.zeros(batch, length, dtype = torch.int32),
            mask[:, 0].sum(-1, dtype = torch.int32) - 1,
        ),
        _dense_intervals = lambda batch, length, causal, device: (
            torch.zeros(batch, length, dtype = torch.int32),
            torch.arange(length, dtype = torch.int32).expand(batch, length).contiguous(),
        ),
    )
    monkeypatch.setitem(sys.modules, mod._LH_MODULE, kernel)
    # A rebuilt (unpadded) mask takes causal bounds only once a real mask of the layer had intervals.
    assert (
        mod._global_interval_mask(layer, hidden, {"attention_mask": rebuilt})["attention_mask"]
        is rebuilt
    )
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    read_bounds = torch.compile(
        lambda view: view._unsloth_block_intervals[1] + 1, backend = counter, fullgraph = True
    )
    for valid in (10, 7):
        mask[1, :, :, valid:] = False
        prepared = mod._global_interval_mask(layer, hidden, kwargs)["attention_mask"]
        assert prepared.data_ptr() == mask.data_ptr()
        assert not hasattr(mask, "_unsloth_block_intervals")
        torch.testing.assert_close(read_bounds(prepared), mask[:, 0].sum(-1, dtype = torch.int32))
    assert counter.frame_count == 1
    prepared = mod._global_interval_mask(layer, hidden, {"attention_mask": rebuilt})[
        "attention_mask"
    ]
    torch.testing.assert_close(
        read_bounds(prepared), torch.arange(1, 13).expand(2, 12).to(torch.int32)
    )
    assert counter.frame_count == 1
    packed = {**kwargs, "packed_seq_lengths": torch.tensor([6, 6])}
    assert mod._global_interval_mask(layer, hidden, packed) is packed
    # The router is not installed, or the layer does not run SDPA: no scan, the caller's kwargs as is.
    monkeypatch.setattr(kernel, "_PATCHED", [False])
    assert mod._global_interval_mask(layer, hidden, kwargs) is kwargs
    monkeypatch.setattr(kernel, "_PATCHED", [True])
    layer.self_attn.config = types.SimpleNamespace(_attn_implementation = "eager")
    assert mod._global_interval_mask(layer, hidden, kwargs) is kwargs
    del layer.self_attn.config
    monkeypatch.setattr(kernel, "intervals_from_mask", lambda *args, **kwargs: None)
    assert mod._global_interval_mask(layer, hidden, kwargs) is kwargs
    assert (
        mod._global_interval_mask(layer, hidden, {"attention_mask": rebuilt})["attention_mask"]
        is rebuilt
    )


def _sliding_layer(window = 64, head_dim = 256):
    class Gemma4TextAttention(torch.nn.Module):
        is_sliding, sliding_window, is_causal, training = True, window, True, True

    attn = Gemma4TextAttention()
    attn.head_dim = head_dim
    layer = torch.nn.Module()
    layer.self_attn = attn
    return layer, attn


def test_gemma4_long_band_verdict_needs_the_kernel(monkeypatch):
    M = _load()
    scans = []
    _fake_gemma4_router_stack(M, monkeypatch, scans)
    M._gemma4_router_hook()
    layer, _ = _sliding_layer()
    hidden = torch.zeros(1, 96, 8, dtype = torch.bfloat16)
    ready = []
    monkeypatch.setattr(M, "_band_kernel_ready", lambda layer, h: ready.append(h) or True)
    long = torch.zeros(1, 1, 96, 96)
    M._precheck_band(layer, 96, (long,), {}, hidden)
    assert scans == [(96, 64)] and long._unsloth_block_long_band is True
    assert long._unsloth_block_band is False and long._unsloth_plain_causal is False
    monkeypatch.setattr(M, "_band_kernel_ready", lambda layer, h: False)
    other = torch.zeros(1, 1, 96, 96)
    M._precheck_band(layer, 96, (other,), {}, hidden)
    assert other._unsloth_block_long_band is False and scans == [(96, 64)]
    # Within the window the existing is_causal route decides; no long-band scan.
    short = torch.zeros(1, 1, 32, 32)
    M._precheck_band(layer, 32, (short,), {}, hidden)
    assert short._unsloth_block_long_band is False and short._unsloth_block_band is True


def test_gemma4_band_kernel_kill_switch(monkeypatch):
    M = _load()
    layer, _ = _sliding_layer()
    monkeypatch.setenv("UNSLOTH_BLOCK_SLIDING_KERNEL", "0")
    assert M._band_kernel_ready(layer, torch.zeros(1, 4, 8)) is False
    monkeypatch.delenv("UNSLOTH_BLOCK_SLIDING_KERNEL")
    assert M._band_kernel_ready(layer, torch.zeros(1, 4, 8)) is False  # CPU tensor


def test_gemma4_long_band_routes_to_the_interval_kernel(monkeypatch):
    M = _load()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    scans = []
    calls, _ = _fake_gemma4_router_stack(M, monkeypatch, scans)
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    _, attn = _sliding_layer(window = 16, head_dim = 32)
    kernel = []
    monkeypatch.setattr(
        M,
        "_band_kernel_attention",
        lambda q, k, v, w, s: kernel.append((q.shape, w, s)) or "kernel",
    )
    monkeypatch.setattr(M, "_band_kernel_checked", lambda q: True)
    q = torch.randn(1, 4, 48, 32, dtype = torch.bfloat16)
    kv = torch.randn(1, 2, 48, 32, dtype = torch.bfloat16)
    mask = torch.zeros(1, 1, 48, 48)
    mask._unsloth_block_long_band = True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M._IN_BLOCK[0] = M._FULL
    try:
        assert wrapped(attn, q, kv, kv, mask, scaling = 1.0)[0] == "kernel"
        assert kernel == [(q.shape, 16, 1.0)]
        mask._unsloth_block_long_band = False
        assert wrapped(attn, q, kv, kv, mask, scaling = 1.0)[0] == "plain"
        mask._unsloth_block_long_band = True
        assert (
            wrapped(attn, q, kv, kv, mask, dropout = 0.1, scaling = 1.0)[0] == "plain"
        )  # training dropout
        assert wrapped(attn, q.float(), kv.float(), kv.float(), mask, scaling = 1.0)[0] == "plain"
    finally:
        M._IN_BLOCK[0] = M._OFF
    assert len(kernel) == 1 and len(calls["plain"]) == 3


def _window_mask(
    length,
    window,
    *real,
    own_key = True,
):
    i = torch.arange(length)
    band = (i <= i[:, None]) & (i > i[:, None] - window)
    mask = torch.stack([band & (i >= start) & (i < end) for start, end in real])[:, None]
    if not own_key:
        return mask
    from unsloth.import_fixes import _unmask_rows_attending_to_nothing

    return _unmask_rows_attending_to_nothing(mask, q_offset = 0, kv_offset = 0)


@pytest.mark.parametrize("own_key", [True, False])
def test_padded_segments_of_every_padding_side(own_key):
    M = _load()
    for length in (6, 8, 20, 40):
        full, right, left = (0, length), (0, length - 2), (3, length)
        for rows, cuts in (
            ((full, right), []),
            ((right, right), []),
            ((full, (0, 1)), []),
            (((0, 2), (0, 3)), []),
            ((left, full), [3]),
            ((left, (1, length)), [3, length + 1]),
            (((length - 1, length), (length - 2, length)), [length - 1, 2 * length - 2]),
            (((2, length - 1), right), [2]),
        ):
            mask = _window_mask(length, 8, *rows, own_key = own_key)
            got = M._padded_segments(mask, 8, _rows = 5)
            assert got is not None, (length, rows)
            assert got.dtype == torch.int32
            assert got.tolist() == sorted([0, length, 2 * length, *cuts])


def test_padded_segments_read_the_masks_a_gpu_import_leaves(monkeypatch):
    import inspect
    from transformers import Gemma3TextConfig, masking_utils
    from unsloth import import_fixes

    M = _load()
    flag, registry = import_fixes._SDPA_MASK_PATCH_FLAG, masking_utils.ALL_MASK_ATTENTION_FUNCTIONS
    stock = getattr(masking_utils.sdpa_mask, "__wrapped__", masking_utils.sdpa_mask)
    monkeypatch.setattr(masking_utils, "sdpa_mask", stock)
    monkeypatch.setattr(masking_utils, flag, False, raising = False)
    before = registry["sdpa"]
    try:
        import_fixes.fix_transformers_fully_masked_rows()
        assert getattr(masking_utils.sdpa_mask, flag, False) is True
        config = Gemma3TextConfig(sliding_window = 8, num_hidden_layers = 1)
        config._attn_implementation = "sdpa"
        build = masking_utils.create_sliding_window_causal_mask
        names = inspect.signature(build).parameters
        own_keys = 0
        for length, rows, cuts in (
            (40, ((0, 40), (0, 2)), []),
            (40, ((0, 40), (0, 33)), []),
            (12, ((0, 1), (0, 12)), []),
            (40, ((37, 40), (0, 40)), [37]),
            (6, ((3, 6), (1, 6)), [3, 7]),
        ):
            i = torch.arange(length)
            seen = torch.stack([((i >= start) & (i < end)).long() for start, end in rows])
            kwargs = {"config": config, "attention_mask": seen, "past_key_values": None}
            kwargs["inputs_embeds" if "inputs_embeds" in names else "input_embeds"] = torch.zeros(
                2, length, 8
            )
            if "cache_position" in names:
                kwargs["cache_position"] = i
            if "position_ids" in names:
                kwargs["position_ids"] = None
            mask = build(**kwargs)
            own_keys += int((mask.diagonal(dim1 = -2, dim2 = -1)[:, 0] & (seen == 0)).sum())
            got = M._padded_segments(mask, 8)
            assert got is not None, (length, rows)
            assert got.tolist() == sorted([0, length, 2 * length, *cuts])
        assert own_keys
    finally:
        registry.register("sdpa", before)


def test_padded_segments_refuse_other_masks():
    M = _load()
    mask = _window_mask(20, 8, (0, 20), (0, 15))
    assert M._padded_segments(mask, 9) is None
    assert M._padded_segments(mask.float(), 8) is None
    holes = mask.clone()
    holes[1, 0, 10, 9] = False
    assert M._padded_segments(holes, 8) is None
    i = torch.arange(20)
    gap = _window_mask(20, 8, (0, 20), (0, 20)) & (i != 5)
    assert M._padded_segments(gap, 8) is None
    lone = _window_mask(20, 8, (0, 20), (0, 16))
    lone[1, 0, -1, -1] = True  # real tokens, a short gap and one real token at the end
    assert M._padded_segments(lone, 8) is None
    assert M._padded_segments(mask.expand(2, 3, 20, 20), 8) is None


def _segment_layer(
    M,
    monkeypatch,
    window = 8,
):
    layer, attn = _sliding_layer(window = window, head_dim = 16)
    monkeypatch.setattr(M, "_segments_supported", lambda *args: True)
    return layer, attn


def _tagged(
    M,
    mask,
    band = False,
    long = False,
    rebuilt = False,
):
    mask._unsloth_block_band, mask._unsloth_block_long_band = band, long
    if rebuilt:
        setattr(mask, M._MATERIALISED_ATTR, True)
    return {"attention_mask": mask}


def test_gemma4_padded_batches_carry_segments_at_every_length(monkeypatch):
    M = _load()
    layer, attn = _segment_layer(M, monkeypatch)
    hidden = torch.zeros(2, 20, 4, dtype = torch.bfloat16)
    rebuilt = lambda n: _tagged(M, _window_mask(n, n, (0, n), (0, n)), rebuilt = True)
    kwargs = rebuilt(6)
    assert M._segment_mask(layer, hidden, kwargs) is kwargs
    scans, scan = [], M._padded_segments
    monkeypatch.setattr(M, "_padded_segments", lambda *a: scans.append(1) or scan(*a))
    for length in (5, 8, 20):
        kwargs = _tagged(M, _window_mask(length, 8, (0, length), (0, length - 2)))
        for _ in range(3):
            view = M._segment_mask(layer, hidden, kwargs)["attention_mask"]
        assert view._unsloth_block_segments.tolist() == [0, length, 2 * length]
        assert view.data_ptr() == kwargs["attention_mask"].data_ptr()
        assert not hasattr(kwargs["attention_mask"], "_unsloth_block_segments")
    assert len(scans) == 3
    view = M._segment_mask(layer, hidden, rebuilt(6))["attention_mask"]
    assert view._unsloth_block_segments.tolist() == [0, 6, 12]
    kept = (
        rebuilt(20),
        _tagged(M, _window_mask(5, 8, (0, 5), (0, 5)), band = True),
        _tagged(M, _window_mask(20, 8, (0, 20), (0, 20)), long = True),
        {**_tagged(M, _window_mask(20, 8, (0, 20), (0, 9))), "packed_seq_lengths": torch.ones(2)},
        _tagged(M, _window_mask(20, 8, (0, 9))),
    )
    for kwargs in kept:
        assert M._segment_mask(layer, hidden, kwargs) is kwargs
    padded = _tagged(M, _window_mask(20, 8, (0, 20), (0, 9)))
    assert M._segment_mask(layer, hidden.float(), padded) is padded
    for used in (padded, rebuilt(6)):
        for allowed in (True, False, True):
            monkeypatch.setattr(M, "_segments_supported", lambda *args: allowed)
            torch.backends.cuda.enable_flash_sdp(allowed)
            layer.__dict__[M._SEGMENTS_SEEN] = True
            assert (M._segment_mask(layer, hidden, used) is not used) is allowed
    attn.is_sliding = False
    assert M._segment_mask(layer, hidden, padded) is padded


@pytest.mark.parametrize("checkpoint", ["plain", "unsloth", "offload_hooks"])
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("seen", [True, False])
def test_a_recompute_rebuilds_the_bounds_of_its_own_forward(sliding, seen, checkpoint, monkeypatch):
    """Pipeline stages run a padded micro-batch forward between an unpadded one's forward and its recompute. With the
    offload hooks of the default checkpointing, the recompute gets new tensor objects."""
    run = torch.utils.checkpoint.checkpoint
    run = getattr(run, "_unsloth_original", run)
    if checkpoint != "plain":
        from unsloth.models.non_reentrant_checkpoint import non_reentrant_checkpoint
        def hooks(function):
            return torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach(), lambda x: x)

        run = non_reentrant_checkpoint(run, hooks if checkpoint == "offload_hooks" else None)
    M = _load()
    if sliding:
        layer, attn = _segment_layer(M, monkeypatch)
        tag, record, step = M._SEGMENTS_ATTR, M._SEGMENTS_SEEN, M._segment_mask
    else:
        attn = type("Gemma4TextAttention", (), {"head_dim": 512, "is_sliding": False})()
        layer = types.SimpleNamespace(self_attn = attn)
        tag, record, step = M._INTERVALS_ATTR, M._INTERVALS_SEEN, M._global_interval_mask
        kernel = types.SimpleNamespace(
            _PATCHED = [True],
            _enabled = lambda: True,
            _SELF_CHECK = {("cpu", torch.bfloat16): True},
            _is_capturing = lambda device: False,
            _dense_intervals = lambda *args: "bounds",
        )
        monkeypatch.setitem(sys.modules, M._LH_MODULE, kernel)
    attn.is_causal = True
    M._normalise_mask(
        layer, torch.zeros(2, 6, 4), {"attention_mask": _window_mask(6, 6, (0, 6), (0, 6))}
    )
    bounds = []

    def block(hidden):
        kwargs = M._normalise_mask(layer, hidden, {"attention_mask": None})
        for name in M._MASK_FLAG_ATTRS:
            setattr(kwargs["attention_mask"], name, False)
        M._settle_mask_flags(layer, kwargs, hidden)
        bounds.append(hasattr(step(layer, hidden, kwargs)["attention_mask"], tag))
        return hidden * hidden

    layer.__dict__[record] = seen
    hidden = torch.ones(2, 6, 4, dtype = torch.bfloat16, requires_grad = True)
    out = run(block, hidden, use_reentrant = False)
    layer.__dict__[record] = not seen
    out.sum().backward()
    assert bounds == [seen, seen]


def test_gemma4_segments_are_checked_again_after_every_sdpa_setting(monkeypatch):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    M = _load()
    layer, _ = _sliding_layer(window = 8, head_dim = 16)
    checks = []
    monkeypatch.setattr(M, "_segments_supported", lambda *args: checks.append(1) or True)
    monkeypatch.delenv("UNSLOTH_BLOCK_SLIDING_KERNEL", raising = False)
    hidden = torch.zeros(2, 20, 4, dtype = torch.bfloat16)
    kwargs = _tagged(M, _window_mask(20, 8, (0, 20), (0, 9)))

    def new_checks():
        checks.clear()
        for _ in range(3):
            M._segment_mask(layer, hidden, kwargs)
        return len(checks)

    assert new_checks() == 1 and new_checks() == 0
    for backend in (
        SDPBackend.MATH,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
    ):
        with sdpa_kernel(backend):
            assert new_checks() == 1
        new_checks()
        assert new_checks() == 0
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(not deterministic)
    try:
        assert new_checks() == 1
    finally:
        torch.use_deterministic_algorithms(deterministic)
    new_checks()
    monkeypatch.setenv("UNSLOTH_BLOCK_SLIDING_KERNEL", "0")
    assert new_checks() == 1


def test_gemma4_segments_only_on_measured_cards(monkeypatch):
    M = _load()
    from unsloth.utils import hf_packed_attention as packed

    layer, attn = _sliding_layer(window = 8, head_dim = 16)
    attn.config = types.SimpleNamespace(num_attention_heads = 4)
    mask = types.SimpleNamespace(is_cuda = True, device = torch.device("cuda", 0), shape = (2, 1, 20, 20))
    monkeypatch.setattr(M, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(packed, "_head_counts", lambda *args: (4, 2))
    monkeypatch.setattr(packed, "_sdpa_policy_requested", lambda *args: False)
    monkeypatch.setattr(packed, "_varlen_in_graph", lambda *args: True)
    monkeypatch.delenv("UNSLOTH_BLOCK_SLIDING_KERNEL", raising = False)
    supported = lambda: M._segments_supported(attn, mask, 8, torch.bfloat16)
    for capability, expected in (((7, 5), False), ((8, 9), True), ((9, 0), False), ((12, 0), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
        assert supported() is expected
    monkeypatch.setenv("UNSLOTH_BLOCK_SLIDING_KERNEL", "0")
    assert supported() is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setenv("UNSLOTH_BLOCK_SLIDING_KERNEL", "1")
    assert supported() is True
    monkeypatch.setattr(packed, "_varlen_in_graph", lambda *args: False)
    assert supported() is False


def test_gemma4_padded_batches_short_and_long_share_one_graph(monkeypatch):
    M = _load()
    from torch._dynamo.testing import CompileCounter
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from unsloth.utils import hf_packed_attention as packed

    calls, _ = _fake_gemma4_router_stack(M, monkeypatch, [])
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    window = 8
    layer, attn = _segment_layer(M, monkeypatch, window)

    def varlen(query, key, value, cu_seqlens, max_seqlen, scale, window):
        total = query.shape[2]
        i = torch.arange(total)
        row = torch.searchsorted(cu_seqlens.long(), i, right = True)
        mask = (row == row[:, None]) & (i <= i[:, None]) & (i > i[:, None] - window)
        key, value = (x.repeat_interleave(2, 1) for x in (key, value))
        scores = (query @ key.transpose(-1, -2) * scale).masked_fill(~mask, float("-inf"))
        return (scores.float().softmax(-1).to(value.dtype) @ value).transpose(1, 2)

    monkeypatch.setattr(packed, "_flash_varlen", varlen)
    counter = CompileCounter()
    compiled = torch.compile(
        lambda q, k, v, mask: wrapped(attn, q, k, v, mask, scaling = 0.25)[0],
        backend = counter,
        fullgraph = True,
    )
    M._IN_BLOCK[0] = M._FULL
    try:
        for length, rows in (
            (12, ((0, 12), (0, 9))),
            (5, ((0, 5), (0, 3))),
            (20, ((0, 20), (0, 4))),
            (30, ((0, 30), (0, 2))),
            (30, ((21, 30), (0, 30))),
            (7, ((2, 7), (0, 7))),
            (19, ((6, 19), (3, 19))),
        ):
            q = torch.randn(2, 4, length, 16, dtype = torch.bfloat16)
            k, v = (torch.randn(2, 2, length, 16, dtype = torch.bfloat16) for _ in range(2))
            mask = _window_mask(length, window, *rows)
            kwargs = M._segment_mask(
                layer, torch.zeros(2, length, 4, dtype = torch.bfloat16), _tagged(M, mask)
            )
            view = kwargs["attention_mask"]
            M._mark_seq_dynamic(length, (q, k, v, view))
            got = compiled(q, k, v, view)
            keys, values = (x.repeat_interleave(2, 1).float() for x in (k, v))
            want = torch.nn.functional.scaled_dot_product_attention(
                q.float(), keys, values, attn_mask = mask, scale = 0.25
            ).transpose(1, 2)
            real = torch.zeros(2, length, dtype = torch.bool)
            for row, (start, end) in enumerate(rows):
                real[row, start:end] = True
            torch.testing.assert_close(got[real].float(), want[real], rtol = 0.02, atol = 0.02)
    finally:
        M._IN_BLOCK[0] = M._OFF
        torch._dynamo.reset()
        globals().pop(f"__import_{M.__name__}", None)
    assert counter.frame_count == 1 and not calls["plain"]


def test_gemma4_padded_segments_match_sdpa_gradients_on_gpu():
    from real_accelerator import has_real_cuda

    if not has_real_cuda() or getattr(torch.version, "hip", None):
        pytest.skip("needs a real CUDA GPU")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("torch's flash kernel needs sm80")
    M = _load()
    from unsloth.utils import hf_packed_attention as packed

    device, dtype, window, width = torch.device("cuda", 0), torch.bfloat16, 16, 256
    if not packed._varlen_in_graph(0, dtype, width, 8, 2, window, packed.active_flash_impl()):
        pytest.skip("this torch build has no flash kernel")
    compiled = torch.compile(
        lambda q, k, v, cuts: M._segment_attention(q, k, v, cuts, window, 1 / 16), fullgraph = True
    )
    for length, rows in (
        (60, ((0, 60), (0, 21))),
        (12, ((0, 12), (0, 9))),
        (47, ((9, 47), (0, 40))),
    ):
        mask = _window_mask(length, window, *rows).to(device)
        cuts = M._padded_segments(mask, window)
        torch._dynamo.maybe_mark_dynamic(cuts, 0)
        inputs = [
            torch.randn(2, heads, length, width, device = device, dtype = dtype).requires_grad_()
            for heads in (8, 2, 2)
        ]
        real = torch.zeros(2, length, 1, 1, dtype = torch.bool, device = device)
        for row, (start, end) in enumerate(rows):
            real[row, start:end] = True
        got = compiled(*inputs, cuts) * real
        refs = [x.detach().double().requires_grad_() for x in inputs]
        q, k, v = refs[0], *(x.repeat_interleave(4, 1) for x in refs[1:])
        seen = mask | torch.eye(length, dtype = torch.bool, device = device)
        want = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask = seen, scale = 1 / 16
        )
        want = want.transpose(1, 2) * real
        grad = torch.randn_like(got)
        for a, b in zip(
            (got, *torch.autograd.grad(got, inputs, grad)),
            (want, *torch.autograd.grad(want, refs, grad.double())),
        ):
            assert (a.double() - b).norm() <= 0.01 * b.norm()


def test_gemma4_long_band_past_int32_keeps_the_plain_route(monkeypatch):
    M = _load()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    scans = []
    calls, _ = _fake_gemma4_router_stack(M, monkeypatch, scans)
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    _, attn = _sliding_layer(window = 16, head_dim = 32)
    monkeypatch.setattr(M, "_band_kernel_attention", lambda q, k, v, w, s: "kernel")
    monkeypatch.setattr(M, "_band_kernel_checked", lambda q: True)
    import importlib

    try:
        lh = importlib.import_module(M._LH_MODULE)
    except RuntimeError as error:
        pytest.skip(str(error))
    q = torch.randn(1, 4, 48, 32, dtype = torch.bfloat16)
    kv = torch.randn(1, 2, 48, 32, dtype = torch.bfloat16)
    mask = torch.zeros(1, 1, 48, 48)
    mask._unsloth_block_long_band = True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M._IN_BLOCK[0] = M._FULL
    try:
        assert wrapped(attn, q, kv, kv, mask, scaling = 1.0)[0] == "kernel"
        monkeypatch.setattr(lh, "_INT32_MAX", q.numel() - 1)
        assert wrapped(attn, q, kv, kv, mask, scaling = 1.0)[0] == "plain"
    finally:
        M._IN_BLOCK[0] = M._OFF


def test_kill_switch(monkeypatch):
    M = _load()
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE", "0")
    assert M.patch_block_compile(torch.nn.Module()) == []
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE", "1")
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    assert not M._enabled()
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "0")
    assert M._enabled()
    monkeypatch.setattr(torch, "__version__", "2.6.0+cu124")
    assert not M._torch_supported()
    monkeypatch.setattr(torch, "__version__", "2.7.1+cu126")
    assert M._torch_supported()


@pytest.mark.parametrize("version", ["2.6.0+cu124", "2.5.1"])
def test_old_torch_installs_nothing(monkeypatch, version):
    """#10744: torch < 2.7 keeps every layer on the stock forward (no class wrapped, nothing compiled)."""
    M = _load()
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: calls.append(1) or fn)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "__version__", version)
    cls = _toy_class()
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([cls(), cls()])
    original = cls.forward
    assert M.patch_block_compile(model) == []
    assert cls.forward is original
    model.layers[0](torch.randn(2, 4, 8, requires_grad = True)).sum().backward()
    assert calls == []
    monkeypatch.setattr(torch, "__version__", "2.7.1+cu126")
    assert M.patch_block_compile(model) == [cls.__name__]


def test_forced_float32_is_decided_per_model(monkeypatch):
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    cls = _toy_class()

    def model_of(forced):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([cls(), cls()])
        if forced is not None:
            model._unsloth_forced_float32 = forced
        return model

    # Forced by this load's env (the stamp lands after the first post_patch_model).
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    forced = model_of(None)
    assert M.patch_block_compile(forced) == []
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    plain = model_of(False)
    assert M.patch_block_compile(plain) == [cls.__name__]
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        forced.layers[0](x)
    assert calls == []
    with torch.no_grad():
        plain.layers[0](x)
    assert len(calls) == 2  # grad-mode trial + the call
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    with torch.no_grad():
        plain.layers[1](x)
    assert len(calls) == 4
    # get_peft_model re-patches a wrapper after another load reset the env: the stamp holds.
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")

    class Delegating(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

    forced._unsloth_forced_float32 = True
    wrapper = torch.nn.Module()
    wrapper.base = forced
    M.patch_block_compile(wrapper)
    M.patch_block_compile(Delegating(forced))
    calls.clear()
    with torch.no_grad():
        forced.layers[0](x)
    assert calls == []


def test_checkpoint_recompute_keeps_the_no_grad_mode(monkeypatch):
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            mode = {M._FULL: "full", M._SPLIT: "split"}[M._IN_BLOCK[0]]
            grad = torch.is_grad_enabled()
            calls.append((mode, grad))
            if grad:
                torch.rand(3)
                if mode == "full":
                    raise _Boom("grad-mode lowering failed")
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    x = torch.randn(2, 4, 8)
    rng = torch.get_rng_state()
    with torch.no_grad():
        layer(x)
    # The grad-mode trial demoted first, so the no-grad half already ran in SPLIT.
    assert calls == [("full", True), ("split", True), ("split", False)]
    assert torch.equal(torch.get_rng_state(), rng)
    calls.clear()
    layer(x.requires_grad_())
    assert calls == [("split", True)]


@pytest.mark.parametrize("world", [1, 2])
def test_a_recompute_gets_inputs_of_the_layout_its_forward_had(world, monkeypatch):
    """Offloaded checkpointing over several GPUs hands a slice back dense. Dynamo guards on strides, so the recompute
    ran another graph than the forward (Gemma 4 E2B: CheckpointError, saved [128, 32], recomputed [2, 64, 4, 8])."""
    from torch.utils.checkpoint import checkpoint

    M = _load()
    strides = []

    def fake_compile(fn, **kwargs):
        def compiled(self, hidden_states, per_layer, *args, **kw):
            if not M._IN_TRIAL[0]:
                strides.append((torch._C._current_graph_task_id() != -1, per_layer.stride()))
            return fn(self, hidden_states, per_layer, *args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(M, "_auto_world", lambda: world)

    class SlicedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, per_layer):
            return torch.sigmoid(self.proj(hidden_states) * per_layer)

    M._wrap(SlicedDecoderLayer, {})
    with torch.random.fork_rng():
        torch.manual_seed(0)
        layer = SlicedDecoderLayer()
        x, table = (
            torch.randn(2, 4, 8, requires_grad = True),
            torch.randn(2, 4, 3, 8, requires_grad = True),
        )

    def dense(t):
        return t.detach().clone(memory_format = torch.contiguous_format)

    with torch.autograd.graph.saved_tensors_hooks(dense, lambda t: t):
        out = checkpoint(layer, x, table[:, :, 1], use_reentrant = False)
    kept = layer(x, table[:, :, 1])  # a layer whose activations are kept
    out.square().sum().backward()
    forward = (32, 8, 1) if world > 1 else (96, 24, 1)  # one GPU: the caller's own tensor, no copy
    assert strides == [(False, forward)] * 2 + [(True, (32, 8, 1))]
    torch.testing.assert_close(out, kept)
    assert table.grad[:, :, 1].abs().sum() > 0 and not table.grad[:, :, 0].any()


def test_failed_attempt_stays_out_of_a_non_reentrant_checkpoint(monkeypatch):
    """A SPLIT attempt that ran part of the block, then failed, packed its tensors into the checkpoint:
    CheckpointError "saved during forward: 94, during recomputation: 70" (tiny Gemma3, head_dim 8)."""
    from torch.utils.checkpoint import checkpoint

    M = _load()

    def fake_compile(fn, **kwargs):
        def compiled(self, hidden_states, *args, **kw):
            if M._IN_BLOCK[0] == M._SPLIT:
                self.proj(hidden_states * 2).sum()  # ran compiled, then the next graph fails
            raise _Boom("lowering failed")

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    original = cls.forward
    M._wrap(cls, {})
    torch.manual_seed(0)
    layer, ref = cls(), cls()
    ref.load_state_dict(layer.state_dict())
    x = torch.randn(2, 4, 8, requires_grad = True)
    checkpoint(layer, x, use_reentrant = False).square().sum().backward()
    assert layer._unsloth_block_mode == M._OFF
    x_ref = x.detach().requires_grad_()
    original(ref, x_ref).square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(layer.proj.weight.grad, ref.proj.weight.grad)


def _record_proj(layer, style, recorded):
    if style == "hook":
        from transformers.utils.output_capturing import _active_collector

        def hook(module, args, output):
            collected = _active_collector.get()
            if collected is not None:
                collected["router_logits"].append(output)

        layer.proj.register_forward_hook(hook)
        return _active_collector.set({"router_logits": recorded})

    def make_capture_wrapper(orig):
        @functools.wraps(orig)
        def wrapped_forward(*args, **kwargs):
            out = orig(*args, **kwargs)
            recorded.append(out)
            return out

        return wrapped_forward

    layer.proj.forward = make_capture_wrapper(layer.proj.forward)
    return None


@pytest.mark.parametrize("style", ["hook", "forward"])
def test_trial_forward_is_not_recorded_as_a_model_output(monkeypatch, style):
    # Qwen3-MoE tiny: trial forward added an extra router_logits entry (grad norm 1.04 vs 1.21).
    from torch.utils.checkpoint import checkpoint

    if style == "hook":
        pytest.importorskip("transformers.utils.output_capturing")
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    recorded = []
    token = _record_proj(layer, style, recorded)
    try:
        checkpoint(layer, torch.randn(2, 4, 8, requires_grad = True), use_reentrant = False)
    finally:
        if token is not None:
            from transformers.utils.output_capturing import _active_collector
            _active_collector.reset(token)
    assert len(recorded) == 1, f"{len(recorded)} recorded outputs for one forward"


class _TraceableCollector:
    """unsloth_zoo's compiled-code mirror of transformers' collector: dynamo traces get() and guards on it."""

    def __init__(self):
        self.value = None

    def get(self):
        return self.value

    def set(self, value):
        old, self.value = self.value, value
        return old

    def reset(self, token):
        self.value = token


def test_non_reentrant_trial_graph_is_freed(monkeypatch):
    # Qwen3-30B-A3B shape (router aux loss on, so non-reentrant), 4 layers, 32K tokens: every block's
    # trial graph stayed alive for the whole run, 14 GiB between steps. An identity pack hook saves an
    # op's output on its own node, a cycle through the C++ graph that gc.collect() cannot break.
    import gc
    import weakref

    from torch.utils.checkpoint import checkpoint

    M = _load()
    if getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None) is None:
        pytest.skip("this torch cannot read the active saved-tensor hooks (no non-reentrant trial)")
    trial_outputs = []
    calls = [0]

    def fake_compile(fn, **kwargs):
        def compiled(self, hidden_states, *args, **kw):
            calls[0] += 1
            out = fn(self, hidden_states, *args, **kw)
            if M._IN_TRIAL[0]:
                trial_outputs.append(weakref.ref(out))
            return out

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class SigmoidDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            # sigmoid saves its own output for backward
            return torch.sigmoid(self.proj(hidden_states) + hidden_states)

    original = SigmoidDecoderLayer.forward
    M._wrap(SigmoidDecoderLayer, {})
    with torch.random.fork_rng():
        torch.manual_seed(0)
        layer, ref = SigmoidDecoderLayer(), SigmoidDecoderLayer()
        x = torch.randn(2, 4, 8, requires_grad = True)
    ref.load_state_dict(layer.state_dict())
    checkpoint(layer, x, use_reentrant = False).square().sum().backward()
    gc.collect()
    assert len(trial_outputs) == 1, "the non-reentrant trial did not run"
    assert trial_outputs[0]() is None, "the trial forward's graph outlived the trial"
    assert calls[0] == 3, "expected the trial, the real call and the checkpoint recompute"
    # The real call and its recompute are unchanged.
    x_ref = x.detach().requires_grad_()
    original(ref, x_ref).square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(layer.proj.weight.grad, ref.proj.weight.grad)


def test_no_grad_trial_stays_out_of_an_outer_non_reentrant_checkpoint(monkeypatch):
    # A reentrant-checkpointed layer inside a non-reentrant parent: the layer's no-grad call trials in
    # grad mode, and without our own hooks those saves landed in the parent's checkpoint frame, so its
    # recompute (no trial left to run) saved fewer: CheckpointError "A different number of tensors".
    from torch.utils.checkpoint import checkpoint

    M = _load()
    if getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None) is None:
        pytest.skip("this torch cannot read the active saved-tensor hooks")
    seen = []

    def fake_compile(fn, **kwargs):
        def compiled(self, hidden_states, *args, **kw):
            if M._IN_TRIAL[0]:
                seen.append(M._in_nonreentrant_checkpoint())
            return fn(self, hidden_states, *args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)

    class SigmoidDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return torch.sigmoid(self.proj(hidden_states) + hidden_states)

    original = SigmoidDecoderLayer.forward
    M._wrap(SigmoidDecoderLayer, {})
    with torch.random.fork_rng():
        torch.manual_seed(0)
        layer, ref = SigmoidDecoderLayer(), SigmoidDecoderLayer()
        x = torch.randn(2, 4, 8, requires_grad = True)
    ref.load_state_dict(layer.state_dict())

    def parent(h):
        return checkpoint(layer, h * 1.5, use_reentrant = True).tanh()

    checkpoint(parent, x, use_reentrant = False).square().sum().backward()
    # The trial ran, and still saw the outer non-reentrant checkpoint (cudagraph eligibility reads it).
    assert seen == [True]
    x_ref = x.detach().requires_grad_()
    original(ref, x_ref * 1.5).tanh().square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(layer.proj.weight.grad, ref.proj.weight.grad)


def test_trial_forward_graph_is_reused_by_the_real_call(monkeypatch):
    # tiny Gemma-4 vision: a trial hidden from the collector (None) compiled graphs no real call matched.
    from torch._dynamo.utils import counters

    output_capturing = pytest.importorskip("transformers.utils.output_capturing")
    M = _load()
    real_compile = torch.compile

    def eager_compile(fn, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k not in ("options", "backend")}
        return real_compile(fn, backend = "eager", **kwargs)

    monkeypatch.setattr(torch, "compile", eager_compile)
    collector = _TraceableCollector()
    monkeypatch.setattr(output_capturing, "_active_collector", collector)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()

    def hook(module, args, output):
        collected = output_capturing._active_collector.get()
        if collected is not None and "attentions" in collected:
            collected["attentions"].append(output)

    layer.proj.register_forward_hook(hook)
    collector.set({})  # capture_outputs with nothing requested
    torch._dynamo.reset()
    counters.clear()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():  # reentrant checkpoint forward: grad-mode trial, then the real call
        layer(x)
    layer(x.requires_grad_()).sum().backward()  # the recompute
    assert counters["stats"]["unique_graphs"] == 2, dict(counters["stats"])


def test_gdn_self_check_leaves_default_rng_alone():
    # Checkpoint recompute replays the default generator for LoRA dropout masks.
    pytest.importorskip("fla.ops.gated_delta_rule.chunk")
    if not has_real_cuda():
        pytest.skip("needs a real CUDA device")
    G = _load("_gdn_op")
    gen = torch.Generator(device = "cuda").manual_seed(0)
    B, T, H, D = 1, 70, 2, 128
    mk = lambda *s, dt = torch.bfloat16: torch.randn(*s, device = "cuda", dtype = dt, generator = gen)
    q, k, v = mk(B, T, H, D), mk(B, T, H, D), mk(B, T, H, D)
    g = -mk(B, T, H, dt = torch.float32).abs() * 0.1
    beta = mk(B, T, H).sigmoid()
    state = torch.cuda.get_rng_state()
    assert G._fla_ops(lambda: (q, k, v, g, beta))
    assert torch.equal(torch.cuda.get_rng_state(), state)


def test_gdn_self_check_stays_out_of_a_non_reentrant_checkpoint(monkeypatch):
    # #14063: the check's autograd.grad must not recompute the checkpointed layer mid-forward.
    from torch.utils.checkpoint import checkpoint

    G = _load("_gdn_op")
    chunk = types.ModuleType("fla.ops.gated_delta_rule.chunk")
    for name in (
        "chunk_gated_delta_rule_fwd",
        "chunk_gated_delta_rule_bwd",
        "l2norm_fwd",
        "l2norm_bwd",
    ):
        setattr(chunk, name, lambda *a, **k: None)
    for name in ("fla", "fla.ops", "fla.ops.gated_delta_rule"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule.chunk", chunk)

    def self_check(q, k, v, g, beta):
        ins = [t.requires_grad_() for t in (q, k, v)]
        out = (ins[0] * ins[1]).sigmoid() * ins[2]
        return all(gr is not None for gr in torch.autograd.grad(out.sum(), ins))

    monkeypatch.setattr(G, "_self_check", self_check)
    calls = []
    w = torch.randn(8, 8, requires_grad = True)

    def layer(x):
        calls.append(1)
        h = (x @ w).sigmoid()
        G._fla_ops(lambda: (h, h, h, h, h))
        return (h @ w).sigmoid()

    checkpoint(layer, torch.randn(4, 8), use_reentrant = False).sum().backward()
    assert G._FLA
    assert len(calls) == 2  # forward, then one recompute in backward
    assert w.grad is not None


def test_sm_count_is_read_outside_the_trace(monkeypatch):
    # Stands in for Triton's hip_utils.get_device_properties, which Dynamo cannot trace.
    M = _load()
    fla = types.ModuleType("fake.fla.modules.fused_norm_gate")
    calls = []

    @torch._dynamo.disable
    def get_multiprocessor_count(tensor_idx = 0):
        calls.append(tensor_idx)
        return 7

    fla.get_multiprocessor_count = get_multiprocessor_count
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch._C, "_cuda_init", lambda: pytest.fail("CPU test initialized CUDA"), raising = False
    )
    M._route_sm_count({fla.__name__: fla})
    out = torch.compile(
        lambda x: x * fla.get_multiprocessor_count(0), fullgraph = True, backend = "eager"
    )(torch.ones(2))
    assert out.tolist() == [7.0, 7.0] and calls == [0]


def _grads_after_step(layers, run, x):
    for layer in layers:
        layer.zero_grad(set_to_none = True)
    out = x
    for layer in layers:
        out = run(layer, out)
    loss = out.float().pow(2).mean()
    loss.backward()
    return loss.detach(), {
        n: p.grad.clone() for layer in layers for n, p in layer.named_parameters()
    }


def _check_block(layers, run, x, cls):
    """Stock forward + backward vs the compiled block, two sequence lengths, no graph break."""
    from torch._dynamo.utils import counters

    import unsloth.models._block_compile as M

    want = [_grads_after_step(layers, run, xi) for xi in x]
    original = cls.forward
    try:
        M._wrap(M._rebind_class(cls) or cls, M._COMPILE_OPTIONS)
        counters.clear()
        got = [_grads_after_step(layers, run, xi) for xi in x]
        assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
    finally:
        cls.forward = original
        torch._dynamo.reset()
    for (lw, gw), (lg, gg) in zip(want, got):
        torch.testing.assert_close(lg, lw, rtol = 1e-4, atol = 1e-5)
        for k in gw:
            torch.testing.assert_close(gg[k], gw[k], rtol = 1e-3, atol = 1e-5)


@pytest.mark.skipif(not has_real_cuda(), reason = "compiled block needs CUDA")
def test_qwen3_block_matches_stock():
    pytest.importorskip("unsloth")
    from transformers.models.qwen3 import modeling_qwen3 as modeling
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    cfg = Qwen3Config(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    layers = [modeling.Qwen3DecoderLayer(cfg, layer_idx = i).cuda() for i in range(2)]
    rotary = modeling.Qwen3RotaryEmbedding(cfg).cuda()

    def run(layer, h):
        pos = torch.arange(h.shape[1], device = h.device)[None].expand(h.shape[0], -1)
        out = layer(h, position_embeddings = rotary(h, pos), position_ids = pos)
        return out[0] if isinstance(out, tuple) else out

    x = [torch.randn(2, L, 64, device = "cuda", requires_grad = True) for L in (24, 40)]
    _check_block(layers, run, x, modeling.Qwen3DecoderLayer)


def test_block_flex_forces_the_main_kernel(monkeypatch):
    """Inside a block every flex call asks for the main kernel; a caller's choice is kept."""
    M = _load()
    seen = []
    funcs = {"flex_attention": lambda *a, **kw: seen.append(kw.get("kernel_options"))}
    tmu = types.ModuleType("transformers.modeling_utils")
    tmu.ALL_ATTENTION_FUNCTIONS = funcs
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", tmu)
    M._flex_split_hook()
    flex = funcs["flex_attention"]
    flex(None, None, None, None)
    for mode in (M._FULL, M._SPLIT):
        monkeypatch.setattr(M, "_IN_BLOCK", [mode])
        flex(None, None, None, None)
        flex(None, None, None, None, kernel_options = {"BLOCK_M": 32})
        flex(None, None, None, None, kernel_options = {"FORCE_USE_FLEX_ATTENTION": False})
    forced = {"FORCE_USE_FLEX_ATTENTION": True}
    assert seen == [None] + 2 * [
        forced,
        {"BLOCK_M": 32, **forced},
        {"FORCE_USE_FLEX_ATTENTION": False},
    ]


@pytest.mark.skipif(not has_real_cuda(), reason = "compiled block needs CUDA")
@pytest.mark.parametrize("guard", ["0", "1"], ids = ["no_align_guard", "torch_guard"])
def test_block_does_not_recompile_per_length_mod_8(monkeypatch, guard):
    """torch 2.14 SDPA lowering guards `Mod(s, 8)` on strides: a block recompiled per alignment class."""
    import inspect

    import torch._inductor.lowering as lowering
    from transformers.models.qwen3 import modeling_qwen3 as modeling
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    M = _load()
    stock = lowering.sdpa_constraint
    stock = (
        getattr(stock, "__wrapped__", stock)
        if getattr(stock, "_unsloth_no_align_guard", False)
        else stock
    )
    if "is_aligned_realized_tensor" not in inspect.getsource(stock):
        pytest.skip("this torch has no alignment check in the SDPA lowering")
    monkeypatch.setattr(lowering, "sdpa_constraint", stock)
    for op, fn in list(lowering._maybe_layout_constraints.items()):
        if getattr(fn, "_unsloth_no_align_guard", False):
            monkeypatch.setitem(lowering._maybe_layout_constraints, op, stock)
    monkeypatch.setenv("UNSLOTH_BLOCK_SDPA_ALIGN_GUARD", guard)
    assert M._sdpa_alignment_without_guard() is (guard == "0")
    # A cached graph from the other arm would carry its guards.
    monkeypatch.setattr(torch._inductor.config, "fx_graph_cache", False)
    monkeypatch.setattr(torch._functorch.config, "enable_autograd_cache", False)
    import torch._dynamo.convert_frame as convert_frame

    reasons = []
    stock_reasons = convert_frame.get_and_maybe_log_recompilation_reasons

    def record(*a, **k):
        out = stock_reasons(*a, **k)
        reasons.extend(str(r) for r in out)
        return out

    monkeypatch.setattr(convert_frame, "get_and_maybe_log_recompilation_reasons", record)

    cfg = Qwen3Config(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    cls = modeling.Qwen3DecoderLayer
    model = modeling.Qwen3Model(cfg).cuda().to(torch.bfloat16).train()
    layer = model.layers[0]

    def run(L):
        # Causal flash SDPA: backward reads a (B, H, L) logsumexp, strides (H*L, L, 1).
        ids = torch.randint(0, 64, (2, L), device = "cuda")
        model(input_ids = ids, use_cache = False).last_hidden_state.float().sum().backward()

    original = cls.forward
    try:
        M._wrap(cls, M._COMPILE_OPTIONS)
        torch._dynamo.reset()
        for L in (517, 520, 523, 528):  # unaligned, aligned, unaligned, aligned
            run(L)
        assert layer.__dict__.get("_unsloth_block_checked", 0) & 2
    finally:
        cls.forward = original
        torch._dynamo.reset()
    mod_8 = [r for r in reasons if "% 8" in r]
    assert bool(mod_8) is (guard == "1"), reasons


@pytest.mark.skipif(not has_real_cuda(), reason = "flex_attention kernels need CUDA")
def test_block_flex_options_lower_short_gqa_training_queries():
    """Qwen3.5 GRPO shapes: with the block options, compiled flex fwd + bwd lower and match eager."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    M = _load()
    gen = torch.Generator(device = "cuda").manual_seed(0)
    mk = lambda *s: torch.randn(*s, device = "cuda", dtype = torch.bfloat16, generator = gen)
    q, k, v = mk(4, 8, 84, 256), mk(4, 2, 84, 256), mk(4, 2, 84, 256)
    bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, 4, None, 84, 84, device = "cuda")
    ins = [t.clone().requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    try:
        fn = torch.compile(flex_attention, dynamic = False)
        got = fn(
            *ins,
            block_mask = bm,
            enable_gqa = True,
            scale = 1 / 16,
            kernel_options = M._training_flex_options(None),
        )
        got.float().sum().backward()
    finally:
        torch._dynamo.reset()
    ref_ins = [t.detach().float().requires_grad_() for t in (q, k, v)]
    ref = flex_attention(*ref_ins, block_mask = bm, enable_gqa = True, scale = 1 / 16)
    ref.sum().backward()
    torch.testing.assert_close(got.float(), ref, atol = 2e-2, rtol = 2e-2)
    for a, b in zip(ins, ref_ins):
        torch.testing.assert_close(a.grad.float(), b.grad, atol = 5e-2, rtol = 5e-2)


@pytest.mark.skipif(not has_real_cuda(), reason = "compiled block needs CUDA")
def test_short_gqa_flex_block_stays_compiled():
    """Short GQA head_dim 256 batches used to fail flex decoding lowering and demote every block."""
    pytest.importorskip("unsloth")
    from transformers.models.qwen3 import modeling_qwen3 as modeling
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    import unsloth.models._block_compile as M

    cfg = Qwen3Config(
        vocab_size = 64,
        hidden_size = 256,
        intermediate_size = 256,
        num_hidden_layers = 2,
        num_attention_heads = 8,
        num_key_value_heads = 2,
        head_dim = 256,
    )
    cfg._attn_implementation = "flex_attention"
    torch.manual_seed(0)
    layers = [
        modeling.Qwen3DecoderLayer(cfg, layer_idx = i).cuda().to(torch.bfloat16) for i in range(2)
    ]
    rotary = modeling.Qwen3RotaryEmbedding(cfg).cuda()
    M._flex_split_hook()
    from torch.nn.attention.flex_attention import create_block_mask

    def run(layer, h):
        B, L = h.shape[0], h.shape[1]
        pos = torch.arange(L, device = h.device)[None].expand(B, -1)
        mask = create_block_mask(lambda b, hd, q, k: q >= k, B, None, L, L, device = h.device)
        out = layer(h, attention_mask = mask, position_embeddings = rotary(h, pos), position_ids = pos)
        return out[0] if isinstance(out, tuple) else out

    from torch._dynamo.utils import counters

    x = [torch.randn(4, L, 256, device = "cuda", dtype = torch.bfloat16) for L in (84, 100)]
    cls = modeling.Qwen3DecoderLayer
    original = cls.forward
    want = [_grads_after_step(layers, run, xi.clone().requires_grad_()) for xi in x]
    try:
        M._wrap(M._rebind_class(cls) or cls, M._COMPILE_OPTIONS)
        counters.clear()
        got = [_grads_after_step(layers, run, xi.clone().requires_grad_()) for xi in x]
        modes = [layer.__dict__.get("_unsloth_block_mode") for layer in layers]
        assert modes == [M._FULL, M._FULL], modes
        assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
    finally:
        cls.forward = original
        torch._dynamo.reset()
    for (lw, gw), (lg, gg) in zip(want, got):
        torch.testing.assert_close(lg, lw, rtol = 2e-2, atol = 1e-3)
        for k in gw:
            num = (gg[k].float() - gw[k].float()).norm()
            assert num <= 0.05 * gw[k].float().norm() + 1e-4, (k, float(num))


def _gdn_family(family):
    kw = dict(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        linear_num_key_heads = 4,
        linear_num_value_heads = 16,
        linear_key_head_dim = 32,
        linear_value_head_dim = 32,
        layer_types = ["linear_attention", "full_attention"],
    )
    if family == "qwen3_5":
        pytest.importorskip("transformers.models.qwen3_5")
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig as Config

        cls, rope, mrope = modeling.Qwen3_5DecoderLayer, modeling.Qwen3_5TextRotaryEmbedding, True
    else:
        pytest.importorskip("transformers.models.qwen3_next")
        from transformers.models.qwen3_next import modeling_qwen3_next as modeling
        from transformers.models.qwen3_next.configuration_qwen3_next import (
            Qwen3NextConfig as Config,
        )

        kw.update(num_experts = 0, mlp_only_layers = [0, 1])
        cls, rope, mrope = modeling.Qwen3NextDecoderLayer, modeling.Qwen3NextRotaryEmbedding, False
    cfg = Config(**kw)
    cfg._attn_implementation = "sdpa"
    cfg.dtype = torch.bfloat16
    torch.manual_seed(0)
    layers = [cls(cfg, layer_idx = i).cuda().to(torch.bfloat16) for i in range(2)]
    rotary = rope(cfg).cuda()

    def run(layer, h):
        pos = torch.arange(h.shape[1], device = h.device)[None].expand(h.shape[0], -1)
        if mrope:
            pos = pos[None].expand(3, -1, -1)
        out = layer(h, position_embeddings = rotary(h, pos), position_ids = pos)
        return out[0] if isinstance(out, tuple) else out

    return cls, layers, run


@pytest.mark.skipif(not has_real_cuda(), reason = "fla kernels need CUDA")
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_next"])
def test_qwen3_5_gdn_block_has_no_break(family):
    pytest.importorskip("unsloth")
    pytest.importorskip("fla.ops.gated_delta_rule")
    import unsloth.models._block_compile as M

    cls, layers, run = _gdn_family(family)
    x = [torch.randn(2, L, 64, device = "cuda", dtype = torch.bfloat16) for L in (64, 128)]
    M._prepare_gdn(layers[0], x[0])
    if not M._GDN_OP[0]:
        pytest.skip("fla's opaque op failed its self-check on this GPU")
    assert M.get_gdn_stats()["unrouted"] == 0, M.get_gdn_stats()

    from torch._dynamo.utils import counters

    original = cls.forward
    want = [_grads_after_step(layers, run, xi.clone().requires_grad_()) for xi in x]
    try:
        M._wrap(cls, M._COMPILE_OPTIONS)
        counters.clear()
        traced = M.get_gdn_stats()["op"]
        got = [_grads_after_step(layers, run, xi.clone().requires_grad_()) for xi in x]
        assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
        assert M.get_gdn_stats()["op"] > traced, M.get_gdn_stats()
        # A stock-forward fallback also has no break: assert the block ran (grouped heads demoted it on 5.23).
        for layer in layers:
            assert layer.__dict__.get("_unsloth_block_mode") == M._FULL, layer.__dict__.get(
                "_unsloth_block_mode"
            )
            assert layer.__dict__.get("_unsloth_block_checked", 0) & 2
    finally:
        cls.forward = original
        torch._dynamo.reset()
    for (lw, gw), (lg, gg) in zip(want, got):
        torch.testing.assert_close(lg, lw, rtol = 2e-2, atol = 1e-3)
        for k in gw:
            num = (gg[k].float() - gw[k].float()).norm()
            assert num <= 0.05 * gw[k].float().norm() + 1e-4, (
                k,
                float(num),
                float(gw[k].float().norm()),
            )


def test_gdn_op_name_pins_its_fake_meta():
    """Inductor's disk cache keys on the op name, not its fake meta: changing the fake requires a new op name."""
    M = _load("_gdn_op")
    if M._gdn_chunk is None:
        pytest.skip("torch without torch.library.custom_op")
    q = torch.empty(2, 64, 4, 32, device = "meta", dtype = torch.bfloat16)
    v = torch.empty(2, 64, 16, 32, device = "meta", dtype = torch.bfloat16)
    g = torch.empty(2, 64, 16, device = "meta")
    A = [tuple(shape) for shape, _ in M._chunk_meta(q, q, v, g)][-1]
    published = {
        "unsloth::qwen3_5_gdn_chunk": (2, 64, 4, 64),
        "unsloth::qwen3_5_gdn_chunk_v2": (2, 64, 16, 64),
    }
    assert published[M._gdn_chunk._qualname] == A, (M._gdn_chunk._qualname, A)


@pytest.mark.skipif(not has_real_cuda(), reason = "fla kernels need a GPU")
@pytest.mark.parametrize("qk_heads", [4, 2], ids = ["equal_heads", "grouped_value_heads"])
def test_opaque_fla_op_matches_fla_function(qk_heads):
    """grouped_value_heads: transformers 5.23 passes q / k unrepeated (huggingface/transformers#49141); the fake
    meta of A had the q / k head count, so Inductor's output check failed and every GVA layer ran stock."""
    pytest.importorskip("fla.ops.gated_delta_rule.chunk")
    M = _load("_gdn_op")
    gen = torch.Generator(device = "cuda").manual_seed(0)
    B, T, H, D = 2, 150, 4, 128
    mk = lambda *s, dt = torch.bfloat16: torch.randn(*s, device = "cuda", dtype = dt, generator = gen)
    q, k, v = mk(B, T, qk_heads, D), mk(B, T, qk_heads, D), mk(B, T, H, D)
    g = -mk(B, T, H, dt = torch.float32).abs() * 0.1
    beta = mk(B, T, H).sigmoid()
    assert M._fla_ops(lambda: (q, k, v, g, beta))
    assert M._VARLEN[0], "the packed (cu_seqlens) layout failed its self-check"
    # A wrong fake meta or a numeric mismatch must keep the op out of the block.
    M._FLA = None
    orig = M._chunk_meta
    M._chunk_meta = lambda *a: orig(*a)[:-1] + (((1,), torch.bfloat16),)
    try:
        assert M._fla_ops(lambda: (q, k, v, g, beta)) is False
    finally:
        M._chunk_meta = orig


def test_gdn_adapter_routes_only_the_self_checked_call(monkeypatch):
    M = _load()
    seen = []
    monkeypatch.setattr(M, "_GDN_OP", [True])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "unsloth",
        types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = lambda *a: seen.append("op") or ("out",)),
        raising = False,
    )
    adapter = M._gdn_chunk_adapter(lambda *a, **kw: seen.append("fla") or ("fla", None))
    t = torch.zeros(1, 4, 2, 8)
    gb = torch.zeros(1, 4, 2)
    stock = dict(
        use_qk_l2norm_in_kernel = True, initial_state = None, output_final_state = False, cu_seqlens = None
    )
    adapter(t, t, t, g = gb, beta = gb, **stock)
    for extra in (
        {"head_first": True},
        {"use_beta_sigmoid_in_kernel": True},
        {"scale": 0.1},
        {"output_final_state": True},
        {"cu_seqlens": torch.tensor([0, 4])},
        {"use_qk_l2norm_in_kernel": False},
    ):
        adapter(t, t, t, g = gb, beta = gb, **dict(stock, **extra))
    assert seen == ["op"] + ["fla"] * 6


def test_gdn_adapter_routes_packed_batches_once_self_checked(monkeypatch):
    """Packed (cu_seqlens) fla calls stay in the block once the op's packed self-check passed."""
    M = _load()
    seen = []
    monkeypatch.setattr(M, "_GDN_OP", [True])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def op(*a):
        seen.append(("op", a[6].tolist() if len(a) > 6 else None))
        return ("out",)

    monkeypatch.setattr(
        torch.ops, "unsloth", types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = op), raising = False
    )
    adapter = M._gdn_chunk_adapter(lambda *a, **kw: seen.append(("fla", None)) or ("fla", None))
    stock = dict(use_qk_l2norm_in_kernel = True, initial_state = None, output_final_state = False)
    cu = torch.tensor([0, 3, 4], dtype = torch.int32)
    one, two = torch.zeros(1, 4, 2, 8), torch.zeros(2, 4, 2, 8)
    g1, g2 = torch.zeros(1, 4, 2), torch.zeros(2, 4, 2)
    for varlen in (False, True):
        monkeypatch.setattr(M, "_GDN_VARLEN", [varlen])
        adapter(one, one, one, g = g1, beta = g1, cu_seqlens = cu, **stock)
        adapter(two, two, two, g = g2, beta = g2, cu_seqlens = cu, **stock)  # fla wants B = 1
        adapter(one, one, one, g = g1, beta = g1, cu_seqlens = None, **stock)
    assert seen == [("fla", None), ("fla", None), ("op", None)] + [
        ("op", [0, 3, 4]),
        ("fla", None),
        ("op", None),
    ]


def _hub_wrapper(implementation, applicable_params):
    # Shape of transformers' use_kernel_func_from_hub_with_fallback wrapper.
    def torch_chunk_gated_delta_rule(*args, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k in applicable_params}
        return implementation(*args, **kwargs)

    return torch_chunk_gated_delta_rule


def test_gdn_adapter_ignores_kwargs_the_hub_wrapper_drops(monkeypatch):
    # The decoder's TransformersKwargs (num_items_in_batch, use_cache, ...) reach the hub wrapper,
    # which drops them; the adapter declined on them, so the op never ran in training.
    M = _load()
    seen = []
    monkeypatch.setattr(M, "_GDN_OP", [True])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "unsloth",
        types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = lambda *a: seen.append("op") or ("out",)),
        raising = False,
    )
    fla = lambda *a, **kw: seen.append("fla") or ("fla", None)
    params = ("q", "k", "v", "g", "beta", "scale", "initial_state", "output_final_state")
    params += ("use_qk_l2norm_in_kernel", "cu_seqlens")
    adapter = M._gdn_chunk_adapter(_hub_wrapper(fla, params))
    t, gb = torch.zeros(1, 4, 2, 8), torch.zeros(1, 4, 2)
    stock = dict(use_qk_l2norm_in_kernel = True, initial_state = None, output_final_state = False)
    adapter(t, t, t, g = gb, beta = gb, num_items_in_batch = torch.tensor(8), use_cache = False, **stock)
    adapter(t, t, t, g = gb, beta = gb, cu_seqlens = torch.tensor([0, 4]), **stock)
    assert seen == ["op", "fla"]


def test_route_fla_kernel_sees_a_frozen_heap(monkeypatch):
    # Trainer.train() gc.freeze()s the heap (_gc_train_scope) before the first GatedDeltaNet
    # forward routes the kernel, and gc.get_referrers skips frozen objects: nothing was routed.
    import gc

    if gc.get_freeze_count():
        pytest.skip("the heap is already frozen")
    M = _load()
    chunk = types.ModuleType("fake_frozen.fla.ops.gated_delta_rule.chunk")
    chunk.chunk_gated_delta_rule = lambda *a, **kw: ("fla", None)
    monkeypatch.setitem(sys.modules, chunk.__name__, chunk)
    modeling = types.ModuleType("fake_frozen_modeling")
    modeling.torch_chunk_gated_delta_rule = _hub_wrapper(chunk.chunk_gated_delta_rule, ("q",))
    monkeypatch.setitem(sys.modules, modeling.__name__, modeling)
    gc.freeze()
    try:
        assert M._route_fla_kernel() >= 1
        assert gc.get_freeze_count() > 0  # the caller's freeze is kept
    finally:
        gc.unfreeze()
    assert getattr(modeling.torch_chunk_gated_delta_rule, "_unsloth_block_adapter", False)


@pytest.mark.parametrize("linear_env", ["auto", "0"])
def test_nf4_block_route_matches_both_checkpoint_halves(monkeypatch, linear_env):
    # Package context so `from ..kernels import bnb_override` resolves to the fakes below.
    pkg = types.ModuleType("_ufake")
    pkg.__path__ = []
    models = types.ModuleType("_ufake.models")
    models.__path__ = []
    kernels = types.ModuleType("_ufake.kernels")
    kernels.__path__ = []
    O = types.ModuleType("_ufake.kernels.bnb_override")
    O._TRACE, O._TRACE_BF16, O._LINEAR = True, True, linear_env
    O._eligible = lambda self, x, weight, quant_state: True
    O._linear = lambda x, weight, quant_state, bias: torch.full_like(x, 7.0)
    O._float_packed_as_uint8 = lambda weight: weight
    kernels.bnb_override = O

    class Linear4bit(torch.nn.Module):
        def __init__(self, dtype, bias):
            super().__init__()
            self.weight = types.SimpleNamespace(
                dtype = torch.uint8, quant_state = types.SimpleNamespace(dtype = dtype)
            )
            self.bias = torch.nn.Parameter(torch.zeros(8)) if bias else None

        def forward(self, x):
            return torch.zeros_like(x)

    bnb = types.ModuleType("bitsandbytes")
    bnb.nn = types.SimpleNamespace(Linear4bit = Linear4bit)
    for name, mod in (
        ("_ufake", pkg),
        ("_ufake.models", models),
        ("_ufake.kernels", kernels),
        ("_ufake.kernels.bnb_override", O),
        ("bitsandbytes", bnb),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location(
        "_ufake.models._block_compile", os.path.join(_DIR, "_block_compile.py")
    )
    M = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, M)
    spec.loader.exec_module(M)
    M._nf4_in_blocks()
    if linear_env == "0":
        assert not getattr(Linear4bit.forward, "_unsloth_block_nf4", False)
        return
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(M, "_IN_BLOCK", [M._FULL])

    def routed(
        dtype,
        rows,
        bias = False,
    ):
        return bool(Linear4bit(dtype, bias)(torch.ones(rows, 8, dtype = dtype)).eq(7).all())

    assert routed(torch.bfloat16, 16)
    assert routed(torch.float32, 8)
    assert not routed(torch.bfloat16, 1)  # one row: fast_gemv only without grad
    assert not routed(torch.float32, 4)  # bitsandbytes' fp32 small-row kernel
    assert not routed(torch.bfloat16, 16, bias = True)  # trainable bias


def test_causal_depthwise_conv_matches_conv1d():
    M = _load("_gdn_op")
    torch.manual_seed(0)
    x, w = torch.randn(2, 6, 37), torch.randn(6, 4)
    want = torch.nn.functional.conv1d(x, w[:, None], groups = 6, padding = 3)[..., :37]
    torch.testing.assert_close(M._causal_depthwise_conv(x, w), want, rtol = 1e-5, atol = 1e-5)


def test_causal_depthwise_conv_dilation_matches_conv1d():
    M = _load("_gdn_op")
    torch.manual_seed(0)
    x, w = torch.randn(2, 6, 37), torch.randn(6, 4)
    for dilation in (1, 2, 3):
        pad = 3 * dilation
        want = torch.nn.functional.conv1d(x, w[:, None], groups = 6, padding = pad, dilation = dilation)[
            ..., :37
        ]
        torch.testing.assert_close(
            M._causal_depthwise_conv(x, w, dilation), want, rtol = 1e-5, atol = 1e-5
        )


def test_causal_conv_adapter_keeps_dilation():
    """Qwen4's PLE short conv calls the routed causal_conv1d_fn with dilation = ngram_size."""
    M = _load()
    G = _load("_gdn_op")

    def reference(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        dilation = 1,
        **kwargs,
    ):
        seq_len = hidden_states.shape[-1]
        out = torch.nn.functional.conv1d(
            hidden_states,
            weight[:, None],
            bias,
            groups = hidden_states.shape[1],
            padding = (weight.shape[-1] - 1) * dilation,
            dilation = dilation,
        )[..., :seq_len]
        return torch.nn.functional.silu(out) if activation else out

    fn = M._causal_conv1d_adapter(reference, G._causal_depthwise_conv)
    torch.manual_seed(0)
    x, w = torch.randn(2, 8, 29), torch.randn(8, 4)
    M._IN_BLOCK[0] = M._FULL
    try:
        for dilation in (1, 3):
            want = reference(x, w, None, activation = "silu", dilation = dilation)
            got = torch.compile(
                lambda: fn(x, w, None, activation = "silu", dilation = dilation),
                backend = "eager",
                fullgraph = True,
            )()
            torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
            torch._dynamo.reset()
    finally:
        M._IN_BLOCK[0] = M._OFF
        torch._dynamo.reset()


@needs_compiled_blocks
@pytest.mark.parametrize("call", ["positional", "x_keyword"])
def test_causal_conv_adapter_takes_both_call_conventions(call):
    """transformers < 5.15 GatedDeltaNet calls self.causal_conv1d_fn(x = ..., weight = ..., ...): the adapter
    required `hidden_states`, so a Qwen3-Next model built after the first block forward raised TypeError."""
    M = _load()
    G = _load("_gdn_op")
    seen = []

    def legacy(
        x,
        weight,
        bias = None,
        activation = None,
        seq_idx = None,
        **kwargs,
    ):
        seen.append(sorted(kwargs) + (["seq_idx"] if seq_idx is not None else []))
        out = torch.nn.functional.conv1d(
            x, weight[:, None], bias, groups = x.shape[1], padding = weight.shape[-1] - 1
        )
        out = out[..., : x.shape[-1]]
        return torch.nn.functional.silu(out) if activation else out

    fn = M._causal_conv1d_adapter(legacy, G._causal_depthwise_conv)
    torch.manual_seed(0)
    x, w, b = torch.randn(2, 6, 17), torch.randn(6, 4), torch.randn(6)

    def call_it(f):
        if call == "positional":
            return f(x, w, b, activation = "silu")
        return f(x = x, weight = w, bias = b, activation = "silu", seq_idx = None)

    want = call_it(legacy)
    torch.testing.assert_close(call_it(fn), want)  # eager: passes through unchanged
    M._IN_BLOCK[0] = M._FULL
    try:
        seen.clear()
        got = torch.compile(lambda: call_it(fn), backend = "eager", fullgraph = True)()
    finally:
        M._IN_BLOCK[0] = M._OFF
        torch._dynamo.reset()
    assert seen == []  # in-block: the traceable depthwise conv, not the legacy kernel
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)


def test_disable_unless_decode_keeps_original_traceable_on_old_torch(monkeypatch):
    # torch < 2.8: compiler.disable(fn, recursive = False) marks fn itself and returns it.
    import unsloth.import_fixes as F
    import unsloth_zoo.temporary_patches.utils as zoo_utils

    marked = []

    def old_disable(
        fn = None,
        recursive = True,
        **kwargs,
    ):
        fn._old_disable_marked = True
        marked.append(fn)
        return fn

    monkeypatch.setattr(torch.compiler, "disable", old_disable)
    current = zoo_utils.torch_compiler_disable_unless_decode
    if getattr(current, "_unsloth_disable_copy", False):
        current = current.__wrapped__
    monkeypatch.setattr(zoo_utils, "torch_compiler_disable_unless_decode", current)
    F.fix_torch_compiler_disable_unless_decode()
    fixed = zoo_utils.torch_compiler_disable_unless_decode
    assert fixed._unsloth_disable_copy

    def attention(x):
        return x + 1

    wrapped = fixed(attention)
    assert wrapped._unsloth_undisabled is attention
    assert not getattr(attention, "_old_disable_marked", False)
    disabled_copy = marked[-1]
    assert disabled_copy is not attention and disabled_copy.__code__ is not attention.__code__
    assert disabled_copy(1) == attention(1) == 2
    assert torch.compiler.disable is old_disable


def test_moe_experts_run_outside_the_block(monkeypatch):
    M = _load()

    class ToyExperts(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class LoraWrapper(torch.nn.Module):  # PEFT-style wrapper around the experts
        def __init__(self):
            super().__init__()
            self.base_layer = ToyExperts()

        def forward(self, x):
            return self.base_layer(x) + 1

    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = LoraWrapper()
    layer.self_attn = torch.nn.Linear(4, 4)
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: True)
    M._experts_outside(layer)
    outer = layer.mlp.experts
    assert (
        outer.forward.__func__ is not LoraWrapper.forward
        if hasattr(outer.forward, "__func__")
        else True
    )
    assert outer._unsloth_block_outside and outer.base_layer._unsloth_block_outside
    assert not getattr(layer.self_attn, "_unsloth_block_outside", False)
    from torch._dynamo.utils import counters

    counters.clear()
    out = torch.compile(lambda x: layer.mlp.experts(x) * 3, backend = "eager")(torch.ones(2))
    assert out.tolist() == [9.0, 9.0] and sum(counters["graph_break"].values()) >= 1
    # A stash-reading experts forward (no fold) stays inside; so does everything under "inside".
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    other = torch.nn.Module()
    other.experts = LoraWrapper()
    M._experts_outside(other)
    assert not getattr(other.experts, "_unsloth_block_outside", False)
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: True)
    monkeypatch.setenv("UNSLOTH_BLOCK_MOE", "inside")
    third = torch.nn.Module()
    third.experts = LoraWrapper()
    M._experts_outside(third)
    assert not getattr(third.experts, "_unsloth_block_outside", False)


def test_selective_dequant_keeps_bnb4bit_experts_outside_the_block(monkeypatch):
    # The zoo plan reads token counts on the host and declines in a trace; opted-in experts stay eager.
    M = _load()

    class Params4bit(torch.nn.Parameter):
        pass

    class ToyExperts(torch.nn.Module):
        def __init__(self, quantized):
            super().__init__()
            weight = torch.zeros(2, 4, 4)
            self.gate_up_proj = (
                Params4bit(weight, requires_grad = False) if quantized else torch.nn.Parameter(weight)
            )

        def forward(self, x):
            return x * 2

    def layer(quantized):
        out = torch.nn.Module()
        out.mlp = torch.nn.Module()
        out.mlp.experts = ToyExperts(quantized)
        return out

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
    ):
        monkeypatch.delenv(key, raising = False)
    default = layer(True)
    M._experts_outside(default)
    assert not getattr(default.mlp.experts, "_unsloth_block_outside", False)
    for key, value in (
        ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1"),
        ("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "32"),
    ):
        monkeypatch.setenv(key, value)
        quantized, plain = layer(True), layer(False)
        M._experts_outside(quantized)
        M._experts_outside(plain)
        assert quantized.mlp.experts._unsloth_block_outside
        assert not getattr(plain.mlp.experts, "_unsloth_block_outside", False)
        monkeypatch.delenv(key)
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "abc")
    bad = layer(True)
    M._experts_outside(bad)
    assert not getattr(bad.mlp.experts, "_unsloth_block_outside", False)


def test_checkpointed_bnb4bit_experts_leave_the_block_for_keep_base(monkeypatch):
    M = _load()

    class Params4bit(torch.nn.Parameter):
        pass

    class ToyExperts(torch.nn.Module):
        def __init__(self, quantized):
            super().__init__()
            weight = torch.zeros(2, 4, 4)
            self.gate_up_proj = (
                Params4bit(weight, requires_grad = False) if quantized else torch.nn.Parameter(weight)
            )

        def forward(self, x):
            return x * 2

    def layer(quantized, checkpointed):
        out = torch.nn.Module()
        out.gradient_checkpointing = checkpointed
        out.mlp = torch.nn.Module()
        out.mlp.experts = ToyExperts(quantized)
        return out

    def outside(module):
        return bool(getattr(module.mlp.experts, "_unsloth_block_outside", False))

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    # Independent of the installed zoo: a zoo with unsloth-zoo#3076 and keep-base on.
    for name in ("unsloth_zoo", "unsloth_zoo.temporary_patches"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    new_zoo = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    new_zoo._torch_checkpoint_routing_frame = lambda create: None
    keep_base = types.ModuleType("unsloth_zoo.temporary_patches.moe_gc_keep_base")
    keep_base.keep_base_enabled = lambda: os.environ.get("UNSLOTH_MOE_GC_KEEP_BASE", "1") != "0"
    monkeypatch.setitem(sys.modules, new_zoo.__name__, new_zoo)
    monkeypatch.setitem(sys.modules, keep_base.__name__, keep_base)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
        "UNSLOTH_MOE_GC_KEEP_BASE",
    ):
        monkeypatch.delenv(key, raising = False)
    cases = {(True, True): True, (True, False): False, (False, True): False, (False, False): False}
    for (quantized, checkpointed), expected in cases.items():
        probe = layer(quantized, checkpointed)
        assert M._experts_may_move(probe) is expected
        M._experts_outside(probe)
        assert outside(probe) is expected
    old_zoo = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", old_zoo)
        assert M._experts_may_move(layer(True, True)) is False
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = layer(True, True)
    assert M._experts_may_move(off) is False
    M._experts_outside(off)
    assert not outside(off)
    monkeypatch.delenv("UNSLOTH_MOE_GC_KEEP_BASE")
    monkeypatch.setenv("UNSLOTH_BLOCK_MOE", "inside")
    forced = layer(True, True)
    M._experts_outside(forced)
    assert not outside(forced)


def test_small_bnb4bit_experts_stay_compiled_when_keep_base_saves_little(monkeypatch):
    """Small NF4 expert stacks stay compiled: keep-base's saved dequant is smaller than what eager experts lose."""
    M = _load()

    class Params4bit(torch.nn.Parameter):
        pass

    class ToyExperts(torch.nn.Module):
        def __init__(self, experts, hidden, inter):
            super().__init__()
            self.gate_up_proj = Params4bit(torch.zeros(2, 4, 4), requires_grad = False)
            self.gate_up_proj._original_shape = (experts, 2 * inter, hidden)
            self.down_proj = Params4bit(torch.zeros(2, 4, 4), requires_grad = False)
            self.down_proj._original_shape = (experts, hidden, inter)

        def forward(self, x):
            return x * 2

    def layer(*dims):
        out = torch.nn.Module()
        out.gradient_checkpointing = True
        out.mlp = torch.nn.Module()
        out.mlp.experts = ToyExperts(*dims)
        return out

    def outside(module):
        return bool(getattr(module.mlp.experts, "_unsloth_block_outside", False))

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    for name in ("unsloth_zoo", "unsloth_zoo.temporary_patches"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    new_zoo = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    new_zoo._torch_checkpoint_routing_frame = lambda create: None
    keep_base = types.ModuleType("unsloth_zoo.temporary_patches.moe_gc_keep_base")
    keep_base.keep_base_enabled = lambda: True
    monkeypatch.setitem(sys.modules, new_zoo.__name__, new_zoo)
    monkeypatch.setitem(sys.modules, keep_base.__name__, keep_base)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
    ):
        monkeypatch.delenv(key, raising = False)
    small = layer(16, 512, 256)
    mid = layer(32, 1024, 512)
    big = layer(128, 2048, 768)
    M._experts_outside(small)
    M._experts_outside(mid)
    M._experts_outside(big)
    assert not outside(small)
    assert not outside(mid)
    assert outside(big)
    assert M._dequant_stack_bytes(small.mlp.experts) == 2 * 16 * 3 * 512 * 256
    monkeypatch.setattr(M, "_KEEP_BASE_OUTSIDE_MIN_MB", 0.0)
    always = layer(16, 512, 256)
    M._experts_outside(always)
    assert outside(always)


def test_keep_base_experts_wait_for_the_keep_layers_plan(monkeypatch):
    M = _load()

    class Params4bit(torch.nn.Parameter):
        pass

    class ToyExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = Params4bit(torch.zeros(2, 4, 4), requires_grad = False)

        def forward(self, x):
            return x * 2

    def layer():
        out = torch.nn.Module()
        out.gradient_checkpointing = True
        out.mlp = torch.nn.Module()
        out.mlp.experts = ToyExperts()
        return out

    def outside(module):
        return bool(getattr(module.mlp.experts, "_unsloth_block_outside", False))

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    for name in ("unsloth_zoo", "unsloth_zoo.temporary_patches"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    new_zoo = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    new_zoo._torch_checkpoint_routing_frame = lambda create: None
    keep_base = types.ModuleType("unsloth_zoo.temporary_patches.moe_gc_keep_base")
    keep_base.keep_base_enabled = lambda: True
    monkeypatch.setitem(sys.modules, new_zoo.__name__, new_zoo)
    monkeypatch.setitem(sys.modules, keep_base.__name__, keep_base)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
        "UNSLOTH_MOE_GC_KEEP_BASE",
    ):
        monkeypatch.delenv(key, raising = False)
    kept, checkpointed, other = layer(), layer(), layer()
    planner = types.SimpleNamespace(kept = None, handles = [object()], layers = [kept, checkpointed])
    utils = types.ModuleType("unsloth.models._utils")
    utils._AutoCheckpointSkip = types.SimpleNamespace(LIVE = [planner])
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    for probe in (kept, checkpointed):
        assert M._experts_may_move(probe) is True
        M._experts_outside(probe)
        assert not outside(probe)
        assert probe.__dict__["_unsloth_block_moe_done"] is False
    M._experts_outside(other)
    assert outside(other)
    assert other.__dict__["_unsloth_block_moe_done"] is True
    planner.kept = [0]
    kept.gradient_checkpointing = False
    for probe, expected in ((kept, False), (checkpointed, True)):
        M._experts_outside(probe)
        assert outside(probe) is expected
        assert probe.__dict__["_unsloth_block_moe_done"] is True
    late = layer()
    utils._AutoCheckpointSkip.LIVE = [types.SimpleNamespace(kept = None, handles = [], layers = [late])]
    M._experts_outside(late)
    assert outside(late)
    compiled = layer()
    never = types.SimpleNamespace(kept = None, handles = [object()], layers = [compiled], started = None)
    utils._AutoCheckpointSkip.LIVE = [never]
    M._experts_outside(compiled, traced = True)
    assert outside(compiled)
    assert compiled.__dict__["_unsloth_block_moe_done"] is True
    eager_top = layer()
    started = types.SimpleNamespace(kept = None, handles = [object()], layers = [eager_top], started = 0)
    utils._AutoCheckpointSkip.LIVE = [started]
    M._experts_outside(eager_top, traced = True)
    assert not outside(eager_top)


def test_keep_base_experts_leave_the_block_only_where_the_budget_keeps_them(monkeypatch):
    M = _load()

    class Params4bit(torch.nn.Parameter):
        pass

    class ToyExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = Params4bit(torch.zeros(48, 1), requires_grad = False)
            self.gate_up_proj._original_shape = torch.Size((2, 6, 4))

        def forward(self, x):
            return x * 2

    def layer(checkpointed = True):
        out = torch.nn.Module()
        out.gradient_checkpointing = checkpointed
        out.mlp = torch.nn.Module()
        out.mlp.top_k = 2
        out.mlp.experts = ToyExperts()
        return out

    def outside(module):
        return bool(getattr(module.mlp.experts, "_unsloth_block_outside", False))

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    for name in ("unsloth_zoo", "unsloth_zoo.temporary_patches"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    new_zoo = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    new_zoo._torch_checkpoint_routing_frame = lambda create: None
    keep_base = types.ModuleType("unsloth_zoo.temporary_patches.moe_gc_keep_base")
    keep_base.keep_base_enabled = lambda: True
    keep_base.keep_base_budget_bytes = lambda device: 500
    monkeypatch.setitem(sys.modules, new_zoo.__name__, new_zoo)
    monkeypatch.setitem(sys.modules, keep_base.__name__, keep_base)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
        "UNSLOTH_MOE_GC_KEEP_BASE",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.delitem(sys.modules, "unsloth.models._utils", raising = False)
    layers = [layer(), layer(), layer(False), layer(), layer()]
    M._set_block_peers(layers)
    hidden = torch.zeros(1, 3, 4)
    assert M._kept_bytes_per_layer(layers[0], layers[0].mlp.experts, hidden) == 240
    for item in layers:
        M._experts_outside(item, hidden)
    assert [outside(item) for item in layers] == [False, False, False, True, True]
    lone = layer()
    M._set_block_peers([lone])
    M._experts_outside(lone)
    assert outside(lone)
    short = [layer() for _ in range(4)]
    M._set_block_peers(short)
    for item in short:
        M._experts_outside(item, torch.zeros(1, 1, 4))
    assert all(outside(item) for item in short)
    mixed = [layer(), layer(), layer(), torch.nn.Module(), torch.nn.Module()]
    for item in mixed[3:]:
        item.gradient_checkpointing = True
    M._set_block_peers(mixed)
    for item in mixed[:3]:
        M._experts_outside(item, hidden)
    assert [outside(item) for item in mixed[:3]] == [False, True, True]
    split = [layer(), layer(), layer(), layer()]
    for item in split[2:]:
        item.mlp.experts.gate_up_proj = Params4bit(
            torch.zeros(48, 1, device = "meta"), requires_grad = False
        )
        item.mlp.experts.gate_up_proj._original_shape = torch.Size((2, 6, 4))
    M._set_block_peers(split)
    for item in split[:2]:
        M._experts_outside(item, hidden)
    assert [outside(item) for item in split[:2]] == [True, True]
    kept = layer(False)
    M._set_block_peers([kept])
    M._experts_outside(kept, hidden)
    assert not outside(kept) and not M._experts_decision_stale(kept)
    kept.gradient_checkpointing = True
    assert M._experts_decision_stale(kept)
    M._experts_outside(kept, hidden)
    assert outside(kept) and not M._experts_decision_stale(kept)
    import gc
    import weakref

    gone = [layer(), layer()]
    M._set_block_peers(gone)
    probe = weakref.ref(gone[1])
    del gone
    gc.disable()
    try:
        assert probe() is None
    finally:
        gc.enable()


def test_keep_base_sizes_hyper_connection_layers_by_their_experts():
    # Qwen4-35B-A3B shapes; experts see one stream: 2048 tokens x top 8 x (2I 1024 + D 2048) bf16.
    M = _load()

    class Experts(torch.nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.zeros(1), requires_grad = False)
            self.gate_up_proj._original_shape = torch.Size(shape)

    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.top_k = 8
    want = 2048 * 8 * (1024 + 2048) * 2
    experts = Experts((256, 1024, 2048))
    for hidden in (
        torch.zeros(1, 2048, 2048, dtype = torch.bfloat16, device = "meta"),
        torch.zeros(1, 2048, 4 * 2048, dtype = torch.bfloat16, device = "meta"),
        torch.zeros(1, 2048, 4, 2048, dtype = torch.bfloat16, device = "meta"),
        torch.zeros(2048, 2048, dtype = torch.bfloat16, device = "meta"),
    ):
        assert M._kept_bytes_per_layer(layer, experts, hidden) == want
    transposed = Experts((256, 2048, 1024))
    assert (
        M._kept_bytes_per_layer(
            layer, transposed, torch.zeros(1, 2048, 2048, dtype = torch.bfloat16, device = "meta")
        )
        == want
    )


def test_selective_dequant_off_never_reads_a_packed_expert_stack(monkeypatch):
    # MXFP4 experts expose gate_up_proj as a property that dequantizes the whole stack.
    M = _load()
    reads = []

    class PackedExperts(torch.nn.Module):
        @property
        def gate_up_proj(self):
            reads.append(1)
            return torch.zeros(1)

        def forward(self, x):
            return x

    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    for key in (
        "UNSLOTH_BLOCK_MOE",
        "UNSLOTH_MOE_SELECTIVE_DEQUANT",
        "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS",
    ):
        monkeypatch.delenv(key, raising = False)
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = PackedExperts()
    M._experts_outside(layer)
    assert reads == []
    # Opted in, a packed stack is still not a bnb 4-bit one: never read, never moved out.
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    layer.__dict__.pop("_unsloth_block_moe_done", None)
    M._experts_outside(layer)
    assert reads == []
    assert not getattr(layer.mlp.experts, "_unsloth_block_outside", False)


def test_zero3_partitioned_training_keeps_the_stock_forward(monkeypatch):
    import weakref

    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)

    class FakeDsConfig:
        def is_zero3(self):
            return True

    ds = types.ModuleType("transformers.integrations.deepspeed")
    config = FakeDsConfig()
    ds._hf_deepspeed_config_weak_ref = weakref.ref(config)
    monkeypatch.setitem(sys.modules, ds.__name__, ds)

    cls = _toy_class()
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([cls(), cls()])
    assert M.patch_block_compile(model) == []

    # ZeRO-3 configured after the load (TrainingArguments built later): the forward checks.
    ds._hf_deepspeed_config_weak_ref = None
    assert M.patch_block_compile(model) == [cls.__name__]
    x = torch.randn(2, 4, 8, requires_grad = True)
    ds._hf_deepspeed_config_weak_ref = weakref.ref(config)
    model.layers[0](x).sum().backward()
    assert calls == []
    # Parameters partitioned by deepspeed.zero.Init (ds_id) without a live HF config; the first
    # parameter can be an unpartitioned adapter.
    ds._hf_deepspeed_config_weak_ref = None
    monkeypatch.setitem(sys.modules, "deepspeed", types.ModuleType("deepspeed"))
    params = list(model.layers[1].parameters())
    assert len(params) > 1
    params[-1].ds_id = 0
    model.layers[1](x).sum().backward()
    assert calls == []
    model.layers[0](x).sum().backward()
    assert calls


def test_router_logits_after_a_forward_without_them(request, monkeypatch):
    """transformers installs router_logits hooks on first forward asking; Dynamo does not guard
    hooks (skip_nnmodule_hook_guards), so a block compiled earlier lost its gate hook (IndexError
    in load_balancing_loss_func); hooks exist before compile; hook body (guarded on collector
    keys) decides per call."""
    misc = pytest.importorskip("unsloth_zoo.temporary_patches.misc")
    if not hasattr(misc, "output_capture_scratch"):
        pytest.skip("needs an unsloth_zoo with output_capture_scratch (unsloth-zoo#2041)")
    misc.patch_output_collector_for_compiled_submodules()
    M = _load()
    torch.manual_seed(0)
    model = _tiny_qwen3_moe(request, monkeypatch)
    ids = torch.randint(0, 100, (2, 8))
    want = model(input_ids = ids, labels = ids, use_cache = False, output_router_logits = True)
    model = (
        type(model)
        .from_pretrained(
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            dtype = torch.float32,
            experts_implementation = "batched_mm",
        )
        .train()
    )
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    inner = _install_blocks(M, model, monkeypatch)
    torch._dynamo.reset()
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    out = model(input_ids = ids, labels = ids, use_cache = False, output_router_logits = True)
    out.loss.backward()
    assert inner, "the blocks did not run compiled"
    assert len(out.router_logits) == len(want.router_logits) == model.config.num_hidden_layers
    torch.testing.assert_close(out.aux_loss.detach(), want.aux_loss.detach())
    torch.testing.assert_close(out.loss.detach(), want.loss.detach())
    torch._dynamo.reset()


@pytest.mark.parametrize("registry_kind", ["dict", "model_keyed"])
def test_router_hooks_install_with_either_registry_api(monkeypatch, registry_kind):
    """transformers 5.23 (huggingface/transformers#49594) made _CAN_RECORD_REGISTRY.get take the
    model, so a class-string get returned {} and no router hook was installed."""
    M = _load()

    class Registry(dict):
        def get(self, model):
            return super().get(str(model.__class__)) or {}

    class Collector:
        _unsloth_eager_mirror = True

    class MoeModel(torch.nn.Module):
        pass

    registry = (dict if registry_kind == "dict" else Registry)()
    dict.__setitem__(registry, str(MoeModel), {"router_logits": object()})
    installed = []
    fake = types.ModuleType("transformers.utils.output_capturing")
    fake._CAN_RECORD_REGISTRY = registry
    fake.maybe_install_capturing_hooks = installed.append
    fake.CompileableContextVar = Collector
    monkeypatch.setitem(sys.modules, "transformers.utils.output_capturing", fake)
    import transformers.utils

    monkeypatch.setattr(transformers.utils, "output_capturing", fake, raising = False)
    model = MoeModel()
    model.inner = torch.nn.Linear(2, 2)
    assert M._install_router_capture_hooks(model) == 1
    assert installed == [model]


def test_router_hooks_are_not_installed_twice_after_an_eager_capture(request, monkeypatch):
    """Failing before: an eager capturing forward hooks the inner model; installing on the unflagged outer
    CausalLM recursed into it again and every captured tuple held each layer twice."""
    misc = pytest.importorskip("unsloth_zoo.temporary_patches.misc")
    if not hasattr(misc, "output_capture_scratch"):
        pytest.skip("needs an unsloth_zoo with output_capture_scratch (unsloth-zoo#2041)")
    misc.patch_output_collector_for_compiled_submodules()
    M = _load()
    torch.manual_seed(0)
    model = _tiny_qwen3_moe(request, monkeypatch).train()
    ids = torch.randint(0, 100, (2, 8))
    kwargs = dict(use_cache = False, output_router_logits = True, output_hidden_states = True)
    model(input_ids = ids, **kwargs)
    monkeypatch.setattr(M, "_lora_would_fold", lambda experts: False)
    _install_blocks(M, model, monkeypatch)
    torch._dynamo.reset()
    out = model(input_ids = ids, **kwargs)
    layers = model.config.num_hidden_layers
    assert len(out.router_logits) == layers, len(out.router_logits)
    assert len(out.hidden_states) == layers + 1, len(out.hidden_states)
    torch._dynamo.reset()


def test_router_logits_capture_compiles_one_graph_for_every_layer(monkeypatch):
    """A capture hook appends to an empty scratch list per call, so Dynamo does not guard on the
    collector's length, which compiled one graph per layer; now at most 2 graphs across 10 layers
    and 10 lengths, with logits matching the stock forward."""
    output_capturing = pytest.importorskip("transformers.utils.output_capturing")
    misc = pytest.importorskip("unsloth_zoo.temporary_patches.misc")
    if not hasattr(misc, "output_capture_scratch"):
        pytest.skip("needs an unsloth_zoo with output_capture_scratch (unsloth-zoo#2041)")
    misc.patch_output_collector_for_compiled_submodules()
    from torch._dynamo.testing import CompileCounter

    M = _load()
    cc = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kw: real_compile(fn, backend = cc, fullgraph = False, dynamic = None),
    )
    var = output_capturing._active_collector

    class RouterDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.router = torch.nn.Linear(8, 4)

            def hook(
                module, args, output
            ):  # transformers' capture hook for a non hidden_states key
                collected = var.get()
                if collected is None or "router_logits" not in collected.keys():
                    return
                collected["router_logits"].append(output)

            self.router.register_forward_hook(hook)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return self.proj(hidden_states) + self.router(hidden_states).sum(-1, keepdim = True)

    M._wrap(RouterDecoderLayer, {})
    lengths = [5, 9, 12, 17, 23, 31, 40, 47, 58, 64]
    layers = [RouterDecoderLayer() for _ in lengths]
    xs = [torch.randn(2, n, 8) for n in lengths]
    with torch.no_grad():
        want = [layer.router(x) for layer, x in zip(layers, xs)]
    torch._dynamo.reset()
    collected = {"router_logits": []}
    token = var.set(collected)
    try:
        for layer, x in zip(layers, xs):
            layer(x.requires_grad_())
    finally:
        var.reset(token)
    assert cc.frame_count <= 2, f"{cc.frame_count} graphs for {len(lengths)} layers"
    got = collected["router_logits"]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        torch.testing.assert_close(g.detach(), w)


@pytest.mark.parametrize("backend", ["AUTO", "TRITON"])
def test_training_flex_options_keep_a_callers_backend(backend):
    """BACKEND supersedes FORCE_USE_FLEX_ATTENTION, and torch 2.10+ raises when both are set."""
    M = _load()
    options = {"BACKEND": backend}
    assert M._training_flex_options(options) == options
    assert M._training_flex_options({"ROWS_GUARANTEED_SAFE": True}) == {
        "ROWS_GUARANTEED_SAFE": True,
        "FORCE_USE_FLEX_ATTENTION": True,
    }
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    if not hasattr(flex, "_apply_kernel_options") or "BACKEND" not in getattr(
        getattr(flex, "FlexKernelOptions", None), "__annotations__", {}
    ):
        return
    q = torch.randn(1, 1, 16, 16)
    flex._apply_kernel_options(q, q, q, False, M._training_flex_options(options))


@pytest.mark.skipif(
    "isolate_recompiles" not in __import__("inspect").signature(torch.compile).parameters,
    reason = "torch < 2.13: no isolate_recompiles",
)
def test_recompile_storm_stops_at_the_region_limit(monkeypatch):
    """A recompile storm stops at _region_recompile_limit (not the global 1024) and runs eager."""
    M = _load()
    from torch._dynamo.testing import CompileCounter

    config = torch._dynamo.config
    monkeypatch.setattr(config, "recompile_limit", 1024)
    monkeypatch.setattr(config, "accumulated_recompile_limit", 1024)
    counter, seen = CompileCounter(), []
    real_compile = torch.compile

    def counting_compile(fn, **kwargs):
        seen.append(kwargs)
        return real_compile(
            fn,
            backend = counter,
            fullgraph = False,
            dynamic = None,
            isolate_recompiles = kwargs["isolate_recompiles"],
            recompile_limit = kwargs["recompile_limit"],
        )

    monkeypatch.setattr(torch, "compile", counting_compile)
    torch._dynamo.reset()

    class StormDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.tag = "a"

        def forward(self, hidden_states, **kwargs):
            # A str attribute is guarded by value: a new value every call recompiles.
            return self.proj(hidden_states) + len(self.tag)

    M._wrap(StormDecoderLayer, {}, 1)
    layer = StormDecoderLayer().train()
    for k in range(60):
        layer.tag = "a" * (k + 1)
        x = torch.randn(2, 5, 8, requires_grad = True)
        out = layer(x)
        torch.testing.assert_close(out, layer.proj(x) + (k + 1))
        out.sum().backward()
    torch._dynamo.reset()
    assert seen[0]["isolate_recompiles"] is True
    assert counter.frame_count == seen[0]["recompile_limit"] == M._region_recompile_limit(1) == 32


def test_graphs_off_compile_gets_the_same_region_limit(monkeypatch):
    # The graphs-off compile from UNSLOTH_BLOCK_CUDAGRAPHS needs the same isolation options.
    M = _load()
    if not M._ISOLATE_RECOMPILES:
        pytest.skip("torch < 2.13: no per-region recompile limit")
    seen = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: seen.append(kwargs) or fn)

    class GraphsDecoderLayer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states

    M._wrap(GraphsDecoderLayer, {"triton.cudagraphs": True}, 2)
    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs["isolate_recompiles"] is True
        assert kwargs["recompile_limit"] == M._region_recompile_limit(2) == 48


def test_shared_kv_writer_recompute_reuses_the_forward_graph(monkeypatch):
    """Gemma-4 E2B: recompute saw `shared_kv_states` filled and compiled a second graph (CheckpointError)."""
    from collections import UserDict
    from torch._dynamo.testing import CompileCounter
    from torch.utils.checkpoint import checkpoint

    M = _load()
    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()

    class Attn(torch.nn.Module):
        def __init__(self, store, shared):
            super().__init__()
            self.store_full_length_kv, self.is_kv_shared_layer = store, shared
            self.q = torch.nn.Linear(8, 8)
            self.k = torch.nn.Linear(8, 8)

        def forward(self, x, shared_kv_states):
            if self.is_kv_shared_layer:
                k = shared_kv_states["sliding"]
            else:
                k = self.k(x)
            if self.store_full_length_kv:
                shared_kv_states["sliding"] = k
            return self.q(x) * k

    class KvDecoderLayer(torch.nn.Module):
        def __init__(self, store, shared):
            super().__init__()
            self.self_attn = Attn(store, shared)

        def forward(
            self,
            hidden_states,
            shared_kv_states = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(hidden_states, shared_kv_states)

    torch.manual_seed(0)
    layers = [
        KvDecoderLayer(False, False),
        KvDecoderLayer(True, False),
        KvDecoderLayer(False, True),
    ]
    stock = [KvDecoderLayer(False, False), KvDecoderLayer(True, False), KvDecoderLayer(False, True)]
    for a, b in zip(stock, layers):
        b.load_state_dict(a.state_dict())
    M._wrap(KvDecoderLayer, {})
    for layer in layers + stock:
        layer.train()
    for layer in stock:
        layer.__dict__["_unsloth_block_mode"] = M._OFF

    def step(stack, x):
        shared = UserDict()
        h = x
        for layer in stack:
            h = checkpoint(layer, h, shared_kv_states = shared, use_reentrant = False)
        return h, shared

    x = torch.randn(2, 5, 8)
    ref, ref_shared = step(stock, x)
    ref.sum().backward()
    out, shared = step(layers, x)
    forward_frames = counter.frame_count
    out.sum().backward()
    recompute_frames = counter.frame_count - forward_frames
    torch._dynamo.reset()
    assert recompute_frames == 0
    assert list(shared.keys()) == ["sliding"]
    torch.testing.assert_close(out, ref)
    for a, b in zip(stock, layers):
        for pa, pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad)


class _InjectSharedKVGrad(torch.autograd.Function):
    # Identity on the output whose backward also hands `grad` to the writer's K (unsloth_zoo's Gemma 3n fix).
    @staticmethod
    def forward(ctx, out, k, grad):
        ctx.save_for_backward(grad)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, ctx.saved_tensors[0], None


def _gemma3n_style_kv_layers(M):
    """Writer / reader sharing K via carrier leaves, as unsloth_zoo's Gemma 3n reentrant-checkpoint fix does."""

    class Attn(torch.nn.Module):
        def __init__(self, store, shared):
            super().__init__()
            self.store_full_length_kv, self.is_kv_shared_layer = store, shared
            self.q = torch.nn.Linear(8, 8)
            self.k = torch.nn.Linear(8, 8)

        def forward(self, x, shared_kv_states):
            leaves = vars(shared_kv_states).get("_unsloth_kv_leaves")
            if self.is_kv_shared_layer:
                stored = shared_kv_states["sliding"]
                if torch.is_grad_enabled() and not stored.requires_grad:
                    if leaves is None:
                        leaves = vars(shared_kv_states)["_unsloth_kv_leaves"] = {}
                    entry = leaves.get("sliding")
                    if entry is None or entry[0] is not stored:
                        entry = leaves["sliding"] = (stored, stored.detach().requires_grad_())
                    shared_kv_states["sliding"] = entry[1]
                k = shared_kv_states["sliding"]
            else:
                k = self.k(x)
            if self.store_full_length_kv:
                shared_kv_states["sliding"] = k
            out = self.q(x) * k
            if self.store_full_length_kv and leaves is not None and torch.is_grad_enabled():
                entry = leaves.pop("sliding", None)
                if entry is not None and entry[1].grad is not None and k.requires_grad:
                    out = _InjectSharedKVGrad.apply(out, k, entry[1].grad)
            return out

    class KvDecoderLayer(torch.nn.Module):
        def __init__(self, store, shared):
            super().__init__()
            self.self_attn = Attn(store, shared)

        def forward(
            self,
            hidden_states,
            shared_kv_states = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(hidden_states, shared_kv_states)

    torch.manual_seed(0)
    make = lambda: [
        KvDecoderLayer(False, False),
        KvDecoderLayer(True, False),
        KvDecoderLayer(False, True),
    ]
    stock, layers = make(), make()
    for a, b in zip(stock, layers):
        b.load_state_dict(a.state_dict())
    M._wrap(KvDecoderLayer, {})
    for layer in layers + stock:
        layer.train()
    for layer in stock:
        layer.__dict__["_unsloth_block_mode"] = M._OFF
    return stock, layers


def test_shared_kv_writer_recompute_sees_the_carriers_gradient_leaves(monkeypatch):
    """A writer's scratch carrier without the leaves lost every reader's gradient into its k projection."""
    from collections import UserDict
    from torch.utils.checkpoint import checkpoint

    M = _load()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = "eager", fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()
    stock, layers = _gemma3n_style_kv_layers(M)
    x = torch.randn(2, 5, 8)

    h = x
    shared = UserDict()
    for layer in stock:
        h = layer(h, shared_kv_states = shared)
    h.sum().backward()

    h = x.clone().requires_grad_()
    shared = UserDict()
    for layer in layers:
        h = checkpoint(functools.partial(layer, shared_kv_states = shared), h, use_reentrant = True)
    h.sum().backward()
    torch._dynamo.reset()
    for i, (a, b) in enumerate(zip(stock, layers)):
        for (name, pa), pb in zip(a.named_parameters(), b.parameters()):
            torch.testing.assert_close(pb.grad, pa.grad, msg = f"layer {i} {name}")
    # The writer consumed every leaf.
    assert not vars(shared).get("_unsloth_kv_leaves")


@pytest.mark.parametrize("use_reentrant", [True, False])
@pytest.mark.parametrize(
    "layout",
    [
        dict(kv_source_layers = [0, 1, 2, 2, 2, 5], no_rope_layers = [1] * 6),
        dict(kv_source_layers = [0, 0, 2, 2, 4, 4], no_rope_layers = [1, 1, 1, 1, 0, 0]),
    ],
    ids = ["one_writer", "writers_share_a_key"],
)
def test_mistral_large4_shared_kv_keeps_its_gradients_under_checkpointing(
    monkeypatch, layout, use_reentrant
):
    """The zoo's K/V state, created inside the first writer's block, stayed on the scratch: the writers' K/V
    gradients were lost, or backward failed."""
    modeling = pytest.importorskip("transformers.models.mistral_large4.modeling_mistral_large4")
    zoo = pytest.importorskip("unsloth_zoo.temporary_patches.mistral_large4")
    from transformers.models.mistral_large4.configuration_mistral_large4 import (
        MistralLarge4TextConfig,
    )

    attention = modeling.MistralLarge4TextAttention
    monkeypatch.setattr(attention, "forward", attention.forward)
    zoo.patch_MistralLarge4TextAttention_kv_sharing()
    torch.manual_seed(0)
    config = MistralLarge4TextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = 6,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        kv_lora_rank = 16,
        qk_rope_head_dim = 8,
        v_head_dim = 16,
        qk_nope_head_dim = 8,
        head_dim = 8,
        index_topk = 8,
        index_head_dim = 8,
        index_n_heads = 2,
        max_position_embeddings = 256,
        first_k_dense_replace = 1,
        **layout,
    )
    config._attn_implementation = config._experts_implementation = "eager"
    model = modeling.MistralLarge4TextModel(config).train()
    for name, param in model.named_parameters():
        if name.endswith("rotary_emb.alpha"):
            param.requires_grad_(False)
    ids = torch.randint(0, 64, (2, 12))

    def grads():
        model.zero_grad(set_to_none = True)
        model(input_ids = ids).last_hidden_state.pow(2).mean().backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    want = grads()
    M = _load()
    torch._dynamo.reset()
    inner = _install_blocks(M, model, monkeypatch)
    model.gradient_checkpointing_enable({"use_reentrant": use_reentrant})
    model.enable_input_require_grads()
    got = grads()
    torch._dynamo.reset()
    assert inner, "no block ran compiled"
    assert got.keys() == want.keys()
    for name in want:
        torch.testing.assert_close(got[name], want[name], msg = name)


def test_shared_kv_scratch_carries_side_state_but_no_kv():
    from collections import UserDict

    M = _load()
    attn = types.SimpleNamespace(is_kv_shared_layer = False)
    layer = types.SimpleNamespace(self_attn = attn)
    leaves = {}
    carrier = UserDict({"sliding": (torch.zeros(1),)})
    carrier._unsloth_kv_leaves = leaves
    kwargs, pair = M._shared_kv_scratch(layer, {"shared_kv_states": carrier})
    scratch = kwargs["shared_kv_states"]
    assert scratch is not carrier and len(scratch) == 0 and scratch._unsloth_kv_leaves is leaves
    plain = {"sliding": (torch.zeros(1),), "_unsloth_kv_leaves": leaves}
    kwargs, _ = M._shared_kv_scratch(layer, {"shared_kv_states": plain})
    assert kwargs["shared_kv_states"] == {"_unsloth_kv_leaves": leaves}


def test_parametrized_class_is_reused_per_module(monkeypatch):
    """PEFT's ParamWrapper registers a parametrization per forward: each module keeps one
    Parametrized<Class> (a stable type id for Dynamo), and two modules never share one."""
    from torch.nn.utils import parametrize

    monkeypatch.setattr(parametrize, "_inject_new_class", parametrize._inject_new_class)
    bc = _load()
    bc._stable_parametrized_classes()
    bc._stable_parametrized_classes()  # idempotent

    class Double(torch.nn.Module):
        def forward(self, w):
            return 2 * w

    a, b = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    seen = []
    for _ in range(3):
        parametrize.register_parametrization(a, "weight", Double())
        seen.append(type(a))
        expected = 2 * a.parametrizations["weight"].original
        assert torch.equal(a.weight, expected)
        parametrize.remove_parametrizations(a, "weight", leave_parametrized = False)
        assert type(a) is torch.nn.Linear and "weight" in a._parameters
    assert seen[0] is seen[1] is seen[2] and seen[0] is not torch.nn.Linear
    parametrize.register_parametrization(b, "weight", Double())
    assert type(b) is not seen[0] and torch.equal(
        b.weight, 2 * b.parametrizations["weight"].original
    )


def test_relax_strict_dynamic_aliases_only_marked_tensors():
    M = _load()
    ids = torch.zeros(2, 16, dtype = torch.long)
    torch._dynamo.mark_dynamic(ids, 1)
    other = torch.zeros(2, 16)
    pos = (torch.zeros(1, 16), torch.zeros(1, 16))
    out = M._relax_strict_dynamic((other, pos, {"ple_input_ids": ids, "x": None}))
    assert out[0] is other and out[1] is pos
    alias = out[2]["ple_input_ids"]
    assert alias is not ids and alias.data_ptr() == ids.data_ptr() and alias.shape == ids.shape
    assert not getattr(alias, "_dynamo_dynamic_indices", None)
    assert ids._dynamo_dynamic_indices == {1}  # the caller's tensor keeps its own mark
    unmarked = (other, {"a": other})
    assert M._relax_strict_dynamic(unmarked) is unmarked


def test_strict_marked_kwarg_does_not_demote_the_block(monkeypatch, capsys):
    """Qwen4Exp passes input_ids (strictly marked by unsloth_zoo's loss bookkeeping) as
    ple_input_ids; a specialized length raised ConstraintViolationError, demoting the layer."""
    M = _load()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = "eager", fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()

    class PleDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            ple_input_ids = None,
            **kwargs,
        ):
            out = self.proj(hidden_states)
            if ple_input_ids.shape[1] == 16:  # a block that specializes the length
                out = out + 1
            return out

    M._wrap(PleDecoderLayer, {})
    layer = PleDecoderLayer().train()
    x = torch.randn(2, 16, 8, requires_grad = True)
    ids = torch.zeros(2, 16, dtype = torch.long)
    torch._dynamo.mark_dynamic(ids, 1)
    layer(x, ple_input_ids = ids).sum().backward()
    torch._dynamo.reset()
    assert "block compile failed" not in capsys.readouterr().out
    assert layer._unsloth_block_mode != M._OFF


def _like_transformers_5_23(forward):
    """GradientCheckpointingLayer.__init_subclass__ (transformers >= 5.23): checkpoint in `forward`."""

    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        if (
            self.gradient_checkpointing
            and self.training
            and type(self).forward is forward_with_checkpointing
        ):
            return self._gradient_checkpointing_func(
                functools.partial(forward, self, **kwargs), *args
            )
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


def _checkpointed_layer(cls, reentrant = False):
    layer = cls()
    layer.gradient_checkpointing = True
    calls = []

    def checkpoint(fn, *args):
        calls.append(len(args))
        if reentrant:  # the forward of a reentrant checkpoint runs without grad
            with torch.no_grad():
                return fn(*args)
        return fn(*args)

    layer._gradient_checkpointing_func = checkpoint
    return layer, calls


def test_block_keeps_transformers_layer_checkpointing(monkeypatch):
    # The block replaced the class forward, hiding transformers' wrapper, so nothing was checkpointed.
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    cls = _toy_class()
    stock = cls.forward
    cls.forward = _like_transformers_5_23(stock)
    M._wrap(cls, {})
    assert getattr(cls.forward, M._MARK) and cls.forward._unsloth_block_original is stock
    layer, calls = _checkpointed_layer(cls)
    x = torch.randn(1, 4, 8, requires_grad = True)
    out = layer(x, attention_mask = None)
    torch.testing.assert_close(out, layer.proj(x) + x)
    assert calls == [1]
    layer.eval()(x)
    assert calls == [1]
    # Wrapping again (a second model load) keeps one checkpoint.
    M._wrap(cls, {})
    layer.train()(x)
    assert calls == [1, 1]
    # The grad-mode trial must call the block, not the checkpoint shim (that recursed until RecursionError).
    fresh, fresh_calls = _checkpointed_layer(cls, reentrant = True)
    out = fresh(x)
    torch.testing.assert_close(out, fresh.proj(x) + x)
    assert fresh_calls == [1]


def test_block_leaves_call_level_checkpointing_alone(monkeypatch):
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    cls = _toy_class()
    M._wrap(cls, {})
    assert not getattr(cls.forward, "_unsloth_block_checkpoint_outside", False)
    layer, calls = _checkpointed_layer(cls)
    layer(torch.randn(1, 4, 8))
    assert calls == []  # transformers <= 5.22 checkpoints in __call__, outside the block already


def test_block_keeps_real_transformers_checkpointing(monkeypatch):
    modeling_layers = pytest.importorskip("transformers.modeling_layers")
    M = _load()

    class ToyGCDecoderLayer(modeling_layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return self.proj(hidden_states) + hidden_states

    if ToyGCDecoderLayer.forward.__code__.co_name != "forward_with_checkpointing":
        pytest.skip("this transformers checkpoints in __call__")
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    M._wrap(ToyGCDecoderLayer, {})
    layer, calls = _checkpointed_layer(ToyGCDecoderLayer)
    layer(torch.randn(1, 4, 8, requires_grad = True))
    assert calls == [1]


@pytest.mark.parametrize("extra_fwd", [0, 1], ids = ["fla_0.5_six_outputs", "fla_main_seven_outputs"])
def test_opaque_gdn_op_takes_any_fla_return_length(monkeypatch, extra_fwd):
    # fla main (#1731) returns an extra h; a fixed 6-way unpack silently disabled the op.
    import contextlib

    M = _load("_gdn_op")
    if M._gdn_chunk is None:
        pytest.skip("torch.library.custom_op unavailable")
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())

    def fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
        A = torch.zeros(*k.shape[:-1], 64, dtype = k.dtype)
        return (g.float().cumsum(1), v * scale, A, None, None, None) + (None,) * extra_fwd

    def bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, **kw):
        return (do * 0 + 1, do * 0 + 2, do * scale, beta * 0 + 3, g * 0 + 4, None, None, None)

    def l2_fwd(x):
        return x.clone(), x.new_ones(x.shape[:-1], dtype = torch.float32)

    def l2_bwd(x, rstd, dx):
        return dx.clone()

    monkeypatch.setattr(M, "_FLA", (fwd, bwd, l2_fwd, l2_bwd))
    B, T, H, D = 1, 8, 2, 4
    q, k, v = (torch.randn(B, T, H, D, requires_grad = True) for _ in range(3))
    g, beta = (torch.randn(B, T, H, requires_grad = True) for _ in range(2))
    out = M._gdn_chunk(q, k, v, g, beta, 0.5)
    assert len(out) == 7
    torch.testing.assert_close(out[0], v.detach() * 0.5)
    out[0].sum().backward()
    assert torch.all(v.grad == 0.5) and torch.all(q.grad == 1) and torch.all(g.grad == 4)


def test_block_keeps_checkpointing_under_accelerate_device_map_hooks(monkeypatch):
    # A model split over GPUs: accelerate's hook calls `_old_forward`, bound at load to transformers' wrapper. After
    # the block replaced the class forward that wrapper stopped checkpointing (and the block never ran), so every
    # layer kept its activations: Inkling-2-Mini on 2x T4 grew ~0.45 GB per layer and ran out of memory.
    hooks = pytest.importorskip("accelerate.hooks")
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    cls = _toy_class()
    stock = cls.forward
    cls.forward = _like_transformers_5_23(stock)
    layer, calls = _checkpointed_layer(cls)
    hooks.add_hook_to_module(layer, hooks.ModelHook())
    before = cls.forward
    M._wrap(cls, {})
    x = torch.randn(1, 4, 8, requires_grad = True)
    layer(x)
    assert calls == []  # the stale bound wrapper: no checkpoint
    holder = torch.nn.Module()
    holder.layer = layer
    assert M._rebind_hooked_instances(holder, cls, before) == 1
    out = layer(x)
    torch.testing.assert_close(out, layer.proj(x) + x)
    assert calls == [1]
    # Unhooked instances and other classes are left alone.
    plain, plain_calls = _checkpointed_layer(cls)
    holder.plain = plain
    assert M._rebind_hooked_instances(holder, cls, before) == 0
    plain(x)
    assert plain_calls == [1]


def _like_transformers_5_24(forward):
    """transformers >= 5.24: checkpoint only under grad, and clear the renamed `cache` keyword first."""

    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        if (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and type(self).forward is forward_with_checkpointing
        ):
            kwargs["use_cache"] = False
            kwargs["cache"] = None
            return self._gradient_checkpointing_func(
                functools.partial(forward, self, **kwargs), *args
            )
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


def _cache_writing_class():
    class CacheDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            cache = None,
            use_cache = False,
        ):
            if cache is not None:  # stands in for DynamicCache.update
                cache.append(hidden_states.shape[1])
            return self.proj(hidden_states) + hidden_states

    return CacheDecoderLayer


def test_block_checkpoint_shim_keeps_the_5_24_cache_contract(monkeypatch):
    # transformers 5.24 renamed `past_key_values` to `cache` and runs a training-mode layer as is without grad.
    # The shim checkpointed under no_grad and passed `cache` into the block, which wrote it on each run.
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    cls = _cache_writing_class()
    cls.forward = _like_transformers_5_24(cls.forward)
    M._wrap(cls, {})
    layer, calls = _checkpointed_layer(cls)
    layer.train()
    x = torch.randn(1, 4, 8, requires_grad = True)
    cache = []
    with torch.no_grad():  # generate() from a model left in training mode
        out = layer(x, cache = cache, use_cache = True)
    torch.testing.assert_close(out, layer.proj(x) + x)
    assert calls == [] and cache == [4]
    cache = []
    out = layer(x, cache = cache, use_cache = True)  # a training forward handed a cache
    out.sum().backward()
    assert calls == [1] and cache == []
    assert M._has_cache(
        (), {"cache": []}
    )  # cache calls keep the stock forward, as `past_key_values` does


def _like_transformers_5_23_cache(forward):
    """transformers 5.23: checkpoint a training-mode layer even without grad, clearing `past_key_values`."""

    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        if (
            self.gradient_checkpointing
            and self.training
            and type(self).forward is forward_with_checkpointing
        ):
            kwargs["use_cache"] = False
            if kwargs.get("past_key_values") is not None:
                kwargs["past_key_values"] = None
            return self._gradient_checkpointing_func(
                functools.partial(forward, self, **kwargs), *args
            )
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


def test_block_checkpoint_shim_keeps_the_5_23_cache_contract(monkeypatch):
    # The 5.24 no-grad rule is read off the installed wrapper: on 5.23 a training-mode layer under no_grad is
    # still checkpointed with its cache cleared, so the shim must not write a cache stock 5.23 drops.
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)

    class PastDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            past_key_values = None,
            use_cache = False,
        ):
            if past_key_values is not None:
                past_key_values.append(hidden_states.shape[1])
            return self.proj(hidden_states) + hidden_states

    stock_cls = type("StockLayer", (PastDecoderLayer,), {})
    stock_cls.forward = _like_transformers_5_23_cache(PastDecoderLayer.forward)
    PastDecoderLayer.forward = _like_transformers_5_23_cache(PastDecoderLayer.forward)
    M._wrap(PastDecoderLayer, {})
    x = torch.randn(1, 4, 8)
    for cls in (stock_cls, PastDecoderLayer):
        layer, calls = _checkpointed_layer(cls)
        layer.train()
        cache = []
        with torch.no_grad():
            out = layer(x, past_key_values = cache, use_cache = True)
        torch.testing.assert_close(out, layer.proj(x) + x)
        assert (calls, cache) == ([1], []), cls.__name__


def test_block_rebinds_hooked_layers_of_a_second_model(monkeypatch):
    # Two models of one layer class, both dispatched (accelerate hooks bound) before either was patched: the
    # class was wrapped for the first, so the second's rebind was skipped and it ran with no checkpointing.
    hooks = pytest.importorskip("accelerate.hooks")
    M = _load()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.7.1+cu126")
    cls = _toy_class()
    cls.forward = _like_transformers_5_23(cls.forward)
    models, counts = [], []
    for _ in range(2):
        layer, calls = _checkpointed_layer(cls)
        hooks.add_hook_to_module(layer, hooks.ModelHook())
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([layer])
        models.append(model)
        counts.append(calls)
    assert M.patch_block_compile(models[0]) == [cls.__name__]
    assert M.patch_block_compile(models[1]) == []  # already wrapped
    x = torch.randn(1, 4, 8, requires_grad = True)
    for model, calls in zip(models, counts):
        layer = model.layers[0].train()
        torch.testing.assert_close(layer(x), layer.proj(x) + x)
        assert calls == [1]


def test_mask_rebuilt_in_inference_mode_is_safe_for_training():
    M = _load()
    M._MATERIALISED[0] = None
    layer = _MaskDecoderLayer().train()
    hidden = torch.zeros(2, 6, 8)
    M._normalise_mask(layer, hidden, {"attention_mask": torch.tensor([[1] * 6, [1] * 4 + [0] * 2])})
    with torch.inference_mode():
        M._normalise_mask(layer, hidden, {"attention_mask": None})
    mask = M._normalise_mask(layer, hidden, {"attention_mask": None})["attention_mask"]
    weight = torch.randn(8, 8, requires_grad = True)
    (((hidden + 1) @ weight) * mask[:, :, None]).sum().backward()
    assert weight.grad is not None and not mask.is_inference()


def test_a_layer_major_no_compile_refusal_does_not_demote(monkeypatch):
    """A layer-major window runs under torch's fail_on_recompile stance: a cache miss there is a rollback signal for
    the window, not a broken block, so the block keeps its mode and the error reaches the window."""
    M = _load()
    message = (
        "Detected recompile when torch.compile stance is 'fail_on_recompile'. filename: 'x.py'"
    )

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise RuntimeError(message)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = _toy_class()
    M._wrap(cls, {})
    layer = cls()
    with pytest.raises(RuntimeError, match = "fail_on_recompile"):
        layer(torch.randn(2, 4, 8, requires_grad = True))
    assert layer._unsloth_block_mode == M._FIRST_MODE
    assert layer.__dict__.get("_unsloth_block_checked", 0) == 0


def test_layer_major_sees_the_block_compiled_forward_as_compiled(monkeypatch):
    """Layer-major windows wait for torch.compile to settle when the decoder layers run compiled code: the forward
    the block compile installs carries its marker."""
    M = _load()
    spec = importlib.util.spec_from_file_location(
        "_u_layer_major_ga_probe", os.path.join(_DIR, "_layer_major_ga.py")
    )
    lmga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lmga)
    cls = _toy_class()
    layers = torch.nn.ModuleList([cls()])
    assert not lmga._compiled_code(layers)
    M._wrap(cls, {})
    assert lmga._compiled_code(layers)


@needs_compiled_blocks
def test_gemma4_router_padded_mask_does_not_guard_on_the_window(monkeypatch):
    """A padded batch (both band flags False) must not split the dynamic length at the window."""
    M = _load()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import torch._dynamo
    from torch._dynamo.testing import CompileCounter

    scans = []
    _fake_gemma4_router_stack(M, monkeypatch, scans)

    def plain(
        module,
        q,
        k,
        v,
        mask,
        dropout = 0.0,
        scaling = None,
        is_causal = None,
        **kw,
    ):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask = mask, scale = scaling
        )
        return out.transpose(1, 2).contiguous(), None

    zoo = sys.modules[M._FLASH_MODULE]
    monkeypatch.setattr(zoo, "_ORIG_SDPA", [plain], raising = False)
    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    _, attn = _sliding_layer(window = 16, head_dim = 32)

    def block(q, mask):
        return wrapped(attn, q, q, q, mask, scaling = 0.5)[0]

    counter = CompileCounter()
    fn = torch.compile(block, backend = counter, fullgraph = True)
    torch._dynamo.reset()
    M._IN_BLOCK[0] = M._FULL
    try:
        for S in (48, 40, 12, 9, 33):
            q = torch.randn(2, 2, S, 32)
            mask = torch.ones(2, 1, S, S, dtype = torch.bool).tril()
            mask[1, ..., S - 3 :] = False  # right padding on row 1: never a plain band
            mask._unsloth_block_band = False
            mask._unsloth_block_long_band = False
            torch._dynamo.maybe_mark_dynamic(q, 2)
            torch._dynamo.maybe_mark_dynamic(mask, 2)
            torch._dynamo.maybe_mark_dynamic(mask, 3)
            torch.testing.assert_close(fn(q, mask), plain(attn, q, q, q, mask, scaling = 0.5)[0])
    finally:
        M._IN_BLOCK[0] = M._OFF
        torch._dynamo.reset()
    assert counter.frame_count == 1


def _shared_kv_layers(attention_name):
    """Gemma 4's shared K/V: `kind` own computes its K/V, store also keeps them for later layers, read uses them."""

    class Attn(torch.nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.is_kv_shared_layer, self.store_full_length_kv = kind == "read", kind == "store"
            self.q, self.k = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

        def forward(self, x, shared_kv_states):
            if self.is_kv_shared_layer:
                keys, values = shared_kv_states["sliding"]
            else:
                keys = self.k(x).view(x.shape[0], x.shape[1], 2, 4).transpose(1, 2)
                values = keys * 2
            if self.store_full_length_kv:
                shared_kv_states["sliding"] = keys, values
            out = keys.softmax(-1) @ (keys.transpose(-1, -2) @ values)
            return self.q(x) * out.transpose(1, 2).flatten(2)

    Attn.__name__ = Attn.__qualname__ = attention_name

    class KvDecoderLayer(torch.nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.self_attn = Attn(kind)

        def forward(
            self,
            hidden_states,
            shared_kv_states = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(hidden_states, shared_kv_states)

    return KvDecoderLayer


@pytest.mark.parametrize(
    "attention_name, graphs",
    [("Gemma4TextAttention", 2), ("Gemma4UnifiedTextAttention", 2), ("OtherAttention", 3)],
)
def test_shared_kv_layers_compile_once_for_every_length_and_role(
    monkeypatch, attention_name, graphs
):
    """Gemma 4 E2B: layers reading shared K/V compiled again at the second length (the K/V sit in a UserDict, so
    their length was not marked), and the two layers storing K/V compiled graphs of their own."""
    from collections import UserDict
    from torch._dynamo.testing import CompileCounter

    M = _load()
    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()
    cls = _shared_kv_layers(attention_name)
    kinds = ("own", "own", "store", "read", "read")
    torch.manual_seed(0)
    layers, stock = [cls(k) for k in kinds], [cls(k) for k in kinds]
    for a, b in zip(stock, layers):
        b.load_state_dict(a.state_dict())
    M._wrap(cls, {})
    # One group per graph, also for the recompile limit and for rare layer kinds.
    assert len({M._guard_signature(layer) for layer in layers}) == graphs
    # Old torch cannot trace a UserDict; the transformers versions that use one need a newer torch.
    carrier = UserDict if M._ISOLATE_RECOMPILES else dict
    for layer in stock:
        layer.__dict__["_unsloth_block_mode"] = M._OFF

    def step(stack, x):
        shared, h = carrier(), x
        for layer in stack:
            h = layer.train()(h, shared_kv_states = shared)
        h.sum().backward()
        return h, shared

    # Batch 3 and length 4 = the head width: a K/V's width must stay a fixed size.
    for batch, length in ((2, 5), (2, 7), (3, 11), (2, 4), (2, 9)):
        x = torch.randn(batch, length, 8)
        want, want_shared = step(stock, x.clone().requires_grad_())
        out, shared = step(layers, x.clone().requires_grad_())
        torch.testing.assert_close(out, want)
        assert list(shared) == ["sliding"]
        torch.testing.assert_close(shared["sliding"], want_shared["sliding"])
    frames = counter.frame_count
    torch._dynamo.reset()
    assert frames == graphs
    # The role a layer reports outside its compiled call is its own.
    assert [layer.self_attn.store_full_length_kv for layer in layers] == [
        k == "store" for k in kinds
    ]
    for a, b in zip(stock, layers):
        for pa, pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad)


@pytest.mark.parametrize("asked", [False, True])
def test_kv_stored_for_no_layer_are_not_stored(monkeypatch, asked):
    """Gemma 4 12B, 26B, 31B: the last layer of each type stores its K/V though no layer reads them."""
    import types
    from collections import UserDict
    from torch._dynamo.testing import CompileCounter

    M = _load()
    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    torch._dynamo.reset()
    cls = _shared_kv_layers("Gemma4UnifiedTextAttention")
    kinds = ("own", "own", "store")
    torch.manual_seed(0)
    layers, stock = [cls(k) for k in kinds], [cls(k) for k in kinds]
    for a, b in zip(stock, layers):
        b.load_state_dict(a.state_dict())
        b.self_attn.config = types.SimpleNamespace(num_kv_shared_layers = 0)
    M._wrap(cls, {})
    for layer in stock:
        layer.__dict__["_unsloth_block_mode"] = M._OFF
    kwargs = {"return_shared_kv_states": True} if asked else {}
    x = torch.randn(2, 5, 8)
    results = []
    for stack in (stock, layers):
        shared = UserDict() if M._ISOLATE_RECOMPILES else {}
        h = leaf = x.clone().requires_grad_()
        for layer in stack:
            h = layer.train()(h, shared_kv_states = shared, **kwargs)
        h.sum().backward()
        results.append((h, leaf.grad, shared))
    frames = counter.frame_count
    torch._dynamo.reset()
    torch.testing.assert_close(results[1][:2], results[0][:2])
    assert list(results[1][2]) == (["sliding"] if asked else [])
    assert frames == (2 if asked else 1)
    assert [layer.self_attn.store_full_length_kv for layer in layers] == [False, False, True]


def test_a_failed_block_leaves_the_kv_role_alone(monkeypatch):
    from collections import UserDict

    M = _load()

    def failing(fn, **kwargs):
        def compiled(self, *args, **kwargs):
            assert self.self_attn.store_full_length_kv is True
            raise torch.OutOfMemoryError("no memory")

        return compiled

    monkeypatch.setattr(torch, "compile", failing)
    cls = _shared_kv_layers("Gemma4TextAttention")
    M._wrap(cls, {})
    layer = cls("own").train()
    with pytest.raises(torch.OutOfMemoryError):
        layer(torch.randn(2, 5, 8, requires_grad = True), shared_kv_states = UserDict())
    assert layer.self_attn.store_full_length_kv is False


def test_recompile_limit_counts_the_module_mixes(monkeypatch):
    """A dynamic 4-bit Gemma 4 E2B has 8 mixes of 4-bit / 16-bit parts and K/V roles; counted as 2 kinds, it hit the
    limit in DPO and ran new shapes uncompiled."""
    M = _load()

    class QuantizedLinear(torch.nn.Linear):
        pass

    class MLP(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.down_proj = linear(8, 8)

    class MixDecoderLayer(torch.nn.Module):
        def __init__(self, linear, store):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.is_kv_shared_layer, self.self_attn.store_full_length_kv = False, store
            self.mlp = MLP(linear)

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(
        MixDecoderLayer(linear, store)
        for linear in (QuantizedLinear, torch.nn.Linear)
        for store in (False, False, True)
    )
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    config = torch._dynamo.config
    limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    monkeypatch.setattr(config, limit, 8)
    M.patch_block_compile(model)
    assert M._CLASS_KINDS[MixDecoderLayer] == 4
    if not M._ISOLATE_RECOMPILES:
        assert getattr(config, limit) == 4 * 4
