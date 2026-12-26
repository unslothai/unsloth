# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""UNSLOTH_GGUF_LORA_INT8=1: a packed GGUF LoRA base runs its frozen GEMMs on the rotated int8 kernels (dispatch,
fallback, eager preparation and its GPU memory check; CPU, with the int8 kernels stubbed)."""

import types

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _packed_linear(
    rows = 256,
    cols = 256,
    prepared = True,
):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(0).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    raw[:, 0:2] = np.array([1e-3], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    m = gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.float32)
    if prepared:
        m.__dict__["_unsloth_gguf_int8_ok"] = True  # as prepare_gguf_int8 marks an accepted layer
    return m


class _Fake:
    """Stand-in for kernels.int8_lora: records calls, returns the dense product (+ delta)."""

    _MIN_ROWS = 4

    def __init__(self):
        self.calls = []
        self.wqts = []

    def quantize_weight(self, w):
        self.calls.append("quantize")
        return w.clone(), torch.ones(w.shape[0])

    def int8_lora_fwd(
        self,
        x,
        wq,
        ws,
        delta = None,
    ):
        self.calls.append("fwd" if delta is None else "fwd+delta")
        y = x @ wq.t()
        return y if delta is None else y + delta

    def int8_lora_dgrad(self, dy, wq, ws, wqt, delta):
        self.calls.append("dgrad" if delta is None else "dgrad+delta")
        self.wqts.append(wqt)
        dy.data_ptr()  # as the raw-pointer kernels read it
        y = dy @ wq
        return y if delta is None else y + delta

    def dequantize_weight(
        self,
        wq,
        ws,
        dtype,
        torch_only = False,
    ):
        self.calls.append("dequantize_torch" if torch_only else "dequantize")
        return wq.to(dtype)


@pytest.fixture
def fake(monkeypatch):
    k = _Fake()
    monkeypatch.setattr(gp, "_int8_kernels", lambda: k)
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8", True)
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: None)
    monkeypatch.delenv("UNSLOTH_GGUF_LORA_INT8", raising = False)
    # The stand-in models have no fused LoRA modules: auto counts every LoRA base as a fused-kernel caller.
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: None)
    # CPU tensors stand in for CUDA ones
    monkeypatch.setattr(
        gp.GgufInt8PackedState,
        "_int8",
        lambda self, X: X.dtype == torch.float32
        and X.numel() // X.shape[-1] >= k._MIN_ROWS
        and self._codes() is not None,
    )
    return k


def test_state_class_follows_the_prepared_flag(fake):
    # The switch applies when preparing (prepare_gguf_int8); a layer runs int8 only once accepted there.
    m = _packed_linear()
    assert type(m.mxfp4_quant_state()) is gp.GgufInt8PackedState
    m.__dict__["_unsloth_gguf_int8_ok"] = False
    assert type(m.mxfp4_quant_state()) is gp.GgufPackedState


def test_refused_layers_keep_the_packed_state(monkeypatch, fake):
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: "permuted input")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState


def test_unprepared_layers_never_run_int8(fake):
    # Plain PEFT, a lazy first call or a layer added later: no codes without prepare_gguf_int8's checks.
    m = _packed_linear(prepared = False)
    assert type(m.mxfp4_quant_state()) is gp.GgufPackedState and fake.calls == []


def test_block_swapped_layers_are_skipped(monkeypatch, fake):
    from unsloth.models import float8_training

    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    monkeypatch.setattr(
        float8_training, "_block_swapped_modules", lambda model, modules = None: {id(bases[1])}
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(b) for b in bases])) == 1
    assert type(bases[1].mxfp4_quant_state()) is gp.GgufPackedState
    assert "_unsloth_gguf_int8_codes" not in bases[1].__dict__


def test_dispatch_and_fallback(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    w = m.dequantize_weight(torch.float32)
    W = m.weight_packed
    X = torch.randn(8, 256)
    dY = torch.randn(8, 256)
    torch.testing.assert_close(st.matmul(X, W), X @ w.t())
    torch.testing.assert_close(st.matmul(dY, W.t()), dY @ w)
    XA, Bt = torch.randn(8, 4), torch.randn(4, 256)
    torch.testing.assert_close(st.lora_first(X, W, XA, Bt, 0.5), X @ w.t() + 0.5 * XA @ Bt)
    d = torch.randn(8, 256)
    torch.testing.assert_close(st.dgrad_accum(dY, W, d.clone()), dY @ w + d)
    torch.testing.assert_close(st.dgrad(dY, W), dY @ w)
    assert fake.calls == ["quantize", "fwd", "dgrad", "fwd+delta", "dgrad+delta", "dgrad"]
    # under the row floor: the packed path, no int8 call
    fake.calls.clear()
    plain = gp.GgufPackedState(m)
    torch.testing.assert_close(st.matmul(X[:2], W), plain.matmul(X[:2], W))
    torch.testing.assert_close(st.dgrad(dY[:2], W), plain.matmul(dY[:2], W.t()))
    assert fake.calls == []


def test_cache_t_keeps_the_transposed_codes_for_dgrad(monkeypatch, fake):
    # UNSLOTH_INT8_LORA_CACHE_T=1: every dgrad call site gets the kept wq.T instead of transposing per call.
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    W = m.weight_packed
    dY, d = torch.randn(8, 256), torch.randn(8, 256)
    st.dgrad(dY, W)
    assert fake.wqts == [None]  # off (the default): transposed in the kernel call
    m.__dict__.pop("_unsloth_gguf_int8_codes")
    fake.wqts.clear()
    fake._CACHE_T = True
    fake._fp8 = types.SimpleNamespace(fp8_transpose = lambda w: w.t().contiguous())
    w = m.dequantize_weight(torch.float32)
    torch.testing.assert_close(st.matmul(dY, W.t()), dY @ w)
    torch.testing.assert_close(
        st.lora_first(dY, W.t(), torch.randn(8, 4), torch.zeros(4, 256), 0.5), dY @ w
    )
    torch.testing.assert_close(st.dgrad_accum(dY, W, d.clone()), dY @ w + d)
    torch.testing.assert_close(st.dgrad(dY, W), dY @ w)
    wq, _ = st._codes()
    assert len(fake.wqts) == 4
    assert all(t is not None and torch.equal(t, wq.t()) and t.is_contiguous() for t in fake.wqts)
    # traced code reads the prepared transpose too
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._codes_t() is fake.wqts[0]


def test_prepare_budgets_the_cached_transpose(monkeypatch, fake):
    # UNSLOTH_INT8_LORA_CACHE_T=1 keeps one more byte per weight: the memory check counts it.
    fake._CACHE_T = True
    fake._fp8 = types.SimpleNamespace(fp8_transpose = lambda w: w.t().contiguous())
    base = _packed_linear(prepared = False)
    codes = 256 * (256 + 4)
    transient = 256 * (2 * 256 + 12 * 256)
    free = codes + transient + gp._GGUF_INT8_VRAM_MARGIN + 1024  # enough without the transpose only
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, 1 << 40))
    monkeypatch.setattr(gp, "_gguf_int8_usable_bytes", lambda device: free)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert fake.calls == []
    base = _packed_linear(prepared = False)
    free += 256 * 256
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 1


def test_traced_code_never_quantizes(monkeypatch, fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._codes() is None and fake.calls == []
    monkeypatch.setattr(gp, "_compiling", lambda: False)
    assert st._codes() is not None and fake.calls == ["quantize"]
    # prepared codes are read under tracing
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._codes() is not None and fake.calls == ["quantize"]


class _Lora(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base


def test_prepare_quantizes_lora_bases_once(monkeypatch, fake):
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    model = nn.ModuleList(
        [_Lora(b) for b in bases] + [_packed_linear(prepared = False)]
    )  # the last one has no LoRA
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 2
    assert fake.calls == ["quantize", "quantize"]
    assert gp.prepare_gguf_int8(model) == 0  # already prepared


def test_prepare_skips_when_the_codes_do_not_fit(monkeypatch, fake, capsys):
    base = _packed_linear(prepared = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 20, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert "stays as is" in capsys.readouterr().out
    assert fake.calls == []
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState


def test_prepare_is_a_no_op_when_off(monkeypatch, fake):
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8", False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(_packed_linear(prepared = False))])) == 0
    assert fake.calls == []


def test_reload_requantizes(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    X = torch.randn(8, 256)
    st.matmul(X, m.weight_packed)
    # an in-place write to the packed weight (as load_state_dict does) invalidates the codes
    with torch.no_grad():
        m.weight_packed.zero_()
    torch.testing.assert_close(st.matmul(X, m.weight_packed), torch.zeros(8, 256))
    assert fake.calls == ["quantize", "fwd", "quantize", "fwd"]


def test_load_state_dict_replaces_prepared_codes(monkeypatch, fake):
    src, dst = _packed_linear(), _packed_linear()
    with torch.no_grad():
        src.weight_packed.zero_()
    dst.mxfp4_quant_state()._codes()
    dst.load_state_dict(src.state_dict())
    assert fake.calls == ["quantize", "quantize"]
    # compiled code reads the reloaded codes without requantizing
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    wq, _ = dst.mxfp4_quant_state()._codes()
    assert torch.count_nonzero(wq) == 0 and fake.calls == ["quantize", "quantize"]


def test_codes_on_another_device_are_redone(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    st._codes()
    codes = m.__dict__["_unsloth_gguf_int8_codes"]
    m.__dict__["_unsloth_gguf_int8_codes"] = (codes[0], codes[1], codes[2].to("meta"), codes[3])
    assert st._codes()[0].device.type == "cpu"
    assert fake.calls == ["quantize", "quantize"]


def test_device_move_drops_codes(fake):
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    m.to(torch.float32)  # same device: codes kept
    assert "_unsloth_gguf_int8_codes" in m.__dict__
    m.to("meta")
    assert "_unsloth_gguf_int8_codes" not in m.__dict__


def test_prepare_rolls_back_on_oom(monkeypatch, fake, capsys):
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    real = fake.quantize_weight

    def quantize(w):
        if fake.calls:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return real(w)

    monkeypatch.setattr(fake, "quantize_weight", quantize)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(b) for b in bases])) == 0
    assert "ran out of GPU memory" in capsys.readouterr().out
    for b in bases:
        assert "_unsloth_gguf_int8_codes" not in b.__dict__
        assert type(b.mxfp4_quant_state()) is gp.GgufPackedState


def test_prepare_leaves_the_writer_of_the_huge_activation_packed(monkeypatch, fake):
    from unsloth.models import float8_training as f8t

    bases = [_packed_linear(prepared = False) for _ in range(2)]
    monkeypatch.setattr(f8t, "int8_exact_linears", lambda model: frozenset({id(bases[0])}))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(b) for b in bases])) == 1
    assert "_unsloth_gguf_int8_codes" not in bases[0].__dict__
    assert "_unsloth_gguf_int8_codes" in bases[1].__dict__


def test_codes_that_do_not_fit_cost_no_probe(monkeypatch, fake):
    from unsloth.models import float8_training as f8t

    def never(model):
        raise AssertionError("no probe expected here")

    monkeypatch.setattr(f8t, "int8_exact_linears", never)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (0, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(_packed_linear(prepared = False))])) == 0


def test_prepare_budgets_the_largest_layer_decode(monkeypatch, fake, capsys):
    base = _packed_linear(prepared = False)
    codes = 256 * (256 + 4)
    # enough for the codes and the margin, not for the decode temporaries
    free = codes + gp._GGUF_INT8_VRAM_MARGIN + 1024
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert fake.calls == []


def test_refusal_needs_out_features_multiple_of_8(monkeypatch):
    from unsloth.kernels import int8_lora

    monkeypatch.setattr(int8_lora, "int8_lora_supported", lambda device: None)
    packed = types.SimpleNamespace(dim = lambda: 2, is_cuda = True, device = "cuda")

    def layer(out_features):
        return types.SimpleNamespace(
            _parameters = {"weight_packed": packed},
            input_permutation = None,
            shape = (out_features, 256),
        )

    assert gp._gguf_int8_refusal(layer(256)) is None
    assert gp._gguf_int8_refusal(layer(132)) is not None


def test_sm75_takes_fp16_only(monkeypatch):
    # bf16 inputs on T4 (autocast, or a layer cast after preparation) keep the packed path.
    monkeypatch.setattr(gp, "_int8_kernels", lambda: _Fake())
    st = gp.GgufInt8PackedState(_packed_linear())
    st.fp16_only = True
    monkeypatch.setattr(gp.GgufInt8PackedState, "_codes", lambda self: (None, None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gp, "_compiling", lambda: True)  # skip the eager raw-pointer guard on CPU
    X = torch.empty(8, 256, dtype = torch.bfloat16)
    assert st._int8(X) is False
    st.fp16_only = False
    assert st._int8(X) is True


def test_autocast_does_not_change_the_codes(fake):
    m = _packed_linear()
    seen = []
    fake.quantize_weight = lambda w: seen.append(torch.is_autocast_enabled("cpu")) or (
        w.clone(),
        torch.ones(w.shape[0]),
    )
    with torch.autocast("cpu", dtype = torch.bfloat16):
        m.mxfp4_quant_state()._codes()
    assert seen == [False]


def test_inference_mode_weight(fake):
    with torch.inference_mode():
        m = _packed_linear()
    assert m.mxfp4_quant_state()._codes() is not None


def test_densify_drops_the_codes(fake):
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    gp._densify_in_place(m)
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def test_lora_first_fallback_keeps_the_packed_order(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    X, XA, Bt = torch.randn(2, 256), torch.randn(2, 4), torch.randn(4, 256)
    # Under the row floor, training: the LoRA term first, the base GEMM adds onto it.
    delta = torch.empty(2, 256).addmm_(XA, Bt, alpha = 0.5, beta = 0)
    expected = torch.nn.functional.linear(X, m.dequantize_weight(X.dtype), delta)
    assert torch.equal(st.lora_first(X, m.weight_packed, XA, Bt, 0.5), expected)
    # Outside training: base product, then the LoRA term by addmm.
    m.eval()
    expected = gp.GgufPackedState(m).matmul(X, m.weight_packed).addmm_(XA, Bt, alpha = 0.5)
    assert torch.equal(st.lora_first(X, m.weight_packed, XA, Bt, 0.5), expected)
    assert fake.calls == []


def test_fake_tensors_keep_the_packed_path(monkeypatch):
    k = _Fake()
    monkeypatch.setattr(gp, "_int8_kernels", lambda: k)
    from torch._subclasses.fake_tensor import FakeTensorMode

    st = gp.GgufInt8PackedState(_packed_linear())
    with FakeTensorMode():
        X = torch.empty(4096, 256, dtype = torch.bfloat16, device = "cuda")
    assert X.is_cuda
    assert st._int8(X) is False
    assert k.calls == []


@pytest.mark.parametrize(
    "value, mode",
    [
        (None, (True, True)),
        ("", (True, True)),
        ("auto", (True, True)),
        (" Auto ", (True, True)),
        ("1", (True, False)),
        ("on", (True, False)),
        ("0", (False, False)),
        ("off", (False, False)),
        ("bogus", (False, False)),
    ],
)
def test_env_modes(value, mode):
    assert gp._gguf_int8_mode(value) == mode


def _auto(
    monkeypatch,
    capability,
    free,
    total = 24 << 30,
):
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, total))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(total_memory = total),
    )


def test_auto_only_on_a_measured_gpu_class(monkeypatch, fake):
    _auto(monkeypatch, (9, 0), 1 << 40)
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert fake.calls == [] and type(base.mxfp4_quant_state()) is gp.GgufPackedState


def test_auto_on_sm89_with_room(monkeypatch, fake, capsys):
    _auto(monkeypatch, (8, 9), 1 << 40)
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 1
    assert "UNSLOTH_GGUF_LORA_INT8=0" in capsys.readouterr().out
    assert type(base.mxfp4_quant_state()) is gp.GgufInt8PackedState


def test_auto_keeps_a_quarter_of_the_card_to_train(monkeypatch, fake, capsys):
    free = 3 << 30
    _auto(monkeypatch, (8, 9), free)
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert "UNSLOTH_GGUF_LORA_INT8=1 forces it" in capsys.readouterr().out
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
    forced = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(forced)])) == 1


@pytest.mark.parametrize("hidden, prepared", [(1024, 0), (2048, 1), (2560, 1), (None, 1)])
def test_auto_skips_models_below_the_int8_hidden_floor(monkeypatch, fake, hidden, prepared):
    # Qwen3-0.6B (hidden 1024): the codes cost a byte per weight and the int8 GEMMs were measured slower there, as
    # for the 16-bit int8 LoRA base, so auto keeps the packed path; an unknown width is not refused.
    fake.min_hidden = lambda device = None: 2048
    _auto(monkeypatch, (7, 5), 1 << 40, total = 16 << 30)
    base = _packed_linear(prepared = False)
    model = nn.ModuleList([_Lora(base)])
    model.config = types.SimpleNamespace(hidden_size = hidden)
    assert gp.prepare_gguf_int8(model) == prepared
    assert fake.calls == (["quantize"] if prepared else [])
    assert type(base.mxfp4_quant_state()) is (
        gp.GgufInt8PackedState if prepared else gp.GgufPackedState
    )
    assert "_unsloth_gguf_packed_home" not in base.__dict__  # blocks stay put (CPU stand-in)
    if not prepared:
        # UNSLOTH_GGUF_LORA_INT8=1 still forces a narrow model.
        monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
        assert gp.prepare_gguf_int8(model) == 1


def test_auto_hidden_floor_reads_the_config_through_wrappers(monkeypatch, fake):
    fake.min_hidden = lambda device = None: 2048
    _auto(monkeypatch, (8, 9), 1 << 40)
    inner = nn.ModuleList([_Lora(_packed_linear(prepared = False))])
    inner.config = types.SimpleNamespace(text_config = types.SimpleNamespace(hidden_size = 1024))
    wrapper = nn.Module()
    wrapper.base_model = inner
    assert gp.prepare_gguf_int8(wrapper) == 0


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize("free_gib, prepared", [(16, 1), (7, 0)])
def test_auto_on_consumer_blackwell_keeps_the_memory_margin(
    monkeypatch, fake, capability, free_gib, prepared
):
    # 32 GB: int8 when a quarter of the card stays free beyond the codes, packed on a near-full card.
    _auto(monkeypatch, capability, free_gib << 30, total = 32 << 30)
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == prepared
    assert type(base.mxfp4_quant_state()) is (
        gp.GgufInt8PackedState if prepared else gp.GgufPackedState
    )


@pytest.mark.parametrize(
    "capability, name, ok",
    [
        ((8, 9), "NVIDIA L40S", True),
        ((8, 9), "NVIDIA GeForce RTX 4090", True),
        ((8, 6), "NVIDIA GeForce RTX 3090", True),
        ((8, 6), "NVIDIA RTX A6000", False),
        ((8, 0), "NVIDIA A100-SXM4-80GB", True),
        ((8, 0), "NVIDIA A100 80GB PCIe", True),
        ((8, 0), "NVIDIA A30", False),
        ((9, 0), "NVIDIA H100 80GB HBM3", False),
        ((12, 0), "NVIDIA GeForce RTX 5090", True),
        ((12, 0), "NVIDIA RTX PRO 6000 Blackwell", True),
        ((12, 1), "NVIDIA GB10", True),
        ((10, 0), "NVIDIA B200", False),
        ((7, 5), "NVIDIA GeForce RTX 2080 Ti", True),
        ((7, 5), "Tesla T4", True),
    ],
)
def test_auto_classes(monkeypatch, capability, name, ok):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: name)
    qwen3 = types.SimpleNamespace(
        config = types.SimpleNamespace(model_type = "qwen3", hidden_size = 4096)
    )
    assert gp._gguf_int8_auto_class_ok("cuda:0", qwen3) is ok


@pytest.mark.parametrize(
    "model_type, hidden, ok",
    [("qwen3", 4096, True), ("qwen3", 1024, False), ("gemma4", 4096, False), (None, 4096, False)],
)
def test_auto_on_a100_only_for_measured_families(monkeypatch, model_type, hidden, ok):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NVIDIA A100-SXM4-80GB")
    config = types.SimpleNamespace(model_type = model_type, hidden_size = hidden)
    model = types.SimpleNamespace(config = config)
    assert gp._gguf_int8_auto_class_ok("cuda:0", model) is ok
    # sm_89 stays any family, as measured before.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    assert gp._gguf_int8_auto_class_ok("cuda:0", model) is True


def test_auto_on_a100_reads_the_config_through_wrappers(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NVIDIA A100-SXM4-80GB")
    inner = nn.Module()
    inner.config = types.SimpleNamespace(model_type = "qwen3", hidden_size = 4096)
    wrapper = nn.Module()
    wrapper.module = inner
    assert gp._gguf_int8_auto_class_ok("cuda:0", wrapper) is True


def test_lora_bases_outside_the_fused_kernels_are_prepared(monkeypatch, fake):
    # FastModel's PEFT forward, bias = "all" or dropout call the base layer itself: it runs int8 there too.
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(b) for b in bases])) == 2
    assert all(type(b.mxfp4_quant_state()) is gp.GgufInt8PackedState for b in bases)
    assert fake.calls == ["quantize", "quantize"]


def test_fused_bases_follow_the_patched_modules():
    from unsloth.models import llama

    class _Proj(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(4, 4)

    attn = nn.Module()
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(attn, name, _Proj())
    attn.apply_qkv = llama.apply_lora_qkv  # QKV fused, O not
    fused = gp._gguf_int8_fused_bases(nn.ModuleList([attn]))
    assert fused == {
        id(attn.q_proj.base_layer),
        id(attn.k_proj.base_layer),
        id(attn.v_proj.base_layer),
    }


def test_auto_keeps_bases_outside_the_fused_kernels_packed(monkeypatch, fake):
    # Auto: only the fused-kernel bases; =1 also runs the others through forward.
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    _auto(monkeypatch, (8, 9), 1 << 40)
    assert gp.prepare_gguf_int8(model) == 1
    assert type(bases[1].mxfp4_quant_state()) is gp.GgufPackedState
    assert bases[1].__dict__.get("_unsloth_gguf_int8_auto_refused") is True
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
    assert gp.prepare_gguf_int8(model) == 1
    assert all(type(b.mxfp4_quant_state()) is gp.GgufInt8PackedState for b in bases)
    assert fake.calls == ["quantize", "quantize"]


def test_switch_to_auto_drops_bases_outside_the_fused_kernels(monkeypatch, fake):
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 2  # =1
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    _auto(monkeypatch, (8, 9), 1 << 40)
    gp.prepare_gguf_int8(model)
    assert bases[0].__dict__["_unsloth_gguf_int8_ok"] is True
    assert bases[1].__dict__["_unsloth_gguf_int8_ok"] is False
    assert "_unsloth_gguf_int8_codes" not in bases[1].__dict__
    assert type(bases[1].mxfp4_quant_state()) is gp.GgufPackedState
    # Back to =1: prepared again.
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
    gp.prepare_gguf_int8(model)
    assert bases[1].__dict__["_unsloth_gguf_int8_ok"] is True


def test_fsdp2_gate_frees_codes_without_fused_layers(fake):
    from unsloth.models import fsdp2

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    assert fsdp2._gate_fused_lora(None, model, {}, nn.Module) == 0
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def test_switch_to_auto_frees_every_code_before_restoring_blocks(monkeypatch, fake):
    bases = [_packed_linear(prepared = False) for _ in range(3)]
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 3
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    _auto(monkeypatch, (8, 9), 1 << 40)
    seen = []
    restore = gp._restore_gguf_packed
    monkeypatch.setattr(
        gp,
        "_restore_gguf_packed",
        lambda b: seen.append([("_unsloth_gguf_int8_codes" in x.__dict__) for x in bases[1:]])
        or restore(b),
    )
    gp.prepare_gguf_int8(model)
    assert seen and all(not any(row) for row in seen)


def test_switch_to_auto_after_a_restore_oom_can_be_forced_again(monkeypatch, fake):
    bases = [_packed_linear(prepared = False), _packed_linear(prepared = False)]
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 2
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    _auto(monkeypatch, (8, 9), 1 << 40)

    def oom(base):
        raise torch.cuda.OutOfMemoryError("restore")

    # Blocks in host RAM are refused, as a CPU weight is.
    monkeypatch.setattr(
        gp,
        "_gguf_int8_refusal",
        lambda m: "weight not on a CUDA device"
        if "_unsloth_gguf_packed_home" in m.__dict__
        else None,
    )
    for b in bases:
        b.__dict__["_unsloth_gguf_packed_home"] = b.weight_packed.device
    with monkeypatch.context() as mp:
        mp.setattr(gp, "_restore_gguf_packed", oom)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            gp.prepare_gguf_int8(model)
    assert bases[1].__dict__["_unsloth_gguf_int8_ok"] is False
    # Memory back: the next prepare (Auto or =1) restores the blocks first.
    gp.prepare_gguf_int8(model)
    assert "_unsloth_gguf_packed_home" not in bases[1].__dict__
    bases[1].__dict__["_unsloth_gguf_packed_home"] = bases[1].weight_packed.device
    with monkeypatch.context() as mp:
        mp.setattr(gp, "_restore_gguf_packed", oom)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            gp.prepare_gguf_int8(model)
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", False)
    gp.prepare_gguf_int8(model)
    assert bases[1].__dict__["_unsloth_gguf_int8_ok"] is True


@pytest.mark.parametrize("path", ["fsdp1", "fsdp2"])
def test_fsdp_stays_off_for_bases_outside_the_fused_kernels(monkeypatch, fake, path):
    # The next for_training (after a rollout too) must not rebuild full codes on every rank.
    from unsloth.models import llama

    bases = [_packed_linear(prepared = False)]
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 1
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: set())
    if path == "fsdp1":
        llama._decline_fused_lora_for_fsdp(model, reason = "test")
    else:
        gp.drop_gguf_int8_outside_fused(model)
    assert gp.prepare_gguf_int8(model) == 0
    assert "_unsloth_gguf_int8_codes" not in bases[0].__dict__


def test_fsdp_keeps_codes_only_under_the_fused_kernels(monkeypatch, fake):
    bases = [_packed_linear(), _packed_linear()]
    for b in bases:
        b.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(b) for b in bases])
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(bases[0])})
    gp.drop_gguf_int8_outside_fused(model)
    assert "_unsloth_gguf_int8_codes" in bases[0].__dict__
    assert bases[1].__dict__["_unsloth_gguf_int8_ok"] is False
    assert "_unsloth_gguf_int8_codes" not in bases[1].__dict__


def test_batched_input_gradients_skip_the_raw_pointer_kernels(fake):
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    X = torch.randn(8, 256, requires_grad = True)
    y = m(X)
    G = torch.randn(3, 8, 256)
    (dX,) = torch.autograd.grad(y, X, G, is_grads_batched = True)
    torch.testing.assert_close(dX, G @ w)
    assert "dgrad" not in fake.calls and "dequantize_torch" in fake.calls


def test_forward_runs_int8_with_an_int8_input_gradient(fake):
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    m.bias = nn.Parameter(torch.randn(256))
    X = torch.randn(2, 4, 256, requires_grad = True)
    y = m(X)
    torch.testing.assert_close(y, X @ w.t() + m.bias)
    dY = torch.randn_like(y)
    y.backward(dY)
    torch.testing.assert_close(X.grad, dY @ w)
    torch.testing.assert_close(m.bias.grad, dY.sum((0, 1)))
    assert fake.calls == ["quantize", "fwd", "dgrad"]
    # no grad: one int8 forward, no autograd node
    fake.calls.clear()
    with torch.no_grad():
        torch.testing.assert_close(m(X), X @ w.t() + m.bias)
    assert fake.calls == ["fwd"]


def test_forward_output_takes_an_in_place_update(fake):
    # PEFT's mixed adapter batches add the LoRA term into the base output in place.
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    X = torch.randn(2, 4, 256, requires_grad = True)
    y = m(X)
    y.add_(1.0)
    y.backward(torch.ones_like(y))
    torch.testing.assert_close(X.grad, torch.ones(2, 4, 256) @ w)
    assert fake.calls == ["quantize", "fwd", "dgrad"]


def test_eager_eval_with_resident_blocks_stays_packed(fake):
    # A rollout keeps the codes but restores the blocks: eval reads them, as compiled code does.
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    m.mxfp4_quant_state()._codes()
    m.eval()
    X = torch.randn(8, 256)
    torch.testing.assert_close(m(X), X @ w.t())
    assert "fwd" not in fake.calls


def test_traced_forward_runs_int8_only_in_training(monkeypatch, fake):
    # Traced code has no row floor: a compiled eval / rollout decode keeps the packed path.
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    m.mxfp4_quant_state()._codes()  # traced code reads only codes quantized eagerly
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    X = torch.randn(8, 256)  # over the stand-in's row floor, which traced code would not apply
    m.eval()
    torch.testing.assert_close(m(X), X @ w.t())
    assert "fwd" not in fake.calls
    m.train()
    torch.testing.assert_close(m(X), X @ w.t())
    assert fake.calls[-1] == "fwd"
    # Blocks in host RAM: the codes, not a traced copy of the blocks.
    m.eval()
    fake.calls.clear()
    _offloaded(m)
    torch.testing.assert_close(m(X), X @ w.t())
    assert fake.calls == ["fwd"]


def test_forward_of_a_wrong_width_never_reaches_the_kernels(fake):
    m = _packed_linear()
    with pytest.raises(RuntimeError):
        m(torch.randn(8, 128))
    assert "fwd" not in fake.calls


def test_forward_under_the_row_floor_or_unprepared_stays_packed(fake):
    m = _packed_linear()
    w = m.dequantize_weight(torch.float32)
    X = torch.randn(2, 256)  # 2 rows < the stand-in floor of 4
    torch.testing.assert_close(m(X), X @ w.t())
    assert fake.calls == []
    m.__dict__["_unsloth_gguf_int8_ok"] = False
    torch.testing.assert_close(m(torch.randn(8, 256)).shape, torch.Size([8, 256]))
    assert fake.calls == []


def test_the_budget_honours_the_process_memory_cap(monkeypatch, fake, capsys):
    from unsloth.models import _utils

    base = _packed_linear(prepared = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    # The driver reports plenty free; the process cap leaves 1 MiB.
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: 1 << 20)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert "stays as is" in capsys.readouterr().out and fake.calls == []


def test_auto_margin_is_a_quarter_of_the_capped_card(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(total_memory = 80 << 30),
    )
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device = None: 0.5, raising = False
    )
    assert gp._gguf_int8_auto_margin("cuda:0") == 10 << 30


def test_kill_switch_set_after_import(monkeypatch, fake):
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8_AUTO", True)  # the import-time default
    monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "0")
    base = _packed_linear(prepared = False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert fake.calls == [] and "_unsloth_gguf_int8_ok" not in base.__dict__


def test_adapter_only_load_keeps_the_codes(fake):
    # PEFT loads adapters with strict = False: the packed base is not written, so its codes still hold.
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    codes = m.__dict__["_unsloth_gguf_int8_codes"]
    m.load_state_dict({}, strict = False)
    assert m.__dict__["_unsloth_gguf_int8_codes"] is codes and fake.calls == ["quantize"]


def test_reload_onto_a_refused_weight_runs_packed(monkeypatch, fake):
    src, dst = _packed_linear(), _packed_linear()
    dst.mxfp4_quant_state()._codes()
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: "weight not on a CUDA device")
    dst.load_state_dict(src.state_dict())
    assert fake.calls == ["quantize"]
    assert dst.__dict__["_unsloth_gguf_int8_ok"] is False
    assert "_unsloth_gguf_int8_codes" not in dst.__dict__
    assert type(dst.mxfp4_quant_state()) is gp.GgufPackedState


def test_reload_oom_runs_packed(monkeypatch, fake, capsys):
    src, dst = _packed_linear(), _packed_linear()
    dst.mxfp4_quant_state()._codes()
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def quantize(w):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(fake, "quantize_weight", quantize)
    dst.load_state_dict(src.state_dict())
    assert "runs packed" in capsys.readouterr().out
    assert dst.__dict__["_unsloth_gguf_int8_ok"] is False
    assert type(dst.mxfp4_quant_state()) is gp.GgufPackedState


def test_restore_for_inference_drops_the_codes(monkeypatch, fake):
    from unsloth.models import float8_training

    # Through prepare_gguf_int8, as in a real run: restore only walks a model prepare marked.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    m = _packed_linear(prepared = False)
    model = nn.ModuleList([_Lora(m)])
    assert gp.prepare_gguf_int8(model) == 1
    m.mxfp4_quant_state()._codes()
    float8_training.restore_fp8_lora_for_inference(model)
    assert not {"_unsloth_gguf_int8_codes", "_unsloth_gguf_int8_ok", "_unsloth_packed_state"} & set(
        m.__dict__
    )
    assert type(m.mxfp4_quant_state()) is gp.GgufPackedState


def test_restore_for_inference_skips_models_prepare_never_marked(fake):
    from unsloth.models import float8_training

    model = nn.ModuleList([_Lora(_packed_linear(prepared = False))])
    walked = []
    original = model.modules
    model.modules = lambda: walked.append(True) or original()
    float8_training.restore_fp8_lora_for_inference(model)
    float8_training.restore_fp8_lora_for_inference(model)
    assert walked == []


def test_traced_calls_have_no_row_floor(monkeypatch):
    # A row-count branch in traced code specializes the graph on the batch size.
    k = _Fake()
    monkeypatch.setattr(gp, "_int8_kernels", lambda: k)
    m = _packed_linear()
    st = gp.GgufInt8PackedState(m)
    monkeypatch.setattr(gp.GgufInt8PackedState, "_codes", lambda self: (None, None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._int8(torch.randn(1, 256, dtype = torch.float16))


def test_dgrad_accum_fallback_accumulates_in_one_addmm(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    g = torch.Generator().manual_seed(0)
    dY = torch.randn(64, 256, generator = g).bfloat16()
    delta = torch.randn(64, 256, generator = g).bfloat16()
    w = m.dequantize_weight(torch.bfloat16)
    # bf16 is not the stub's int8 dtype: the packed fallback, rounded once like the packed LoRA path
    out = st.dgrad_accum(dY, m.weight_packed, delta.clone())
    torch.testing.assert_close(out, delta.clone().addmm_(dY, w), rtol = 0, atol = 0)
    assert fake.calls == []


def test_inference_mode_reload_requantizes(fake):
    # Inference tensors have no version counter: a reload of the packed key must still drop the old codes.
    with torch.inference_mode():
        src, dst = _packed_linear(), _packed_linear()
        src.weight_packed.zero_()
    dst.mxfp4_quant_state()._codes()
    with torch.inference_mode():
        dst.load_state_dict(src.state_dict())
    wq, _ = dst.mxfp4_quant_state()._codes()
    assert torch.count_nonzero(wq) == 0 and fake.calls == ["quantize", "quantize"]


def test_generate_inside_training_keeps_the_codes(monkeypatch, fake):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    m = _packed_linear(prepared = False)
    model = nn.ModuleList([_Lora(m)])
    assert gp.prepare_gguf_int8(model) == 1
    m.mxfp4_quant_state()._codes()
    with gp.keep_gguf_int8_codes():
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_int8_codes" in m.__dict__ and fake.calls == ["quantize"]
    with gp.keep_gguf_int8_codes(False):
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_int8_codes" not in m.__dict__


@pytest.mark.parametrize("training", [True, False])
def test_fast_generate_keeps_the_codes_only_when_training_resumes(monkeypatch, training):
    from unsloth.models import llama

    seen = []

    class _Stop(Exception):
        pass

    def for_inference(model):
        seen.append(gp._KEEP_GGUF_INT8_CODES.get())
        raise _Stop

    monkeypatch.setattr(llama.FastLlamaModel, "for_inference", staticmethod(for_inference))
    stub = nn.Linear(2, 2).train(training)
    with pytest.raises(_Stop):
        llama.unsloth_fast_generate(stub)
    assert seen == [training] and gp._KEEP_GGUF_INT8_CODES.get() is False


def test_kill_switch_after_prepare_frees_the_codes(monkeypatch, fake):
    base = _packed_linear(prepared = False)
    model = nn.ModuleList([_Lora(base)])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 1
    monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "0")
    assert gp.prepare_gguf_int8(model) == 0
    assert "_unsloth_gguf_int8_codes" not in base.__dict__
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState


def test_forcing_decides_again_after_an_auto_refusal(monkeypatch, fake):
    base = _packed_linear(prepared = False)
    model = nn.ModuleList([_Lora(base)])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    monkeypatch.setattr(gp, "_gguf_int8_auto_class_ok", lambda device, model = None: False)
    monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "auto")
    assert gp.prepare_gguf_int8(model) == 0 and base.__dict__["_unsloth_gguf_int8_ok"] is False
    monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "1")
    assert gp.prepare_gguf_int8(model) == 1 and base.__dict__["_unsloth_gguf_int8_ok"] is True


def test_rank_local_shard_is_refused(monkeypatch):
    from unsloth.kernels import int8_lora

    monkeypatch.setattr(int8_lora, "int8_lora_supported", lambda device: None)
    m = _packed_linear()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert gp._gguf_int8_refusal(m) is None
    m.out_features = 2 * m.out_features
    assert gp._gguf_int8_refusal(m) == "rank-local shard of the weight"


def test_block_swap_plan_drops_the_codes_of_swapped_layers(monkeypatch, fake):
    from unsloth.models import _utils

    kept, swapped = _packed_linear(), _packed_linear()
    for m in (kept, swapped):
        m.mxfp4_quant_state()._codes()
    layers = nn.ModuleList([nn.ModuleList([_Lora(kept)]), nn.ModuleList([_Lora(swapped)])])
    model = nn.Module()
    model.layers = layers
    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: layers)
    monkeypatch.setattr(
        _utils,
        "_new_block_swap",
        lambda layers, n, depth, placement: types.SimpleNamespace(indices = [1]),
    )
    import unsloth.models._qat_lora_merged_experts as qat

    monkeypatch.setattr(qat, "place_masters_for_offload", lambda model: None)
    _utils._attach_block_swap(model, 1, 1)
    assert "_unsloth_gguf_int8_codes" in kept.__dict__
    assert "_unsloth_gguf_int8_codes" not in swapped.__dict__
    assert swapped.__dict__["_unsloth_gguf_int8_ok"] is False


# Packed blocks in host RAM next to the int8 codes (UNSLOTH_GGUF_LORA_INT8_OFFLOAD). On CPU, "home" is the CPU
# device, so the device copies are no-ops; the GPU job checks the real move.
def _offloaded(m):
    m.mxfp4_quant_state()._codes()
    m.__dict__["_unsloth_gguf_packed_home"] = m.weight_packed.device
    return m


def test_offload_keeps_the_parameter_and_the_codes(monkeypatch, fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    st._codes()
    packed, codes = m.weight_packed, m.__dict__["_unsloth_gguf_int8_codes"]
    before = packed.detach().clone()
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        assert gp._offload_gguf_packed(m)
    assert m.weight_packed is packed and torch.equal(packed.detach(), before)
    assert m.__dict__["_unsloth_gguf_int8_codes"][2] is codes[2]
    assert st._codes()[0] is codes[2] and fake.calls == ["quantize"]
    assert gp.gguf_packed_offloaded_bytes(nn.ModuleList([m])) == packed.numel()
    assert gp._restore_gguf_packed(m) and "_unsloth_gguf_packed_home" not in m.__dict__
    assert st._codes()[0] is codes[2] and fake.calls == ["quantize"]


def test_offloaded_fallbacks_decode_the_blocks(fake):
    m = _offloaded(_packed_linear())
    st = m.mxfp4_quant_state()
    assert st.offloaded
    w = m.dequantize_weight(torch.float64)
    W = m.weight_packed
    # float64 is not the stub's int8 dtype: every call takes the fallback
    X, dY = torch.randn(8, 256, dtype = torch.float64), torch.randn(8, 256, dtype = torch.float64)
    torch.testing.assert_close(st.matmul(X, W), X @ w.t())
    torch.testing.assert_close(st.dgrad(dY, W), dY @ w)
    XA, Bt = torch.randn(8, 4, dtype = torch.float64), torch.randn(4, 256, dtype = torch.float64)
    torch.testing.assert_close(st.lora_first(X, W, XA, Bt, 0.5), X @ w.t() + 0.5 * XA @ Bt)
    d = torch.randn(8, 256, dtype = torch.float64)
    torch.testing.assert_close(st.dgrad_accum(dY, W, d.clone()), dY @ w + d)
    torch.testing.assert_close(st.dequantize(W.t(), torch.float64), w.t())
    assert fake.calls == ["quantize"]
    # the stub's int8 dtype: the forward runs on the codes, never on the blocks in host RAM
    torch.testing.assert_close(m(X.float()), (X.float() @ m.dequantize_weight(torch.float32).t()))
    assert fake.calls == ["quantize", "fwd"]


def test_offloaded_layers_run_int8_at_any_row_count(monkeypatch):
    k = _Fake()
    k._MIN_ROWS = 4096
    monkeypatch.setattr(gp, "_int8_kernels", lambda: k)
    m = _packed_linear()
    st = gp.GgufInt8PackedState(m)
    monkeypatch.setattr(gp.GgufInt8PackedState, "_codes", lambda self: (None, None))
    monkeypatch.setattr(gp._int8_kernels_utils(), "_shim_rows_declined", lambda X: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    X = torch.randn(2, 256, dtype = torch.float16)
    assert not st._int8(X)
    m.__dict__["_unsloth_gguf_packed_home"] = torch.device("cpu")
    assert st._int8(X)


def test_same_device_move_keeps_the_host_blocks(fake):
    m = _offloaded(_packed_linear())
    packed, codes = m.weight_packed, m.__dict__["_unsloth_gguf_int8_codes"]
    m.to("cpu")
    m.to(torch.float16)
    assert m.weight_packed is packed and "_unsloth_gguf_packed_home" in m.__dict__
    assert m.__dict__["_unsloth_gguf_int8_codes"] is codes and m.compute_dtype is torch.float16


def test_other_device_move_brings_the_blocks_back(fake):
    m = _offloaded(_packed_linear())
    m.to("meta")
    assert "_unsloth_gguf_packed_home" not in m.__dict__ and m.weight_packed.device.type == "meta"
    assert "_unsloth_gguf_int8_codes" not in m.__dict__


@pytest.mark.parametrize("how", ["for_inference", "drop", "densify", "reload"])
def test_leaving_int8_brings_the_blocks_back(fake, how):
    m = _offloaded(_packed_linear())
    if how == "for_inference":
        model = nn.ModuleList([m])
        model.__dict__[gp._GGUF_INT8_MARKED] = True  # as prepare_gguf_int8 marks the model
        gp.drop_gguf_int8_codes(model)
    elif how == "drop":
        gp._drop_gguf_int8([m])
    elif how == "densify":
        gp._densify_in_place(m)
    else:
        m.load_state_dict(_packed_linear().state_dict())
    assert "_unsloth_gguf_packed_home" not in m.__dict__


def test_adapter_only_load_keeps_the_host_blocks(fake):
    m = _offloaded(_packed_linear())
    m.load_state_dict({}, strict = False)
    assert "_unsloth_gguf_packed_home" in m.__dict__ and "_unsloth_gguf_int8_codes" in m.__dict__


@pytest.mark.parametrize(
    "env, world, wanted",
    [({}, "1", True), ({"UNSLOTH_GGUF_LORA_INT8_OFFLOAD": "0"}, "1", False), ({}, "2", False)],
)
def test_offload_wanted(monkeypatch, env, world, wanted):
    monkeypatch.delenv("UNSLOTH_GGUF_LORA_INT8_OFFLOAD", raising = False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("WORLD_SIZE", world)
    assert gp._gguf_offload_wanted() is wanted


def test_declining_fused_lora_for_fsdp_frees_the_codes(fake):
    from unsloth.models import llama

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    attn = nn.Module()
    attn.base = _Lora(m)
    attn.apply_qkv = llama.apply_lora_qkv
    model = nn.ModuleList([attn])
    model.__dict__[gp._GGUF_INT8_MARKED] = True  # as prepare_gguf_int8 marks the model
    assert llama._decline_fused_lora_for_fsdp(model, reason = "test") == 1
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def test_fsdp_decline_frees_codes_on_a_model_without_fused_layers(fake):
    # FastModel under UNSLOTH_GGUF_LORA_INT8=1: its bases run int8 through forward, none fused.
    from unsloth.models import llama

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    assert llama._decline_fused_lora_for_fsdp(model, reason = "test") == 0
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def _really_offloaded(monkeypatch, m):
    m.mxfp4_quant_state()._codes()
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        assert gp._offload_gguf_packed(m)
    return m


def test_rollout_brings_the_blocks_back_and_keeps_the_codes(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())
    host = m.weight_packed.data_ptr()
    codes = m.__dict__["_unsloth_gguf_int8_codes"]
    model = nn.ModuleList([_Lora(m)])
    with gp.keep_gguf_int8_codes():
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_packed_home" not in m.__dict__ and m.weight_packed.data_ptr() != host
    assert m.__dict__["_unsloth_gguf_int8_codes"][2] is codes[2]
    # for_training: prepare_gguf_int8 offloads again, reusing the host copy (no second copy, no requantize)
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        gp.prepare_gguf_int8(model)
    assert "_unsloth_gguf_packed_home" in m.__dict__ and m.weight_packed.data_ptr() == host
    assert fake.calls == ["quantize"]


def test_block_swap_plan_restores_then_offloads_the_kept_layers(monkeypatch, fake):
    from unsloth.models import _utils
    import unsloth.models._qat_lora_merged_experts as qat

    kept, swapped = _packed_linear(), _packed_linear()
    for m in (kept, swapped):
        _really_offloaded(monkeypatch, m)
    layers = nn.ModuleList([nn.ModuleList([_Lora(kept)]), nn.ModuleList([_Lora(swapped)])])
    model = nn.Module()
    model.layers = layers
    seen = []

    def new_swap(layers_, n, depth, placement):
        # the swapper sees the blocks on their device
        seen.append("_unsloth_gguf_packed_home" in swapped.__dict__)
        return types.SimpleNamespace(indices = [1])

    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: layers)
    monkeypatch.setattr(_utils, "_new_block_swap", new_swap)
    monkeypatch.setattr(qat, "place_masters_for_offload", lambda model: None)
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        _utils._attach_block_swap(model, 1, 1)
    assert seen == [False]
    assert "_unsloth_gguf_packed_home" in kept.__dict__
    assert "_unsloth_gguf_packed_home" not in swapped.__dict__
    assert swapped.__dict__["_unsloth_gguf_int8_ok"] is False


def test_storage_move_drops_codes_made_before_a_write(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())
    model = nn.ModuleList([_Lora(m)])
    with gp.keep_gguf_int8_codes():
        gp.drop_gguf_int8_codes(model)  # rollout: blocks back, codes kept
    with torch.no_grad():
        m.weight_packed.zero_()  # a write between the rollout and the next offload
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        gp.prepare_gguf_int8(model)
    # the old codes are gone, and the next call quantizes the zeroed blocks
    wq, _ = m.mxfp4_quant_state()._codes()
    assert torch.count_nonzero(wq) == 0 and fake.calls == ["quantize", "quantize"]


def test_restore_oom_stays_retryable(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    real_to = torch.Tensor.to
    fail = [True]

    def to(self, *args, **kwargs):
        if fail[0] and kwargs.get("copy"):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_packed_home" in m.__dict__
    fail[0] = False
    gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_packed_home" not in m.__dict__


def test_reloaded_layer_is_offloaded_again(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())
    model = nn.ModuleList([_Lora(m)])
    m.load_state_dict(_packed_linear().state_dict())
    assert (
        "_unsloth_gguf_packed_home" not in m.__dict__
        and m.__dict__["_unsloth_gguf_int8_ok"] is True
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
        )
        gp.prepare_gguf_int8(model)
    assert "_unsloth_gguf_packed_home" in m.__dict__


def test_offloaded_forward_keeps_blocks_not_a_dense_weight_for_backward(monkeypatch, fake):
    m = _offloaded(_packed_linear())
    # A call the int8 kernels decline (make_fx, an unsupported dtype) runs the packed forward on a device copy.
    monkeypatch.setattr(gp.GgufInt8PackedState, "_int8", lambda self, X: False)
    x = torch.randn(4, 256, requires_grad = True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = m(x)
    assert not any(t.dtype.is_floating_point and t.shape == (256, 256) for t in saved)
    y.sum().backward()
    torch.testing.assert_close(x.grad, m.dequantize_weight(torch.float32).sum(0).expand(4, 256))


def test_offloaded_fallback_keeps_a_misshapen_out_buffer(fake):
    m = _offloaded(_packed_linear())
    st = m.mxfp4_quant_state()
    X = torch.randn(4, 256, dtype = torch.float64)
    y = st.matmul(X, m.weight_packed, out = torch.empty(4, 7, dtype = torch.float64))
    assert y.shape == (4, 256)


def test_offload_respects_the_host_budget(monkeypatch, capsys):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available = 1 << 20))
    assert not gp._gguf_offload_host_ok(1 << 20)
    assert "free host RAM" in capsys.readouterr().out
    assert gp._gguf_offload_host_ok(1 << 10)


def test_reoffload_keeps_the_host_ram_budget(monkeypatch, fake):
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    monkeypatch.setattr(
        torch.Tensor, "is_cuda", property(lambda self: self.device.type in ("cpu", "cuda"))
    )
    monkeypatch.setattr(gp, "_gguf_offload_host_ok", lambda nbytes, quiet = False: False)
    # blocks kept on the GPU for lack of host RAM stay there on the next for_training
    assert gp.offload_prepared_gguf_packed([m]) == 0
    monkeypatch.setattr(gp, "_gguf_offload_host_ok", lambda nbytes, quiet = False: True)
    assert gp.offload_prepared_gguf_packed([m]) == 1


def test_planner_view_shows_offloaded_blocks_on_their_device(fake):
    m = _offloaded(_packed_linear())
    gp._GGUF_OFFLOADED_LAYERS.add(m)
    packed, host = m.weight_packed, m.weight_packed.detach().clone()
    codes, nbytes = m.__dict__["_unsloth_gguf_int8_codes"], m.weight_packed.nbytes
    with gp.gguf_offload_planner_view(nn.ModuleList([m])):
        # home is the CPU here (the GPU job checks a CUDA home): the view is the stride-0 stand-in
        assert m.weight_packed.stride() == (0, 0) and m.weight_packed.nbytes == nbytes
    assert m.weight_packed is packed and m.weight_packed.device.type == "cpu"
    assert torch.equal(packed.detach(), host) and m.__dict__["_unsloth_gguf_int8_codes"] is codes
    gp._GGUF_OFFLOADED_LAYERS.discard(m)


def test_inference_switch_raises_when_the_blocks_cannot_come_back(monkeypatch, fake):
    from unsloth.models import float8_training as f8

    def oom(model):
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(gp, "drop_gguf_int8_codes", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8.restore_fp8_lora_for_inference(nn.ModuleList([_packed_linear()]))


def test_generate_inside_a_rollout_keeps_the_codes(monkeypatch, fake):
    # TRL calls generate() inside the rollout context, where for_inference put the model in eval mode: the inner
    # generate's own scope must not end the rollout's.
    from unsloth.models import llama

    seen = []

    class _Stop(Exception):
        pass

    def for_inference(model):
        seen.append(gp._KEEP_GGUF_INT8_CODES.get())
        raise _Stop

    monkeypatch.setattr(llama.FastLlamaModel, "for_inference", staticmethod(for_inference))
    with gp.keep_gguf_int8_codes():
        with pytest.raises(_Stop):
            llama.unsloth_fast_generate(nn.Linear(2, 2).eval())
    assert seen == [True]
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    with gp.keep_gguf_int8_codes(), gp.keep_gguf_int8_codes(False):
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_int8_codes" in m.__dict__ and fake.calls == ["quantize"]


def test_rollout_generate_runs_inside_the_keep_scope():
    import inspect
    from unsloth.models import rl

    source = inspect.getsource(rl)
    assert "with _decode_graphs.rl_generation(), keep_gguf_int8_codes():" in source


def test_generate_oom_retry_frees_kept_codes(monkeypatch, fake):
    from unsloth.models import _decode_graphs as dg

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    calls = []

    def generate():
        calls.append("codes" in str(sorted(m.__dict__)))
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    monkeypatch.setattr(dg, "graphable", lambda model: True)
    monkeypatch.setattr(dg, "release_for_training", lambda model, force = False: None)
    monkeypatch.setattr(dg, "_empty_cache", lambda: None)
    # Self-assign: monkeypatch restores the one-time OOM warning after the test.
    monkeypatch.setattr(dg, "_OOM_WARNED", dg._OOM_WARNED)
    with gp.keep_gguf_int8_codes():
        assert dg.generate_with_fallback(model, generate, True, (), {}) == "ok"
    assert calls == [True, False]


def _kept_codes_model():
    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    return m, model


def _oom_once(m, calls):
    def generate():
        calls.append("_unsloth_gguf_int8_codes" in m.__dict__)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    return generate


@pytest.mark.parametrize("graphs", [False, True])
def test_eager_generate_oom_retry_frees_kept_codes(monkeypatch, fake, graphs):
    # Plain training-time generate() and eager rollouts decode without graphs (or on a model that cannot graph).
    from unsloth.models import _decode_graphs as dg

    m, model = _kept_codes_model()
    calls = []
    monkeypatch.setattr(dg, "graphable", lambda model: False)
    monkeypatch.setattr(dg, "release_for_training", lambda model, force = False: None)
    monkeypatch.setattr(dg, "_empty_cache", lambda: None)
    with gp.keep_gguf_int8_codes():
        assert dg.generate_with_fallback(model, _oom_once(m, calls), graphs, (), {}) == "ok"
    assert calls == [True, False]


def test_eager_generate_oom_without_codes_still_raises(monkeypatch, fake):
    from unsloth.models import _decode_graphs as dg

    m = _packed_linear()
    calls = []
    monkeypatch.setattr(dg, "_empty_cache", lambda: None)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dg.generate_with_fallback(nn.ModuleList([_Lora(m)]), _oom_once(m, calls), False, (), {})
    assert calls == [False]


def test_fastmodel_oom_redo_frees_kept_codes(monkeypatch, fake):
    # FastModel (Gemma 3 / 4, Qwen3-VL, Qwen3.5, Mistral 3) redoes an out-of-memory call through redo_eagerly.
    from unsloth.models import _generic_decode_graphs as gg

    m, model = _kept_codes_model()
    monkeypatch.setattr(gg, "release", lambda model: None)
    monkeypatch.setattr(gg.G, "_empty_cache", lambda: None)
    monkeypatch.setattr(gg, "_OOM_WARNED", gg._OOM_WARNED)
    with gp.keep_gguf_int8_codes():
        gg.redo_eagerly(model)
    assert "_unsloth_gguf_int8_codes" not in m.__dict__
    # An eager call is redone only when it has kept codes to free.
    m, model = _kept_codes_model()
    assert not gg.redoable(model, {"streamer": object()}, graphed = True)
    assert gg.redoable(model, {}, graphed = False)
    with gp.keep_gguf_int8_codes():
        gg.redo_eagerly(model, graphed = False)
    assert "_unsloth_gguf_int8_codes" not in m.__dict__
    assert not gg.redoable(model, {}, graphed = False)


@pytest.mark.parametrize("attr", ["module", "policy"])
def test_wrapped_model_reprepared_after_an_oom_still_drops(monkeypatch, fake, attr):
    # DDP (.module) / PPO's PolicyAndValueWrapper (.policy): the rollout frees the codes of the inner model on an
    # OOM, then for_training prepares the wrapper; the next drop on the inner model must still free them.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    m = _packed_linear(prepared = False)
    inner = nn.ModuleList([_Lora(m)])
    wrapper = nn.Module()
    setattr(wrapper, attr, inner)
    assert gp.prepare_gguf_int8(inner) == 1
    gp.drop_gguf_int8_codes(inner, force = True)
    assert gp.prepare_gguf_int8(wrapper) == 1
    assert "_unsloth_gguf_int8_codes" in m.__dict__
    gp.drop_gguf_int8_codes(inner)
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def test_dtensor_like_weights_are_refused(monkeypatch):
    from unsloth.kernels import int8_lora

    class _Shard(torch.Tensor):
        pass

    monkeypatch.setattr(int8_lora, "int8_lora_supported", lambda device: None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    m = _packed_linear()
    assert gp._gguf_int8_refusal(m) is None
    m._parameters["weight_packed"] = torch.Tensor._make_subclass(_Shard, m.weight_packed.detach())
    assert gp._gguf_int8_refusal(m) == "weight is a _Shard"


def test_replan_restores_only_the_swapped_layers_after_freeing_their_codes(monkeypatch, fake):
    from unsloth.models import _utils
    import unsloth.models._qat_lora_merged_experts as qat

    kept, swapped = _packed_linear(), _packed_linear()
    for m in (kept, swapped):
        _really_offloaded(monkeypatch, m)
    layers = nn.ModuleList([nn.ModuleList([_Lora(kept)]), nn.ModuleList([_Lora(swapped)])])
    model = nn.Module()
    model.layers = layers
    seen = []
    restore = gp._restore_gguf_packed

    def spy(module, keep_host = False):
        seen.append((module is swapped, "_unsloth_gguf_int8_codes" in module.__dict__))
        return restore(module, keep_host = keep_host)

    def new_swap(layers_, n, depth, placement):
        seen.append(("kept offloaded", "_unsloth_gguf_packed_home" in kept.__dict__))
        return types.SimpleNamespace(indices = list(n))

    monkeypatch.setattr(gp, "_restore_gguf_packed", spy)
    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: layers)
    monkeypatch.setattr(_utils, "_new_block_swap", new_swap)
    monkeypatch.setattr(qat, "place_masters_for_offload", lambda model: None)
    _utils._attach_block_swap(model, [1], 1)
    assert seen[:2] == [(True, False), ("kept offloaded", True)]
    assert (
        "_unsloth_gguf_packed_home" in kept.__dict__ and "_unsloth_gguf_int8_codes" in kept.__dict__
    )
    assert "_unsloth_gguf_packed_home" not in swapped.__dict__
    assert swapped.__dict__["_unsloth_gguf_int8_ok"] is False


def test_other_device_move_goes_straight_from_host_ram(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())
    m.__dict__["_unsloth_gguf_packed_home"] = torch.device(
        "meta"
    )  # the old GPU: nothing may be copied back to it
    monkeypatch.setattr(
        gp, "_restore_gguf_packed", lambda *a, **k: pytest.fail("copied back to the old device")
    )
    m.to("cpu")
    assert m.weight_packed.device.type == "cpu" and "_unsloth_gguf_packed_home" not in m.__dict__
    assert m not in gp._GGUF_OFFLOADED_LAYERS
    assert (
        "_unsloth_gguf_int8_codes" not in m.__dict__
        and m.__dict__["_unsloth_gguf_int8_ok"] is False
    )


def _fail_restore(monkeypatch, times):
    """The blocks' copy back to the GPU runs out of memory `times` times (None: always)."""
    real_to = torch.Tensor.to
    left = [times]

    def to(self, *args, **kwargs):
        if kwargs.get("copy") and (left[0] is None or left[0] > 0):
            if left[0] is not None:
                left[0] -= 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)


def test_rollout_restore_oom_frees_the_kept_codes(monkeypatch, fake):
    # No room for the blocks beside the kept codes: the codes go (as outside a rollout), then the blocks come back.
    m = _really_offloaded(monkeypatch, _packed_linear())
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    _fail_restore(monkeypatch, 1)
    with gp.keep_gguf_int8_codes():
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_int8_codes" not in m.__dict__
    assert (
        "_unsloth_gguf_packed_home" not in m.__dict__ and "_unsloth_gguf_int8_ok" not in m.__dict__
    )


def test_restore_oom_leaves_the_layer_on_the_int8_path(monkeypatch, fake):
    # A layer whose blocks could not come back keeps the int8 path (it reads them in host RAM), not the packed one.
    m = _really_offloaded(monkeypatch, _packed_linear())
    model = nn.ModuleList([_Lora(m)])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    _fail_restore(monkeypatch, None)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gp.drop_gguf_int8_codes(model)
    assert "_unsloth_gguf_packed_home" in m.__dict__
    assert m.__dict__.get("_unsloth_gguf_int8_ok") is True
    assert type(m.mxfp4_quant_state()) is gp.GgufInt8PackedState
    assert model.__dict__.get(gp._GGUF_INT8_MARKED) is True


def test_inference_switch_frees_every_layers_codes_before_restoring(monkeypatch, fake):
    ms = [_really_offloaded(monkeypatch, _packed_linear()) for _ in range(2)]
    model = nn.ModuleList([_Lora(m) for m in ms])
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    real = gp._restore_gguf_packed
    seen = []

    def restore(module, *args, **kwargs):
        seen.append(["_unsloth_gguf_int8_codes" in m.__dict__ for m in ms])
        return real(module, *args, **kwargs)

    monkeypatch.setattr(gp, "_restore_gguf_packed", restore)
    gp.drop_gguf_int8_codes(model)
    assert seen and all(not any(s) for s in seen)


def test_int8_path_ignores_a_misshapen_out_buffer(fake):
    # fast_swiglu_inference hands down_proj up[:, :, :hd]: narrower than the output when intermediate < hidden.
    m = _offloaded(_packed_linear())
    st = m.mxfp4_quant_state()
    X = torch.randn(4, 256)
    assert st._int8(X)
    y = st.matmul(X, m.weight_packed, out = torch.empty(4, 7))
    assert y.shape == (4, 256) and fake.calls[-1] == "fwd"


def test_failed_move_keeps_the_layer_offloaded(monkeypatch, fake):
    m = _really_offloaded(monkeypatch, _packed_linear())

    def fail(self, *args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(nn.Module, "_apply", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        m.to("meta")
    assert "_unsloth_gguf_packed_home" in m.__dict__ and m in gp._GGUF_OFFLOADED_LAYERS


def test_shared_graph_choice_outlives_the_offload(monkeypatch):
    monkeypatch.setattr(gp, "_shared_graph_ops", lambda: types.SimpleNamespace(types = None))
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    m = _packed_linear()
    layer = nn.Module()
    layer.proj = m
    # Blocks in host RAM next to their int8 codes; they belong on cuda:0.
    m.__dict__["_unsloth_gguf_packed_home"] = torch.device("cuda", 0)
    gp.choose_shared_graph([layer], budget = 8)
    assert m.__dict__["_unsloth_gguf_shared_choice"] is True
    assert layer.__dict__["_unsloth_gguf_shared_graph"] is True
    # Not shared while offloaded: the per-type path until the blocks are back.
    assert m.__dict__["_unsloth_gguf_shared"] is False


def test_offload_honours_the_cgroup_memory_limit(monkeypatch):
    import psutil
    from unsloth_zoo import memory_budget

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available = 1 << 40))
    monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (2 << 20, 1 << 20))
    assert not gp._gguf_offload_host_ok(1 << 20, quiet = True)
    assert gp._gguf_offload_host_ok(1 << 10, quiet = True)


def test_declining_fused_lora_for_fsdp_raises_an_oom(monkeypatch, fake):
    from unsloth.models import llama

    m = _packed_linear()
    attn = nn.Module()
    attn.base = _Lora(m)
    attn.apply_qkv = llama.apply_lora_qkv

    def oom(model, force = False):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(gp, "drop_gguf_int8_codes", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        llama._decline_fused_lora_for_fsdp(nn.ModuleList([attn]), reason = "test")


def _fastmodel(m, attn):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora = _Lora(m)
            self.config = types.SimpleNamespace(
                architectures = ["Qwen3VLForConditionalGeneration"],
                eos_token_id = 2,
                _attn_implementation = attn,
            )
            self.calls = []

        def forward(self, input_ids = None):
            return input_ids

    return Model()


@pytest.mark.parametrize(
    "attn", ["flash_attention_2", {"": "sdpa", "text_config": "flash_attention_2"}]
)
def test_fastmodel_flash_attention_oom_frees_kept_codes(monkeypatch, fake, attn):
    import contextlib
    from unsloth.models import _generic_decode_graphs as gg
    from unsloth.models import vision

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = _fastmodel(m, attn)
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    retries = []

    def old_generate(*args, **kwargs):
        model.calls.append("_unsloth_gguf_int8_codes" in m.__dict__)
        if len(model.calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    model._old_generate = old_generate
    monkeypatch.setattr(
        vision.FastBaseModel, "for_inference", staticmethod(gp.drop_gguf_int8_codes)
    )
    monkeypatch.setattr(
        vision,
        "_lora_fold_generate",
        lambda model, args, kwargs, retry = False: retries.append(retry) or contextlib.nullcontext(),
    )
    monkeypatch.setattr(gg.G, "_empty_cache", lambda: None)
    with gp.keep_gguf_int8_codes():
        assert vision.unsloth_base_fast_generate(model, input_ids = torch.tensor([[1, 2]])) == "ok"
    assert model.calls == [True, False] and retries == [False, True]
    model.calls.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        vision.unsloth_base_fast_generate(model, input_ids = torch.tensor([[1, 2]]))
    assert model.calls == [False]


def test_compiled_decode_redo_after_an_oom_stays_eager(monkeypatch, fake):
    import contextlib
    from unsloth.models import _decode_graphs as dg
    from unsloth.models import vision

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    model = _fastmodel(m, "sdpa")
    model.__dict__[gp._GGUF_INT8_MARKED] = True
    model.device = torch.device("cuda", 0)
    compiled = []

    def old_generate(*args, **kwargs):
        cache = model._prepare_static_cache(None, 1, 512)
        compiled.append(model._valid_auto_compile_criteria())
        model.calls.append("_unsloth_gguf_int8_codes" in m.__dict__)
        if len(model.calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    model._old_generate = old_generate
    # On the class, as transformers defines them: the decode scope swaps them per call.
    monkeypatch.setattr(
        type(model),
        "_prepare_static_cache",
        lambda self, config, batch_size, max_cache_len, *a, **k: types.SimpleNamespace(
            max_cache_len = max_cache_len
        ),
        raising = False,
    )
    monkeypatch.setattr(
        type(model), "_valid_auto_compile_criteria", lambda self, *a, **k: True, raising = False
    )
    monkeypatch.setattr(
        vision.FastBaseModel, "for_inference", staticmethod(gp.drop_gguf_int8_codes)
    )
    monkeypatch.setattr(vision, "_lora_fold_generate", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(vision, "_compiles_decode", lambda model: True)
    monkeypatch.setattr(vision, "_is_decode_compile_model", lambda model: False)
    monkeypatch.setattr(vision, "unsloth_decode_compile", lambda: contextlib.nullcontext())
    monkeypatch.setattr(dg, "_empty_cache", lambda: None)
    with gp.keep_gguf_int8_codes():
        assert vision.unsloth_base_fast_generate(model, input_ids = torch.tensor([[1, 2]])) == "ok"
    assert model.calls == [True, False] and compiled == [False, False]


@pytest.mark.parametrize(
    "attr", ["pretrained_model", "_orig_mod", "_fsdp_wrapped_module", "language_model"]
)
def test_oom_retry_frees_codes_marked_on_an_outer_wrapper(monkeypatch, fake, attr):
    from unsloth.models import _decode_graphs as dg

    m = _packed_linear()
    m.mxfp4_quant_state()._codes()
    inner = nn.ModuleList([_Lora(m)])
    outer = nn.Module()
    setattr(outer, attr, inner)
    for root in gp._gguf_int8_roots(outer):
        root.__dict__[gp._GGUF_INT8_MARKED] = True
    calls = []
    monkeypatch.setattr(dg, "graphable", lambda model: False)
    monkeypatch.setattr(dg, "release_for_training", lambda model, force = False: None)
    monkeypatch.setattr(dg, "_empty_cache", lambda: None)
    with gp.keep_gguf_int8_codes():
        assert dg.generate_with_fallback(inner, _oom_once(m, calls), False, (), {}) == "ok"
    assert calls == [True, False]


@pytest.mark.parametrize(
    "attr", ["value_model", "pretrained_model", "_orig_mod", "_fsdp_wrapped_module"]
)
def test_inference_switch_drops_codes_prepared_through_a_wrapper(monkeypatch, fake, attr):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    m = _packed_linear(prepared = False)
    inner = nn.ModuleList([_Lora(m)])
    wrapper = nn.Module()
    setattr(wrapper, attr, inner)
    assert gp.prepare_gguf_int8(wrapper) == 1
    gp.drop_gguf_int8_codes(inner)
    assert "_unsloth_gguf_int8_codes" not in m.__dict__


def test_fsdp2_sharding_clears_the_host_ram_offload(monkeypatch, fake):
    from unsloth.models import fsdp2_native

    m = _really_offloaded(monkeypatch, _packed_linear())
    assert m in gp._GGUF_OFFLOADED_LAYERS
    fsdp2_native._drop_packed_state_caches(nn.ModuleList([_Lora(m)]), {m.weight_packed})
    assert (
        "_unsloth_gguf_packed_home" not in m.__dict__
        and "_unsloth_gguf_packed_host" not in m.__dict__
    )
    assert m not in gp._GGUF_OFFLOADED_LAYERS


def test_prepare_reports_once_across_an_inference_switch(monkeypatch, fake, capsys):
    model = nn.ModuleList([_Lora(_packed_linear(prepared = False))])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 1
    gp.drop_gguf_int8_codes(model)
    assert gp.prepare_gguf_int8(model) == 1
    out = capsys.readouterr().out
    assert out.count("packed GGUF LoRA base runs as int8 in 1 layers") == 1
    other = nn.ModuleList([_Lora(_packed_linear(prepared = False))])
    assert gp.prepare_gguf_int8(other) == 1
    assert capsys.readouterr().out.count("runs as int8 in 1 layers") == 1


def _tight(monkeypatch, short = 0):
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: 1 << 40)
    base = _packed_linear(prepared = False)
    out_features, in_features = base.shape
    codes, blocks = out_features * (in_features + 4), base._parameters["weight_packed"].numel()
    _auto(monkeypatch, (12, 0), codes - blocks + (8 << 30) - short, total = 32 << 30)
    return nn.ModuleList([_Lora(base)]), base


def _trainer(model, name = "SFTTrainer"):
    trainer = type(name, (), {})()
    trainer.model = model
    trainer.state = types.SimpleNamespace(global_step = 0)
    trainer.args = types.SimpleNamespace(optim = "adamw_8bit", gradient_accumulation_steps = 1)
    return trainer


def _first_step(trainer):
    from unsloth.models import _utils
    return gp.settle_tight_gguf_int8(trainer.model, not _utils._step_runs_once(trainer))


@pytest.mark.parametrize(
    "trainer, world, prepared",
    [
        ("SFTTrainer", 1, 1),
        ("DPOTrainer", 1, 1),
        ("GRPOTrainer", 1, 0),
        ("RLOOTrainer", 1, 0),
        ("SFTTrainer", 2, 0),
        (None, 1, 0),
    ],
)
def test_less_room_is_enough_only_for_a_step_that_can_run_again(
    monkeypatch, fake, trainer, world, prepared
):
    if world > 1:
        monkeypatch.setenv("WORLD_SIZE", str(world))
    model, base = _tight(monkeypatch)
    assert gp.prepare_gguf_int8(model) == 0
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState
    if trainer is not None:
        assert _first_step(_trainer(model, trainer)) == prepared
    gp.drop_gguf_int8_codes(model)
    assert gp.prepare_gguf_int8(model) == prepared
    assert type(base.mxfp4_quant_state()) is (
        gp.GgufInt8PackedState if prepared else gp.GgufPackedState
    )


def test_one_byte_less_keeps_the_packed_blocks(monkeypatch, fake):
    model, _ = _tight(monkeypatch, short = 1)
    assert gp.prepare_gguf_int8(model) == 0 and _first_step(_trainer(model)) == 0


@pytest.mark.parametrize("short, prepared", [(0, 1), (1, 0)])
def test_the_second_set_of_gradients_is_counted(monkeypatch, fake, short, prepared):
    size = 1 << 14
    model, base = _tight(monkeypatch, short = short - 4 * size)
    monkeypatch.setattr(
        gp,
        "_trainable_bytes",
        lambda model, device, count = gp._trainable_bytes: count(model, torch.device("cpu")),
    )
    model.lora = nn.Parameter(torch.zeros(size))
    model.frozen = nn.Parameter(torch.zeros(size), requires_grad = False)
    assert gp.prepare_gguf_int8(model) == 0
    assert _first_step(_trainer(model)) == prepared


@pytest.mark.parametrize("trainer", ["SFTTrainer", "GRPOTrainer"])
def test_memory_freed_before_training_keeps_every_layer_on_int8(monkeypatch, fake, trainer, capsys):
    model, first = _tight(monkeypatch)
    bases = [first, _packed_linear(prepared = False), _packed_linear(prepared = False)]
    model.extend([_Lora(b) for b in bases[1:]])
    codes = sum(b.shape[0] * (b.shape[1] + 4) for b in bases)
    blocks = sum(b._parameters["weight_packed"].numel() for b in bases)
    _auto(monkeypatch, (12, 0), codes - blocks + (8 << 30), total = 32 << 30)
    assert gp.prepare_gguf_int8(model) == 0
    gp.drop_gguf_int8_codes(model)
    _auto(monkeypatch, (12, 0), 1 << 40, total = 32 << 30)
    assert gp.prepare_gguf_int8(model) == 3
    held = [b.__dict__["_unsloth_gguf_int8_codes"] for b in bases]
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: "weight not on a CUDA device")
    capsys.readouterr()
    _first_step(_trainer(model, trainer))
    assert "stays as is" not in capsys.readouterr().out
    assert all(b.__dict__["_unsloth_gguf_int8_codes"] is h for b, h in zip(bases, held))
    x = torch.randn(8, 256)
    fake.calls.clear()
    for b in bases:
        b.mxfp4_quant_state().matmul(x, b.weight_packed)
    assert fake.calls == ["fwd"] * 3


def test_blocks_that_stay_on_the_card_are_counted(monkeypatch, fake):
    monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8_OFFLOAD", "0")
    model, _ = _tight(monkeypatch)
    assert gp.prepare_gguf_int8(model) == 0 and _first_step(_trainer(model)) == 0


def test_grpo_after_sft_goes_back_to_the_cautious_rule(monkeypatch, fake, capsys):
    model, base = _tight(monkeypatch)
    gp.prepare_gguf_int8(model)
    assert _first_step(_trainer(model)) == 1
    capsys.readouterr()
    assert _first_step(_trainer(model, "GRPOTrainer")) == 0
    assert "the packed GGUF base stays as is" in capsys.readouterr().out
    assert "_unsloth_gguf_int8_codes" not in base.__dict__
    assert gp.prepare_gguf_int8(model) == 0
    assert _first_step(_trainer(model)) == 1


@pytest.mark.parametrize("room", ["plenty", "tight"])
def test_fastmodel_layers_stay_packed_while_a_trainer_generates(monkeypatch, fake, room, capsys):
    from unsloth.models import _utils

    model, base = _tight(monkeypatch)
    if room == "plenty":
        _auto(monkeypatch, (12, 0), 1 << 40, total = 32 << 30)
    before = base.dequantize_weight(torch.float32).clone()
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: set())
    marked = {id(base)}
    monkeypatch.setattr(gp, "_marked_gguf_bases", lambda model, modules = None: marked)

    def step(name):
        trainer = _trainer(model, name)
        gp.settle_gguf_int8_rollouts(
            model,
            any(c.__name__.endswith(_utils._MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__),
        )
        _first_step(trainer)
        gp.drop_gguf_int8_codes(model)
        gp.prepare_gguf_int8(model)
        return "_unsloth_gguf_int8_codes" in base.__dict__

    assert gp.prepare_gguf_int8(model) == (room == "plenty")
    assert [step(n) for n in ("GRPOTrainer", "SFTTrainer", "RLOOTrainer", "DPOTrainer")] == [
        False,
        True,
        False,
        True,
    ]
    out = capsys.readouterr().out
    assert out.count("writes its answers inside the step") == (2 if room == "plenty" else 1)
    assert "would train faster" not in out
    assert torch.equal(base.dequantize_weight(torch.float32), before)
    marked.clear()
    monkeypatch.setattr(gp, "_gguf_int8_fused_bases", lambda model, modules = None: {id(base)})
    assert step("GRPOTrainer") == (room == "plenty")


@pytest.mark.parametrize("mode", ["auto", "1", "GRPOTrainer"])
def test_an_oom_step_goes_back_to_the_packed_blocks(monkeypatch, fake, mode, capsys):
    from unsloth.models import _utils

    if mode == "1":
        monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "1")
    model, base = _tight(monkeypatch)
    before = base.dequantize_weight(torch.float32).clone()
    _auto(monkeypatch, (12, 0), 1 << 40, total = 32 << 30)
    if mode == "1":
        monkeypatch.setenv("UNSLOTH_GGUF_LORA_INT8", "1")
    assert gp.prepare_gguf_int8(model) == 1
    seen = []

    def step(self, model, inputs):
        seen.append("_unsloth_gguf_int8_codes" in base.__dict__)
        if seen[-1]:
            raise torch.cuda.OutOfMemoryError("no room")
        return "loss"

    run = _utils._retry_step_on_oom(step)
    trainer = _trainer(model, mode if mode == "GRPOTrainer" else "SFTTrainer")
    if mode != "auto":
        with pytest.raises(torch.cuda.OutOfMemoryError):
            run(trainer, model, {})
        assert seen == [True] and "_unsloth_gguf_int8_codes" in base.__dict__
        return
    assert run(trainer, model, {}) == "loss" and seen == [True, False]
    out = capsys.readouterr().out
    assert "Running this step again on the packed blocks" in out
    assert "UNSLOTH_GGUF_LORA_INT8 = 0" in out and "= 1 always on int8" in out
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState
    assert torch.equal(base.dequantize_weight(torch.float32), before)
    assert gp.prepare_gguf_int8(model) == 0
    gp.drop_gguf_int8_codes(model)
    assert gp.prepare_gguf_int8(model) == 0 and "_unsloth_gguf_int8_codes" not in base.__dict__


@pytest.mark.parametrize("sizes", [(3, 4, 5), (5, 4, 3)], ids = ["growing", "shrinking"])
@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_the_step_that_runs_again_is_the_same_step(monkeypatch, fake, fail_at, sizes):
    from unsloth.models import _utils

    def train(fails):
        model, base = _tight(monkeypatch)
        _auto(monkeypatch, (12, 0), 1 << 40, total = 32 << 30)
        torch.manual_seed(0)
        model.extra = nn.ParameterList([nn.Parameter(torch.randn(6)) for _ in range(2)])
        assert gp.prepare_gguf_int8(model) == 1
        trainer = _trainer(model)
        trainer._metrics = {"train": {"loss": []}}
        batches = [{"x": torch.full((n,), i + 1.0)} for i, n in enumerate(sizes)]
        seen, failed = [], []

        def step(self, model, inputs):
            i = int(inputs["x"][0]) - 1
            seen.append((i, inputs["x"].clone()))
            self._metrics["train"]["loss"].append(i)
            first, second = model.extra
            mask = torch.nn.functional.dropout(torch.ones(6), 0.5)
            (first * mask * inputs["x"].sum()).sum().backward()
            if fails and i == fail_at and "_unsloth_gguf_int8_codes" in base.__dict__:
                failed.append(i)
                raise torch.cuda.OutOfMemoryError("no room")
            (
                second * torch.nn.functional.dropout(torch.ones(6), 0.5) * inputs["x"].sum()
            ).sum().backward()
            return "loss"

        run = _utils._retry_step_on_oom(step)
        torch.manual_seed(7)
        for batch in batches:
            assert run(trainer, model, batch) == "loss"
        assert failed == ([fail_at] if fails else [])
        return [p.grad.clone() for p in model.extra], seen, trainer._metrics, torch.get_rng_state()

    grads, seen, metrics, rng = train(True)
    want, plain, want_metrics, want_rng = train(False)
    assert all(torch.equal(a, b) for a, b in zip(grads, want))
    assert metrics == want_metrics and torch.equal(rng, want_rng)
    again = [x for i, x in seen if i == fail_at]
    assert len(again) == 2 and torch.equal(*again) and len(seen) == len(plain) + 1


@pytest.mark.parametrize("name, prepared", [("SFTTrainer", True), ("GRPOTrainer", False)])
def test_the_trainer_decides_at_its_first_step(monkeypatch, fake, name, prepared):
    from unsloth.models import _utils

    class Trainer:
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            self.int8.append("_unsloth_gguf_int8_codes" in self.base.__dict__)
            return "loss"

    monkeypatch.setattr(Trainer.training_step, "__name__", "_unsloth_training_step", raising = False)
    Trainer._unsloth_init_wrapped_for_accelerate_gas = True
    _utils.patch_gradient_accumulation_fix(Trainer)
    assert Trainer._unsloth_settles_int8_lora_auto and Trainer._unsloth_retries_oom_step
    model, base = _tight(monkeypatch)
    gp.prepare_gguf_int8(model)
    trainer = type(name, (Trainer,), {})()
    trainer.model, trainer.base, trainer.int8 = model, base, []
    trainer.state = types.SimpleNamespace(global_step = 0)
    trainer.args = types.SimpleNamespace(optim = "adamw_8bit", gradient_accumulation_steps = 1)
    for _ in range(2):
        assert trainer.training_step(model, {"input_ids": torch.ones(1, 4)}) == "loss"
    assert trainer.int8 == [prepared, prepared]


def test_a_trainer_without_a_model_still_steps():
    from unsloth.models import _utils
    run = _utils._retry_step_on_oom(lambda self, model, inputs: "loss")
    assert run(types.SimpleNamespace(), None, {}) == "loss"
