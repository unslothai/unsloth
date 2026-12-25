# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""4-bit base + LoRA in one launch on Radeon (unsloth/kernels/nf4_lora_rows_hip.py): which calls it takes (anywhere),
its products against float64 and a whole layer against base and LoRA one by one (on a Radeon it supports)."""

import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.kernels import nf4_lora_rows_hip as L


def _tensors(
    N,
    K,
    R,
    rows,
    dtype = torch.bfloat16,
    device = "cpu",
):
    g = torch.Generator().manual_seed(N + K + R + rows)
    make = lambda *shape: torch.randn(*shape, generator = g).to(device, dtype)
    return make(rows, 1, K), make(R, K) * 0.1, make(N, R) * 0.1


def _state(
    N,
    K,
    device = "cpu",
):
    t = lambda n: torch.zeros(n, device = device)
    state2 = types.SimpleNamespace(blocksize = 256, code = t(256), absmax = t(1))
    return types.SimpleNamespace(
        quant_type = "nf4", blocksize = 64, shape = (N, K), nested = True, absmax = t(1), state2 = state2,
        offset = t(1), code = t(16),
    )  # fmt: skip


@pytest.fixture
def taken(monkeypatch):
    """CPU tensors stand for a Radeon's: records what would be launched."""
    calls = []
    monkeypatch.setattr(L, "_on_this_card", lambda device: True)
    monkeypatch.setattr(L, "_FAILED", [])

    def launch(X, W, *parts):
        calls.append((tuple(X.shape), parts[-3]))
        out = parts[-1]
        return torch.zeros(X.shape[0], parts[5], dtype = X.dtype) if out is None else out.fill_(1)

    monkeypatch.setattr(L, "nf4_lora_rows", launch)
    return calls


def test_which_calls_it_takes(taken):
    W = torch.zeros(128 * 256 // 2, dtype = torch.uint8)
    X, A, B = _tensors(128, 256, 16, 4)
    out = L.nf4_lora_linear(X, W, _state(128, 256), A, B, 2.0)
    assert out.shape == (4, 1, 128) and taken == [((4, 256), 2.0)]

    def refused(
        X = X,
        A = A,
        B = B,
        scale = 2.0,
        bias = None,
        out = None,
    ):
        return L.nf4_lora_linear(X, W, _state(128, 256), A, B, scale, bias, out) is None

    assert refused(scale = 0)  # BLAS never reads the adapters then
    assert refused(scale = torch.tensor(2.0))
    assert refused(A = A.float())
    assert refused(A = A.t().contiguous().t())  # rows are not side by side
    assert refused(B = B[:, :8])
    assert refused(X = X.float())
    assert refused(X = _tensors(128, 256, 16, 17)[0])
    assert refused(bias = torch.zeros(128))
    assert refused(out = torch.zeros(4, 1, 128))  # fp32
    assert refused(out = torch.zeros(4, 1, 64, dtype = X.dtype))
    assert refused(out = torch.zeros(1, 1, 128, dtype = X.dtype).expand(4, 1, 128))
    assert refused(out = torch.zeros(4, 1, 256, dtype = X.dtype)[:, :, ::2])
    count = L.STATS["refused"]
    assert refused(out = X[:, :, :128])  # read while written
    assert L.STATS["refused"] == count + 1
    assert len(taken) == 1


@pytest.mark.parametrize("rows", [1, 4])
def test_the_result_lands_in_the_callers_buffer(taken, rows):
    X, A, B = _tensors(128, 256, 16, rows)
    buffer = torch.zeros(rows, 1, 192, dtype = X.dtype)
    out = buffer[:, :, :128]
    W = torch.zeros(1, dtype = torch.uint8)
    version = out._version
    assert L.nf4_lora_linear(X, W, _state(128, 256), A, B, 1.0, None, out) is out
    assert out._version > version + 1  # the stand-in's fill_ is one
    assert (out == 1).all() and (buffer[:, :, 128:] == 0).all()


def test_a_result_in_a_wider_buffer_is_the_next_input(taken):
    """The MLP leaves its result in a wider buffer, so from two rows on the next layer's rows lie apart."""
    W = torch.zeros(1, dtype = torch.uint8)
    X, A, B = _tensors(256, 256, 16, 4)
    for width in (512, 300):
        out = torch.zeros(4, 1, width, dtype = X.dtype)[:, :, :256]
        assert L.nf4_lora_linear(X, W, _state(256, 256), A, B, 1.0, None, out) is out
        assert not out.is_contiguous()
        assert L.nf4_lora_linear(out, W, _state(256, 256), A, B, 1.0) is not None
    assert len(taken) == 4
    assert L.nf4_lora_linear(X[:1].expand(4, 1, 256), W, _state(256, 256), A, B, 1.0) is None


def test_a_failure_turns_it_off(monkeypatch, taken, capsys):
    def broken(*args):
        raise RuntimeError("HIP error 98")

    monkeypatch.setattr(L, "nf4_lora_rows", broken)
    X, A, B = _tensors(128, 256, 16, 4)
    for _ in range(2):
        assert L.nf4_lora_linear(X, torch.zeros(1), _state(128, 256), A, B, 1.0) is None
    assert capsys.readouterr().out.count("is off") == 1


def test_the_build_is_kept_and_a_failed_write_leaves_nothing(monkeypatch, tmp_path):
    from unsloth.kernels import hip_runtime as H

    built = []
    monkeypatch.setenv("UNSLOTH_HIP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(H, "_compiler_version", lambda: "7.1")
    monkeypatch.setattr(H, "_compile", lambda source, options: built.append(source) or b"code")

    def full(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(H.os, "replace", full)
        assert H._build("a", []) == b"code" and not list(tmp_path.iterdir())
    assert H._build("a", []) == H._build("a", []) == b"code" and len(built) == 2
    next(tmp_path.iterdir()).write_bytes(b"damaged")
    assert H._build("a", []) == b"code" and len(built) == 3


def _radeon():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return name.split(":")[0].startswith(("gfx110", "gfx115", "gfx120"))


gpu = pytest.mark.skipif(not _radeon(), reason = "needs a Radeon of the RDNA 3 family or newer")


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("R", [1, 8, 16, 20, 32, 64])
@pytest.mark.parametrize("N, K", [(32, 64), (1000, 448), (1024, 1024), (3072, 1024), (1024, 3072)])
def test_products_match_float64(monkeypatch, N, K, R, nested, dtype):
    monkeypatch.setattr(L, "_ENV", "all")
    g = torch.Generator().manual_seed(N + K)
    levels = torch.linspace(-1, 1, 16)
    levels[7] = 0.0
    packed = torch.randint(0, 256, (N * K // 2,), dtype = torch.uint8, generator = g)
    codes = torch.stack([packed >> 4, packed & 15], 1).reshape(-1, 64).long()
    blocks = N * K // 64
    if nested:
        absmax = torch.randint(0, 256, (blocks,), dtype = torch.uint8, generator = g)
        code2, absmax2 = (
            torch.linspace(-1, 1, 256),
            torch.rand(-(blocks // -256), generator = g) * 0.01,
        )
        offset = torch.tensor(0.05)
        scales = code2[absmax.long()] * absmax2.repeat_interleave(256)[:blocks] + offset
        parts = (absmax, code2, absmax2, offset)
    else:
        scales = torch.rand(blocks, generator = g) * 0.05
        parts = (scales, None, None, None)
    W = (levels[codes].double() * scales.double()[:, None]).reshape(N, K).cuda()
    parts = [None if t is None else t.cuda() for t in parts]
    for rows in (1, 4, 8, 9, 16):
        X, A, B = _tensors(N, K, R, rows, dtype, "cuda")
        X = X[:, 0]
        for bias in (None, torch.randn(N, generator = g).to(dtype).cuda()):
            want = X.double() @ W.t() + 0.5 * (X.double() @ A.double().t()) @ B.double().t()
            want = want if bias is None else want + bias.double()
            got = L.nf4_lora_rows(X, packed.cuda(), *parts, levels.cuda(), N, A, B, 0.5, bias)
            error = (got.double() - want).norm(dim = 1) / want.norm(dim = 1)
            # One rounding of the levels to 16 bit and one of the result.
            assert error.max() < (4e-3 if dtype is torch.bfloat16 else 6e-4), (rows, error.max())
            wide = torch.full((rows, N + 24), 7.0, dtype = dtype, device = "cuda")
            L.nf4_lora_rows(
                X, packed.cuda(), *parts, levels.cuda(), N, A, B, 0.5, bias, wide[:, :N]
            )
            assert torch.equal(wide[:, :N], got) and (wide[:, N:] == 7).all()
            apart = torch.full((rows, K + 64), 7.0, dtype = dtype, device = "cuda")
            apart[:, :K] = X
            again = L.nf4_lora_rows(
                apart[:, :K], packed.cuda(), *parts, levels.cuda(), N, A, B, 0.5, bias
            )
            assert torch.equal(again, got)


@gpu
def test_a_layer_is_as_close_to_float32_as_one_by_one(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    from unsloth.kernels import utils as U

    layer = bnb.nn.Linear4bit(
        1024, 1024, bias = False, compute_dtype = torch.bfloat16, quant_type = "nf4"
    )
    layer = layer.to(
        torch.bfloat16
    ).cuda()  # as a model is loaded: the old route reads the dtype it was packed from
    X, A, B = _tensors(1024, 1024, 16, 4, device = "cuda")
    monkeypatch.setattr(L, "_ENV", "all")
    params = (layer.weight, layer.weight.quant_state, A, B, 1.0, None)
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: params)
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    W = U.fast_dequantize(layer.weight, layer.weight.quant_state, use_global_buffer = False).double()
    want = X.double() @ W.reshape(1024, 1024).t() + (X.double() @ A.double().t()) @ B.double().t()
    errors = []
    with torch.no_grad():
        for kernel in (U._nf4_lora_linear, None):
            monkeypatch.setattr(U, "_nf4_lora_linear", kernel)
            before = L.STATS["calls"]
            out = U.fast_linear_forward(layer, X)
            assert L.STATS["calls"] - before == (kernel is not None)
            errors.append(((out.double() - want).norm() / want.norm()).item())
    assert errors[0] <= 1.1 * errors[1], errors


@gpu
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_every_layer_of_a_decode_step_takes_it(monkeypatch, tmp_path, rows):
    pytest.importorskip("bitsandbytes")
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    import unsloth.models._decode_graphs as G
    from unsloth import FastLanguageModel

    config = Qwen2Config(
        vocab_size = 1000, hidden_size = 512, intermediate_size = 1536, num_hidden_layers = 3,
        num_attention_heads = 8, num_key_value_heads = 2, tie_word_embeddings = True,
    )  # fmt: skip
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(
        "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-Coder"
    ).save_pretrained(tmp_path)
    model, _ = FastLanguageModel.from_pretrained(
        str(tmp_path), max_seq_length = 128, load_in_4bit = True, dtype = torch.bfloat16
    )
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = FastLanguageModel.get_peft_model(model, r = 16, target_modules = names)
    FastLanguageModel.for_inference(model)
    monkeypatch.setattr(L, "_ENV", "all")
    monkeypatch.setattr(G, "ENABLED", False)
    ids = torch.randint(5, 900, (rows, 9), device = "cuda")
    monkeypatch.setattr(L, "STATS", {"calls": 0, "refused": 0})
    with torch.no_grad():
        model.generate(
            input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 9,
            min_new_tokens = 9, do_sample = False, pad_token_id = 0,
        )  # fmt: skip
    assert L.STATS == {"calls": 8 * 3 * len(names), "refused": 0}
