# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Untied quantized GGUF lm_head stays packed (`gguf_packed_head`) and matches the dense head."""

import pathlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from unsloth.models import gguf_packed as gp
from unsloth.models import gguf_packed_head as gph
from tests.test_gguf_packed_lora import _VOCAB, _new_gguf_path, _write_llama_gguf

zoo_head = pytest.importorskip("unsloth_zoo.fused_losses.packed_head")


def _load(path, monkeypatch, packed_head):
    from transformers import AutoModelForCausalLM
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "1" if packed_head else "0")
    with gp.gguf_packed_load():
        return AutoModelForCausalLM.from_pretrained(
            path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )


@pytest.fixture
def pair(tmp_path, monkeypatch):
    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    return _load(tmp_path, monkeypatch, False), _load(tmp_path, monkeypatch, True)


def test_untied_head_holds_no_16bit_weight(pair):
    dense, packed = pair
    assert type(dense.lm_head) is nn.Linear
    assert dense._unsloth_gguf_packed_census.get("packed_head") is None
    head = packed.lm_head
    assert isinstance(head, gph.UnslothGGUFOutputHead)
    assert packed._unsloth_gguf_packed_census["packed_head"] == "lm_head"
    assert "lm_head" not in packed._unsloth_gguf_packed_census["dequantized"]
    assert dense.lm_head.weight.numel() == _VOCAB * dense.config.hidden_size
    assert [p.dtype for p in head.parameters()] == [torch.uint8]
    assert (
        head.weight_packed.numel()
        < dense.lm_head.weight.numel() * dense.lm_head.weight.element_size() / 3
    )
    assert torch.equal(head.dequantize_weight(torch.float32), dense.lm_head.weight)
    assert head.unsloth_weight_meta().dtype == torch.float32


def test_logits_and_logits_to_keep_match(pair, monkeypatch):
    dense, packed = pair
    monkeypatch.setattr(gph, "_FORWARD_CHUNK_ELEMS", 1)  # forces multi-chunk logits (256-row floor)
    ids = torch.randint(0, _VOCAB, (2, 9), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, b = dense(input_ids = ids).logits, packed(input_ids = ids).logits
        kept = packed(input_ids = ids, logits_to_keep = 3).logits
    torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(kept, b[:, -3:], rtol = 1e-5, atol = 1e-5)


def test_packed_head_forward_backward_match_dense(pair, monkeypatch):
    dense, packed = pair
    monkeypatch.setattr(gph, "_FORWARD_CHUNK_ELEMS", 1)
    x = torch.randn(3, 5, dense.config.hidden_size)
    x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
    g = torch.randn(3, 5, _VOCAB)
    (dense.lm_head(x1) * g).sum().backward()
    (packed.lm_head(x2) * g).sum().backward()
    torch.testing.assert_close(x2.grad, x1.grad, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("transform", [{}, {"logit_softcapping": 4.0}])
def test_fused_loss_decodes_vocabulary_chunks_only(pair, monkeypatch, transform):
    from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss

    dense, packed = pair
    monkeypatch.setattr(zoo_head, "_VOCAB_CHUNK", 100)

    def whole_head(*args, **kwargs):
        raise AssertionError("the loss decoded the whole head")

    monkeypatch.setattr(gph.UnslothGGUFOutputHead, "dequantize_weight", whole_head)
    torch.manual_seed(0)
    hidden = torch.randn(2, 9, dense.config.hidden_size) * 4
    labels = torch.randint(0, _VOCAB, (2, 9))
    labels[1, :3] = -100
    h1, h2 = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    reference = unsloth_fused_ce_loss(None, h1, dense.lm_head.weight, None, labels, **transform)
    reference.backward()
    calls = zoo_head._PACKED_HEAD_CE_CALLS
    loss = unsloth_fused_ce_loss(
        None, h2, None, None, labels, lm_head_module = packed.lm_head, **transform
    )
    loss.backward()
    assert zoo_head._PACKED_HEAD_CE_CALLS == calls + 1
    torch.testing.assert_close(loss, reference, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(h2.grad, h1.grad, rtol = 1e-4, atol = 1e-7)


def test_lora_step_matches_dense_head(pair):
    peft = pytest.importorskip("peft")
    dense, packed = pair
    ids = torch.randint(0, _VOCAB, (2, 9), generator = torch.Generator().manual_seed(1))
    losses, grads = [], []
    for model in (dense, packed):
        torch.manual_seed(0)
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False
            ),
        )
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        losses.append(out.loss.detach())
        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
    assert isinstance(
        packed.lm_head, gph.UnslothGGUFOutputHead
    ), "all-linear leaves the output head alone"
    torch.testing.assert_close(losses[1], losses[0], rtol = 1e-5, atol = 0)
    assert grads[0].keys() == grads[1].keys()
    for key in grads[0]:
        torch.testing.assert_close(grads[1][key], grads[0][key], rtol = 1e-4, atol = 1e-6, msg = key)


@pytest.mark.parametrize("how", ["lora", "modules_to_save"])
def test_training_lm_head_decodes_it_first(pair, how, capsys):
    peft = pytest.importorskip("peft")
    dense, packed = pair
    expected = dense.lm_head.weight.detach().clone()
    head = packed.lm_head
    if how == "lora":
        config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "lm_head"])
    else:
        config = peft.LoraConfig(
            r = 4, lora_alpha = 8, target_modules = ["q_proj"], modules_to_save = ["lm_head"]
        )
    model = peft.get_peft_model(packed, config)
    assert "packed GGUF output head is decoded" in capsys.readouterr().out
    assert type(head) is nn.Linear and torch.equal(head.weight, expected)
    ids = torch.randint(0, _VOCAB, (1, 7), generator = torch.Generator().manual_seed(2))
    model(input_ids = ids, labels = ids).loss.backward()
    trained = [
        n
        for n, p in model.named_parameters()
        if "lm_head" in n and p.requires_grad and p.grad is not None
    ]
    assert trained, "lm_head gets a gradient"


def test_a_packed_head_offloaded_first_trains_and_is_saved(pair, tmp_path):
    # get_peft_model of FastLanguageModel moves the head to disk before PEFT copies it.
    peft = pytest.importorskip("peft")
    from peft.utils import get_peft_model_state_dict
    from unsloth.models._utils import offload_output_embeddings

    dense, packed = pair
    offload_output_embeddings(packed, str(tmp_path))
    config = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"], modules_to_save = ["lm_head"]
    )
    model = peft.get_peft_model(packed, config)
    ids = torch.randint(0, _VOCAB, (1, 7), generator = torch.Generator().manual_seed(2))
    model(input_ids = ids, labels = ids).loss.backward()
    trained = {n: p for n, p in model.named_parameters() if "lm_head" in n and p.requires_grad}
    assert len(trained) == 1 and next(iter(trained.values())).grad.abs().sum() > 0
    saved = get_peft_model_state_dict(model)
    assert torch.equal(saved["base_model.model.lm_head.weight"], dense.lm_head.weight)


def test_dense_base_export_writes_the_head(pair, tmp_path):
    from safetensors.torch import load_file

    dense, packed = pair
    out = gp.write_gguf_dense_base(packed, tmp_path / "base", dtype = torch.float32)
    tensors = {}
    for f in pathlib.Path(out).glob("*.safetensors"):
        tensors.update(load_file(f))
    assert torch.equal(tensors["lm_head.weight"], dense.lm_head.weight)


def test_switch_off_or_old_zoo_keeps_the_head_dense(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "0")
    assert not gph.packed_output_head_enabled()
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "1")
    assert gph.packed_output_head_enabled()
    monkeypatch.setattr(zoo_head, "PACKED_LM_HEAD_CE", 0)
    assert not gph.packed_output_head_enabled()


def _fill_trainable_token_deltas(model, value):
    filled = 0
    for module in model.modules():
        delta = getattr(module, "trainable_tokens_delta", None)
        if delta is not None and "default" in delta:
            with torch.no_grad():
                delta["default"].fill_(value)
            filled += 1
    return filled


def _merged_export(model, tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    out = tmp_path / "merged"
    with gp.gguf_dense_base_for_merge(model, out, dtype = torch.float32) as resolver:
        merge_and_overwrite_lora(
            resolver, model = model, save_directory = str(out), output_dtype = torch.float32
        )
    tensors = {}
    for f in out.glob("*.safetensors"):
        tensors.update(load_file(f))
    return out, tensors


def test_trainable_tokens_on_the_head_export_the_trained_rows(pair, tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    dense, packed = pair
    rows = [10, 11]
    expected_head = dense.lm_head.weight.detach().clone()
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "v_proj"],
        trainable_token_indices = {"embed_tokens": rows, "lm_head": rows},
    )
    model = peft.get_peft_model(packed, config)
    base_head = model.base_model.model.lm_head.token_adapter.base_layer
    assert type(base_head) is nn.Linear and torch.equal(base_head.weight, expected_head)
    assert _fill_trainable_token_deltas(model, 0.5) == 2
    ids = torch.tensor([[1, 2, 3, 10, 11]])
    with torch.no_grad():
        live = model(input_ids = ids).logits

    out, tensors = _merged_export(model, tmp_path, monkeypatch)
    assert "model.embed_tokens.weight" in tensors and "lm_head.weight" in tensors
    assert not [k for k in tensors if "trainable_tokens" in k or "token_adapter" in k]
    torch.testing.assert_close(
        tensors["lm_head.weight"][rows], torch.full_like(expected_head[rows], 0.5)
    )
    torch.testing.assert_close(tensors["lm_head.weight"][:10], expected_head[:10])
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype = torch.float32).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, live, rtol = 1e-5, atol = 1e-5)

    merged = model.merge_and_unload()
    with torch.no_grad():
        torch.testing.assert_close(merged(input_ids = ids).logits, live, rtol = 1e-5, atol = 1e-5)


def test_standalone_trainable_tokens_on_the_head_merge(pair):
    peft = pytest.importorskip("peft")
    dense, packed = pair
    rows = [10, 11]
    expected = dense.lm_head.weight.detach().clone()
    model = peft.get_peft_model(
        packed, peft.TrainableTokensConfig(target_modules = ["lm_head"], token_indices = rows)
    )
    assert _fill_trainable_token_deltas(model, 0.5) == 1
    merged = model.merge_and_unload()
    assert type(merged.lm_head) is nn.Linear
    torch.testing.assert_close(merged.lm_head.weight[rows], torch.full_like(expected[rows], 0.5))
    torch.testing.assert_close(merged.lm_head.weight[:10], expected[:10])


def test_standalone_trainable_tokens_on_the_head_export_the_trained_rows(
    pair, tmp_path, monkeypatch
):
    # A standalone TrainableTokensLayer's base_layer is the untrained head; the export once wrote those rows.
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    dense, packed = pair
    rows = [10, 11]
    expected = dense.lm_head.weight.detach().clone()
    model = peft.get_peft_model(
        packed, peft.TrainableTokensConfig(target_modules = ["lm_head"], token_indices = rows)
    )
    assert _fill_trainable_token_deltas(model, 0.5) == 1
    ids = torch.tensor([[1, 2, 3, 10, 11]])
    with torch.no_grad():
        live = model(input_ids = ids).logits
    out, tensors = _merged_export(model, tmp_path, monkeypatch)
    torch.testing.assert_close(
        tensors["lm_head.weight"][rows], torch.full_like(expected[rows], 0.5)
    )
    torch.testing.assert_close(tensors["lm_head.weight"][:10], expected[:10])
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype = torch.float32).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, live, rtol = 1e-5, atol = 1e-5)


def test_trainable_embedding_tokens_keep_the_embedding_in_the_export(pair, tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    dense, packed = pair
    rows = [10, 11]
    expected_embed = dense.model.embed_tokens.weight.detach().clone()
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "v_proj"],
        trainable_token_indices = {"embed_tokens": rows},
    )
    model = peft.get_peft_model(packed, config)
    assert isinstance(model.base_model.model.lm_head, gph.UnslothGGUFOutputHead)
    assert _fill_trainable_token_deltas(model, 0.5) == 1
    ids = torch.tensor([[1, 2, 3, 10, 11]])
    with torch.no_grad():
        live = model(input_ids = ids).logits

    out, tensors = _merged_export(model, tmp_path, monkeypatch)
    assert "model.embed_tokens.weight" in tensors and "lm_head.weight" in tensors
    torch.testing.assert_close(
        tensors["model.embed_tokens.weight"][rows], torch.full_like(expected_embed[rows], 0.5)
    )
    torch.testing.assert_close(tensors["model.embed_tokens.weight"][:10], expected_embed[:10])
    torch.testing.assert_close(tensors["lm_head.weight"], dense.lm_head.weight)
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype = torch.float32).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, live, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize(
    "rocm,arch,env,triton,kernel",
    [
        (True, "gfx1201", None, True, True),
        (True, "gfx1151", None, True, True),
        (True, "gfx1200", None, True, True),
        (True, "gfx1200", None, False, False),
        (True, "gfx1100", None, True, False),
        (True, "gfx1201", "0", True, False),
        (False, "", None, False, False),
    ],
)
def test_radeon_unpacks_the_head_with_the_kernel(
    pair, monkeypatch, rocm, arch, env, triton, kernel
):
    dense, packed = pair
    head = packed.lm_head
    reference = SimpleNamespace(**{**vars(gp.gguf_ops()), "name": "reference"})
    calls = []

    def dequantize(*args):
        calls.append(args[2])
        return gp._ref.dequantize_gguf(*args)

    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: SimpleNamespace(dequantize = dequantize))
    monkeypatch.setattr(gp, "_ON_ROCM", rocm)
    monkeypatch.setattr(gp, "_zoo_unpacks_well", lambda device, ggml_type: triton)
    properties = SimpleNamespace(gcnArchName = f"{arch}:sramecc-:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    measured = gph._kernel_decode_measured.__wrapped__(torch.device("cuda", 0), head.ggml_type)
    monkeypatch.setattr(gph, "_kernel_decode_measured", lambda device, ggml_type: measured)
    monkeypatch.delenv("UNSLOTH_GGUF_KERNELS", raising = False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_GGUF_HEAD_KERNEL", env)
    gph._kernel_decode.cache_clear()
    try:
        want = dense.lm_head.weight
        assert torch.equal(head.unsloth_decode_rows(2, 9), want[2:9])
        assert torch.equal(head.unsloth_gather_rows(torch.tensor([5, 1, 5])), want[[5, 1, 5]])
        x = torch.randn(3, want.shape[1], requires_grad = True)
        y = head(x)
        g = torch.randn_like(y)
        torch.testing.assert_close(y, x @ want.t(), rtol = 1e-5, atol = 1e-5)
        torch.testing.assert_close(torch.autograd.grad(y, x, g)[0], g @ want, rtol = 1e-5, atol = 1e-5)
        assert len(calls) == (4 if kernel else 0)
    finally:
        gph._kernel_decode.cache_clear()


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
@pytest.mark.parametrize("ggml_type", [8, 12, 13, 14, 15])
def test_a_radeon_head_without_triton_takes_the_pieces_only_where_they_were_faster(
    monkeypatch, arch, ggml_type
):
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    monkeypatch.setattr(gp, "_zoo_unpacks_with_triton", lambda device: False)
    monkeypatch.setattr(gp, "_zoo_unpacks_in_pieces", lambda: True)
    monkeypatch.setattr(gp, "_faster_in_pieces", gp._faster_in_pieces.__wrapped__)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName = arch)
    )
    measured = gph._kernel_decode_measured.__wrapped__(torch.device("cuda", 0), ggml_type)
    assert measured is (arch == "gfx1151" and ggml_type in (8, 12, 14))


def test_eager_cuda_head_uses_kernel_when_the_decode_cannot_be_traced(monkeypatch):
    reference, eager = SimpleNamespace(name = "reference"), object()
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gph, "_kernel_decode", lambda: eager)
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: device.type == "cuda")
    monkeypatch.delenv("UNSLOTH_GGUF_KERNELS", raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_HEAD_KERNEL", raising = False)
    cuda = SimpleNamespace(device = torch.device("cuda", 0))
    assert gph._head_ops(torch.empty(1, device = "cpu"), 8) is reference
    assert gph._head_ops(cuda, 8) is eager
    monkeypatch.setenv("UNSLOTH_GGUF_HEAD_KERNEL", "0")
    assert gph._head_ops(cuda, 8) is reference
    monkeypatch.delenv("UNSLOTH_GGUF_HEAD_KERNEL")
    monkeypatch.setenv("UNSLOTH_GGUF_KERNELS", "reference")
    assert gph._head_ops(cuda, 8) is reference
    monkeypatch.delenv("UNSLOTH_GGUF_KERNELS")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert gph._head_ops(cuda, 8) is reference
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert gph._head_ops(cuda, 8) is eager
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: False)
    assert gph._head_ops(cuda, 8) is reference
