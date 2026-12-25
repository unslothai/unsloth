# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""modules_to_save on a bitsandbytes layer: the layer is trained as a plain linear, since packed codes cannot be."""

import pytest
import torch
from real_accelerator import has_real_cuda

pytest.importorskip("sentence_transformers")
pytest.importorskip("bitsandbytes")

from sentence_transformers import SentenceTransformer  # noqa: E402

import unsloth.models.sentence_transformer as st_module  # noqa: E402
from unsloth import FastSentenceTransformer  # noqa: E402

DEVICE = "cuda" if has_real_cuda() else "cpu"
TEXTS = ["a red square", "square a a red", "red"]


@pytest.fixture(autouse = True)
def _bf16(monkeypatch):
    if DEVICE == "cpu":
        monkeypatch.setattr(st_module, "is_bfloat16_supported", lambda *args, **kwargs: True)


@pytest.fixture(scope = "module")
def config():
    from transformers import BertConfig
    return BertConfig(
        vocab_size = 8,
        hidden_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 64,
        max_position_embeddings = 64,
        hidden_dropout_prob = 0.0,
        attention_probs_dropout_prob = 0.0,
    )


@pytest.fixture(scope = "module")
def base_dir(tmp_path_factory, config):
    from transformers import BertModel, BertTokenizerFast

    tmp = tmp_path_factory.mktemp("st_bnb")
    vocab = tmp / "vocab.txt"
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"]
    vocab.write_text("\n".join(words), encoding = "utf-8")
    torch.manual_seed(0)
    path = str(tmp / "base")
    BertModel(config).save_pretrained(path)
    BertTokenizerFast(vocab_file = str(vocab)).save_pretrained(path)
    SentenceTransformer(path, device = "cpu").save_pretrained(path)
    return path


def _load(
    path,
    dtype,
    four = True,
):
    return FastSentenceTransformer.from_pretrained(
        path,
        max_seq_length = 32,
        dtype = dtype,
        load_in_4bit = four,
        load_in_16bit = False,
        device_map = DEVICE,
    )


def _add_lora(model, modules_to_save):
    return FastSentenceTransformer.get_peft_model(
        model, r = 4, target_modules = ["query"], modules_to_save = modules_to_save
    )


def _encode(model):
    return model.encode(TEXTS, convert_to_tensor = True).float().cpu()


def _saved_copies(model):
    return {n: p for n, p in model.named_parameters() if ".modules_to_save." in n}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("name", ["pooler", "output.dense"])
def test_a_4bit_layer_can_be_fully_trained(base_dir, dtype, name, tmp_path):
    want = _encode(_load(base_dir, dtype))
    model = _add_lora(_load(base_dir, dtype), [name])
    copies = _saved_copies(model)
    assert copies and all(p.requires_grad and p.is_floating_point() for p in copies.values())
    trained_in = torch.float32 if dtype == torch.float16 else dtype
    assert {p.dtype for p in copies.values()} == {trained_in}
    # It starts from the 4-bit values, and hidden states keep their dtype outside autocast.
    torch.testing.assert_close(_encode(model), want, atol = 1e-2, rtol = 0)

    encoder = model[0].auto_model
    tokens = model.tokenize(TEXTS)  # newer versions add texts beside the tensors
    out = encoder(
        **{k: v.to(encoder.device) for k, v in tokens.items() if isinstance(v, torch.Tensor)}
    )
    (out.last_hidden_state.float().square().sum() + out.pooler_output.float().sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in copies.values())

    with torch.no_grad():
        for param in copies.values():
            param.mul_(4)
    trained = _encode(model)
    if name != "pooler":  # mean pooling does not read the pooler
        assert (trained - want).abs().max() > 5e-2
    folder = str(tmp_path / "lora")
    model.save_pretrained(folder)
    again = _load(folder, dtype)
    torch.testing.assert_close(_encode(again), trained, atol = 1e-2, rtol = 0)
    assert all(p.requires_grad for p in _saved_copies(again).values())

    merged = str(tmp_path / "merged")
    model.save_pretrained_merged(merged)
    torch.testing.assert_close(
        _encode(SentenceTransformer(merged, device = "cpu")), trained, atol = 2e-2, rtol = 0
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_plain_peft_on_a_quantized_decoder(bits):
    """FastModel hands its models to PEFT the same way; layers without a bias."""
    from peft import LoraConfig, get_peft_model
    from transformers import BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
    import tempfile

    torch.manual_seed(0)
    small = LlamaConfig(
        vocab_size = 32,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    quantize = (
        dict(load_in_4bit = True, bnb_4bit_quant_type = "nf4") if bits == 4 else dict(load_in_8bit = True)
    )
    with tempfile.TemporaryDirectory() as folder:
        LlamaForCausalLM(small).save_pretrained(folder)
        model = LlamaForCausalLM.from_pretrained(
            folder,
            dtype = torch.float32,
            device_map = {"": DEVICE},
            quantization_config = BitsAndBytesConfig(**quantize),
        )
    ids = torch.arange(12, device = DEVICE)[None]
    want = model(ids).logits.float()
    model = get_peft_model(
        model, LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["o_proj"])
    )
    copy = next(iter(_saved_copies(model).values()))
    assert copy.requires_grad and copy.is_floating_point()
    wrapper = model.base_model.model.model.layers[0].self_attn.o_proj
    for layer in (wrapper.original_module, wrapper.modules_to_save["default"]):
        assert type(layer) is torch.nn.Linear
        assert not hasattr(layer, "state") and not hasattr(layer, "quant_state")
    logits = model(ids).logits.float()
    torch.testing.assert_close(logits, want, atol = 2e-2, rtol = 0)
    logits.square().sum().backward()
    assert copy.grad.abs().sum() > 0
    with model.disable_adapter():
        torch.testing.assert_close(model(ids).logits.float(), want, atol = 2e-2, rtol = 0)
