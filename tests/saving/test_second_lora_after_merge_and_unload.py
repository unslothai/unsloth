# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch
from real_accelerator import has_real_cuda

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)
zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

from unsloth.models.fsdp2_save import weights_read_from_the_checkpoint

IDS = torch.arange(3, 27).reshape(2, 12)


@pytest.fixture(autouse = True)
def _no_card(monkeypatch):
    if has_real_cuda():
        return
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")


def _logits(model):
    with torch.no_grad():
        device = next(model.parameters()).device
        return model.eval()(input_ids = IDS.to(device)).logits.float().cpu()


def _load(folder, bits = 16):
    dtype = (
        torch.float16
        if has_real_cuda() and not torch.cuda.is_bf16_supported(including_emulation = False)
        else torch.bfloat16
    )
    config = transformers.LlamaConfig(
        hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, vocab_size = 96, max_position_embeddings = 64, tie_word_embeddings = False,
        attention_bias = True,
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).to(dtype).save_pretrained(folder)
    kwargs = {}
    if bits != 16:
        pytest.importorskip("bitsandbytes")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit = bits == 4,
            load_in_8bit = bits == 8,
            bnb_4bit_quant_type = "nf4",
            bnb_4bit_compute_dtype = dtype,
        )
    return transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = dtype, **kwargs)


def _lora(
    model,
    seed,
    targets = ("q_proj", "v_proj", "up_proj"),
    **kwargs,
):
    config = peft.LoraConfig(
        r = 4, lora_alpha = 4, target_modules = list(targets), task_type = "CAUSAL_LM", **kwargs
    )
    model = peft.get_peft_model(model, config)
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.add_(torch.randn_like(param) * (0.2 if "lora_" in name else 0.05))
    return model


def _saved(model, folder):
    save.unsloth_generic_save(model, None, folder, save_method = "merged_16bit")
    return _logits(transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32))


def _error(got, want):
    return ((got - want).norm() / want.norm()).item()


@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize(
    "second",
    [
        {},
        {"use_dora": True},
        {"modules_to_save": ["lm_head"]},
        {"trainable_token_indices": [5, 6]},
    ],
    ids = lambda kwargs: next(iter(kwargs), "lora"),
)
def test_the_first_lora_is_in_the_merged_model(bits, second, tmp_path):
    if bits == 8 and "use_dora" in second and not has_real_cuda():
        pytest.skip(reason = "PEFT needs CUDA for 8-bit DoRA")
    model = _lora(_load(tmp_path / "base", bits), 1).merge_and_unload()
    first = _logits(model)
    model = _lora(model, 2, **second)
    want = _logits(model)
    assert _error(first, want) > 0.05
    modules = [type(m) for m in model.modules()]
    assert _error(_saved(model, str(tmp_path / "out")), want) < 0.03
    assert not weights_read_from_the_checkpoint(model)
    assert [type(m) for m in model.modules()] == modules and torch.equal(_logits(model), want)


@pytest.mark.parametrize("bits", [16, 4])
@pytest.mark.parametrize("second", [{}, {"use_dora": True}], ids = ["lora", "dora"])
def test_a_merged_second_lora_is_added_once_and_the_live_model_stays(
    bits, second, tmp_path, monkeypatch
):
    import weakref

    model = _lora(_lora(_load(tmp_path / "base", bits), 1).merge_and_unload(), 2, **second)
    model.merge_adapter()
    want = _logits(model)
    copies, live = [], []
    layer = type(model.get_base_model().model.layers[0].self_attn.q_proj)
    unmerge = layer.unmerge

    def track(self):
        unmerge(self)
        copies.append(weakref.ref(self.get_base_layer()))
        live.append(sum(ref() is not None for ref in copies))

    with monkeypatch.context() as m:
        m.setattr(layer, "unmerge", track)
        got = _saved(model, str(tmp_path / "out"))
    assert len(live) >= 6 and max(live) == 1, live
    # The 4-bit merge rounds the live weights, the file does not.
    assert _error(got, want) < (0.03 if bits == 16 else 0.25)
    assert torch.equal(_logits(model), want)
    model.unmerge_adapter()


@pytest.mark.parametrize(
    "first, changed",
    [
        ({"modules_to_save": ["down_proj"]}, True),
        ({"bias": "all"}, True),
        ({"init_lora_weights": "pissa"}, True),
        ({"merged": True}, True),
        ({"init_lora_weights": "gaussian"}, False),
        ({}, False),
    ],
    ids = ["modules_to_save", "bias", "pissa", "merged", "gaussian", "lora"],
)
def test_unload_counts_only_when_it_changed_the_base(first, changed, tmp_path):
    first = dict(first)
    merged = first.pop("merged", False)
    model = _lora(_load(tmp_path / "base"), 1, **first)
    if merged:
        model.merge_adapter()
    model = _lora(model.unload(), 2)
    assert _error(_saved(model, str(tmp_path / "out")), _logits(model)) < 0.03
    assert save.base_changed_since_load(model) == changed


def test_failed_save_restores_wrappers_and_cleans_up(tmp_path, monkeypatch):
    base = _lora(_load(tmp_path / "base"), 1).merge_and_unload()
    model = _lora(base, 2, modules_to_save = ["lm_head"])
    modules = list(model.modules())
    want = _logits(model)
    model_head = base.lm_head

    def fail(*args, **kwargs):
        assert base.lm_head is model_head.original_module
        raise OSError("disk full")

    monkeypatch.setattr(base, "save_pretrained", fail)
    with pytest.raises(OSError, match = "disk full"):
        _saved(model, str(tmp_path / "out"))
    assert list(model.modules()) == modules and torch.equal(_logits(model), want)
    assert not list(tmp_path.glob(".unsloth_gguf_dense_base_*"))


def test_a_lora_after_full_finetuning_keeps_the_finetuning(tmp_path):
    model = _load(tmp_path / "base")
    model._unsloth_full_finetuning = True
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight.mul_(5)
    model = _lora(model, 1)
    assert _error(_saved(model, str(tmp_path / "out")), _logits(model)) < 0.03


def test_changed_base_keeps_frozen_tables(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file
    from unsloth.models import gguf_packed
    from unsloth_zoo.frozen_table_store import FrozenTableStore, UnslothFrozenTableEmbedding

    base = _lora(_load(tmp_path / "base", 4), 1).merge_and_unload()
    rows = torch.arange(96).view(12, 8).to(base.dtype)
    path = str(tmp_path / "table.safetensors")
    save_file({"emb.weight": rows}, path)
    base.emb = UnslothFrozenTableEmbedding(12, 8, dtype = rows.dtype, table_name = "emb")
    base.emb.export_decoded = "weight"
    base.emb.frozen_table_store = FrozenTableStore.from_checkpoint(
        path, {"weight": ["emb.weight"]}, mode = "disk"
    )
    monkeypatch.setattr(gguf_packed, "_FROZEN_STREAM_BYTES", 0)
    folder = tmp_path / "dense"
    try:
        save.write_changed_base(_lora(base, 2), str(folder))
        weights = {k: v for f in folder.glob("*.safetensors") for k, v in load_file(f).items()}
        assert torch.equal(weights["emb.weight"], rows)
    finally:
        base.emb.frozen_table_store.close()


def test_changed_base_keeps_shared_embeddings(tmp_path):
    config = transformers.T5Config(vocab_size = 32, d_model = 16, d_ff = 32, num_layers = 1, num_heads = 2)
    base = transformers.T5ForConditionalGeneration(config).bfloat16()
    lora = peft.LoraConfig(r = 2, target_modules = ["q"], task_type = "SEQ_2_SEQ_LM")
    base = peft.get_peft_model(base, lora).merge_and_unload()
    model = peft.get_peft_model(base, lora)
    model.merge_adapter()
    save.write_changed_base(model, str(tmp_path))
    saved = transformers.T5ForConditionalGeneration.from_pretrained(tmp_path)
    for layer in (saved.shared, saved.encoder.embed_tokens, saved.decoder.embed_tokens):
        assert torch.equal(layer.weight, base.shared.weight)


def test_changed_base_flushes_before_decoding_all_weights(tmp_path, monkeypatch):
    bnb = pytest.importorskip("bitsandbytes.functional")
    from unsloth.models import gguf_packed

    model = _lora(_lora(_load(tmp_path / "base", 4), 1).merge_and_unload(), 2)
    decode, folder, flushed = bnb.dequantize_4bit, tmp_path / "dense", []

    def record_decode(*args, **kwargs):
        flushed.append(any(folder.glob("*.safetensors")))
        return decode(*args, **kwargs)

    monkeypatch.setattr(gguf_packed, "_dense_shard_bytes", lambda: 16384)
    monkeypatch.setattr(bnb, "dequantize_4bit", record_decode)
    save.write_changed_base(model, str(folder), dtype = torch.float32)
    assert not flushed[0] and flushed[-1]
    assert transformers.AutoConfig.from_pretrained(folder).dtype == torch.float32


@pytest.mark.parametrize(
    "method, expected",
    [("bf16", ["bf16"]), ("mxfp4", ["bf16"]), (["MXFP4", "q8_0"], ["bf16", "q8_0"])],
)
def test_gpt_oss_gguf_is_made_from_the_changed_base(tmp_path, monkeypatch, method, expected):
    config = transformers.GptOssConfig(
        hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, vocab_size = 96, num_local_experts = 3, num_experts_per_tok = 2,
        layer_types = ["full_attention"] * 2, pad_token_id = 0,
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.GptOssForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path / "base", dtype = torch.bfloat16
    )
    targets = ["q_proj", "v_proj"]
    model = _lora(_lora(model, 1, targets).merge_and_unload(), 2, targets)
    with monkeypatch.context() as m:
        packed = (None, None, True, "mxfp4")
        m.setattr(zoo_saving, "determine_base_model_source", lambda *args: packed)
        assert save._gpt_oss_mxfp4_method(model, "mxfp4") == "merged_16bit"

    tokenizers = pytest.importorskip("tokenizers")
    words = tokenizers.models.WordLevel({f"t{i}": i for i in range(96)}, unk_token = "t0")
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizers.Tokenizer(words), unk_token = "t0", eos_token = "t1"
    )
    folder, errors = str(tmp_path / "gguf"), []

    def convert(*args, **kwargs):
        merged = transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32)
        errors.append(_error(_logits(merged), _logits(model)))
        assert not kwargs["is_gpt_oss"] and kwargs["quantization_method"] == expected
        raise KeyboardInterrupt

    monkeypatch.setattr(save, "save_to_gguf", convert)
    with pytest.raises(KeyboardInterrupt):
        save.unsloth_save_pretrained_gguf(model, folder, tokenizer, quantization_method = method)
    assert errors[0] < 0.03


def test_inkling2_is_refused_since_its_writer_reads_the_original(monkeypatch):
    monkeypatch.setattr(save, "is_inkling2_config", lambda config: True)
    model = torch.nn.Module()
    assert save._inkling2_writer_saves(model)
    model._unsloth_peft_merged = True
    with pytest.raises(RuntimeError, match = "merge_and_unload"):
        save._inkling2_writer_saves(model)
