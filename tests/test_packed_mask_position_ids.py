# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

try:
    import unsloth.utils.packing as packing_module
except ImportError:
    pytest.skip("unsloth.utils.packing needs the GPU import path", allow_module_level = True)

from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

DOCS = [[5 + (i * 7 + j * 3) % 100 for j in range(n)] for i, n in enumerate([7, 11, 9])]


def _config(model_type):
    small = dict(vocab_size = 128, max_position_embeddings = 64)
    if model_type == "afmoe":
        extra = dict(
            hidden_size = 64,
            intermediate_size = 128,
            moe_intermediate_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 4,
            head_dim = 16,
            num_experts = 4,
            num_experts_per_tok = 2,
            num_dense_layers = 1,
        )
    elif model_type == "opt":
        extra = dict(
            hidden_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            ffn_dim = 128,
            word_embed_proj_dim = 64,
        )
    elif model_type == "xglm":
        extra = dict(d_model = 64, num_layers = 2, attention_heads = 4, ffn_dim = 128)
    elif model_type == "biogpt":
        extra = dict(
            hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4, intermediate_size = 128
        )
    else:
        extra = dict(
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 4,
        )
    try:
        return transformers.AutoConfig.for_model(model_type, **small, **extra)
    except (KeyError, ValueError) as exc:
        pytest.skip(f"transformers {transformers.__version__} cannot build {model_type}: {exc}")


def _tiny(model_type, attn = "sdpa"):
    config = _config(model_type)
    torch.manual_seed(0)
    try:
        model = transformers.AutoModelForCausalLM.from_config(
            config, torch_dtype = torch.float32, attn_implementation = attn
        )
    except ValueError:
        model = transformers.AutoModelForCausalLM.from_config(
            config, torch_dtype = torch.float32, attn_implementation = "eager"
        )
    return model.eval()


def _padding_free_trainer():
    return SimpleNamespace(
        data_collator = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True),
        args = SimpleNamespace(remove_unused_columns = True),
    )


def _per_document_errors(model):
    trainer = _padding_free_trainer()
    packing_module.enable_padding_free_metadata(model, trainer)
    batch = trainer.data_collator([{"input_ids": d} for d in DOCS])
    assert "attention_mask" not in batch
    inputs = {
        k: batch[k] for k in ("input_ids", "position_ids", "packed_seq_lengths") if k in batch
    }
    errors, offset = [], 0
    with torch.no_grad():
        packed = model(**inputs, use_cache = False).logits[0]
        for doc in DOCS:
            alone = model(input_ids = torch.tensor([doc]), use_cache = False).logits[0]
            errors.append((packed[offset : offset + len(doc)] - alone).abs().max().item())
            offset += len(doc)
    return errors


def _blocked(model):
    return packing_module.packing_boundary_blocker(model, (model.config.model_type,)) is not None


@pytest.mark.parametrize("model_type", ["llama", "afmoe", "opt", "xglm", "biogpt"])
def test_padding_free_rows_keep_documents_apart(model_type):
    model = _tiny(model_type)
    if _blocked(model):
        pytest.skip(f"{model_type} is refused packing on transformers {transformers.__version__}")
    errors = _per_document_errors(model)
    assert max(errors) < 1e-4, errors


def test_mask_hook_only_on_blind_forwards():
    llama = _tiny("llama")
    assert packing_module.install_packed_mask_position_ids(llama) == 0
    assert not any(getattr(m, "_unsloth_mask_position_ids_hooked", False) for m in llama.modules())
    afmoe = _tiny("afmoe")
    if _blocked(afmoe):
        pytest.skip("afmoe is refused packing here")
    # Later transformers (5.27) pass position_ids to AFMoE's mask builders; older ones need the hook.
    blind = any(packing_module._blind_mask_builder_calls(type(m)) for m in afmoe.modules())
    expected = 1 if blind else 0
    assert packing_module.install_packed_mask_position_ids(afmoe) == expected
    assert packing_module.install_packed_mask_position_ids(afmoe) == expected


def test_hook_leaves_unpacked_and_cached_forwards_unchanged():
    model = _tiny("afmoe")
    if _blocked(model):
        pytest.skip("afmoe is refused packing here")
    ids = torch.tensor([DOCS[1]])
    with torch.no_grad():
        before_plain = model(input_ids = ids, use_cache = False).logits
        before_gen = model.generate(ids, max_new_tokens = 4, do_sample = False)
        packing_module.install_packed_mask_position_ids(model)
        after_plain = model(input_ids = ids, use_cache = False).logits
        after_gen = model.generate(ids, max_new_tokens = 4, do_sample = False)
    assert torch.equal(before_plain, after_plain)
    assert torch.equal(before_gen, after_gen)
    assert packing_module._mask_position_stack() == []


def test_detects_builder_calls_without_position_ids():
    import ast

    blind = packing_module._calls_without_position_ids
    src = """
def forward(self, x, position_ids):
    a = create_causal_mask(config=c, inputs_embeds=x, attention_mask=None, past_key_values=None)
    kw = {"config": c, "inputs_embeds": x, "position_ids": position_ids}
    b = create_sliding_window_causal_mask(**kw)
"""
    assert blind(ast.parse(src)) == {"create_causal_mask"}
    src = """
def forward(self, x, position_ids):
    kw = {"config": c, "inputs_embeds": x}
    a = create_causal_mask(**kw)
    b = create_sliding_window_causal_mask(**kw, position_ids=position_ids)
"""
    assert blind(ast.parse(src)) == {"create_causal_mask"}
    src = """
def forward(self, x, position_ids):
    kw = {"config": c}
    kw["position_ids"] = position_ids
    a = create_causal_mask(**kw)
"""
    assert blind(ast.parse(src)) == set()


try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None


class _BlindDecoder(torch.nn.Module):
    # Calls the real mask builder without position_ids, as Bloom / MPT do on 5.27.
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(
        self,
        inputs_embeds,
        attention_mask = None,
        position_ids = None,
    ):
        return create_causal_mask(self.config, inputs_embeds, attention_mask, None)


def test_mask_hook_installs_on_a_blind_forward(monkeypatch):
    # Real 5.27 decoders pass position_ids to their mask builders, so this keeps the install path covered.
    import inspect

    if (
        create_causal_mask is None
        or "cache_position" in inspect.signature(create_causal_mask).parameters
    ):
        pytest.skip("transformers 4.x mask builder signature")
    # The hook wraps this module's global mask builder: restore it afterwards.
    monkeypatch.setitem(globals(), "create_causal_mask", create_causal_mask)
    config = transformers.LlamaConfig(hidden_size = 8, num_attention_heads = 2)
    config._attn_implementation = "eager"
    model = torch.nn.Sequential(_BlindDecoder(config))
    x = torch.zeros(1, 5, 8)
    position_ids = torch.tensor([[0, 1, 2, 0, 1]])

    def sees(mask, query, key):
        cell = mask[0, 0, query, key]
        return bool(cell) if cell.dtype == torch.bool else bool(cell == 0)

    assert sees(model[0](x, position_ids = position_ids), 3, 0)
    assert packing_module.install_packed_mask_position_ids(model) == 1
    assert packing_module.install_packed_mask_position_ids(model) == 1
    mask = model[0](x, position_ids = position_ids)
    assert not sees(mask, 3, 0) and not sees(mask, 4, 2)
    assert sees(mask, 4, 3) and sees(mask, 2, 0)
    assert packing_module._mask_position_stack() == []


class _LegacyDecoder(torch.nn.Module):
    def forward(
        self,
        input_ids,
        attention_mask = None,
        position_ids = None,
    ):
        return _prepare_4d_causal_attention_mask(attention_mask, input_ids.shape, None, 0)  # noqa: F821


class _LegacyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation = "sdpa", model_type = "legacy")
        self.decoder = _LegacyDecoder()


def test_legacy_mask_builders_refuse_padding_free(monkeypatch):
    model = _LegacyModel()
    assert packing_module.packing_boundary_blocker(model) == "_LegacyDecoder"
    model.config._attn_implementation = "flash_attention_2"
    assert packing_module.packing_boundary_blocker(model) is None
    model.config._attn_implementation = "sdpa"
    # Unsloth's own fast forwards build per-document masks.
    fast = type("_FastDecoder", (torch.nn.Module,), {"forward": _LegacyDecoder.forward})
    monkeypatch.setattr(_LegacyDecoder.forward, "__module__", "unsloth.models.fake")
    model.decoder = fast()
    assert packing_module.packing_boundary_blocker(model) is None
    assert packing_module.packing_boundary_blocker(_tiny("llama"), ("llama",)) is None


def test_position_ids_stack_is_per_thread():
    import threading

    seen = {}
    ready = threading.Barrier(2)

    def run(tag):
        packing_module._push_mask_position_ids(None, (), {"position_ids": tag})
        ready.wait()
        seen[tag] = packing_module._mask_position_stack()[-1][0]
        packing_module._pop_mask_position_ids(None, (), {}, None)

    threads = [threading.Thread(target = run, args = (tag,)) for tag in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"a": "a", "b": "b"}
    assert packing_module._mask_position_stack() == []
