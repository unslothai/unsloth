# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Linear attention carries its state from one packed document into the next. A model called with packed_seq_lengths and
no trainer must install the hooks that stop it, or refuse."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

try:
    import unsloth.utils.packing as packing
except ImportError:
    pytest.skip(
        reason = "unsloth.utils.packing cannot import on this host (no supported accelerator)",
        allow_module_level = True,
    )

if not hasattr(transformers, "Qwen3NextConfig"):
    pytest.skip(reason = "transformers has no Qwen3-Next", allow_module_level = True)

LENGTHS = (21, 33, 9)


@pytest.fixture
def model():
    config = transformers.Qwen3NextConfig(
        vocab_size = 512,
        hidden_size = 64,
        intermediate_size = 96,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        layer_types = ["linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    return transformers.Qwen3NextForCausalLM._from_config(config).float().eval()


def _docs():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(5, 500, (n,), generator = generator) for n in LENGTHS]


def _packed(lengths = LENGTHS):
    return dict(
        input_ids = torch.cat(_docs())[None],
        position_ids = torch.cat([torch.arange(n) for n in LENGTHS])[None],
        packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32),
    )


@torch.no_grad()
def test_a_direct_packed_call_is_refused_where_the_documents_would_mix(model):
    packed = model(**_packed(), use_cache = False).logits[0].split(LENGTHS)
    alone = [model(input_ids = doc[None], use_cache = False).logits[0] for doc in _docs()]
    errors = [float((a - b).abs().max()) for a, b in zip(packed, alone)]
    assert errors[0] < 1e-5 and min(errors[1:]) > 1e-3, "the leak this guards against"

    assert packing.install_packed_forward_boundaries(model)
    with pytest.raises(RuntimeError, match = "cannot keep the packed documents apart"):
        model(**_packed(), use_cache = False)


@torch.no_grad()
def test_the_hooks_are_installed_around_the_backbone(model, monkeypatch):
    installed, seen = [], []
    monkeypatch.setattr(
        packing, "patch_hybrid_linear_attention_varlen", lambda m: installed.append(m) or True
    )
    model.model.register_forward_pre_hook(
        lambda m, a, k: seen.append(k.get("use_cache")), with_kwargs = True
    )
    assert packing.install_packed_forward_boundaries(model)
    model(**_packed(), use_cache = True)
    assert installed == [model.model] and seen == [False]


@torch.no_grad()
def test_other_calls_stay_as_they_were(model, monkeypatch):
    monkeypatch.setattr(
        packing, "patch_hybrid_linear_attention_varlen", lambda m: pytest.fail("not needed here")
    )
    assert packing.install_packed_forward_boundaries(model)
    assert packing.install_packed_forward_boundaries(model)
    assert len(model._forward_pre_hooks) == 1
    ids = _docs()[0][None]
    assert model(input_ids = ids).past_key_values is not None
    model(**_packed((sum(LENGTHS),)), use_cache = False)  # one document
    monkeypatch.setitem(packing.__dict__, "_PACKED", ["the installed hooks serve this call"])
    model(**_packed(), use_cache = False)
    monkeypatch.setitem(packing.__dict__, "_PACKED", [None])
    model._unsloth_varlen_forward_wrapped = (
        True  # a trainer's hooks around this model's own forward
    )
    model(**_packed(), use_cache = False)


@torch.no_grad()
def test_a_lora_wrapper_is_covered(model, monkeypatch):
    peft = pytest.importorskip("peft")
    installed = []
    monkeypatch.setattr(
        packing, "patch_hybrid_linear_attention_varlen", lambda m: installed.append(m) or True
    )
    assert packing.install_packed_forward_boundaries(model)
    lora = peft.get_peft_model(model, peft.LoraConfig(target_modules = ["q_proj"], r = 2))
    assert packing.install_packed_forward_boundaries(lora)
    # PEFT before 0.22 calls the base model's forward, past the hooks on that model.
    model._forward_pre_hooks.clear()
    lora(**_packed(), use_cache = False)
    assert installed == [model.model]


def test_a_model_without_stateful_layers_gets_no_hook():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    assert not packing.install_packed_forward_boundaries(model)
    assert not model._forward_pre_hooks
