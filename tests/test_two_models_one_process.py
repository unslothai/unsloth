# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loading a second model (a DPO / GRPO reference, a teacher) must not change how the first one gets its LoRA."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class _Taken(Exception):
    pass


def _tiny():
    config = transformers.LlamaConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        vocab_size = 32,
    )
    return transformers.LlamaForCausalLM(config)


def _path_taken(monkeypatch, method, model, last_load):
    from unsloth.models import llama as unsloth_llama

    def taken(*args, **kwargs):
        raise _Taken

    monkeypatch.setattr(unsloth_llama.FastBaseModel, method, staticmethod(taken), raising = False)
    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", last_load)
    # The Llama path refuses both calls below, so nothing is built.
    refused = dict(r = "not a rank", random_state = None, use_gradient_checkpointing = False)
    arguments = refused if method == "get_peft_model" else {}
    try:
        getattr(unsloth_llama.FastLlamaModel, method)(model, **arguments)
    except _Taken:
        return "FastModel"
    except TypeError:
        return "FastLanguageModel"


@pytest.mark.parametrize("method", ["get_peft_model", "patch_peft_model"])
@pytest.mark.parametrize("last_load", ["0", "1"])
def test_the_model_decides_not_the_last_load(monkeypatch, method, last_load):
    from unsloth.models._utils import _mark_new_model_path

    # 8-bit, full finetuning, QAT and unsupported architectures load through FastModel even from FastLanguageModel.
    model = _mark_new_model_path(_tiny(), True)
    assert _path_taken(monkeypatch, method, model, last_load) == "FastModel"
    model = _mark_new_model_path(_tiny(), False)
    assert _path_taken(monkeypatch, method, model, last_load) == "FastLanguageModel"


@pytest.mark.parametrize("method", ["get_peft_model", "patch_peft_model"])
@pytest.mark.parametrize(
    "last_load, expected",
    [("0", "FastLanguageModel"), ("1", "FastModel")],
)
def test_a_model_unsloth_never_stamped_follows_the_last_load(
    monkeypatch, method, last_load, expected
):
    assert _path_taken(monkeypatch, method, _tiny(), last_load) == expected


def test_a_fast_model_keeps_its_forwards_when_fastmodel_compiles_its_family(monkeypatch):
    import gc
    import sys
    import types

    from unsloth.models import llama as unsloth_llama

    modeling = types.ModuleType("transformers.models.faketwo.modeling_faketwo")
    patcher_module = types.ModuleType("unsloth.models.faketwo")

    def stock_forward(self):
        return "stock"

    layer = type(
        "FakeLayer",
        (torch.nn.Module,),
        {"__module__": modeling.__name__, "forward": stock_forward},
    )
    patcher = type("FastFakeModel", (), {"__module__": patcher_module.__name__})
    modeling.FakeLayer = patcher_module.FakeLayer = layer
    patcher_module.FastFakeModel = patcher
    monkeypatch.setitem(sys.modules, modeling.__name__, modeling)
    monkeypatch.setitem(sys.modules, patcher_module.__name__, patcher_module)

    snapshot = unsloth_llama._snapshot_transformers_modules(patcher)
    layer.forward = lambda self: "fast"
    unsloth_llama._record_pre_patch_changes(snapshot)
    unsloth_llama._gate_pre_patch_to_unsloth_models(snapshot)
    first = torch.nn.Sequential(layer())
    unsloth_llama.mark_unsloth_fast_path(first)
    assert first[0].forward() == "fast"

    for _ in range(2):  # a second and a third model of the family through FastModel
        removed = unsloth_llama.restore_transformers_family(["faketwo"])
        # The compiler copies the forward the class holds now, so it must be transformers' own.
        assert vars(layer)["forward"] is stock_forward
        unsloth_llama.keep_fast_path_models_running(removed)
        assert first[0].forward() == "fast" and layer().forward() == "stock"

    # Nothing is put back for a model that is gone.
    del first
    gc.collect()
    unsloth_llama.keep_fast_path_models_running(
        unsloth_llama.restore_transformers_family(["faketwo"])
    )
    assert vars(layer)["forward"] is stock_forward
