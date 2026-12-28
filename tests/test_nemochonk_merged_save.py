# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A NemoChonk model loaded from the released files is merged into the converted copy: every LoRA must arrive."""

import json
import os
import sys

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unsloth  # noqa: E402,F401
import _nemochonk_reference as reference  # noqa: E402

from unsloth import save  # noqa: E402
from unsloth.models.nemochonk import register_nemochonk  # noqa: E402
from unsloth_zoo import saving_utils  # noqa: E402

if not hasattr(saving_utils, "_merges_into_stacked_mxfp4"):
    pytest.skip(
        reason = "this unsloth_zoo cannot merge into MXFP4 expert stacks", allow_module_level = True
    )

EXPERTS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


@pytest.fixture
def released(tmp_path, monkeypatch):
    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cpu")
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_CACHE", str(tmp_path / "cache"))
    register_nemochonk()
    params = reference.params()
    params["vocab_size"] = 256
    folder = str(tmp_path / "released")
    reference.make(folder, params)
    return folder


def _load(path):
    from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM

    model, info = NemoChonkForCausalLM.from_pretrained(
        path, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    return model


def _with_lora(model, parameters):
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe

    patch_param_wrapper_for_moe()
    names = ["q_proj", "o_proj", "up_proj", "down_proj"]
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = names, target_parameters = parameters)
    model = get_peft_model(model, config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator = generator).to(p.dtype) * 0.25)
    return model


@pytest.mark.parametrize("parameters", [EXPERTS, None], ids = ["experts", "usual"])
def test_a_merged_save_equals_pefts_own_merge(released, tmp_path, parameters):
    model = _with_lora(_load(released), parameters)
    assert model.config._name_or_path == released
    merged = tmp_path / "merged"
    save.unsloth_generic_save(model, None, str(merged), save_method = "merged_16bit")
    config = json.loads((merged / "config.json").read_text())
    # The experts stay packed unless they were trained, and nothing names the untrained release.
    assert config.get("unsloth_experts_format") == (None if parameters else "mxfp4")
    assert released not in json.dumps(config)
    again = _load(str(merged))
    assert again.name_or_path == str(merged)
    got, want = again.state_dict(), model.merge_and_unload().state_dict()
    assert set(got) == set(want)
    for name, value in want.items():
        assert got[name].dtype == value.dtype, name
        torch.testing.assert_close(got[name].float(), value.float(), rtol = 0, atol = 1e-2, msg = name)
    # A merged model can be trained and merged again.
    second = tmp_path / "second"
    save.unsloth_generic_save(
        _with_lora(again, parameters), None, str(second), save_method = "merged_16bit"
    )
    _load(str(second))


def test_the_converted_copy_is_made_again_when_it_is_gone(released, tmp_path):
    import shutil

    model = _with_lora(_load(released), None)
    shutil.rmtree(tmp_path / "cache")
    save.unsloth_generic_save(model, None, str(tmp_path / "merged"), save_method = "merged_16bit")
    _load(str(tmp_path / "merged"))


@pytest.mark.parametrize("method", ["merged_4bit_forced", "fp8", "mxfp4", "torchao_fp8", "gguf"])
def test_other_merged_saves_are_refused_before_anything_is_written(released, tmp_path, method):
    model, target = _with_lora(_load(released), None), tmp_path / "merged"
    with pytest.raises(NotImplementedError, match = "NemoChonk"):
        if method == "gguf":
            save.unsloth_save_pretrained_gguf(model, str(target), tokenizer = None)
        else:
            save.unsloth_generic_save_pretrained_merged(
                model, str(target), None, save_method = method
            )
    assert not target.exists()


def test_an_older_unsloth_zoo_is_named(released, tmp_path, monkeypatch):
    model = _with_lora(_load(released), None)
    monkeypatch.delattr(saving_utils, "_merges_into_stacked_mxfp4")
    with pytest.raises(NotImplementedError, match = "newer unsloth_zoo"):
        save.unsloth_generic_save(model, None, str(tmp_path / "merged"), save_method = "merged_16bit")
    assert not (tmp_path / "merged").exists()
