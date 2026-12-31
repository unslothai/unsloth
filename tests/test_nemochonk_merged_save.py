# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unsloth  # noqa: E402,F401
import _nemochonk_reference as reference  # noqa: E402

from unsloth import save  # noqa: E402
from unsloth.models.nemochonk import register_nemochonk  # noqa: E402
from unsloth.models.qat_expert_stacks import _MERGE_BASE_HOOK  # noqa: E402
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
    assert not any(_MERGE_BASE_HOOK in vars(module) for module in model.modules())
    merged = tmp_path / "merged"
    save.unsloth_generic_save(model, None, str(merged), save_method = "merged_16bit")
    config = json.loads((merged / "config.json").read_text())
    assert config.get("unsloth_experts_format") == (None if parameters else "mxfp4")
    assert released not in json.dumps(config)
    again = _load(str(merged))
    assert again.name_or_path == str(merged)
    got, want = again.state_dict(), model.merge_and_unload().state_dict()
    assert set(got) == set(want)
    for name, value in want.items():
        assert got[name].dtype == value.dtype, name
        torch.testing.assert_close(got[name].float(), value.float(), rtol = 0, atol = 1e-2, msg = name)
    second = tmp_path / "second"
    save.unsloth_generic_save(
        _with_lora(again, parameters), None, str(second), save_method = "merged_16bit"
    )
    _load(str(second))


@pytest.mark.parametrize("with_config", [True, False])
def test_a_copy_in_a_subfolder_loads_its_merged_experts(released, tmp_path, with_config):
    """save_pretrained keeps the packed format in the config: only the tensor names say which stacks are plain."""
    from transformers import AutoConfig
    from unsloth.models.nemochonk.convert import refuse_full_finetuning
    from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM

    merged = _with_lora(_load(released), EXPERTS).merge_and_unload()
    merged.save_pretrained(tmp_path / "repo" / "sub")
    config = AutoConfig.from_pretrained(tmp_path / "repo", subfolder = "sub")
    assert config.unsloth_experts_format == "mxfp4"
    refuse_full_finetuning(str(tmp_path / "repo"), config, subfolder = "sub")
    again, info = NemoChonkForCausalLM.from_pretrained(
        str(tmp_path / "repo"),
        subfolder = "sub",
        dtype = torch.bfloat16,
        output_loading_info = True,
        **({"config": config} if with_config else {}),
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    got, want = again.state_dict(), merged.state_dict()
    assert got.keys() == want.keys()
    assert all(torch.equal(got[name], want[name]) for name in want)


def test_full_finetuning_on_cpu_looks_for_the_base_of_a_local_adapter_at_its_root(
    released, tmp_path
):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _with_lora(_load(released), EXPERTS).merge_and_unload().save_pretrained(base)
    (adapter / "sub").mkdir(parents = True)
    saved = {"base_model_name_or_path": str(base), "peft_type": "LORA"}
    (adapter / "sub" / "adapter_config.json").write_text(json.dumps(saved))
    code = """
import sys
from unsloth import _cpu_init
config, name, where = _cpu_init._cpu_model_config(sys.argv[1], None, {"subfolder": "sub"})
assert name == sys.argv[2] and config["unsloth_experts_format"] == "mxfp4"
_cpu_init._refuse_cpu_nemochonk_full_finetuning(config, name, where)
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__)))
    path = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = path)
    command = [sys.executable, "-c", code, str(adapter), str(base)]
    run = subprocess.run(command, env = env, capture_output = True, text = True)
    assert run.returncode == 0, run.stderr[-2000:]


def test_the_converted_copy_is_made_again_when_it_is_gone(released, tmp_path):
    model = _with_lora(_load(released), None)
    shutil.rmtree(tmp_path / "cache")
    save.unsloth_generic_save(model, None, str(tmp_path / "merged"), save_method = "merged_16bit")
    _load(str(tmp_path / "merged"))


def test_a_release_that_changed_since_the_load_is_not_merged_into(released, tmp_path):
    model = _with_lora(_load(released), None)
    shutil.rmtree(tmp_path / "cache")
    params = reference.params()
    params["vocab_size"] = 256
    reference.make(released, params, seed = 1)
    with pytest.raises(RuntimeError, match = "was changed or cannot be read"):
        save.unsloth_generic_save(model, None, str(tmp_path / "merged"), save_method = "merged_16bit")
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("online", [True, False])
def test_the_loaded_commit_is_converted_again_not_main(tmp_path, monkeypatch, online):
    import huggingface_hub
    from safetensors import safe_open

    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cpu")
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_CACHE", str(tmp_path / "cache"))
    register_nemochonk()
    params = reference.params()
    params["vocab_size"] = 256
    commits = {None: "a" * 40, "v2": "b" * 40, "b" * 40: "b" * 40}
    for seed, commit in enumerate(["a" * 40, "b" * 40]):
        reference.make(str(tmp_path / "snapshots" / commit), params, seed = seed)
    asked, up = [], [True]

    def snapshot_download(
        name,
        revision = None,
        token = None,
        **kwargs,
    ):
        asked.append((revision, token))
        if not up[0]:
            raise OSError("offline")
        return str(tmp_path / "snapshots" / commits[revision])

    def hf_hub_download(name, filename, **kwargs):
        path = os.path.join(snapshot_download(name, **kwargs), filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM

    model = NemoChonkForCausalLM.from_pretrained("a/NemoChonk", revision = "v2", dtype = torch.bfloat16)
    model = _with_lora(model, None)
    frozen = "model.layers.0.self_attn.k_proj.weight"
    want = model.get_base_model().state_dict()[frozen].clone()
    shutil.rmtree(tmp_path / "cache")
    asked.clear()
    up[0] = online
    merged = str(tmp_path / "merged")
    arguments = dict(save_method = "merged_16bit", token = "t")
    if not online:
        with pytest.raises(RuntimeError, match = "was changed or cannot be read"):
            save.unsloth_generic_save(model, None, merged, **arguments)
        assert not os.path.exists(merged)
        return
    save.unsloth_generic_save(model, None, merged, **arguments)
    assert set(asked) == {("b" * 40, "t")}
    with safe_open(os.path.join(merged, "model-00001-of-00001.safetensors"), "pt") as f:
        assert torch.equal(f.get_tensor(frozen), want)


@pytest.mark.parametrize("method", ["merged_4bit_forced", "fp8", "mxfp4", "torchao_fp8", "gguf"])
def test_other_merged_saves_are_refused_before_anything_is_written(released, tmp_path, method):
    model, target = _with_lora(_load(released), None), tmp_path / "merged"
    with pytest.raises(NotImplementedError, match = 'NemoChonk.*Use `save_method = "merged_16bit"`'):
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
