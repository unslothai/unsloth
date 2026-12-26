# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 16-bit model that does not fit keeps layers on the CPU: loading an adapter must not leave their LoRA as placeholders."""

import glob
import os

import pytest
import torch

accelerate = pytest.importorskip("accelerate")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)

from datasets import Dataset  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from unsloth.models._accelerate_onload import (  # noqa: E402
    call_tuned_model_with_its_hooks,
    install_accelerate_onload,
    keep_loaded_adapters_on_execution_device,
)

zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

CPU = torch.device("cpu")


def _offload(model):
    """What dispatch_model does on a GPU to layer 1 of a map that puts it on the CPU."""
    layer = next(m for n, m in model.named_modules() if n.endswith("layers.1"))
    for module in layer.modules():
        if module._parameters:
            accelerate.cpu_offload(module, execution_device = CPU)


@pytest.fixture(autouse = True)
def _patched(monkeypatch):
    for name in ("load_adapter", "add_adapter"):
        monkeypatch.setattr(peft.PeftModel, name, getattr(peft.PeftModel, name))
    monkeypatch.setattr(peft.peft_model, "dispatch_model", lambda model, **kwargs: _offload(model))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")
    keep_loaded_adapters_on_execution_device()
    call_tuned_model_with_its_hooks()


def _base(folder):
    model = transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32)
    # "cpu:0" stands for the GPU here: accelerate offloads "cpu" and "disk" entries only.
    model.hf_device_map = {
        name: "cpu" if name == "model.layers.1" else "cpu:0"
        for name in (
            "model.embed_tokens",
            "model.layers.0",
            "model.layers.1",
            "model.norm",
            "lm_head",
        )
    }
    return model


@pytest.fixture
def folder(tmp_path):
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 4,
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).save_pretrained(str(tmp_path / "base"))
    return str(tmp_path / "base")


def _config(**kwargs):
    return peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "down_proj"], **kwargs)


def _lora(model):
    return {n: p for n, p in model.named_parameters() if "lora_" in n}


def _check_offloaded(model):
    layer = model.base_model.model.model.layers[1]
    assert {p.device.type for n, p in layer.named_parameters() if "lora_" not in n} == {"meta"}
    lora = [p for n, p in layer.named_parameters() if "lora_" in n]
    assert len(lora) == 4 and all(p.device == CPU for p in lora)


def _check_saves(model, folder, out):
    lora = {n.replace(".default", ""): p.detach().clone() for n, p in _lora(model).items()}
    want = {}
    for file in glob.glob(os.path.join(folder, "*.safetensors")):
        want.update(load_file(file))
    for name, B in lora.items():
        if "lora_B" in name:
            weight = name.replace("base_model.model.", "").replace(".lora_B", "")
            want[weight] = want[weight] + 2 * B @ lora[name.replace("lora_B", "lora_A")]
    save.patch_saving_functions(model)
    model.save_pretrained(out + "/adapter")
    written = load_file(out + "/adapter/adapter_model.safetensors")
    assert set(written) == set(lora)
    assert all(torch.equal(written[name], value) for name, value in lora.items())
    save.unsloth_generic_save(model, None, out + "/merged", save_method = "merged_16bit")
    merged = {}
    for file in glob.glob(out + "/merged/*.safetensors"):
        merged.update(load_file(file))
    assert set(merged) == set(want)
    for name, value in want.items():
        assert (merged[name].float() - value).norm() / value.norm() < 0.01, name


def test_a_loaded_adapter_trains_and_saves_every_layer(folder, tmp_path):
    first = peft.get_peft_model(_base(folder), _config())
    first.save_pretrained(str(tmp_path / "first"))
    model = peft.PeftModel.from_pretrained(
        _base(folder), str(tmp_path / "first"), is_trainable = True, torch_device = "cpu"
    )
    _check_offloaded(model)
    lora = _lora(model)
    assert all(p.requires_grad for p in lora.values())
    before = {n: p.detach().clone() for n, p in lora.items()}
    optimizer = torch.optim.SGD(lora.values(), lr = 1.0)
    ids = torch.arange(12)[None]
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()
    assert all(not torch.equal(p, before[n]) for n, p in _lora(model).items() if "lora_B" in n)
    _check_offloaded(model)
    _check_saves(model, folder, str(tmp_path / "out"))


def _new_lora(folder):
    """As Unsloth's get_peft_model leaves it: base weights offloaded, LoRA on the device."""
    model = peft.get_peft_model(_base(folder), _config())
    base = model.base_model.model.model.layers[1]
    for name, module in base.named_modules():
        if "lora_" not in name and module._parameters:
            accelerate.cpu_offload(module, execution_device = CPU)
    _check_offloaded(model)
    return model


def _trainer(folder, out, **options):
    model = _new_lora(folder)
    rows = Dataset.from_list(
        [{"input_ids": list(range(i, i + 12)), "labels": list(range(i, i + 12))} for i in range(8)]
    )
    args = transformers.TrainingArguments(
        out, per_device_train_batch_size = 2, max_steps = 4, learning_rate = 0.1, save_steps = 2,
        report_to = "none", use_cpu = True, save_strategy = "steps", **options,
    )  # fmt: skip
    return transformers.Trainer(model, args, train_dataset = rows, eval_dataset = rows)


def test_training_goes_on_after_a_resume(folder, tmp_path):
    out = str(tmp_path / "run")
    _trainer(folder, out).train()
    trainer = _trainer(folder, out)
    trainer.train(resume_from_checkpoint = out + "/checkpoint-2")
    _check_offloaded(trainer.model)
    at_2 = load_file(out + "/checkpoint-2/adapter_model.safetensors")
    for name, param in _lora(trainer.model).items():
        assert not torch.equal(param, at_2[name.replace(".default", "")]), name
    _check_saves(trainer.model, folder, str(tmp_path / "out"))


def test_the_best_model_can_be_saved_at_the_end(folder, tmp_path):
    out = str(tmp_path / "run")
    trainer = _trainer(
        folder, out, eval_strategy = "steps", eval_steps = 2, load_best_model_at_end = True
    )
    trainer.train()
    _check_offloaded(trainer.model)
    best = load_file(trainer.state.best_model_checkpoint + "/adapter_model.safetensors")
    assert all(
        torch.equal(p, best[n.replace(".default", "")]) for n, p in _lora(trainer.model).items()
    )
    _check_saves(trainer.model, folder, str(tmp_path / "out"))


def test_a_model_without_offloaded_layers_is_loaded_by_peft_alone(folder, tmp_path):
    base = _base(folder)
    del base.hf_device_map
    peft.get_peft_model(base, _config()).save_pretrained(str(tmp_path / "first"))
    base = _base(folder)
    base.hf_device_map = {"": 0}
    model = peft.PeftModel.from_pretrained(base, str(tmp_path / "first"), torch_device = "cpu")
    assert not any(hasattr(m, "_hf_hook") for m in model.modules())


def test_a_second_adapter_has_its_weights(folder, tmp_path):
    """DPO copies a loaded adapter into a new one, "ref"."""
    model = _new_lora(folder)
    peft.get_peft_model(_base(folder), _config()).save_pretrained(str(tmp_path / "first"))
    model.add_adapter("ref", _config())
    model.load_adapter(str(tmp_path / "first"), "loaded", torch_device = "cpu")
    saved = load_file(str(tmp_path / "first" / "adapter_model.safetensors"))
    for name, param in model.base_model.model.model.layers[1].named_parameters():
        assert param.device.type == ("cpu" if "lora_" in name else "meta"), name
    for name, param in _lora(model).items():
        if ".loaded." in name:
            assert torch.equal(param, saved[name.replace(".loaded", "")]), name


def test_layers_on_disk_name_the_reason(folder, tmp_path, monkeypatch):
    peft.get_peft_model(_base(folder), _config()).save_pretrained(str(tmp_path / "first"))
    base = _base(folder)
    base.hf_device_map["model.layers.1"] = "disk"

    def missing(model, **kwargs):
        raise KeyError("base_model.model.model.embed_tokens")

    monkeypatch.setattr(peft.peft_model, "dispatch_model", missing)
    with pytest.raises(RuntimeError, match = "layers on disk"):
        peft.PeftModel.from_pretrained(base, str(tmp_path / "first"), torch_device = "cpu")


def _devices_while_running(model, owner, *modules):
    """Fused kernels read weights without calling the module: note where they are during owner's forward."""
    seen, forward = [], owner.forward

    def spy(*args, **kwargs):
        seen.extend(module.weight.device.type for module in modules)
        return forward(*args, **kwargs)

    owner.forward = spy
    model(input_ids = torch.arange(8)[None])
    assert {module.weight.device.type for module in modules} == {"meta"}, "parked again"
    return seen


def test_a_lora_runs_with_the_final_norm_and_head_on_the_device(folder):
    """The default load of a model that does not fit puts the last modules on the CPU."""
    base = _base(folder)
    norm, head = base.model.norm, base.lm_head
    for module in (norm, head):
        accelerate.cpu_offload(module, execution_device = CPU)
    assert install_accelerate_onload(base)
    model = peft.get_peft_model(base, _config(task_type = "CAUSAL_LM"))
    assert _devices_while_running(model, base.model, norm, head) == ["cpu", "cpu"]


def test_layers_that_a_load_puts_on_the_cpu_are_onloaded(folder, tmp_path):
    peft.get_peft_model(_base(folder), _config()).save_pretrained(str(tmp_path / "first"))
    base = _base(folder)
    accelerate.cpu_offload(base.model.layers[0].mlp.up_proj, execution_device = CPU)
    assert install_accelerate_onload(base)
    model = peft.PeftModel.from_pretrained(base, str(tmp_path / "first"), torch_device = "cpu")
    layer = model.base_model.model.model.layers[1]
    seen = _devices_while_running(model, layer, layer.input_layernorm, layer.mlp.up_proj)
    assert seen == ["cpu", "cpu"]
