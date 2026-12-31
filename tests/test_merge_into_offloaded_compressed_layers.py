# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Merging a LoRA into layers that compressed-tensors (0.19 or newer) keeps in RAM or on disk."""

import pytest
import torch

peft = pytest.importorskip("peft")
offload = pytest.importorskip("compressed_tensors.offload", reason = "needs compressed-tensors 0.19")
from compressed_tensors.offload.cache import CPUCache, OffloadCache  # noqa: E402

import unsloth  # noqa: E402, F401
from unsloth.models.lora_merge import patch_peft_lora_merge  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.table = torch.nn.Embedding(16, 32, dtype = dtype)
        self.first = torch.nn.Linear(32, 32, dtype = dtype)
        self.conv = torch.nn.Conv1d(32, 32, 1, dtype = dtype)

    def forward(self, ids):
        x = self.first(self.table(ids))
        return self.conv(x.transpose(1, 2)).float()


IDS = torch.arange(12).view(2, 6)


@pytest.fixture(autouse = True)
def _copies(monkeypatch):
    """A card gets a copy of each tensor in RAM; on the CPU it would be the tensor itself."""
    assert patch_peft_lora_merge()
    real = CPUCache.onload

    def onload(self, tensor):
        out = real(self, tensor)
        return out if out is None else torch.nn.Parameter(out.detach().clone(), False)

    monkeypatch.setattr(CPUCache, "onload", onload)


def _model(
    place,
    folder,
    dtype = torch.bfloat16,
):
    torch.manual_seed(0)
    net = Net(dtype)
    if place != "memory":
        kwargs = {"offload_dir": str(folder)} if place == "disk" else {}
        for module in (net.table, net.first, net.conv):
            offload.offload_module(module, "cpu", place, **kwargs)
            assert isinstance(module._parameters, OffloadCache)
    config = peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = ["table", "first", "conv"])
    model = peft.get_peft_model(net, config).eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = generator) * 0.2)
    return model


def _run(place, folder, change, **kwargs):
    model = _model(place, folder, **kwargs)
    with torch.no_grad():
        return change(model)(IDS)


CHANGES = {
    "merge_and_unload": lambda m: m.merge_and_unload(),
    "safe": lambda m: m.merge_and_unload(safe_merge = True),
    "merge_adapter": lambda m: m.merge_adapter() or m,
    "unmerge_adapter": lambda m: m.merge_adapter() or m.unmerge_adapter() or m,
}


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("place", ["cpu", "disk"])
def test_the_lora_reaches_the_stored_weights(tmp_path, place, change):
    without = _run("memory", tmp_path, lambda m: m.unload())
    want = _run("memory", tmp_path, CHANGES[change])
    assert (want - without).norm() > 0.1 * want.norm() or change == "unmerge_adapter"
    assert torch.equal(_run(place, tmp_path, CHANGES[change]), want)


def test_the_layers_stay_where_they_were(tmp_path):
    for place in ("cpu", "disk"):
        net = _model(place, tmp_path).merge_and_unload()
        for module in (net.table, net.first, net.conv):
            assert isinstance(module._parameters, OffloadCache)
            stored = module._parameters.offloaded_values["weight"]
            assert stored.dtype == torch.bfloat16
            assert stored.device.type == ("meta" if place == "disk" else "cpu")


def test_the_checkpoint_is_not_written_to(tmp_path):
    """compressed-tensors links a layer on disk to the checkpoint's own file."""
    from compressed_tensors.offload.cache import DiskCache
    from safetensors.torch import load_file, save_file

    link = getattr(DiskCache, "create_checkpoint_symlink", None)
    if link is None:
        pytest.skip("this compressed-tensors makes no links")
    weight = torch.randn(32, 32, dtype = torch.bfloat16)
    source, folder = tmp_path / "model.safetensors", tmp_path / "offload"
    folder.mkdir()
    save_file({"first.weight": weight}, str(source))
    model = _model("disk", folder)
    layer = model.base_model.model.first.base_layer
    on_disk = torch.nn.Parameter(torch.empty(32, 32, dtype = torch.bfloat16, device = "meta"), False)
    info = {"safetensors_file": str(source), "weight_name": "first.weight", "dtype": "bfloat16"}
    try:
        link(on_disk, info, str(folder))
    except OSError:
        pytest.skip("this account cannot make links")
    layer._parameters.offloaded_values["weight"] = on_disk
    assert torch.equal(layer.weight.data, weight)
    model.merge_and_unload()
    assert not torch.equal(layer.weight.data, weight)
    assert torch.equal(load_file(str(source))["first.weight"], weight)


def test_a_failed_merge_keeps_the_layer_offloaded(tmp_path):
    model = _model("cpu", tmp_path)
    layer = model.base_model.model.first
    before = layer.base_layer.weight.data.clone()
    with torch.no_grad():
        layer.lora_B["default"].weight.fill_(float("nan"))
    with pytest.raises(ValueError):
        layer.merge(safe_merge = True)
    assert isinstance(layer.base_layer._parameters, OffloadCache)
    assert torch.equal(layer.base_layer.weight.data, before)


@pytest.mark.parametrize("place", ["cpu", "disk"])
def test_the_vllm_sync_leaves_the_stored_weights_alone(tmp_path, place):
    from unsloth.models.rl_replacements import _unsloth_vllm_peft_merge_out_of_place

    model = _model(place, tmp_path)
    layer = model.base_model.model.first
    before = layer.base_layer.weight.data.clone()
    merged = _unsloth_vllm_peft_merge_out_of_place(layer.base_layer, [layer])
    assert not any(torch.equal(tensor, before) for tensor in merged.values())
    assert isinstance(layer.base_layer._parameters, OffloadCache) and not layer.merged
    assert torch.equal(layer.base_layer.weight.data, before)


@pytest.mark.parametrize("place", ["memory", "cpu", "disk"])
def test_an_error_in_the_second_adapter_keeps_the_first(tmp_path, place):
    model = _model(place, tmp_path)
    model.add_adapter("broken", peft.LoraConfig(r = 4, target_modules = ["first"]))
    layer = model.base_model.model.first
    before = layer.get_base_layer().weight.data.clone()
    with torch.no_grad():
        layer.lora_B["broken"].weight.fill_(float("nan"))
    with pytest.raises(ValueError):
        layer.merge(safe_merge = True, adapter_names = ["default", "broken"])
    assert layer.merged_adapters == ["default"]
    assert not torch.equal(layer.get_base_layer().weight.data, before)
    layer.unmerge()
    assert torch.allclose(layer.get_base_layer().weight.data, before, atol = 0.02)


OTHER_TUNERS = {
    "vera": lambda: peft.VeraConfig(r = 4, target_modules = ["first"]),
    "loha": lambda: peft.LoHaConfig(r = 4, target_modules = ["first"]),
    "tokens": lambda: peft.TrainableTokensConfig(target_modules = ["table"], token_indices = [1, 2]),
    "lora and tokens": lambda: peft.LoraConfig(
        r = 4, target_modules = ["first"], trainable_token_indices = {"table": [1, 2]}
    ),
}


@pytest.mark.parametrize("tuner", OTHER_TUNERS)
def test_other_adapters_reach_the_stored_weights(tmp_path, tuner):
    out = {}
    for place in ("memory", "cpu", "disk"):
        model = peft.get_peft_model(_model(place, tmp_path).unload(), OTHER_TUNERS[tuner]())
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.copy_(torch.randn(param.shape, generator = generator))
            out[place] = model.merge_and_unload()(IDS)
    without = _run("memory", tmp_path, lambda m: m.unload())
    assert (out["memory"] - without).norm() > 0.1 * without.norm()
    assert torch.equal(out["cpu"], out["memory"]) and torch.equal(out["disk"], out["memory"])


@pytest.mark.parametrize("place", ["cpu", "disk"])
def test_a_merged_fp8_layer_keeps_no_scale(tmp_path, place):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    layers = {}
    for where in ("memory", place):
        net = torch.nn.Sequential(fp8.FP8Linear(32, 32, block_size = (32, 32)))
        net[0].weight.data = torch.eye(32).to(torch.float8_e4m3fn)
        net[0].weight_scale_inv.data = torch.ones(1, 1)
        if where != "memory":
            kwargs = {"offload_dir": str(tmp_path)} if where == "disk" else {}
            offload.offload_module(net[0], "cpu", where, **kwargs)
        model = peft.get_peft_model(net, peft.LoraConfig(r = 4, target_modules = ["0"]))
        with torch.no_grad():
            model.base_model.model[0].lora_B["default"].weight.fill_(0.1)
            model.base_model.model[0].lora_A["default"].weight.fill_(0.1)
        layers[where] = model.merge_and_unload()[0].state_dict()
    assert layers[place].keys() == layers["memory"].keys()
    assert all(torch.equal(layers[place][k], v) for k, v in layers["memory"].items())
