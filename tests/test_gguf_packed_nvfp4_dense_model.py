# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import copy

import pytest
import torch

pytest.importorskip("gguf")

from tests import test_gguf_packed_lora as base
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_NVFP4 = 40
_SCALE = 6e-4


def _blocks(rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, cols // 64, 36), dtype = torch.uint8, generator = g)
    blocks[:, :, :4] = 0x38 + (
        blocks[:, :, :4] & 0x0F
    )  # block scales 1 to 3.75, top bit clear as converters write it
    return blocks.reshape(rows, -1)


@pytest.fixture(scope = "module")
def files(tmp_path_factory):
    base._new_gguf_path()
    import gguf

    folder = tmp_path_factory.mktemp("nvfp4")
    decoded = {}
    add = gguf.GGUFWriter.add_tensor

    def add_nvfp4(
        self,
        name,
        tensor,
        raw_shape = None,
        raw_dtype = None,
        **kwargs,
    ):
        if not name.startswith("blk.") or raw_dtype is None:
            return add(self, name, tensor, raw_shape = raw_shape, raw_dtype = raw_dtype, **kwargs)
        rows = tensor.shape[0]
        cols = {"attn_output": base._HEADS * base._HEAD_DIM, "ffn_down": base._FFN}.get(
            name.split(".")[2], base._HIDDEN
        )
        seed = len(decoded) + 1
        blocks, scale = _blocks(rows, cols, seed), _SCALE * (1 + seed / 10)
        add(self, name, blocks.numpy(), raw_dtype = gguf.GGMLQuantizationType(_NVFP4))
        stem = name[: -len(".weight")]
        add(self, f"{stem}.scale", torch.tensor([scale]).numpy())
        if ".ffn_" in name:
            add(self, f"{stem}.input_scale", torch.tensor([0.05]).numpy())
        decoded[name] = ref._deq_nvfp4(blocks.reshape(-1, 36)).reshape(rows, cols) * scale

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gguf.GGUFWriter, "add_tensor", add_nvfp4)
        base._write_llama_gguf(folder / "tiny.gguf")
    return folder, decoded


def _load(folder, dtype = torch.float32):
    from transformers import AutoModelForCausalLM
    with gp.gguf_packed_load():
        return AutoModelForCausalLM.from_pretrained(
            folder,
            gguf_file = "tiny.gguf",
            dtype = dtype,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )


@pytest.fixture
def pair(files):
    packed = _load(files[0])
    dense = copy.deepcopy(packed)
    gp.densify_gguf_packed_model(dense, torch.float32)
    return packed, dense


def _linears(model):
    return {n: m for n, m in model.named_modules() if gp._is_native_nvfp4(m)}


def test_layers_stay_packed_and_decode_to_the_files_values(files, pair):
    packed, dense = pair
    linears = _linears(packed)
    assert len(linears) == 7 * base._LAYERS
    assert packed._unsloth_gguf_packed_census["native_nvfp4"] == len(linears)
    assert gp.is_gguf_packed_model(packed) and not _linears(dense)
    leaves = {
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
    }
    for name, want in files[1].items():
        _, layer, leaf, _ = name.split(".")
        if leaf not in leaves:
            continue  # Llama's q / k rows are reordered at load
        module = linears[f"model.layers.{layer}.{leaves[leaf]}"]
        assert sum(p.numel() * p.element_size() for p in module.parameters()) < want.numel() * 0.6
        torch.testing.assert_close(
            gp._dense_native_nvfp4(module, torch.float32), want, rtol = 1e-6, atol = 0.0
        )


def test_lora_step_matches_the_dense_model(pair):
    peft = pytest.importorskip("peft")
    ids = torch.randint(0, base._VOCAB, (2, 9))
    out = []
    for model in reversed(pair):
        torch.manual_seed(0)
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj", "down_proj"]),
        )
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        out.append((loss, {n: p.grad for n, p in model.named_parameters() if p.grad is not None}))
    (want, grads), (got, packed_grads) = out
    torch.testing.assert_close(got, want)
    assert grads and grads.keys() == packed_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(packed_grads[name], grad, rtol = 1e-3, atol = 1e-6)


@pytest.mark.parametrize("merged", (False, True), ids = ("packed", "after_merge_adapter"))
def test_dense_base_for_exports_holds_every_weight(pair, tmp_path, merged):
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file

    packed, dense = pair
    want = {k: v.clone() for k, v in dense.state_dict().items()}
    model = peft.get_peft_model(packed, peft.LoraConfig(r = 4, target_modules = ["down_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.01)
    if merged:
        model.merge_adapter()
    gp.write_gguf_dense_base(model, str(tmp_path / "out"), torch.float32)
    got = {}
    for file in (tmp_path / "out").glob("*.safetensors"):
        got.update(load_file(file))
    # The LoRA is merged by the caller: the base is written without it, also after merge_adapter().
    assert got.keys() == want.keys()
    for name, value in want.items():
        torch.testing.assert_close(got[name], value, rtol = 1e-5, atol = 1e-6)


def test_plain_save_pretrained_reloads_with_the_same_weights(pair, tmp_path):
    from transformers import AutoModelForCausalLM

    packed, dense = pair
    packed.save_pretrained(str(tmp_path))
    again = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype = torch.float32).state_dict()
    for name, value in dense.state_dict().items():
        torch.testing.assert_close(again[name], value, rtol = 1e-5, atol = 1e-6)
    assert _linears(packed)  # the live model stays packed


@pytest.mark.parametrize("unmerged", (False, True), ids = ("merged", "unmerged_again"))
def test_merged_save_finds_its_base_after_merge_adapter(files, tmp_path, monkeypatch, unmerged):
    # A 16-bit head and LoRA on every Linear: no packed layer is left, and the GGUF folder is no checkpoint.
    peft = pytest.importorskip("peft")
    monkeypatch.setattr(gp._gguf_packed_head(), "keep_head_packed", lambda *a, **k: False)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = peft.get_peft_model(_load(files[0]), peft.LoraConfig(r = 4, target_modules = targets))
    model.merge_adapter()
    if unmerged:
        model.unmerge_adapter()
    assert not _linears(model)
    with gp.gguf_dense_base_for_merge(model, str(tmp_path / "out")) as resolver:
        assert resolver is not None


def test_codes_in_host_memory_decode_on_the_scales_device(pair):
    # "meta" stands in for the GPU; the codes stay on the CPU, as the int8 LoRA base keeps them.
    module = next(iter(_linears(pair[0]).values())).to("meta")
    module.weight_packed = torch.nn.Parameter(
        torch.zeros(module.weight_packed.shape, dtype = torch.uint8), requires_grad = False
    )
    assert gp._dense_native_nvfp4(module, torch.float32).device.type == "meta"


def test_offload_sizes_count_packed_bytes(files):
    from transformers import AutoConfig

    path = str(files[0] / "tiny.gguf")
    with gp._extra_gguf_config_archs():
        config = AutoConfig.from_pretrained(files[0], gguf_file = "tiny.gguf")
    sizes = gp.gguf_layer_bytes(path, config, torch.bfloat16)
    dense = sum(v.numel() * 2 for k, v in files[1].items() if k.startswith("blk.0."))
    assert sizes[0] < dense * 0.4
