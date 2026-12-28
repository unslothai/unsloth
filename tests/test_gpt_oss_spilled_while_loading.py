# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gpt-oss in MXFP4: offload_layers with little host RAM puts layers on disk while they load."""

import json
import os

import pytest
import torch

disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
block_swap = pytest.importorskip("unsloth_zoo.block_swap")
if disk.disk_tier_reason() is not None:
    pytest.skip(reason = "no disk tier here", allow_module_level = True)
if not hasattr(block_swap, "_finish_loading"):
    pytest.skip(reason = "needs a newer unsloth_zoo", allow_module_level = True)

from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

from ._roomy_host import pin_roomy_host
from .test_gpt_oss_mxfp4_bias_upcast import _registered


@pytest.fixture(autouse = True)
def _disk(tmp_path, monkeypatch):
    pin_roomy_host(monkeypatch)
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    disk._SPILL[:] = []
    yield
    disk._SPILL[:] = []


@pytest.mark.parametrize("transformers_4", [True, False])
def test_the_expert_biases_are_cast_before_the_spill(transformers_4, monkeypatch):
    from unsloth.models.vision import _run_custom_datatype

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            packed = torch.randint(0, 9, (2, 4, 2, 16), dtype = torch.uint8)
            self.gate_up_proj = torch.nn.Parameter(packed, requires_grad = False)
            for name in ("gate_up_proj_bias", "down_proj_bias"):
                bias = torch.nn.Parameter(torch.randn(2, 64, dtype = torch.bfloat16))
                self.register_parameter(name, bias)

    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(Layer() for _ in range(2))
    want = {n: p.detach().float() for n, p in model.named_parameters() if "bias" in n}
    code = _registered()[transformers_4].split(";")[3]
    state = block_swap._HostLoad(range(2), "spread")
    state.before_spill = lambda layer: _run_custom_datatype(code, layer)
    state.bind(model)
    for i in state.indices:
        state.evict(i)
    # The loader runs it once more on the whole model after the load.
    _run_custom_datatype(code, model)
    got = {n: p for n, p in model.named_parameters() if "bias" in n}
    assert got.keys() == want.keys()
    for name, p in got.items():
        ref = disk.disk_ref(p)
        assert ref is not None, f"{name} lost its place on disk"
        data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
        assert ref.dtype == p.dtype == torch.float32
        assert torch.equal(data.view(torch.float32).view(ref.shape), want[name])


def _write_checkpoint(path):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models
    from transformers import GptOssConfig, GptOssForCausalLM, PreTrainedTokenizerFast

    config = GptOssConfig(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 64,
        num_local_experts = 8,
        num_experts_per_tok = 2,
        layer_types = ["full_attention"] * 4,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    torch.manual_seed(0)
    state = {}
    for name, value in GptOssForCausalLM(config).to(torch.bfloat16).state_dict().items():
        if value.dim() == 3 and name.endswith(("gate_up_proj", "down_proj")):
            experts, inside, rows = value.shape
            blocks = (experts, rows, inside // 32, 16)
            state[f"{name}_blocks"] = torch.randint(0, 256, blocks, dtype = torch.uint8)
            state[f"{name}_scales"] = torch.randint(119, 124, blocks[:3], dtype = torch.uint8)
        else:
            state[name] = value.contiguous().clone()
    os.makedirs(path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = config.to_dict() | {
        "architectures": ["GptOssForCausalLM"],
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "mxfp4",
            "modules_to_not_convert": ["model.embed_tokens", "lm_head"],
        },
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    vocab = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token = "<unk>"))
    PreTrainedTokenizerFast(
        tokenizer_object = vocab,
        unk_token = "<unk>",
        bos_token = "<s>",
        eos_token = "</s>",
        pad_token = "<unk>",
    ).save_pretrained(path)
    return path


@pytest.mark.skipif(not has_real_cuda(), reason = "block swap needs a CUDA card")
def test_it_trains_saves_and_reloads_with_layers_on_disk(tmp_path, monkeypatch):
    from unsloth import FastLanguageModel

    path = _write_checkpoint(str(tmp_path / "model"))
    ids = torch.randint(5, 250, (2, 24), generator = torch.Generator().manual_seed(1)).cuda()

    def run(name, **kwargs):
        model, tokenizer = FastLanguageModel.from_pretrained(
            path,
            max_seq_length = 64,
            dtype = torch.bfloat16,
            load_in_4bit = False,
            use_exact_model_name = True,
            **kwargs,
        )
        swapper = getattr(model, "_unsloth_block_swap", None)
        on_disk = 0 if swapper is None else sum(b.disk is not None for b in swapper.blocks)
        model.eval()
        with torch.no_grad():
            logits = model(input_ids = ids).logits.float().cpu()
        model = FastLanguageModel.get_peft_model(
            model, r = 4, lora_alpha = 4, target_modules = ["q_proj", "v_proj"], random_state = 0
        )
        FastLanguageModel.for_training(model)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.5)
        losses = []
        for _ in range(3):
            with torch.autocast("cuda", dtype = torch.bfloat16):
                loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss))
        out = str(tmp_path / name)
        model.save_pretrained_merged(out, tokenizer, save_method = "merged_16bit")
        return on_disk, logits, losses, out

    _, want, want_losses, plain = run("plain")
    # Room for the staging buffers of the disk tier, not for a layer.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", os.environ.get("GPT_OSS_LIMIT", "1.2MB"))
    on_disk, got, losses, spilled = run("spilled", offload_layers = 2)
    assert on_disk == 2
    assert torch.equal(got, want)
    assert losses == pytest.approx(want_losses, abs = 1e-2) and losses[-1] < losses[0]
    from safetensors.torch import load_file

    saved, kept = (
        {
            k: v
            for f in sorted(os.listdir(d))
            if f.endswith(".safetensors")
            for k, v in load_file(os.path.join(d, f)).items()
        }
        for d in (spilled, plain)
    )
    assert saved.keys() == kept.keys()
    for name, value in kept.items():
        assert torch.allclose(saved[name].float(), value.float(), atol = 1e-2), name
    from transformers import AutoModelForCausalLM

    again = AutoModelForCausalLM.from_pretrained(spilled, dtype = torch.bfloat16).cuda().eval()
    with torch.no_grad():
        assert torch.isfinite(again(input_ids = ids).logits).all()
