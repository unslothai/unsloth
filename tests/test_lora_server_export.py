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

import json
import re

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

from unsloth import lora_server
from unsloth.save import patch_saving_functions

T = dict(
    vocab_size = 64,
    hidden_size = 32,
    intermediate_size = 40,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 8,
    pad_token_id = 0,
    bos_token_id = 1,
    eos_token_id = 2,
)
MOE = dict(moe_intermediate_size = 24, num_experts_per_tok = 2)
ROUTED = dict(
    n_routed_experts = 4, n_shared_experts = 1, first_k_dense_replace = 1, n_group = 1, topk_group = 1
)
FAMILIES = {
    "qwen3_moe": ("Qwen3Moe", {**MOE, "num_experts": 4}),
    "glm4_moe": ("Glm4Moe", {**MOE, **ROUTED}),
    "gpt_oss": ("GptOss", dict(intermediate_size = 24, num_local_experts = 4, num_experts_per_tok = 2)),
    "lfm2_moe": (
        "Lfm2Moe",
        {
            **MOE,
            "num_experts": 4,
            "num_dense_layers": 1,
            "layer_types": ["full_attention", "full_attention"],
        },
    ),
}
SETUPS = {
    "plain": {},
    "patterns": dict(
        use_rslora = True,
        rank_pattern = {"down_proj": 3, "q_proj": 2, "w2": 3},
        alpha_pattern = {"gate_up_proj": 5},
    ),
}


def _model(family, **setup):
    name, extra = FAMILIES[family]
    if not hasattr(transformers, name + "Config"):
        pytest.skip(f"no {family} in transformers {transformers.__version__}")
    torch.manual_seed(0)
    model = getattr(transformers, name + "ForCausalLM")(
        getattr(transformers, name + "Config")(**{**T, **extra})
    ).float()
    stacked = any(p.dim() == 3 and "experts." in n for n, p in model.named_parameters())
    leaves = ["q_proj", "v_proj", "o_proj"] + (
        [] if stacked else ["gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"]
    )
    parameters = ["experts.gate_up_proj", "experts.down_proj"] if stacked else None
    leaves = [x for x in leaves if any(n.endswith("." + x) for n, _ in model.named_modules())]
    model = get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 6, target_modules = leaves, target_parameters = parameters, **setup),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p)
    patch_saving_functions(model)
    return model, stacked


def _trained(model, family):
    out = {}
    for name, module in model.get_base_model().named_modules():
        if "default" not in (getattr(module, "lora_A", None) or ()):
            continue
        delta = module.get_delta_weight("default").detach()
        parameter = getattr(module, "parameter_name", None)
        if not parameter:
            out[name] = delta
            continue
        if family == "gpt_oss":
            delta = delta.transpose(1, 2)
        parts = {"down": delta}
        if parameter == "gate_up_proj":
            parts = dict(
                zip(
                    ("gate", "up"),
                    (delta[:, ::2], delta[:, 1::2]) if family == "gpt_oss" else delta.chunk(2, 1),
                )
            )
        for part, value in parts.items():
            for i, d in enumerate(value):
                out[f"{name.replace('.base_layer', '')}.{i}.{part}"] = d
    return out


def _served(tensors, config):
    names = {
        "gate_proj": "gate",
        "w1": "gate",
        "up_proj": "up",
        "w3": "up",
        "down_proj": "down",
        "w2": "down",
    }
    out = {}
    for key, A in tensors.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        B = tensors[key.replace("lora_A", "lora_B")]
        assert A.shape[0] == B.shape[1] == config["r"], name
        expert = re.fullmatch(r"(.*\.experts\.\d+)\.(\w+)", name)
        out[f"{expert[1]}.{names[expert[2]]}" if expert else name] = (
            B @ A * (config["lora_alpha"] / config["r"])
        )
    return out


@pytest.mark.parametrize("setup", list(SETUPS))
@pytest.mark.parametrize("family", list(FAMILIES))
def test_every_expert_gets_its_own_lora(family, setup, tmp_path, capsys):
    model, stacked = _model(family, **SETUPS[setup])
    model.save_pretrained_merged(str(tmp_path), None, save_method = "lora_server")
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    main = load_file(tmp_path / "adapter_model.safetensors")
    extra_file = tmp_path / lora_server.SGLANG_FILE
    vllm_stacked = stacked and family in lora_server._VLLM_STACKED
    assert extra_file.exists() == vllm_stacked

    old = [k for k in main if re.search(r"\.experts\.(base_layer\.)?lora_", k)]
    assert bool(old) == vllm_stacked
    if vllm_stacked:
        experts = {}
        for prefix in {k.split(".lora_")[0] for k in old}:
            A, B = main.pop(f"{prefix}.lora_A.weight"), main.pop(f"{prefix}.lora_B.weight")
            delta = torch.einsum(
                "ore,eri->eoi", B.reshape(len(B), -1, 4), A.reshape(4, -1, A.shape[1])
            )
            experts[prefix.removeprefix("base_model.model.")] = (
                delta * config["lora_alpha"] / config["r"]
            )
        for name, module in model.get_base_model().named_modules():
            if name in experts:
                trained = module.get_delta_weight("default").detach()
                trained = trained.transpose(1, 2) if family == "gpt_oss" else trained
                torch.testing.assert_close(experts.pop(name), trained)
        assert not experts
        main.update(load_file(extra_file))

    served, trained = _served(main, config), _trained(model, family)
    if not stacked:
        parts = {
            "gate_proj": "gate",
            "w1": "gate",
            "up_proj": "up",
            "w3": "up",
            "down_proj": "down",
            "w2": "down",
        }
        trained = {
            re.sub(r"(\.experts\.\d+\.)(\w+)$", lambda m: m[1] + parts[m[2]], name): d
            for name, d in trained.items()
        }
    assert served.keys() == trained.keys()
    assert any(".experts.3.gate" in name for name in served)
    for name, delta in trained.items():
        torch.testing.assert_close(served[name], delta, msg = name)

    # SGLang: a list read by last name part; gate_proj and up_proj are one layer.
    listed = {name.rsplit(".", 1)[-1] for name in config["target_modules"]}
    assert (
        isinstance(config["target_modules"], list) and {"q_proj", "v_proj", "down_proj"} <= listed
    )
    assert listed & {"gate_proj", "gate_up_proj"} and not listed & {"w1", "w2", "w3"}
    assert bool(config["target_parameters"]) == vllm_stacked
    assert "Saved the LoRA adapter for vLLM and SGLang" in capsys.readouterr().out


def test_normal_save_is_unchanged_and_says_it_once(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lora_server, "_warned", False)
    monkeypatch.delenv("RANK", raising = False)
    model, _ = _model("gpt_oss")
    model.original_model_save_pretrained(str(tmp_path / "peft"))
    capsys.readouterr()
    model.save_pretrained(str(tmp_path / "a"))
    out = capsys.readouterr().out
    assert "SGLang does not apply the expert part" in out and 'save_method = "lora_server"' in out
    model.save_pretrained(str(tmp_path / "b"))
    assert "expert" not in capsys.readouterr().out
    for file in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "peft" / file).read_bytes()


def test_no_message_without_expert_lora(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lora_server, "_warned", False)
    config = transformers.Qwen3Config(**T)
    model = get_peft_model(
        transformers.Qwen3ForCausalLM(config), LoraConfig(target_modules = ["q_proj", "down_proj"])
    )
    patch_saving_functions(model)
    model.save_pretrained(str(tmp_path / "a"))
    assert "expert" not in capsys.readouterr().out
    model.save_pretrained_merged(str(tmp_path / "b"), None, save_method = "lora_server")
    a, b = (load_file(tmp_path / x / "adapter_model.safetensors") for x in "ab")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_unknown_family_is_refused(tmp_path):
    model, _ = _model("gpt_oss")
    model.config.model_type = "some_new_moe"
    with pytest.raises(RuntimeError, match = "merged_16bit"):
        model.save_pretrained_merged(str(tmp_path / "x"), None, save_method = "lora_server")
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("on_hub", [False, True])
def test_push_uploads_the_server_files(monkeypatch, tmp_path, on_hub):
    import os

    import huggingface_hub

    import unsloth.save

    calls = []

    class Api:
        def __init__(self, token = None):
            pass

        def create_repo(self, **kwargs):
            calls.append(kwargs["repo_id"])

        def file_exists(self, repo_id, filename, **kwargs):
            return on_hub

        def hf_hub_download(self, repo_id, filename, **kwargs):
            (tmp_path / filename).write_text("---\nlicense: mit\n---\nMy own text\n")
            return str(tmp_path / filename)

        def upload_folder(self, **kwargs):
            calls.append(sorted(os.listdir(kwargs["folder_path"])))
            calls.append(kwargs["repo_id"])
            calls.append(huggingface_hub.ModelCard.load(f"{kwargs['folder_path']}/README.md"))

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(unsloth.save, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    model, _ = _model("gpt_oss")
    monkeypatch.setattr(huggingface_hub, "whoami", lambda token = None: {"name": "user"})
    model.push_to_hub_merged(
        "repo", None, save_method = "lora_server", token = "x", tags = ["mine"], datasets = ["a/b"]
    )
    assert calls[0] == "user/repo"
    assert {"adapter_config.json", "adapter_model.safetensors", lora_server.SGLANG_FILE} <= set(
        calls[1]
    )
    assert calls[2] == "user/repo"
    assert "mine" in calls[3].data.tags and calls[3].data.datasets == ["a/b"]
    assert ("My own text" in calls[3].text) is on_hub
    assert (calls[3].data.license == "mit") is on_hub


def test_state_dict_of_the_caller_is_saved(tmp_path):
    from peft import get_peft_model_state_dict

    model, _ = _model("qwen3_moe")
    state = {k: torch.zeros_like(v) for k, v in model.state_dict().items() if "lora_" in k}
    assert any(v.any() for v in get_peft_model_state_dict(model).values())
    model.save_pretrained_merged(str(tmp_path), None, save_method = "lora_server", state_dict = state)
    assert not any(v.any() for v in load_file(tmp_path / "adapter_model.safetensors").values())


def test_counts_as_an_adapter_save():
    # FSDP2 gathers only the adapter for these, and SentenceTransformer refuses them
    from unsloth.save import _is_adapter_save_method
    assert _is_adapter_save_method("LoRA-server") and _is_adapter_save_method("lora")
    assert not _is_adapter_save_method("merged_16bit")


@pytest.mark.parametrize("rslora", [False, True])
@pytest.mark.parametrize("snapshot", ["olora", "lora_ga"])
def test_rewritten_base_is_saved_for_the_original_one(snapshot, rslora, tmp_path):
    from unsloth.models._utils import snapshot_residual_lora_init

    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**T)).float()
    original = {n: m.weight.detach().clone() for n, m in model.named_modules() if "proj" in n}
    model = get_peft_model(
        model,
        LoraConfig(
            r = 4,
            lora_alpha = 6,
            use_rslora = rslora,
            target_modules = ["q_proj", "down_proj"],
            init_lora_weights = "olora",
        ),
    )
    snapshot_residual_lora_init(model, snapshot)
    patch_saving_functions(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.add_(torch.randn_like(p) / 10)
    model.save_pretrained_merged(str(tmp_path), None, save_method = "lora_server")
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    served = _served(load_file(tmp_path / "adapter_model.safetensors"), config)
    assert len(served) == 4 and not config["use_rslora"]
    for name, delta in served.items():
        module = model.get_base_model().get_submodule(name)
        trained = module.base_layer.weight + module.get_delta_weight("default")
        torch.testing.assert_close(
            original[name] + delta, trained.detach(), atol = 1e-5, rtol = 1e-5, msg = name
        )


def test_rewritten_base_without_its_initial_factors_is_refused(tmp_path):
    model = get_peft_model(
        transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**T)),
        LoraConfig(target_modules = ["q_proj"], init_lora_weights = "olora"),
    )
    patch_saving_functions(model)
    with pytest.raises(RuntimeError, match = "merged_16bit"):
        model.save_pretrained_merged(str(tmp_path / "x"), None, save_method = "lora_server")
    assert not (tmp_path / "x").exists()


def test_lfm2_down_projection_alone_gets_the_server_name(tmp_path):
    model, stacked = _model("lfm2_moe")
    if not stacked:
        pytest.skip("this transformers does not stack the experts of LFM2-MoE")
    model = get_peft_model(
        model.unload(), LoraConfig(target_modules = [], target_parameters = ["experts.down_proj"])
    )
    patch_saving_functions(model)
    model.save_pretrained_merged(str(tmp_path), None, save_method = "lora_server")
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["target_modules"] == ["down_proj"]
    assert any(".experts.3.w2." in k for k in load_file(tmp_path / "adapter_model.safetensors"))
