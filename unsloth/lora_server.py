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
import os
import re
import shutil
import tempfile

import torch

__all__ = ["is_lora_server", "save_lora_server", "warn_expert_lora_servers"]

SGLANG_FILE = "adapter_experts_sglang.safetensors"  # SGLang reads every *.safetensors; vLLM and PEFT only adapter_model
_PREFIX = "base_model.model."
_GATE_UP_DOWN = ("gate_proj", "up_proj", "down_proj")
_PER_EXPERT = {
    "qwen3_moe": _GATE_UP_DOWN,
    "qwen3_next": _GATE_UP_DOWN,
    "qwen3_5_moe": _GATE_UP_DOWN,
    "glm4_moe": _GATE_UP_DOWN,
    "deepseek_v3": _GATE_UP_DOWN,
    "gpt_oss": _GATE_UP_DOWN,
    "gemma4": _GATE_UP_DOWN,
    "lfm2_moe": ("w1", "w3", "w2"),
}
_VLLM_STACKED = (
    "qwen3_5_moe",
    "gpt_oss",
    "gemma4",
)  # vLLM reads the stacked tensors and refuses one LoRA per expert
_warned = False


def is_lora_server(save_method):
    return (
        isinstance(save_method, str)
        and save_method.lower().strip().replace("-", "_").replace(" ", "_") == "lora_server"
    )


def _family(model):
    model_type = getattr(getattr(model, "config", None), "model_type", None) or ""
    return model_type.removesuffix("_text")


def _adapter_name(model):
    active = model.active_adapter
    return active if isinstance(active, str) else active[0]


def _lora_modules(model, adapter):
    return {
        name: module
        for name, module in model.get_base_model().named_modules()
        if any(
            adapter in (getattr(module, key, None) or ()) for key in ("lora_A", "lora_embedding_A")
        )
    }


def _is_expert_stack(module):
    return (
        bool(getattr(module, "parameter_name", None))
        and int(getattr(module, "num_experts", 1) or 1) > 1
    )


def warn_expert_lora_servers(model):
    global _warned
    if _warned or os.environ.get("RANK", "0") != "0":
        return
    try:
        adapter = _adapter_name(model)
        if not getattr(model.peft_config[adapter], "target_parameters", None):
            return
        if not any(_is_expert_stack(module) for module in _lora_modules(model, adapter).values()):
            return
        _warned = True
        family = _family(model)
        if family not in _PER_EXPERT:
            print(
                "Unsloth: This LoRA includes MoE experts. Unsloth, PEFT and GGUF export use this file, but vLLM and "
                f"SGLang were not checked for {family} and may ignore the experts. For them, save with "
                'save_method = "merged_16bit" and serve the merged model.'
            )
            return
        problem = "vLLM refuses this file and SGLang does not apply the expert part"
        if family == "gemma4":
            print(
                "Unsloth: This LoRA includes MoE experts. To serve it without Unsloth, use vLLM 0.35 or newer. Older "
                "vLLM versions ignore the expert part, and SGLang does not load it: for them, save with save_method = "
                '"merged_16bit" and serve the merged model.'
            )
            return
        if family in _VLLM_STACKED:
            problem = "SGLang does not apply the expert part of this file"
        print(
            f"Unsloth: This LoRA includes MoE experts. {problem}. For these servers save a copy with "
            'model.save_pretrained_merged("folder", tokenizer, save_method = "lora_server"). Unsloth, PEFT and GGUF '
            "export use the normal file."
        )
    except Exception:
        pass


def _expert_factors(wrapper, adapter, A, B, family):
    from unsloth_zoo.temporary_patches.moe_utils import moe_lora_b_layout_for_wrapper

    experts = int(wrapper.num_experts)
    A = A.reshape(experts, -1, A.shape[-1])
    if (
        moe_lora_b_layout_for_wrapper(wrapper, adapter) == "rank_major"
    ):  # PEFT's own: the expert index runs fastest
        B = B.reshape(B.shape[0], -1, experts).permute(2, 0, 1)
    else:
        B = B.reshape(B.shape[0], experts, -1).permute(1, 0, 2)
    # PEFT 0.18-0.20 disagree on a stack's input axis; gpt-oss alone stores in x out, so its swap check is inverted.
    if bool(getattr(wrapper, "_did_swap_in_out_features", False)) == (family == "gpt_oss"):
        A, B = B.transpose(1, 2), A.transpose(1, 2)
    return A, B


def _split_projections(parameter, A, B, family):
    gate, up, down = _PER_EXPERT[family]
    if parameter == "gate_up_proj":
        half = B.shape[1] // 2
        gate_B, up_B = (
            (B[:, ::2], B[:, 1::2]) if family == "gpt_oss" else (B[:, :half], B[:, half:])
        )
        return {gate: (A, gate_B), up: (A, up_B)}
    if parameter == "down_proj":
        return {down: (A, B)}
    raise RuntimeError(
        f"Unsloth: save_method = 'lora_server' does not know the expert tensor {parameter!r}."
    )


def _convert(
    model,
    adapter,
    tensors,
    config,
    converted = (),
):
    from .models._utils import _configured_scaling

    family = _family(model)
    modules = _lora_modules(model, adapter)
    stacks = {name: module for name, module in modules.items() if _is_expert_stack(module)}
    if stacks and family not in _PER_EXPERT:
        raise RuntimeError(
            f"Unsloth: save_method = 'lora_server' was not checked for LoRA on the experts of {family}. Use "
            "save_method = 'merged_16bit' and serve the merged model."
        )
    # SGLang takes one r and lora_alpha, no patterns or rsLoRA: pad to the max rank, fold the scale into lora_B.
    served = {}
    for name, module in modules.items():
        r, scale = module.r[adapter], float(module.scaling[adapter])
        if _PREFIX + name in converted:  # saved at rank 2r, its live scale already in lora_B
            r, scale = 2 * r, _configured_scaling(model, module, adapter)
        served[name] = r, scale
    same = set(served.values()) == {(config["r"], config["lora_alpha"] / config["r"])}
    rank = max(r for r, _ in served.values())

    def fit(name, A, B):
        if same:
            return A, B
        missing = rank - A.shape[-2]
        B = B * served[name][1]
        return torch.nn.functional.pad(A, (0, 0, 0, missing)), torch.nn.functional.pad(
            B, (0, missing)
        )

    main, extra, leaves = {}, {}, set()
    for name, module in modules.items():
        kind = "embedding_" if _PREFIX + name + ".lora_embedding_A" in tensors else ""
        tail = "" if kind else ".weight"
        keys = [f"{_PREFIX}{name}.lora_{kind}{side}{tail}" for side in "AB"]
        A, B = (tensors.pop(key) for key in keys)
        if name not in stacks:
            leaves.add(name.rsplit(".", 1)[-1])
            if not same and A.dim() != 2:
                raise RuntimeError(
                    f"Unsloth: save_method = 'lora_server' cannot change the rank of {name}."
                )
            main.update(zip(keys, fit(name, A, B)))
            continue
        A, B = fit(name, *_expert_factors(module, adapter, A, B, family))
        if family in _VLLM_STACKED:
            main[keys[0]] = A.reshape(-1, A.shape[-1])
            main[keys[1]] = B.permute(1, 2, 0).reshape(B.shape[1], -1)
            # SGLang reads only each name's last part; PEFT still loads these extra names.
            leaves.add(
                "gate_up_proj" if module.parameter_name == "gate_up_proj" else "experts.down_proj"
            )
        if family == "gemma4":
            continue  # SGLang 1.0 does not start with any Gemma 4 LoRA on gate/up/down_proj
        per_expert = extra if family in _VLLM_STACKED else main
        stem = re.sub(r"(\.base_layer)+$", "", name)
        for projection, (a, b) in _split_projections(module.parameter_name, A, B, family).items():
            if per_expert is main:
                leaves.add(projection)
            for i in range(len(a)):
                per_expert[f"{_PREFIX}{stem}.{i}.{projection}.lora_A.weight"] = a[i]
                per_expert[f"{_PREFIX}{stem}.{i}.{projection}.lora_B.weight"] = b[i]
    main.update(tensors)
    # SGLang refuses w1 / w3 / w2 in target_modules, so rename them.
    renamed = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    leaves = {renamed.get(leaf, leaf) for leaf in leaves}

    config = dict(config)
    if not same:
        config.update(r = rank, lora_alpha = rank, use_rslora = False, rank_pattern = {}, alpha_pattern = {})
    config.update(target_modules = sorted(leaves), layers_to_transform = None, layers_pattern = None)
    if stacks and family not in _VLLM_STACKED:
        config["target_parameters"] = None
        for key in ("lora_B_layout", "unsloth_fused_expert_lora"):
            config.pop(key, None)
    return main, extra, config


def _write(folder, source, main, extra, config):
    from safetensors.torch import save_file

    for file in os.listdir(source):
        path = os.path.join(source, file)
        if os.path.isfile(path) and file not in (
            "adapter_model.safetensors",
            "adapter_config.json",
        ):
            shutil.copy2(path, os.path.join(folder, file))
    # gate and up share lora_A, and safetensors wants separate memory
    own = lambda tensors: {
        key: value.clone(memory_format = torch.contiguous_format) for key, value in tensors.items()
    }
    save_file(
        own(main), os.path.join(folder, "adapter_model.safetensors"), metadata = {"format": "pt"}
    )
    beside = os.path.join(folder, SGLANG_FILE)
    if extra:
        save_file(own(extra), beside, metadata = {"format": "pt"})
    elif os.path.exists(beside):
        os.remove(beside)  # an earlier save of another model
    with open(os.path.join(folder, "adapter_config.json"), "w", encoding = "utf-8") as f:
        f.write(json.dumps(config, indent = 2, sort_keys = True))


def save_lora_server(
    model,
    save_directory,
    tokenizer = None,
    push_to_hub = False,
    token = None,
    is_main_process = True,
    private = None,
    commit_message = None,
    commit_description = None,
    create_pr = False,
    revision = None,
    state_dict = None,
    tags = None,
    datasets = None,
):
    global _warned
    from peft import PeftModel
    from safetensors.torch import load_file

    from .models._utils import (
        RESIDUAL_INIT_LORA_WEIGHTS,
        _residual_lora_rows,
        lora_saved_relative_to_original_base,
    )

    if not isinstance(model, PeftModel):
        raise RuntimeError(
            "Unsloth: save_method = 'lora_server' saves a LoRA adapter, but this model has none."
        )
    adapter = _adapter_name(model)
    if getattr(model.peft_config[adapter], "use_dora", False):
        raise RuntimeError(
            "Unsloth: vLLM and SGLang do not serve DoRA adapters. Use save_method = 'merged_16bit' and serve the "
            "merged model."
        )
    with tempfile.TemporaryDirectory(prefix = "unsloth_lora_server_") as work:
        warned, _warned = _warned, True
        try:
            source = os.path.join(work, "peft")
            # PiSSA, OLoRA, LoRA-GA, ... train on a rewritten base; a server has the original one.
            with lora_saved_relative_to_original_base(model) as rewritten:
                model.save_pretrained(
                    source,
                    safe_serialization = True,
                    selected_adapters = [adapter],
                    is_main_process = is_main_process,
                    **({} if state_dict is None else {"state_dict": state_dict}),
                )
        finally:
            _warned = warned
        if not is_main_process:
            return
        if adapter != "default":
            source = os.path.join(source, adapter)
        with open(os.path.join(source, "adapter_config.json"), encoding = "utf-8") as f:
            config = json.load(f)
        init = config.get("init_lora_weights")
        if isinstance(init, str) and init.split("_niter_")[0] in RESIDUAL_INIT_LORA_WEIGHTS:
            raise RuntimeError(
                f"Unsloth: this init_lora_weights = {init!r} adapter trained on a rewritten base and cannot be written "
                "for the original one. Use save_method = 'merged_16bit' and serve the merged model."
            )
        rows = ()
        if rewritten or getattr(model, "_unsloth_residual_save", False):
            rows = {name for _, _, name in _residual_lora_rows(model, {adapter})}
        converted = _convert(
            model,
            adapter,
            load_file(os.path.join(source, "adapter_model.safetensors")),
            config,
            rows,
        )
        folder = os.path.join(work, "server") if push_to_hub else os.fspath(save_directory)
        os.makedirs(folder, exist_ok = True)
        _write(folder, source, *converted)
        if tokenizer is not None:
            tokenizer.save_pretrained(folder)
        if push_to_hub:
            from huggingface_hub import HfApi, ModelCard

            from .save import (
                _determine_username,
                _hub_model_card_with,
                _keep_hub_model_card,
                _refuse_private_push_to_public_repo,
            )

            save_directory, _ = _determine_username(save_directory, None, token)
            api = HfApi(token = token)
            api.create_repo(
                repo_id = save_directory, repo_type = "model", private = private, exist_ok = True
            )
            _refuse_private_push_to_public_repo(save_directory, private, api = api)
            if revision is not None and not create_pr and not revision.startswith("refs/pr/"):
                api.create_branch(
                    repo_id = save_directory, repo_type = "model", branch = revision, exist_ok = True
                )
            readme = os.path.join(folder, "README.md")
            if _keep_hub_model_card(api, save_directory, revision):
                if os.path.isfile(readme):
                    os.remove(readme)
                card = _hub_model_card_with(api, save_directory, revision, tags, datasets)
                if card is not None:
                    ModelCard(card).save(readme)
            elif (tags or datasets) and os.path.isfile(readme):
                card = ModelCard.load(readme)
                card.data.tags = list(dict.fromkeys([*(card.data.tags or []), *(tags or [])]))
                if datasets:
                    card.data.datasets = datasets
                card.save(readme)
            api.upload_folder(
                folder_path = folder,
                repo_id = save_directory,
                repo_type = "model",
                commit_message = commit_message or "Trained with Unsloth",
                commit_description = commit_description,
                create_pr = create_pr,
                revision = revision,
                delete_patterns = [SGLANG_FILE],  # an earlier push of another model
            )
    # SGLang 1.0 refuses LoRA on the attention of Qwen3-Next and on any MLP of Gemma 4.
    servers = {"gemma4": "vLLM 0.35 or newer", "qwen3_next": "vLLM"}.get(
        _family(model), "vLLM and SGLang"
    )
    print(
        f"Unsloth: Saved the LoRA adapter for {servers} to {save_directory}. Keep a normal save too: Unsloth, PEFT and "
        "GGUF export read that one."
    )
