# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Released NemoChonk checkpoint (params.json + consolidated*.safetensors) -> this package's layout. The routed
experts keep their MXFP4 bytes (stacked per layer), everything else keeps BF16; tensors that ship an FP8 scale are
rounded to that FP8 grid, which is what the released model runs with."""

import hashlib
import json
import os
import re
import shutil
import tempfile

import torch

from .configuration import config_from_params, sublayer_blocks

__all__ = [
    "convert_checkpoint",
    "dense_expert_stacks",
    "ensure_converted",
    "ensure_tokenizer",
    "is_released_dir",
    "released_name",
    "round_to_fp8_grid",
]

_RENAMES = (
    (
        r"^attention_connection\.(?:reader|writer|writer\.discount)\.(read|write|retention)_logit$",
        r"attn_streams.\1_logit",
    ),
    (
        r"^ffn_connection\.(?:reader|writer|writer\.discount)\.(read|write|retention)_logit$",
        r"mlp_streams.\1_logit",
    ),
    (r"^shortcut_moe_reader\.read_logit$", "mlp.shortcut_read.read_logit"),
    (r"^shortcut_moe_pre_norm\.", "mlp.shortcut_norm."),
    (r"^attention_norm\.", "input_layernorm."),
    (r"^ffn_norm\.", "post_attention_layernorm."),
    (r"^attention\.indexer\.wq_b\.", "self_attn.indexer.q_b_proj."),
    (r"^attention\.indexer\.wk\.", "self_attn.indexer.index_k_proj."),
    (r"^attention\.indexer\.", "self_attn.indexer."),
    (r"^attention\.([qkv])_conv1d\.weight$", r"self_attn.\1_conv"),
    (r"^attention\.decay\.A_log$", "self_attn.decay_log"),
    (r"^attention\.decay\.dt_bias$", "self_attn.decay_bias"),
    (r"^attention\.w_decay\.", "self_attn.decay_proj."),
    (r"^attention\.w_beta\.", "self_attn.beta_proj."),
    (r"^attention\.wo_gate\.", "self_attn.output_gate."),
    (r"^attention\.w([qkvo])\.", r"self_attn.\1_proj."),
    (r"^attention\.o_norm\.", "self_attn.o_norm."),
    (r"^ffn\.ffn\.w1\.", "mlp.up_proj."),
    (r"^ffn\.ffn\.w2\.", "mlp.down_proj."),
    (r"^shared_experts\.w1\.", "mlp.shared_experts.up_proj."),
    (r"^shared_experts\.w2\.", "mlp.shared_experts.down_proj."),
    (r"^gate\.", "mlp.gate."),
    (r"^router_biases$", "mlp.gate.e_score_correction_bias"),
    (r"^routed_expert_down_proj\.", "mlp.latent_down_proj."),
    (r"^routed_expert_up_proj\.", "mlp.latent_up_proj."),
    (r"^routed_expert_norm\.", "mlp.latent_norm."),
)
_TOP = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
    "wide_residual_readout.read_logit": "model.streams_read.read_logit",
}
# Not part of the text model.
_SKIPPED = (
    "mtp_",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_EXPERT = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.w([12])\.weight(_scale)?$")


def released_name(name, blocks):
    """Our name of a released non-expert tensor, None for one the text model has no use for."""
    if name in _TOP:
        return _TOP[name]
    if name.startswith(_SKIPPED):
        return None
    match = re.match(r"^layers\.(\d+)\.(.+)$", name)
    if match:
        for pattern, target in _RENAMES:
            rest, hits = re.subn(pattern, target, match[2])
            if hits:
                return f"model.layers.{blocks[int(match[1])]}.{rest}"
    raise ValueError(f"Unsloth: unknown tensor {name!r} in the NemoChonk checkpoint.")


def round_to_fp8_grid(weight, scale):
    """BF16 weight -> the values its FP8 E4M3 copy with block scales [m, n] holds (exact in BF16)."""
    m, n = scale.shape
    block = scale.float().view(m, 1, n, 1)
    x = weight.float().view(m, weight.shape[0] // m, n, weight.shape[1] // n) / block
    x = x.clamp(-448, 448).to(torch.float8_e4m3fn).float() * block
    return x.reshape(weight.shape).to(weight.dtype)


def is_released_dir(path):
    path = str(path)
    if not os.path.isfile(os.path.join(path, "params.json")) or os.path.isfile(
        os.path.join(path, "config.json")
    ):
        return False
    with open(os.path.join(path, "params.json"), encoding = "utf-8") as f:
        params = json.load(f)
    return bool(params.get("hybrid_layer_pattern")) and bool(params.get("gdp"))


class _Released:
    def __init__(self, path):
        from safetensors import safe_open

        index = os.path.join(path, "consolidated.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding = "utf-8") as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = ["consolidated.safetensors"]
        if any(os.path.basename(name) != name for name in files):
            raise ValueError("Unsloth: the NemoChonk index names files outside its folder.")
        self.handles = [safe_open(os.path.join(path, name), "pt") for name in files]
        self.where = {key: handle for handle in self.handles for key in handle.keys()}

    def __getitem__(self, name):
        return self.where[name].get_tensor(name)


def convert_checkpoint(
    path,
    output,
    fp8_grid = True,
    shard_bytes = 5 * 10**9,
    source = None,
):
    """Write the converted checkpoint to the empty folder `output`, one shard in memory at a time."""
    from safetensors.torch import save_file

    path, output = str(path), str(output)
    with open(os.path.join(path, "params.json"), encoding = "utf-8") as f:
        params = json.load(f)
    blocks = sublayer_blocks(params["hybrid_layer_pattern"])
    released = _Released(path)
    experts, convs, plain = {}, {}, {}
    for name in released.where:
        match = _EXPERT.match(name)
        if match:
            stack = f"model.layers.{blocks[int(match[1])]}.mlp.experts.{'gate_up' if match[3] == '1' else 'down'}_"
            experts.setdefault(stack + ("scales" if match[4] else "blocks"), {})[int(match[2])] = (
                name
            )
        elif not name.endswith(".qscale_weight"):
            target = released_name(name, blocks)
            if target is not None and re.search(r"\.[qkv]_conv$", target):
                stack = re.sub(r"[qkv]_conv$", "qkv_conv", target)
                convs.setdefault(stack, {})["qkv".index(target[-6])] = name
                continue
            if target in plain:
                raise ValueError(f"Unsloth: two NemoChonk tensors map to {target}.")
            if target is not None:
                plain[target] = name
    config = config_from_params(params, **({"unsloth_experts_format": "mxfp4"} if experts else {}))
    if source is not None:
        config.unsloth_source = str(source)
    os.makedirs(output, exist_ok = True)
    shard, size, files, total = {}, 0, [], 0

    def flush():
        nonlocal shard, size
        if shard:
            files.append((f"part-{len(files)}", list(shard)))
            save_file(shard, os.path.join(output, files[-1][0]), metadata = {"format": "pt"})
            shard, size = {}, 0

    def order(name):
        match = re.match(r"model\.layers\.(\d+)\.", name)
        return (int(match[1]) if match else -1, name)

    for target in sorted([*plain, *convs, *experts], key = order):
        if target in plain:
            name = plain[target]
            tensor = released[name]
            scale = name.removesuffix("weight") + "qscale_weight"
            if scale in released.where and fp8_grid:
                tensor = round_to_fp8_grid(tensor, released[scale])
        elif target in convs:
            tensor = torch.cat([released[convs[target][i]] for i in range(3)])
        else:
            members = experts[target]
            if sorted(members) != list(range(config.n_routed_experts)):
                raise ValueError(
                    f"Unsloth: {target} does not have all {config.n_routed_experts} experts."
                )
            first = released[members[0]]
            tensor = torch.empty((len(members), *first.shape), dtype = first.dtype)
            for expert, name in members.items():
                tensor[expert] = released[name]
            if target.endswith("_blocks"):
                tensor = tensor.view(len(members), first.shape[0], -1, 16)
        nbytes = tensor.numel() * tensor.element_size()
        if size and size + nbytes > shard_bytes:
            flush()
        shard[target] = tensor.contiguous().clone() if tensor.is_shared() else tensor.contiguous()
        size, total = size + nbytes, total + nbytes
    flush()
    weight_map = {}
    for i, (part, names) in enumerate(files):
        final = f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"
        os.replace(os.path.join(output, part), os.path.join(output, final))
        weight_map.update(dict.fromkeys(names, final))
    with open(os.path.join(output, "model.safetensors.index.json"), "w", encoding = "utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent = 1)
    config.save_pretrained(output)
    if os.path.isfile(os.path.join(path, "tekken.json")):
        from .chat_template import CHAT_TEMPLATE
        from .tokenizer import write_tokenizer
        write_tokenizer(os.path.join(path, "tekken.json"), output, chat_template = CHAT_TEMPLATE)
    return output


def _released_folder(name, files, **hub):
    """Folder of a released checkpoint (its hub snapshot has at least `files`), None if `name` is not one."""
    if os.path.isdir(str(name)):
        return str(name) if is_released_dir(name) else None
    from huggingface_hub import hf_hub_download, snapshot_download

    try:
        params = hf_hub_download(name, "params.json", **hub)
    except Exception:
        return None
    try:
        hf_hub_download(name, "config.json", **hub)
        return None
    except Exception:
        pass
    if not is_released_dir(os.path.dirname(params)):
        return None
    return snapshot_download(name, allow_patterns = files, **hub)


def _cache_root():
    from huggingface_hub.constants import HF_HOME
    return os.environ.get("UNSLOTH_NEMOCHONK_CACHE") or os.path.join(HF_HOME, "unsloth_nemochonk")


def _write_once(output, marker, write):
    """Fill the folder `output` with write(folder), unless its `marker` file exists; safe with several processes."""
    if os.path.isfile(os.path.join(output, marker)):
        return output
    root = os.path.dirname(output)
    os.makedirs(root, exist_ok = True)
    partial = tempfile.mkdtemp(prefix = "partial-", dir = root)
    try:
        write(partial)
        try:
            os.replace(partial, output)
        except OSError:
            if not os.path.isfile(os.path.join(output, marker)):
                raise
    finally:
        shutil.rmtree(partial, ignore_errors = True)
    return output


def ensure_tokenizer(name, **hub):
    """`name` unchanged unless it is a released checkpoint: then a folder with its tokenizer. Needs only tekken.json,
    not the weights."""
    path = _released_folder(name, ["tekken.json"], **hub)
    tekken = os.path.join(path or "", "tekken.json")
    if path is None or not os.path.isfile(tekken):
        return name
    from .chat_template import CHAT_TEMPLATE
    from .tokenizer import write_tokenizer

    with open(tekken, "rb") as f:
        stamp = hashlib.sha256(f.read()).hexdigest()[:16]
    return _write_once(
        os.path.join(_cache_root(), f"v1-tokenizer-{stamp}"),
        "tokenizer_config.json",
        lambda folder: write_tokenizer(tekken, folder, chat_template = CHAT_TEMPLATE),
    )


def dense_expert_stacks(name, **hub):
    """Expert stacks a checkpoint holds as plain tensors: a merged expert LoRA is no longer MXFP4, while stacks without
    one stay packed. Read from the tensor names, so it holds whatever wrote the save."""
    from safetensors import safe_open
    from transformers.utils import cached_file

    folder, keys = str(name), []
    if os.path.isdir(folder):
        for file in sorted(os.listdir(folder)):
            if file.startswith("model") and file.endswith(".safetensors"):
                with safe_open(os.path.join(folder, file), "pt") as f:
                    keys.extend(f.keys())
    else:
        found = dict(_raise_exceptions_for_missing_entries = False, **hub)
        index = cached_file(folder, "model.safetensors.index.json", **found)
        if index is not None:
            with open(index, encoding = "utf-8") as f:
                keys.extend(json.load(f)["weight_map"])
        else:
            single = cached_file(folder, "model.safetensors", **found)
            if single is not None:
                with safe_open(single, "pt") as f:
                    keys.extend(f.keys())
    return sorted(k for k in keys if k.endswith((".experts.gate_up_proj", ".experts.down_proj")))


def ensure_converted(name, **hub):
    """`name` unchanged unless it is a released checkpoint: then its converted copy, written once and reused."""
    path = _released_folder(name, ["*.json", "consolidated*.safetensors", "*.jinja"], **hub)
    if path is None:
        return name
    stamp, need = hashlib.sha256(), 0
    for file in sorted(os.listdir(path)):
        if file == "params.json" or file.startswith("consolidated"):
            stat = os.stat(os.path.join(path, file))
            stamp.update(f"{file}:{stat.st_size}:{stat.st_mtime_ns};".encode())
            need += stat.st_size
    root = _cache_root()
    output = os.path.join(root, f"v1-{stamp.hexdigest()[:16]}")

    def write(folder):
        free = shutil.disk_usage(root).free
        if free < need:
            raise RuntimeError(
                f"Unsloth: converting the NemoChonk checkpoint needs {need / 1e9:.0f} GB in {root}, {free / 1e9:.0f} GB "
                "are free. Set UNSLOTH_NEMOCHONK_CACHE to a folder on a larger disk."
            )
        print(f"Unsloth: converting the NemoChonk checkpoint once to {output}")
        source = os.path.abspath(path) if os.path.isdir(str(name)) else str(name)
        convert_checkpoint(path, folder, source = source)

    return _write_once(output, "config.json", write)
