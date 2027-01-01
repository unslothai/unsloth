# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads checkpoint-1 of a training run from a folder and from a Hub that has never been asked before."""

import json
import tempfile
import traceback
from pathlib import Path

from _model_hub_requests_worker import CONFIG, HOME, HUB, CudaIsHostMemory, model_files

import peft
import torch
import transformers
from safetensors.torch import save

import unsloth
from unsloth.models import llama, vision

SUB = "checkpoint-1"
WIDE = transformers.LlamaConfig(**{**CONFIG.to_dict(), "hidden_size": 16, "head_dim": 8})
WEIGHTS = ("config.json", "model.safetensors")


def wide_model():
    with CudaIsHostMemory():
        return transformers.LlamaForCausalLM(WIDE)


def checkpoint(tokenizer = True):
    weights = {
        name: torch.full(tuple(t.shape), 2.0) for name, t in wide_model().state_dict().items()
    }
    files = {
        **model_files(2.0),
        "config.json": json.dumps(
            {**WIDE.to_dict(), "architectures": ["LlamaForCausalLM"]}
        ).encode(),
        "model.safetensors": save(weights, {"format": "pt"}),
    }
    return {f"{SUB}/{name}": data for name, data in files.items() if tokenizer or name in WEIGHTS}


def adapter(base):
    with CudaIsHostMemory(), tempfile.TemporaryDirectory() as folder:
        model = peft.get_peft_model(
            wide_model(), peft.LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
        )
        model.peft_config["default"].base_model_name_or_path = base
        model.save_pretrained(folder)
        return {path.name: path.read_bytes() for path in Path(folder).glob("adapter_*")}


def whisper():
    """The run has the processor, the checkpoint only the tokenizer."""
    config = transformers.WhisperConfig(
        vocab_size = 8,
        d_model = 8,
        encoder_layers = 1,
        decoder_layers = 1,
        encoder_attention_heads = 2,
        decoder_attention_heads = 2,
        encoder_ffn_dim = 8,
        decoder_ffn_dim = 8,
        **{f"{name}_token_id": 1 for name in ("pad", "bos", "eos", "decoder_start")},
    )
    vocab = {"a": 0, "<|endoftext|>": 1, "<|startoftranscript|>": 2, "<|notimestamps|>": 3}
    tokenizer = {
        "vocab.json": json.dumps(vocab).encode(),
        "merges.txt": b"#version: 0.2\n",
        "tokenizer_config.json": b'{"tokenizer_class": "WhisperTokenizer"}',
    }
    with CudaIsHostMemory(), tempfile.TemporaryDirectory() as folder:
        transformers.WhisperForConditionalGeneration(config).save_pretrained(folder)
        transformers.WhisperFeatureExtractor().save_pretrained(folder)
        files = {path.name: path.read_bytes() for path in Path(folder).iterdir()} | tokenizer
    own = {f"{SUB}/{name}": data for name, data in files.items() if "processor" not in name}
    HUB.commit("org/whisper", {**files, **own})
    try:
        with CudaIsHostMemory():
            _, processor = unsloth.FastModel.from_pretrained(
                "org/whisper",
                subfolder = SUB,
                dtype = torch.float32,
                load_in_4bit = False,
                device_map = {"": "cpu"},
                auto_model = transformers.WhisperForConditionalGeneration,
            )
    except Exception:
        return traceback.format_exc()[-1500:]
    return type(processor).__name__


def load(entry, name, **kwargs):
    try:
        with CudaIsHostMemory():
            model, tokenizer = getattr(unsloth, entry).from_pretrained(
                name,
                max_seq_length = 32,
                dtype = torch.float32,
                load_in_4bit = False,
                device_map = {"": "cpu"},
                **{"subfolder": SUB, **kwargs},
            )
            saved = tempfile.mkdtemp()
            tokenizer.save_pretrained(saved)
    except Exception:
        return traceback.format_exc()[-1500:]
    leaks = [path.name for path in Path(saved).iterdir() if HOME.encode() in path.read_bytes()]
    return [model.config.hidden_size, tokenizer.chat_template, model.config._name_or_path, leaks]


def scenarios(entry):
    root, own = model_files(1.0), checkpoint()
    repos = {
        "both": {**root, **own},
        "only": own,
        "no_tokenizer": {**root, **checkpoint(tokenizer = False)},
        "not_prefetched": {**root, **own},
    }
    names = {repo: f"{entry}/{repo}".lower() for repo in repos}
    for repo, files in repos.items():
        HUB.commit(names[repo], files)
    folder = Path(HOME) / entry
    for name, data in repos["both"].items():
        (folder / name).parent.mkdir(parents = True, exist_ok = True)
        (folder / name).write_bytes(data)
    out = {repo: load(entry, names[repo]) for repo in ("both", "only", "no_tokenizer")}
    out["root"] = load(entry, names["both"], subfolder = "")
    out["passed"] = load(entry, names["both"], tokenizer_name = names["both"])
    out["folder"] = load(entry, str(folder))
    out["folder passed"] = load(entry, str(folder), tokenizer_name = str(folder))
    out["cached"] = load(entry, names["both"], local_files_only = True)
    for base in ("both", "only"):
        HUB.commit(f"{names[base]}-lora", adapter(names[base]))
        out[f"lora on {base}"] = load(entry, f"{names[base]}-lora")
    kept = llama.maybe_prefetch_hf_snapshot
    llama.maybe_prefetch_hf_snapshot = vision.maybe_prefetch_hf_snapshot = lambda *a, **k: False
    out["not_prefetched"] = load(entry, names["not_prefetched"])
    llama.maybe_prefetch_hf_snapshot = vision.maybe_prefetch_hf_snapshot = kept
    return out


if __name__ == "__main__":
    for module in (peft.peft_model, peft.utils.save_and_load):
        module.infer_device = lambda: "cpu"  # the spoof claims a card
    loads = {entry: scenarios(entry) for entry in ("FastLanguageModel", "FastModel")}
    print("RESULT " + json.dumps({**loads, "whisper": whisper()}))
