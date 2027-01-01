# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import logging
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _shared.fake_hub import hub_for_this_process  # noqa: E402

HUB, HOME = hub_for_this_process()

import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()

from unsloth import FastLanguageModel  # noqa: E402
import huggingface_hub  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors.torch import save  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402


class CudaIsHostMemory(TorchFunctionMode):
    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = dict(kwargs or {})

        def host(value):
            return "cpu" if str(value).startswith("cuda") or type(value) is int else value

        if kwargs.get("device") is not None:
            kwargs["device"] = host(kwargs["device"])
        if func in (torch.Tensor.cuda, torch.Tensor.pin_memory):
            return args[0]
        if func is torch.Tensor.to:
            args = (args[0], *(a if isinstance(a, torch.Tensor) else host(a) for a in args[1:]))
        return func(*args, **kwargs)


CONFIG = transformers.LlamaConfig(
    vocab_size = 100_010,
    hidden_size = 8,
    intermediate_size = 8,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    bos_token_id = 1,
    eos_token_id = 2,
)


def tokenizer_json():
    """More than 100,000 tokens and a BOS: transformers then looks up the repo's tags, and Unsloth loads it twice."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"w{i}": i for i in range(3, 100_010)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single = "<s> $A", special_tokens = [("<s>", 1)]
    )
    return tokenizer.to_str().encode()


TOKENIZER = {
    "tokenizer.json": tokenizer_json(),
    "tokenizer_config.json": json.dumps(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<unk>",
        }
    ).encode(),
}
SHAPES = transformers.LlamaForCausalLM(CONFIG).state_dict()


def model_files(value):
    weights = {name: torch.full(tuple(t.shape), value) for name, t in SHAPES.items()}
    return {
        **TOKENIZER,
        "README.md": b"x",
        "config.json": json.dumps(
            {**CONFIG.to_dict(), "architectures": ["LlamaForCausalLM"]}
        ).encode(),
        "chat_template.jinja": f"template {value}".encode(),
        "model.safetensors": save(weights, {"format": "pt"}),
    }


def remote_code_files(value):
    files = model_files(value)
    config = json.loads(files["config.json"])
    config["auto_map"] = {
        "AutoConfig": "configuration_tiny.TinyConfig",
        "AutoModelForCausalLM": "modeling_tiny.TinyForCausalLM",
    }
    return {
        **files,
        "config.json": json.dumps(config).encode(),
        "configuration_tiny.py": b"from transformers import LlamaConfig\n"
        b"class TinyConfig(LlamaConfig):\n    pass\n",
        "modeling_tiny.py": b"from transformers import LlamaForCausalLM\n"
        b"from .configuration_tiny import TinyConfig\n"
        b"class TinyForCausalLM(LlamaForCausalLM):\n    config_class = TinyConfig\n"
        + f"    code = {value}\n".encode(),
    }


class Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.texts = []

    def emit(self, record):
        self.texts.append(record.getMessage())


WARNINGS = Warnings()
logging.getLogger("transformers").addHandler(WARNINGS)


def load(name = "org/model", **kwargs):
    HUB.take()
    WARNINGS.texts.clear()
    out = {}
    try:
        with CudaIsHostMemory():
            model, tokenizer = FastLanguageModel.from_pretrained(
                name,
                max_seq_length = 32,
                dtype = torch.float32,
                load_in_4bit = False,
                device_map = {"": "cpu"},
                **kwargs,
            )
        out["value"] = model.model.norm.weight[0].item()
        out["code"] = getattr(type(model), "code", None)
        out["template"] = tokenizer.chat_template
        out["ids"] = tokenizer("w5 w99999 nope").input_ids
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
        out["trace"] = traceback.format_exc()[-1500:]
    out["tokens"] = sorted({str(request[2]) for request in HUB.requests})
    out["requests"] = HUB.take()
    out["new code"] = any("New version" in t or "new version" in t for t in WARNINGS.texts)
    return out


def scenarios():
    out = {}
    first = HUB.commit("org/model", model_files(1.0))
    out["cold"] = load()
    out["again"] = load()
    second = HUB.commit("org/model", model_files(2.0))
    out["changed"] = load()
    out["old commit"] = load(revision = first)
    HUB.commit("org/model", model_files(3.0), ref = "v3")
    out["branch"] = load(revision = "v3")
    out["branch again"] = load(revision = "v3")
    out["main after branch"] = load()
    out["unknown revision"] = load(revision = "nope")

    own = f"{HOME}/own"
    HUB.repos["org/model"]["refs"]["main"] = first
    out["cache_dir"] = load(cache_dir = own)
    HUB.repos["org/model"]["refs"]["main"] = second
    out["cache_dir changed"] = load(cache_dir = own)
    out["cache_dir local_files_only"] = load(cache_dir = own, local_files_only = True)
    out["local_files_only"] = load(local_files_only = True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    huggingface_hub.constants.HF_HUB_OFFLINE = True
    out["offline"] = load()
    del os.environ["HF_HUB_OFFLINE"]
    huggingface_hub.constants.HF_HUB_OFFLINE = False

    HUB.api = False
    out["no api"] = load()
    HUB.api = True
    HUB.commit("org/private", model_files(5.0), token = "hf_owner")
    out["private"] = load("org/private", token = "hf_owner")
    out["private again"] = load("org/private", token = "hf_owner")
    out["private, other token"] = load("org/private", token = "hf_other")
    HUB.repos["org/model"]["gated"] = True
    out["gated"] = load()
    HUB.commit("org/gated", model_files(6.0), gated = True)
    out["gated, not cached"] = load("org/gated")
    HUB.commit("org/closed", model_files(6.0))
    load("org/closed")
    HUB.commit("org/closed", model_files(6.5), gated = True)
    out["gated since, newer commit"] = load("org/closed")
    HUB.repos["org/model"]["gated"] = False

    templates = {"additional_chat_templates/tools.jinja": b"tools"}
    HUB.commit("org/templates", {**model_files(7.0), **templates})
    out["more templates"] = load("org/templates")
    out["more templates again"] = load("org/templates")
    many = {f"extra/{i}.txt": b"" for i in range(1000)}
    HUB.commit("org/many", {**model_files(8.0), **templates, **many})
    out["1000 files"] = load("org/many")
    HUB.commit("org/code", remote_code_files(9.0))
    out["remote code"] = load("org/code", trust_remote_code = True)
    out["remote code again"] = load("org/code", trust_remote_code = True)
    HUB.commit("org/code", remote_code_files(10.0))
    out["remote code changed"] = load("org/code", trust_remote_code = True)
    load(trust_remote_code = True)
    out["trusted, no code"] = load(trust_remote_code = True)
    del HUB.repos["org/model"]
    out["deleted"] = load()
    out["never existed"] = load("org/nothing")
    return out


if __name__ == "__main__":
    print("RESULT " + json.dumps({"FastLanguageModel": scenarios()}))
