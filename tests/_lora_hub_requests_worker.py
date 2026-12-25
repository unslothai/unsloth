# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Loads LoRAs from a fake Hub (tests/_shared/fake_hub.py) and prints what each load asked and read, as JSON. Its own
process: HF_ENDPOINT and the cache folder are read when huggingface_hub is imported."""

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _shared.fake_hub import FakeHub  # noqa: E402

HUB = FakeHub()
HOME = tempfile.mkdtemp()
for key in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TRANSFORMERS_CACHE"):
    os.environ.pop(key, None)
os.environ.update(
    HF_ENDPOINT = HUB.endpoint,
    HF_HOME = HOME,
    HF_HUB_CACHE = f"{HOME}/hub",
    HUGGINGFACE_HUB_CACHE = f"{HOME}/hub",
    HF_HUB_DISABLE_XET = "1",
    UNSLOTH_DISABLE_STATISTICS = "1",
)

import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()

import unsloth  # noqa: E402,F401
import huggingface_hub  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import peft  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from unsloth.models import loader, vision  # noqa: E402

assert huggingface_hub.constants.HF_HUB_CACHE.startswith(HOME)

CONFIG = transformers.LlamaConfig(
    vocab_size = 32,
    hidden_size = 16,
    intermediate_size = 16,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 2,
)
BASE = f"{HOME}/base"
CONFIG.save_pretrained(BASE)


class Loaded(BaseException):
    pass


def base_model(*args, **kwargs):
    return transformers.LlamaForCausalLM(CONFIG), None


def loaded(model):
    raise Loaded(model)


# The base's weights and the patches after the adapter are not under test.
loader.FastLlamaModel.from_pretrained = staticmethod(base_model)
loader.FastLlamaModel.patch_peft_model = staticmethod(lambda model, *args, **kwargs: model)
loader.FastBaseModel.from_pretrained = staticmethod(base_model)
loader.FastBaseModel.post_patch_model = staticmethod(lambda model, *args, **kwargs: model)
vision._lift_endpoint_hooks_onto_adapters = loaded
for module in (peft.peft_model, peft.utils.save_and_load):
    module.infer_device = lambda: "cpu"  # the spoof claims a card


def adapter_files(value):
    model = get_peft_model(
        transformers.LlamaForCausalLM(CONFIG),
        LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM"),
    )
    model.peft_config["default"].base_model_name_or_path = BASE
    for name, param in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.constant_(param, value)
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}


def load(cls, name, **kwargs):
    """{"value": the LoRA weight that was loaded, or "error": text, "requests": [...], "tokens": [...]}"""
    HUB.take()
    out = {}
    try:
        cls.from_pretrained(
            name, max_seq_length = 32, dtype = torch.float32, load_in_4bit = False, **kwargs
        )
    except Loaded as done:
        weights = {
            p.flatten()[0].item() for n, p in done.args[0].named_parameters() if "lora_" in n
        }
        out["value"] = weights.pop() if len(weights) == 1 else sorted(weights)
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
        out["trace"] = traceback.format_exc()[-1500:]
    out["tokens"] = sorted({str(request[2]) for request in HUB.requests})
    out["requests"] = HUB.take()
    return out


def scenarios(cls, repo):
    out = {}
    first = HUB.commit(repo, adapter_files(1.0))
    out["cold"] = load(cls, repo)
    out["again"] = load(cls, repo)
    second = HUB.commit(repo, adapter_files(2.0))
    out["changed"] = load(cls, repo)
    out["old commit"] = load(cls, repo, revision = first)
    HUB.commit(repo, adapter_files(3.0), ref = "v3")
    out["branch"] = load(cls, repo, revision = "v3")
    out["main after branch"] = load(cls, repo)
    out["unknown revision"] = load(cls, repo, revision = "nope")

    own = f"{HOME}/own_{cls.__name__}"
    HUB.repos[repo]["refs"]["main"] = first
    out["cache_dir"] = load(cls, repo, cache_dir = own)
    HUB.repos[repo]["refs"]["main"] = second
    out["cache_dir changed"] = load(cls, repo, cache_dir = own)
    out["cache_dir local_files_only"] = load(cls, repo, cache_dir = own, local_files_only = True)
    out["local_files_only"] = load(cls, repo, local_files_only = True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    huggingface_hub.constants.HF_HUB_OFFLINE = True
    out["offline"] = load(cls, repo)
    del os.environ["HF_HUB_OFFLINE"]
    huggingface_hub.constants.HF_HUB_OFFLINE = False

    HUB.api = False
    HUB.commit(repo, adapter_files(4.0))
    out["no api"] = load(cls, repo)
    out["no api again"] = load(cls, repo)
    HUB.api = True

    private = f"{repo}-private"
    HUB.commit(private, adapter_files(5.0), token = "hf_owner")
    out["private"] = load(cls, private, token = "hf_owner")
    out["private again"] = load(cls, private, token = "hf_owner")
    out["private, other token"] = load(cls, private, token = "hf_other")
    HUB.repos[repo]["gated"] = True
    out["gated"] = load(cls, repo)
    HUB.repos[repo]["gated"] = False
    del HUB.repos[repo]
    out["deleted"] = load(cls, repo)

    pickled = adapter_files(6.0)
    from safetensors.torch import load as from_bytes

    with tempfile.NamedTemporaryFile(suffix = ".bin", delete = False) as file:
        torch.save(from_bytes(pickled.pop("adapter_model.safetensors")), file)
    HUB.commit(f"{repo}-bin", {**pickled, "adapter_model.bin": Path(file.name).read_bytes()})
    out["bin only"] = load(cls, f"{repo}-bin")
    del pickled["adapter_config.json"]
    HUB.commit(f"{repo}-empty", pickled)
    out["no adapter_config"] = load(cls, f"{repo}-empty")
    return out


if __name__ == "__main__":
    result = {
        cls.__name__: scenarios(cls, f"org/lora-{cls.__name__.lower()}")
        for cls in (unsloth.FastLanguageModel, unsloth.FastModel)
    }
    print("RESULT " + json.dumps(result))
