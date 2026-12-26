# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default sampling per model name, against the values on the makers' model cards."""

import json
import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))

from utils.inference import inference_config as ic

# model: temperature, top_p, top_k, min_p
MAKER = {
    "unsloth/GLM-4.6V-Flash-GGUF": (0.8, 0.6, 2, 0.01),
    "unsloth/GLM-4.6V-GGUF": (0.8, 0.6, 2, 0.01),
    "unsloth/GLM-4.1V-9B-Thinking-GGUF": (0.8, 0.6, 2, 0.01),
    "unsloth/GLM-4.7-Flash": (1.0, 0.95, -1, 0.01),
    "unsloth/GLM-4.7-Flash-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF": (0.6, 0.95, 20, 0.0),
    "unsloth/Qwen3-Coder-Next-GGUF": (1.0, 0.95, 40, 0.0),
    "unsloth/Qwen3-VL-2B-Thinking-1M-GGUF": (1.0, 0.95, 20, 0.0),
    "unsloth/Qwen3-VL-30B-A3B-Thinking-GGUF": (0.8, 0.95, 20, 0.0),
    "unsloth/Qwen3-4B-Instruct-2507-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-30B-A3B-Instruct-2507": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen2.5-Coder-14B-Instruct": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF": (0.6, 0.9, -1, 0.01),
    "unsloth/Phi-4-reasoning-plus-GGUF": (0.8, 0.95, 50, 0.0),
    "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF": (0.15, 0.95, -1, 0.01),
    "unsloth/Mistral-Nemo-Instruct-2407-GGUF": (0.3, 0.95, -1, 0.01),
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": (1.0, 1.0, -1, 0.005),
    "unsloth/Mistral-Small-4-119B-2603-GGUF": (0.7, 0.95, -1, 0.01),
    "unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF": (0.05, 0.95, -1, 0.01),
    "unsloth/Mistral-Large-4-1T-A52B-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Ministral-3-3B-Instruct-2512": (0.05, 0.95, -1, 0.01),
    "unsloth/Ministral-3-8B-Instruct-2512-GGUF": (0.05, 0.95, -1, 0.01),
    "unsloth/Ministral-3-8B-Reasoning-2512-GGUF": (0.7, 0.95, -1, 0.01),
    "unsloth/Ministral-3-14B-Reasoning-2512-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V3-0324-GGUF": (0.3, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V3.2-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/NVIDIA-Nemotron-Nano-9B-v2-GGUF": (0.6, 0.95, -1, 0.01),
    "nvidia/NVIDIA-Nemotron-Nano-12B-v2": (0.6, 0.95, -1, 0.01),
    "unsloth/MiniMax-M3.1-Flash-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Kimi-K2.7-Code-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Kimi-K2.5-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Kimi-K2-Thinking-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/LFM2-1.2B": (0.3, 0.95, -1, 0.15),
    "unsloth/LFM2-8B-A1B-GGUF": (0.3, 0.95, -1, 0.15),
    "LiquidAI/LFM2-24B-A2B-GGUF": (0.1, 0.95, 50, 0.0),
    "LiquidAI/LFM2-VL-1.6B-GGUF": (0.1, 0.95, -1, 0.15),
    "unsloth/LFM2.5-1.2B-Instruct-GGUF": (0.1, 0.95, 50, 0.0),
    "unsloth/LFM2.5-1.2B-Thinking-GGUF": (0.05, 0.95, 50, 0.0),
    "unsloth/LFM2.5-8B-A1B-GGUF": (0.2, 0.95, 80, 0.0),
    "unsloth/LFM2.5-VL-1.6B-GGUF": (0.1, 0.95, -1, 0.15),
    "unsloth/LFM2.5-VL-3B-GGUF": (0.2, 0.95, 50, 0.0),
    "unsloth/SmolLM3-3B-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/Olmo-3.1-32B-Think-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/Falcon-H1R-7B-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/ERNIE-4.5-21B-A3B-PT-GGUF": (0.8, 0.8, -1, 0.01),
    "unsloth/ERNIE-4.5-21B-A3B-Thinking-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/ERNIE-4.5-VL-28B-A3B-PT": (0.2, 0.8, -1, 0.01),
    "baidu/ERNIE-4.5-VL-28B-A3B-Thinking": (0.6, 0.95, -1, 0.01),
    "unsloth/Seed-OSS-36B-Instruct-GGUF": (1.1, 0.95, -1, 0.01),
    "unsloth/MiMo-V2.5-Pro-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/MiMo-V2-Flash-GGUF": (0.8, 0.95, -1, 0.01),
    "unsloth/Laguna-S-2.1-GGUF": (1.0, 1.0, 20, 0.0),
    "poolside/Laguna-XS-2.1": (1.0, 1.0, 20, 0.0),
    "unsloth/North-Mini-Code-1.0-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Ornith-1.5-122B-GGUF": (1.0, 0.95, 20, 0.0),
    "unsloth/Ornith-1.0-9B-GGUF": (0.6, 0.95, 20, 0.0),
}

# Neighbours of the entries above whose defaults stay as they were.
UNCHANGED = {
    "unsloth/GLM-4.6-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/GLM-4.5-Air-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/GLM-5.3-Flash-GGUF": (1.0, 0.95, -1, 0.01),
    "unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-VL-8B-Instruct-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen3-8B-GGUF": (0.6, 0.95, 20, 0.0),
    "unsloth/Qwen3-235B-A22B-Thinking-2507-GGUF": (0.6, 0.95, 20, 0.0),
    "unsloth/Qwen3.8-27B-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/Qwen2.5-7B-Instruct-GGUF": (0.7, 0.8, 20, 0.0),
    "unsloth/phi-4-GGUF": (0.8, 0.95, -1, 0.0),
    "unsloth/Phi-4-mini-instruct-GGUF": (0.8, 0.95, -1, 0.0),
    "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF": (0.15, 0.95, -1, 0.01),
    "unsloth/Magistral-Small-2509-GGUF": (0.7, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V3-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V3.1-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V3.2-Exp-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/DeepSeek-R1-0528-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/DeepSeek-V4.1-Flash-1214-GGUF": (1.0, 1.0, -1, 0.0),
    "unsloth/Nemotron-3-Nano-30B-A3B-GGUF": (1.0, 1.0, -1, 0.01),
    "unsloth/MiniMax-M2.1-GGUF": (1.0, 0.95, 40, 0.01),
    "unsloth/Kimi-K2-Instruct-0905-GGUF": (0.6, 0.95, -1, 0.01),
    "unsloth/Kimi-K3-GGUF": (1.0, 0.95, -1, 0.0),
    "unsloth/SmolLM2-1.7B-Instruct-GGUF": (0.7, 0.95, -1, 0.01),
    "unsloth/Falcon-H1-7B-Instruct-GGUF": (0.7, 0.95, -1, 0.01),
    "unsloth/Mistral-Medium-3.5-128B-GGUF": (0.7, 0.95, -1, 0.01),
}


def _sampling(model_id):
    config = ic.load_inference_config(model_id)
    return tuple(config[key] for key in ("temperature", "top_p", "top_k", "min_p"))


@pytest.mark.parametrize("model_id", MAKER)
def test_defaults_match_the_model_card(model_id):
    assert _sampling(model_id) == MAKER[model_id]


@pytest.mark.parametrize("model_id", UNCHANGED)
def test_neighbours_keep_their_defaults(model_id):
    assert _sampling(model_id) == UNCHANGED[model_id]


def test_qwen2_vl_is_greedy():
    for model_id in ("unsloth/Qwen2-VL-7B-Instruct", "Qwen/Qwen2-VL-2B-Instruct"):
        assert ic.load_inference_config(model_id)["temperature"] == 0.0


def test_ornith_1_5_gets_its_presence_penalty():
    config = ic.load_inference_config("unsloth/Ornith-1.5-122B-GGUF")
    assert config["presence_penalty"] == 1.5


def test_no_pattern_hides_a_longer_one():
    path = _backend_root / "assets" / "configs" / "inference_defaults.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    patterns = data["patterns"]
    assert sorted(patterns) == sorted(data["families"])
    hidden = [
        (first, later)
        for i, first in enumerate(patterns)
        for later in patterns[i + 1 :]
        if first in later
    ]
    assert hidden == []


def test_a_local_file_gets_the_entry_of_its_name():
    path = "/data/GLM-4.6-GGUF/GLM-4.6V-Flash-UD-Q4_K_XL.gguf"
    assert _sampling(path) == MAKER["unsloth/GLM-4.6V-Flash-GGUF"]


def test_values_the_user_saved_win_over_the_new_defaults():
    from utils.model_sampling_defaults import set_model_sampling_defaults

    model = "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF"
    omitted = dict.fromkeys(ic.SAMPLING_FIELD_NAMES)
    ic._recommended_sampling.cache_clear()
    set_model_sampling_defaults(model, {"temperature": 0.7, "min_p": 0.1})
    got = ic.resolve_effective_sampling(model, omitted)
    assert (got["temperature"], got["min_p"]) == (0.7, 0.1)
    assert got["top_p"] == 0.95  # not saved, so the model's own
    set_model_sampling_defaults(model, None)
    assert ic.resolve_effective_sampling(model, omitted)["temperature"] == 0.15
