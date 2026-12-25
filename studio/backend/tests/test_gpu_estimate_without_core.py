# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sizing a training run must not import Unsloth Core into the API server, and must price as Core does.

Both run in a child: whether Core was imported is a fact of the whole process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent

_SETUP = """
import json, sys, types
sys.path[:0] = %r  # the repo root too, or Core stays out only because it is not found
from utils.hardware import hardware as hw

def namespace(value):
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
    return value
""" % [str(_BACKEND), str(_BACKEND.parent.parent)]

_START = (
    _SETUP
    + """
CARDS = int(sys.argv[1])
CONFIG = dict(hidden_size = 4096, num_hidden_layers = 32, num_attention_heads = 32, num_key_value_heads = 8,
              intermediate_size = 14336, vocab_size = 128256, model_type = sys.argv[2])
hw.get_device = lambda: hw.DeviceType.CUDA
hw._resolve_model_identifier_for_gpu_estimate = lambda name, **k: name
hw._load_config_for_gpu_estimate = lambda *a, **k: namespace(CONFIG)
hw._get_hf_safetensors_total_params = lambda *a, **k: 8_000_000_000
hw.get_visible_gpu_count = lambda: CARDS
hw.get_parent_visible_gpu_ids = lambda: list(range(CARDS))
hw.rocm_gpu_ids_without_torch_kernels = set
hw._get_parent_visible_gpu_spec = lambda: {
    "raw": None, "supports_explicit_gpu_ids": True, "numeric_ids": list(range(CARDS)), "index_kind": "physical"}
hw._smi_rows_for_cuda_ordinals = lambda ids: None
hw._mask_names_cuda_ordinals = lambda spec: False
hw._with_mig_instance_memory = lambda devices: devices
hw.get_visible_gpu_utilization = lambda: {
    "devices": [{"index": i, "vram_total_gb": 24.0, "vram_used_gb": 2.0 - i} for i in range(CARDS)]}
ids, meta = hw.prepare_gpu_selection(
    None, model_name = "unsloth/test", training_type = "LoRA/QLoRA", batch_size = 2, max_seq_length = 2048)
print("RESULT" + json.dumps(
    [ids, meta["selection_mode"], meta["attention_implementation"], "unsloth" in sys.modules]))
"""
)

_PARITY = (
    _SETUP
    + """
import contextlib, io
from transformers import AutoModel, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from utils.hardware.vram_estimation import _is_linear_attention

def model_class(model_type):
    for auto in (AutoModelForCausalLM, AutoModel):
        try:
            if CONFIG_MAPPING[model_type] in auto._model_mapping:
                return auto._model_mapping[CONFIG_MAPPING[model_type]]
        except Exception:
            pass

EAGER = {"_attn_implementation": "eager"}
CHANGES = [{}, EAGER, {"attn_implementation": "eager"}, {"head_dim": 512}, {"head_dim": 512, **EAGER},
           {"attention_dropout": 0.1}, {"head_dim": 256, "attn_logit_softcapping": 50.0}]
configs, quick = {}, {}
for name in [*CONFIG_MAPPING.keys(), "a_type_transformers_does_not_know"]:
    known = name in CONFIG_MAPPING
    try:
        base = json.loads(json.dumps(CONFIG_MAPPING[name]().to_dict(), default = str)) if known else {}
    except Exception:
        continue
    cls = model_class(name) if known else None
    for i, change in enumerate(CHANGES):
        config = namespace({**base, "model_type": name, **change})
        answer = hw._attention_impl_without_core(config, cls, registered = known)
        if answer is not None:
            configs[name, i], quick[name, i] = config, answer
assert "unsloth" not in sys.modules
import unsloth.models._utils as core
wrong = []
for core.HAS_FLASH_ATTENTION in (False, True):
    for key, config in configs.items():
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                real = hw._determine_attention_impl_for_gpu_estimate(config)
            except Exception:
                real = "eager"  # what the estimate falls back to
        if _is_linear_attention(real) != _is_linear_attention(quick[key]):
            wrong.append([*key, core.HAS_FLASH_ATTENTION, quick[key], real])
print("RESULT" + json.dumps([len(quick), sorted({name for name, _ in quick}), wrong]))
"""
)


def _run(code, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ENABLE_FLEX_ATTENTION", "UNSLOTH_COMPILE_DISABLE")
    }
    out = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = {**env, "PYTHONIOENCODING": "utf-8"},
        timeout = 900,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT")]
    assert lines, out.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT") :])


@pytest.mark.parametrize(
    "model_type, attention",
    [("llama", "sdpa"), ("gpt_oss", "flex_attention"), ("a_new_custom_model", "eager")],
)
@pytest.mark.parametrize("cards", [1, 2])
def test_auto_selection_leaves_core_out_of_the_server(cards, model_type, attention):
    pytest.importorskip("transformers.models.gpt_oss")
    ids, mode, priced_as, core_imported = _run(_START, str(cards), model_type)
    assert ids == [cards - 1]  # the card with the most free memory
    assert mode == "auto"
    assert priced_as == attention
    assert not core_imported


def test_the_answer_without_core_prices_as_core_does_for_every_model_type():
    pytest.importorskip("transformers")
    pytest.importorskip("unsloth.models._utils", exc_type = ImportError)
    count, names, wrong = _run(_PARITY)
    assert wrong == []
    assert count > 500
    assert {"llama", "qwen3", "gemma3", "gemma3_text", "gpt_oss", "mllama"} <= set(names)
    assert not {"gemma3n", "gemma3n_text", "deepseek_v4"} & set(names)  # only Core can tell


def test_the_gguf_reserve_leaves_the_zoo_out_of_the_server():
    pytest.importorskip("unsloth_zoo", exc_type = ImportError)
    found, imported = _run(
        _SETUP
        + """
from core.training import parallel_plan
reserve = parallel_plan._zoo_training_reserve()
print("RESULT" + json.dumps([reserve is not None, "unsloth_zoo" in sys.modules]))
"""
    )
    if not found:
        pytest.skip("this unsloth_zoo has no estimate_training_reserve_bytes")
    assert not imported
