# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sizing a training run must not import Unsloth Core into the API server, and must price as Core does.

Both run in a child: whether Core was imported is a fact of the whole process."""

import importlib.util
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
gpu_runs_flex = core._flex_attention_gpu_is_supported
OLD_GPU = lambda: False  # NVIDIA before Ampere, or ROCm where Triton does not run
CARDS = [(gpu_runs_flex, False), (gpu_runs_flex, True), (OLD_GPU, False), (OLD_GPU, True)]
for core._flex_attention_gpu_is_supported, core.HAS_FLASH_ATTENTION in CARDS:
    for key, config in configs.items():
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                real = hw._determine_attention_impl_for_gpu_estimate(config)
            except Exception:
                real = "eager"  # what the estimate falls back to
        if _is_linear_attention(real) != _is_linear_attention(quick[key]):
            old_gpu = core._flex_attention_gpu_is_supported is OLD_GPU
            wrong.append([*key, old_gpu, core.HAS_FLASH_ATTENTION, quick[key], real])
print("RESULT" + json.dumps([len(quick), sorted({name for name, _ in quick}), wrong]))
"""
)

_EXPERT_PARALLEL = (
    _SETUP
    + """
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from core.training import parallel_plan as pp

hw.get_device = lambda: hw.DeviceType.CUDA
hw._resolve_model_identifier_for_gpu_estimate = lambda name, **k: name
hw._load_config_for_gpu_estimate = lambda name, **k: namespace(
    json.loads(json.dumps(CONFIG_MAPPING[name]().to_dict(), default = str)))
hw._get_hf_safetensors_total_params = lambda *a, **k: None
pp._has_safetensors = lambda *a, **k: True
MODELS = [name for name in ("qwen3_moe", "gpt_oss", "mixtral", "olmoe", "deepseek_v3") if name in CONFIG_MAPPING]
LAYOUTS = [{"parallel_mode": "auto"}, {"parallel_mode": "ep"}, {"parallel_mode": "auto", "offload_layers": "auto"},
           {"parallel_mode": "custom", "parallel_spec": "ep=2"},
           {"parallel_mode": "custom", "parallel_spec": "ep=2,fsdp=1"}]

def plans():
    out = {}
    for name in MODELS:
        for four_bit in (False, True):
            facts = pp.model_facts(name, load_in_4bit = four_bit, batch_size = 1)
            need, experts = facts["required_gb"], facts["expert_gb"]
            free = need - experts / 4  # holds the model with half its experts, not whole
            host = {
                "platform": "linux", "device": "cuda", "distributed_backend": "nccl", "multi_process_reason": None,
                "gpus": [{"index": i, "name": "GPU", "total_gb": 2 * free, "free_gb": free / 0.85} for i in (0, 1)],
                "core": pp.core_axes(), "torch": (2, 9), "sm": 8, "transformers": (5, 0), "host_available_gb": 999.0}
            for i, layout in enumerate(LAYOUTS):
                try:
                    plan = pp.plan({"model_name": name, **layout}, host, facts)
                except pp.ParallelPlanError as refusal:
                    plan = str(refusal)
                out[f"{name} {four_bit} {i}"] = [facts, plan]
    return json.loads(json.dumps(out, default = str))

without_core = plans()
assert "unsloth" not in sys.modules and "unsloth_zoo" not in sys.modules
alone = pp._zoo_training_reserve()
import unsloth.models._utils
from unsloth.models.ep_native import ep_size_for
from unsloth_zoo.block_swap import estimate_training_reserve_bytes
from unsloth_zoo.device_map_planner import _lora_training_bytes
with_core = plans()
sizes = [[world, experts] for world in range(2, 17) for experts in range(2, 257)
         if pp._ep_size(world, experts) != (ep_size_for(experts, world) or world)]
reserve = []
for hidden, heads, streams in ((1024, 16, None), (4096, 32, None), (2560, 8, 4)):
    config = types.SimpleNamespace(hidden_size = hidden, vocab_size = 151936, num_attention_heads = heads,
                                   head_dim = None, hc_count = streams, hc_mult = streams)
    for length in (512, 8192, 131072):
        for batch in (1, 4):
            for flash in (False, True):
                args = dict(extra_bytes = _lora_training_bytes(10**7), flash_attention = flash)
                if (alone[1](10**7) != args["extra_bytes"] or alone[0](config, length, batch, **args)
                        != estimate_training_reserve_bytes(config, length, batch, **args)):
                    reserve.append([hidden, length, batch, flash])
changed = [key for key in without_core if without_core[key] != with_core[key]]
specs = sorted({str(plan["spec"]) for _, plan in without_core.values() if isinstance(plan, dict)})
print("RESULT" + json.dumps([len(without_core), specs, changed, sizes, reserve]))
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


def _need_core():
    if (
        os.environ.get("UNSLOTH_REQUIRE_CORE") == "1"
    ):  # Core's own CI: an import that fails is a failure
        return
    pytest.importorskip("transformers")
    pytest.importorskip("unsloth.models._utils", exc_type = ImportError)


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
    _need_core()
    count, names, wrong = _run(_PARITY)
    assert wrong == []
    assert count > 500
    assert {"llama", "qwen3", "gemma3", "gemma3_text", "gpt_oss", "mllama"} <= set(names)
    assert not {"gemma3n", "gemma3n_text", "deepseek_v4"} & set(names)  # only Core can tell


def test_expert_parallel_plans_and_sizes_stay_those_of_core():
    _need_core()
    count, specs, changed, sizes, reserve = _run(_EXPERT_PARALLEL)
    assert changed == []
    assert sizes == []
    assert reserve == []
    assert count >= 30
    assert {"ep=2", "ep=2,fsdp=1"} <= set(specs)


def test_the_gguf_reserve_leaves_the_zoo_out_of_the_server():
    if importlib.util.find_spec("unsloth_zoo") is None:  # importing it needs Unsloth
        pytest.skip(reason = "unsloth_zoo is not installed")
    found, imported = _run(
        _SETUP
        + """
from core.training import parallel_plan
reserve = parallel_plan._zoo_training_reserve()
print("RESULT" + json.dumps([reserve is not None, "unsloth_zoo" in sys.modules]))
"""
    )
    if not found and os.environ.get("UNSLOTH_REQUIRE_CORE") != "1":
        pytest.skip(reason = "this unsloth_zoo has no estimate_training_reserve_bytes")
    assert found and not imported
