# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The CPU route keeps the checkpoint's rotary layout and reads `rope_parameters`, as the GPU loaders do.

Before, on transformers 5 the CPU route's caller rope_scaling replaced the whole of rope_parameters:
StableLM lost partial_rotary_factor (KeyError), Gemma 3 lost its per-layer-type keying (KeyError) and
Qwen3.5 lost its mrope sections. A `rope_parameters=` YaRN request was not read, so automatic linear scaling
replaced it past the checkpoint's window, and with `config=` it reached the model constructor (TypeError).
FastModel's _apply_user_rope_scaling and the CPU resolver now share _caller_rope_parameters, and the CPU
route folds `rope_parameters` with the GPU loaders' _fold_rope_parameters."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
LIN = {"rope_type": "linear", "factor": 4.0}
YARN = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 64,
    "rope_theta": 1e6,
}


def _rope_module():
    spec = importlib.util.spec_from_file_location(
        "_cr2_rope_scaling", _ROOT / "unsloth" / "models" / "_rope_scaling.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_COMMON = dict(
    vocab_size = 128,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    tie_word_embeddings = False,
    bos_token_id = 3,
    eos_token_id = 2,
    pad_token_id = 1,
)


def _configs():
    """name -> config of a real architecture, built with transformers 5's rope_parameters where it has them."""
    import transformers

    out = {
        "llama": transformers.LlamaConfig(
            max_position_embeddings = 64, rope_theta = 1e6, head_dim = 32, **_COMMON
        ),
        "stablelm": transformers.StableLmConfig(
            max_position_embeddings = 256, partial_rotary_factor = 0.25, rope_theta = 1e6, **_COMMON
        ),
        "gemma3": transformers.Gemma3TextConfig(
            max_position_embeddings = 256,
            sliding_window = 16,
            head_dim = 32,
            layer_types = ["sliding_attention", "full_attention"],
            **_COMMON,
        ),
    }
    if hasattr(transformers, "Qwen3_5TextConfig"):
        out["qwen3_5"] = transformers.Qwen3_5TextConfig(
            max_position_embeddings = 256,
            layer_types = ["linear_attention", "full_attention"],
            head_dim = 32,
            linear_conv_kernel_dim = 4,
            linear_key_head_dim = 32,
            linear_value_head_dim = 32,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            rope_parameters = dict(
                mrope_interleaved = True,
                mrope_section = [2, 2, 0],
                partial_rotary_factor = 0.25,
                rope_theta = 1e7,
                rope_type = "default",
            ),
            **{**_COMMON, "num_attention_heads": 4, "num_key_value_heads": 2},
        )
    return out


def _rope_parameters(config):
    rp = getattr(config, "rope_parameters", None)
    return rp if isinstance(rp, dict) else None


def test_caller_rope_scaling_keeps_the_rotary_layout():
    pytest.importorskip("transformers")
    rope = _rope_module()
    configs = _configs()
    if _rope_parameters(configs["stablelm"]) is None:
        pytest.skip("transformers 4 keeps the layout outside rope_scaling")
    applied = rope.load_rope_overrides(configs["stablelm"], LIN, 256)["rope_scaling"]
    assert applied == {"rope_theta": 1e6, "partial_rotary_factor": 0.25, **LIN}
    gemma3 = configs["gemma3"]
    for caller in (LIN, {"full_attention": {"type": "linear", "factor": 4.0}}):
        applied = rope.load_rope_overrides(gemma3, caller, 256)["rope_scaling"]
        assert applied["sliding_attention"] == gemma3.rope_parameters["sliding_attention"]
        full = gemma3.rope_parameters["full_attention"]
        assert applied["full_attention"] == {"rope_theta": full["rope_theta"], **LIN} | (
            {"type": "linear"} if "type" in caller.get("full_attention", {}) else {}
        )
    with pytest.raises(ValueError, match = "per layer type"):
        rope.load_rope_overrides(gemma3, {"global": LIN}, 256)
    with pytest.raises(ValueError, match = "one RoPE"):
        rope.load_rope_overrides(configs["stablelm"], {"full_attention": LIN}, 256)
    if "qwen3_5" in configs:
        applied = rope.load_rope_overrides(configs["qwen3_5"], LIN, 256)["rope_scaling"]
        assert applied == {
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 2, 0],
            "mrope_interleaved": True,
            **LIN,
        }
    # The caller's own values win; the checkpoint config is not mutated.
    before = dict(_rope_parameters(configs["stablelm"]))
    applied = rope.load_rope_overrides(
        configs["stablelm"], {**LIN, "partial_rotary_factor": 0.5}, 256
    )["rope_scaling"]
    assert applied["partial_rotary_factor"] == 0.5
    assert _rope_parameters(configs["stablelm"]) == before


def test_fastmodel_and_cpu_route_share_the_rope_helpers():
    vision = ast.parse((_ROOT / "unsloth" / "models" / "vision.py").read_text(encoding = "utf-8"))
    fn = next(
        n
        for n in vision.body
        if isinstance(n, ast.FunctionDef) and n.name == "_apply_user_rope_scaling"
    )
    calls = {
        n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "_caller_rope_parameters" in calls
    loader = ast.parse((_ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8"))
    assert "_fold_rope_parameters" not in {
        n.name for n in loader.body if isinstance(n, ast.FunctionDef)
    }
    cpu = (_ROOT / "unsloth" / "_cpu_init.py").read_text(encoding = "utf-8")
    assert "._fold_rope_parameters(" in cpu


def test_fold_rope_parameters():
    rope = _rope_module()
    kwargs = {"rope_parameters": dict(YARN)}
    assert rope._fold_rope_parameters(None, kwargs) == YARN and kwargs == {}
    assert rope._fold_rope_parameters(dict(YARN), {"rope_parameters": dict(YARN)}) == YARN
    with pytest.raises(ValueError, match = "differ"):
        rope._fold_rope_parameters(dict(LIN), {"rope_parameters": dict(YARN)})


_PROBE = r"""
import json, sys
import torch
root, cases = sys.argv[1], json.loads(sys.argv[2])
import unsloth
from unsloth import FastLanguageModel
from transformers import AutoConfig
result = {"device_type": unsloth.DEVICE_TYPE}
for case, (name, kw) in cases.items():
    kw = dict(kw)
    if kw.pop("explicit_config", False):
        kw["config"] = AutoConfig.from_pretrained(f"{root}/{name}")
    try:
        model, tok = FastLanguageModel.from_pretrained(f"{root}/{name}", dtype = torch.float32,
                                                       load_in_4bit = False, **kw)
        c = model.config
        params = getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {}
        inv = {n: b.float().tolist() for n, b in model.named_buffers() if n.endswith("inv_freq")}
        ids = torch.arange(5, 21).unsqueeze(0)
        loss = model(input_ids = ids, labels = ids).loss
        result[case] = dict(ok = True, params = json.loads(json.dumps(params, default = str)), inv = inv,
                            loss = float(loss), max_pos = c.max_position_embeddings)
    except Exception as error:
        result[case] = dict(ok = False, error = f"{type(error).__name__}: {error}"[:300])
print("PROBE " + json.dumps(result))
"""


def _save(root, configs):
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    )
    for name, config in configs.items():
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(config).save_pretrained(root / name)
        tok.save_pretrained(root / name)


def _run(root, cases):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(root), json.dumps(cases)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    if probe is None:
        pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])
    if probe.pop("device_type") != "cpu":
        pytest.skip(
            reason = "UNSLOTH_FORCE_GPU_PATH with no visible GPU did not pick the CPU backend on this host"
        )
    return probe


def _same_model(got, ref):
    assert got["ok"], got["error"]
    assert ref["ok"], ref["error"]
    assert got["inv"].keys() == ref["inv"].keys()
    for key in ref["inv"]:
        assert got["inv"][key] == pytest.approx(ref["inv"][key], rel = 1e-6), key
    assert got["loss"] == pytest.approx(ref["loss"], rel = 1e-6)


def test_cpu_from_pretrained_keeps_rope_layout_and_rope_parameters(tmp_path):
    pytest.importorskip("transformers")
    configs = _configs()
    tf5 = _rope_parameters(configs["stablelm"]) is not None
    _save(tmp_path, configs)
    cases = {
        # rope_parameters past the window: YaRN as requested, not automatic linear scaling.
        "alias": ["llama", {"max_seq_length": 256, "rope_parameters": YARN}],
        "alias_config": [
            "llama",
            {"max_seq_length": 256, "rope_parameters": YARN, "explicit_config": True},
        ],
        "alias_ref": ["llama", {"max_seq_length": 256, "rope_scaling": YARN}],
        "stablelm": ["stablelm", {"max_seq_length": 256, "rope_scaling": LIN}],
        "stablelm_ref": [
            "stablelm",
            {
                "max_seq_length": 256,
                "rope_scaling": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, **LIN},
            },
        ],
    }
    if tf5:
        full = configs["gemma3"].rope_parameters
        cases["gemma3"] = ["gemma3", {"max_seq_length": 256, "rope_scaling": LIN}]
        cases["gemma3_keyed"] = [
            "gemma3",
            {
                "max_seq_length": 256,
                "rope_scaling": {"full_attention": {"type": "linear", "factor": 4.0}},
            },
        ]
        cases["gemma3_ref"] = [
            "gemma3",
            {
                "max_seq_length": 256,
                "rope_scaling": {**full, "full_attention": {**full["full_attention"], **LIN}},
            },
        ]
    if "qwen3_5" in configs:
        cases["qwen3_5"] = ["qwen3_5", {"max_seq_length": 256, "rope_scaling": LIN}]
        cases["qwen3_5_ref"] = [
            "qwen3_5",
            {"max_seq_length": 256, "rope_scaling": {**configs["qwen3_5"].rope_parameters, **LIN}},
        ]
    probe = _run(tmp_path, cases)
    for case in ("alias", "alias_config"):
        _same_model(probe[case], probe["alias_ref"])
        params = probe[case]["params"]
        assert params.get("rope_type") == "yarn" and probe[case]["max_pos"] == 256, params
    _same_model(probe["stablelm"], probe["stablelm_ref"])
    if tf5:
        _same_model(probe["gemma3"], probe["gemma3_ref"])
        _same_model(probe["gemma3_keyed"], probe["gemma3_ref"])
    if "qwen3_5" in configs:
        _same_model(probe["qwen3_5"], probe["qwen3_5_ref"])
        params = probe["qwen3_5"]["params"]
        assert params.get("mrope_section") == [2, 2, 0], params
        assert params.get("partial_rotary_factor") == 0.25, params
