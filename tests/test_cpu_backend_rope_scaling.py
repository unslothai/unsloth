# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The CPU backend's FastLanguageModel.from_pretrained gives RoPE models the GPU loader's RoPE config.

Before, the CPU route handed a caller's rope_scaling to transformers as is: on transformers 5 a legacy
{"type": "linear", ...} raised KeyError: 'rope_type' and a dict without rope_theta dropped the base (NoneType ** Tensor).
A max_seq_length past the checkpoint's window kept the default RoPE, where the GPU loader applies linear scaling.
Both routes now share unsloth/models/_rope_scaling.py; the expected values below are the GPU branch's kwargs
(FastLlamaModel.from_pretrained) applied to the same checkpoint."""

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
_HELPERS = (
    "_get_rope_theta",
    "_rope_scaling_as_dict",
    "_user_rope_scaling",
    "_extended_rope_scaling",
)
THETA = 50000.0

# name -> (checkpoint rope_scaling, caller rope_scaling, max_seq_length); checkpoints hold 512 positions.
CASES = {
    "legacy_type": (None, {"type": "linear", "factor": 4.0}, 256),
    "no_theta": (None, {"rope_type": "linear", "factor": 4.0}, 256),
    "legacy_type_long": (None, {"type": "linear", "factor": 4.0}, 2048),
    "yarn_no_window": (None, {"rope_type": "yarn", "factor": 4.0}, 2048),
    "auto": (None, None, 2048),
    "auto_on_linear_checkpoint": ({"rope_type": "linear", "factor": 2.0}, None, 2048),
    "auto_keeps_llama3": (
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 64,
        },
        None,
        2048,
    ),
    "within_window": (None, None, 256),
}


def _rope_module():
    spec = importlib.util.spec_from_file_location(
        "_crs_rope_scaling", _ROOT / "unsloth" / "models" / "_rope_scaling.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _llama_config(checkpoint_scaling):
    from transformers import LlamaConfig

    kwargs = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 512,
        rope_theta = THETA,
        tie_word_embeddings = False,
    )
    if checkpoint_scaling is not None:
        kwargs["rope_scaling"] = dict(checkpoint_scaling, rope_theta = THETA)
    return LlamaConfig(**kwargs)


def _key(config):
    """(rope_type, factor, original_max_position_embeddings, rope_theta, max_position_embeddings) of a config."""
    params = dict(
        getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    )
    theta = params.get("rope_theta", getattr(config, "rope_theta", None))
    rope_type = params.get("rope_type") or params.get("type")
    return [
        None if rope_type == "default" else rope_type,
        params.get("factor"),
        params.get("original_max_position_embeddings"),
        theta,
        config.max_position_embeddings,
    ]


def _gpu_route_kwargs(rope, config, rope_scaling, max_seq_length):
    """FastLlamaModel.from_pretrained's RoPE kwargs (checked against its source below)."""
    model_max_seq_length = config.max_position_embeddings
    kwargs = {}
    if rope_scaling is not None:
        kwargs["rope_scaling"] = rope._user_rope_scaling(config, rope_scaling)
    elif max_seq_length > model_max_seq_length:
        linear_scaling, _ = rope._extended_rope_scaling(
            config, max_seq_length / model_max_seq_length
        )
        if linear_scaling is not None:
            kwargs["rope_scaling"] = linear_scaling
    kwargs["max_position_embeddings"] = max(max_seq_length, model_max_seq_length)
    return kwargs


def _expected(rope, tmp_path):
    """Per case, the config the GPU loader builds: from_pretrained(checkpoint, **its RoPE kwargs)."""
    from transformers import AutoConfig

    out = {}
    for name, (checkpoint_scaling, rope_scaling, max_seq_length) in CASES.items():
        path = tmp_path / f"cfg_{name}"
        _llama_config(checkpoint_scaling).save_pretrained(path)
        config = AutoConfig.from_pretrained(path)
        gpu = AutoConfig.from_pretrained(
            path, **_gpu_route_kwargs(rope, config, rope_scaling, max_seq_length)
        )
        cpu = AutoConfig.from_pretrained(
            path, **rope.load_rope_overrides(config, rope_scaling, max_seq_length)
        )
        out[name] = (_key(gpu), _key(cpu))
    return out


def test_gpu_loader_uses_the_shared_rope_helpers():
    """llama.py defines none of the helpers and its RoPE branch calls them as _gpu_route_kwargs does."""
    source = (_ROOT / "unsloth" / "models" / "llama.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert not defined & set(_HELPERS)
    imported = {
        a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module == "_rope_scaling"
        for a in n.names
    }
    assert set(_HELPERS) <= imported
    for call in (
        "_user_rope_scaling(model_config, rope_scaling)",
        "_extended_rope_scaling(model_config, factor, gguf_native_type)",
        "factor = max_seq_length / model_max_seq_length",
        "max_position_embeddings = max(max_seq_length, model_max_seq_length)",
    ):
        # Whitespace-blind: the formatter wraps a call that grows past the line length.
        assert "".join(call.split()) in "".join(source.split()), call


def test_rope_module_is_loadable_by_file_without_torch():
    tree = ast.parse(
        (_ROOT / "unsloth" / "models" / "_rope_scaling.py").read_text(encoding = "utf-8")
    )
    modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(m.split(".")[0] in ("torch", "unsloth", "") for m in modules), modules


def test_cpu_overrides_match_the_gpu_loader_config(tmp_path):
    pytest.importorskip("transformers")
    for name, (gpu, cpu) in _expected(_rope_module(), tmp_path).items():
        assert cpu == gpu, (name, cpu, gpu)


def test_non_rope_models_get_no_automatic_scaling():
    transformers = pytest.importorskip("transformers")
    rope = _rope_module()
    for config in (transformers.GPT2Config(), transformers.OPTConfig()):
        assert rope.load_rope_overrides(config, None, 1 << 16) == {}


_PROBE = r"""
import json, sys
import torch
root, cases = sys.argv[1], json.loads(sys.argv[2])
import unsloth
from unsloth import FastLanguageModel
result = {"device_type": unsloth.DEVICE_TYPE}
for name, (rope_scaling, max_seq_length) in cases.items():
    kw = {} if rope_scaling is None else {"rope_scaling": rope_scaling}
    try:
        model, tok = FastLanguageModel.from_pretrained(f"{root}/{name}", max_seq_length = max_seq_length,
                                                       dtype = torch.float32, load_in_4bit = False, **kw)
        c = model.config
        params = dict(getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {})
        rope_type = params.get("rope_type") or params.get("type")
        inv = [b for n, b in model.named_buffers() if n.endswith("inv_freq")][0]
        ids = torch.arange(5, 21).unsqueeze(0)
        loss = model(input_ids = ids, labels = ids).loss
        result[name] = dict(ok = True, key = [None if rope_type == "default" else rope_type, params.get("factor"),
                                              params.get("original_max_position_embeddings"),
                                              params.get("rope_theta", getattr(c, "rope_theta", None)),
                                              c.max_position_embeddings],
                            inv_freq = inv.float().tolist(), loss = float(loss))
    except Exception as error:
        result[name] = dict(ok = False, error = f"{type(error).__name__}: {error}"[:300])
print("PROBE " + json.dumps(result))
"""


def _tiny_checkpoints(root):
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    )
    for name, (checkpoint_scaling, _, _) in CASES.items():
        torch.manual_seed(0)
        LlamaForCausalLM(_llama_config(checkpoint_scaling)).save_pretrained(root / name)
        tok.save_pretrained(root / name)


def test_cpu_from_pretrained_matches_the_gpu_loader_config(tmp_path):
    pytest.importorskip("transformers")
    expected = _expected(_rope_module(), tmp_path)
    _tiny_checkpoints(tmp_path)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    cases = {
        name: [rope_scaling, max_seq_length]
        for name, (_, rope_scaling, max_seq_length) in CASES.items()
    }
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), json.dumps(cases)],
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
    failures = {}
    for name, got in probe.items():
        if not got["ok"] or got["key"] != expected[name][0]:
            failures[name] = (got.get("error") or got["key"], expected[name][0])
    assert not failures, failures
    # Linear scaling divides every inverse frequency by its factor; within the window the default RoPE stays.
    base = probe["within_window"]["inv_freq"]
    for name in ("legacy_type", "no_theta", "legacy_type_long", "auto"):
        assert probe[name]["inv_freq"] == pytest.approx([f / 4.0 for f in base], rel = 1e-6), name
    # A linear checkpoint with a short unscaled window (512 / 2) counts as trained on 1024 tokens: 2 * 4 * 512 / 1024.
    assert probe["auto_on_linear_checkpoint"]["key"][1] == 4.0
    assert probe["auto_on_linear_checkpoint"]["inv_freq"] == pytest.approx(
        [f / 4.0 for f in base], rel = 1e-6
    )


def test_only_the_fastllamamodel_family_gets_automatic_scaling():
    # GPU FastModel keeps these checkpoints' RoPE past the window; a flat linear dict would make Phi-3's longrope
    # config refuse to build and, on transformers 5, drop Gemma 3's per-layer-type rope_theta.
    import transformers

    rope = _rope_module()
    longrope = {"type": "longrope", "short_factor": [1.0] * 4, "long_factor": [2.0] * 4}
    configs = [
        transformers.Phi3Config(
            hidden_size = 32,
            num_attention_heads = 4,
            max_position_embeddings = 512,
            original_max_position_embeddings = 256,
            rope_scaling = longrope,
        ),
        transformers.Qwen3MoeConfig(max_position_embeddings = 512),
        transformers.Gemma3TextConfig(max_position_embeddings = 512),
    ]
    for config in configs:
        assert rope.load_rope_overrides(config, None, 2048) == {}, config.model_type
    llama = transformers.LlamaConfig(max_position_embeddings = 512)
    assert rope.load_rope_overrides(llama, None, 2048)["max_position_embeddings"] == 2048
    gemma3 = transformers.Gemma3TextConfig(max_position_embeddings = 512)
    if (
        isinstance(getattr(gemma3, "rope_parameters", None), dict)
        and "full_attention" in gemma3.rope_parameters
    ):
        # A caller's flat dict goes to full attention; sliding attention keeps its own RoPE.
        caller = {"rope_type": "linear", "factor": 4.0}
        applied = rope.load_rope_overrides(gemma3, caller, 256)["rope_scaling"]
        assert applied["sliding_attention"] == gemma3.rope_parameters["sliding_attention"]
        assert applied["full_attention"]["rope_type"] == "linear"
