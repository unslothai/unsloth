# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A config.json saved by another transformers gives the model that was saved (no unsloth import, no GPU)."""

import importlib.util
import json
import pathlib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import AutoConfig, configuration_utils  # noqa: E402

FILE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "_config_versions.py"
SMALL = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 4,
    "vocab_size": 128,
    "head_dim": 16,
}
KINDS = ["sliding_attention", "sliding_attention", "full_attention", "full_attention"]
LLAMA3 = {
    "factor": 8.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 8192,
    "rope_type": "llama3",
}
YARN = {
    "factor": 8.0,
    "original_max_position_embeddings": 8192,
    "beta_fast": 32,
    "beta_slow": 1,
    "attention_factor": 1.2,
    "rope_type": "yarn",
}


@pytest.fixture
def fixed(monkeypatch):
    base = getattr(configuration_utils, "PreTrainedConfig", None)
    base = base or configuration_utils.PretrainedConfig
    # An unsloth import in the same process has already put the fix in.
    if not getattr(base, "_unsloth_reads_other_configs", False):
        monkeypatch.setattr(base, "get_config_dict", base.__dict__["get_config_dict"])
        monkeypatch.setattr(base, "_unsloth_reads_other_configs", False, raising = False)
    spec = importlib.util.spec_from_file_location("_config_versions", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fix_transformers_configs_of_other_versions()
    return module


def _read(tmp_path, config):
    tmp_path.mkdir(parents = True, exist_ok = True)
    (tmp_path / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(tmp_path)


def _both(tmp_path, new, old):
    """The config of the file with the new names, and of the file as it was released."""
    model_type = new["model_type"]
    if model_type not in transformers.CONFIG_MAPPING:
        pytest.skip(reason = f"this transformers has no {model_type}")
    return _read(tmp_path / "new", new), _read(tmp_path / "old", old)


def _rotary(config, layer = None):
    """inv_freq and the scale of cos and sin, from the model class itself."""
    model = transformers.AutoModel.from_config(config)
    rope = getattr(model, "rotary_emb", None) or model.language_model.rotary_emb
    name = f"{layer}_inv_freq" if hasattr(rope, f"{layer}_inv_freq") else "inv_freq"
    scale = getattr(rope, f"{layer}_attention_scaling", getattr(rope, "attention_scaling", 1.0))
    return getattr(rope, name), scale


@pytest.mark.parametrize(
    "model_type,extra",
    [
        ("llama", LLAMA3),
        ("llama", {"rope_type": "default"}),
        ("mistral", {"rope_type": "default"}),
        ("qwen3", {"rope_type": "default"}),
        ("smollm3", {"rope_type": "default"}),
        ("seed_oss", {"rope_type": "default"}),
        ("glm4", {"rope_type": "default", "partial_rotary_factor": 0.5}),
        ("deepseek_v3", YARN),
    ],
)
def test_the_rope_of_a_transformers_5_file_survives(tmp_path, fixed, model_type, extra):
    base = {**SMALL, "model_type": model_type, "max_position_embeddings": 131072}
    if model_type == "deepseek_v3":
        base.update(num_key_value_heads = 4, first_k_dense_replace = 4)
        base.update(q_lora_rank = 32, kv_lora_rank = 16, qk_nope_head_dim = 16)
        base.update(qk_rope_head_dim = 8, v_head_dim = 16)
        base.pop("head_dim")
    if model_type in ("smollm3", "glm4"):
        base["pad_token_id"] = 0
    partial = extra.get("partial_rotary_factor")
    scaling = {k: v for k, v in extra.items() if k != "partial_rotary_factor"}
    new = {**base, "rope_parameters": {**extra, "rope_theta": 500000.0}}
    old = {**base, "rope_theta": 500000.0}
    if partial is not None:
        old["partial_rotary_factor"] = partial
    if scaling["rope_type"] != "default":
        old["rope_scaling"] = scaling
    new, old = _both(tmp_path, new, old)
    (freq, scale), (want, want_scale) = _rotary(new), _rotary(old)
    torch.testing.assert_close(freq, want, rtol = 0, atol = 0)
    assert scale == want_scale
    # The released file really has a base of its own, so a lost one cannot pass.
    plain = {**base, **({"partial_rotary_factor": partial} if partial is not None else {})}
    lost = _rotary(_read(tmp_path / "lost", {**plain, "rope_theta": 10000.0}))[0]
    assert not torch.equal(freq, lost)


def test_gemma3_keeps_a_rope_for_each_kind_of_layer(tmp_path, fixed):
    base = {
        **SMALL,
        "model_type": "gemma3_text",
        "layer_types": KINDS,
        "sliding_window": 32,
        "pad_token_id": 0,
    }
    linear = {"factor": 8.0, "rope_type": "linear"}
    new = {
        **base,
        "rope_parameters": {
            "full_attention": {**linear, "rope_theta": 700000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 20000.0},
        },
    }
    old = {**base, "rope_theta": 700000.0, "rope_local_base_freq": 20000.0, "rope_scaling": linear}
    new, old = _both(tmp_path, new, old)
    if int(transformers.__version__.split(".")[0]) < 5:
        for field in ("rope_theta", "rope_local_base_freq", "rope_scaling"):
            assert getattr(new, field) == getattr(old, field)
    else:
        assert new.rope_parameters == old.rope_parameters


def test_expert_count_and_layer_names(tmp_path, fixed):
    base = {**SMALL, "model_type": "qwen3_moe", "num_experts_per_tok": 2}
    new, old = _both(tmp_path / "moe", {**base, "num_local_experts": 4}, {**base, "num_experts": 4})
    assert new.num_experts == old.num_experts == 4

    base = {**SMALL, "model_type": "granitemoehybrid", "mamba_n_heads": 8, "mamba_d_head": 16}
    new, old = _both(
        tmp_path / "granite",
        {**base, "layer_types": ["linear_attention", "full_attention"] * 2},
        {**base, "layer_types": ["mamba", "attention"] * 2},
    )
    assert new.layer_types == old.layer_types


@pytest.mark.parametrize("heads", [1, 2])
def test_gemma4_full_attention_layers_from_per_layer_config(tmp_path, fixed, heads):
    base = {**SMALL, "model_type": "gemma4_text", "layer_types": KINDS, "pad_token_id": 0}
    base.update(attention_k_eq_v = heads == 1)  # As in the 26B and 31B: those save the head count.
    layer = {"head_dim": 32, **({"num_key_value_heads": heads} if heads != 2 else {})}
    new, old = _both(
        tmp_path,
        {**base, "per_layer_config": {"02": layer, "03": layer}},
        {**base, "global_head_dim": 32, "num_global_key_value_heads": heads},
    )
    models = [transformers.AutoModelForCausalLM.from_config(c) for c in (new, old)]
    shapes = [{k: tuple(v.shape) for k, v in m.state_dict().items()} for m in models]
    assert shapes[0] == shapes[1]
    assert shapes[0]["model.layers.2.self_attn.k_proj.weight"] == (32 * heads, 64)


def test_files_of_the_installed_version_are_read_as_before(tmp_path, fixed):
    for model_type in ("llama", "qwen3", "gemma3_text", "phi3", "olmo2", "gpt_oss", "qwen2_5_vl"):
        config = transformers.CONFIG_MAPPING[model_type]()
        config.save_pretrained(tmp_path / model_type)
        saved = json.loads((tmp_path / model_type / "config.json").read_text())
        assert (
            fixed._translate(json.loads(json.dumps(saved)), transformers.__version__[0] < "5") == []
        )
