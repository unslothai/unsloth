# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import json
import os
import pathlib
import types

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
    if not getattr(base, "_unsloth_reads_other_configs", False):
        monkeypatch.setattr(base, "get_config_dict", base.__dict__["get_config_dict"])
        monkeypatch.setattr(base, "to_diff_dict", base.to_diff_dict)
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
    model_type = new["model_type"]
    if model_type not in transformers.CONFIG_MAPPING:
        pytest.skip(reason = f"this transformers has no {model_type}")
    return _read(tmp_path / "new", new), _read(tmp_path / "old", old)


def _rotary(config, layer = None):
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


V4 = int(transformers.__version__.split(".")[0]) < 5
only_4 = pytest.mark.skipif(not V4, reason = "transformers 5 reads rope_parameters itself")
REMOTE = """
from transformers import PretrainedConfig


class Remote(PretrainedConfig):
    model_type = "MODEL"

    def __init__(self, {0} = None, layer_types = None, **kwargs):
        self.read = [{0}, layer_types, sorted(key for key in kwargs if "rope" in key)]
        super().__init__(**kwargs)
"""


def _remote(tmp_path, monkeypatch, field, config):
    monkeypatch.setattr(transformers.dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "m"))
    tmp_path.joinpath("configuration_remote.py").write_text(
        REMOTE.replace("{0}", field).replace("MODEL", config["model_type"])
    )
    config = {**config, "auto_map": {"AutoConfig": "configuration_remote.Remote"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(tmp_path, trust_remote_code = True).read


@pytest.mark.parametrize(
    "model_type,rope,kinds",
    [
        ("llama", {**LLAMA3, "rope_theta": 500000.0}, None),
        ("qwen3", {"full_attention": {"rope_theta": 7.0}, "sliding_attention": {}}, None),
        ("qwen2", {"rope_type": "axial", "rope_theta": 7.0}, None),
        ("granitemoehybrid", None, ["linear_attention", "full_attention"]),
    ],
)
def test_remote_code_that_knows_the_new_names_reads_the_file(
    tmp_path, fixed, monkeypatch, model_type, rope, kinds
):
    config = {"model_type": model_type, "rope_parameters": rope, "layer_types": kinds}
    assert _remote(tmp_path, monkeypatch, "rope_parameters", config) == [rope, kinds, []]


@only_4
def test_remote_code_for_transformers_4_gets_rope_scaling(tmp_path, fixed, monkeypatch):
    config = {"model_type": "llama", "rope_parameters": {**LLAMA3, "rope_theta": 500000.0}}
    scaling = _remote(tmp_path, monkeypatch, "rope_scaling", config)[0]
    assert scaling == {**LLAMA3, "type": "llama3"}


@only_4
@pytest.mark.parametrize("both", [False, True])
def test_a_rope_scaling_of_the_caller_is_saved_alone(tmp_path, fixed, both):
    config = {**SMALL, "model_type": "llama", "max_position_embeddings": 131072}
    config["rope_parameters"] = {**LLAMA3, "rope_theta": 500000.0}
    if both:
        config.update(rope_theta = 500000.0, rope_scaling = LLAMA3)
    (tmp_path / "config.json").write_text(json.dumps(config))
    if both:
        assert AutoConfig.from_pretrained(tmp_path).rope_parameters == config["rope_parameters"]
    mine = {"rope_type": "linear", "factor": 2.0}
    AutoConfig.from_pretrained(tmp_path, rope_scaling = dict(mine)).save_pretrained(tmp_path / "s")
    saved = json.loads((tmp_path / "s" / "config.json").read_text())
    assert (saved["rope_scaling"], saved["rope_theta"]) == (mine, 500000.0)
    assert "rope_parameters" not in saved


@only_4
def test_rope_parameters_go_before_a_default_rope_theta(tmp_path, fixed):
    # As in the released GLM-4.6V: transformers 4 saved its own default beside the new names.
    rope = {"rope_type": "default", "rope_theta": 500000.0}
    config = _read(
        tmp_path, {"model_type": "llama", "rope_theta": 10000.0, "rope_parameters": rope}
    )
    assert config.rope_theta == 500000.0


def test_gguf_staging_keeps_the_rope_of_the_file(tmp_path, fixed):
    source = (FILE.parent / "save.py").read_text(encoding = "utf-8")
    names = ("_GGUF_ROPE_DICT_KEYS", "_GGUF_ROPE_SCALAR_KEYS")
    names += ("_sync_rope_section", "_sync_staged_rope_config")
    space = {"json": json, "os": os}
    for node in ast.parse(source).body:
        name = node.targets[0] if isinstance(node, ast.Assign) else node
        if (getattr(name, "id", None) or getattr(name, "name", None)) in names:
            exec(compile(ast.Module([node], []), "save.py", "exec"), space)
    linear = {"rope_type": "linear", "factor": 8.0, "rope_theta": 700000.0}
    plain = {"rope_type": "default", "rope_theta": 20000.0}
    config = {"model_type": "gemma3_text", "layer_types": KINDS, "num_hidden_layers": 4}
    config["rope_parameters"] = {"full_attention": linear, "sliding_attention": plain}
    model = types.SimpleNamespace(config = _read(tmp_path, config))
    space["_sync_staged_rope_config"](model, str(tmp_path))
    assert json.loads((tmp_path / "config.json").read_text()) == config

    config = {"model_type": "llama", "rope_parameters": {**LLAMA3, "rope_theta": 500000.0}}
    _read(tmp_path, config)
    scaling = {"rope_type": "linear", "factor": 2.0, **({} if V4 else {"rope_theta": 500000.0})}
    model.config = AutoConfig.from_pretrained(tmp_path, rope_scaling = scaling)
    space["_sync_staged_rope_config"](model, str(tmp_path))
    staged = json.loads((tmp_path / "config.json").read_text())
    assert staged["rope_parameters"]["factor"] == 2.0
    assert staged.get("rope_theta", staged["rope_parameters"].get("rope_theta")) == 500000.0


V5_16 = tuple(int(part) for part in transformers.__version__.split(".")[:2]) >= (5, 16)
FALSE_AT_THE_TOP = ["qwen3_vl", "smolvlm", "idefics3", "llama4", "llava_next"]


def _tie_only_in_the_text_part(config):
    config = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    config.pop("tie_word_embeddings", None)
    config["text_config"]["tie_word_embeddings"] = True
    return config


@pytest.mark.skipif(V4, reason = "transformers 4 reads the text part")
def test_a_tie_that_only_the_text_part_names_is_read(tmp_path, fixed):
    for model_type in fixed._TIED_BY_THE_TEXT_PART:
        if model_type not in transformers.CONFIG_MAPPING:
            continue
        config = _tie_only_in_the_text_part(transformers.CONFIG_MAPPING[model_type]())
        assert _read(tmp_path / model_type, config).tie_word_embeddings, model_type
        mine = AutoConfig.from_pretrained(tmp_path / model_type, tie_word_embeddings = False)
        assert not mine.tie_word_embeddings, model_type
        assert not fixed._tie_of_the_text_part({**config, "tie_word_embeddings": False}, None)
        config["text_config"]["tie_word_embeddings"] = False
        assert not fixed._tie_of_the_text_part(config, None)


@pytest.mark.parametrize("model_type", FALSE_AT_THE_TOP + (["qwen2_5_vl"] if V4 or V5_16 else []))
def test_other_configs_with_a_tied_text_part_are_read_as_before(tmp_path, fixed, model_type):
    if model_type not in transformers.CONFIG_MAPPING:
        pytest.skip(reason = f"this transformers has no {model_type}")
    config = _tie_only_in_the_text_part(transformers.CONFIG_MAPPING[model_type]())
    _read(tmp_path, config)
    base = configuration_utils.PretrainedConfig
    assert "tie_word_embeddings" not in base.get_config_dict(tmp_path)[0]


@pytest.mark.parametrize("own_lm_head", [False, True])
def test_a_merged_qwen2_5_vl_saved_by_transformers_4_keeps_its_lm_head(
    tmp_path, fixed, own_lm_head
):
    text = {**SMALL, "tie_word_embeddings": not own_lm_head, "model_type": "qwen2_5_vl_text"}
    del text["head_dim"]
    rope = {"type": "default", "mrope_section": [2, 3, 3], "rope_type": "default"}
    text["rope_scaling" if V4 else "rope_parameters"] = rope if V4 else {**rope, "rope_theta": 1e4}
    vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 32, "num_heads": 2}
    vision.update(out_hidden_size = 64, fullatt_block_indexes = [0])
    if own_lm_head and V4:
        pytest.skip(reason = "transformers 4 ties it whatever the file holds")
    cls = transformers.Qwen2_5_VLForConditionalGeneration
    config = transformers.Qwen2_5_VLConfig(
        text_config = text, vision_config = vision, tie_word_embeddings = not own_lm_head
    )
    model = cls(config).eval()
    model.save_pretrained(tmp_path)
    config = _tie_only_in_the_text_part(json.loads((tmp_path / "config.json").read_text()))
    (tmp_path / "config.json").write_text(json.dumps(config))
    ids = torch.arange(5, 15)[None]
    for path in (tmp_path, tmp_path / "again"):
        again = cls.from_pretrained(path).eval()
        tied = torch.equal(again.lm_head.weight, again.get_input_embeddings().weight)
        assert tied is not own_lm_head
        with torch.no_grad():
            assert torch.equal(again(input_ids = ids).logits, model(input_ids = ids).logits)
        again.save_pretrained(tmp_path / "again")


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("model_type", ["qwen2_vl", "qwen2_5_vl", "glm4v", "aria", "gemma3"])
def test_a_saved_config_names_the_tie_at_the_top(tmp_path, fixed, model_type, tied):
    if model_type not in transformers.CONFIG_MAPPING:
        pytest.skip(reason = f"this transformers has no {model_type}")
    config = transformers.CONFIG_MAPPING[model_type]()
    config.tie_word_embeddings = config.text_config.tie_word_embeddings = tied
    config.save_pretrained(tmp_path)
    file = json.loads((tmp_path / "config.json").read_text())
    if V4 and tied:
        assert file.get("tie_word_embeddings", False) is (model_type != "gemma3")
    again = AutoConfig.from_pretrained(tmp_path)
    assert again.get_text_config().tie_word_embeddings is tied
    assert again.tie_word_embeddings is tied


@only_4
def test_a_text_part_that_is_not_tied_adds_nothing_at_the_top(tmp_path, fixed):
    config = transformers.CONFIG_MAPPING["aria"]()
    assert config.tie_word_embeddings and not config.text_config.tie_word_embeddings
    config.save_pretrained(tmp_path)
    assert "tie_word_embeddings" not in json.loads((tmp_path / "config.json").read_text())


@only_4
@pytest.mark.parametrize("model_type", ["whisper", "t5", "bart", "detr", "clip", "siglip", "llama"])
def test_other_saved_configs_stay_as_transformers_writes_them(fixed, model_type):
    config = transformers.CONFIG_MAPPING[model_type](tie_word_embeddings = True)
    to_diff_dict = configuration_utils.PretrainedConfig.to_diff_dict
    assert to_diff_dict(config) == to_diff_dict.__wrapped__(config)
