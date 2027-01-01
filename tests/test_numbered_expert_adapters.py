# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from packaging.version import Version
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.config import PeftConfigMixin
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.tuners_utils import BaseTuner
from peft.utils import save_and_load
from peft.utils.other import get_pattern_key
from safetensors.torch import load_file, save_file

STACKED = Version(transformers.__version__).major >= 5
try:
    from peft.utils import transformers_weight_conversion as twc
except (ImportError, AttributeError):
    twc = None
CONVERTS = twc is not None
if STACKED and Version(peft.__version__) == Version("0.19.0"):
    pytest.skip(
        "PEFT 0.19.0 loads no LoRA on expert stacks without unsloth_zoo", allow_module_level = True
    )
IMPORT_FIXES = Path(__file__).resolve().parents[1] / "unsloth" / "import_fixes.py"
R, ALPHA, EXPERTS = 2, 6, 4
IDS = torch.arange(5, 25)[None]
_FILTER = r"(?:self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense|mixer)"


def _written_by_unsloth(names, block = "mlp"):
    """target_modules as FastLanguageModel.get_peft_model saves it with Transformers 4.57.6."""
    names = "|".join(names)
    experts = "|".join(n for n in names.split("|") if n[0] == "w" or n in NAMES[1:])
    return (
        rf"(?:(?:.*?(?:language|text).*?{_FILTER}.*?\.(?:{names}))|"
        rf"(?:\bmodel\.layers\.[\d]{{1,}}(?!.*\.experts\.\d)\..*?{_FILTER}.*?\.(?:(?:{names}))))|"
        rf"(?:(?:model\.layers\.\d+\.{block})\.(?:experts\.\d+|shared_experts?)\.(?:{experts}))"
        + (
            rf"|(?:model\.layers\.\d+\.{block}\.gate)"
            if experts and "gate" in names.split("|")
            else ""
        )
    )


NAMES = ("q_proj", "gate_proj", "up_proj", "down_proj")
SHAPE = dict(
    vocab_size = 64,
    hidden_size = 32,
    intermediate_size = 40,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 4,
    max_position_embeddings = 64,
    num_experts_per_tok = 2,
)
MOE = dict(moe_intermediate_size = 24)
ONE_GROUP = dict(
    n_routed_experts = EXPERTS, n_shared_experts = 1, first_k_dense_replace = 1, n_group = 1, topk_group = 1
)
FAMILIES = {
    "Qwen2Moe": dict(MOE, num_experts = EXPERTS, shared_expert_intermediate_size = 28),
    "Qwen3Moe": dict(MOE, num_experts = EXPERTS, head_dim = 8, mlp_only_layers = [0]),
    "Glm4Moe": dict(MOE, **ONE_GROUP, head_dim = 8),
    "DeepseekV3": dict(
        MOE,
        **ONE_GROUP,
        q_lora_rank = 16,
        kv_lora_rank = 8,
        qk_nope_head_dim = 4,
        qk_rope_head_dim = 4,
        v_head_dim = 8,
    ),
    "Olmoe": dict(num_experts = EXPERTS),
    "Mixtral": dict(num_local_experts = EXPERTS),
}


@pytest.fixture(autouse = True)
def fixes(monkeypatch):
    if CONVERTS:
        for name in (
            "convert_peft_config_for_transformers",
            "_convert_peft_config_moe",
            "build_peft_weight_mapping",
        ):
            monkeypatch.setattr(twc, name, getattr(twc, name))
        for name in (
            "_unsloth_moe_target_conversion_patch",
            "_unsloth_weight_converter_compat_patch",
        ):
            monkeypatch.setattr(twc, name, False, raising = False)
        monkeypatch.setattr(
            twc, "_MODEL_TO_CONVERSION_PATTERN", twc._MODEL_TO_CONVERSION_PATTERN.copy()
        )
    monkeypatch.setattr(
        PeftConfigMixin, "from_pretrained", PeftConfigMixin.__dict__["from_pretrained"]
    )
    monkeypatch.setattr(BaseTuner, "inject_adapter", BaseTuner.inject_adapter)
    for module in (save_and_load, peft.utils, peft.peft_model, peft):
        monkeypatch.setattr(
            module, "set_peft_model_state_dict", save_and_load.set_peft_model_state_dict
        )
    monkeypatch.delenv("UNSLOTH_CONVERT_OLD_EXPERT_LORA", raising = False)
    # PEFT 0.18 imports classes that torchao 0.18 no longer has; no model here is quantized.
    monkeypatch.setattr(
        importlib.import_module("peft.tuners.lora.torchao"), "is_torchao_available", lambda: False
    )
    spec = importlib.util.spec_from_file_location("_import_fixes_numbered_experts", IMPORT_FIXES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.patch_peft_weight_converter_compatibility()
    if hasattr(module, "patch_peft_numbered_expert_adapters"):
        module.patch_peft_numbered_expert_adapters()
    return module


def _model(family):
    if family == "DeepseekV3" and not hasattr(transformers, "DeepseekV3Config"):
        pytest.skip("needs a newer transformers")
    torch.manual_seed(0)
    config = getattr(transformers, f"{family}Config")(**SHAPE, **FAMILIES[family])
    config._attn_implementation = "eager"
    if STACKED:
        config._experts_implementation = (
            "eager"  # under a CUDA spoof the experts would go to a GPU kernel
        )
    return getattr(transformers, f"{family}ForCausalLM")(config).float().eval()


def _old_linears(family, router = False):
    config = _model(family).config
    hidden, dense = config.hidden_size, config.intermediate_size
    width = getattr(config, "moe_intermediate_size", None) or dense
    mla = family == "DeepseekV3"
    shapes = {}
    for layer in range(config.num_hidden_layers):
        at = f"model.layers.{layer}"
        if not mla:
            shapes[f"{at}.self_attn.q_proj"] = (hidden, hidden)
        blocks = {}
        if family in ("Glm4Moe", "DeepseekV3", "Qwen3Moe") and layer == 0:
            blocks["mlp"] = dense
        else:
            where = "block_sparse_moe" if family == "Mixtral" else "mlp"
            blocks.update({f"{where}.experts.{e}": width for e in range(EXPERTS)})
            if router:
                shapes[f"{at}.{where}.gate"] = (EXPERTS, hidden)
            if family == "Qwen2Moe":
                blocks["mlp.shared_expert"] = config.shared_expert_intermediate_size
            elif family in ("Glm4Moe", "DeepseekV3"):
                blocks["mlp.shared_experts"] = width
        gate, up, down = ("w1", "w3", "w2") if family == "Mixtral" else NAMES[1:]
        for block, inner in blocks.items():
            shapes[f"{at}.{block}.{gate}"] = shapes[f"{at}.{block}.{up}"] = (inner, hidden)
            shapes[f"{at}.{block}.{down}"] = (hidden, inner)
    return shapes


def _adapter(
    path,
    family,
    targets = None,
    ranks = None,
    skip = lambda name: False,
    router = False,
    **config,
):
    names = ("q_proj", "w1", "w2", "w3") if family == "Mixtral" else NAMES
    if targets is None:
        targets = _written_by_unsloth(names, "block_sparse_moe" if family == "Mixtral" else "mlp")
    config = LoraConfig(
        **{
            "r": R,
            "lora_alpha": ALPHA,
            "task_type": "CAUSAL_LM",
            **config,
            "target_modules": targets,
        }
    )
    config.save_pretrained(path)
    torch.manual_seed(1)
    tensors, updates = {}, {}
    for name, (out, into) in _old_linears(family, router).items():
        if skip(name):
            continue
        ranks, alphas = config.rank_pattern or {}, config.alpha_pattern or {}
        rank = ranks.get(get_pattern_key(sorted(ranks), name), config.r)
        alpha = alphas.get(get_pattern_key(sorted(alphas), name), config.lora_alpha)
        a, b = torch.randn(rank, into), torch.randn(out, rank)
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        updates[name] = b @ a * (alpha / (rank**0.5 if config.use_rslora else rank))
    save_file(tensors, path / "adapter_model.safetensors")
    return updates


def _live_updates(model, adapter = None):
    out = {}
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    for name, layer in base.named_modules():
        if not isinstance(layer, LoraLayer):
            continue
        name = name.replace(".base_layer", "")
        key = adapter or next(iter(layer.lora_A), None)
        if key not in layer.lora_A:
            continue
        update = layer.get_delta_weight(key).detach()
        stack = getattr(layer, "parameter_name", None)
        if stack in (None, "weight"):
            out[name] = update
            continue
        for expert, delta in enumerate(update):
            if stack == "gate_up_proj":
                out[f"{name}.{expert}.gate_proj"], out[f"{name}.{expert}.up_proj"] = delta.chunk(2)
            else:
                out[f"{name}.{expert}.{stack}"] = delta
    return out


def _same_names(updates):
    leaves = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    out = {}
    for name, value in updates.items():
        head, _, leaf = name.replace(".block_sparse_moe.", ".mlp.").rpartition(".")
        out[f"{head}.{leaves.get(leaf, leaf)}"] = value
    return out


def _assert_same(live, saved):
    live, saved = _same_names(live), _same_names(saved)
    live = {name: value for name, value in live.items() if value.any() or name in saved}
    assert sorted(live) == sorted(saved)
    for name, value in saved.items():
        torch.testing.assert_close(
            live[name], value, atol = 1e-4, rtol = 1e-4, msg = lambda m, name = name: f"{name}: {m}"
        )


def _open(model, folder, **kwargs):
    return PeftModel.from_pretrained(model, folder, torch_device = "cpu", **kwargs)


def _refused_without_conversion(load):
    if not STACKED:
        return False
    if CONVERTS:
        try:
            load()
        except RuntimeError as error:
            if Version(peft.__version__) < Version("0.20") and "0.20.0 or newer" in str(error):
                return True
            raise
        return False
    with pytest.raises(RuntimeError, match = "pip install --upgrade peft"):
        load()
    return True


TARGETS = {
    "unsloth": None,
    "own_regex": r".*\.(q_proj|gate_proj|up_proj|down_proj|w1|w2|w3)",
    "experts_regex": r".*(self_attn\.q_proj|mlp\.(shared_experts?\.)?(gate|up|down)_proj|experts\.\d+\.(\w+_proj|w\d))",
    "names": ["q_proj", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"],
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("targets", TARGETS)
def test_every_saved_update_is_used(tmp_path, family, targets):
    saved = _adapter(tmp_path, family, TARGETS[targets])
    if _refused_without_conversion(lambda: _open(_model(family), tmp_path)):
        return
    model = _open(_model(family), tmp_path)
    _assert_same(_live_updates(model), saved)


@pytest.mark.parametrize(
    "config",
    [
        dict(use_rslora = True),
        dict(lora_dropout = 0.1),
        dict(targets = TARGETS["names"], use_rslora = True),
        dict(
            targets = TARGETS["own_regex"],
            rank_pattern = {"down_proj": 3},
            alpha_pattern = {"down_proj": 5},
        ),
        dict(
            targets = TARGETS["own_regex"],
            rank_pattern = {"gate_proj": 1, "up_proj": 3},
            alpha_pattern = {"gate_proj": 2, "up_proj": 6},
        ),
    ],
    ids = ["rslora", "dropout", "names_rslora", "down_pattern", "gate_and_up_rank_differ"],
)
def test_scale_and_rank_of_the_saved_adapter(tmp_path, config):
    saved = _adapter(tmp_path, "Qwen3Moe", **config)
    if _refused_without_conversion(lambda: _open(_model("Qwen3Moe"), tmp_path)):
        return
    _assert_same(_live_updates(_open(_model("Qwen3Moe"), tmp_path)), saved)


@pytest.mark.parametrize("family", ["Qwen2Moe", "Qwen3Moe", "Olmoe", "Mixtral"])
@pytest.mark.parametrize(
    "trained", ["router", "attention_router", "all", "all_names", "scaled", "path"]
)
def test_a_trained_router_is_used(tmp_path, family, trained):
    leaves = TARGETS["names"][1:4] if family != "Mixtral" else TARGETS["names"][4:]
    names = ["gate"] if trained == "router" else ["q_proj", "gate"]
    if trained not in ("router", "attention_router", "path"):
        names += leaves
    block = "block_sparse_moe" if family == "Mixtral" else "mlp"
    saved = _adapter(
        tmp_path / "old",
        family,
        ["q_proj", f"{block}.gate"]
        if trained == "path"
        else names
        if trained in ("all_names", "scaled") or family == "Mixtral" and trained != "all"
        else _written_by_unsloth(names, block),
        skip = lambda n: n.rpartition(".")[2] not in names,
        router = True,
        **dict(
            rank_pattern = {"gate": 1}, alpha_pattern = {"gate": 5}, lora_dropout = 0.1, use_rslora = True
        )
        if trained == "scaled"
        else {},
    )
    if _refused_without_conversion(lambda: _open(_model(family), tmp_path / "old")):
        return
    model = _open(_model(family), tmp_path / "old")
    _assert_same(_live_updates(model), saved)
    model.save_pretrained(tmp_path / "new")
    _assert_same(_live_updates(_open(_model(family), tmp_path / "new")), saved)


@pytest.mark.skipif(not STACKED, reason = "Transformers 4 converts nothing")
def test_load_adapter_of_transformers_is_right_or_stops(tmp_path):
    saved = _adapter(
        tmp_path,
        "Olmoe",
        r".*(q_proj|mlp\.gate)",
        skip = lambda n: ".experts." in n,
        router = True,
    )
    model = _model("Olmoe")
    try:
        model.load_adapter(str(tmp_path))
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError):
        assert Version(transformers.__version__) < Version("5.7") or not CONVERTS
        return
    _assert_same(_live_updates(model), saved)


def test_a_router_that_was_never_trained_stays_out(tmp_path):
    saved = _adapter(
        tmp_path,
        "Mixtral",
        _written_by_unsloth(["q_proj", "gate"], "block_sparse_moe"),
        skip = lambda n: not n.endswith("q_proj"),
        exclude_modules = r".*lm_head",
    )
    live = _live_updates(_open(_model("Mixtral"), tmp_path))
    assert sorted(live) == sorted(saved)
    _assert_same(live, saved)


def _hand_written(path, targets, shapes):
    LoraConfig(r = R, lora_alpha = ALPHA, target_modules = targets).save_pretrained(path)
    torch.manual_seed(1)
    tensors, updates = {}, {}
    for name, (out, into) in shapes.items():
        a, b = torch.randn(R, into), torch.randn(out, R)
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        updates[name] = b @ a * ALPHA / R
    save_file(tensors, path / "adapter_model.safetensors")
    return updates


@pytest.mark.parametrize("targets", [["q_proj", "gate"], r".*(self_attn\.q_proj|mlp\.gate)"])
def test_a_router_whose_path_was_renamed_is_used(tmp_path, targets):
    small = dict(depth = 1, hidden_size = 16, intermediate_size = 16, num_heads = 2, out_hidden_size = 32)
    rope = dict(rope_type = "default", mrope_section = [2, 1, 1])
    text = dict(SHAPE, **MOE, num_experts = EXPERTS, head_dim = 8, rope_scaling = rope)
    audio = dict(d_model = 16, encoder_layers = 1, encoder_attention_heads = 2, encoder_ffn_dim = 16)
    config = transformers.Qwen3OmniMoeThinkerConfig(
        text_config = text, vision_config = small, audio_config = dict(audio, output_dim = 32)
    )

    def model():
        return transformers.Qwen3OmniMoeThinkerForConditionalGeneration(config).float().eval()

    shapes = {f"model.layers.{i}.self_attn.q_proj": (32, 32) for i in range(2)}
    shapes.update({f"model.layers.{i}.mlp.gate": (EXPERTS, 32) for i in range(2)})
    saved = _hand_written(tmp_path, targets, shapes)
    if _refused_without_conversion(lambda: _open(model(), tmp_path)):
        return
    live = _live_updates(_open(model(), tmp_path))
    live = {
        name.replace(".language_model.", "."): update
        for name, update in live.items()
        if "audio_tower" not in name
    }
    _assert_same(live, saved)


@pytest.mark.skipif(not STACKED, reason = "Transformers 4 keeps the router's name")
def test_a_router_without_a_place_is_refused(tmp_path):
    config = transformers.PhimoeConfig(**SHAPE, num_local_experts = EXPERTS)
    model = transformers.PhimoeForCausalLM(config).float().eval()
    if any(name.endswith(".gate") for name, _ in model.named_modules()):
        pytest.skip("this transformers names the router gate")
    _hand_written(
        tmp_path,
        ["q_proj", "gate"],
        {
            "model.layers.0.self_attn.q_proj": (32, 32),
            "model.layers.0.block_sparse_moe.gate": (EXPERTS, 32),
        },
    )
    with pytest.raises(RuntimeError, match = "Transformers 4"):
        _open(model, tmp_path)


def test_only_the_trained_layers_get_expert_lora(tmp_path):
    saved = _adapter(
        tmp_path,
        "Olmoe",
        r".*\.layers\.1\..*\.(q_proj|gate_proj|up_proj|down_proj)",
        skip = lambda n: ".layers.0." in n,
    )
    if _refused_without_conversion(lambda: _open(_model("Olmoe"), tmp_path)):
        return
    live = _live_updates(_open(_model("Olmoe"), tmp_path))
    assert not [name for name in live if ".layers.0." in name]
    _assert_same(live, saved)


def test_down_proj_alone(tmp_path):
    saved = _adapter(
        tmp_path,
        "Olmoe",
        _written_by_unsloth(["q_proj", "down_proj"]),
        skip = lambda n: n.endswith(("gate_proj", "up_proj")),
    )
    if _refused_without_conversion(lambda: _open(_model("Olmoe"), tmp_path)):
        return
    _assert_same(_live_updates(_open(_model("Olmoe"), tmp_path)), saved)


def test_second_adapter_and_transformers_load_adapter(tmp_path):
    saved = _adapter(tmp_path, "Qwen3Moe")
    model = get_peft_model(_model("Qwen3Moe"), LoraConfig(r = 1, target_modules = ["o_proj"]))
    if not _refused_without_conversion(
        lambda: model.load_adapter(tmp_path, adapter_name = "old", torch_device = "cpu")
    ):
        model = get_peft_model(_model("Qwen3Moe"), LoraConfig(r = 1, target_modules = ["o_proj"]))
        model.load_adapter(tmp_path, adapter_name = "old", torch_device = "cpu")
        _assert_same(_live_updates(model, "old"), saved)
    if STACKED and (Version(transformers.__version__) < Version("5.7") or not CONVERTS):
        return  # its own load_adapter fails there for every adapter of these models
    if not STACKED or CONVERTS:
        plain = _model("Qwen3Moe")
        plain.load_adapter(str(tmp_path))
        _assert_same(_live_updates(plain), saved)


@pytest.mark.skipif(not STACKED, reason = "Transformers 4 keeps gate_proj and up_proj apart")
@pytest.mark.parametrize(
    "kind", ["gate_alone", "two_scales", "one_expert_scaled", "some_experts", "dora"]
)
def test_what_a_stack_cannot_hold_is_refused(tmp_path, kind):
    if kind == "gate_alone":
        _adapter(
            tmp_path,
            "Olmoe",
            _written_by_unsloth(["q_proj", "gate_proj"]),
            skip = lambda n: n.endswith(("up_proj", "down_proj")),
        )
    elif kind == "dora":
        _adapter(tmp_path, "Olmoe", use_dora = True)
    elif kind == "one_expert_scaled":
        _adapter(
            tmp_path, "Olmoe", TARGETS["own_regex"], alpha_pattern = {r"experts\.3\.\w+": 2 * ALPHA}
        )
    elif kind == "some_experts":
        _adapter(
            tmp_path,
            "Olmoe",
            r".*(q_proj|experts\.[02]\.\w+_proj)",
            skip = lambda n: re.search(r"experts\.[13]\.", n),
        )
    else:
        _adapter(tmp_path, "Olmoe", TARGETS["own_regex"], alpha_pattern = {"gate_proj": 1})
    with pytest.raises(RuntimeError, match = "Transformers 4"):
        _open(_model("Olmoe"), tmp_path)


def test_a_hub_token_does_not_stay_in_the_config(tmp_path):
    _adapter(tmp_path, "Olmoe", ["q_proj"], skip = lambda n: ".experts." in n)
    model = _open(_model("Olmoe"), tmp_path, token = "hf_not_a_real_token")
    assert "hf_not_a_real_token" not in str(vars(model.peft_config["default"]))


@pytest.mark.skipif(not STACKED, reason = "nothing is stacked")
def test_resume_into_an_adapter_of_another_shape_says_what_to_do(tmp_path):
    _adapter(tmp_path, "Olmoe")
    stacks = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    config = LoraConfig(
        r = R, lora_alpha = ALPHA, target_modules = r".*\.q_proj", target_parameters = stacks
    )
    model = get_peft_model(_model("Olmoe"), config)
    with pytest.raises(RuntimeError, match = "Transformers 4"):
        model.load_adapter(tmp_path, adapter_name = "default", is_trainable = True, torch_device = "cpu")


def _as_dict(config):
    return json.loads(
        json.dumps(config.to_dict(), default = lambda v: sorted(v) if isinstance(v, set) else str(v))
    )


@pytest.mark.skipif(not (STACKED and CONVERTS), reason = "stacked adapters only")
def test_adapters_of_transformers_5_and_new_regexes_stay_as_they_are(tmp_path, monkeypatch, fixes):
    stacks = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    config = LoraConfig(
        r = R,
        lora_alpha = ALPHA,
        target_modules = r".*\.q_proj",
        target_parameters = stacks,
        init_lora_weights = False,
    )
    model = get_peft_model(_model("Olmoe"), config)
    want = _live_updates(model)
    model.save_pretrained(tmp_path)
    before = _as_dict(PeftConfig.from_pretrained(tmp_path))
    monkeypatch.setattr(fixes, "_retarget_numbered_experts", None, raising = False)
    again = _open(_model("Olmoe"), tmp_path)
    after = _as_dict(again.peft_config["default"])
    assert {k: before[k] for k in before if k != "inference_mode"} == {
        k: after[k] for k in after if k != "inference_mode"
    }
    _assert_same(_live_updates(again), want)
    fresh = get_peft_model(_model("Olmoe"), LoraConfig(r = R, target_modules = TARGETS["own_regex"]))
    assert {name.rpartition(".")[2] for name in _live_updates(fresh)} == {"q_proj"}


@pytest.mark.skipif(not (STACKED and CONVERTS), reason = "stacked adapters only")
@pytest.mark.parametrize(
    "config",
    [
        {},
        dict(use_rslora = True),
        dict(targets = TARGETS["names"], use_rslora = True),
        dict(
            targets = TARGETS["own_regex"],
            rank_pattern = {r".*layers\.1\.mlp\.experts\.\d+\.down_proj": 4, "down_proj": 3},
            alpha_pattern = {r".*layers\.1\.mlp\.experts\.\d+\.down_proj": 7, "down_proj": 5},
        ),
        dict(
            targets = [*TARGETS["names"], "gate"],
            layers_to_transform = [1],
            layers_pattern = "layers",
            skip = lambda n: ".layers.1." not in n,
            router = True,
            use_rslora = True,
        ),
    ],
    ids = ["lora", "rslora", "names_rslora", "layer_before_broad_pattern", "one_layer_names_rslora"],
)
def test_saved_again_it_opens_with_the_same_updates(tmp_path, config):
    saved = _adapter(tmp_path / "old", "Olmoe", **config)
    model = _open(_model("Olmoe"), tmp_path / "old")
    assert len(_live_updates(model)) == len(saved)
    model.save_pretrained(tmp_path / "new")
    keys = load_file(tmp_path / "new" / "adapter_model.safetensors")
    assert not [key for key in keys if re.search(r"experts\.\d", key)]
    _assert_same(_live_updates(_open(_model("Olmoe"), tmp_path / "new")), saved)
