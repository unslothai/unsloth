# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re

import pytest
import torch
from packaging.version import Version
from safetensors.torch import load_file, save_file

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

import unsloth  # noqa: E402, F401

TEXT = dict(
    vocab_size = 64,
    hidden_size = 16,
    intermediate_size = 24,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    max_position_embeddings = 64,
)
VISION = dict(
    hidden_size = 16,
    intermediate_size = 24,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    image_size = 28,
    patch_size = 14,
)
BARE, WRAPPED = ".vision_tower.", ".vision_tower.vision_model."


def _vision_model(family = "llava"):
    torch.manual_seed(0)
    if family == "lfm2_vl":
        text = transformers.Lfm2Config(**TEXT, layer_types = ["full_attention"] * 2)
        vision = {k: v for k, v in VISION.items() if k != "image_size"}
        vision = transformers.Siglip2VisionConfig(**vision, num_patches = 4)
        return transformers.Lfm2VlForConditionalGeneration(
            transformers.Lfm2VlConfig(text_config = text, vision_config = vision, image_token_id = 60)
        )
    name = {"llava": "Llava", "llava_next": "LlavaNext"}[family]
    return getattr(transformers, f"{name}ForConditionalGeneration")(
        getattr(transformers, f"{name}Config")(
            text_config = transformers.LlamaConfig(**TEXT),
            vision_config = transformers.CLIPVisionConfig(**VISION, projection_dim = 16),
            image_token_index = 60,
        )
    )


def _config(targets = ("q_proj", "v_proj"), **kwargs):
    return peft.LoraConfig(r = 2, target_modules = list(targets), **kwargs)


def _updates(model):
    return {name: weight for name, weight in model.named_parameters() if "lora_" in name}


def _saved(
    folder,
    model,
    config,
    change = lambda tensors: tensors,
):
    trained = peft.get_peft_model(model, config)
    for name, weight in trained.named_parameters():
        if "lora_" in name:  # not what a fresh LoRA starts from
            torch.nn.init.normal_(weight)
    trained.save_pretrained(folder)
    file = folder / "adapter_model.safetensors"
    save_file({k: v.contiguous() for k, v in change(load_file(file)).items()}, file)
    return trained


def _other_names(tensors):
    old, new = (WRAPPED, BARE) if any(WRAPPED in name for name in tensors) else (BARE, WRAPPED)
    renamed = {name.replace(old, new): tensor for name, tensor in tensors.items()}
    assert renamed.keys() != tensors.keys()
    return renamed


@pytest.mark.parametrize("use_dora", [False, True])
@pytest.mark.parametrize("adapter_name", ["default", "model"])
@pytest.mark.parametrize("family", ["llava", "lfm2_vl"])
def test_renamed_vision_layers_keep_their_updates(tmp_path, family, use_dora, adapter_name):
    trained = _saved(tmp_path, _vision_model(family), _config(use_dora = use_dora), _other_names)
    loaded = peft.PeftModel.from_pretrained(
        _vision_model(family), tmp_path, adapter_name = adapter_name, torch_device = "cpu"
    )

    live = {
        head + re.sub(rf"^(\w+)\.{adapter_name}\b", r"\1.default", tail): weight
        for name, weight in _updates(loaded).items()
        for head, tail in [re.fullmatch(r"(.*\.)(lora_.*)", name).groups()]
    }
    for name, weight in _updates(trained).items():
        assert torch.equal(live[name], weight), name


@pytest.mark.parametrize(
    "exclude", [r"(?:language_model)(?:\..*)?", ["language_model.model.layers.0.self_attn.q_proj"]]
)
def test_excluded_layers_of_an_older_transformers_stay_without_lora(tmp_path, exclude, recwarn):
    config = _config(exclude_modules = r"model\.language_model\..*")
    trained = _saved(tmp_path, _vision_model(), config)
    saved = peft.LoraConfig.from_pretrained(tmp_path)
    saved.exclude_modules = exclude
    saved.save_pretrained(tmp_path)

    loaded = peft.PeftModel.from_pretrained(
        _vision_model(), tmp_path, is_trainable = True, torch_device = "cpu"
    )

    said = [str(w.message) for w in recwarn if "missing adapter keys" in str(w.message)]
    assert bool(said) == isinstance(exclude, list)
    want, got = _updates(trained), _updates(loaded)
    assert all(torch.equal(got[name], weight) for name, weight in want.items())
    left = {name.partition(".lora_")[0] for name in got.keys() - want.keys()}
    first = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
    assert first not in left and bool(left) == isinstance(exclude, list)
    assert not hasattr(loaded.get_submodule(first), "lora_A")
    loaded(input_ids = torch.arange(1, 9)[None])


def test_the_audio_codec_of_csm_keeps_its_updates(tmp_path):
    """Transformers 5.27 calls `encoder_transformer` of the Mimi codec `encoder.encoder_transformer`."""
    size = dict(
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    codec = dict(size, num_filters = 8, upsample_groups = 32, codebook_dim = 16)
    codec.update(codebook_size = 64, vector_quantization_hidden_dimension = 16)
    config = transformers.CsmConfig(
        **size,
        num_codebooks = 4,
        text_vocab_size = 64,
        depth_decoder_config = dict(size, backbone_hidden_size = 32, num_codebooks = 4),
        codec_config = dict(codec, model_type = "mimi"),
    )

    def other_names(tensors):
        nested = re.compile(r"\b(encoder|decoder)\.(?=\1_transformer\b)")
        flat = re.compile(r"\b(?=(encoder|decoder)_transformer\b)")
        old, new = (nested, "") if any(nested.search(k) for k in tensors) else (flat, r"\1.")
        renamed = {old.sub(new, name): tensor for name, tensor in tensors.items()}
        assert len(renamed.keys() - tensors.keys()) == 8
        return renamed

    def model():
        return transformers.CsmForConditionalGeneration(config)

    lora = peft.LoraConfig(r = 2, target_modules = ["q_proj", "v_proj"])
    trained = _saved(tmp_path, model(), lora, other_names)
    loaded = _updates(peft.PeftModel.from_pretrained(model(), tmp_path, torch_device = "cpu"))
    for name, weight in _updates(trained).items():
        assert torch.equal(loaded[name], weight), name


def _change_config(folder, **changes):
    config = peft.PeftConfig.from_pretrained(folder)
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def _names_the_other_tower(folder):
    saved = next(k for k in load_file(folder / "adapter_model.safetensors") if BARE in k)
    tower = re.escape((WRAPPED if WRAPPED in saved else ".vision_tower.encoder.")[1:])
    targets = rf".*(?:{tower}|language_model\.).*(?:q_proj|v_proj)"
    _change_config(folder, target_modules = targets).save_pretrained(folder)


def _auto_saved(
    folder,
    family = "llava",
    **kwargs,
):
    _vision_model(family).save_pretrained(folder / "base")
    auto = transformers.AutoModelForImageTextToText
    model = auto.from_pretrained(folder / "base")
    (folder / "lora").mkdir()
    trained = _saved(folder / "lora", model, _config(**kwargs), _other_names)
    want = {k.removeprefix("base_model.model."): v for k, v in _updates(trained).items()}
    return auto, folder / "base", folder / "lora", want


def _same_updates(
    loaded,
    want,
    adapter = "default",
):
    got = {
        k.replace(".default", f".{adapter}"): v
        for k, v in _updates(loaded).items()
        if f".{adapter}" in k
    }
    want = {k.replace(".default", f".{adapter}"): v for k, v in want.items()}
    assert got.keys() == want.keys()
    for name, weight in want.items():
        assert torch.equal(got[name], weight.to(got[name].dtype)), name


@pytest.mark.parametrize("use_dora", [False, True])
@pytest.mark.parametrize("family", ["llava", "llava_next"])
def test_auto_model_keeps_the_updates_of_renamed_layers(tmp_path, family, use_dora):
    auto, _, lora, want = _auto_saved(tmp_path, family, use_dora = use_dora)
    _same_updates(auto.from_pretrained(lora), want)


@pytest.mark.parametrize("way", ["file", "tensors", "bin"])
def test_load_adapter_keeps_the_updates_of_renamed_layers(tmp_path, way):
    from transformers.integrations import peft as integration

    if Version(peft.__version__) < Version(getattr(integration, "MIN_PEFT_VERSION", "0")):
        pytest.skip("Transformers adds no adapter with this PEFT")
    auto, base, lora, want = _auto_saved(tmp_path)
    model = auto.from_pretrained(base, dtype = torch.bfloat16)
    model.add_adapter(peft.LoraConfig(r = 1, target_modules = ["q_proj"]), adapter_name = "first")
    first = {k: v.clone() for k, v in _updates(model).items()}
    file = lora / "adapter_model.safetensors"
    if way == "tensors":
        config = peft.PeftConfig.from_pretrained(lora)
        model.load_adapter(
            adapter_state_dict = load_file(file), peft_config = config, adapter_name = "second"
        )
    else:
        if way == "bin":
            torch.save(load_file(file), lora / "adapter_model.bin")
            file.unlink()
        five = Version(transformers.__version__).major >= 5
        more = dict(use_safetensors = False) if way == "bin" and five else {}
        model.load_adapter(str(lora), adapter_name = "second", **more)
    _same_updates(model, want, "second")
    after = _updates(model)
    assert all(torch.equal(after[name], weight) for name, weight in first.items())
    dtypes = {v.dtype for k, v in after.items() if ".second" in k}
    assert len(dtypes) == 1


def test_auto_model_leaves_excluded_layers_without_lora(tmp_path):
    exclude = r"model\.language_model\..*"
    auto, _, lora, want = _auto_saved(tmp_path, exclude_modules = exclude)
    _change_config(lora, exclude_modules = r"(?:language_model)(?:\..*)?").save_pretrained(lora)
    _same_updates(auto.from_pretrained(lora), want)


def test_the_report_names_renamed_layers_that_are_offloaded(tmp_path, monkeypatch):
    accelerate = pytest.importorskip("accelerate")
    from transformers.integrations import peft as integration

    if not hasattr(integration, "log_state_dict_report"):
        pytest.skip("This Transformers loads through PEFT")
    if Version(peft.__version__) < Version(getattr(integration, "MIN_PEFT_VERSION", "0")):
        pytest.skip("Transformers adds no adapter with this PEFT")
    auto, base, lora, want = _auto_saved(tmp_path)
    file = lora / "adapter_model.safetensors"
    save_file(
        {k.replace(".encoder.", ".encoder.model."): v for k, v in load_file(file).items()}, file
    )
    model = auto.from_pretrained(base)
    accelerate.cpu_offload(model.model.vision_tower, torch.device("cpu"))
    reports = []
    monkeypatch.setattr(
        integration,
        "log_state_dict_report",
        lambda *_, loading_info, **__: reports.append(loading_info),
    )

    model.load_adapter(str(lora))

    tower = [name for name in want if ".vision_tower." in name]
    assert tower and reports[0].missing_keys == set(tower)
    assert len(reports[0].unexpected_keys) == len(tower)


def test_an_update_without_a_place_stops_the_load(tmp_path):
    _saved(tmp_path, _vision_model(), _config(), _other_names)
    _names_the_other_tower(tmp_path)
    with pytest.raises(RuntimeError, match = "4 trained updates .* have no place in the model"):
        peft.PeftModel.from_pretrained(_vision_model(), tmp_path, torch_device = "cpu")


@pytest.mark.parametrize(
    "changes",
    [
        dict(target_modules = {"q_proj"}),
        dict(target_modules = r".*language_model.*(?:q_proj|v_proj)"),
        dict(layers_to_transform = [0]),
        dict(exclude_modules = ["v_proj"]),
        dict(use_dora = False),
    ],
    ids = lambda changes: next(iter(changes)),
)
def test_a_part_of_a_lora_opens_on_purpose(tmp_path, changes):
    trained = _updates(_saved(tmp_path, _vision_model(), _config(use_dora = True)))
    config = _change_config(tmp_path, **changes)
    loaded = _updates(
        peft.PeftModel.from_pretrained(_vision_model(), tmp_path, config = config, torch_device = "cpu")
    )
    assert loaded and loaded.keys() < trained.keys()
    assert all(torch.equal(trained[name], weight) for name, weight in loaded.items())


@pytest.mark.parametrize("fits_here", [False, True])
def test_exclude_modules_of_this_version_takes_no_further_layer(fits_here):
    exclude = r"language_model\.layers\.0\..*" + (r"|model\.vision_tower\..*" if fits_here else "")
    model = peft.get_peft_model(_vision_model(), _config(exclude_modules = exclude))
    before = set(_updates(model))
    peft.set_peft_model_state_dict(model, {})
    assert (set(_updates(model)) == before) is fits_here


def test_an_empty_update_without_a_place_loads(tmp_path):
    def add_empty(tensors):
        extra = {k.replace("q_proj", "k_proj"): torch.zeros_like(v) for k, v in tensors.items()}
        return {**tensors, **extra}

    trained = _saved(tmp_path, _vision_model(), _config(["q_proj"]), add_empty)
    loaded = _updates(peft.PeftModel.from_pretrained(_vision_model(), tmp_path, torch_device = "cpu"))
    assert all(torch.equal(loaded[name], weight) for name, weight in _updates(trained).items())


def test_a_text_model_opens_the_lora_of_its_vision_model(tmp_path):
    def add_tower(tensors):
        tower = {
            k.replace("model.layers", "model.vision_tower.encoder.layers"): v.clone()
            for k, v in tensors.items()
        }
        return {**tensors, **tower}

    torch.manual_seed(0)
    config = transformers.LlamaConfig(**TEXT)
    trained = _saved(tmp_path, transformers.LlamaForCausalLM(config), _config(), add_tower)
    loaded = _updates(
        peft.PeftModel.from_pretrained(
            transformers.LlamaForCausalLM(config), tmp_path, torch_device = "cpu"
        )
    )
    assert all(torch.equal(loaded[name], weight) for name, weight in _updates(trained).items())


@pytest.mark.skipif(
    not hasattr(transformers, "Qwen3_5MoeTextConfig"),
    reason = "this Transformers has no stacked model",
)
def test_expert_factors_of_another_peft_are_turned(tmp_path):
    swap = pytest.importorskip("unsloth_zoo.temporary_patches.moe_lora_factor_swap")
    torch.manual_seed(0)
    config = transformers.Qwen3_5MoeTextConfig(
        **TEXT,
        head_dim = 8,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 12,
        shared_expert_intermediate_size = 20,
        layer_types = ["full_attention"] * 2,
        pad_token_id = 0,
    )
    base = transformers.AutoModelForCausalLM.from_config(config)

    def turn(tensors):
        for name in [k for k in tensors if ".experts" in k and k.endswith("lora_A.weight")]:
            pair = name, name.replace("lora_A", "lora_B")
            tensors.update(zip(pair, swap.swap_expert_lora_factors(*(tensors[k] for k in pair), 4)))
        return tensors

    lora = _config(
        ["q_proj"], target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    )
    trained = _saved(tmp_path, base, lora, turn)
    loaded = _updates(
        peft.PeftModel.from_pretrained(
            transformers.AutoModelForCausalLM.from_config(config), tmp_path, torch_device = "cpu"
        )
    )
    assert any(".experts" in name for name in loaded)
    for name, weight in _updates(trained).items():
        torch.testing.assert_close(loaded[name], weight)


def test_transformers_opens_the_lora_folder_of_a_renamed_model(tmp_path):
    """Transformers 5.4 and 5.5 stopped with KeyError: 'llava'."""
    base, folder = tmp_path / "base", tmp_path / "lora"
    _vision_model("llava_next").save_pretrained(base)
    auto = transformers.AutoModelForImageTextToText
    trained = _saved(folder, auto.from_pretrained(base), _config())
    layer = getattr(peft.tuners.lora.layer, "ParamWrapper", None)
    before = getattr(layer, "update_layer", None)

    loaded = _updates(auto.from_pretrained(folder))

    assert getattr(layer, "update_layer", None) is before
    saved = {k.removeprefix("base_model.model."): v for k, v in _updates(trained).items()}
    assert loaded.keys() == saved.keys()
    assert all(torch.equal(loaded[name], weight) for name, weight in saved.items())


def test_names_that_fit_load_once(tmp_path, monkeypatch):
    _saved(tmp_path, _vision_model(), _config())
    calls, load = [], torch.nn.Module.load_state_dict
    monkeypatch.setattr(
        torch.nn.Module,
        "load_state_dict",
        lambda self, *args, **kwargs: calls.append(1) or load(self, *args, **kwargs),
    )
    peft.PeftModel.from_pretrained(_vision_model(), tmp_path, torch_device = "cpu")
    assert len(calls) == 1
