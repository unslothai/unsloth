# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import re
import sys
import types
from unittest.mock import MagicMock

import pytest

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402
from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard  # noqa: E402

install_peft_torchao_dispatch_guard()

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

torch = pytest.importorskip("torch")
if not isinstance(torch, types.ModuleType) or not hasattr(torch, "nn"):
    pytest.skip("needs a real torch", allow_module_level = True)


def _adapter(
    folder,
    names,
    target_modules = ("q_proj",),
):
    save_file = pytest.importorskip("safetensors.torch").save_file
    folder.mkdir(parents = True, exist_ok = True)
    tensors = {
        f"base_model.model.{name}.lora_{ab}.weight": torch.full((2, 2), float(i + 1))
        for i, name in enumerate(names)
        for ab in "AB"
    }
    save_file(tensors, str(folder / "adapter_model.safetensors"), metadata = {"format": "pt"})
    (folder / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "target_modules": list(target_modules), "r": 2})
    )
    return folder


@pytest.fixture
def load(monkeypatch):
    seen = {}

    class _Loader:
        @staticmethod
        def from_pretrained(**kwargs):
            seen.update(kwargs)
            decoder = kwargs.get("text_only", False)
            model = types.SimpleNamespace(
                config = types.SimpleNamespace(model_type = "gemma4_text" if decoder else "gemma4"),
                named_modules = lambda: [("model.layers.0", None)],
                for_training = lambda **k: None,
            )
            return model, object()

    noop = lambda *a, **k: None
    for name, value in {
        "should_use_mlx_training_backend": lambda *a, **k: False,
        "FastLanguageModel": _Loader,
        "FastVisionModel": _Loader,
        "clear_gpu_cache": noop,
        "get_device_map": lambda *a, **k: "cuda:0",
        "get_visible_gpu_count": lambda *a, **k: 1,
        "raise_if_offloaded": noop,
        "restore_hf_cache_repo_identity": noop,
        "is_bfloat16_supported": lambda: False,
        "loaded_diffusion_profile": noop,
        "detect_audio_type_checked": lambda *a, **k: (None, True),
    }.items():
        monkeypatch.setattr(tmod, name, value)

    def run(
        vision = True,
        base = None,
        setup = None,
        **kwargs,
    ):
        seen.clear()
        monkeypatch.setattr(tmod, "is_vision_model", lambda *a, **k: vision)
        monkeypatch.setattr(
            "utils.models.model_config.get_base_model_from_lora_identifier", lambda *a, **k: base
        )
        trainer = tmod.UnslothTrainer()
        monkeypatch.setattr(trainer, "_cleanup_audio_artifacts", noop)
        if setup:
            setup(trainer)
        assert trainer.load_model(
            model_name = "unsloth/gemma-4-E2B-it",
            local_files_only = True,
            **{"allow_text_only": True, **kwargs},
        ), trainer.training_progress.error
        return trainer, seen.get("text_only", False)

    return run


def test_a_new_lora_on_text_skips_the_vision_weights(load):
    trainer, text_only = load()
    assert text_only is True
    assert trainer._text_decoder_only is True


@pytest.mark.parametrize(
    "case",
    [
        {"vision": False},
        {"is_dataset_image": True},
        {"full_finetuning": True},
        {"base": "unsloth/gemma-4-E2B-it"},
        {"allow_text_only": False},
        {"trust_remote_code": True},
        {"setup": lambda t: t._fast_inference_kwargs.update(fast_inference = True)},
        {"setup": lambda t: setattr(t, "qat_scheme", "int4")},
    ],
    ids = [
        "text model",
        "images",
        "full finetune",
        "from a LoRA",
        "old checkpoint",
        "repo code",
        "vllm",
        "qat",
    ],
)
def test_every_other_run_loads_the_model_as_before(load, case):
    trainer, text_only = load(**case)
    assert text_only is False
    assert trainer._text_decoder_only is False


def test_a_checkpoint_of_the_full_model_resumes_on_the_full_model(tmp_path):
    from core.training.text_only_load import checkpoint_allows_text_only

    full = _adapter(tmp_path / "full", ["model.language_model.layers.0.self_attn.q_proj"])
    llama4 = _adapter(tmp_path / "llama4", ["language_model.model.layers.0.self_attn.q_proj"])
    text = _adapter(tmp_path / "text", ["model.layers.0.self_attn.q_proj"])
    assert checkpoint_allows_text_only(None)
    assert checkpoint_allows_text_only(str(text))
    assert not checkpoint_allows_text_only(str(full))
    assert not checkpoint_allows_text_only(str(llama4))
    assert not checkpoint_allows_text_only(str(tmp_path / "missing"))


@pytest.mark.parametrize("record", ["valid", "another save's", "broken", "a list", None])
def test_only_a_valid_pissa_record_follows_the_new_names(tmp_path, record):
    import hashlib

    from core.training.text_only_load import name_layers_as_full_model

    folder = _adapter(tmp_path / "text", ["model.layers.0.self_attn.q_proj"])
    weights, path = folder / "adapter_model.safetensors", folder / "unsloth_lora_init.json"
    sha = lambda: hashlib.sha256(weights.read_bytes()).hexdigest()
    before = sha()
    written = {
        "valid": json.dumps({"pissa": "unsloth_randomized_svd", "sha256": before}),
        "another save's": json.dumps({"pissa": "unsloth_randomized_svd", "sha256": "0" * 64}),
        "broken": '{"pissa": "unslo',
        "a list": json.dumps([before]),
    }.get(record)
    if written is not None:
        path.write_text(written)

    assert name_layers_as_full_model(folder)
    assert sha() != before
    if record == "valid":
        kept = {"pissa": "unsloth_randomized_svd", "sha256": sha()}
        assert json.loads(path.read_text()) == kept
    elif written is None:
        assert not path.exists()
    else:
        assert path.read_text() == written
    assert not list(folder.glob("*.tmp"))


def test_a_finished_pissa_run_reloads_on_the_base_it_was_trained_on(tmp_path):
    """Gemma 3 trained on text: the decoder alone is trained, then the run folder is loaded into the full model."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    if isinstance(transformers, types.ModuleType) and not hasattr(
        transformers, "Gemma3ForCausalLM"
    ):
        pytest.skip("needs Gemma 3")
    from pathlib import Path

    from core.training.text_only_load import name_layers_as_full_model

    core = Path(__file__).resolve().parents[3] / "unsloth" / "models" / "lora_init.py"
    spec = importlib.util.spec_from_file_location("_studio_lora_init", core)
    lora_init = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lora_init)

    text = dict(
        vocab_size = 64, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, pad_token_id = 0, eos_token_id = 1, bos_token_id = 2,
    )  # fmt: skip
    vision = dict(
        hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        image_size = 28, patch_size = 14,
    )  # fmt: skip
    config = transformers.Gemma3Config(
        text_config = text, vision_config = vision, mm_tokens_per_image = 4, image_token_index = 63,
        boi_token_index = 61, eoi_token_index = 62,
    )  # fmt: skip
    torch.manual_seed(0)
    full = transformers.Gemma3ForConditionalGeneration(config).to(torch.bfloat16)
    decoder = transformers.Gemma3ForCausalLM(config.text_config).to(torch.bfloat16)
    source = next(m for n, m in full.named_modules() if n.endswith("language_model"))
    decoder.model.load_state_dict(source.state_dict())

    targets = ["q_proj", "v_proj", "down_proj"]
    settings = peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = targets, init_lora_weights = "pissa")
    with lora_init.fast_lora_init(force = True) as fast:
        model = peft.get_peft_model(decoder, settings)
    assert fast["pissa"]
    lora_init.record_fast_pissa(model)
    trained_on = {
        n.split("model.layers.")[-1]: p.detach().clone()
        for n, p in model.named_parameters()
        if n.endswith("base_layer.weight")
    }
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.add_(torch.randn_like(p) * 0.01)
    folder = tmp_path / "run"
    model.save_pretrained(str(folder))
    assert name_layers_as_full_model(folder, "gemma3_text")

    used_fast = lora_init.adapter_used_fast_pissa(str(folder))
    with lora_init.fast_lora_init(force = True) if used_fast else contextlib.nullcontext():
        loaded = peft.PeftModel.from_pretrained(full, str(folder))
    got = {
        n.split("layers.")[-1]: p
        for n, p in loaded.named_parameters()
        if n.endswith("base_layer.weight") and "vision" not in n
    }
    assert len(got) == len(trained_on) == 6
    assert used_fast
    assert all(torch.equal(got[name], p) for name, p in trained_on.items())


def test_the_worker_asks_for_the_text_decoder():
    import inspect

    from core.training import worker

    source = inspect.getsource(worker.run_training_process)
    loads = source.count("trainer.load_model(")
    assert loads == 2
    assert source.count("allow_text_only = checkpoint_allows_text_only(") == loads


def _net(full):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.o_proj = nn.Linear(4, 4, bias = False), nn.Linear(4, 4, bias = False)

        def forward(self, x):
            return self.o_proj(torch.tanh(self.q_proj(x)))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block(), Block()])

        def forward(self, x):
            for layer in self.layers:
                x = x + layer(x)
            return x

    class Composite(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model, self.visual = Decoder(), Block()

        def forward(self, x):
            return self.language_model(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Composite() if full else Decoder()
            self.lm_head = nn.Linear(4, 6, bias = False)

        def forward(self, x):
            return self.lm_head(self.model(x))

    return Model()


@pytest.mark.parametrize(
    "targets", [["q_proj", "o_proj"], ["q_proj", "lm_head"], r"model\..*\.q_proj"]
)
def test_the_finished_lora_loads_on_the_full_model_with_plain_peft(tmp_path, monkeypatch, targets):
    peft = pytest.importorskip("peft")
    if not hasattr(peft, "PeftModel") or isinstance(peft, MagicMock):
        pytest.skip("needs a real peft")
    # PEFT imports torchao for every Linear when installed; some release pairs do not fit, and none is used here.
    monkeypatch.setattr("peft.tuners.lora.torchao.is_torchao_available", lambda: False)
    from core.training.text_only_load import name_layers_as_full_model

    text, full = _net(False), _net(True)
    full.model.language_model.load_state_dict(text.model.state_dict())
    full.lm_head.load_state_dict(text.lm_head.state_dict())
    x = torch.randn(3, 4)
    plain = text(x)
    model = peft.get_peft_model(text, peft.LoraConfig(r = 2, target_modules = targets))
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(parameter)
    trained = model(x)
    assert not torch.allclose(trained, plain)
    model.save_pretrained(str(tmp_path))

    assert name_layers_as_full_model(str(tmp_path))
    assert not name_layers_as_full_model(str(tmp_path)), "a second pass must change nothing"
    loaded = peft.PeftModel.from_pretrained(full, str(tmp_path))
    assert torch.allclose(loaded(x), trained, atol = 1e-5)
    assert not [n for n, _ in loaded.named_modules() if "visual" in n and "lora_" in n]
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".tmp") == []


def _tiny(name):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, f"{name}ForCausalLM"):
        pytest.skip(f"this Transformers release has no {name}")
    text = dict(
        vocab_size = 99,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        pad_token_id = 0,
    )
    if name == "Llama4":
        text.update(num_local_experts = 2, intermediate_size_mlp = 32)
        vision = dict(
            hidden_size = 16,
            intermediate_size = 24,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            image_size = 28,
            patch_size = 14,
            vision_output_dim = 16,
            projector_input_dim = 16,
            projector_output_dim = 16,
        )
    else:
        text.update(
            layer_types = ["full_attention"] * 2,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_experts = 4,
            num_experts_per_tok = 2,
        )
        vision = dict(
            depth = 1, hidden_size = 16, intermediate_size = 24, num_heads = 2, out_hidden_size = 32
        )
    config = getattr(transformers, f"{name}Config")(text_config = text, vision_config = vision)
    config.text_config.use_cache = (
        False  # Transformers 5.5 asks the cache for a linear attention layer
    )
    full = getattr(transformers, f"{name}ForConditionalGeneration")(config).float().eval()
    decoder = getattr(transformers, f"{name}ForCausalLM")(config.text_config).float().eval()
    if name == "Llama4":
        decoder.load_state_dict(full.language_model.state_dict())
    else:
        decoder.model.load_state_dict(full.model.language_model.state_dict())
        decoder.lm_head.load_state_dict(full.lm_head.state_dict())
    return full, decoder


@pytest.mark.parametrize("name", ["Llama4", "Qwen3_5Moe"])
@pytest.mark.parametrize("targets", [["q_proj", "lm_head"], r"model\.layers\.0\..*q_proj"])
def test_the_finished_lora_of_a_real_family_loads_with_plain_peft(tmp_path, name, targets):
    peft = pytest.importorskip("peft")
    if not hasattr(peft, "PeftModel") or isinstance(peft, MagicMock):
        pytest.skip("needs a real peft")
    from core.training.text_only_load import name_layers_as_full_model

    full, decoder = _tiny(name)
    experts = [
        n.split(".", 3)[-1]
        for n, _ in decoder.named_parameters()
        if n.startswith("model.layers.0.mlp.experts.") and name == "Qwen3_5Moe"
    ]
    x = torch.arange(5, 20)[None]
    config = peft.LoraConfig(r = 2, target_modules = targets, target_parameters = experts or None)
    model = peft.get_peft_model(decoder, config)
    for key, parameter in model.named_parameters():
        if "lora_" in key:
            torch.nn.init.normal_(parameter, std = 0.1)
    with torch.no_grad():
        trained, plain = model(input_ids = x).logits, full(input_ids = x).logits
    assert not torch.allclose(trained, plain, atol = 1e-3)
    model.save_pretrained(str(tmp_path))

    assert name_layers_as_full_model(str(tmp_path), decoder.config.model_type)
    loaded = peft.PeftModel.from_pretrained(full, str(tmp_path)).eval()
    with torch.no_grad():
        assert torch.allclose(loaded(input_ids = x).logits, trained, atol = 1e-4)
    count = lambda m: sum("lora_" in key for key, _ in m.named_parameters())
    assert count(loaded) == count(model)


@pytest.mark.parametrize("name", ["Llama4", "Qwen3_5Moe"])
@pytest.mark.parametrize("saved", [["embed_tokens"], ["model.embed_tokens", "lm_head"]])
def test_trained_embeddings_load_with_plain_peft(tmp_path, name, saved):
    peft = pytest.importorskip("peft")
    if not hasattr(peft, "PeftModel") or isinstance(peft, MagicMock):
        pytest.skip("needs a real peft")
    from core.training.text_only_load import name_layers_as_full_model

    full, decoder = _tiny(name)
    x = torch.arange(5, 20)[None]
    model = peft.get_peft_model(
        decoder, peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = saved)
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(torch.randn_like(parameter) * 0.1)
        trained, plain = model(input_ids = x).logits, full(input_ids = x).logits
    assert not torch.allclose(trained, plain, atol = 1e-3)
    model.save_pretrained(str(tmp_path))
    assert name_layers_as_full_model(str(tmp_path), decoder.config.model_type)
    loaded = peft.PeftModel.from_pretrained(full, str(tmp_path)).eval()
    with torch.no_grad():
        assert torch.allclose(loaded(input_ids = x).logits, trained, atol = 1e-4)
        with loaded.disable_adapter():
            # PEFT writes an unmatched module over the base, which breaks a tied lm_head.
            assert torch.allclose(loaded(input_ids = x).logits, plain, atol = 1e-4)


def test_target_names_stay_inside_the_language_model():
    from core.training.text_only_load import _full_target_modules

    pattern = re.compile(_full_target_modules(["model.layers.0.self_attn.q_proj", "up_proj"], []))
    assert pattern.fullmatch("model.language_model.layers.0.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.7.mlp.up_proj")
    assert not pattern.fullmatch("model.language_model.layers.1.self_attn.q_proj")
    assert not pattern.fullmatch("model.vision_tower.layers.0.self_attn.q_proj")
