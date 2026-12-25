# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Text training of a vision model loads its text decoder alone, and the finished LoRA still fits the full model."""

from __future__ import annotations

import importlib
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
    except Exception:  # noqa: BLE001 - stub unusable imports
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
    """The real load_model with a recorded loader; returns the kwargs the text loader got."""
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
        {"setup": lambda t: t._fast_inference_kwargs.update(fast_inference = True)},
        {"setup": lambda t: setattr(t, "qat_scheme", "int4")},
    ],
    ids = ["text model", "images", "full finetune", "from a LoRA", "old checkpoint", "vllm", "qat"],
)
def test_every_other_run_loads_the_model_as_before(load, case):
    trainer, text_only = load(**case)
    assert text_only is False
    assert trainer._text_decoder_only is False


def test_a_checkpoint_of_the_full_model_resumes_on_the_full_model(tmp_path):
    from core.training.text_only_load import checkpoint_allows_text_only

    full = _adapter(tmp_path / "full", ["model.language_model.layers.0.self_attn.q_proj"])
    text = _adapter(tmp_path / "text", ["model.layers.0.self_attn.q_proj"])
    assert checkpoint_allows_text_only(None)
    assert checkpoint_allows_text_only(str(text))
    assert not checkpoint_allows_text_only(str(full))
    assert not checkpoint_allows_text_only(str(tmp_path / "missing"))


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
    # PEFT imports torchao for every Linear when it is installed; some pairs of releases do not fit, and none is used here.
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


def test_target_names_stay_inside_the_language_model():
    from core.training.text_only_load import _full_target_modules

    pattern = re.compile(_full_target_modules(["model.layers.0.self_attn.q_proj", "up_proj"], []))
    assert pattern.fullmatch("model.language_model.layers.0.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.7.mlp.up_proj")
    assert not pattern.fullmatch("model.language_model.layers.1.self_attn.q_proj")
    assert not pattern.fullmatch("model.vision_tower.layers.0.self_attn.q_proj")
