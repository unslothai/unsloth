# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import ast  # noqa: E402
import importlib  # noqa: E402
import types  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import pytest  # noqa: E402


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
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

WORKER = _BACKEND / "core" / "training" / "worker.py"

BRANCHES = {
    "text": {},
    "vlm": {"is_vlm": True},
    "audio_vlm": {"is_audio_vlm": True},
    "csm": {"_audio_type": "csm"},
    "whisper": {"_audio_type": "whisper"},
    "snac": {"_audio_type": "snac"},
    "diffusion": {"diffusion_lm_profile": "llada"},
}


@pytest.fixture
def peft_calls(monkeypatch):
    calls = []

    class _FakeFast:
        @staticmethod
        def get_peft_model(model, **kwargs):
            calls.append(kwargs)
            return model

    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.__spec__ = None
    fake_unsloth.FastModel = _FakeFast
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    monkeypatch.setattr(tmod, "FastLanguageModel", _FakeFast)
    monkeypatch.setattr(tmod, "FastVisionModel", _FakeFast)
    return calls


@pytest.mark.parametrize("branch", list(BRANCHES))
def test_lora_init_uses_the_requested_seed(peft_calls, branch):
    t = tmod.UnslothTrainer()
    t.model = types.SimpleNamespace(config = types.SimpleNamespace(), named_modules = lambda: iter(()))
    for attr, value in BRANCHES[branch].items():
        setattr(t, attr, value)

    assert t.prepare_model_for_training(use_lora = True, random_state = 42)

    assert [c["random_state"] for c in peft_calls] == [42]


_DEFAULT_TARGETS = list(tmod._STUDIO_DEFAULT_TARGETS)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, None),
        ({"target_modules": []}, None),
        ({"auto_vision_targets": True, "target_modules": _DEFAULT_TARGETS}, None),
        ({"auto_vision_targets": True, "target_modules": _DEFAULT_TARGETS[::-1]}, None),
        ({"auto_vision_targets": True, "target_modules": ["q_proj"]}, ["q_proj"]),
        ({"auto_vision_targets": True, "target_modules": ["all-linear"]}, "all-linear"),
        ({"auto_vision_targets": False}, _DEFAULT_TARGETS),
        ({"target_modules": _DEFAULT_TARGETS}, _DEFAULT_TARGETS),
    ],
)
def test_vision_lora_targets(peft_calls, kwargs, expected):
    t = tmod.UnslothTrainer()
    t.is_vlm = True
    t.model = types.SimpleNamespace(config = types.SimpleNamespace())

    assert t.prepare_model_for_training(finetune_mlp_modules = False, **kwargs)
    (call,) = peft_calls
    assert call["target_modules"] == expected
    assert call["finetune_vision_layers"] is True
    assert call["finetune_mlp_modules"] is False


@pytest.fixture
def audio_calls(peft_calls):
    import torch
    def run(**switches):
        t = tmod.UnslothTrainer()
        t.is_audio_vlm = True
        t.model = torch.nn.ModuleDict(
            {
                name: torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2)})
                for name in ("vision_tower", "audio_tower", "language_model")
            }
        )
        t.model.config = types.SimpleNamespace()
        assert t.prepare_model_for_training(**switches), t.training_progress.error
        return peft_calls[-1]

    return run


def test_audio_run_without_the_switch_keeps_its_target_modules(audio_calls):
    call = audio_calls(target_modules = ["all-linear"], finetune_vision_layers = False)
    assert call["target_modules"] == "all-linear"
    assert audio_calls()["target_modules"] == _DEFAULT_TARGETS
    assert not {"finetune_audio_layers", "exclude_modules"} & set(call)


def test_audio_switches_all_on_change_nothing(audio_calls):
    for targets in (["all-linear"], ["q_proj"]):
        old = audio_calls(target_modules = targets)
        assert audio_calls(target_modules = targets, finetune_audio_layers = True) == old


@pytest.mark.parametrize("part", ["vision", "audio", "language"])
def test_an_audio_run_leaves_out_the_part_that_is_off(audio_calls, part):
    import re

    call = audio_calls(
        target_modules = [],
        **{"finetune_audio_layers": True, f"finetune_{part}_layers": False},
    )
    assert call["target_modules"] is None and call["finetune_audio_layers"] is True
    left_out = {
        name
        for name in ("vision_tower.q_proj", "audio_tower.q_proj", "language_model.q_proj")
        if re.fullmatch(call["exclude_modules"], name)
    }
    assert [name.split("_")[0] for name in left_out] == [part]


def test_an_audio_run_with_a_list_drops_the_modules_that_are_off(audio_calls):
    call = audio_calls(
        target_modules = ["q_proj", "up_proj"],
        finetune_audio_layers = True,
        finetune_mlp_modules = False,
    )
    assert call["target_modules"] == ["q_proj"] and call["exclude_modules"] is None
    # The list picks by name in every part, so the family filters of core stay out of it.
    assert call["finetune_audio_layers"] is False and call["finetune_mlp_modules"] is True


@pytest.mark.parametrize("checkpointing", ["none", "unsloth"])
@pytest.mark.parametrize("language", [True, False])
def test_vision_only_lora_keeps_a_gradient_for_chats_without_pictures(
    peft_calls, language, checkpointing
):
    enabled = []
    t = tmod.UnslothTrainer()
    t.is_vlm = True
    t.model = types.SimpleNamespace(
        config = types.SimpleNamespace(),
        named_modules = lambda: iter(()),
        enable_input_require_grads = lambda: enabled.append(True),
    )

    assert t.prepare_model_for_training(
        finetune_language_layers = language, use_gradient_checkpointing = checkpointing
    )

    assert bool(enabled) is (not language and checkpointing == "none")


def test_lora_init_seed_defaults_to_3407(peft_calls):
    t = tmod.UnslothTrainer()
    t.model = types.SimpleNamespace(config = types.SimpleNamespace())

    assert t.prepare_model_for_training(use_lora = True)

    assert [c["random_state"] for c in peft_calls] == [3407]


def test_worker_seeds_every_lora_adapter_from_random_seed():
    tree = ast.parse(WORKER.read_text(encoding = "utf-8"))
    lora_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "prepare_model_for_training"
        and any(
            k.arg == "use_lora" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in node.keywords
        )
    ]
    assert len(lora_calls) >= 2
    for call in lora_calls:
        seed = next((k.value for k in call.keywords if k.arg == "random_state"), None)
        assert seed is not None and "random_seed" in ast.unparse(
            seed
        ), f"worker.py:{call.lineno} builds a LoRA adapter without the run's random_seed"
