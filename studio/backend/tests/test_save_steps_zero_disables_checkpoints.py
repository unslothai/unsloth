# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import contextlib
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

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
    except Exception:  # noqa: BLE001 - stub unusable imports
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


CASES = [(0, "no", None), (None, "no", None), (25, "steps", 25)]


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    t = tmod.UnslothTrainer()
    t.model_name = "unsloth/csm-1b"
    return t


@pytest.mark.parametrize("save_steps,strategy,steps", CASES)
def test_audio_training_args(trainer, tmp_path, save_steps, strategy, steps):
    transformers = pytest.importorskip("transformers")

    config = trainer._build_audio_training_args(
        {"save_steps": save_steps, "max_steps": 8, "optim": "adamw_torch"}, str(tmp_path)
    )
    assert config["save_strategy"] == strategy
    assert config.get("save_steps") == steps

    config.update(bf16 = False, fp16 = False, use_cpu = True, report_to = [])
    args = transformers.TrainingArguments(**config)
    assert args.save_strategy == strategy
    if steps:
        assert args.save_steps == steps


@pytest.mark.parametrize("save_steps,strategy,steps", CASES)
def test_generic_sft_config_args(trainer, tmp_path, monkeypatch, save_steps, strategy, steps):
    captured = {}

    class _FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class _FakeSFTTrainer:
        def __init__(self, **kwargs):
            pass

        def add_callback(self, cb):
            pass

        def train(self, **kwargs):
            pass

    monkeypatch.setattr(tmod, "SFTConfig", _FakeSFTConfig, raising = False)
    monkeypatch.setattr(tmod, "SFTTrainer", _FakeSFTTrainer, raising = False)
    monkeypatch.setattr(tmod, "resolve_output_dir", lambda p: tmp_path, raising = True)
    monkeypatch.setattr(tmod, "ensure_dir", lambda p: p, raising = True)
    monkeypatch.setattr(tmod, "_drop_hf_stdout_callbacks", lambda trainer: None, raising = True)
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_finalize_training", lambda self, *a, **k: None, raising = True
    )
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_preflight_first_batch", lambda self: None, raising = True
    )

    trainer._audio_type = "bicodec"
    trainer.model = object()
    trainer.tokenizer = object()
    trainer.model_name = "unsloth/spark-tts"

    rows = [{"text": "a"}, {"text": "b"}]
    # Only the captured config matters; let the stubbed-out training unwind.
    with contextlib.suppress(AttributeError, TypeError, ValueError, KeyError):
        trainer._train_worker(
            {"dataset": rows, "final_format": "audio_bicodec"},
            save_steps = save_steps,
            batch_size = 2,
            gradient_accumulation_steps = 1,
            max_steps = 8,
            warmup_steps = 0,
            output_dir = str(tmp_path),
        )

    assert captured, "the config was never built, so this asserts nothing"
    assert captured["save_strategy"] == strategy
    assert captured.get("save_steps") == steps


@pytest.mark.parametrize("save_steps,strategy,steps", CASES)
def test_apply_save_strategy(save_steps, strategy, steps):
    from core.training.training import apply_save_strategy

    kwargs = {}
    apply_save_strategy(kwargs, save_steps)
    assert kwargs["save_strategy"] == strategy
    assert kwargs.get("save_steps") == steps


@pytest.mark.parametrize("save_steps, strategy", [(30, "steps"), (0, "no")])
@pytest.mark.parametrize("limit, expected", [(None, 2), (1, 1), (5, 5), (0, None)])
def test_checkpoint_limit_applies_even_without_periodic_saves(
    save_steps, strategy, limit, expected
):
    transformers = pytest.importorskip("transformers")
    from core.training.training import apply_save_strategy

    base = {"output_dir": "out", "use_cpu": True, "report_to": []}
    kwargs = (
        apply_save_strategy(base, save_steps)
        if limit is None
        else apply_save_strategy(base, save_steps, limit)
    )
    args = transformers.TrainingArguments(**kwargs)
    assert args.save_strategy == strategy
    assert args.save_total_limit == expected


def test_start_request_save_total_limit():
    from models.training import TrainingStartRequest

    fields = TrainingStartRequest.model_fields
    assert fields["save_total_limit"].default == 2
    text = (_BACKEND / "routes/training.py").read_text(encoding = "utf-8")
    assert '"save_total_limit": request.save_total_limit' in text


def _names(node):
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]


def test_embedding_training_uses_shared_save_strategy():
    tree = ast.parse((_BACKEND / "core/training/worker.py").read_text(encoding = "utf-8"))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_run_embedding_training"
    )
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    # The arguments are built either directly or through a wrapper taking the class
    # (unsloth.optimizers.muon.build_training_args), so match the class wherever it is called.
    builds = [
        c
        for c in calls
        if "SentenceTransformerTrainingArguments" in _names(c.func)
        or any(
            isinstance(a, ast.Name) and a.id == "SentenceTransformerTrainingArguments"
            for a in c.args
        )
    ]
    assert len(builds) == 1, [ast.unparse(c) for c in builds]
    build = builds[0]
    assert any(
        k.arg is None and isinstance(k.value, ast.Name) and k.value.id == "training_args_kwargs"
        for k in build.keywords
    ), ast.unparse(build)
    saves = [
        c
        for c in calls
        if isinstance(c.func, ast.Name)
        and c.func.id == "apply_save_strategy"
        and [ast.unparse(a) for a in c.args[:2]] == ["training_args_kwargs", "save_steps_val"]
    ]
    assert saves and all(
        c.lineno < build.lineno for c in saves
    ), "save strategy is not applied before the arguments are built"
