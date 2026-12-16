# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA+ ratio and PiSSA init reach Core from the training API; embedding training honors early stopping.

Each field is followed from the request model through the route's values, the worker config and the worker's
calls into the trainer, down to the TRL config / get_peft_model keywords.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Union
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from models.training import TrainingStartRequest  # noqa: E402

_TRAINER = _BACKEND / "core" / "training" / "trainer.py"
_WORKER = _BACKEND / "core" / "training" / "worker.py"


def _tree(path):
    return ast.parse(path.read_text(encoding = "utf-8"))


def _function(tree, name):
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def _module_functions(
    path,
    *names,
    namespace = None,
):
    body = [n for n in _tree(path).body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {} if namespace is None else namespace
    exec(compile(ast.Module(body = body, type_ignores = []), str(path), "exec"), namespace)
    return namespace


def _keyword(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _is_config_get(node, key):
    return (
        isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "get"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == key
    )


# ---------------------------------------------------------------- request model


def _request(**kw):
    kw.setdefault("training_type", "LoRA/QLoRA")
    kw.setdefault("format_type", "auto")
    return TrainingStartRequest(model_name = "unsloth/test", **kw)


def test_unset_fields_keep_the_old_behaviour():
    req = _request()
    assert req.loraplus_lr_ratio is None
    assert req.use_pissa is False


@pytest.mark.parametrize("bad", [0, -1, float("inf"), 2000, True])
def test_loraplus_ratio_must_be_a_positive_finite_number(bad):
    with pytest.raises(ValidationError):
        _request(loraplus_lr_ratio = bad)


def test_loraplus_ratio_accepts_the_paper_value():
    assert _request(loraplus_lr_ratio = 16).loraplus_lr_ratio == 16.0


@pytest.mark.parametrize("other", ["use_rslora", "use_loftq", "use_dora"])
def test_pissa_is_one_lora_variant(other):
    with pytest.raises(ValidationError, match = "mutually exclusive"):
        _request(use_pissa = True, **{other: True})


@pytest.mark.parametrize("field", [{"use_pissa": True}, {"loraplus_lr_ratio": 4.0}])
def test_full_finetuning_refuses_lora_only_settings(field):
    with pytest.raises(ValidationError, match = "adapter method"):
        _request(training_type = "Full Finetuning", **field)


# ---------------------------------------------------------------- route -> worker config


def _load_route():
    spec = importlib.util.spec_from_file_location(
        "training_route_module_loraplus_pissa", _BACKEND / "routes" / "training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


def _start(request):
    route = _load_route()
    captured: dict = {}

    class DummyBackend:
        current_job_id = None

        def is_training_active(self):
            return False

        def start_training(self, **kwargs):
            captured.update(kwargs)
            return True

    with (
        patch.object(route, "get_training_backend", return_value = DummyBackend()),
        patch.object(route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(route, "_remote_untrainable_model_format", return_value = None),
        patch.object(route, "load_model_defaults", return_value = {}),
        # The host's own platform gate (no GPU here refuses embedding runs) is not under test.
        patch.object(route, "_validate_training_platform", return_value = None),
        patch(
            "core.inference.get_inference_backend",
            return_value = SimpleNamespace(active_model_name = None),
        ),
        patch(
            "core.export.get_export_backend",
            return_value = SimpleNamespace(current_checkpoint = None),
        ),
    ):
        asyncio.run(route.start_training(request, current_subject = "test-user"))
    return captured


def test_route_forwards_loraplus_and_pissa():
    from core.training.training import _build_training_worker_config

    captured = _start(
        _request(
            training_type = "LoRA/QLoRA",
            load_in_4bit = False,
            loraplus_lr_ratio = 16,
            use_pissa = True,
        )
    )
    assert captured["loraplus_lr_ratio"] == 16.0
    assert captured["use_pissa"] is True
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["loraplus_lr_ratio"] == 16.0
    assert config["use_pissa"] is True


def test_route_leaves_them_off_by_default():
    from core.training.training import _build_training_worker_config

    captured = _start(_request(training_type = "LoRA/QLoRA"))
    assert captured["loraplus_lr_ratio"] is None
    assert captured["use_pissa"] is False
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["loraplus_lr_ratio"] is None
    assert config["use_pissa"] is False


def _refusal(request):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as info:
        _start(request)
    assert info.value.status_code == 400
    return str(info.value.detail)


def test_pissa_on_a_4bit_load_is_a_clear_400():
    detail = _refusal(_request(training_type = "LoRA/QLoRA", load_in_4bit = True, use_pissa = True))
    assert "PiSSA" in detail and "16-bit" in detail


def test_embedding_runs_refuse_pissa_and_loraplus():
    for field in ({"use_pissa": True}, {"loraplus_lr_ratio": 4.0}):
        detail = _refusal(
            _request(
                training_type = "LoRA/QLoRA",
                load_in_4bit = False,
                is_embedding = True,
                **field,
            )
        )
        assert "embedding" in detail


# ---------------------------------------------------------------- worker -> trainer


def test_worker_passes_pissa_to_every_lora_preparation():
    tree = _tree(_WORKER)
    run = _function(tree, "run_training_process")
    calls = [
        n
        for n in ast.walk(run)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "prepare_model_for_training"
        and isinstance(_keyword(n, "use_lora"), ast.Constant)
        and _keyword(n, "use_lora").value is True
    ]
    assert len(calls) == 2, "the CPT and the LoRA preparation"
    for call in calls:
        assert _is_config_get(_keyword(call, "use_pissa"), "use_pissa"), call.lineno


def test_worker_passes_loraplus_to_the_trainer():
    tree = _tree(_WORKER)
    run = _function(tree, "run_training_process")
    calls = [
        n
        for n in ast.walk(run)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "_train_worker"
    ]
    assert calls
    for call in calls:
        assert _is_config_get(_keyword(call, "loraplus_lr_ratio"), "loraplus_lr_ratio"), call.lineno


def test_trainer_puts_loraplus_on_the_trl_config():
    source = _function(_tree(_TRAINER), "_train_worker")
    text = ast.unparse(source)
    assert "config_args['loraplus_lr_ratio'] = float(training_args['loraplus_lr_ratio'])" in text
    # Every trainer whose arguments class lacks the field gets it routed: CSM, SNAC, Whisper and diffusion.
    routed = [
        n
        for n in ast.walk(source)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_route_loraplus"
    ]
    assert len(routed) == 4


# ---------------------------------------------------------------- PiSSA init kwargs


def test_peft_kwargs_for_each_init():
    kwargs = _module_functions(_TRAINER, "_loftq_peft_kwargs")["_loftq_peft_kwargs"]
    assert kwargs(False) == {"loftq_config": None}
    assert kwargs(False, False) == {"loftq_config": None}
    assert kwargs(False, True) == {"init_lora_weights": "pissa", "loftq_config": None}
    assert kwargs(True)["init_lora_weights"] == "loftq"


def _prepare(monkeypatch, quantized, **call):
    tree = _tree(_TRAINER)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_for_training"
    )
    helpers = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.FunctionDef)
            and n.name in ("normalize_gradient_checkpointing", "_loftq_peft_kwargs")
        )
        or (
            isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name)
                and t.id in ("_UNSET", "LOFTQ_SKIPPED_ON_QUANTIZED", "PISSA_NEEDS_16BIT")
                for t in n.targets
            )
        )
    ]
    adapter = Mock(return_value = SimpleNamespace(config = object()))
    namespace = {
        "logger": Mock(),
        "Union": Union,
        "FastLanguageModel": SimpleNamespace(get_peft_model = adapter),
        "_has_quantized_weights": lambda model: quantized,
    }
    monkeypatch.setitem(sys.modules, "unsloth", ModuleType("unsloth"))
    exec(
        compile(ast.Module(body = helpers + [method], type_ignores = []), str(_TRAINER), "exec"),
        namespace,
    )
    progress = Mock()
    instance = SimpleNamespace(
        model = SimpleNamespace(config = object()),
        _audio_type = None,
        is_audio_vlm = False,
        is_vlm = False,
        should_stop = False,
        _update_progress = progress,
        _use_gradient_checkpointing = "unsloth",
        _offload_peft_kwargs = lambda: {},
        qat_scheme = None,
        _qat_peft_kwargs = lambda: {},
        _report_low_precision = lambda: None,
    )
    ok = namespace["prepare_model_for_training"](instance, **call)
    return ok, adapter, progress


def test_pissa_reaches_get_peft_model(monkeypatch):
    ok, adapter, _ = _prepare(monkeypatch, quantized = False, use_pissa = True)
    assert ok is True
    assert adapter.call_args.kwargs["init_lora_weights"] == "pissa"


def test_default_lora_keeps_peft_default_init(monkeypatch):
    ok, adapter, _ = _prepare(monkeypatch, quantized = False)
    assert ok is True
    assert "init_lora_weights" not in adapter.call_args.kwargs


def test_pissa_on_quantized_weights_fails_clearly(monkeypatch):
    ok, adapter, progress = _prepare(monkeypatch, quantized = True, use_pissa = True)
    assert ok is False
    adapter.assert_not_called()
    errors = [c.kwargs.get("error") or "" for c in progress.call_args_list]
    assert any("PiSSA" in e and "16-bit" in e for e in errors)


# ---------------------------------------------------------------- LoRA+ on plain HF trainers


def _route_loraplus(monkeypatch):
    calls = []

    class UnslothTrainer:
        def create_optimizer(self, model = None):
            calls.append((self, self.args.loraplus_lr_ratio))
            return "unsloth-optimizer"

    stub = ModuleType("unsloth.trainer")
    stub.UnslothTrainer = UnslothTrainer
    monkeypatch.setitem(sys.modules, "unsloth", ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.trainer", stub)
    import types as _types

    fn = _module_functions(_TRAINER, "_route_loraplus", namespace = {"types": _types})[
        "_route_loraplus"
    ]
    return fn, UnslothTrainer, calls


def test_plain_trainer_builds_the_loraplus_optimizer(monkeypatch):
    route, _, calls = _route_loraplus(monkeypatch)

    class PlainTrainer:
        def __init__(self):
            self.args = SimpleNamespace()

        def create_optimizer(self, model = None):
            return "plain-optimizer"

    trainer = PlainTrainer()
    route(trainer, 16)
    assert trainer.args.loraplus_lr_ratio == 16.0
    assert trainer.create_optimizer() == "unsloth-optimizer"
    assert calls == [(trainer, 16.0)]


def test_unset_ratio_leaves_the_trainer_alone(monkeypatch):
    route, _, calls = _route_loraplus(monkeypatch)
    trainer = SimpleNamespace(args = SimpleNamespace())
    route(trainer, None)
    assert not hasattr(trainer.args, "loraplus_lr_ratio")
    assert "create_optimizer" not in vars(trainer)


def test_unsloth_trainers_keep_their_own_optimizer(monkeypatch):
    route, UnslothTrainer, _ = _route_loraplus(monkeypatch)

    class Diffusion(UnslothTrainer):
        pass

    trainer = Diffusion()
    trainer.args = SimpleNamespace()
    route(trainer, 8)
    assert trainer.args.loraplus_lr_ratio == 8.0
    assert "create_optimizer" not in vars(trainer)


def test_a_real_hf_training_arguments_takes_the_ratio(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    route, _, calls = _route_loraplus(monkeypatch)

    class HFLike:
        def __init__(self, args):
            self.args = args

        def create_optimizer(self, model = None):
            return "plain-optimizer"

    trainer = HFLike(transformers.TrainingArguments(output_dir = str(tmp_path), report_to = "none"))
    route(trainer, 4)
    assert trainer.args.loraplus_lr_ratio == 4.0
    assert trainer.create_optimizer() == "unsloth-optimizer"


# ---------------------------------------------------------------- export of a PiSSA adapter


def _adapter(tmp_path, init):
    folder = tmp_path / str(init)
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        json.dumps({"init_lora_weights": init}), encoding = "utf-8"
    )
    return str(folder)


def test_export_loads_a_pissa_adapter_on_a_16bit_base(tmp_path):
    from core.export.export import adapter_rewrites_base

    assert adapter_rewrites_base(_adapter(tmp_path, "pissa"))
    assert adapter_rewrites_base(_adapter(tmp_path, "pissa_niter_4"))
    assert adapter_rewrites_base(_adapter(tmp_path, "olora"))
    assert not adapter_rewrites_base(_adapter(tmp_path, True))
    assert not adapter_rewrites_base(_adapter(tmp_path, "gaussian"))
    assert not adapter_rewrites_base(str(tmp_path / "missing"))


def test_export_worker_forces_16bit_for_residual_inits():
    load = _function(_tree(_BACKEND / "core" / "export" / "worker.py"), "_handle_load")
    text = ast.unparse(load)
    assert "adapter_rewrites_base(checkpoint_path, fetch=True, hf_token=hf_token)" in text


def test_export_fetches_an_uncached_hub_adapter_config(tmp_path, monkeypatch):
    import huggingface_hub
    from core.export import export
    import utils.utils

    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"init_lora_weights": "pissa"}), encoding = "utf-8")
    calls = []

    def download(
        repo,
        filename,
        revision = None,
        token = None,
    ):
        calls.append((repo, filename, token))
        return str(config)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(utils.utils, "hf_env_offline", lambda: False)

    assert not export.adapter_rewrites_base("someone/pissa-adapter")
    assert calls == []
    assert export.adapter_rewrites_base("someone/pissa-adapter", fetch = True, hf_token = False)
    assert calls == [("someone/pissa-adapter", "adapter_config.json", False)]
    # A missing local folder is never sent to the Hub.
    assert not export.adapter_rewrites_base(str(tmp_path / "missing"), fetch = True)
    assert len(calls) == 1

    def missing(*args, **kwargs):
        raise OSError("404")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing)
    assert not export.adapter_rewrites_base("someone/full-model", fetch = True)
    monkeypatch.setattr(utils.utils, "hf_env_offline", lambda: True)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert not export.adapter_rewrites_base("someone/pissa-adapter", fetch = True)


# ---------------------------------------------------------------- embedding early stopping


def test_embedding_training_attaches_early_stopping():
    run = _function(_tree(_WORKER), "_run_embedding_training")
    calls = [
        n
        for n in ast.walk(run)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "attach_early_stopping"
    ]
    assert len(calls) == 1
    call = calls[0]
    assert isinstance(call.args[0], ast.Name) and call.args[0].id == "trainer"
    assert _is_config_get(call.args[1], "early_stopping_patience")
    text = ast.unparse(run)
    # The best weights are copied back before the save, then freed.
    assert "early_stopping.release_best_weights()" in text


class _FakeTrainer:
    def __init__(self, eval_dataset, strategy):
        self.eval_dataset = eval_dataset
        self.args = SimpleNamespace(eval_strategy = strategy, world_size = 1, output_dir = "/tmp/x")
        self.callbacks = []

    def add_callback(self, callback):
        self.callbacks.append(callback)


def test_attach_needs_patience_and_evaluation():
    pytest.importorskip("transformers")
    from core.training.early_stopping import attach_early_stopping, early_stopping_summary

    assert attach_early_stopping(_FakeTrainer([1], "steps"), 0) is None
    assert attach_early_stopping(_FakeTrainer(None, "steps"), 3) is None
    assert attach_early_stopping(_FakeTrainer([1], "no"), 3) is None
    trainer = _FakeTrainer([1], "steps")
    callback = attach_early_stopping(trainer, 3)
    assert callback is not None and trainer.callbacks == [callback]
    assert callback.patience == 3
    assert early_stopping_summary(None) == ""
    assert early_stopping_summary(callback) == ""


def test_early_stopping_stops_an_embedding_style_eval_loop_and_keeps_the_best_weights():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from core.training.early_stopping import attach_early_stopping, early_stopping_summary

    model = torch.nn.Linear(2, 2)
    trainer = _FakeTrainer([1], "steps")
    callback = attach_early_stopping(trainer, 2)
    control = SimpleNamespace(should_training_stop = False)
    args = trainer.args
    state = SimpleNamespace(global_step = 0, max_steps = 100, is_world_process_zero = True)
    best = None
    for step, loss in enumerate([1.0, 0.9, 0.95, 0.97], start = 1):
        state.global_step = step
        with torch.no_grad():
            model.weight.fill_(float(step))
        if step == 2:
            best = model.weight.detach().clone()
        callback.on_evaluate(args, state, control, metrics = {"eval_loss": loss}, model = model)
    assert control.should_training_stop is True
    assert callback.best_step == 2 and callback.stopped_at == 4
    callback.on_train_end(args, state, control, model = model)
    assert torch.equal(model.weight.detach(), best)
    assert "Stopped early at step 4" in early_stopping_summary(callback)
    assert "step 2" in early_stopping_summary(callback)
    callback.release_best_weights()
