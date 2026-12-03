# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL AsyncDistillationTrainer with a fast_inference=True student: served by the model's own vLLM engine (CPU).

The pieces of rl.py are loaded from source, TRL's AsyncDistillation module is a fake mirroring TRL 1.15 - 1.19 where
it matters (URL read in __init__, adapter sync through the module-level save_lora_adapter), and the in-process
server is a fake, so no GPU, vLLM or TRL install is needed.
"""

from __future__ import annotations

import ast
import contextvars
import copy
import functools
import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import pickle
import sys
import textwrap
import types
import warnings
import weakref

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RL_SOURCE_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl.py")
PACKAGE = "trl.experimental.async_distillation"
MODULE = f"{PACKAGE}.async_distillation_trainer"
DEFAULT_URL = "http://localhost:8000"
NAMES = (
    "_without_instance_bound_methods",
    "_fast_inference_engine",
    "_dataset_has_images",
    "_align_vlm_text_config",
    "_allow_moe_parameter_lora",
    "_check_async_grpo_adapter_servable",
    "_check_async_grpo_fast_inference",
    "_start_async_grpo_vllm_server",
    "patch_trl_async_distillation",
)


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message, *a, **k):
        self.messages.append(message)

    warning = warning_once = info


def _load():
    src = open(RL_SOURCE_PATH, encoding = "utf-8").read()
    ns = {
        "os": os,
        "copy": copy,
        "inspect": inspect,
        "textwrap": textwrap,
        "types": types,
        "torch": torch,
        "functools": functools,
        "importlib": importlib,
        "warnings": warnings,
        "weakref": weakref,
        "contextvars": contextvars,
        "logger": _Logger(),
        "Version": __import__("packaging.version", fromlist = ["Version"]).Version,
        "importlib_version": __import__("importlib.metadata", fromlist = ["version"]).version,
        "__name__": "unsloth.models.rl",
        "__package__": "unsloth.models",
    }
    for node in ast.parse(src).body:
        is_constant = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith(("_ASYNC_GRPO_", "_ASYNC_DISTILL_"))
            for t in node.targets
        )
        is_helper = isinstance(node, ast.FunctionDef) and (
            node.name in NAMES
            or node.name.startswith(("_async_grpo_", "_async_distill_", "_patch_async_distill_"))
        )
        if is_constant or is_helper:
            exec(compile(ast.Module([node], []), RL_SOURCE_PATH, "exec"), ns)
    assert all(n in ns for n in NAMES)
    return ns


class _FakeServer:
    started = []

    def __init__(self, model):
        self.model = model
        self.url = f"http://127.0.0.1:5{len(_FakeServer.started):04d}/secret"
        self.stop_token_ids = []
        self.staged = []
        self.stopped = 0
        self.aborted = 0
        _FakeServer.started.append(self)

    def stage_adapter(self, model, adapter_name, dest_dir):
        self.staged.append((model, adapter_name, dest_dir))
        return True

    def discard_staged(self, model):
        pass

    def abort_all(self):
        self.aborted += 1

    def stop(self):
        self.stopped += 1


class _Tokenizer:
    def __init__(self):
        # What Unsloth's loaders add per instance: a bound wrapper a spawned process cannot unpickle.
        self.push_to_hub = types.MethodType(lambda self, *a: None, self)


def _fake_module():
    module = types.ModuleType(MODULE)
    module.__spec__ = importlib.machinery.ModuleSpec(MODULE, None)
    calls = {"save": [], "workers": []}
    module._calls = calls

    class AsyncDistillationConfig:
        def __init__(
            self,
            output_dir,
            vllm_server_base_url = DEFAULT_URL,
            teacher_server_urls = None,
            top_k = None,
            top_p = 1.0,
        ):
            self.output_dir = output_dir
            self.vllm_server_base_url = vllm_server_base_url
            self.teacher_server_urls = teacher_server_urls or {"default": "http://localhost:8001"}
            self.top_k = top_k
            self.top_p = top_p

    class VLLMClient:
        def __init__(
            self,
            server_url,
            timeout = 1800.0,
        ):
            self.server_url = server_url.rstrip("/")

    class AsyncRolloutWorker:
        def __init__(self, **kwargs):
            # TRL starts a spawned child with these at train begin: they must unpickle there.
            pickle.loads(pickle.dumps(kwargs["processing_class"]))
            self.kwargs = kwargs
            calls["workers"].append(self)

    def save_lora_adapter(model, accelerator, adapter_name, dest_dir):
        calls["save"].append(dest_dir)

    class AsyncDistillationTrainer:
        lora_sync = True

        def __init__(
            self,
            model,
            args = None,
            train_dataset = None,
            processing_class = None,
            callbacks = None,
            optimizers = (None, None),
            peft_config = None,
        ):
            # TRL 1.15 - 1.19: the student's URL is read here only, by the client and the worker's arguments.
            self.args = args
            self.model = model
            self.accelerator = types.SimpleNamespace(
                num_processes = 1, is_main_process = True, unwrap_model = lambda m: m
            )
            self.eos_token_ids = [2, 7]
            self.model_version = 0
            self._lora_name = "trl-policy"
            self.vllm_client = module.VLLMClient(args.vllm_server_base_url)
            self._lora_sync = AsyncDistillationTrainer.lora_sync
            self.rollout_worker = module.AsyncRolloutWorker(
                vllm_server_url = args.vllm_server_base_url,
                teacher_server_urls = args.teacher_server_urls,
                processing_class = processing_class,
                lora_name = self._lora_name if self._lora_sync else None,
            )

        def _sync_weight_lora(self, t0):
            version = self.model_version + 1
            module.save_lora_adapter(
                self.model, self.accelerator, "default", f"/o/trl-policy-v{version}"
            )
            self.model_version = version
            return t0, t0, t0

        def train(self):
            return "trained"

    module.AsyncDistillationConfig = AsyncDistillationConfig
    module.AsyncDistillationTrainer = AsyncDistillationTrainer
    module.AsyncRolloutWorker = AsyncRolloutWorker
    module.VLLMClient = VLLMClient
    module.save_lora_adapter = save_lora_adapter
    module.select_adapter_sync = lambda *a, **k: True
    return module


@pytest.fixture
def patched(monkeypatch):
    module = _fake_module()
    for name in ("trl", "trl.experimental"):
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            fake = types.ModuleType(name)
            fake.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
            fake.__path__ = []
            monkeypatch.setitem(sys.modules, name, fake)
    package = types.ModuleType(PACKAGE)
    package.__spec__ = importlib.machinery.ModuleSpec(PACKAGE, None, is_package = True)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, PACKAGE, package)
    monkeypatch.setitem(sys.modules, MODULE, module)
    _FakeServer.started = []
    ns = _load()
    ns["_start_async_grpo_vllm_server"] = _FakeServer
    ns["patch_trl_async_distillation"]()
    ns["patch_trl_async_distillation"]()  # idempotent
    return module, ns


class _Peft(torch.nn.Module):
    def __init__(self, fast_inference = True):
        super().__init__()
        self.lora = torch.nn.Parameter(torch.zeros(2))
        self.config = types.SimpleNamespace(_name_or_path = "org/tiny-student")
        self.peft_config = {"default": object()}
        if fast_inference:
            self.vllm_engine = object()
        self.load_lora = lambda *a, **k: None


def _dataset():
    return [{"prompt": [{"role": "user", "content": "hi"}]}]


def test_fast_inference_student_is_served_in_process(patched):
    module, _ = patched
    config = module.AsyncDistillationConfig("o")
    trainer = module.AsyncDistillationTrainer(
        _Peft(), config, train_dataset = _dataset(), processing_class = None
    )
    (server,) = _FakeServer.started
    # TRL's client and the rollout process both talk to the model's own engine, not to localhost:8000.
    assert trainer.vllm_client.server_url == server.url
    (worker,) = module._calls["workers"]
    assert worker.kwargs["vllm_server_url"] == server.url
    assert worker.kwargs["teacher_server_urls"] == {"default": "http://localhost:8001"}
    # A reused config is left pointing where the user put it.
    assert config.vllm_server_base_url == DEFAULT_URL
    assert server.stop_token_ids == [2, 7]
    assert trainer._unsloth_vllm_server is server
    assert trainer.train() == "trained" and server.aborted == 1


def test_adapter_sync_hands_tensors_to_the_engine(patched):
    module, _ = patched
    model = _Peft()
    trainer = module.AsyncDistillationTrainer(
        model, module.AsyncDistillationConfig("o"), _dataset(), None
    )
    (server,) = _FakeServer.started
    trainer._sync_weight_lora(0.0)
    assert server.staged == [(model, "default", "/o/trl-policy-v1")]
    assert module._calls["save"] == [], "the adapter went through safetensors files"
    # Outside the trainer's own sync, the module-level save writes files as before.
    module.save_lora_adapter(model, trainer.accelerator, "default", "/elsewhere")
    assert module._calls["save"] == ["/elsewhere"]


def test_default_config_is_built_and_served(patched):
    module, _ = patched
    trainer = module.AsyncDistillationTrainer(_Peft(), train_dataset = _dataset())
    (server,) = _FakeServer.started
    assert trainer.vllm_client.server_url == server.url
    assert trainer.args.output_dir == "tiny-student-AsyncDistillation"


def test_external_server_and_plain_students_keep_trl(patched):
    module, _ = patched
    config = module.AsyncDistillationConfig("o", vllm_server_base_url = "http://gpu-box:8000")
    trainer = module.AsyncDistillationTrainer(_Peft(), config, _dataset(), None)
    assert trainer.vllm_client.server_url == "http://gpu-box:8000"
    trainer = module.AsyncDistillationTrainer(
        _Peft(fast_inference = False), module.AsyncDistillationConfig("o"), _dataset(), None
    )
    assert trainer.vllm_client.server_url == DEFAULT_URL
    assert _FakeServer.started == []
    trainer._sync_weight_lora(0.0)
    assert module._calls["save"] == ["/o/trl-policy-v1"]


def test_refusals_stop_the_server(patched, monkeypatch):
    module, ns = patched
    full_model = _Peft()
    del full_model.peft_config
    with pytest.raises(ValueError, match = "get_peft_model"):
        module.AsyncDistillationTrainer(full_model, module.AsyncDistillationConfig("o"), _dataset())
    assert _FakeServer.started == []
    images = [{"prompt": [{"role": "user", "content": [{"type": "image"}]}]}]
    with pytest.raises(ValueError, match = "image prompts"):
        module.AsyncDistillationTrainer(_Peft(), module.AsyncDistillationConfig("o"), images)
    # TRL chose the merged NCCL sync (e.g. DoRA): that would write the shared base weights.
    monkeypatch.setattr(module.AsyncDistillationTrainer, "lora_sync", False)
    with pytest.raises(ValueError, match = "plain LoRA adapter"):
        module.AsyncDistillationTrainer(
            _Peft(), module.AsyncDistillationConfig("o"), _dataset(), None
        )
    (server,) = _FakeServer.started
    assert server.stopped == 1


def test_trl_without_adapter_sync_is_refused(monkeypatch):
    # TRL 1.14 AsyncDistillation syncs merged weights over NCCL only.
    module = _fake_module()
    del module.select_adapter_sync
    monkeypatch.setitem(sys.modules, MODULE, module)
    _FakeServer.started = []
    ns = _load()
    ns["_start_async_grpo_vllm_server"] = _FakeServer
    trainer_class = module.AsyncDistillationTrainer
    ns["_patch_async_distill_fast_inference"](module, trainer_class)
    with pytest.raises(ValueError, match = "TRL >= 1.15"):
        trainer_class(_Peft(), module.AsyncDistillationConfig("o"), _dataset())
    assert _FakeServer.started == []


def test_rollout_worker_gets_a_tokenizer_its_process_can_unpickle(patched):
    module, _ = patched
    tokenizer = _Tokenizer()
    config = module.AsyncDistillationConfig("o", vllm_server_base_url = "http://gpu-box:8000")
    module.AsyncDistillationTrainer(_Peft(fast_inference = False), config, _dataset(), tokenizer)
    (worker,) = module._calls["workers"]
    assert "push_to_hub" not in vars(worker.kwargs["processing_class"])
    assert "push_to_hub" in vars(tokenizer), "the user's tokenizer was modified"
