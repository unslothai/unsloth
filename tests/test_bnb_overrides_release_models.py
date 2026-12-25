# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A second training in the same process starts without the first model: under an 8-bit Adam / AdamW the Trainer
registers the embeddings in bitsandbytes' process-wide GlobalOptimManager, which kept their weights after the delete."""

import gc
import importlib.util
import os
import subprocess
import sys
import weakref

import pytest

torch = pytest.importorskip("torch")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(REPO, "unsloth", "optimizers", "bnb_module_overrides.py")


def _fix():
    spec = importlib.util.spec_from_file_location("_unsloth_bnb_module_overrides_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stand_in():
    path = os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "optim", "optimizer.py")
    source = open(path, encoding = "utf-8").read()
    start = source.index("class GlobalOptimManager:")
    scope = {"torch": torch}
    exec(source[start : source.index("\n\n\n", start)], scope)
    return scope["GlobalOptimManager"]


@pytest.fixture(params = ["bitsandbytes", "stand-in"])
def manager(request, monkeypatch):
    if request.param == "bitsandbytes":
        optimizer = pytest.importorskip("bitsandbytes.optim.optimizer")
        initialize = optimizer.GlobalOptimManager.initialize
        while hasattr(initialize, "__wrapped__"):  # an imported unsloth has applied the fix already
            initialize = initialize.__wrapped__
        body = {"_instance": None, "initialize": initialize}
        cls = type("GlobalOptimManager", (optimizer.GlobalOptimManager,), body)
    else:
        cls = _stand_in()
    module = type(sys)("bitsandbytes.optim.optimizer")
    module.GlobalOptimManager = cls
    monkeypatch.setitem(sys.modules, "bitsandbytes.optim.optimizer", module)
    return cls


def _check_overrides(manager, params):
    """bitsandbytes' Optimizer8bit.check_overrides, which an optimizer runs at its first step."""
    for module, attr, config in manager.module_weight_config_triple:
        for index, p in enumerate(params):
            if p is getattr(module, attr):
                manager.pid2config[id(p)] = config
                manager.index2config[(0, index)] = manager.pid2config[id(p)]


def _train(manager):
    model = torch.nn.Sequential(torch.nn.Embedding(64, 8), torch.nn.Linear(8, 64))
    manager.register_module_override(model[0], "weight", {"optim_bits": 32})
    params = list(model.parameters())
    _check_overrides(manager, params)
    assert manager.index2config[(0, 0)] == manager.pid2config[id(params[0])] == {"optim_bits": 32}
    assert [(m is model[0], a, c) for m, a, c in manager.module_weight_config_triple] == [
        (True, "weight", {"optim_bits": 32})
    ]
    return weakref.ref(model[0].weight)


def test_a_deleted_model_leaves_nothing_behind(manager):
    assert _fix().hold_module_overrides_weakly()
    held = manager.get_instance()
    for _ in range(3):
        weight = _train(held)
        gc.collect()
        assert weight() is None
        assert not held.module_weight_config_triple
        # The next model's first parameter must not inherit the embedding's setting.
        assert not held.pid2config and not held.index2config


def test_the_manager_that_exists_already_is_converted_and_the_fix_applies_once(manager):
    held = manager.get_instance()
    model = torch.nn.Embedding(4, 4)
    held.register_module_override(model, "weight", {"optim_bits": 32})
    fix = _fix()
    assert fix.hold_module_overrides_weakly()
    initialize = manager.initialize
    assert fix.hold_module_overrides_weakly() and manager.initialize is initialize
    assert [m for m, _, _ in held.module_weight_config_triple] == [model]
    held.initialize()
    assert type(held.module_weight_config_triple) is fix.ModuleOverrides
    assert len(held.module_weight_config_triple) == 0


def test_other_settings_stay_when_a_model_goes(manager):
    fix = _fix()
    fix.hold_module_overrides_weakly()
    held = manager.get_instance()
    shared, own = {"optim_bits": 32}, torch.nn.Parameter(torch.zeros(3))
    keep, gone = torch.nn.Embedding(4, 4), torch.nn.Embedding(4, 4)
    held.override_config(own, "lr", 1e-2)
    held.register_module_override(keep, "weight", shared)
    held.register_module_override(gone, "weight", shared)
    _check_overrides(held, [keep.weight, gone.weight, own])
    del gone
    gc.collect()
    assert [m for m, _, _ in held.module_weight_config_triple] == [keep]
    assert held.pid2config[id(own)] == {"lr": 1e-2} and held.pid2config[id(keep.weight)] is shared


def test_nothing_to_do_without_bitsandbytes(monkeypatch):
    monkeypatch.delitem(sys.modules, "bitsandbytes.optim.optimizer", raising = False)
    assert not _fix().hold_module_overrides_weakly()


@pytest.mark.parametrize("fixed", [True, False])
def test_the_trainer_lets_go_of_the_embeddings(fixed, tmp_path):
    """The real Trainer.create_optimizer with the real bitsandbytes; without the fix the weights stay."""
    transformers = pytest.importorskip("transformers")
    optimizer = pytest.importorskip("bitsandbytes.optim.optimizer")
    cls = optimizer.GlobalOptimManager
    saved = (cls.initialize, cls._instance)
    while hasattr(cls.initialize, "__wrapped__"):  # an imported unsloth has applied the fix already
        cls.initialize = cls.initialize.__wrapped__
    cls._instance = None
    try:
        if fixed:
            assert _fix().hold_module_overrides_weakly()
        weights = []
        for _ in range(2):
            config = transformers.LlamaConfig(
                hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
                num_key_value_heads = 2, vocab_size = 64,
            )  # fmt: skip
            model = transformers.LlamaForCausalLM(config)
            args = transformers.TrainingArguments(
                output_dir = str(tmp_path), optim = "adamw_bnb_8bit", report_to = [], use_cpu = True
            )
            trainer = transformers.Trainer(model = model, args = args)
            transformers.Trainer.create_optimizer(trainer)
            assert len(cls.get_instance().module_weight_config_triple) == (
                1 if fixed else len(weights) + 1
            )
            weights.append(weakref.ref(model.model.embed_tokens.weight))
            del model, trainer
            gc.collect()
        assert [w() is None for w in weights] == [fixed, fixed]
    finally:
        cls.initialize, cls._instance = saved


_IMPORTED = """
import gc, os, sys, weakref
if sys.argv[1] == "gpu":
    sys.path.insert(0, sys.argv[2])
    import _zoo_aggressive_cuda_spoof
    _zoo_aggressive_cuda_spoof.apply()
import unsloth, torch, transformers
import bitsandbytes
config = transformers.LlamaConfig(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
                                  num_attention_heads = 2, num_key_value_heads = 2, vocab_size = 64)
model = transformers.LlamaForCausalLM(config)
args = transformers.TrainingArguments(output_dir = sys.argv[3], optim = "adamw_bnb_8bit", report_to = [], use_cpu = True)
trainer = transformers.Trainer(model = model, args = args)
if trainer.args.optim != "adamw_bnb_8bit":
    print("UNSUPPORTED", flush = True)
    os._exit(0)
trainer.create_optimizer()
manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
assert len(manager.module_weight_config_triple) == 1
weight = weakref.ref(model.model.embed_tokens.weight)
del model, trainer
gc.collect()
print("HELD" if weight() is not None else "RELEASED", flush = True)
os._exit(0)
"""


@pytest.mark.parametrize("route", ["cpu", "gpu"])
def test_import_unsloth_applies_it(route, tmp_path):
    for name in ("bitsandbytes", "trl", "peft", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} is not installed")
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([REPO, os.environ.get("PYTHONPATH", "")]))
    # The child takes its route from here, not from what a CI job set for its own tests.
    for name in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH"):
        env.pop(name, None)
    env.update(UNSLOTH_FORCE_CPU = "1" if route == "cpu" else "0", UNSLOTH_CPU_8BIT_OPTIMIZER = "1")
    out = subprocess.run(
        [sys.executable, "-c", _IMPORTED, route, os.path.join(REPO, "tests"), str(tmp_path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    if route == "cpu" and "UNSUPPORTED" in out.stdout.split():
        pytest.skip("this bitsandbytes has no 8-bit AdamW for the CPU")
    assert "RELEASED" in out.stdout.split(), (out.stdout + out.stderr)[-3000:]
