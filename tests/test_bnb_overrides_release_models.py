# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A second training in the same process starts without the first model: under an 8-bit Adam / AdamW the Trainer
registers the embeddings in bitsandbytes' process-wide GlobalOptimManager, which kept their weights after the delete."""

import contextlib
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
    assert held.pid2config[id(own)] == {"lr": 1e-2} and held.pid2config[id(keep.weight)] == shared


def test_a_parameter_override_that_shares_the_dict_outlives_the_module(manager):
    _fix().hold_module_overrides_weakly()
    held = manager.get_instance()
    shared, own = {"optim_bits": 32}, torch.nn.Parameter(torch.zeros(3))
    gone = torch.nn.Embedding(4, 4)
    held.register_module_override(gone, "weight", shared)
    held.override_config(own, key_value_dict = shared)
    _check_overrides(held, [gone.weight, own])
    held.register_parameters([gone.weight, own])
    del gone
    gc.collect()
    assert not held.module_weight_config_triple
    assert held.pid2config == {id(own): shared} and held.index2config == {(0, 1): shared}


def test_a_manager_converted_after_its_first_step_forgets_too(manager):
    held = manager.get_instance()
    gone = torch.nn.Embedding(4, 4)
    held.register_module_override(gone, "weight", {"optim_bits": 32})
    _check_overrides(held, [gone.weight])
    _fix().hold_module_overrides_weakly()
    del gone
    gc.collect()
    assert not held.module_weight_config_triple
    assert not held.pid2config and not held.index2config


def test_nothing_to_do_without_bitsandbytes(monkeypatch):
    monkeypatch.delitem(sys.modules, "bitsandbytes.optim.optimizer", raising = False)
    assert not _fix().hold_module_overrides_weakly()


@contextlib.contextmanager
def _real_manager(fixed):
    """The installed bitsandbytes with a fresh manager, with or without the fix."""
    pytest.importorskip("transformers")
    cls = pytest.importorskip("bitsandbytes.optim.optimizer").GlobalOptimManager
    saved = (cls.initialize, cls._instance)
    while hasattr(cls.initialize, "__wrapped__"):  # an imported unsloth has applied the fix already
        cls.initialize = cls.initialize.__wrapped__
    cls._instance = None
    try:
        if fixed:
            assert _fix().hold_module_overrides_weakly()
        yield cls.get_instance()
    finally:
        cls.initialize, cls._instance = saved


def _optimizer(tmp_path, peft = False):
    """A tiny Llama and what the real Trainer.create_optimizer builds for it under adamw_bnb_8bit."""
    import transformers

    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, vocab_size = 512,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    if peft:
        peft = pytest.importorskip("peft")
        lora = peft.LoraConfig(
            target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "lm_head"]
        )
        model = peft.get_peft_model(model, lora)
    args = transformers.TrainingArguments(
        output_dir = str(tmp_path), optim = "adamw_bnb_8bit", report_to = [], use_cpu = True
    )
    trainer = transformers.Trainer(model = model, args = args)
    return model, trainer, transformers.Trainer.create_optimizer(trainer)


@pytest.mark.parametrize("fixed", [True, False])
def test_the_trainer_lets_go_of_the_embeddings(fixed, tmp_path):
    """Without the fix the weights stay."""
    with _real_manager(fixed) as manager:
        weights = []
        for _ in range(2):
            model, trainer, optimizer = _optimizer(tmp_path)
            assert len(manager.module_weight_config_triple) == (1 if fixed else len(weights) + 1)
            weights.append(weakref.ref(model.model.embed_tokens.weight))
            del model, trainer, optimizer
            gc.collect()
        assert [w() is None for w in weights] == [fixed, fixed]


def _step(
    model,
    optimizer,
    steps = 2,
):
    for _ in range(steps):
        ids = torch.arange(24).view(2, 12)
        model(input_ids = ids, labels = ids).loss.backward()
        try:
            optimizer.step()
        except (RuntimeError, NotImplementedError, AssertionError) as error:
            if any(state for state in optimizer.state.values()):
                raise
            pytest.skip(f"this bitsandbytes has no 8-bit AdamW for the CPU: {error}")
        optimizer.zero_grad()
        gc.collect()


def _trained(model, name):
    return next(
        m.weight for n, m in model.named_modules()
        if name in n and getattr(getattr(m, "weight", None), "requires_grad", False)
    )  # fmt: skip


def _state_type(model, optimizer, name):
    return optimizer.state[_trained(model, name)]["state1"].dtype


@pytest.mark.parametrize("peft", [False, True], ids = ["full", "modules_to_save"])
def test_an_embedding_that_trains_keeps_its_32_bit_state(peft, tmp_path):
    results = []
    for fixed in (True, False):
        with _real_manager(fixed) as manager:
            model, trainer, optimizer = _optimizer(tmp_path, peft)
            _step(model, optimizer)
            assert _state_type(model, optimizer, "embed_tokens") == torch.float32
            assert _state_type(model, optimizer, "lm_head") == torch.uint8  # the 8-bit path did run
            assert any(
                m.weight is _trained(model, "embed_tokens")
                for m, _, _ in manager.module_weight_config_triple
            )
            results.append([p.detach().clone() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_two_models_at_once_keep_their_own_settings(tmp_path):
    """The second model is deleted between two steps of the first."""
    results = []
    for fixed in (True, False):
        with _real_manager(fixed) as manager:
            first, trainer, optimizer = _optimizer(tmp_path)
            second, *others = _optimizer(tmp_path)
            assert len(manager.module_weight_config_triple) == 2
            _step(first, optimizer)
            _step(second, others[1])
            assert _state_type(second, others[1], "embed_tokens") == torch.float32
            gone = weakref.ref(second.model.embed_tokens.weight)
            del second, others
            gc.collect()
            assert (gone() is None) == fixed
            assert len(manager.module_weight_config_triple) == (1 if fixed else 2)
            _step(first, optimizer)
            weight = first.model.embed_tokens.weight
            assert optimizer.state[weight]["state1"].dtype == torch.float32
            assert manager.pid2config[id(weight)] == {"optim_bits": 32}
            results.append([p.detach().clone() for p in first.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_a_weight_that_moved_to_another_module_keeps_its_setting(manager):
    _fix().hold_module_overrides_weakly()
    held = manager.get_instance()
    old, new = torch.nn.Embedding(4, 4), torch.nn.Embedding(4, 4)
    held.register_module_override(old, "weight", {"optim_bits": 32})
    new.weight = old.weight
    del old
    gc.collect()
    _check_overrides(held, [new.weight])
    assert held.pid2config[id(new.weight)] == {"optim_bits": 32}
    del new
    gc.collect()
    assert not held.module_weight_config_triple and not held.pid2config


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
