# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""At the end of trainer.train() the 16-bit weights of an int8 LoRA base return to the GPU. When they do not fit beside
the block CUDA graphs, the graphs' pool goes and the weights come back, instead of an error after the last step."""

import types

import pytest
import torch

from unsloth.models import _block_compile as bc
from unsloth.models import float8_training as f8t


@pytest.fixture
def model(monkeypatch):
    layers = [torch.nn.Linear(2, 2) for _ in range(3)]
    out = torch.nn.Sequential(*layers)
    out.__dict__["_unsloth_fp8_lora_bases"] = tuple(layers)
    out.log, out.room = [], 1

    def detach(
        module,
        park = False,
        codes_to = "host",
    ):
        if module in out.log:
            raise AssertionError("restored twice")
        if len(out.log) >= out.room:
            raise torch.cuda.OutOfMemoryError("no room")
        out.log.append(module)

    monkeypatch.setattr(f8t, "_fp8_lora_owner", lambda m: m)
    monkeypatch.setattr(
        f8t, "_load_fp8_lora_kernels", lambda: types.SimpleNamespace(detach_fp8_lora_base = detach)
    )
    return out


def test_restore_frees_the_graph_pool_and_goes_on(model, monkeypatch):
    freed = []

    def free():
        freed.append(len(model.log))
        model.room = 9

    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", free, raising = False)
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert model.log == list(model) and freed == [1]
    assert model.__dict__["_unsloth_fp8_lora_bases"] == ()


def test_a_shortage_that_shows_up_front_frees_before_the_first_weight(model, monkeypatch):
    freed = []
    model.room = 9
    monkeypatch.setattr(
        f8t, "_masters_short_of_room", lambda bases, drop_codes: True, raising = False
    )
    monkeypatch.setattr(
        f8t, "_free_training_only_gpu_memory", lambda: freed.append(len(model.log)), raising = False
    )
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert freed == [0] and model.log == list(model)


def test_restore_that_fits_frees_nothing(model, monkeypatch):
    model.room = 9
    monkeypatch.setattr(
        f8t, "_free_training_only_gpu_memory", lambda: pytest.fail("nothing to free"), raising = False
    )
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert model.log == list(model)


def test_layers_that_do_not_fit_stay_in_int8_without_an_error(model, monkeypatch, capsys):
    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", lambda: None, raising = False)
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert model.__dict__["_unsloth_fp8_lora_bases"] == tuple(model[1:])
    out = capsys.readouterr().out
    assert "2 of 3" in out and "training done so far is kept" in out and "delete the trainer" in out
    # Room again: the next call finishes, and does not restore the first layer twice.
    model.room = 9
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert model.log == list(model) and model.__dict__["_unsloth_fp8_lora_bases"] == ()


def test_training_goes_on_in_int8_after_a_partial_restore(model, monkeypatch):
    """generate() in an eval callback: the next train() attaches the layers that went back to 16 bit again."""
    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", lambda: None, raising = False)
    assert f8t.fp8_lora_attached(model)
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert not f8t.fp8_lora_attached(model)

    def enable(model):
        model.__dict__["_unsloth_fp8_lora_bases"] = tuple(model)
        model.__dict__.pop("_unsloth_fp8_lora_partly_restored")

    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    f8t.reattach_fp8_lora_on_train(model)
    model.train()
    assert f8t.fp8_lora_attached(model) and len(model.__dict__["_unsloth_fp8_lora_bases"]) == 3


def test_a_rollout_raises_at_once_and_frees_nothing(model, monkeypatch):
    monkeypatch.setattr(f8t, "_in_rollout", lambda: True)
    monkeypatch.setattr(f8t, "_int8_rollout_decode", lambda bases: False)
    monkeypatch.setattr(
        f8t,
        "_masters_short_of_room",
        lambda *a, **k: pytest.fail("not for rollouts"),
        raising = False,
    )
    monkeypatch.setattr(
        f8t,
        "_free_training_only_gpu_memory",
        lambda: pytest.fail("not for rollouts"),
        raising = False,
    )
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 3


def test_strict_callers_still_get_the_error(model, monkeypatch):
    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", lambda: None, raising = False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t.restore_fp8_lora_for_inference(model)
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 3


def test_room_is_counted_layer_by_layer(monkeypatch):
    def base(
        gib,
        offloaded = True,
        index = 0,
    ):
        layer = torch.nn.Linear(1, 1)
        layer.__dict__["_unsloth_fp8_lora"] = types.SimpleNamespace(
            offloaded = offloaded,
            device = torch.device("cuda", index),
            resident_bytes = lambda module: {"master_host": 2 * gib, "fp8": gib},
        )
        return layer

    bases = [base(4), base(4), base(4, offloaded = False)]
    for free in (12, 11):
        monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: free)
        # 8 for the first weight, then 4 net + 8 for the second one = 12 when codes stay until their weight is there.
        assert f8t._masters_short_of_room(bases, drop_codes = True) is (free < 12)
        assert f8t._masters_short_of_room(bases, drop_codes = False) is True  # 16
    # A model split over two GPUs: each card holds its own layers only.
    split = [base(4), base(4, index = 1)]
    for second, short in ((8, False), (7, True)):
        free = {0: 8, 1: second}
        monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: free[device.index])
        assert f8t._masters_short_of_room(split, drop_codes = True) is short
        assert f8t._masters_short_of_room(split[::-1], drop_codes = True) is short


def test_a_finished_training_returns_its_result_when_the_mode_switch_fails(capsys, monkeypatch):
    import functools
    import os
    import re

    from unsloth.models import rl

    monkeypatch.delenv("WORLD_SIZE", raising = False)
    source = open(rl.__file__, encoding = "utf-8").read()
    body = source[source.index("def prepare_for_training_mode(f):") :]
    body = body[: re.search(r"\n    return wrapper\n", body).end()]
    scope = dict(functools = functools, os = os, _unsloth_reset_stray_compile_cache = lambda self: None)
    scope["reset_unsloth_gradient_checkpointing_buffers"] = lambda: None
    exec(body, scope)

    class Model:
        training = False

        def for_training(self, **kwargs):
            pass

        def for_inference(self):
            raise RuntimeError("no room")

    trainer = types.SimpleNamespace(model = Model(), args = types.SimpleNamespace())
    train = scope["prepare_for_training_mode"](lambda self: "metrics")
    assert train(trainer) == "metrics" and trainer._unsloth_training_completed
    assert "Training is complete" in capsys.readouterr().out
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError):
        train(trainer)


def test_free_graph_pool_only_with_a_pool(monkeypatch):
    state = {**bc._CUDAGRAPH_STATE, "off": None, "release": None, "managers": {}, "notes": set()}
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", state)
    monkeypatch.setattr(bc, "_release_graph_pool", lambda: state.update(release = "done"))
    assert bc.free_graph_pool("test") is False and state["off"] is None
    state["managers"] = {0: object()}
    assert bc.free_graph_pool("test") is True and state["off"] == "memory"
    # A second call has nothing left to free.
    assert bc.free_graph_pool("test") is False


def test_the_trainer_template_still_formats():
    """The wrapper's source is part of a str.format template: a stray brace leaves every trainer unpatched."""
    import string

    from unsloth.models import rl

    fields = {
        field
        for _, field, _, _ in string.Formatter().parse(rl.RLTrainer_replacement)
        if field is not None
    }
    assert all(field.isidentifier() for field in fields), fields
    assert "Training is complete" in rl.RLTrainer_replacement.format(**{f: "" for f in fields})


_BUILD_EVERY_TRAINER = """
import sys
import unsloth
from unsloth.models import rl

# Without a GPU Unsloth keeps TRL's own SFT trainer: put it back, so SFT and the trainers built on it are generated too.
import trl

cpu = getattr(trl, "SFTTrainer")
if getattr(cpu, "_unsloth_cpu", False):
    own = cpu.__mro__[1]
    cpu._unsloth_cpu = False
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("trl") and module.__dict__.get("SFTTrainer") is cpu:
            module.SFTTrainer = own
rl.PATCHED_TRAINER_BUILD_ERRORS.clear()
rl.patch_trl_rl_trainers()
assert not rl.PATCHED_TRAINER_BUILD_ERRORS, rl.PATCHED_TRAINER_BUILD_ERRORS
built = sorted(name for name in sys.modules if name.startswith("Unsloth") and name.endswith("Trainer"))
print("BUILT", *built)
"""


def test_every_trainer_builds_from_the_template(tmp_path):
    """A failed build only warns and trains with TRL's own trainer, so it is checked by its record."""
    import os
    import subprocess
    import sys

    import trl

    # The parent's UNSLOTH_* switches (set by its own import and the test setup) must not steer this import.
    env = {key: value for key, value in os.environ.items() if not key.startswith("UNSLOTH_")}
    env["UNSLOTH_COMPILE_LOCATION"] = str(tmp_path / "compiled")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (os.getcwd(), *sys.path) if p)
    run = subprocess.run(
        [sys.executable, "-c", _BUILD_EVERY_TRAINER],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    built = next(line for line in run.stdout.splitlines() if line.startswith("BUILT")).split()[1:]
    for name in ("SFT", "DPO", "GRPO", "KTO", "Reward", "RLOO", "ORPO", "CPO"):
        assert f"Unsloth{name}Trainer" in built, (trl.__version__, built)


def test_a_layer_without_room_on_the_gpu_merges_on_the_cpu(monkeypatch):
    """A partly restored layer hands in its int8 / fp8 state as the quant state: its host weight is what merges."""
    from unsloth import save

    gpu = torch.device("cuda", 0)

    class OnGPU(torch.Tensor):
        device = property(lambda self: gpu)

        def cpu(self):
            return self.as_subclass(torch.Tensor)

    class Host(torch.Tensor):
        def to(self, *args, **kwargs):
            if gpu in args:
                raise torch.cuda.OutOfMemoryError("no room")
            return self.as_subclass(torch.Tensor).to(*args, **kwargs)

    class State:
        _unsloth_packed_weight_state = True
        dtype = torch.bfloat16

        def dequantize(self, W):
            return W.to(gpu)

    base = torch.nn.Linear(4, 6, bias = False, dtype = torch.bfloat16)
    base.__dict__["_unsloth_fp8_lora"] = state = State()
    layer = save.Peft_Linear.__new__(save.Peft_Linear)
    torch.nn.Module.__init__(layer)
    layer.base_layer = base
    W, A, B = base.weight.detach(), torch.randn(2, 4), torch.randn(6, 2)
    parts = (W.as_subclass(Host), state, A.as_subclass(OnGPU), B.as_subclass(OnGPU), 2.0, None)
    monkeypatch.setattr(save, "get_lora_master_parameters_bias", lambda layer: parts)
    merged, _ = save._merge_lora(layer, "proj")
    expected = (W.float() + 2.0 * (B @ A)).to(torch.bfloat16)
    assert merged.dtype == torch.bfloat16 and merged.device.type == "cpu"
    torch.testing.assert_close(merged, expected)
