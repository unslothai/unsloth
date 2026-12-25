# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_OFFLOAD_REF_MODEL: the GRPO / RLOO reference lives in host memory between scoring calls."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"
# Loaded from its file: importing the unsloth package needs a GPU and unsloth_zoo.
_spec = importlib.util.spec_from_file_location(
    "_ref_offload_under_test", _MODELS / "ref_offload.py"
)
ref_offload = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref_offload)


class _Trainer:
    def __init__(self, model, ref_model, **args):
        self.model = model
        self.ref_model = ref_model
        self.args = SimpleNamespace(**args)
        self.seen = []

    def _get_per_token_logps_and_entropies(self, model, x):
        weight = model.weight
        self.seen.append((model, weight.data.data_ptr()))
        return model(x), None


def _wrapped_trainer_cls():
    cls = type("T", (_Trainer,), {})
    assert ref_offload.wrap_reference_offload(cls) == ["_get_per_token_logps_and_entropies"]
    # Idempotent.
    assert getattr(cls._get_per_token_logps_and_entropies, "_unsloth_ref_offload", False)
    ref_offload.wrap_reference_offload(cls)
    return cls


def test_reference_scored_from_a_loaded_copy_and_offloaded_after(monkeypatch):
    torch.manual_seed(0)
    policy, ref = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    expected = ref(torch.ones(2, 4)).detach()
    cls = _wrapped_trainer_cls()
    monkeypatch.setattr(ref_offload, "install_reference_offload", lambda trainer: None)
    trainer = cls(policy, ref)
    # CPU stands in for the GPU: load() makes a fresh copy, offload() puts the host tensor back.
    state = ref_offload.HostResidentParameters(ref, torch.device("cpu"))
    state.offload()
    setattr(ref, ref_offload._STATE, state)
    host_ptr = ref.weight.data.data_ptr()
    assert host_ptr == state.entries[0][1].data_ptr()
    before = ref_offload.ENGAGED_COUNT

    out, _ = trainer._get_per_token_logps_and_entropies(ref, torch.ones(2, 4))
    assert torch.equal(out, expected)
    assert trainer.seen[-1][1] != host_ptr  # scored from the loaded copy
    assert ref.weight.data.data_ptr() == host_ptr and not state.resident
    assert ref_offload.ENGAGED_COUNT == before + 1

    # The policy is never touched.
    trainer._get_per_token_logps_and_entropies(policy, torch.ones(2, 4))
    assert ref_offload.ENGAGED_COUNT == before + 1

    # Resident (loaded by hand): passes straight through and stays loaded.
    state.load()
    loaded_ptr = ref.weight.data.data_ptr()
    trainer._get_per_token_logps_and_entropies(ref, torch.ones(2, 4))
    assert ref.weight.data.data_ptr() == loaded_ptr and state.resident
    assert ref_offload.ENGAGED_COUNT == before + 1


def test_reference_offloaded_even_when_scoring_raises():
    ref = torch.nn.Linear(4, 3)
    cls = type("T", (_Trainer,), {})

    def boom(self, model, x):
        raise RuntimeError("boom")

    cls._get_per_token_logps_and_entropies = boom
    ref_offload.wrap_reference_offload(cls)
    trainer = cls(torch.nn.Linear(4, 3), ref)
    state = ref_offload.HostResidentParameters(ref, torch.device("cpu"))
    state.offload()
    setattr(ref, ref_offload._STATE, state)
    with pytest.raises(RuntimeError, match = "boom"):
        trainer._get_per_token_logps_and_entropies(ref, torch.ones(1, 4))
    assert not state.resident and ref.weight.data.data_ptr() == state.entries[0][1].data_ptr()


def test_tied_parameters_move_once():
    module = torch.nn.Module()
    module.a = torch.nn.Linear(4, 4, bias = False)
    module.b = torch.nn.Linear(4, 4, bias = False)
    module.b.weight = module.a.weight
    state = ref_offload.HostResidentParameters(module, torch.device("cpu"))
    assert len(state.entries) == 1
    state.offload()
    state.load()
    assert module.a.weight is module.b.weight


def test_env_off_installs_nothing(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_REF_MODEL", raising = False)
    ref = torch.nn.Linear(4, 3)
    trainer = _Trainer(torch.nn.Linear(4, 3), ref)
    assert ref_offload.install_reference_offload(trainer) is None
    assert getattr(ref, ref_offload._STATE, None) is None


@pytest.mark.parametrize(
    "setup, reason",
    [
        (lambda t: setattr(t.args, "sync_ref_model", True), "sync_ref_model"),
        (lambda t: setattr(t, "is_deepspeed_enabled", True), "DeepSpeed"),
        (lambda t: setattr(t.ref_model, "peft_config", {"default": object()}), "PEFT"),
        (
            lambda t: vars(t).update(_get_per_token_logps_and_entropies = lambda *a: None),
            "instance-bound",
        ),
    ],
)
def test_unsupported_setups_keep_the_reference_resident(monkeypatch, capsys, setup, reason):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_REF_MODEL", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ref = torch.nn.Linear(4, 3)
    trainer = _Trainer(torch.nn.Linear(4, 3), ref, sync_ref_model = False)
    setup(trainer)
    assert ref_offload.install_reference_offload(trainer) is None
    assert reason in capsys.readouterr().out
    assert getattr(ref, ref_offload._STATE, None) is None


def test_cpu_reference_is_declined(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_REF_MODEL", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    trainer = _Trainer(torch.nn.Linear(4, 3), torch.nn.Linear(4, 3), sync_ref_model = False)
    assert ref_offload.install_reference_offload(trainer) is None
    assert "parameters on ['cpu']" in capsys.readouterr().out


def test_rl_wires_the_offload_into_grpo_and_rloo():
    source = (_MODELS / "rl.py").read_text(encoding = "utf-8")
    anchor = source.index("from .ref_offload import wrap_reference_offload")
    assert 'if trainer_file in ("grpo_trainer", "rloo_trainer"):' in source[anchor - 400 : anchor]


class _OOMOnSecondCopy(torch.Tensor):
    def to(self, *args, **kwargs):
        raise torch.OutOfMemoryError("injected: out of memory on parameter 2")


def test_failed_load_rolls_back_and_scoring_retries_clean(monkeypatch):
    torch.manual_seed(0)
    policy, ref = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    expected = ref(torch.ones(2, 4)).detach()
    cls = _wrapped_trainer_cls()
    monkeypatch.setattr(ref_offload, "install_reference_offload", lambda trainer: None)
    trainer = cls(policy, ref)
    state = ref_offload.HostResidentParameters(ref, torch.device("cpu"))
    state.offload()
    setattr(ref, ref_offload._STATE, state)
    hosts = [host for _, host in state.entries]
    good = list(state.entries)
    state.entries = [good[0], (good[1][0], good[1][1].as_subclass(_OOMOnSecondCopy))]
    with pytest.raises(torch.OutOfMemoryError):
        trainer._get_per_token_logps_and_entropies(ref, torch.ones(2, 4))
    assert not state.resident
    for (parameter, _), host in zip(good, hosts):
        assert parameter.data.data_ptr() == host.data_ptr()
    assert trainer.seen == []
    state.entries = good
    out, _ = trainer._get_per_token_logps_and_entropies(ref, torch.ones(2, 4))
    assert torch.equal(out, expected)
    assert not state.resident
    for (parameter, _), host in zip(good, hosts):
        assert parameter.data.data_ptr() == host.data_ptr()


def test_host_copy_asks_for_exact_pinned_blocks(monkeypatch):
    import sys
    import types

    calls = []
    fake = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    fake._maybe_enable_exact_pinned = lambda: calls.append("exact") or True
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", fake)
    empty_like = torch.empty_like

    def pinned(
        tensor,
        pin_memory = False,
        **kwargs,
    ):
        calls.append("pin" if pin_memory else "pageable")
        return empty_like(tensor, **kwargs)

    monkeypatch.setattr(torch, "empty_like", pinned)
    ref_offload.HostResidentParameters(torch.nn.Linear(4, 4), "cpu")
    assert calls == ["exact", "pin", "pin"]


@pytest.mark.parametrize("refused", [False, True])
def test_the_reference_goes_to_ram_in_one_copy(monkeypatch, refused):
    """Pinned memory is asked for before the copy, and a refusal leaves a pageable copy with the same values."""
    module = torch.nn.Linear(16, 8)
    want = {name: p.detach().clone() for name, p in module.named_parameters()}
    asked, empty_like = [], torch.empty_like

    def fake(tensor, **kwargs):
        if kwargs.pop("pin_memory", False):
            asked.append(tuple(tensor.shape))
            if refused:
                raise RuntimeError("CUDA error: out of memory")
        return empty_like(tensor, **kwargs)

    monkeypatch.setattr(torch, "empty_like", fake)
    state = ref_offload.HostResidentParameters(module, "cpu")
    assert asked == [(8, 16), (8,)]
    state.offload()
    assert all(torch.equal(p, want[name]) for name, p in module.named_parameters())
    assert state.nbytes == sum(t.nbytes for t in want.values())
