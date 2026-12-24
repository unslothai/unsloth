# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The automatic int8 LoRA base goes back to bfloat16 at the first step when the micro-batch is too small."""

import types

import pytest
import torch

from unsloth.kernels.fast_lora import lora_first_peft_forward
from unsloth.models import float8_training as f8t


class _State:
    def __init__(self):
        self.offloaded = True
        self.restored = 0

    def restore(self, module):
        # Like Fp8LoRABaseState.restore: a master already on the device is left alone.
        if not self.offloaded:
            return False
        self.restored += 1
        self.offloaded = False
        return True


class _Lora(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.base_layer = torch.nn.Linear(n, n, bias = False, dtype = torch.bfloat16)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(n, 4, bias = False)})


def _auto_model(hidden, auto = True):
    model = torch.nn.Sequential(_Lora(64), _Lora(64))
    model.config = types.SimpleNamespace(hidden_size = hidden)
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    if auto:
        model._unsloth_int8_lora_auto = True
    states = []
    for lora in model:
        state = _State()
        base = lora.base_layer
        base.__dict__["_unsloth_fp8_lora"] = state
        base.__dict__["forward"] = lambda x: x
        base.__dict__["_unsloth_fused_lora_forward"] = object()
        states.append(state)
    model.__dict__["_unsloth_fp8_lora_bases"] = tuple(lora.base_layer for lora in model)
    return model, states


def _ids(batch, seq):
    return {"input_ids": torch.zeros(batch, seq, dtype = torch.long)}


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)


def test_floor_follows_the_measured_crossovers():
    # Qwen3-1.7B (hidden 2048): 1 x 512 measured 0.89-0.94x bf16, 1 x 1024 1.17-1.25x.
    floor = f8t.int8_lora_auto_min_tokens(2048)
    assert 512 < floor <= 1024
    # Qwen3-8B (hidden 4096): 1 x 256 measured 0.86x, 1 x 512 1.10x.
    floor = f8t.int8_lora_auto_min_tokens(4096)
    assert 256 < floor <= 512
    # Wider models amortize the fixed per-call cost over more columns: a lower floor.
    assert f8t.int8_lora_auto_min_tokens(5120) < f8t.int8_lora_auto_min_tokens(4096)
    assert f8t.int8_lora_auto_min_tokens(None) == f8t.int8_lora_auto_min_tokens(2048)


@pytest.mark.parametrize(
    "sms, hidden, wins, loses",
    [
        # RTX 5090 (170 SMs) / RTX 4090 (128): 1.7B 1 x 512 0.94x / 0.89x, 1 x 1024 1.25x / 1.17x.
        (170, 2048, 1024, 512),
        (128, 2048, 1024, 512),
        # RTX 4090 8B: 1 x 256 0.86x, 1 x 512 1.10x.
        (128, 4096, 512, 256),
        # L4 (58 SMs, slower GEMMs amortize the fixed cost sooner): 1.7B 1 x 256 0.96x, 1 x 512 1.05x.
        (58, 2048, 512, 256),
    ],
)
def test_floor_scales_with_the_cards_sm_count(sms, hidden, wins, loses):
    floor = f8t.int8_lora_auto_min_tokens(hidden, sms)
    assert loses < floor <= wins


def test_floor_env_override(monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "0")
    assert f8t.int8_lora_auto_min_tokens(2048) == 0
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "4096")
    assert f8t.int8_lora_auto_min_tokens(4096) == 4096


@pytest.mark.parametrize(
    "hidden, batch, seq",
    [(2048, 1, 512), (2048, 1, 256), (4096, 1, 256)],
)
def test_small_micro_batch_goes_back_to_bf16(capsys, hidden, batch, seq):
    model, states = _auto_model(hidden)
    assert f8t.settle_int8_lora_auto(model, _ids(batch, seq)) == "bf16"
    assert all(s.restored == 1 for s in states)
    for lora in model:
        base = lora.base_layer
        assert "_unsloth_fp8_lora" not in base.__dict__
        assert "forward" not in base.__dict__
        assert base.__dict__["_unsloth_fused_lora_forward"] is lora_first_peft_forward
    assert model.__dict__["_unsloth_fp8_lora_bases"] == ()
    assert model._unsloth_int8_lora_auto is False
    assert "bfloat16" in capsys.readouterr().out
    # for_training's enable_fp8_lora must not convert it again.
    assert f8t.enable_fp8_lora(model) == []
    assert all("_unsloth_fp8_lora" not in lora.base_layer.__dict__ for lora in model)
    # Settled once: a later call is a no-op.
    assert f8t.settle_int8_lora_auto(model, _ids(batch, seq)) is None


@pytest.mark.parametrize(
    "hidden, inputs",
    [
        (2048, _ids(4, 2048)),
        (2048, _ids(1, 1024)),
        (4096, _ids(1, 512)),
        # padding-free / packed rows: one row of concatenated documents
        (2048, {"input_ids": torch.zeros(1, 4096, dtype = torch.long)}),
    ],
)
def test_large_micro_batch_keeps_int8(hidden, inputs):
    model, states = _auto_model(hidden)
    assert f8t.settle_int8_lora_auto(model, inputs) == "int8"
    assert all(s.restored == 0 and s.offloaded for s in states)
    assert all("_unsloth_fp8_lora" in lora.base_layer.__dict__ for lora in model)
    assert model._unsloth_int8_lora_auto is True


def test_explicit_int8_is_never_reverted():
    # UNSLOTH_LORA_BASE_INT8=1 / load_in_8bit = "int8": the user asked for int8.
    model, states = _auto_model(2048, auto = False)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) is None
    assert all(s.restored == 0 for s in states)


def test_env_zero_keeps_int8_at_any_batch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "0")
    model, states = _auto_model(2048)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 64)) == "int8"
    assert all(s.restored == 0 for s in states)


@pytest.mark.parametrize(
    "inputs",
    [None, [{"prompt": "hi"}], {"pixel_values": torch.zeros(1, 3, 4, 4)}],
)
def test_unknown_micro_batch_keeps_int8(inputs):
    # GRPO-style raw prompts, or no token ids: nothing to decide from.
    model, states = _auto_model(2048)
    assert f8t.settle_int8_lora_auto(model, inputs) is None
    assert all(s.restored == 0 for s in states)


def test_inputs_embeds_rows():
    assert f8t._micro_batch_tokens({"inputs_embeds": torch.zeros(2, 300, 8)}) == 600


def test_trainer_settles_once_at_the_first_step(monkeypatch):
    from unsloth.models import _utils

    calls = []
    monkeypatch.setattr(
        f8t, "settle_int8_lora_auto", lambda model, inputs: calls.append((model, inputs))
    )

    class Trainer:
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            return "stepped"

    try:
        _utils.patch_gradient_accumulation_fix(Trainer)
    except Exception:
        pass
    assert getattr(Trainer, "_unsloth_settles_int8_lora_auto", False)
    trainer = Trainer()
    trainer.model = torch.nn.Module()
    first, second = _ids(1, 8), _ids(1, 16)
    assert trainer.training_step(trainer.model, first) == "stepped"
    assert trainer.training_step(trainer.model, second) == "stepped"
    assert calls == [(trainer.model, first)]


def test_keeps_int8_when_the_masters_no_longer_fit(monkeypatch):
    class _SizedState(_State):
        def resident_bytes(self, module):
            return {"fp8": 1 << 20, "int8": 1 << 20, "master_device": 0, "master_host": 4 << 30}

    model, states = _auto_model(2048)
    for lora in model:
        lora.base_layer.__dict__["_unsloth_fp8_lora"].__class__ = _SizedState
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 30, 1 << 34))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    assert not f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (16 << 30, 1 << 34))
    assert f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0))
    # CPU / unknown device: nothing to check.
    assert f8t._int8_masters_fit_on_device(bases, None)


# Follow-ups: the revert is all or nothing and sized against the memory this process may really use.

GIB = 1 << 30


class _HostState(_State):
    """An int8 base whose 16-bit master sits in host RAM: restore moves it to the GPU, offload moves it back."""

    def __init__(
        self,
        master = 4 * GIB,
        codes = 2 * GIB,
        oom_on = None,
    ):
        super().__init__()
        self.master, self.codes, self.oom_on = master, codes, oom_on
        self.device = torch.device("cuda", 0)

    def resident_bytes(self, module):
        host = self.master if self.offloaded else 0
        return {"fp8": self.codes, "int8": self.codes, "master_device": 0, "master_host": host}

    _weight_key = staticmethod(lambda weight: weight.data_ptr())

    def restore(self, module):
        if self.oom_on is not None and self.oom_on == self.restored:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        if self.offloaded:
            module.weight.data = module.weight.data.clone()  # the copy to the GPU
        return super().restore(module)

    def offload(self, module):
        # Host RAM is exhausted too: the roll back must reattach the original host tensors instead.
        raise RuntimeError("pinned host allocation failed")


def _host_model(hidden = 2048, oom_at = None):
    model, _ = _auto_model(hidden)
    states = []
    for i, lora in enumerate(model):
        state = _HostState(oom_on = 0 if i == oom_at else None)
        lora.base_layer.__dict__["_unsloth_fp8_lora"] = state
        states.append(state)
    return model, states


def _gpu(
    monkeypatch,
    free,
    total = 80 * GIB,
    fraction = 1.0,
    reserve = 1 * GIB,
):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a: None)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: fraction, raising = False
    )
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 58)
    monkeypatch.setattr(f8t, "_int8_revert_reserve_bytes", lambda model, inputs: reserve)


def test_fit_honours_the_per_process_memory_fraction(monkeypatch):
    # 40 GiB free on the card, but Studio capped this process at 6 GiB: 8 GiB of masters do not fit.
    model, states = _host_model()
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    _gpu(monkeypatch, 40 * GIB)
    assert f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0), reserve = GIB)
    _gpu(monkeypatch, 40 * GIB, fraction = 6 / 80)
    assert not f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0), reserve = GIB)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) == "int8"
    assert all(s.restored == 0 for s in states)
    assert model._unsloth_int8_lora_auto is True


def test_fit_fails_closed_when_memory_cannot_be_probed(monkeypatch):
    model, states = _host_model()
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    _gpu(monkeypatch, 40 * GIB)

    def _broken(*a):
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _broken)
    assert not f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0), reserve = GIB)
    # No reserve estimate: also keep int8.
    _gpu(monkeypatch, 40 * GIB)
    assert not f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0), reserve = None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _broken)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) == "int8"
    assert all(s.restored == 0 for s in states)


def test_fit_counts_the_first_steps_reserve_and_the_restore_peak(monkeypatch):
    # Two layers: 8 GiB of masters come in before 4 GiB of int8 codes leave.
    model, _ = _host_model()
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    cuda = torch.device("cuda", 0)
    _gpu(monkeypatch, 9 * GIB)
    # Net growth is only 4 GiB, but the masters all land before the codes are freed.
    assert f8t._int8_masters_fit_on_device(bases, cuda, reserve = 0)
    _gpu(monkeypatch, 8 * GIB)
    assert not f8t._int8_masters_fit_on_device(bases, cuda, reserve = 0)
    # After the swap 4 GiB is left; a 6 GiB first-step reserve does not fit, a 3 GiB one does.
    _gpu(monkeypatch, 9 * GIB)
    assert not f8t._int8_masters_fit_on_device(bases, cuda, reserve = 6 * GIB)
    assert f8t._int8_masters_fit_on_device(bases, cuda, reserve = 3 * GIB)


def test_reserve_does_not_block_a_revert_that_frees_memory(monkeypatch):
    # Masters already on the GPU (offload off): the revert only frees the int8 codes.
    model, states = _host_model()
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    for state in states:
        state.offloaded = False
    cuda = torch.device("cuda", 0)
    _gpu(monkeypatch, 0)
    assert f8t._int8_masters_fit_on_device(bases, cuda, reserve = 6 * GIB)
    assert f8t._int8_masters_fit_on_device(bases, cuda, reserve = None)


def test_reserve_uses_the_micro_batch_shape(monkeypatch):
    from unsloth.models import _utils

    seen = []

    def _reserve(
        model,
        seq_len = None,
        trainable = True,
        batch_size = None,
        optim = None,
    ):
        seen.append((seq_len, trainable, batch_size))
        return 7, seq_len

    monkeypatch.setattr(_utils, "_training_reserve_bytes", _reserve)
    monkeypatch.setattr(_utils, "estimate_training_reserve_bytes", object())
    assert f8t._int8_revert_reserve_bytes(object(), _ids(2, 300)) == 7
    assert seen == [(300, True, 2)]
    monkeypatch.setattr(_utils, "estimate_training_reserve_bytes", None)
    assert f8t._int8_revert_reserve_bytes(object(), _ids(2, 300)) is None


def test_oom_mid_restore_rolls_back_to_a_whole_int8_base(monkeypatch, capsys):
    # The second layer's master does not fit: the first goes back to host RAM, both stay int8.
    model, states = _host_model(oom_at = 1)
    hosts = [lora.base_layer.weight.data_ptr() for lora in model]
    _gpu(monkeypatch, 40 * GIB)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) == "int8"
    assert "out of memory" in capsys.readouterr().out
    assert states[0].restored == 1
    assert all(s.offloaded for s in states)
    assert [lora.base_layer.weight.data_ptr() for lora in model] == hosts
    assert [s._key for s in states[:1]] == hosts[:1]
    for lora, state in zip(model, states):
        assert lora.base_layer.__dict__["_unsloth_fp8_lora"] is state
        assert "forward" in lora.base_layer.__dict__
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 2
    assert model._unsloth_int8_lora_auto is True
    assert "_unsloth_int8_lora_auto_small_batch" not in model.__dict__


def test_oom_while_detaching_is_raised_after_the_roll_back(monkeypatch):
    model, states = _host_model()
    _gpu(monkeypatch, 40 * GIB)

    def _oom(model):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    hosts = [lora.base_layer.weight.data_ptr() for lora in model]
    monkeypatch.setattr(f8t, "restore_fp8_lora_for_inference", _oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t.settle_int8_lora_auto(model, _ids(1, 128))
    assert all(s.offloaded and s.restored == 1 for s in states)
    assert [lora.base_layer.weight.data_ptr() for lora in model] == hosts
    assert all("_unsloth_fp8_lora" in lora.base_layer.__dict__ for lora in model)


def test_interrupt_mid_detach_keeps_every_layer_working(monkeypatch):
    # The first layer is already detached (plain 16-bit on the GPU) when the interrupt lands: it keeps its
    # master; the still-int8 layer gets its host master back.
    model, states = _host_model()
    hosts = [lora.base_layer.weight.data_ptr() for lora in model]
    _gpu(monkeypatch, 40 * GIB)

    def _interrupted(model):
        model[0].base_layer.__dict__.pop("_unsloth_fp8_lora")
        raise KeyboardInterrupt

    monkeypatch.setattr(f8t, "restore_fp8_lora_for_inference", _interrupted)
    with pytest.raises(KeyboardInterrupt):
        f8t.settle_int8_lora_auto(model, _ids(1, 128))
    assert model[0].base_layer.weight.data_ptr() != hosts[0]
    assert model[1].base_layer.weight.data_ptr() == hosts[1] and states[1].offloaded


def test_interrupt_inside_a_restore_rolls_that_layer_back(monkeypatch):
    model, states = _host_model()
    hosts = [lora.base_layer.weight.data_ptr() for lora in model]
    _gpu(monkeypatch, 40 * GIB)
    real = _HostState.restore

    def _copied_then_interrupted(self, module):
        real(self, module)
        if self is states[1]:
            raise KeyboardInterrupt

    monkeypatch.setattr(_HostState, "restore", _copied_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        f8t.settle_int8_lora_auto(model, _ids(1, 128))
    assert all(s.offloaded for s in states)
    assert [lora.base_layer.weight.data_ptr() for lora in model] == hosts


def _patched_trainer(monkeypatch, settle):
    from unsloth.models import _utils

    monkeypatch.setattr(f8t, "settle_int8_lora_auto", settle)

    class Trainer:
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            return "stepped"

        def call_model_init(self, trial = None):
            return torch.nn.Module()

    try:
        _utils.patch_gradient_accumulation_fix(Trainer)
    except Exception:
        pass
    assert getattr(Trainer, "_unsloth_settles_int8_lora_auto", False)
    return Trainer


def test_trainer_does_not_swallow_an_oom_from_the_settle(monkeypatch):
    def _oom(model, inputs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    trainer = _patched_trainer(monkeypatch, _oom)()
    trainer.model = torch.nn.Module()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        trainer.training_step(trainer.model, _ids(1, 8))


def test_model_init_gets_its_own_settle(monkeypatch):
    calls = []
    Trainer = _patched_trainer(monkeypatch, lambda model, inputs: calls.append(model))
    if not getattr(Trainer.call_model_init, "_unsloth_marks_ddp_ignores", False):
        pytest.skip(
            reason = "call_model_init is not wrapped on this transformers (no model_init support)"
        )
    monkeypatch.setattr(
        "unsloth.models._utils._tensor_subclass_weights_for_ddp", lambda *a, **k: None
    )
    trainer = Trainer()
    first = trainer.model = torch.nn.Module()
    trainer.training_step(trainer.model, _ids(1, 8))
    second = trainer.model = trainer.call_model_init()
    trainer.training_step(trainer.model, _ids(1, 8))
    assert calls == [first, second] and first is not second


def test_peft_owner_flag_and_zero_token_batch():
    model, _ = _auto_model(2048)

    class _Peft(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.base_model = torch.nn.Module()
            self.base_model.model = inner
            self.peft_config = {"default": object()}

        def get_base_model(self):
            return self.base_model.model

    peft = _Peft(model)
    # An empty micro-batch still settles; the marker 0 must not let for_training convert it again.
    assert (
        f8t.settle_int8_lora_auto(peft, {"input_ids": torch.zeros(1, 0, dtype = torch.long)})
        == "bf16"
    )
    assert peft._unsloth_int8_lora_auto is False
    assert model._unsloth_int8_lora_auto is False
    assert f8t.enable_fp8_lora(peft) == []
    assert f8t.enable_fp8_lora(model) == []


def test_fp16_base_reports_float16(capsys):
    model, _ = _auto_model(2048)
    for lora in model:
        lora.base_layer.half()
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) == "fp16"
    out = capsys.readouterr().out
    assert "float16" in out and "bfloat16" not in out


def _card(monkeypatch, name, cap):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)


@pytest.mark.parametrize(
    "name, cap, hidden, floor",
    [
        # RTX PRO 6000 (188 SMs, full-rate bf16): 4B 1 x 768 0.95x, 8B 1 x 1024 1.00x; 2048 tokens won at both.
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), 2560, 2048),
        ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", (12, 0), 4096, 2048),
        # GeForce and the other measured data-center cards keep the SM-count formula.
        ("NVIDIA GeForce RTX 5090", (12, 0), 4096, None),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 4096, None),
        ("NVIDIA L4", (8, 9), 2560, None),
    ],
)
def test_card_floor(monkeypatch, name, cap, hidden, floor):
    _card(monkeypatch, name, cap)
    got = f8t.int8_lora_auto_min_tokens(hidden, 188, torch.device("cuda", 0))
    assert got == (floor if floor is not None else f8t.int8_lora_auto_min_tokens(hidden, 188))
    # The env override still wins: 0 keeps int8 at any batch.
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "0")
    assert f8t.int8_lora_auto_min_tokens(hidden, 188, torch.device("cuda", 0)) == 0


@pytest.mark.parametrize(
    "batch, seq, want", [(1, 1024, "bf16"), (1, 2048, "int8"), (2, 1024, "int8")]
)
def test_pro_6000_settles_on_its_own_floor(monkeypatch, capsys, batch, seq, want):
    _card(monkeypatch, "NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0))
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 188)
    monkeypatch.setattr(f8t, "_int8_revert_reserve_bytes", lambda model, inputs: 0)
    monkeypatch.setattr(f8t, "_int8_masters_fit_on_device", lambda bases, device, reserve = 0: True)
    model, states = _auto_model(4096)
    for state in states:
        state.device = torch.device("cuda", 0)
    assert f8t.settle_int8_lora_auto(model, _ids(batch, seq)) == want
