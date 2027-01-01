# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import sys
import types

import pytest
import torch
import transformers

from unsloth.utils import attention_dispatch as AD

KEY = (0, torch.float16, 64, 4, 2)


@pytest.fixture
def efficient_env(monkeypatch):
    monkeypatch.setattr(AD, "_PACKED_EFFICIENT_OK", {})
    monkeypatch.setattr(AD, "_PACKED_BLOCK_PREP", [None])
    monkeypatch.delenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", raising = False)
    return monkeypatch


def test_efficient_opt_in_is_read_on_every_call(efficient_env):
    assert AD._packed_efficient_ok_eager(*KEY) is False
    assert KEY not in AD._PACKED_EFFICIENT_OK
    AD._PACKED_EFFICIENT_OK[KEY] = True
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    assert AD._packed_efficient_ok_eager(*KEY) is True
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "0")
    assert AD._packed_efficient_ok_eager(*KEY) is False


def test_efficient_route_honours_a_disabled_mem_efficient_backend(efficient_env):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    AD._PACKED_EFFICIENT_OK[KEY] = True
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        assert AD._packed_efficient_ok_eager(*KEY) is False
    assert AD._packed_efficient_ok_eager(*KEY) is True


def test_efficient_probe_does_not_cache_an_oom(efficient_env):
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    efficient_env.setattr(AD, "_EFFICIENT_OPS", object())

    def oom(*a, **k):
        raise torch.OutOfMemoryError("simulated")

    efficient_env.setattr(torch, "Generator", oom)
    assert AD._packed_efficient_ok_eager(*KEY) is False
    assert KEY not in AD._PACKED_EFFICIENT_OK


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _layer():
    config = types.SimpleNamespace(num_attention_heads = 4, num_key_value_heads = 2)
    layer = torch.nn.Module()
    layer.self_attn = types.SimpleNamespace(config = config, head_dim = 16, attention_dropout = 0.0)
    return layer.train()


@pytest.mark.parametrize("total, compiled", [(1, False), (2, True)])
def test_one_token_rows_keep_the_stock_forward(efficient_env, total, compiled):
    """The mem-efficient backward rejects the max_seqlen 2 carrier a 1-token row would get."""
    efficient_env.setattr(AD, "_packed_block_kernel", lambda layer, hidden: True)
    hidden = torch.zeros(1, total, 64, dtype = torch.float16).as_subclass(_CudaLooking)
    lengths = torch.tensor([total])
    out = AD.prepare_packed_block(_layer(), hidden, {"packed_seq_lengths": lengths})
    assert (out is not None) == compiled


def test_prepare_cache_rechecks_the_efficient_policy(efficient_env):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    verdicts = []

    def kernel(layer, hidden):
        verdicts.append(AD._packed_efficient_ok_eager(*KEY))
        return verdicts[-1]

    efficient_env.setattr(AD, "_packed_block_kernel", kernel)
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    AD._PACKED_EFFICIENT_OK[KEY] = True
    hidden = torch.zeros(1, 8, 64, dtype = torch.float16).as_subclass(_CudaLooking)
    lengths = torch.tensor([3, 5])
    layer = _layer()
    assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is not None
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is None
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "0")
    assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is None


def _trl_trainer(name):
    """The class a user gets: Unsloth replaces TRL's with its own, under another name."""
    import trl

    if hasattr(trl, name):
        return getattr(trl, name)
    return getattr(pytest.importorskip(f"trl.experimental.{name[:-7].lower()}"), name)


class _Model(torch.nn.Module):
    def __init__(
        self,
        devices = ("cuda:0",),
        **config,
    ):
        super().__init__()
        self.config = types.SimpleNamespace(**config)
        self.devices = devices

    def parameters(self, recurse = True):
        return iter([types.SimpleNamespace(device = torch.device(d)) for d in self.devices])


def _run(
    kind = None,
    max_steps = 350,
    step = 0,
    accumulation = 4,
    n_gpu = 1,
    batch = 2,
    packing = False,
    **model,
):
    """1,400 micro batches of 2 rows, as one device in native Windows trains them."""
    trainer = object.__new__(kind or _trl_trainer("SFTTrainer"))
    trainer.state = transformers.TrainerState(max_steps = max_steps, global_step = step)
    trainer.args = types.SimpleNamespace(
        gradient_accumulation_steps = accumulation,
        n_gpu = n_gpu,
        per_device_train_batch_size = batch,
        packing = packing,
    )
    trainer.model = _Model(**model)
    return trainer


@pytest.fixture
def windows(efficient_env):
    """Native Windows with an RTX 5090, and a way to start a run there."""
    from unsloth.models import _gc_train_scope

    running = []
    efficient_env.setattr(AD, "_PACKED_EFFICIENT_RUN", [None, False])
    efficient_env.setattr(
        _gc_train_scope, "active_trainer", lambda: running[-1] if running else None
    )
    efficient_env.setattr(sys, "platform", "win32")
    efficient_env.setattr(torch.version, "hip", None)
    efficient_env.setattr(torch.cuda, "is_available", lambda: True)
    efficient_env.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    efficient_env.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    efficient_env.delenv("WORLD_SIZE", raising = False)

    def train(trainer):
        running.append(trainer)
        return AD._packed_efficient_wanted()

    train.patch = efficient_env
    return train


def test_long_runs_on_windows_compile_their_packed_rows(windows):
    assert AD._packed_efficient_wanted() is False  # no run
    assert windows(_run()) == "auto"
    assert windows(_run(max_steps = 1400, accumulation = 1)) == "auto"
    for short in (dict(max_steps = 349), dict(step = 1), dict(accumulation = 3), dict(max_steps = 0)):
        assert windows(_run(**short)) is False, short


@pytest.mark.parametrize("batch, steps", [(1, 350), (2, 350), (3, 350), (4, 100), (8, 100)])
def test_larger_batches_repay_the_compile_earlier(windows, batch, steps):
    assert windows(_run(batch = batch, max_steps = steps)) == "auto"
    assert windows(_run(batch = batch, max_steps = steps - 1)) is False


def test_a_subclass_of_the_trainer_counts_as_one(windows):
    class Mine(_trl_trainer("SFTTrainer")):
        pass

    assert windows(_run(Mine)) == "auto"


def test_every_layer_of_every_batch_is_compiled_without_a_switch(windows):
    """Only the kernel probe, which needs a card, is answered by hand."""
    windows.patch.setattr(AD, "_packed_varlen_ok_eager", lambda *a, **k: False)
    windows.patch.setattr(AD, "_PACKED_EFFICIENT_OK", {(None, torch.float16, 16, 4, 2): True})
    windows.patch.delenv("UNSLOTH_TORCH_VARLEN", raising = False)
    layers = [_layer() for _ in range(6)]
    hidden = torch.zeros(1, 1400, 64, dtype = torch.float16).as_subclass(_CudaLooking)

    def compiled(trainer, batches = 5):
        windows(trainer)
        before = dict(AD.PACKED_BLOCK_STATS)
        for step in range(batches):
            trainer.state.global_step += step > 0
            rows = {"packed_seq_lengths": torch.tensor([300, 350, 350, 400])}
            for layer in layers:
                AD.prepare_packed_block(layer, hidden, rows)
        return tuple(AD.PACKED_BLOCK_STATS[k] - before[k] for k in ("compiled", "eager"))

    assert compiled(_run(batch = 4, max_steps = 100)) == (30, 0)
    assert compiled(_run(batch = 4, max_steps = 99)) == (0, 30)
    assert compiled(_run(batch = 4, max_steps = 500, step = 401)) == (0, 30)  # resumed
    assert compiled(_run(batch = 4, max_steps = 500, step = 400)) == (30, 0)


def test_the_answer_holds_for_the_whole_run(windows):
    trainer = _run()
    assert windows(trainer) == "auto"
    trainer.state.global_step = 349
    assert AD._packed_efficient_wanted() == "auto"


@pytest.mark.parametrize(
    "other",
    [
        "linux",
        "flash",
        "card",
        "cards",
        "split",
        "ranks",
        "moe",
        "packing",
        "GRPOTrainer",
        "GKDTrainer",
    ],
)
def test_what_was_not_measured_keeps_its_blocks_uncompiled(windows, other):
    patch, trainer = windows.patch, _run()
    if other == "linux":
        patch.setattr(sys, "platform", "linux")
    elif other == "flash":
        patch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    elif other == "card":
        patch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    elif other == "cards":
        trainer = _run(n_gpu = 2)
    elif other == "split":
        trainer = _run(devices = ("cuda:0", "cuda:1"))
    elif other == "ranks":
        patch.setenv("WORLD_SIZE", "2")
    elif other == "moe":
        trainer = _run(num_experts = 8)
    elif other == "packing":
        trainer = _run(packing = True)
    else:
        trainer = _run(_trl_trainer(other))
    assert windows(trainer) is False


def test_the_switch_wins_over_the_length_of_the_run(windows):
    windows.patch.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "0")
    assert windows(_run()) is False
    windows.patch.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    assert windows(_run(max_steps = 1)) is True


@pytest.mark.parametrize(
    "lengths, heads, auto",
    [
        ((700, 700), 16, True),
        ((1000, 1500), 16, False),
        ((1500,), 16, False),
        ((600,) * 6, 16, False),
    ],
)
def test_long_documents_keep_cudnn_unless_compiling_was_asked_for(windows, lengths, heads, auto):
    """From heads * length ** 2 = 2 ** 25 the uncompiled blocks train a document faster, through cuDNN."""
    windows.patch.setattr(AD, "_packed_block_kernel", lambda layer, hidden: True)
    layer = _layer()
    layer.self_attn.config.num_attention_heads = heads
    hidden = torch.zeros(1, sum(lengths), 64, dtype = torch.float16).as_subclass(_CudaLooking)
    rows = {"packed_seq_lengths": torch.tensor(lengths)}
    assert windows(_run()) == "auto"
    assert (AD.prepare_packed_block(layer, hidden, rows) is not None) == auto
    windows.patch.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    assert AD.prepare_packed_block(layer, hidden, rows) is not None
