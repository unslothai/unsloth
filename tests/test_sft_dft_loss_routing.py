# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"


def _trainer_class():
    if importlib.util.find_spec("trl") is None:
        pytest.skip("trl not installed")
    import trl.trainer.utils as trl_utils

    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("TRL < 1.15 computes dft through compute_loss_func")
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "sft_trainer_compute_loss"
    ]
    namespace = {"inspect": inspect, "RL_FUNCTIONS": None}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), namespace)
    source = namespace["sft_trainer_compute_loss"](
        "compute_loss", "def compute_loss(self):\n    pass\n"
    )

    class Base:
        def compute_loss(
            self,
            model,
            inputs,
            return_outputs = False,
            num_items_in_batch = None,
        ):
            return ("super", num_items_in_batch)

    # Compiled into a class body so that the zero-argument super() resolves.
    generated = {"os": os, "torch": torch, "Base": Base}
    exec("class Generated(Base):\n" + textwrap.indent(textwrap.dedent(source), "    "), generated)

    class Trainer(generated["Generated"]):
        def __init__(
            self,
            loss_type,
            accepts_loss_kwargs = True,
        ):
            self.args = SimpleNamespace(loss_type = loss_type, average_tokens_across_devices = False)
            self.compute_loss_func = None
            self.label_smoother = None
            self.model_accepts_loss_kwargs = accepts_loss_kwargs
            self.aux_loss_enabled = False

    return Trainer


class _FusedModel:
    def __init__(self):
        self.calls = []
        self.log_probs = torch.tensor([[-0.5, -2.0, 0.0], [-1.0, 0.0, 0.0]], requires_grad = True)
        self.mask = torch.tensor([[True, True, False], [True, False, False]])
        self.aux_loss = None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not kwargs.get("fused_lm_head"):
            assert "labels" not in kwargs
            return SimpleNamespace(logits = torch.zeros(2, 3, 5))
        return SimpleNamespace(
            log_probs = self.log_probs, label_mask = self.mask, aux_loss = self.aux_loss
        )


def _dft(lp, denom):
    return (-(lp * lp.exp())).sum().item() / denom


def test_dft_runs_on_the_fused_head_not_the_nll_loss():
    Trainer = _trainer_class()
    model = _FusedModel()
    loss = Trainer("dft").compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert len(model.calls) == 1, "dft was routed to the NLL forward, so it trains as plain NLL"
    assert model.calls[0].get("fused_lm_head") is True
    assert model.calls[0]["use_cache"] is False
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3))
    loss.backward()
    # The DFT weight exp(log_p) is detached: d/dlp of -lp * sg(exp(lp)) is -exp(lp).
    expected = -model.log_probs.detach().exp() / 3
    assert torch.allclose(model.log_probs.grad, expected)


def test_dft_eval_outputs_carry_logits(monkeypatch):
    # Unsloth's prediction_step sets this only when compute_metrics / predict keep the logits.
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    Trainer = _trainer_class()
    model = _FusedModel()
    loss, outputs = Trainer("dft").compute_loss(
        model, {"input_ids": None, "labels": None}, return_outputs = True, num_items_in_batch = 3
    )
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3))
    assert outputs.logits.shape == (2, 3, 5)
    assert [bool(c.get("fused_lm_head")) for c in model.calls] == [True, False]


def test_dft_loss_only_eval_stays_on_the_fused_head(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RETURN_LOGITS", raising = False)
    model = _FusedModel()
    loss, _ = _trainer_class()("dft").compute_loss(
        model, {"input_ids": None, "labels": None}, return_outputs = True, num_items_in_batch = 3
    )
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3))
    assert [bool(c.get("fused_lm_head")) for c in model.calls] == [True]


def test_dft_eval_adds_the_whole_router_aux_loss():
    trainer = _trainer_class()("dft")
    trainer.aux_loss_enabled, trainer.router_aux_loss_coef = True, 0.5
    model = _FusedModel()
    model.aux_loss, model.training = torch.tensor(0.4), False
    # No current_gradient_accumulation_steps: Trainer sets it only inside the training loop.
    loss = trainer.compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3) + 0.5 * 0.4)
    model.training, trainer.current_gradient_accumulation_steps = True, 4
    loss = trainer.compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3) + 0.5 * 0.4 / 4)


def test_dft_refuses_a_qat_lm_head():
    Trainer = _trainer_class()
    model = _FusedModel()
    head = torch.nn.Linear(4, 5, bias = False)
    head.weight_fake_quantizer = torch.nn.Identity()
    model.get_output_embeddings = lambda: head
    with pytest.raises(NotImplementedError, match = "QAT"):
        Trainer("dft").compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert model.calls == []
    model.get_output_embeddings = lambda: torch.nn.Linear(4, 5, bias = False)
    Trainer("dft").compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert len(model.calls) == 1


def _shared_batch_rank(rank, world, port, queue):
    # A spawned rank imports the real package on the CPU; conftest refuses the CPU fallback by default.
    os.environ.update(
        CUDA_VISIBLE_DEVICES = "", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1", UNSLOTH_FORCE_CPU = "1"
    )
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    import torch.distributed as dist
    import transformers

    dist.init_process_group(
        "gloo", init_method = f"tcp://127.0.0.1:{port}", rank = rank, world_size = world
    )

    def gather(count):
        counts = [torch.zeros_like(count) for _ in range(world)]
        dist.all_gather(counts, count)
        return torch.stack(counts)

    try:
        trainer = _trainer_class()("dft")
        args = trainer.args
        args.average_tokens_across_devices, args.world_size, args.n_gpu = True, world, 1
        trainer.accelerator = SimpleNamespace(
            num_processes = world, gather = gather, parallelism_config = None
        )
        trainer._loss_shifts_labels, trainer.get_tp_size = False, lambda: world
        trainer.get_cp_size = trainer.get_sp_size = lambda: 1
        count = transformers.Trainer._get_num_items_in_batch
        trainer._get_num_items_in_batch = count.__get__(trainer)
        labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
        losses = []
        # accelerate >= 1.10 has a parallelism_config for a tensor parallel model, older releases do not.
        for config in (None, SimpleNamespace(tp_size = world, non_data_parallel_size = world)):
            trainer.accelerator.parallelism_config = config
            items = trainer._get_num_items_in_batch([{"labels": labels}], torch.device("cpu"))
            assert items is not None  # the Trainer swallows errors of the count
            loss = trainer.compute_loss(_FusedModel(), {}, num_items_in_batch = items)
            losses.append(loss.item())
        queue.put(losses)
    except BaseException as e:
        queue.put(repr(e))
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_ranks_with_one_batch_give_its_loss():
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    _trainer_class()
    context = mp.get_context("spawn")
    queue, port = context.Queue(), free_port()
    ranks = [
        context.Process(target = _shared_batch_rank, args = (rank, 2, port, queue)) for rank in range(2)
    ]
    for process in ranks:
        process.start()
    losses = [queue.get(timeout = 300) for _ in ranks]
    for process in ranks:
        process.join()
    # DDP does not average tensor parallel ranks: each one holds the loss of the whole batch.
    assert losses == [[pytest.approx(_dft(_FusedModel().log_probs.detach(), 3))] * 2] * 2


def test_dft_without_loss_kwargs_is_a_per_micro_batch_mean():
    Trainer = _trainer_class()
    model = _FusedModel()
    loss = Trainer("dft", accepts_loss_kwargs = False).compute_loss(model, {}, num_items_in_batch = 100)
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3))


def test_nll_keeps_the_unsloth_path():
    Trainer = _trainer_class()
    model = _FusedModel()
    assert Trainer("nll").compute_loss(model, {}, num_items_in_batch = 7) == ("super", 7)
    assert model.calls == []


def test_dft_with_label_smoothing_still_trains_dft():
    Trainer = _trainer_class()
    trainer = Trainer("dft")
    trainer.label_smoother = lambda *args, **kwargs: pytest.fail("dft was trained as smoothed NLL")
    model = _FusedModel()
    loss = trainer.compute_loss(model, {"input_ids": None}, num_items_in_batch = 3)
    assert [bool(c.get("fused_lm_head")) for c in model.calls] == [True]
    assert loss.item() == pytest.approx(_dft(model.log_probs.detach(), 3))


def test_nll_with_label_smoothing_keeps_the_unsloth_path():
    Trainer = _trainer_class()
    trainer = Trainer("nll")
    trainer.label_smoother = object()
    model = _FusedModel()
    assert trainer.compute_loss(model, {}, num_items_in_batch = 7) == ("super", 7)
    assert model.calls == []
