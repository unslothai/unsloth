# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2: scoring the reference with another adapter or none must leave training exactly as it was."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_eval_before_train_gloo import _model, _rows  # noqa: E402
from test_fsdp2_native_trainer_args_gloo import _install_wrapped_trainer_init  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port, _stub_unsloth_save  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402

ARMS = ("first", "ref_adapter", "after_policy", "evaluate", "evaluate_first", "gathered", "off")


@contextlib.contextmanager
def _ref_adapter(model):
    model.set_adapter("ref")
    try:
        yield
    finally:
        model.set_adapter("default")


def _run(native, arm, tmp):
    from torch.distributed.tensor import DTensor
    from transformers import Trainer, TrainingArguments

    class RefTrainer(Trainer):
        calls = 0

        def reference(self, model, inputs):
            switch = _ref_adapter(model) if arm == "ref_adapter" else model.disable_adapter()
            with torch.no_grad(), switch:
                model(**inputs)

        def compute_loss(self, model, inputs, *args, **kwargs):
            # As GRPO: the reference of a whole window is scored before its first micro-batch.
            if arm in ("first", "ref_adapter", "gathered", "off") and self.calls % 2 == 0:
                self.reference(model, inputs)
            self.calls += model.training
            loss = super().compute_loss(model, inputs, *args, **kwargs)
            if arm == "after_policy":  # as DPO and KTO
                self.reference(model, inputs)
            return loss

        def prediction_step(self, model, inputs, *args, **kwargs):
            self.reference(model, inputs)
            return super().prediction_step(model, inputs, *args, **kwargs)

    os.environ["UNSLOTH_FSDP2_RESHARD_AFTER_FORWARD"] = "0" if arm == "gathered" else "1"
    os.environ["UNSLOTH_FSDP2_ADAPTER_FLAGS"] = "0" if arm == "off" else "1"
    model = _model(True)
    if arm in ("ref_adapter", "control"):
        model.add_adapter("ref", model.peft_config["default"])
        model.set_adapter("default")
    args = TrainingArguments(
        output_dir = os.path.join(tmp, arm),
        report_to = [],
        use_cpu = True,
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        gradient_accumulation_steps = 2,
        max_steps = 2,
        learning_rate = 1e-2,
        lr_scheduler_type = "constant",
        optim = "adamw_torch",
        weight_decay = 0.0,
        save_strategy = "no",
        eval_strategy = "steps" if arm == "evaluate" else "no",
        eval_steps = 1,
        disable_tqdm = True,
        remove_unused_columns = False,
        dataloader_drop_last = True,
        seed = 0,
    )
    rows = _rows()
    trainer = RefTrainer(model = model, args = args, train_dataset = rows, eval_dataset = rows[:4])
    assert native.is_native_fsdp2(trainer.model)
    shards = {n: p for n, p in trainer.model.named_parameters() if isinstance(p, DTensor)}
    flags = {n: p.requires_grad for n, p in shards.items()}
    if arm == "evaluate_first":
        trainer.evaluate()
    trainer.train()
    flipped = [n for n, p in shards.items() if p.requires_grad != flags[n]]
    final = {n: p.full_tensor().detach().clone() for n, p in shards.items() if ".ref." not in n}
    return {"flipped": len(flipped), "final": final}


def _flag_calls(native):
    """The flags of the shards after each call, with a forward before it, against the same calls on an unsharded model."""

    def freeze(model):
        model.set_requires_grad("default", False)

    def unfreeze(model):
        model.set_requires_grad("default", True)

    def raises(model):
        with pytest.raises(ZeroDivisionError), model.disable_adapter():
            model(**batch)
            raise ZeroDivisionError

    def nested(model):
        with model.disable_adapter(), model.disable_adapter():
            model(**batch)

    batch = {"input_ids": torch.arange(3, 19)[None]}
    os.environ.update(UNSLOTH_FSDP2_RESHARD_AFTER_FORWARD = "0", UNSLOTH_FSDP2_ADAPTER_FLAGS = "1")
    plain = _model(True)
    model = native.shard_model(_model(True), native.FSDP2Config(param_dtype = torch.float32))
    shards = dict(model.named_parameters())
    wrong = []
    for call in (freeze, unfreeze, raises, nested):
        for m in (plain, model):
            with torch.no_grad():
                m(**batch)
                call(m)
        want = {n: p.requires_grad for n, p in plain.named_parameters()}
        if want != {n: p.requires_grad for n, p in shards.items()}:
            wrong.append(call.__name__)
    return wrong


def _worker(rank, world, port, out, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        native = _load_native()
        _stub_unsloth_save()
        _install_wrapped_trainer_init()
        from unsloth.models._fast_disable_adapter import STATS, patch_peft_disable_adapter

        assert patch_peft_disable_adapter()
        control = _run(native, "control", tmp)["final"]
        res = {}
        for arm in ARMS:
            got = _run(native, arm, tmp)
            res[arm] = (
                got["flipped"],
                max((got["final"][n] - control[n]).abs().max().item() for n in control),
            )
        assert STATS["fast"] == 0 and STATS["peft"], STATS
        assert _flag_calls(native) == []
        out.put((rank, res))
    except Exception:
        import traceback
        out.put((rank, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


def test_reference_scoring_keeps_adapter_gradients(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch.multiprocessing as mp
    from peft import PeftModel

    out = mp.get_context("spawn").Queue()
    mp.start_processes(
        _worker,
        args = (2, _free_port(), out, str(tmp_path)),
        nprocs = 2,
        join = True,
        start_method = "spawn",
    )
    results = dict(out.get(timeout = 5) for _ in range(2))
    for rank, r in results.items():
        assert isinstance(r, dict), r
        print("REFERENCE", rank, r)
        flipped, diff = r.pop("off")
        if hasattr(PeftModel, "_reenable_on_fsdp_shards"):  # PEFT 0.22+ reaches the shards itself
            assert (flipped, diff) == (0, 0.0)
        else:
            assert flipped and diff > 1e-4, "the switch must bring the lost gradients back"
        assert all(x == (0, 0.0) for x in r.values()), r


def test_unknown_fsdp2_internals_warn_and_do_not_raise(monkeypatch):
    _load_native()
    from unsloth.models import _fast_disable_adapter as fast

    class Fsdp2(torch.nn.Module):
        def _get_fsdp_state(self):
            return object()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(fast, "_fsdp2_type", lambda: Fsdp2)
    with pytest.warns(UserWarning, match = "_fsdp_param_group"):
        fast._flag_shards(torch.nn.Sequential(Fsdp2()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fast._flag_shards(torch.nn.Sequential(torch.nn.Linear(2, 2)))
