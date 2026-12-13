# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CUDA only: the CPU backend leaves TRL's RL trainers unpatched."""

import importlib.util
import inspect
import json
import os
import subprocess
import sys

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_grpo_resume_epoch_order_worker.py"
)


def _load_helper():
    path = os.path.join(ROOT, "unsloth", "utils", "repeat_sampler.py")
    spec = importlib.util.spec_from_file_location("_unsloth_repeat_sampler_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repeat_sampler_class():
    # trl.trainer.utils from 0.22; earlier releases define it in the GRPO trainer module.
    trl_utils = pytest.importorskip("trl.trainer.utils")
    cls = getattr(trl_utils, "RepeatSampler", None)
    if cls is None:
        cls = pytest.importorskip("trl.trainer.grpo_trainer").RepeatSampler
    return cls


def _run(tmp_path, nproc, *extra):
    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"))
    for key in (
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_PARALLEL",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    from tests._rendezvous_port import free_port

    launch = [sys.executable]
    if nproc > 1:
        launch += [
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            str(nproc),
            "--master-port",
            str(free_port()),
        ]
    proc = subprocess.run(
        [*launch, WORKER, str(tmp_path), ROOT, *extra],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 1200,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]


@pytest.mark.parametrize("nproc", [1, 2])
@pytest.mark.parametrize("kind", ["grpo", "rloo"])
def test_resume_after_an_epoch_keeps_the_prompt_order(tmp_path, kind, nproc):
    for name in ("trl", "datasets"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} is not installed")
    import torch

    from real_accelerator import has_real_cuda

    # Other tests spoof torch.cuda process wide; the workers run in fresh processes and need the real devices.
    if not has_real_cuda() or torch.cuda.device_count() < nproc:
        pytest.skip(f"needs {nproc} real CUDA device(s)")
    if kind == "rloo":
        import trl
        config = getattr(trl, "RLOOConfig", None)
        if config is None or "num_generations" not in inspect.signature(config.__init__).parameters:
            pytest.skip("this TRL has the PPO-style RLOO trainer")
    steps_per_epoch = 8 // nproc
    resume_step = steps_per_epoch + 2
    save_steps = resume_step // 2
    _run(tmp_path, nproc, kind, str(save_steps))
    _run(
        tmp_path, nproc, kind, str(save_steps), str(tmp_path / "full" / f"checkpoint-{resume_step}")
    )
    seen = set()
    for rank in range(nproc):
        full = json.loads((tmp_path / f"full_{rank}.json").read_text(encoding = "utf-8"))
        resumed = json.loads((tmp_path / f"resumed_{rank}.json").read_text(encoding = "utf-8"))
        assert full["step"] == resumed["step"] == 2 * steps_per_epoch
        assert resumed["seen"] == full["seen"][resume_step:], (rank, resumed["seen"], full["seen"])
        seen.update(full["seen"][steps_per_epoch:])
        assert full["trainer"].startswith("Unsloth") and full["resumable"], full
        if rank == 0:
            assert resumed["adapter"] == full["adapter"]
    assert seen == set(range(8))


def test_repeat_sampler_set_epoch_keeps_the_uninterrupted_order():
    repeat_sampler = _repeat_sampler_class()
    helper = _load_helper()

    def sampler(**kwargs):
        options = dict(mini_repeat_count = 2, batch_size = 1, repeat_count = 1, shuffle = True, seed = 321)
        options.update(kwargs)
        return repeat_sampler(list(range(8)), **options)

    plain = sampler()
    expected = [list(plain) for _ in range(4)]  # TRL's own order: one draw per epoch
    assert expected[1] != expected[0]
    fixed = helper.make_repeat_sampler_resumable(sampler())
    # Private hook: a public set_epoch would make accelerate skip the dataset's own set_epoch.
    assert not hasattr(fixed, "set_epoch") and callable(fixed._unsloth_set_epoch)
    got = []
    for epoch in range(4):
        fixed._unsloth_set_epoch(epoch)
        fixed._unsloth_set_epoch(epoch)  # the Trainer and Accelerate both call it
        got.append(list(fixed))
    assert got == expected
    for epoch in range(1, 4):
        resumed = helper.make_repeat_sampler_resumable(sampler())
        resumed._unsloth_set_epoch(epoch)
        resumed._unsloth_set_epoch(0)  # accelerate < 1.15: the skip loader sends set_epoch(0) late
        assert list(resumed) == expected[epoch], epoch
    # A sampler that already has set_epoch keeps it; unshuffled or unseeded samplers need nothing.
    own = sampler()
    own.set_epoch = lambda epoch: None
    assert not hasattr(helper.make_repeat_sampler_resumable(own), "_unsloth_set_epoch")
    assert not hasattr(
        helper.make_repeat_sampler_resumable(sampler(shuffle = False)), "_unsloth_set_epoch"
    )
    assert not hasattr(
        helper.make_repeat_sampler_resumable(sampler(seed = None)), "_unsloth_set_epoch"
    )


def test_train_sampler_source_is_wrapped():
    import ast
    import re

    path = os.path.join(ROOT, "unsloth", "models", "rl_replacements.py")
    src = open(path, encoding = "utf-8").read()
    ns = {"re": re}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "rl_trainer_resumable_repeat_sampler":
            exec(compile(ast.Module([node], []), path, "exec"), ns)
    rewrite = ns["rl_trainer_resumable_repeat_sampler"]
    trl_source = (
        "def _get_train_sampler(self, dataset=None):\n"
        "    return RepeatSampler(\n"
        "        data_source=dataset,\n"
        "        batch_size=self.args.generation_batch_size // self.num_generations,\n"
        "        seed=self.args.seed,\n"
        "    )\n"
    )
    wrapped = rewrite("_get_train_sampler", trl_source)
    assert "return _unsloth_make_repeat_sampler_resumable(RepeatSampler(" in wrapped
    assert wrapped.rstrip().endswith("))")
    compile(wrapped, "wrapped", "exec")
    assert rewrite("_get_train_sampler", wrapped) == wrapped
    assert rewrite("_get_eval_sampler", trl_source) == trl_source
    npr = "return _unsloth_grpo_npr_sampler(self, RepeatSampler(a=(1, 2), seed=f(x)))"
    assert rewrite("_get_train_sampler", npr) == (
        "return _unsloth_grpo_npr_sampler(self, _unsloth_make_repeat_sampler_resumable("
        "RepeatSampler(a=(1, 2), seed=f(x))))"
    )
    for trainer in ("grpo_trainer", "rloo_trainer"):
        assert trainer in src.split("for _sampler_trainer in (", 1)[1].split(")", 1)[0]
    trl_getter = (
        "class T:\n"
        "    def get_train_dataloader(self):\n"
        "        return self._get_dataloader(sampler_fn=self._get_train_sampler)\n"
    )
    method = trl_getter.split("\n", 1)[1]
    wrapped = rewrite("get_train_dataloader", method)
    assert "def _unsloth_trl_get_train_dataloader(self):" in wrapped
    assert "    def get_train_dataloader(self, *args, **kwargs):" in wrapped
    assert rewrite("get_train_dataloader", wrapped) == wrapped
    ns = {"_unsloth_forward_repeat_sampler_set_epoch": lambda loader: ("forwarded", loader)}
    exec(compile("class T:\n" + wrapped, "wrapped", "exec"), ns)
    instance = ns["T"]()
    instance._get_dataloader = lambda sampler_fn: "loader"
    instance._get_train_sampler = None
    assert instance.get_train_dataloader() == ("forwarded", "loader")


class _EpochDataset(list):
    def __init__(self, *args):
        super().__init__(*args)
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


def _loader(
    helper,
    repeat_sampler,
    accelerate_data_loader,
    ranks,
    process_index,
    dataset = None,
):
    from torch.utils.data import BatchSampler

    sampler = repeat_sampler(
        list(range(8)), mini_repeat_count = 2, batch_size = 1, repeat_count = 1, shuffle = True, seed = 321
    )
    helper.make_repeat_sampler_resumable(sampler)
    batch_sampler = BatchSampler(sampler, batch_size = 2, drop_last = False)
    if ranks > 1:
        batch_sampler = accelerate_data_loader.BatchSamplerShard(
            batch_sampler, num_processes = ranks, process_index = process_index
        )
    dataset = list(range(8)) if dataset is None else dataset
    dataloader = accelerate_data_loader.DataLoaderShard(dataset, batch_sampler = batch_sampler)
    return helper.forward_repeat_sampler_set_epoch(dataloader)


# Upstream resume orders: transformers 4.x sets the epoch before skip_first_batches, and accelerate < 1.15 builds
# the skip loader at iteration 0 (a late set_epoch(0)); 5.0-5.16 set it on the skip loader only; 5.17+ also on the
# skip loader's inner batch sampler.
@pytest.mark.parametrize("order", ["tf4_old_accelerate", "tf4", "tf5_16", "tf5_17"])
@pytest.mark.parametrize("ranks, process_index", [(1, 0), (2, 0), (2, 1)])
def test_resume_reaches_the_sampler_in_every_trainer_order(order, ranks, process_index):
    repeat_sampler = _repeat_sampler_class()
    accelerate_data_loader = pytest.importorskip("accelerate.data_loader")
    helper = _load_helper()

    def batches(dataloader):
        return [batch.tolist() for batch in dataloader]

    uninterrupted = _loader(helper, repeat_sampler, accelerate_data_loader, ranks, process_index)
    expected = []
    for epoch in range(2):
        uninterrupted.set_epoch(epoch)
        expected.append(batches(uninterrupted))
    assert expected[0] != expected[1]
    original = _loader(helper, repeat_sampler, accelerate_data_loader, ranks, process_index)
    if order.startswith("tf4"):
        original.set_epoch(1)
        resumed = accelerate_data_loader.skip_first_batches(original, 1)
        if order == "tf4_old_accelerate":
            resumed.iteration = 0
    else:
        resumed = accelerate_data_loader.skip_first_batches(original, 1)
        resumed.set_epoch(1)
        if order == "tf5_17":
            inner = getattr(resumed.batch_sampler, "batch_sampler", None)
            if hasattr(inner, "set_epoch"):
                inner.set_epoch(1)
    assert batches(resumed) == expected[1][1:]


@pytest.mark.parametrize("ranks", [1, 2])
def test_dataset_set_epoch_still_runs(ranks):
    repeat_sampler = _repeat_sampler_class()
    accelerate_data_loader = pytest.importorskip("accelerate.data_loader")
    helper = _load_helper()
    dataset = _EpochDataset(range(8))
    dataloader = _loader(helper, repeat_sampler, accelerate_data_loader, ranks, 0, dataset)
    dataloader.set_epoch(1)
    list(dataloader)
    assert 1 in dataset.epochs


def test_no_positive_resampling_subclass_keeps_its_own_stream():
    # No-Positive-Resampling swaps the sampler's class after the generated wrapper ran and draws extra
    # permutations per epoch; restoring the start-of-epoch state would change its uninterrupted order.
    repeat_sampler = _repeat_sampler_class()
    accelerate_data_loader = pytest.importorskip("accelerate.data_loader")
    import torch
    from torch.utils.data import BatchSampler

    helper = _load_helper()

    class _ExtraDraws(repeat_sampler):
        def __iter__(self):
            torch.randperm(self.num_samples, generator = self.generator)
            return super().__iter__()

    def loader(wrapped):
        sampler = repeat_sampler(
            list(range(8)),
            mini_repeat_count = 2,
            batch_size = 1,
            repeat_count = 1,
            shuffle = True,
            seed = 321,
        )
        if wrapped:
            helper.make_repeat_sampler_resumable(sampler)
        sampler.__class__ = _ExtraDraws
        dataloader = accelerate_data_loader.DataLoaderShard(
            list(range(8)), batch_sampler = BatchSampler(sampler, batch_size = 2, drop_last = False)
        )
        return helper.forward_repeat_sampler_set_epoch(dataloader) if wrapped else dataloader

    def epochs(dataloader):
        out = []
        for epoch in range(3):
            dataloader.set_epoch(epoch)
            out.append([batch.tolist() for batch in dataloader])
        return out

    wrapped = loader(True)
    assert not hasattr(wrapped.batch_sampler, "set_epoch")
    assert epochs(wrapped) == epochs(loader(False))
