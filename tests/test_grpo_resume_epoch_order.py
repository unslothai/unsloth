# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO resumed after a completed epoch replayed an earlier epoch's prompt order.

TRL's RepeatSampler draws one randperm per epoch from a private seeded generator and has no set_epoch. The
Trainer skips whole epochs on resume and restores only the global RNG, so the resumed epoch drew the first
permutation again: prompts trained twice, others never reached, and a different final adapter. The generated
trainer wraps the sampler with a set_epoch that keeps TRL's uninterrupted order and redraws the skipped
permutations on a jump. The end-to-end runs need CUDA: the CPU backend leaves TRL's RL trainers unpatched."""

import importlib.util
import inspect
import json
import os
import socket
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


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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
    launch = [sys.executable]
    if nproc > 1:
        launch += [
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            str(nproc),
            "--master-port",
            str(_free_port()),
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

    if torch.cuda.device_count() < nproc:
        pytest.skip(f"needs {nproc} CUDA device(s)")
    if kind == "rloo":
        import trl
        config = getattr(trl, "RLOOConfig", None)
        if config is None or "num_generations" not in inspect.signature(config.__init__).parameters:
            pytest.skip("this TRL has the PPO-style RLOO trainer")
    # 8 prompts, one per rank per step: nproc 1 runs 8 steps per epoch, nproc 2 runs 4.
    steps_per_epoch = 8 // nproc
    resume_step = steps_per_epoch + 2  # two updates into the second epoch
    save_steps = resume_step // 2
    _run(tmp_path, nproc, kind, str(save_steps))
    _run(
        tmp_path, nproc, kind, str(save_steps), str(tmp_path / "full" / f"checkpoint-{resume_step}")
    )
    seen = set()
    for rank in range(nproc):
        full = json.loads((tmp_path / f"full_{rank}.json").read_text())
        resumed = json.loads((tmp_path / f"resumed_{rank}.json").read_text())
        assert full["step"] == resumed["step"] == 2 * steps_per_epoch
        assert resumed["seen"] == full["seen"][resume_step:], (rank, resumed["seen"], full["seen"])
        seen.update(full["seen"][steps_per_epoch:])
        # The generated trainer must be the one under test (the CPU backend keeps TRL's own).
        assert full["trainer"].startswith("Unsloth") and full["resumable"], full
        if rank == 0:
            assert resumed["adapter"] == full["adapter"]
    assert seen == set(range(8))


def test_repeat_sampler_set_epoch_keeps_the_uninterrupted_order():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    helper = _load_helper()

    def sampler(**kwargs):
        options = dict(mini_repeat_count = 2, batch_size = 1, repeat_count = 1, shuffle = True, seed = 321)
        options.update(kwargs)
        return trl_utils.RepeatSampler(list(range(8)), **options)

    plain = sampler()
    expected = [list(plain) for _ in range(4)]  # TRL's own order: one draw per epoch
    assert expected[1] != expected[0]
    fixed = helper.make_repeat_sampler_resumable(sampler())
    assert hasattr(fixed, "set_epoch")
    got = []
    for epoch in range(4):
        fixed.set_epoch(epoch)
        fixed.set_epoch(epoch)  # the Trainer and Accelerate both call it
        got.append(list(fixed))
    assert got == expected
    for epoch in range(1, 4):
        resumed = helper.make_repeat_sampler_resumable(sampler())
        resumed.set_epoch(epoch)
        assert list(resumed) == expected[epoch], epoch
    # A sampler that already has set_epoch keeps it; unshuffled or unseeded samplers need nothing.
    own = sampler()
    own.set_epoch = marker = lambda epoch: None
    assert helper.make_repeat_sampler_resumable(own).set_epoch is marker
    assert not hasattr(helper.make_repeat_sampler_resumable(sampler(shuffle = False)), "set_epoch")
    assert not hasattr(helper.make_repeat_sampler_resumable(sampler(seed = None)), "set_epoch")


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
    # No-Positive-Resampling wraps the call first; the resumable wrapper goes inside it.
    npr = "return _unsloth_grpo_npr_sampler(self, RepeatSampler(a=(1, 2), seed=f(x)))"
    assert rewrite("_get_train_sampler", npr) == (
        "return _unsloth_grpo_npr_sampler(self, _unsloth_make_repeat_sampler_resumable("
        "RepeatSampler(a=(1, 2), seed=f(x))))"
    )
    for trainer in ("grpo_trainer", "rloo_trainer"):
        assert trainer in src.split("for _sampler_trainer in (", 1)[1].split(")", 1)[0]
    # Multi process: the dataloader getter is renamed and wrapped so set_epoch reaches the sampler.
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


@pytest.mark.parametrize("process_index", [0, 1])
def test_multi_process_resume_reaches_the_sampler(process_index):
    trl_utils = pytest.importorskip("trl.trainer.utils")
    accelerate_data_loader = pytest.importorskip("accelerate.data_loader")
    from torch.utils.data import BatchSampler

    helper = _load_helper()

    def loader():
        sampler = trl_utils.RepeatSampler(
            list(range(8)),
            mini_repeat_count = 2,
            batch_size = 1,
            repeat_count = 1,
            shuffle = True,
            seed = 321,
        )
        helper.make_repeat_sampler_resumable(sampler)
        shard = accelerate_data_loader.BatchSamplerShard(
            BatchSampler(sampler, batch_size = 2, drop_last = False),
            num_processes = 2,
            process_index = process_index,
        )
        dataloader = accelerate_data_loader.DataLoaderShard(list(range(8)), batch_sampler = shard)
        return helper.forward_repeat_sampler_set_epoch(dataloader)

    def batches(dataloader):
        return [batch.tolist() for batch in dataloader]

    uninterrupted = loader()
    expected = []
    for epoch in range(2):
        uninterrupted.set_epoch(epoch)
        expected.append(batches(uninterrupted))
    assert expected[0] != expected[1]
    # transformers 5.x on resume: skip_first_batches first, then set_epoch on the new loader and its shard.
    resumed = accelerate_data_loader.skip_first_batches(loader(), 2)
    resumed.set_epoch(1)
    if hasattr(resumed.batch_sampler.batch_sampler, "set_epoch"):
        resumed.batch_sampler.batch_sampler.set_epoch(1)
    assert batches(resumed) == expected[1][2:]
