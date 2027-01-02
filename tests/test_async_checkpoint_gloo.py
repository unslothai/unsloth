# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STEPS = 6
SAVE_STEPS = 2


def _module():
    name = "_test_async_checkpoint"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "unsloth/models/_async_checkpoint.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Data(torch.utils.data.Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.ids = torch.randint(0, 128, (64, 16), generator = g)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "labels": self.ids[i]}


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    return LlamaForCausalLM(config)


def _trainer(
    output_dir,
    use_async,
    ddp = False,
    eval_dataset = None,
    **overrides,
):
    from transformers import Trainer, TrainingArguments

    kwargs = dict(
        output_dir = str(output_dir),
        per_device_train_batch_size = 4,
        max_steps = STEPS,
        save_strategy = "steps",
        save_steps = SAVE_STEPS,
        learning_rate = 1e-2,
        optim = "adamw_torch",
        lr_scheduler_type = "linear",
        warmup_steps = 2,
        logging_steps = 1,
        report_to = "none",
        seed = 3407,
        data_seed = 3407,
        use_cpu = True,
        dataloader_num_workers = 0,
        disable_tqdm = True,
    )
    if ddp:
        kwargs["ddp_backend"] = "gloo"
    kwargs.update(overrides)
    trainer = Trainer(
        model = _model(),
        args = TrainingArguments(**kwargs),
        train_dataset = _Data(),
        eval_dataset = eval_dataset,
    )
    if use_async:
        assert _module().install_async_checkpoint(trainer)
    return trainer


def _checkpoint(directory):
    out = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if name.endswith(".safetensors"):
            out[name] = safetensors_torch.load_file(path)
        elif name == "training_args.bin":
            out[name] = None
        elif name.endswith((".pt", ".pth", ".bin")):
            out[name] = torch.load(path, weights_only = False)
        elif name == "trainer_state.json":
            with open(path, encoding = "utf-8") as f:
                out[name] = json.load(f)
        else:
            out[name] = None
    return out


def _equal(
    a,
    b,
    where = "",
):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, where
        assert torch.equal(a, b), f"{where}: tensors differ"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{where}: keys {set(a) ^ set(b)}"
        for key in a:
            _equal(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{where}[{i}]")
    elif type(a).__module__ == "numpy" and hasattr(a, "shape"):
        import numpy as np
        assert np.array_equal(a, b), where
    elif isinstance(a, float) and a != a:
        assert b != b, where
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _checkpoints(root):
    return sorted(
        (p for p in os.listdir(root) if p.startswith("checkpoint-")),
        key = lambda p: int(p.split("-")[1]),
    )


def _no_temp_files(root):
    for dirpath, _, files in os.walk(root):
        assert not [f for f in files if f.endswith(".unsloth-tmp")], (dirpath, files)


@pytest.fixture
def async_on(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ASYNC_CHECKPOINT", "1")
    m = _module()
    for key in m.ASYNC_CHECKPOINT_STATS:
        m.ASYNC_CHECKPOINT_STATS[key] = type(m.ASYNC_CHECKPOINT_STATS[key])(0)
    return m


def _slow_writes(
    monkeypatch,
    m,
    seconds = 0.3,
):
    real = m._atomic
    threads = []

    def slow(write, path):
        threads.append(threading.current_thread().name)
        time.sleep(seconds)
        return real(write, path)

    monkeypatch.setattr(m, "_atomic", slow)
    return threads


def test_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_ASYNC_CHECKPOINT", raising = False)
    trainer = _trainer(tmp_path / "off", use_async = False)
    assert _module().install_async_checkpoint(trainer) is False
    assert "_save_checkpoint" not in trainer.__dict__


def test_async_files_match_sync_while_training_moves_on(async_on, monkeypatch, tmp_path):
    m = async_on
    sync = _trainer(tmp_path / "sync", use_async = False)
    sync.train()
    threads = _slow_writes(monkeypatch, m)
    run = _trainer(tmp_path / "async", use_async = True)
    run.train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_saves"] == 2, m.ASYNC_CHECKPOINT_STATS
    assert m.ASYNC_CHECKPOINT_STATS["deferred_files"] == 4, m.ASYNC_CHECKPOINT_STATS
    assert threads and set(threads) == {"unsloth-async-checkpoint"}, threads
    assert (
        _checkpoints(tmp_path / "sync")
        == _checkpoints(tmp_path / "async")
        == [
            "checkpoint-2",
            "checkpoint-4",
            "checkpoint-6",
        ]
    )
    for name in _checkpoints(tmp_path / "sync"):
        a = _checkpoint(tmp_path / "sync" / name)
        b = _checkpoint(tmp_path / "async" / name)
        _equal(a, b, name)
    _no_temp_files(tmp_path / "async")


def test_training_resumes_after_the_host_copy_not_after_the_write(async_on, monkeypatch, tmp_path):
    from transformers import TrainerCallback

    m = async_on
    delay = 1.0
    writes = []
    real = m._atomic

    def slow(write, path):
        start = time.perf_counter()
        time.sleep(delay)
        real(write, path)
        writes.append((os.path.basename(os.path.dirname(path)), start, time.perf_counter()))

    monkeypatch.setattr(m, "_atomic", slow)
    steps = {}

    class Clock(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            steps.setdefault(state.global_step + 1, time.perf_counter())

    run = _trainer(tmp_path / "async", use_async = True)
    run.add_callback(Clock())
    run.train()
    ckpt2 = [w for w in writes if w[0] == "checkpoint-2"]
    assert len(ckpt2) == 2, writes
    write_done = max(end for _, _, end in ckpt2)
    # Step 3 began before checkpoint-2's last file write started.
    assert steps[3] < write_done - delay, (steps, writes)
    stall = m.ASYNC_CHECKPOINT_STATS["snapshot_s"] / m.ASYNC_CHECKPOINT_STATS["deferred_saves"]
    write = m.ASYNC_CHECKPOINT_STATS["write_s"] / m.ASYNC_CHECKPOINT_STATS["deferred_saves"]
    print("ASYNC_STALL_PER_SAVE_S", round(stall, 4), "WRITE_PER_SAVE_S", round(write, 4))
    assert stall < delay <= write, m.ASYNC_CHECKPOINT_STATS


def test_resume_from_background_checkpoint_is_bitwise(async_on, monkeypatch, tmp_path):
    m = async_on
    full = _trainer(tmp_path / "full", use_async = False)
    full.train()
    _slow_writes(monkeypatch, m)
    first = _trainer(tmp_path / "async", use_async = True)
    first.train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_saves"] == 2
    resumed = _trainer(tmp_path / "async", use_async = True)
    resumed.train(resume_from_checkpoint = str(tmp_path / "async" / "checkpoint-4"))
    for (name, a), b in zip(full.model.state_dict().items(), resumed.model.state_dict().values()):
        assert torch.equal(a, b), name
    losses = lambda t: [h["loss"] for h in t.state.log_history if "loss" in h]  # noqa: E731
    assert losses(resumed) == losses(full)[-len(losses(resumed)) :]


def test_rotation_keeps_the_last_complete_checkpoint(async_on, monkeypatch, tmp_path):
    m = async_on
    sync = _trainer(tmp_path / "sync", use_async = False, save_total_limit = 1)
    sync.train()
    seen = []
    real = m._atomic

    def watch(write, path):
        seen.append(_checkpoints(tmp_path / "async"))
        return real(write, path)

    monkeypatch.setattr(m, "_atomic", watch)
    run = _trainer(tmp_path / "async", use_async = True, save_total_limit = 1)
    run.train()
    assert ["checkpoint-2", "checkpoint-4"] in seen, seen
    assert _checkpoints(tmp_path / "async") == _checkpoints(tmp_path / "sync") == ["checkpoint-6"]


def test_early_stop_waits_before_the_final_rotation(async_on, monkeypatch, tmp_path):
    # save_total_limit=1 + a best checkpoint: the trainer rmtree's non-best checkpoints before on_train_end.
    from transformers import TrainerCallback

    class Stop(TrainerCallback):
        def on_evaluate(
            self,
            args,
            state,
            control,
            metrics = None,
            **kwargs,
        ):
            metrics["eval_loss"] = 1.0 if state.global_step == 2 else 5.0
            if state.global_step == 5:
                control.should_training_stop = True

    def make(path, use_async):
        trainer = _trainer(
            path,
            use_async,
            max_steps = 8,
            eval_strategy = "steps",
            eval_steps = 1,
            metric_for_best_model = "eval_loss",
            greater_is_better = False,
            save_total_limit = 1,
            eval_dataset = _Data(),
        )
        trainer.add_callback(Stop())
        return trainer

    make(tmp_path / "sync", False).train()
    _slow_writes(monkeypatch, async_on, 1.0)
    make(tmp_path / "async", True).train()
    assert _checkpoints(tmp_path / "async") == _checkpoints(tmp_path / "sync") == ["checkpoint-2"]
    _no_temp_files(tmp_path / "async")


def test_ram_budget_falls_back_to_a_synchronous_write(async_on, monkeypatch, tmp_path):
    m = async_on
    monkeypatch.setenv("UNSLOTH_ASYNC_CHECKPOINT_RAM_FRACTION", "0")
    sync = _trainer(tmp_path / "sync", use_async = False)
    sync.train()
    run = _trainer(tmp_path / "async", use_async = True)
    run.train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_files"] == 0, m.ASYNC_CHECKPOINT_STATS
    assert m.ASYNC_CHECKPOINT_STATS["sync_files"] >= 4, m.ASYNC_CHECKPOINT_STATS
    for name in _checkpoints(tmp_path / "sync"):
        _equal(_checkpoint(tmp_path / "sync" / name), _checkpoint(tmp_path / "async" / name), name)


def test_writer_error_is_raised(async_on, monkeypatch, tmp_path):
    m = async_on

    def fail(write, path):
        raise OSError("disk full")

    monkeypatch.setattr(m, "_atomic", fail)
    run = _trainer(tmp_path / "async", use_async = True)
    with pytest.raises(RuntimeError, match = "background checkpoint write failed"):
        run.train()


def test_failed_write_is_not_picked_by_auto_resume(async_on, monkeypatch, tmp_path):
    from transformers.trainer_utils import get_last_checkpoint

    m = async_on
    real = m._atomic

    def fail(write, path):
        if "checkpoint-4" in path:
            raise OSError("disk full")
        return real(write, path)

    monkeypatch.setattr(m, "_atomic", fail)
    run = _trainer(tmp_path / "async", use_async = True)
    with pytest.raises(RuntimeError, match = "background checkpoint write failed"):
        run.train()
    out = tmp_path / "async"
    last = get_last_checkpoint(str(out))
    assert os.path.basename(last) == "checkpoint-2", os.listdir(out)
    assert os.path.isfile(os.path.join(last, "trainer_state.json"))
    # save_total_limit rotation and the Studio checkpoint list glob checkpoint-*.
    assert sorted(p.name for p in out.glob("checkpoint-*")) == ["checkpoint-2"], os.listdir(out)
    assert (out / "unsloth-incomplete-checkpoint-4").is_dir(), os.listdir(out)


def test_failed_rotation_keeps_the_complete_checkpoint(async_on, monkeypatch, tmp_path):
    from transformers.trainer_utils import get_last_checkpoint

    m = async_on
    real = m._rotate_up_to

    def fail(trainer, deferral):
        if deferral.output_dir.endswith("checkpoint-4"):
            raise OSError("permission denied")
        return real(trainer, deferral)

    monkeypatch.setattr(m, "_rotate_up_to", fail)
    run = _trainer(tmp_path / "async", use_async = True, save_total_limit = 1)
    with pytest.raises(RuntimeError, match = "background checkpoint write failed"):
        run.train()
    last = get_last_checkpoint(str(tmp_path / "async"))
    assert os.path.basename(last) == "checkpoint-4", os.listdir(tmp_path / "async")
    assert os.path.isfile(os.path.join(last, "trainer_state.json"))


def test_writer_error_after_the_wait_began_is_raised(async_on, monkeypatch, tmp_path):
    m = async_on
    waiting = threading.Event()
    real_wait = m.wait_for_async_checkpoint

    def wait(trainer):
        if m._PENDING in trainer.__dict__:
            waiting.set()
        return real_wait(trainer)

    real_atomic = m._atomic

    def fail(write, path):
        if "checkpoint-2" not in path:
            return real_atomic(write, path)
        assert waiting.wait(30)
        time.sleep(0.2)  # let the caller pop the pending entry and join
        raise OSError("disk full")

    monkeypatch.setattr(m, "wait_for_async_checkpoint", wait)
    monkeypatch.setattr(m, "_atomic", fail)
    run = _trainer(tmp_path / "async", use_async = True)
    with pytest.raises(RuntimeError, match = "background checkpoint write failed"):
        run.train()


def test_on_save_reader_keeps_the_save_synchronous(async_on, tmp_path):
    from transformers import TrainerCallback

    m = async_on
    seen = []

    class Upload(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            seen.append(sorted(os.listdir(folder)))

    run = _trainer(tmp_path / "async", use_async = True)
    run.add_callback(Upload())
    run.train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_saves"] == 0, m.ASYNC_CHECKPOINT_STATS
    for files in seen:
        assert "optimizer.pt" in files and "trainer_state.json" in files, files
        assert not [f for f in files if f.endswith(".unsloth-tmp")], files


def test_checkpoint_reader_detection():
    from transformers import TrainerCallback

    m = _module()

    def callback(name, **attrs):
        cls = type(name, (TrainerCallback,), {"on_save": lambda self, *a, **k: None})
        cb = cls()
        cb.__dict__.update(attrs)
        return cb

    assert not m._reads_checkpoint(TrainerCallback())
    assert not m._reads_checkpoint(callback("WandbCallback", _log_model = "false"))
    assert m._reads_checkpoint(callback("WandbCallback", _log_model = "checkpoint"))
    assert not m._reads_checkpoint(callback("MLflowCallback", _log_artifacts = False))
    assert m._reads_checkpoint(callback("MLflowCallback", _log_artifacts = True))
    assert m._reads_checkpoint(callback("SomeUserCallback"))
    assert not m._reads_checkpoint(callback("UnslothMFUCallback"))


def test_attached_mtp_head_keeps_the_save_synchronous(async_on, monkeypatch, tmp_path):
    import types

    m = async_on
    package = m.__package__ or "unsloth.models"
    fake = types.ModuleType("fake_save")
    fake._attached_mtp_head = lambda model: getattr(model, "_unsloth_mtp_head", None)
    monkeypatch.setitem(sys.modules, f"{package.rsplit('.', 1)[0]}.save", fake)
    run = _trainer(tmp_path / "async", use_async = True)
    assert not m._sharded(run)
    run.model._unsloth_mtp_head = torch.nn.Linear(2, 2)
    assert m._sharded(run)
    run.train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_saves"] == 0, m.ASYNC_CHECKPOINT_STATS


def test_fast_pissa_keeps_the_save_synchronous(async_on, monkeypatch, tmp_path):
    """The record beside the adapter holds the hash of the written file."""
    peft = pytest.importorskip("peft")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth")
    path = os.path.join(path, "models", "lora_init.py")
    spec = importlib.util.spec_from_file_location("_async_lora_init", path)
    lora_init = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lora_init)
    real_model = _model

    def pissa():
        config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = "pissa")
        with lora_init.fast_lora_init(force = True):
            model = peft.get_peft_model(real_model(), config)
        lora_init.record_fast_pissa(model)
        return model

    monkeypatch.setattr(sys.modules[__name__], "_model", pissa)
    _trainer(tmp_path / "async", use_async = True).train()
    found = _checkpoints(tmp_path / "async")
    assert found
    for name in found:
        assert lora_init.adapter_used_fast_pissa(str(tmp_path / "async" / name)), name


@pytest.mark.parametrize("use_mtime", [False, True])
def test_rotation_ignores_a_newer_checkpoint_another_rank_started(tmp_path, use_mtime):
    import types

    m = _module()
    run_dir = tmp_path / "run"
    for step in (1, 2, 4):
        (run_dir / f"checkpoint-{step}").mkdir(parents = True)
    (run_dir / "checkpoint-4" / "rng_state_1.pth").write_bytes(b"rank 1")
    now = time.time()
    os.utime(run_dir / "checkpoint-4", (now - 10, now - 10))
    os.utime(run_dir / "checkpoint-2", (now, now))
    trainer = _trainer(tmp_path / "unused", use_async = False, save_total_limit = 1)
    if hasattr(trainer, "_rotate_checkpoints"):
        real = trainer._rotate_checkpoints
        args, kwargs = (), dict(use_mtime = use_mtime, output_dir = str(run_dir))
    else:
        from transformers.trainer_utils import rotate_checkpoints as real
        args, kwargs = (str(run_dir),), dict(save_total_limit = 1, use_mtime = use_mtime)
    deferral = types.SimpleNamespace(
        rotate = (real, args, kwargs), output_dir = str(run_dir / "checkpoint-2")
    )
    m._rotate_up_to(trainer, deferral)
    assert sorted(os.listdir(run_dir)) == ["checkpoint-2", "checkpoint-4"]
    assert (run_dir / "checkpoint-4" / "rng_state_1.pth").exists()
    assert "_sorted_checkpoints" not in trainer.__dict__


def test_cgroup_limit_caps_the_ram_budget(tmp_path, monkeypatch):
    m = _module()
    proc = tmp_path / "cgroup"
    proc.write_text("0::/kubepods/pod1/ctr\n")
    ctr = tmp_path / "fs" / "kubepods" / "pod1" / "ctr"
    ctr.mkdir(parents = True)
    (ctr / "memory.max").write_text("max\n")
    (ctr / "memory.current").write_text(str(3 << 30))
    pod = ctr.parent
    (pod / "memory.max").write_text(str(4 << 30))
    (pod / "memory.current").write_text(str(3 << 30))
    (pod / "memory.stat").write_text(f"anon 1\ninactive_file {1 << 30}\n")
    assert m._cgroup_headroom(str(proc), str(tmp_path / "fs")) == 2 << 30

    v1 = tmp_path / "cgroup_v1"
    v1.write_text("5:cpu,cpuacct:/docker/x\n4:memory:/docker/x\n")
    mem = tmp_path / "fs1" / "memory" / "docker" / "x"
    mem.mkdir(parents = True)
    (mem / "memory.limit_in_bytes").write_text(str(8 << 30))
    (mem / "memory.usage_in_bytes").write_text(str(7 << 30))
    root = tmp_path / "fs1" / "memory"
    (root / "memory.limit_in_bytes").write_text(str(9223372036854771712))
    (root / "memory.usage_in_bytes").write_text(str(50 << 30))
    assert m._cgroup_headroom(str(v1), str(tmp_path / "fs1")) == 1 << 30
    assert m._cgroup_headroom(str(tmp_path / "missing"), str(tmp_path)) is None

    monkeypatch.setenv("UNSLOTH_ASYNC_CHECKPOINT_RAM_FRACTION", "0.5")
    monkeypatch.setattr(m, "_cgroup_headroom", lambda: 2 << 30)
    assert m._ram_budget() == 1 << 30


def _ddp_worker(rank, world, port, out, root):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = str(world),
        UNSLOTH_ASYNC_CHECKPOINT = "1",
    )
    try:
        m = _module()
        import torch.distributed as dist

        sync = _trainer(os.path.join(root, "sync"), use_async = False, ddp = True)
        sync.train()
        run = _trainer(os.path.join(root, "async"), use_async = True, ddp = True)
        assert run.args.parallel_mode.name == "DISTRIBUTED", run.args.parallel_mode
        real = m._atomic

        def slow(write, path):
            time.sleep(0.3)
            return real(write, path)

        m._atomic = slow
        run.train()
        # transformers maps optimizer.pt to "cpu:0" on CPU, which torch.load cannot restore; remap to "cpu".
        real_load = torch.load

        def load(
            *args,
            map_location = None,
            **kwargs,
        ):
            if isinstance(map_location, torch.device) and map_location.type == "cpu":
                map_location = "cpu"
            return real_load(*args, map_location = map_location, **kwargs)

        torch.load = load
        resumed = _trainer(os.path.join(root, "async"), use_async = True, ddp = True)
        resumed.train(resume_from_checkpoint = os.path.join(root, "async", "checkpoint-4"))
        same = all(
            torch.equal(a, b)
            for a, b in zip(sync.model.state_dict().values(), resumed.model.state_dict().values())
        )
        dist.barrier()
        out.put(
            dict(
                rank = rank,
                stats = dict(m.ASYNC_CHECKPOINT_STATS),
                resume_bitwise = same,
            )
        )
    except BaseException as exc:  # noqa: BLE001
        import traceback
        out.put(dict(rank = rank, error = f"{exc!r}\n{traceback.format_exc()}"))
        raise


def test_two_rank_ddp_gloo(tmp_path):
    from test_fsdp2_native_layout_agree_gloo import _spawn

    results = {r["rank"]: r for r in _spawn(_ddp_worker, str(tmp_path))}
    assert sorted(results) == [0, 1], results
    for r in results.values():
        assert "error" not in r, r["error"]
        assert r["resume_bitwise"], r
    assert results[0]["stats"]["deferred_files"] == 4, results
    assert results[1]["stats"]["deferred_files"] == 0, results
    for name in _checkpoints(tmp_path / "sync"):
        _equal(_checkpoint(tmp_path / "sync" / name), _checkpoint(tmp_path / "async" / name), name)
    _no_temp_files(tmp_path / "async")


def test_peft_adapter_is_deferred_and_matches_sync(async_on, monkeypatch, tmp_path):
    peft = pytest.importorskip("peft")
    real_model = _model
    lora = lambda: peft.get_peft_model(
        real_model(), peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"])
    )
    monkeypatch.setattr(sys.modules[__name__], "_model", lora)
    m = async_on
    _trainer(tmp_path / "sync", use_async = False).train()
    _slow_writes(monkeypatch, m)
    _trainer(tmp_path / "async", use_async = True).train()
    assert m.ASYNC_CHECKPOINT_STATS["deferred_files"] == 4, m.ASYNC_CHECKPOINT_STATS
    for name in _checkpoints(tmp_path / "sync"):
        _equal(
            _checkpoint(tmp_path / "sync" / name),
            _checkpoint(tmp_path / "async" / name),
            name,
        )
    _no_temp_files(tmp_path / "async")
