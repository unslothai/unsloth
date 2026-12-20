# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 with a Trainer subclass that builds its own optimizer (gloo world of 2):
UnslothTrainer's create_optimizer with `embedding_learning_rate` (unsloth/trainer.py, run here from
its source) never calls the base Trainer.create_optimizer, so a group mixing a replicated trainable
parameter with sharded ones reached the LR scheduler unsplit (transformers 4.x
create_optimizer_and_scheduler builds the scheduler before Accelerator.prepare). The groups are now
split before the scheduler is built: one base LR per final group, and every group follows the
schedule during training."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import ast  # noqa: E402
import builtins  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import logging  # noqa: E402
import runpy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port  # noqa: E402
from test_fsdp2_native_trainer_args_gloo import (  # noqa: E402
    _install_wrapped_trainer_init,
    _lora,
    _targs,
)

_OPTIMIZERS = "unsloth.optimizers"


def _load_optimizer_module(name):
    """Load unsloth/optimizers/<x>.py (torch-only) under its full name: the stubbed unsloth package has
    no import spec, and an import statement returns a sys.modules entry without consulting the parent."""
    if name not in sys.modules:
        path = os.path.join(REPO, *name.split(".")) + ".py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _is_optimizer_import(node):
    return (
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and (node.module or "").startswith(_OPTIMIZERS + ".")
    ) or (
        isinstance(node, ast.Import)
        and any(a.name.startswith(_OPTIMIZERS + ".") for a in node.names)
    )


def _unbound_names(body, defined):
    """Names the lifted code reads that it neither binds itself nor finds in `defined` or builtins."""
    loaded, bound, declared_global = set(), set(), set()
    for node in ast.walk(ast.Module(body = body, type_ignores = [])):
        if isinstance(node, ast.Global):
            declared_global.update(node.names)
        elif isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    # A `global` store inside a function does not define the module-level name it reads first;
    # only a top-level assignment does.
    top_level = {
        t.id
        for node in body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    bound -= declared_global - top_level
    loaded |= declared_global
    return sorted(loaded - bound - set(defined) - set(dir(builtins)))


def _unsloth_trainer_class():
    """UnslothTrainer with its real create_optimizer and the optimizer builder it calls, from
    unsloth/trainer.py (importing unsloth needs a GPU); SFTTrainer stands as transformers' Trainer.
    Names trainer.py imports from unsloth.optimizers are bound from the real modules, and the
    lifted code must not read a name the namespace lacks."""
    from transformers import Trainer

    path = os.path.join(REPO, "unsloth", "trainer.py")
    tree = ast.parse(open(path, encoding = "utf-8").read())
    ns = {
        **runpy.run_path(os.path.join(REPO, "unsloth", "_optimizer_groups.py")),
        "torch": torch,
        "inspect": inspect,
        "wraps": functools.wraps,
        "functools": functools,
        "logger": logging.getLogger("unsloth_test"),
        "SFTTrainer": Trainer,
        "__name__": "unsloth_trainer_source",
    }
    body = []
    for node in tree.body:
        if _is_optimizer_import(node):
            module = _load_optimizer_module(
                node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            )
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    ns[alias.asname or alias.name] = getattr(module, alias.name)
        elif isinstance(node, ast.ClassDef) and node.name == "UnslothTrainer":
            method = next(
                n
                for n in node.body
                if isinstance(n, ast.FunctionDef) and n.name == "create_optimizer"
            )
            node.body = [method]
            node.decorator_list = []
            body.append(node)
    # Also lift top-level helpers and constants the lifted code reaches (new ones included), so a
    # helper added beside create_optimizer is run from source instead of failing the name check.
    top_level = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_level[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_level[target.id] = node
    while True:
        reached = list(
            dict.fromkeys(
                top_level[name]
                for name in _unbound_names(body, ns)
                if name in top_level and top_level[name] not in body
            )
        )
        if not reached:
            break
        body.extend(reached)
    body.sort(key = lambda node: node.lineno)
    for node in ast.walk(ast.Module(body = body, type_ignores = [])):
        if _is_optimizer_import(node):
            _load_optimizer_module(
                node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            )
    unbound = _unbound_names(body, ns)
    assert not unbound, (
        f"unsloth/trainer.py code lifted here reads {unbound}, which this namespace does not define: "
        "import them in trainer.py from unsloth.optimizers (bound automatically); top-level "
        "helpers and constants of trainer.py are lifted automatically"
    )
    exec(compile(ast.Module(body = body, type_ignores = []), path, "exec"), ns)
    return ns["UnslothTrainer"]


def _mixed_model(native):
    model = _lora(1)
    first = next(p for n, p in model.named_parameters() if "lora_A" in n)
    cfg = native.FSDP2Config(param_dtype = torch.float32, ignored_params = {first}, device = "cpu")
    return native.shard_model(model, cfg)


def _case_scheduler(native, tmp):
    _install_wrapped_trainer_init()
    trainer = _unsloth_trainer_class()(model = _mixed_model(native), args = _targs(tmp))
    trainer.args.embedding_learning_rate = 1e-4
    trainer.create_optimizer_and_scheduler(num_training_steps = 10)
    optimizer = trainer.optimizer
    return {
        "mixed_left": native._mixed_param_groups(optimizer),
        "groups": len(optimizer.param_groups),
        "base_lrs": len(trainer.lr_scheduler.base_lrs),
        "lambdas": len(getattr(trainer.lr_scheduler, "lr_lambdas", [])),
    }


def _case_train(native, tmp):
    from datasets import Dataset

    _install_wrapped_trainer_init()
    ds = Dataset.from_list([{"input_ids": list(range(5, 21)), "labels": list(range(5, 21))}] * 4)
    args = _targs(
        tmp,
        max_steps = 3,
        learning_rate = 1e-3,
        per_device_train_batch_size = 1,
        lr_scheduler_type = "linear",
        save_strategy = "no",
        logging_steps = 1,
    )
    args.embedding_learning_rate = 1e-4
    trainer = _unsloth_trainer_class()(model = _mixed_model(native), args = args, train_dataset = ds)
    trainer.train()
    groups = trainer.optimizer.param_groups
    # Scheduled groups end at lr 0 after 3 decay steps; unseen groups keep their initial LR.
    return {
        "mixed_left": native._mixed_param_groups(trainer.optimizer),
        "lrs": [float(g["lr"]) for g in groups],
    }


def _worker(rank, world, port, out, case, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 30)
    )
    try:
        native = _load_native()
        res = _case_scheduler(native, tmp) if case == "scheduler" else _case_train(native, tmp)
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    case,
    tmp_path,
    timeout = 240,
):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = mp.start_processes(
        _worker,
        args = (2, _free_port(), out, case, str(tmp_path)),
        nprocs = 2,
        join = False,
        start_method = "spawn",
    )
    deadline = time.time() + timeout
    try:
        while not procs.join(timeout = 5):
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(
                    f"{case}: the ranks did not finish within {timeout} s (hung collective)"
                )
    except mp.ProcessExitedException as exc:
        pytest.fail(f"{case}: a rank died ({exc})")
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("ROUND12_RESULT", case, rank, r)
        assert "crash" not in r, r["crash"]
    return results


def test_subclass_optimizer_groups_are_split_before_the_scheduler(tmp_path):
    pytest.importorskip("peft")
    for rank, r in _run("scheduler", tmp_path).items():
        assert r["mixed_left"] == 0, (rank, r)
        assert r["base_lrs"] == r["groups"] and r["lambdas"] == r["groups"], (rank, r)


def test_subclass_optimizer_every_group_follows_the_schedule(tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("datasets")
    for rank, r in _run("train", tmp_path).items():
        assert r["mixed_left"] == 0, (rank, r)
        assert all(lr == 0.0 for lr in r["lrs"]), (rank, r)


@pytest.fixture
def restore_optimizer_modules():
    saved = {k: v for k, v in sys.modules.items() if k.startswith(_OPTIMIZERS)}
    yield
    for k in [k for k in sys.modules if k.startswith(_OPTIMIZERS)]:
        del sys.modules[k]
    sys.modules.update(saved)


def test_lifted_trainer_code_reads_only_defined_names(restore_optimizer_modules):
    pytest.importorskip("peft")
    assert _unsloth_trainer_class().create_optimizer


def test_unbound_name_check_names_the_missing_helper():
    body = ast.parse("def f(a):\n    b = a\n    return helper(b) + len(a)\n").body
    assert _unbound_names(body, {}) == ["helper"]
    assert _unbound_names(body, {"helper": None}) == []
    cache = "def f():\n    global CACHE\n    if CACHE is None:\n        CACHE = 1\n"
    assert _unbound_names(ast.parse(cache).body, {}) == ["CACHE"]
    assert _unbound_names(ast.parse("CACHE = None\n" + cache).body, {}) == []
