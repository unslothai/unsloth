# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import gc
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_config_reuse_worker.py")


# One worker: a second one runs the costly module fixture again.
pytestmark = pytest.mark.xdist_group("test_config_reuse")


@pytest.fixture(scope = "module")
def reuse():
    path = ROOT / "unsloth" / "models" / "_config_reuse.py"
    assert path.is_file()
    spec = importlib.util.spec_from_file_location("_config_reuse_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config(reuse):
    return type("Config", (SimpleNamespace,), {"__setattr__": reuse.set_by_caller})


def _trainer(
    reuse,
    args,
    limit,
    fails = False,
):
    model = SimpleNamespace(max_seq_length = limit)
    args = reuse.config_for_trainer(args, model)
    given = reuse.config_values(args)
    if args.max_length is None or args.max_length > limit:
        args.max_length = limit
    try:
        with reuse.noting_config_changes(args, given, model):
            if fails:
                raise RuntimeError("no memory")
    except RuntimeError:
        return None
    return args


def test_the_first_trainer_keeps_the_config_object(reuse, config):
    args = config(max_length = 1024)
    assert _trainer(reuse, args, 64) is args
    assert _trainer(reuse, args, 64) is args
    assert _trainer(reuse, config(max_length = 32), 64).max_length == 32


def test_each_later_trainer_starts_from_the_callers_value(reuse, config):
    state = object()
    args = config(max_length = 1024, distributed_state = state)
    first = _trainer(reuse, args, 64)
    second = _trainer(reuse, args, 512)
    third = _trainer(reuse, second, 4096)
    assert [t.max_length for t in (first, second, third)] == [64, 512, 1024]
    assert second is not args and second.distributed_state is state


def test_a_trainer_that_fails_leaves_nothing_behind(reuse, config):
    args = config(max_length = 1024)
    _trainer(reuse, args, 64, fails = True)
    assert _trainer(reuse, args, 512).max_length == 512


@pytest.mark.parametrize("value", [100, 64])
def test_a_value_set_by_the_caller_is_kept(reuse, config, value):
    args = config(max_length = 1024)
    _trainer(reuse, args, 64)
    args.max_length = value
    assert _trainer(reuse, args, 512).max_length == value


def test_a_dict_edited_in_place_by_the_caller_is_kept(reuse, config):
    args = config(dataset_kwargs = None)
    model = SimpleNamespace(max_seq_length = 64)
    given = reuse.config_values(args)
    args.dataset_kwargs = {"skip_prepare_dataset": True}
    with reuse.noting_config_changes(args, given, model):
        pass
    assert reuse.config_for_trainer(args, model).dataset_kwargs is None
    args.dataset_kwargs["add_special_tokens"] = False
    assert reuse.config_for_trainer(args, model).dataset_kwargs == args.dataset_kwargs


def test_nothing_is_stored_on_the_config_or_kept_after_it(reuse, config):
    args = config(max_length = 1024)
    for limit in (64, 64, 32):
        args = _trainer(reuse, args, limit)
        assert vars(args) == {"max_length": limit}
    assert reuse._FILLED
    del args
    gc.collect()
    assert not reuse._FILLED


def test_a_trainer_built_on_another_one(reuse, config):
    args = config(max_length = 1024)
    model = SimpleNamespace(max_seq_length = 64)
    for _ in range(2):
        assert reuse.config_for_trainer(args, model) is args
        given = reuse.config_values(args)
        args.max_length = 64
        with reuse.noting_config_changes(args, given, model):
            assert _trainer(reuse, args, 64) is args
    assert _trainer(reuse, args, 512).max_length == 512


def test_the_switch_keeps_the_first_trainers_values(reuse, config, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KEEP_TRAINER_CONFIG_VALUES", "1")
    args = config(max_length = 1024)
    _trainer(reuse, args, 64)
    assert _trainer(reuse, args, 512) is args and args.max_length == 64


@pytest.fixture(scope = "module")
def trainers(tmp_path_factory):
    for name in ("torch", "trl", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} not installed")
    env = dict(os.environ, HF_HUB_OFFLINE = "1", UNSLOTH_IS_PRESENT = "1")
    env.update(UNSLOTH_COMPILE_LOCATION = str(tmp_path_factory.mktemp("compiled")))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(WORKER)], env = env, capture_output = True, text = True, timeout = 900
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, (done.stdout + done.stderr)[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("kind", ["SFT", "DPO", "KTO"])
def test_a_longer_model_gets_its_whole_rows(trainers, kind):
    got = trainers[kind]
    short, long, fresh = got["rows"]
    assert got["limits"] == [64, 512, 512]
    assert fresh > 100 and (short == 64 or kind != "SFT")
    assert long == fresh
    assert got["first_is_mine"] and got["first_keeps_its_limit"]
    assert got["same_model_is_mine"] or kind == "KTO"
    assert got["edited"] == 100


@pytest.mark.parametrize("kind", ["SFT", "DPO", "KTO"])
def test_checkpointing_stays_off_until_the_caller_asks_for_it(trainers, kind):
    assert trainers[kind]["checkpointing"] == [False, False, False]
    written = trainers[kind]["written"]
    assert written and all(wanted is used for wanted, used in written), written


@pytest.mark.parametrize("kind", ["SFT", "DPO", "KTO"])
def test_the_padding_follows_the_attention_of_each_model(trainers, kind):
    if "rounding" not in trainers[kind]:
        pytest.skip(reason = "TRL before 1.16 has no automatic padding")
    assert trainers[kind]["rounding"] == [128, 128, None, 128]


def test_the_precision_follows_the_second_model(trainers):
    assert trainers["precision"] == [[True, False], [False, True]]
