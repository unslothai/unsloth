# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""To the zoo, None means auto-size, not in-process; explicit counts skip its small-split guard."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_dnp", REPO_ROOT / "unsloth" / "dataset_num_proc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dnp = _load_helper()


class _Split:
    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return self._rows


class _Unsized:
    def __len__(self):
        raise TypeError("unsized")


class _Trainer:
    def __init__(
        self,
        train_dataset = None,
        eval_dataset = None,
    ):
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset


BIG = dnp.ZOO_MIN_ROWS_FOR_MULTIPROC
SMALL = dnp.ZOO_MIN_ROWS_FOR_MULTIPROC - 1


@pytest.fixture(autouse = True)
def _reset(monkeypatch):
    dnp.reset_warning_state()
    monkeypatch.delenv(dnp.NUM_PROC_ENV_VAR, raising = False)
    # AUTO_NUM_PROC_CAP needs >= 2 * AUTO_NUM_PROC_CAP usable CPUs.
    pytest.importorskip("psutil")
    monkeypatch.setattr(dnp, "_usable_cpus", lambda: 64)
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 1000)
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "fork")
    monkeypatch.setattr(dnp, "_zoo_auto_sizer_forks", lambda: True)
    yield
    dnp.reset_warning_state()


def _zoo_source():
    """Read off disk: importing unsloth_zoo imports torch, which may fail here."""
    spec = importlib.util.find_spec("unsloth_zoo")
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if spec is None or not locations:
        pytest.skip("unsloth_zoo is not installed")
    source = Path(locations[0]) / "dataset_utils.py"
    if not source.is_file():
        pytest.skip("unsloth_zoo.dataset_utils not found on disk")
    return source.read_text()


def test_zoo_threshold_constant_has_not_drifted():
    match = re.search(r"_MIN_ROWS_FOR_MULTIPROC\s*=\s*([0-9_]+)", _zoo_source())
    assert match is not None, (
        "unsloth_zoo no longer defines _MIN_ROWS_FOR_MULTIPROC; "
        "resolve_responses_only_num_proc assumes it exists to decide when "
        "substituting a worker count is safe"
    )
    assert int(match.group(1).replace("_", "")) == dnp.ZOO_MIN_ROWS_FOR_MULTIPROC


def test_zoo_still_treats_none_as_auto_not_serial():
    assert "_num_proc_was_auto = num_proc is None or type(num_proc) is not int" in _zoo_source()


def test_explicit_count_is_bounded(monkeypatch):
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 4)
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), 64) == 4


def test_explicit_count_survives_when_memory_allows():
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), 6) == 6


def test_explicit_one_stays_one_and_never_becomes_none():
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), 1) == 1


def test_explicit_count_serialised_by_memory_becomes_one_not_none(monkeypatch):
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 0)
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), 32) == 1


def test_explicit_count_ignores_split_size():
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(SMALL)), 6) == 6


def test_auto_small_split_passes_none_through():
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(SMALL)), None) is None


def test_auto_large_split_gets_the_bounded_count():
    resolved = dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), None)
    assert resolved == dnp.AUTO_NUM_PROC_CAP


def test_auto_uses_the_largest_split_not_the_smallest():
    trainer = _Trainer(train_dataset = _Split(BIG), eval_dataset = _Split(10))
    assert dnp.resolve_responses_only_num_proc(trainer, None) == dnp.AUTO_NUM_PROC_CAP


def test_auto_unsized_split_passes_none_through():
    trainer = _Trainer(train_dataset = _Unsized())
    assert dnp.resolve_responses_only_num_proc(trainer, None) is None


@pytest.mark.parametrize(
    "trainer",
    [
        _Trainer(train_dataset = _Split(BIG), eval_dataset = _Unsized()),
        _Trainer(train_dataset = _Unsized(), eval_dataset = _Split(BIG)),
        _Trainer(train_dataset = _Split(BIG), eval_dataset = {"a": _Unsized()}),
    ],
    ids = ["unsized-eval", "unsized-train", "unsized-eval-dict"],
)
def test_an_unsized_split_does_not_hide_a_large_sized_one(trainer):
    assert dnp.resolve_responses_only_num_proc(trainer, None) == dnp.AUTO_NUM_PROC_CAP


def test_auto_dict_eval_dataset_is_unpacked():
    trainer = _Trainer(train_dataset = _Split(10), eval_dataset = {"a": _Split(BIG)})
    assert dnp.resolve_responses_only_num_proc(trainer, None) == dnp.AUTO_NUM_PROC_CAP


def test_no_trainer_passes_none_through():
    assert dnp.resolve_responses_only_num_proc(None, None) is None


def test_trainer_without_datasets_passes_none_through():
    assert dnp.resolve_responses_only_num_proc(_Trainer(), None) is None


def test_bool_is_treated_as_auto_like_the_zoo_does():
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(SMALL)), True) is True


def test_env_override_still_wins_for_explicit_values(monkeypatch):
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "16")
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 2)
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), 4) == 16


@pytest.mark.parametrize(
    "trainer",
    [
        _Trainer(train_dataset = _Split(SMALL)),
        _Trainer(train_dataset = _Unsized()),
        _Trainer(),
    ],
    ids = ["small-split", "unsized-split", "no-splits"],
)
def test_env_override_wins_on_the_split_size_shortcut(monkeypatch, trainer):
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "3")
    assert dnp.resolve_responses_only_num_proc(trainer, None) == 3


@pytest.fixture
def _spawn(monkeypatch):
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "spawn")
    monkeypatch.setattr(dnp, "_zoo_auto_sizer_forks", lambda: False)


@pytest.fixture
def _split(monkeypatch):
    # multiprocess on spawn, stdlib on fork: datasets builds the zoo-sized pool on spawn.
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "spawn")
    monkeypatch.setattr(dnp, "_zoo_auto_sizer_forks", lambda: True)


@pytest.mark.parametrize(
    "requested",
    [None, 32, 1],
    ids = ["auto", "explicit-count", "explicit-one"],
)
def test_serial_is_none_not_one_on_spawn(_spawn, requested):
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), requested) is None


@pytest.mark.parametrize(
    "requested",
    [None, 32, 1],
    ids = ["auto", "explicit-count", "explicit-one"],
)
def test_one_worker_when_only_multiprocess_is_on_spawn(_split, requested):
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), requested) == 1


def test_env_forced_serial_on_a_large_split_is_one_on_fork(monkeypatch):
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "0")
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), None) == 1


def test_env_explicit_count_is_not_downgraded_on_spawn(_spawn, monkeypatch):
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "3")
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(BIG)), None) == 3


@pytest.mark.parametrize("raw", ["0", "none", "false"])
def test_env_forced_in_process_leaves_the_zoo_guard_in_charge(monkeypatch, raw):
    """Only None runs in-process on every datasets release."""
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, raw)
    assert dnp.resolve_responses_only_num_proc(_Trainer(_Split(SMALL)), None) is None


@pytest.mark.parametrize("requested", [None, "automatic", 3])
def test_a_zoo_without_the_policy_gets_a_plain_int(monkeypatch, requested):
    """That zoo checks `type(num_proc) is not int` and would size a marked count again, uncapped."""
    pytest.importorskip("unsloth_zoo")
    import unsloth.dataset_num_proc as policy
    from unsloth import chat_templates

    seen = []
    monkeypatch.setitem(sys.modules, "unsloth_zoo.dataset_num_proc", None)
    monkeypatch.setattr(policy, "_workers_unusable_reason", lambda: None)
    monkeypatch.setattr(policy, "_auto_num_proc", lambda: 8)
    monkeypatch.setattr(policy, "_affordable_workers", lambda: 1000)
    monkeypatch.setattr(
        chat_templates,
        "_zoo_train_on_responses_only",
        lambda trainer, **kwargs: seen.append(kwargs["num_proc"]),
    )
    if requested == "automatic":
        requested = policy.AutoWorkers(8)
    chat_templates.train_on_responses_only(_Trainer(_Split(BIG)), num_proc = requested)
    assert type(seen[0]) is int and seen == [requested or 8]
