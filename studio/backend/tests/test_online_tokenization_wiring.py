# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wiring of _configure_online_tokenization: all four parts apply or none, never half-applied."""

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, "studio/backend")

datasets = pytest.importorskip("datasets")
pytest.importorskip("torch")

from utils.datasets.online_tokenization import MIN_ROWS_FOR_ONLINE  # noqa: E402


_STUBBED: list = []


def _stub_if_missing(name, attrs):
    """Stub a dep the CPU-only job lacks; real module wins, and __spec__ = None quiets the shadow guard."""
    if name in sys.modules:
        return
    import importlib
    import types
    from unittest.mock import MagicMock

    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001
        pass
    module = types.ModuleType(name)
    module.__spec__ = None
    for attr in attrs:
        setattr(module, attr, MagicMock())
    sys.modules[name] = module
    _STUBBED.append(name)


@contextlib.contextmanager
def _stubbed():
    for name, attrs in (
        ("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported")),
        ("unsloth.chat_templates", ("get_chat_template",)),
        ("trl", ("SFTTrainer", "SFTConfig")),
    ):
        _stub_if_missing(name, attrs)
    try:
        yield
    finally:
        while _STUBBED:
            sys.modules.pop(_STUBBED.pop(), None)


with _stubbed():
    from core.training.trainer import UnslothTrainer  # noqa: E402

_configure = UnslothTrainer._configure_online_tokenization


ROWS = MIN_ROWS_FOR_ONLINE + 5


def _single_process_launch(monkeypatch):
    """Clear launcher env vars; must match test_training_preflight.py so both count the same launchers."""
    from core.training.dataset_bounds import WORLD_SIZE_ENV_FILES, WORLD_SIZE_ENV_VARS
    for name in WORLD_SIZE_ENV_VARS + WORLD_SIZE_ENV_FILES:
        monkeypatch.delenv(name, raising = False)


@pytest.fixture(autouse = True)
def _no_ambient_launcher(monkeypatch):
    """Start each case single-process: the pass count reads env vars that earlier tests can leave set."""
    _single_process_launch(monkeypatch)


class _Tokenizer:
    bos_token = "<s>"
    chat_template = "{{ messages }}"

    def __call__(
        self,
        texts,
        truncation = True,
        max_length = 8,
        add_special_tokens = True,
    ):
        if isinstance(texts, str):
            texts = [texts]
        return {"input_ids": [[7] * min(len(t), max_length) for t in texts]}


def _dataset(n = ROWS, columns = None):
    data = {"text": [f"row {i}" for i in range(n)]}
    data.update(columns or {})
    return datasets.Dataset.from_dict(data)


def _fake_self(**overrides):
    trainer = SimpleNamespace(
        tokenizer = _Tokenizer(),
        model = SimpleNamespace(),
        is_vlm = False,
        is_audio = False,
        is_audio_vlm = False,
        _cuda_audio_used = False,
        _online_prewarm_batches = 0,
        _online_eval_dataset = None,
    )
    for key, value in overrides.items():
        setattr(trainer, key, value)
    trainer._configure_online_tokenization = _configure.__get__(trainer)
    return trainer


def _config_args(**overrides):
    args = {
        "dataset_text_field": "text",
        "max_seq_length": 2048,
        "packing": False,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "dataset_num_proc": 8,
    }
    args.update(overrides)
    return args


def _run(
    monkeypatch,
    *,
    self_overrides = None,
    config_overrides = None,
    wrapper = None,
    eval_dataset = None,
    **call_overrides,
):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_STUDIO_ONLINE_TOKENIZATION", raising = False)
    monkeypatch.setattr(
        "utils.datasets.online_tokenization.trl_supports_skip_prepare_dataset",
        lambda: True,
    )
    # Pin worker count: it sizes from CPU affinity/cgroup and vetoes on small runners.
    monkeypatch.setattr(
        "utils.datasets.online_tokenization.resolve_worker_count",
        lambda desired = None: 4,
    )
    monkeypatch.setattr(
        "utils.datasets.online_tokenization.host_memory_snapshot",
        lambda: (1 << 30, 64 << 30),
        raising = False,
    )
    trainer = _fake_self(**(self_overrides or {}))
    config_args = _config_args(**(config_overrides or {}))
    wrapper = {"dataset": _dataset()} if wrapper is None else wrapper
    kwargs = dict(
        config_args = config_args,
        dataset = wrapper,
        eval_dataset = eval_dataset,
        training_args = {},
        data_collator = None,
        raw_text_mode = False,
        is_deepseek_ocr = False,
    )
    kwargs.update(call_overrides)
    decision = trainer._configure_online_tokenization(**kwargs)
    return decision, config_args, wrapper, trainer


def test_a_qualifying_run_gets_all_four_parts_of_the_mechanism(monkeypatch):
    decision, config_args, wrapper, trainer = _run(monkeypatch)
    assert decision.enabled, decision.reason
    assert wrapper["dataset"].format["type"] == "custom"
    assert "input_ids" in wrapper["dataset"][0]
    assert config_args["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert config_args["dataloader_num_workers"] >= 2
    assert config_args["dataloader_persistent_workers"] is True
    assert config_args["dataloader_prefetch_factor"] > 0
    assert trainer._online_prewarm_batches == decision.prewarm_batches


def test_the_lazy_view_yields_what_the_eager_map_would_have(monkeypatch):
    """Same tokenizer, same truncation, same `add_special_tokens`: the rows the
    collator sees must be identical, or the loss moves."""
    _, config_args, wrapper, trainer = _run(monkeypatch)
    expected = _Tokenizer()(["row 3"], max_length = 2048)["input_ids"][0]
    assert wrapper["dataset"][3]["input_ids"] == expected


def test_an_eval_split_is_transformed_with_the_same_settings(monkeypatch):
    """`skip_prepare_dataset` skips TRL's EVAL preparation too, so an untouched
    eval split would reach the model as raw strings."""
    eval_split = _dataset(64)
    decision, _, _, trainer = _run(monkeypatch, eval_dataset = eval_split)
    assert decision.enabled, decision.reason
    assert trainer._online_eval_dataset is not eval_split
    assert "input_ids" in trainer._online_eval_dataset[0]


def test_the_eval_split_gets_its_own_double_bos_probe(monkeypatch):
    """TRL runs `_prepare_dataset` once per split, so `add_special_tokens` comes
    from each split's own first row; reusing the train answer would shift every
    eval sequence by a token whenever the splits disagree about a leading BOS."""

    class _Recording(_Tokenizer):
        def __init__(self):
            self.seen = []

        def __call__(
            self,
            texts,
            truncation = True,
            max_length = 8,
            add_special_tokens = True,
        ):
            self.seen.append(add_special_tokens)
            return super().__call__(
                texts,
                truncation = truncation,
                max_length = max_length,
                add_special_tokens = add_special_tokens,
            )

    eval_split = datasets.Dataset.from_dict(
        {"text": [f"{_Tokenizer.bos_token}row {i}" for i in range(64)]}
    )
    tokenizer = _Recording()
    decision, _, wrapper, trainer = _run(
        monkeypatch,
        self_overrides = {"tokenizer": tokenizer},
        eval_dataset = eval_split,
    )
    assert decision.enabled, decision.reason

    tokenizer.seen.clear()
    wrapper["dataset"][0]
    assert tokenizer.seen == [True], "plain train rows keep the tokenizer's specials"

    tokenizer.seen.clear()
    trainer._online_eval_dataset[0]
    assert tokenizer.seen == [False], "an eval split that already has BOS must not get a second"


def _assert_untouched(config_args, wrapper, trainer, original):
    assert wrapper["dataset"] is original
    for key in (
        "dataset_kwargs",
        "remove_unused_columns",
        "dataloader_num_workers",
        "dataloader_prefetch_factor",
        "dataloader_persistent_workers",
    ):
        assert key not in config_args, f"{key} leaked onto the eager path"
    assert trainer._online_prewarm_batches == 0


def test_packing_on_takes_the_old_path(monkeypatch):
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch, wrapper = {"dataset": original}, config_overrides = {"packing": True}
    )
    assert not decision.enabled and "packing" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_streaming_split_takes_the_old_path(monkeypatch):
    stream = _dataset(64).to_iterable_dataset()
    decision, config_args, wrapper, trainer = _run(monkeypatch, wrapper = {"dataset": stream})
    assert not decision.enabled
    _assert_untouched(config_args, wrapper, trainer, stream)


def test_a_vlm_takes_the_old_path(monkeypatch):
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch, wrapper = {"dataset": original}, self_overrides = {"is_vlm": True}
    )
    assert not decision.enabled and "multimodal" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_an_already_tokenized_split_takes_the_old_path(monkeypatch):
    original = _dataset(columns = {"input_ids": [[1, 2]] * ROWS})
    decision, config_args, wrapper, trainer = _run(monkeypatch, wrapper = {"dataset": original})
    assert not decision.enabled and "input_ids" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_block_swap_run_takes_the_old_path(monkeypatch):
    """The trainer's offload setting reaches the gate: Block Swap runs keep their layers in host RAM."""
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch, wrapper = {"dataset": original}, self_overrides = {"_offload_layers": 28}
    )
    assert not decision.enabled and "Block Swap" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_an_auto_block_swap_that_offloaded_nothing_still_goes_online(monkeypatch):
    """Auto offloads no layer when the model fits the card: no swapper, nothing in host RAM to duplicate."""
    decision, *_ = _run(monkeypatch, self_overrides = {"_offload_layers": "auto"})
    assert decision.enabled, decision.reason


def test_an_auto_block_swap_with_a_swapper_takes_the_old_path(monkeypatch):
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        self_overrides = {
            "_offload_layers": "auto",
            "model": SimpleNamespace(_unsloth_block_swap = object()),
        },
    )
    assert not decision.enabled and "Block Swap" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_the_gate_reuses_the_reading_the_num_proc_veto_took(monkeypatch):
    """One host memory reading per run: the num_proc site and this gate cannot disagree near the line."""
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        self_overrides = {"_fork_host_memory": (40 << 30, 8 << 30)},
    )
    assert not decision.enabled and "40.0 GiB of host RAM" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_take_the_old_path(monkeypatch, platform):
    original = _dataset()
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("UNSLOTH_STUDIO_ONLINE_TOKENIZATION", raising = False)
    trainer = _fake_self()
    config_args = _config_args()
    wrapper = {"dataset": original}
    decision = trainer._configure_online_tokenization(
        config_args = config_args,
        dataset = wrapper,
        eval_dataset = None,
        training_args = {},
        data_collator = None,
        raw_text_mode = False,
        is_deepseek_ocr = False,
    )
    assert not decision.enabled and platform in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_custom_collator_takes_the_old_path(monkeypatch):
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch, wrapper = {"dataset": original}, data_collator = object()
    )
    assert not decision.enabled and "collator" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_completion_masking_takes_the_old_path(monkeypatch):
    """`train_on_responses_only` maps and filters the trainer's split, which on
    a lazy view would materialise the whole thing and can drop rows."""
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        training_args = {"train_on_completions": True},
    )
    assert not decision.enabled and "completions" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_raw_text_and_cpt_take_the_old_path(monkeypatch):
    original = _dataset()
    decision, *_ = _run(monkeypatch, wrapper = {"dataset": original}, raw_text_mode = True)
    assert not decision.enabled and "raw-text" in decision.reason

    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch, wrapper = {"dataset": original}, training_args = {"is_cpt": True}
    )
    assert not decision.enabled and "pretraining" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_broken_gate_degrades_instead_of_failing_the_run(monkeypatch):
    """An optimisation: any unexpected failure in it must cost speed, never the run."""
    original = _dataset()

    def _explode(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("utils.datasets.online_tokenization.decide_online_tokenization", _explode)
    decision, config_args, wrapper, trainer = _run(monkeypatch, wrapper = {"dataset": original})
    assert not decision.enabled and "boom" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_failure_while_attaching_rolls_the_dataset_back(monkeypatch):
    original = _dataset()

    def _explode(dataset, **kwargs):
        raise RuntimeError("attach failed")

    monkeypatch.setattr("utils.datasets.online_tokenization.attach_online_tokenization", _explode)
    decision, config_args, wrapper, trainer = _run(monkeypatch, wrapper = {"dataset": original})
    assert not decision.enabled and "attach failed" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_a_step_cap_is_resolved_into_passes_rather_than_guessed(monkeypatch):
    """`max_steps` alone reads as "unknown length" in the gate; Unsloth knows the
    row count and the microbatch size, so it answers the question here."""
    decision, _, _, _ = _run(monkeypatch, config_overrides = {"max_steps": 30, "num_train_epochs": 1})
    assert decision.enabled, decision.reason


def test_a_step_cap_that_exceeds_one_pass_takes_the_old_path(monkeypatch):
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        config_overrides = {"max_steps": 100_000},
    )
    assert not decision.enabled and "one pass" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


def test_world_size_scales_the_rows_a_step_consumes(monkeypatch):
    """DDP consumes `batch x accum x world_size` rows per step, so ignoring the
    rank count would call a multi-pass run single-pass."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        config_overrides = {"max_steps": 200},
    )
    assert not decision.enabled and "one pass" in decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)


# 0.16 passes on one process, 1.28 on eight; launchers differ only in which env is read.
_EIGHT_RANK_STEPS = 200


def _eight_ranks(
    monkeypatch,
    expect_enabled = False,
    **env,
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        config_overrides = {"max_steps": _EIGHT_RANK_STEPS},
    )
    if expect_enabled:
        assert decision.enabled, decision.reason
        return decision
    assert not decision.enabled and "one pass" in decision.reason, decision.reason
    _assert_untouched(config_args, wrapper, trainer, original)
    return decision


def test_an_mpirun_launch_scales_the_rows_a_step_consumes(monkeypatch):
    """mpirun never sets WORLD_SIZE; reading it alone calls an eight-rank run single-process."""
    _eight_ranks(monkeypatch, OMPI_COMM_WORLD_SIZE = "8")


def test_a_per_node_torchrun_scales_the_rows_a_step_consumes(monkeypatch):
    """Defensive case: a per-node LOCAL_WORLD_SIZE with no WORLD_SIZE must still count the ranks."""
    _eight_ranks(monkeypatch, LOCAL_WORLD_SIZE = "8")


def test_an_mlx_hostfile_scales_the_rows_a_step_consumes(monkeypatch, tmp_path):
    """mlx ring hostfile: one address list per rank, since a peer pair may hold several connections."""
    hostfile = tmp_path / "hosts.json"
    hostfile.write_text(
        json.dumps([[f"10.0.0.{i}:9000", f"10.0.0.{i}:9001"] for i in range(8)]),
        encoding = "utf-8",
    )
    _eight_ranks(monkeypatch, MLX_HOSTFILE = str(hostfile))


def test_an_inline_hosts_payload_scales_the_rows_a_step_consumes(monkeypatch):
    """The same variable also carries the payload inline, in the {"hosts": [...]}
    object form `unsloth_cli/_inference.py` accepts."""
    payload = json.dumps({"hosts": [f"10.0.0.{i}:9000" for i in range(8)]})
    _eight_ranks(monkeypatch, MLX_HOSTFILE = payload)


# Only values that RAISE: "0"/"-4" already gave 1 under the old max(1, int(...)).
@pytest.mark.parametrize("junk", ["auto", "", "eight"])
def test_a_junk_world_size_no_longer_disables_online_tokenization(monkeypatch, junk):
    """Non-numeric WORLD_SIZE means one process; unresolved, a step-capped run reads as infinite passes."""
    monkeypatch.setenv("WORLD_SIZE", junk)
    original = _dataset()
    decision, config_args, wrapper, trainer = _run(
        monkeypatch,
        wrapper = {"dataset": original},
        config_overrides = {"max_steps": 30},
    )
    assert decision.enabled, decision.reason
    assert wrapper["dataset"] is not original
    assert config_args["dataset_kwargs"] == {"skip_prepare_dataset": True}


def test_the_resolved_pass_count_handed_to_the_gate_is_the_arithmetic(monkeypatch):
    """The veto sees only a number, so assert the number itself; a wrong world size can hide."""
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "8")
    seen: dict = {}
    import utils.datasets.online_tokenization as online_mod

    real = online_mod.decide_online_tokenization

    def _record(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(online_mod, "decide_online_tokenization", _record)
    _run(
        monkeypatch,
        config_overrides = {"max_steps": _EIGHT_RANK_STEPS},
    )
    expected = (_EIGHT_RANK_STEPS * 2 * 4 * 8) / ROWS
    assert seen["resolved_max_steps_epochs"] == pytest.approx(expected)
    assert seen["resolved_max_steps_epochs"] > 1.0


def _captured_logger(monkeypatch):
    """Record what the trainer logs, without depending on the logging config."""
    lines: list = []

    class _Recorder:
        def info(self, message, *args, **kwargs):
            lines.append(str(message))

        warning = error = debug = info

    import core.training.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "logger", _Recorder())
    return lines


def test_a_multi_rank_launch_names_the_variable_that_claimed_the_ranks(monkeypatch):
    """Log must name the leftover size variable that claimed several ranks on a one-process host."""
    lines = _captured_logger(monkeypatch)
    _eight_ranks(monkeypatch, OMPI_COMM_WORLD_SIZE = "8")
    reported = [line for line in lines if "data-parallel processes" in line]
    assert len(reported) == 1, lines
    assert "8 data-parallel processes" in reported[0]
    assert "OMPI_COMM_WORLD_SIZE=8" in reported[0]


def test_a_single_process_launch_says_nothing_about_launchers(monkeypatch):
    """The report is for the surprising case only; a world size of one must stay silent."""
    lines = _captured_logger(monkeypatch)
    _eight_ranks(monkeypatch, expect_enabled = True)
    assert not [line for line in lines if "data-parallel processes" in line], lines


def test_a_single_process_launch_still_qualifies(monkeypatch):
    """Control: no launcher variable; counting a rank that is absent would veto the run."""
    decision = _eight_ranks(monkeypatch, expect_enabled = True)
    assert decision.prewarm_batches > 0


def _preflight_self(loader_calls, batches):
    from utils.datasets.online_tokenization import memoize_train_dataloader  # noqa: F401

    class _Loader:
        def __init__(self):
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return iter(batches)

    class _Inner:
        def __init__(self):
            self.loader = _Loader()

        def get_train_dataloader(self):
            loader_calls.append(1)
            return self.loader

    trainer = SimpleNamespace(
        trainer = _Inner(),
        model_name = "org/model",
        tokenizer = None,
        _online_prewarm_batches = 0,
    )
    trainer._preflight_first_batch = UnslothTrainer._preflight_first_batch.__get__(trainer)
    trainer._chat_template_renders_empty = UnslothTrainer._chat_template_renders_empty.__get__(
        trainer
    )
    return trainer


def test_the_eager_path_still_pulls_exactly_one_batch():
    """No prewarm depth means today's behaviour, unchanged."""
    import torch

    batch = {"input_ids": torch.ones(1, 4, dtype = torch.long)}
    calls: list = []
    trainer = _preflight_self(calls, [batch, batch, batch])
    assert trainer._preflight_first_batch() is None
    assert len(calls) == 1
    assert not getattr(trainer.trainer, "_unsloth_online_memoized", False)


def test_the_online_preflight_pulls_one_batch_and_keeps_the_loader():
    """train() opens a new iterator and torch drains whatever was in flight, so a deeper pull is tokenized twice."""
    import torch

    batch = {"input_ids": torch.ones(1, 4, dtype = torch.long)}
    pulled: list = []

    class _Counting:
        def __iter__(self):
            for _ in range(32):
                pulled.append(1)
                yield batch

    calls: list = []
    trainer = _preflight_self(calls, _Counting())
    trainer._online_prewarm_batches = 16
    assert trainer._preflight_first_batch() is None
    assert len(pulled) == 1
    # transformers rebuilds the train loader each call; without the memo a second worker set forks.
    assert trainer.trainer._unsloth_online_memoized is True
    assert trainer.trainer.get_train_dataloader() is trainer.trainer.loader
    assert len(calls) == 1


def test_a_short_split_prewarms_fewer_batches_rather_than_failing():
    import torch

    batch = {"input_ids": torch.ones(1, 4, dtype = torch.long)}
    trainer = _preflight_self([], [batch, batch])
    trainer._online_prewarm_batches = 16
    assert trainer._preflight_first_batch() is None


def test_an_empty_split_still_reports_the_no_rows_error():
    trainer = _preflight_self([], [])
    trainer._online_prewarm_batches = 16
    error = trainer._preflight_first_batch()
    assert error and "no training rows" in error
