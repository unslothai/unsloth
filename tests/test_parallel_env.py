# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARALLEL / unsloth.parallelize and the context parallel x tensor / pipeline parallel refusals, without a
process group (tests/test_parallel_cp_compose_gloo.py trains the composed layouts on gloo ranks)."""

import dataclasses
import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import context_parallel as cp

_ENV = (
    "UNSLOTH_PARALLEL",
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_CP_BACKEND",
    "UNSLOTH_FSDP2",
    "UNSLOTH_PP_SCHEDULE",
    "UNSLOTH_PP_MICROBATCHES",
    "UNSLOTH_PP_STAGES_PER_RANK",
    "UNSLOTH_PP_KEEP_REPLICA",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_RETURN_LOGITS",
    "WORLD_SIZE",
)


@pytest.fixture
def clean_env(monkeypatch):
    import os

    from unsloth import parallel_env
    from unsloth.models import tp_env

    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    # No process group starts here; the no-NCCL refusal is covered in test_parallel_preflight_gloo.py.
    monkeypatch.setattr(parallel_env.ParallelLayout, "check_backend", lambda self: None)
    yield monkeypatch
    for key in _ENV:  # what apply_parallel_env / parallelize wrote around monkeypatch
        os.environ.pop(key, None)
    parallel_env._SET_BY_PARALLELIZE[:] = [None, {}]
    tp_env._reset_env_layout()


def _fake_sft(monkeypatch, inits):
    import trl

    class Trainer:
        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            inits.append(model)
            self.model = model
            self.args = args

    monkeypatch.setattr(trl, "SFTTrainer", Trainer)
    cp.patch_sft_trainer()
    return Trainer


@pytest.mark.parametrize(
    "env, axis",
    [
        ({"UNSLOTH_TP_SIZE": "2"}, "tensor parallel (UNSLOTH_TP_SIZE=2)"),
        ({"UNSLOTH_PP_SIZE": "2"}, "pipeline parallel (UNSLOTH_PP_SIZE=2)"),
        (
            {"UNSLOTH_PP_SIZE": "2", "UNSLOTH_TP_SIZE": "2"},
            "pipeline parallel (UNSLOTH_PP_SIZE=2) and tensor",
        ),
    ],
)
@pytest.mark.parametrize("via", ["config", "kwarg"])
def test_cp_with_tp_or_pp_env_is_refused_before_the_trainer_init(clean_env, env, axis, via):
    import types

    for key, value in env.items():
        clean_env.setenv(key, value)
    inits = []
    Trainer = _fake_sft(clean_env, inits)
    model = torch.nn.Linear(2, 2)
    if via == "config":
        call = lambda: Trainer(model = model, args = types.SimpleNamespace(context_parallel_size = 2))
    else:
        call = lambda: Trainer(
            model, types.SimpleNamespace(context_parallel_size = 1), context_parallel_size = 2
        )
    with pytest.raises(NotImplementedError, match = "does not compose with") as info:
        call()
    assert axis in str(info.value), str(info.value)
    assert inits == [], "refused after the trainer __init__ ran (the model may already be split)"


def test_cp_alone_and_tp_without_cp_are_not_refused(clean_env):
    import types

    inits = []
    Trainer = _fake_sft(clean_env, inits)
    clean_env.setenv("UNSLOTH_TP_SIZE", "2")
    Trainer(model = torch.nn.Linear(2, 2), args = types.SimpleNamespace(context_parallel_size = 1))
    assert len(inits) == 1


# UNSLOTH_PARALLEL parsing and translation (parallel_env).


def test_flag_parses_every_key_and_fills_dp(clean_env):
    from unsloth import parallel_env as pe

    spec = pe.parse_parallel_spec(
        "dp=2, tp=2 ,pp=2,cp=2,cp_backend=Ulysses,fsdp=1,pp_schedule=1F1B,mb=4"
    )
    assert spec == {
        "dp": 2,
        "tp": 2,
        "pp": 2,
        "cp": 2,
        "cp_backend": "ulysses",
        "fsdp": True,
        "pp_schedule": "1f1b",
        "pp_microbatches": 4,
    }
    clean_env.setenv("WORLD_SIZE", "16")
    assert pe.translate(spec) == {
        "UNSLOTH_TP_SIZE": "2",
        "UNSLOTH_PP_SIZE": "2",
        "UNSLOTH_CP_SIZE": "2",
        "UNSLOTH_CP_BACKEND": "ulysses",
        "UNSLOTH_FSDP2": "1",
        "UNSLOTH_PP_SCHEDULE": "1f1b",
        "UNSLOTH_PP_MICROBATCHES": "4",
    }
    # dp omitted fills the world; size-1 axes write nothing.
    clean_env.setenv("WORLD_SIZE", "8")
    assert pe.translate(pe.parse_parallel_spec("tp=2")) == {"UNSLOTH_TP_SIZE": "2"}


@pytest.mark.parametrize(
    "raw, match",
    [
        ("tp=0", "must be >= 1"),
        ("tp=two", "positive integer"),
        ("tp", "not key=value"),
        ("xp=2", "unknown key"),
        ("tp=2,tp=2", "twice"),
        ("pp=2,pp_schedule=interleaved", "only interleaved1f1b is supported"),
        ("pp=2,pp_schedule=loopedbfs", "only interleaved1f1b is supported"),
        ("pp=2,pp_stages_per_rank=2", "needs pp_schedule=interleaved1f1b"),
        ("pp=2,pp_schedule=1f1b,pp_stages_per_rank=2", "needs pp_schedule=interleaved1f1b"),
        ("cp=2,cp_backend=tree", "must be one of"),
        ("fsdp=maybe", "must be 0 or 1"),
    ],
)
def test_bad_flags_name_the_bad_part(raw, match):
    from unsloth import parallel_env as pe
    with pytest.raises(ValueError, match = match):
        pe.parse_parallel_spec(raw)


def test_world_size_and_legacy_conflicts_are_refused(clean_env):
    from unsloth import parallel_env as pe

    clean_env.setenv("WORLD_SIZE", "6")
    with pytest.raises(ValueError, match = "must divide the number of ranks"):
        pe.translate(pe.parse_parallel_spec("tp=4"))
    with pytest.raises(ValueError, match = "needs dp x pp x cp x tp = 8 ranks, but WORLD_SIZE=6"):
        pe.translate(pe.parse_parallel_spec("dp=2,tp=2,cp=2"))
    clean_env.setenv("WORLD_SIZE", "8")
    clean_env.setenv("UNSLOTH_TP_SIZE", "4")
    with pytest.raises(ValueError, match = "UNSLOTH_TP_SIZE=4 asks for something else"):
        pe.translate(pe.parse_parallel_spec("tp=2"))
    with pytest.raises(ValueError, match = "UNSLOTH_TP_SIZE=4"):
        pe.translate(pe.parse_parallel_spec("cp=2"))  # tp absent means 1
    clean_env.setenv("UNSLOTH_TP_SIZE", "2")
    assert pe.translate(pe.parse_parallel_spec("tp=2"))["UNSLOTH_TP_SIZE"] == "2"  # agreeing: fine
    clean_env.setenv("UNSLOTH_FSDP2", "1")
    with pytest.raises(ValueError, match = "UNSLOTH_FSDP2=1"):
        pe.translate(pe.parse_parallel_spec("tp=2,fsdp=0"))
    assert "UNSLOTH_FSDP2" not in pe.translate(
        pe.parse_parallel_spec("tp=2")
    )  # fsdp not given: left alone


def test_apply_is_idempotent(clean_env):
    import os

    from unsloth import parallel_env as pe

    clean_env.setenv("WORLD_SIZE", "4")
    clean_env.setenv("UNSLOTH_PARALLEL", "tp=2,cp=2,cp_backend=ulysses")
    assert pe.apply_parallel_env() == {"tp": 2, "cp": 2, "cp_backend": "ulysses"}
    assert os.environ["UNSLOTH_TP_SIZE"] == "2" and os.environ["UNSLOTH_CP_SIZE"] == "2"
    assert pe.apply_parallel_env() is not None  # sees its own values: no conflict
    assert pe.env_cp_size() == 2 and pe.env_cp_backend() == "ulysses"


def test_import_unsloth_translates_the_flag_and_refuses_a_conflict(tmp_path):
    import os
    import subprocess
    import sys

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import importlib.util, os, sys\n"
        f"sys.path.insert(0, {repo!r})\n"
        f"spec = importlib.util.spec_from_file_location('c', {os.path.join(repo, 'tests', 'conftest.py')!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "import unsloth\n"
        "print(os.environ.get('UNSLOTH_TP_SIZE'), os.environ.get('UNSLOTH_CP_SIZE'), callable(unsloth.parallelize))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in _ENV}
    env.update(UNSLOTH_PARALLEL = "tp=2,cp=2", WORLD_SIZE = "4", CUDA_VISIBLE_DEVICES = "")
    out = subprocess.run(
        [sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600
    )
    assert out.stdout.strip().splitlines()[-1] == "2 2 True", out.stderr[-2000:]
    env["UNSLOTH_TP_SIZE"] = "4"
    out = subprocess.run(
        [sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600
    )
    assert (
        out.returncode != 0 and "UNSLOTH_TP_SIZE=4 asks for something else" in out.stderr
    ), out.stderr[-2000:]


def test_parallelize_sets_the_flag_and_refuses_after_a_load(clean_env):
    import os

    import unsloth as u
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "4")
    tp_env._reset_env_layout()
    try:
        resolved = u.parallelize(tp = 2, cp = 2)
        assert resolved == {"UNSLOTH_TP_SIZE": "2", "UNSLOTH_CP_SIZE": "2"}
        assert os.environ["UNSLOTH_PARALLEL"] == "tp=2,cp=2"
        layout = tp_env.env_layout()
        assert (layout.dp, layout.cp, layout.tp, repr(layout)) == (1, 2, 2, "cp 2 x tp 2")
        with pytest.raises(RuntimeError, match = "must run before from_pretrained"):
            u.parallelize(tp = 4)
        with pytest.raises(ValueError, match = "positive integer"):
            u.parallelize(tp = 0)
    finally:
        for key in _ENV:
            os.environ.pop(key, None)
        tp_env._reset_env_layout()


@pytest.mark.parametrize(
    "first, second, changed",
    [
        (dict(tp = 2), dict(tp = 2, cp = 2), "cp 1 -> 2"),
        (dict(tp = 2), dict(tp = 2, fsdp = True), "fsdp False -> True"),
        (dict(tp = 2, cp = 2), dict(tp = 2, cp = 2, cp_backend = "ring"), "cp_backend None -> ring"),
        (dict(ep = 2), dict(), "ep 2 -> 1"),
        (dict(ep = 2), dict(ep = 4), "ep 2 -> 4"),
        (dict(fsdp = True), dict(cp = 2, fsdp = False), "cp 1 -> 2"),
        (dict(pp = 2), dict(pp = 2, pp_microbatches = 4), "pp_microbatches None -> 4"),
    ],
)
def test_parallelize_after_a_load_refuses_any_layout_change(clean_env, first, second, changed):
    """Every axis the load read, not only pp x tp; and an accepted repeat keeps the loaded layout."""
    import os

    import unsloth as u
    from unsloth.models import ep_native, tp_env

    clean_env.setenv("WORLD_SIZE", "4")
    tp_env._reset_env_layout()
    u.parallelize(**first)
    loaded = tp_env.env_layout()  # what from_pretrained reads first
    written = {key: os.environ.get(key) for key in _ENV}
    with pytest.raises(RuntimeError, match = "must run before from_pretrained") as info:
        u.parallelize(**second)
    assert changed in str(info.value)
    # Nothing was written: later readers still see the load's layout.
    assert {key: os.environ.get(key) for key in _ENV} == written
    assert ep_native.ep_env_size() == first.get("ep", 1)
    # The same layout again is accepted and keeps the layout read at load, so a change after it is still refused.
    u.parallelize(**first)
    assert tp_env.env_layout() is loaded
    with pytest.raises(RuntimeError, match = "must run before from_pretrained"):
        u.parallelize(**second)


def test_parallelize_undoes_its_nccl_graph_register(clean_env):
    """NCCL_GRAPH_REGISTER=0 written for a Ulysses layout is undone by a later non-Ulysses parallelize(); a user
    value is never touched."""
    import os

    import unsloth as u
    from unsloth import nccl_env
    from unsloth.models import tp_env

    clean_env.setattr(nccl_env, "_nccl_version", lambda: (2, 30, 7))
    clean_env.delenv("NCCL_GRAPH_REGISTER", raising = False)
    clean_env.setenv("WORLD_SIZE", "4")
    tp_env._reset_env_layout()
    try:
        u.parallelize(cp = 2)
        assert os.environ.get("NCCL_GRAPH_REGISTER") == "0"
        u.parallelize(cp = 2)
        assert os.environ.get("NCCL_GRAPH_REGISTER") == "0"
        u.parallelize(cp = 2, cp_backend = "ring")
        assert "NCCL_GRAPH_REGISTER" not in os.environ
        u.parallelize(cp = 2)
        u.parallelize(tp = 2)
        assert "NCCL_GRAPH_REGISTER" not in os.environ
        clean_env.setenv("NCCL_GRAPH_REGISTER", "1")
        u.parallelize(cp = 2)
        u.parallelize(tp = 2)
        assert os.environ.get("NCCL_GRAPH_REGISTER") == "1"
    finally:
        os.environ.pop("NCCL_GRAPH_REGISTER", None)
        tp_env._reset_env_layout()


def test_parallelize_before_a_load_can_still_change_the_layout(clean_env):
    import unsloth as u
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "4")
    tp_env._reset_env_layout()
    u.parallelize(ep = 2)
    u.parallelize(tp = 2)
    u.parallelize(tp = 2, cp = 2, fsdp = True)
    layout = tp_env.env_layout()
    assert (layout.tp, layout.cp, layout.fsdp2) == (2, 2, True)


def test_interleaved1f1b_flag_translates_and_reads_into_the_layout(clean_env):
    from unsloth import parallel_env as pe
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "2")
    spec = pe.parse_parallel_spec(
        "pp=2,schedule=Interleaved-1F1B,pp_microbatches=2,stages_per_rank=2"
    )
    assert pe.translate(spec) == {
        "UNSLOTH_PP_SIZE": "2",
        "UNSLOTH_PP_SCHEDULE": "interleaved1f1b",
        "UNSLOTH_PP_MICROBATCHES": "2",
        "UNSLOTH_PP_STAGES_PER_RANK": "2",
    }
    clean_env.setenv("UNSLOTH_PP_SIZE", "2")
    clean_env.setenv("UNSLOTH_PP_SCHEDULE", "interleaved1f1b")
    clean_env.setenv("UNSLOTH_PP_MICROBATCHES", "2")

    def read():
        tp_env._reset_env_layout()
        try:
            return tp_env.env_layout()
        finally:
            tp_env._reset_env_layout()

    # The whole-model replica needs one stage per rank: refused until it is turned off.
    with pytest.raises(ValueError, match = "UNSLOTH_PP_KEEP_REPLICA=0"):
        read()
    clean_env.setenv("UNSLOTH_PP_KEEP_REPLICA", "0")
    layout = read()
    assert (layout.schedule, layout.stages_per_rank, layout.microbatches) == (
        "interleaved1f1b",
        2,
        2,
    )
    clean_env.setenv("UNSLOTH_PP_STAGES_PER_RANK", "3")
    assert read().stages_per_rank == 3
    clean_env.setenv("UNSLOTH_PP_STAGES_PER_RANK", "1")
    with pytest.raises(ValueError, match = "2 or more stages per rank"):
        read()
    clean_env.delenv("UNSLOTH_PP_STAGES_PER_RANK")
    clean_env.delenv("UNSLOTH_PP_MICROBATCHES")
    with pytest.raises(ValueError, match = "UNSLOTH_PP_MICROBATCHES"):
        read()
    clean_env.setenv("UNSLOTH_PP_SCHEDULE", "1f1b")
    assert read().stages_per_rank is None
    clean_env.setenv("UNSLOTH_PP_STAGES_PER_RANK", "2")
    with pytest.raises(ValueError, match = "needs UNSLOTH_PP_SCHEDULE=interleaved1f1b"):
        read()


def test_interleaved1f1b_is_refused_beside_another_axis():
    from unsloth import parallel_capabilities as caps

    caps.check(_q(pp = 2, pp_schedule = "interleaved1f1b"), cells = False)
    # DDP-style dp replicas compose (test_pp_env_interleaved1f1b_with_ddp_replicas_matches_one_process).
    caps.check(_q(pp = 2, pp_schedule = "interleaved1f1b", dp = 2, fsdp2 = False), cells = False)
    for other in (dict(dp = 2, fsdp2 = True), dict(tp = 2)):
        with pytest.raises(
            NotImplementedError, match = r"^Unsloth: pp x schedule: interleaved1f1b with"
        ):
            caps.check(_q(pp = 2, pp_schedule = "interleaved1f1b", **other), cells = False)


def test_layout_rules_run_when_the_layout_is_read(clean_env):
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "8")
    clean_env.setenv("UNSLOTH_PP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    tp_env._reset_env_layout()
    try:
        with pytest.raises(NotImplementedError, match = r"cp x pp: .* Instead: drop cp, or drop pp"):
            tp_env.env_layout()
    finally:
        tp_env._reset_env_layout()


def test_layout_rules_read_the_env_cp_backend_before_the_load(clean_env):
    # UNSLOTH_CP_BACKEND=ring beside tensor parallel is refused when the layout is read (from_pretrained), before
    # the tensor parallel split moves any weight, not first at Trainer.__init__.
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "4")
    clean_env.setenv("UNSLOTH_TP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_BACKEND", "ring")
    tp_env._reset_env_layout()
    try:
        with pytest.raises(NotImplementedError, match = r"cp x tp: .*ring backend"):
            tp_env.env_layout()
        clean_env.setenv("UNSLOTH_CP_BACKEND", "ulysses")
        tp_env._reset_env_layout()
        assert tp_env.env_layout().cp_backend == "ulysses"
    finally:
        tp_env._reset_env_layout()


# UNSLOTH_CP_SIZE into the trainer arguments.


def test_env_cp_is_injected_into_the_trainer_args(clean_env):
    import types

    inits = []
    Trainer = _fake_sft(clean_env, inits)
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_BACKEND", "ulysses")
    args = types.SimpleNamespace(context_parallel_size = 1)
    seen = {}

    def stop(self, *a, **k):
        raise RuntimeError("stop")  # past the injection; the CP runtime checks need a process group

    clean_env.setattr(cp, "_check_cp_runtime", stop)
    with pytest.raises(RuntimeError, match = "stop"):
        Trainer(model = torch.nn.Linear(2, 2), args = args)
    assert args.context_parallel_size == 2 and args.context_parallel_backend == "ulysses"
    with pytest.raises(ValueError, match = "UNSLOTH_CP_SIZE=2"):
        Trainer(model = torch.nn.Linear(2, 2), args = types.SimpleNamespace(context_parallel_size = 4))
    del seen


# context_parallel_backend = 'auto'.


@pytest.mark.parametrize(
    "heads, kv, size, tp, rl, want",
    [
        (4, 4, 2, 1, False, "ulysses"),
        (4, 2, 4, 1, False, "ulysses"),  # kv heads replicated
        (6, 6, 4, 1, False, "ring"),  # heads do not divide cp
        (4, 4, 4, 2, False, "ring"),  # 2 heads per tp rank, cp 4
        (4, 4, 2, 2, False, "ulysses"),
        (6, 6, 4, 1, True, "ulysses"),  # RL: Ulysses only (then refused on the heads)
        (None, None, 2, 1, False, "ulysses"),  # unknown model
    ],
)
def test_auto_backend(heads, kv, size, tp, rl, want):
    import types

    config = types.SimpleNamespace(num_attention_heads = heads, num_key_value_heads = kv)
    model = types.SimpleNamespace(config = config) if heads else None
    assert cp.resolve_cp_backend("auto", size, model, tp = tp, rl = rl) == want
    assert cp.resolve_cp_backend(None, size, model, tp = tp, rl = rl) == want
    assert cp.resolve_cp_backend("ring", size, model) == "ring"  # explicit: as given
    assert cp.resolve_cp_backend("ulysses", size, model) == "ulysses"


def _auto_packing(monkeypatch, config, model):
    from types import SimpleNamespace

    import unsloth.trainer as trainer_module

    class _Stub:
        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            self.model, self.args = model, args

    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)
    # A RETURN_LOGITS=1 left by an earlier test in the worker turns packing off before the CP choice runs.
    monkeypatch.delenv("UNSLOTH_RETURN_LOGITS", raising = False)
    module = SimpleNamespace(SFTTrainer = _Stub)
    trainer_module._patch_sft_trainer_auto_packing(module)
    return module.SFTTrainer(model = model, args = config)


class _Packable(torch.nn.Module):
    def __init__(self, heads):
        super().__init__()
        import types

        self.config = types.SimpleNamespace(
            num_attention_heads = heads, num_key_value_heads = heads, model_type = "llama"
        )
        self.lin = torch.nn.Linear(2, 2)

    def forward(
        self,
        input_ids = None,
        packed_seq_lengths = None,
        **kwargs,
    ):
        return input_ids


def test_auto_keeps_packing_and_ring_turns_it_off(monkeypatch):
    # Ring packing keeps its released behaviour (packing off with a notice), never a new refusal.
    from types import SimpleNamespace

    packed = lambda backend: SimpleNamespace(
        packing = True,
        padding_free = None,
        max_length = 64,
        context_parallel_size = 2,
        context_parallel_backend = backend,
    )
    config = packed("auto")
    _auto_packing(monkeypatch, config, _Packable(4))
    assert config.packing is True, "auto (Ulysses) must keep packing on"
    config = packed("ring")
    _auto_packing(monkeypatch, config, _Packable(4))
    assert config.packing is False and config.padding_free is False
    config = packed("auto")
    config._unsloth_cp_backend_auto = True
    _auto_packing(monkeypatch, config, _Packable(3))
    assert config.packing is False


def test_parallelize_refuses_a_legacy_variable_that_disagrees(clean_env):
    import unsloth as u
    clean_env.setenv("UNSLOTH_TP_SIZE", "4")
    with pytest.raises(ValueError, match = "UNSLOTH_TP_SIZE=4"):
        u.parallelize(tp = 2)


# The capability registry (parallel_capabilities).


def _q(**kw):
    from unsloth.parallel_capabilities import Query

    base = dict(trainer = "sft", family = "llama", torch = (2, 13), dp = 1)
    base.update(kw)
    return Query(**base)


def test_tensor_parallel_alone_keeps_what_tp_native_supports():
    """Tensor parallel trains full finetuning and MoE models by itself (models/tp_native.py and its gloo
    tests): the registry reports those layouts and runs them; only their compositions it has no row for refuse."""
    from unsloth import parallel_capabilities as caps

    for extra in (dict(mode = "full"), dict(moe = True, family = "qwen3_moe")):
        assert caps.cell_status(_q(tp = 2, **extra))[0] in ("single", "unverified"), extra
        caps.check(_q(tp = 2, **extra))
    with pytest.raises(NotImplementedError, match = r"^Unsloth: pp x mode"):
        caps.check(_q(pp = 2, mode = "full"))


@pytest.mark.parametrize(
    "query, axis, instead",
    [
        (dict(pp = 2, cp = 2), "cp x pp", "drop cp, or drop pp"),
        (dict(pp = 2, tp = 2, cp = 2), "cp x pp", "drop cp, or drop pp"),
        (dict(tp = 2, cp = 2, cp_backend = "ring"), "cp x tp", "cp_backend=ulysses"),
        (dict(tp = 2, cp = 2, cp_backend = "ulysses", hybrid = True), "cp x tp", "drop tp"),
        (dict(cp = 2, cp_backend = "ring", packing = True), "cp backend", "cp_backend=ulysses"),
        (dict(cp = 2, cp_backend = "ring", hybrid = True), "cp backend", "cp_backend=ulysses"),
        (dict(cp = 2, cp_backend = "ring", trainer = "dpo"), "cp backend", "cp_backend=ulysses"),
        (dict(cp = 2, cp_backend = "ring", sm = 7), "cp backend", "cp_backend=ulysses"),
        (dict(cp = 2, cp_backend = "ring", windowed = True), "cp x attention", "cp_backend=ulysses"),
        (dict(cp = 2, torch = (2, 6)), "cp x torch", "upgrade torch"),
        (
            dict(pp = 2, dp = 2, fsdp2 = True, trainer = "dpo"),
            "pp x trainer",
            "pp alone, with tp or with DDP replicas",
        ),
        (dict(pp = 2, mode = "full"), "pp x mode", "use LoRA, or UNSLOTH_FSDP2=1"),
        (dict(tp = 2, vllm = True), "pp / tp x vLLM", "fast_inference = False"),
    ],
)
def test_every_refusal_names_its_axis_and_the_alternative(query, axis, instead):
    from unsloth import parallel_capabilities as caps

    with pytest.raises(NotImplementedError) as info:
        caps.check(_q(**query))
    message = str(info.value)
    assert message.startswith(f"Unsloth: {axis}: ") and f"Instead: {instead}" in message, message


@pytest.mark.parametrize(
    "query",
    [
        dict(trainer = "dpo"),
        dict(trainer = "grpo", loss = "fused_rl", dp = 2),
        dict(packing = True),
        dict(mode = "full"),
        dict(mode = "full", packing = True, compile = "block", family = "qwen3"),
    ],
)
def test_cp_x_tp_runs_rl_packed_rows_and_full_finetuning(query):
    from unsloth import parallel_capabilities as caps

    query = _q(tp = 2, cp = 2, cp_backend = "ulysses", **query)
    caps.check(query)
    assert caps.cell_status(query)[0] == "supported"


def test_tp_with_a_tensor_parallel_vllm_engine_is_16bit_lora_only():
    from unsloth import parallel_capabilities as caps

    caps.check(_q(trainer = "grpo", tp = 2, vllm = True, vllm_tp = True), cells = False)
    caps.check(_q(trainer = "grpo", tp = 2, dp = 2, vllm = True, vllm_tp = True), cells = False)
    for refused in (
        dict(mode = "qlora"),
        dict(mode = "full"),
        dict(vllm_tp = False),
    ):
        query = dict(trainer = "grpo", tp = 2, vllm = True, vllm_tp = True)
        query.update(refused)
        with pytest.raises(NotImplementedError, match = "pp / tp x vLLM"):
            caps.check(_q(**query), cells = False)


@pytest.mark.parametrize(
    "query",
    [
        dict(tp = 2, cp = 2, cp_backend = "ulysses"),
        dict(dp = 2, tp = 2, cp = 2, cp_backend = "ulysses", fsdp2 = True),
        dict(cp = 2, cp_backend = "ulysses", packing = True, hybrid = True),
        dict(cp = 2, cp_backend = "ulysses", trainer = "grpo"),
        dict(cp = 2, cp_backend = "ring", sm = 9),
        dict(cp = 2, cp_backend = "ulysses", windowed = True),  # Ulysses runs the model's own attention
        dict(pp = 2, tp = 2, dp = 2, fsdp2 = True),
        dict(tp = 2, mode = "qlora"),
        dict(dp = 4, mode = "full", fsdp2 = True),
        dict(tp = 2, packing = True),  # packed-row numerics: test_tp_packed_rows_gloo.py
        dict(dp = 2, tp = 2, packing = True, fsdp2 = True),
    ],
)
def test_supported_cells_pass(query):
    from unsloth import parallel_capabilities as caps
    caps.check(_q(**query))


def test_registry_table_and_query_from_a_model():
    import types

    from unsloth import parallel_capabilities as caps

    table = caps.markdown_table()
    assert table.count("\n") == len(caps.RULES) + 1 and "| cp x pp |" in table
    config = types.SimpleNamespace(
        model_type = "qwen3_next",
        layer_types = ["linear_attention", "full_attention"],
        sliding_window = None,
    )
    model = types.SimpleNamespace(config = config, peft_config = {"default": 1})
    layout = types.SimpleNamespace(dp = 1, tp = 2, pp = 1, cp = 2, fsdp2 = False, cp_backend = None)
    q = caps.query_from(
        layout, None, model, types.SimpleNamespace(packing = False), cp_backend = "ulysses"
    )
    assert (q.family, q.hybrid, q.windowed, q.mode, q.cp, q.tp) == (
        "qwen3_next",
        True,
        False,
        "lora",
        2,
        2,
    )
    with pytest.raises(NotImplementedError, match = "hybrid"):
        caps.check(q)


def test_cp_env_with_a_plain_trainer_is_refused(clean_env):
    import transformers

    from unsloth.models import _utils

    clean_env.setenv("UNSLOTH_CP_SIZE", "2")

    class Plain(transformers.Trainer):
        def __init__(self):
            pass

    with pytest.raises(
        NotImplementedError,
        match = r"cp x trainer: .*Plain is not one of the trainers .*Instead: use SFTTrainer",
    ):
        _utils._parallel_capabilities_pre(Plain(), Plain.__init__, (), {}, None)


def test_banner_names_the_mesh_backend_and_batch():
    import types

    from unsloth import parallel_env as pe

    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            gradient_checkpointing = False,
        ),
        model = types.SimpleNamespace(config = types.SimpleNamespace(_attn_implementation = "sdpa")),
    )
    layout = pe.ParallelLayout(2, 2, 8, True, cp = 2)
    manager = types.SimpleNamespace(size = 2, backend = "ulysses")
    line = pe.announce(trainer, layout, manager)
    assert "mesh (pp 1, dp_replicate 1, dp_shard 2, cp 2, tp 2)" in line, line
    assert "effective batch 2 x 4 accumulation x 2 data parallel = 16 rows" in line
    assert (
        "cp backend ulysses" in line
        and "attention sdpa" in line
        and "gradient checkpointing off" in line
    )
    assert pe.announce(trainer, layout, manager) is None  # once per trainer


# The modularity contract: declarations, composition from them, and evidence per cell.


def test_every_contract_axis_has_declared_features():
    from unsloth import parallel_capabilities as caps

    kinds = {f.kind for f in caps.FEATURES}
    assert {
        "parallel",
        "precision",
        "compile",
        "attention",
        "packing",
        "memory",
        "kernels",
        "loss",
    } <= kinds
    names = {f.name for f in caps.FEATURES}
    assert {
        "ddp",
        "fsdp2",
        "tp",
        "pp",
        "cp.ulysses",
        "cp.ring",
        "block_compile",
        "flash_varlen",
        "flex",
    } <= names
    for f in caps.FEATURES:
        assert f.module and f.scope in ("instance", "class"), f
        # Context parallel binds its trainer wrappers per instance now (context_parallel._bind_instance_methods):
        # no feature still patches a class.
        assert f.scope == "instance", f.name
        assert set(f.hooks) | set(f.exclusive) <= set(caps.HOOKS), (f.name, f.hooks, f.exclusive)
        assert set(f.consumes) | set(f.uses) | set(f.produces) <= set(caps.METADATA), f.name
        assert set(f.mesh) <= {"dp", "tp", "pp", "cp"}, f.name
    table = caps.markdown_table("features")
    assert table.count("\n") == len(caps.FEATURES) + 1


@pytest.mark.parametrize(
    "query, match",
    [
        (
            dict(pp = 2, cp = 2, cp_backend = "ulysses"),
            r"pp x cp.ulysses: both run trainer.training_step",
        ),
        (dict(attention = "flash_varlen"), r"flash_varlen consumes cu_seqlens"),
    ],
)
def test_composition_follows_from_the_declarations(query, match):
    from unsloth import parallel_capabilities as caps
    with pytest.raises(NotImplementedError, match = match):
        caps.check_features(_q(**query))


def test_declarations_accept_what_composes():
    from unsloth import parallel_capabilities as caps
    assert caps.check_features(_q(attention = "flash_varlen", packing = True)) == [
        "lora",
        "flash_varlen",
        "packing",
    ]
    assert "cp.ulysses" in caps.check_features(
        _q(tp = 2, cp = 2, cp_backend = "ulysses", compile = "block")
    )


def test_every_cell_carries_three_kinds_of_evidence_that_exist():
    import os
    import re

    from unsloth import parallel_capabilities as caps

    here = os.path.dirname(os.path.abspath(__file__))
    for cell in caps.CELLS:
        if cell.missing():
            # A cell waiting for evidence says why, and is refused (tests below).
            assert cell.note, cell.name
        for kind in ("parity", "engagement", "compile"):
            ref = getattr(cell, kind)
            if ref is None:
                continue
            if ref.startswith("eager:"):
                assert cell.match["compile"] == ("eager",), cell.name
                continue
            tests = re.findall(r"(tests/[\w.]+\.py)::(\w+)", ref)
            assert tests and ref.startswith("tests/"), ref
            for path, name in tests:
                with open(os.path.join(os.path.dirname(here), path), encoding = "utf-8") as f:
                    assert f"def {name}(" in f.read(), ref
    assert caps.markdown_table("cells").count("\n") == len(caps.CELLS) + 1


@pytest.mark.parametrize(
    "extra, missing",
    [
        # unsloth_offload (Unsloth's checkpoint) is measured in the cp x tp cells; the legacy shim is not.
        (dict(memory = "unsloth_gc"), "memory='unsloth_gc'"),
        (dict(mode = "qlora", dp = 2), "mode='qlora'"),
        (dict(loss = "chunked_ce"), "loss='chunked_ce'"),
        (dict(family = "mistral"), "family='mistral'"),
        (dict(dp = 4), "dp=4"),
    ],
)
def test_a_composed_cell_without_evidence_is_refused(extra, missing):
    from unsloth import parallel_capabilities as caps

    query = _q(tp = 2, cp = 2, cp_backend = "ulysses", **extra)
    assert caps.cell_status(query)[0] == "unverified"
    with pytest.raises(
        NotImplementedError, match = "no numeric parity / engagement / compile evidence"
    ) as info:
        caps.check(query)
    assert missing in str(info.value)


def test_supported_cells_and_legacy_layouts(clean_env):
    from unsloth import parallel_capabilities as caps

    for query in (
        _q(tp = 2, cp = 2, cp_backend = "ulysses"),
        _q(tp = 2, cp = 2, dp = 2, cp_backend = "ulysses", memory = "gc"),
        _q(tp = 2, cp = 2, dp = 2, fsdp2 = True, cp_backend = "ulysses", compile = "block"),
        *(
            _q(
                tp = 2,
                cp = 2,
                cp_backend = "ulysses",
                compile = "block",
                kernels = True,
                loss = "fused_ce",
                memory = "unsloth_offload",
                family = family,
                mode = mode,
            )
            for family in ("llama", "qwen3")
            for mode in ("lora", "qlora")
        ),
    ):
        assert caps.cell_status(query)[0] == "supported", query
        caps.check(query)
    legacy = _q(tp = 2, dp = 2)
    assert caps.cell_status(legacy)[0] == "unverified"
    caps.check(legacy)  # shipped before the registry: runs unless strict
    assert caps.cell_status(_q(tp = 2))[0] == "single"
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError, match = "composition"):
        caps.check(legacy)
    caps.check(legacy, cells = False)  # the layout-only check at from_pretrained


@pytest.mark.parametrize("eager_runs", [True, False])
@pytest.mark.parametrize("mode", ["lora", "qlora"])
def test_an_older_torch_refusal_offers_eager_only_where_eager_runs(mode, eager_runs, monkeypatch):
    from unsloth import parallel_capabilities as caps

    if not eager_runs:
        cells = tuple(c for c in caps.CELLS if "eager" not in c.match.get("compile", ()))
        monkeypatch.setattr(caps, "CELLS", cells)
    query = _q(tp = 2, cp = 2, cp_backend = "ulysses", mode = mode, compile = "block", torch = (2, 12))
    status, why = caps.cell_status(query)
    assert status == "unverified" and "torch 2.12 < 2.13" in why
    assert ("UNSLOTH_BLOCK_COMPILE_LEGACY=0" in why) == eager_runs, why
    eager = caps.cell_status(dataclasses.replace(query, compile = "eager"))[0]
    assert (eager == "supported") == eager_runs


@pytest.mark.parametrize(
    "query, axis",
    [
        (dict(cp = 2, cp_backend = "ulysses", attention = "flex_sparse"), "cp x attention"),
        (dict(pp = 2, mode = "nvfp4"), "pp x precision"),
        (dict(pp = 2, pp_schedule = "interleaved"), "pp x schedule"),
    ],
)
def test_new_axis_rules(query, axis):
    from unsloth import parallel_capabilities as caps
    with pytest.raises(NotImplementedError, match = f"^Unsloth: {axis}: .*Instead: "):
        caps.check(_q(**query))


def test_query_reads_compile_memory_and_attention_from_the_model():
    import types

    import torch.utils.checkpoint as checkpoint

    from unsloth import parallel_capabilities as caps

    class Layer(torch.nn.Module):
        def forward(self, x):
            return x

    model = torch.nn.Sequential(Layer())
    model.config = types.SimpleNamespace(model_type = "llama", _attn_implementation = "flex_attention")
    q = caps.query_from(None, None, model, types.SimpleNamespace(gradient_checkpointing = True))
    assert (q.compile, q.attention, q.memory) == ("eager", "flex", "gc")
    Layer.forward._unsloth_block_compiled = True
    original = checkpoint.checkpoint

    def unsloth_checkpoint(*a, **k):
        return original(*a, **k)

    def unsloth_offloaded_gradient_checkpoint(*a, **k):  # the legacy zoo shim
        return original(*a, **k)

    seen = []
    for fn in (unsloth_checkpoint, unsloth_offloaded_gradient_checkpoint):
        checkpoint.checkpoint = fn
        try:
            q = caps.query_from(
                None, None, model, types.SimpleNamespace(gradient_checkpointing = True, packing = True)
            )
        finally:
            checkpoint.checkpoint = original
        seen.append((q.compile, q.memory, q.packing))
    assert seen == [("block", "unsloth_offload", True), ("block", "unsloth_offload_legacy", True)]


def test_compile_counters_count_breaks_and_recompiles():
    from unsloth.utils import compile_counters as cc

    torch._dynamo.reset()
    before = cc.snapshot()

    @torch.compile(backend = "aot_eager")
    def f(x):
        return x * 2 + 1

    f(torch.ones(3))
    f(torch.ones(3, 2))  # a rank change: one recompile
    used = cc.since(before)
    assert used["recompiles"] >= 1 and used["unique_graphs"] >= 2 and used["graph_breaks"] == 0
    assert cc.not_above(used, used) == []
    assert cc.not_above(
        {"graph_breaks": 1, "recompiles": 0}, {"graph_breaks": 0, "recompiles": 0}
    ) == ["graph_breaks 1 > 0"]


# transformers DistributedConfig names, reserved axes, HSDP.


@pytest.mark.parametrize(
    "raw, want",
    [
        ("fsdp=4,tp=2", {"tp": 2, "dp": 4, "fsdp": True}),
        (
            "fsdp_size=2,tp_size=2,cp_size=2,pp_size=2",
            {"tp": 2, "cp": 2, "pp": 2, "dp": 2, "fsdp": True},
        ),
        ("dp_shard=2,cp=2", {"cp": 2, "dp": 2, "fsdp": True}),
        ("dp_replicate=2,tp=2", {"tp": 2, "dp": 2, "fsdp": False}),
        ("fsdp=1,dp=2", {"fsdp": True, "dp": 2}),  # 0 / 1 stays the switch
        ("fsdp=0,tp=2", {"fsdp": False, "tp": 2}),
        # Failing before: the size-1 axis was compared with the other's dp and refused as a conflict.
        ("dp_shard=1,dp_replicate=2", {"dp": 2, "fsdp": False}),
        ("dp_shard=2,dp_replicate=1", {"dp": 2, "fsdp": True}),
        ("dp=2,dp_shard=1,dp_replicate=2", {"dp": 2, "fsdp": False}),
        # Expert parallel (models/ep_native.py); ep with tp / pp / cp / fsdp is refused by translate.
        ("ep=2", {"ep": 2}),
        ("ep_size=2,tp=2", {"ep": 2, "tp": 2}),
    ],
)
def test_distributed_config_names_are_accepted(raw, want):
    from unsloth import parallel_env as pe
    assert dict(pe.parse_parallel_spec(raw)) == want


@pytest.mark.parametrize(
    "raw, match",
    [
        ("efsdp=2", "expert FSDP"),
        ("dp_shard=2,dp_replicate=2", "HSDP"),
        ("dp=4,dp_shard=2", "disagrees"),
        ("fsdp=0,dp_shard=2", "disagrees"),
    ],
)
def test_reserved_and_conflicting_dp_keys_are_refused(raw, match):
    from unsloth import parallel_env as pe
    with pytest.raises(ValueError, match = match):
        pe.parse_parallel_spec(raw)


# Muon on shards.


class Muon(torch.optim.SGD):
    """A Muon outside torch.optim: whether it reads the local shard or the DTensor is unknown."""


def test_a_shard_unaware_muon_is_refused_on_fsdp2_and_tp_shards():
    from unsloth import parallel_capabilities as caps

    muon = Muon([torch.nn.Parameter(torch.randn(4, 4))], lr = 0.1)
    adamw = torch.optim.AdamW([torch.nn.Parameter(torch.randn(4, 4))])
    torch_muon = torch.optim.Muon([torch.nn.Parameter(torch.randn(4, 4))])
    for what in ("fsdp2", "tp"):
        with pytest.raises(
            NotImplementedError,
            match = r"^Unsloth: fsdp2 / tp x optimizer: another library's Muon .*torch.optim.Muon",
        ):
            caps.refuse_shard_unaware_optimizer(muon, what)
        caps.refuse_shard_unaware_optimizer(adamw, what)
        # torch.optim.Muon steps DTensor shards as whole matrices (tests/test_optim_muon_dtensor_gloo.py), as before.
        caps.refuse_shard_unaware_optimizer(torch_muon, what)
    caps.check(_q(dp = 2, optim = "muon"))  # DDP holds whole matrices
    from unsloth.models import fsdp2_native

    from unsloth.optimizers.muon import UnslothMuon

    ours = UnslothMuon([torch.nn.Parameter(torch.randn(4, 4))], lr = 0.1)
    ours_8bit = UnslothMuon([torch.nn.Parameter(torch.randn(4, 4))], lr = 0.1, momentum_8bit = True)
    caps.refuse_shard_unaware_optimizer(ours, "fsdp2")
    caps.refuse_shard_unaware_optimizer("muon", "fsdp2")
    fsdp2_native._refuse_bnb_optimizer_instance(ours)
    caps.refuse_shard_unaware_optimizer(ours_8bit, "fsdp2")
    caps.refuse_shard_unaware_optimizer("muon_8bit", "fsdp2")
    fsdp2_native._refuse_bnb_optimizer_instance(ours_8bit)
    for optimizer in (ours, "muon", ours_8bit, "muon_8bit"):
        caps.refuse_shard_unaware_optimizer(optimizer, "tp")
    marked = types.SimpleNamespace(
        optim = "adamw_torch", optim_args = "unsloth_muon=1,momentum_8bit=true"
    )
    assert caps._optimizer_name(marked) == "muon_8bit"
    caps.check(_q(fsdp2 = True, optim = caps._optimizer_name(marked)))
    # A name alone must not let an unrelated optimizer through the instance check.
    foreign = type("Muon_8bit", (Muon,), {})([torch.nn.Parameter(torch.randn(4, 4))], lr = 0.1)
    with pytest.raises(NotImplementedError, match = "Muon"):
        caps.refuse_shard_unaware_optimizer(foreign, "fsdp2")
    assert caps._optimizer_name(None, muon) != "muon"

    with pytest.raises(NotImplementedError, match = "Muon"):
        fsdp2_native._refuse_bnb_optimizer_instance(
            muon
        )  # every native FSDP2 optimizer hook calls it
    fsdp2_native._refuse_bnb_optimizer_instance(torch_muon)


def test_a_shard_unaware_muon_is_refused_before_native_fsdp2_shards(clean_env):
    import transformers

    from unsloth.models import _utils

    clean_env.setenv("UNSLOTH_FSDP2", "1")
    clean_env.setenv("WORLD_SIZE", "2")

    class Plain(transformers.Trainer):
        def __init__(
            self,
            model = None,
            args = None,
            optimizers = (None, None),
        ):
            pass

    muon = Muon([torch.nn.Parameter(torch.randn(4, 4))], lr = 0.1)
    with pytest.raises(NotImplementedError, match = "Muon"):
        _utils._parallel_capabilities_pre(
            Plain(), Plain.__init__, (), {"optimizers": (muon, None)}, None
        )
    torch_muon = torch.optim.Muon([torch.nn.Parameter(torch.randn(4, 4))])
    _utils._parallel_capabilities_pre(
        Plain(), Plain.__init__, (), {"optimizers": (torch_muon, None)}, None
    )


def test_adafactor_on_shards():
    # transformers' sums its statistics over the ranks (tests/test_sharded_optimizers_gloo.py); torch's cannot.
    import types

    from transformers.optimization import Adafactor

    from unsloth import parallel_capabilities as caps
    from unsloth.models import fsdp2_native

    p = [torch.nn.Parameter(torch.randn(4, 4))]
    theirs = Adafactor(p, lr = 1e-3, relative_step = False, scale_parameter = False)
    for what in ("fsdp2", "tp"):
        caps.refuse_shard_unaware_optimizer(theirs, what)
        caps.refuse_shard_unaware_optimizer("adafactor", what)
        with pytest.raises(NotImplementedError, match = r"torch.optim.Adafactor .*'adafactor'"):
            caps.refuse_shard_unaware_optimizer(torch.optim.Adafactor(p, lr = 1e-3), what)
    caps.check(_q(dp = 2, optim = "torch.optim.adafactor"))  # DDP holds whole matrices
    fsdp2_native._refuse_projection_optim(types.SimpleNamespace(optim = "adafactor"))


# MoE cells.


def test_moe_rows_cover_family_precision_aux_and_mode():
    import os
    import types

    from unsloth import parallel_capabilities as caps

    moe = [
        c
        for c in caps.CELLS
        if c.name.startswith("MoE ")
        and not c.name.endswith((", block compile", ", Unsloth checkpoint", ", multimodal"))
        and " stages" not in c.name
        and ", two ranks" not in c.name
    ]
    assert len(moe) == len(caps.MOE_FAMILIES) * 4 * 2 * 9
    proven = sorted(c.name for c in moe if not c.missing())
    assert "MoE qwen3_moe x lora+experts x aux off x cp" in proven
    assert "MoE qwen3_moe x full x aux off x fsdp2" in proven
    assert "MoE qwen3_moe x lora+experts x aux on x ddp" in proven
    assert "MoE qwen3_moe x lora+experts x aux off x ep_cp" in proven
    moe_q = dict(family = "qwen3_moe", moe = True, expert_lora = True)
    assert caps.cell_status(_q(cp = 2, cp_backend = "ulysses", **moe_q))[0] == "supported"
    # LoRA under cp with block compile, 4-bit or checkpointing plus the aux loss ran over two ranks only.
    for extra in (
        dict(compile = "block"),
        dict(mode = "qlora"),
        dict(expert_lora = False),
        dict(router_aux_loss = True, memory = "gc"),
    ):
        two = _q(cp = 2, cp_backend = "ulysses", **{**moe_q, **extra})
        assert caps.cell_status(two)[0] == "supported", (extra, caps.cell_status(two))
        caps.check(two)
        for more in (dict(cp = 4), dict(dp = 2), dict(cp_backend = "ring")):
            wider = dataclasses.replace(two, **more)
            assert caps.cell_status(wider)[0] != "supported", (extra, more)
    caps.check(_q(dp = 2, cp = 2, fsdp2 = True, cp_backend = "ulysses", **moe_q))
    caps.check(
        _q(
            cp = 2,
            cp_backend = "ulysses",
            compile = "block",
            **{**moe_q, "mode": "full", "expert_lora": False},
        )
    )
    # FSDP2 x cp block compile recompiles more than one process (measured): eager only.
    assert (
        caps.cell_status(
            _q(dp = 2, cp = 2, fsdp2 = True, cp_backend = "ulysses", compile = "block", **moe_q)
        )[0]
        != "supported"
    )
    for extra, why in (
        (dict(family = "qwen3_5_moe"), "no tiny-checkpoint gloo run"),
        (dict(mode = "qlora"), "4-bit experts need bitsandbytes on a GPU"),
        (dict(expert_lora = False), "not run yet"),
    ):
        with pytest.raises(NotImplementedError, match = why):
            caps.check(_q(cp = 4, cp_backend = "ulysses", **{**moe_q, **extra}))
    # Qwen3-MoE aux under Ulysses cp is supported; other families and the kill switch stay refused.
    aux_cp = _q(cp = 2, cp_backend = "ulysses", router_aux_loss = True, **moe_q)
    assert caps.cell_status(aux_cp)[0] == "supported"
    caps.check(aux_cp)
    caps.check(
        _q(cp = 2, cp_backend = "ulysses", router_aux_loss = True, memory = "unsloth_offload", **moe_q)
    )
    caps.check(_q(dp = 2, cp = 2, fsdp2 = True, cp_backend = "ulysses", router_aux_loss = True, **moe_q))
    with pytest.raises(NotImplementedError, match = r"no numeric parity"):
        caps.check(_q(cp = 4, cp_backend = "ulysses", router_aux_loss = True, memory = "gc", **moe_q))
    with pytest.raises(
        NotImplementedError, match = r"^Unsloth: MoE x pp / cp: .*run it without context parallel"
    ):
        caps.check(
            _q(cp = 2, cp_backend = "ulysses", router_aux_loss = True, **{**moe_q, "family": "phimoe"})
        )
    # The other cp router aux families (tests/test_cp_router_aux_gloo.py::test_family_*): lora (on the experts where
    # PEFT's all-linear adapts them) and full finetuning.
    for family in caps.CP_ROUTER_AUX_FAMILIES[1:]:
        expert_lora = family not in ("gpt_oss", "qwen3_5_moe")
        for mode in ("lora", "full"):
            q = _q(
                cp = 2,
                cp_backend = "ulysses",
                router_aux_loss = True,
                family = family,
                moe = True,
                mode = mode,
                expert_lora = expert_lora and mode == "lora",
                attention = "eager" if family == "gpt_oss" else "sdpa",
            )
            assert caps.cell_status(q)[0] == "supported", (family, mode, caps.cell_status(q))
            caps.check(q)
            if family.startswith("qwen4") and mode == "lora":
                continue  # ran with Unsloth's checkpointing: tests/test_cp_tp_rl_gloo.py
            gc = dataclasses.replace(q, memory = "unsloth_offload")
            if mode == "lora" and family in caps._MOE_CP2_FAMILIES:
                assert caps.cell_status(gc)[0] == "supported", (family, caps.cell_status(gc))
                gc = dataclasses.replace(gc, cp = 4)
            # The rest ran without checkpointing: Unsloth's checkpoint stays unadvertised there.
            assert caps.cell_status(gc)[0] != "supported", (family, mode, caps.cell_status(gc))
            with pytest.raises(NotImplementedError):
                caps.check(gc)
    with pytest.raises(
        NotImplementedError, match = r"^Unsloth: MoE x pp / cp: .*router_aux_loss_coef = 0.0"
    ):
        caps.check(_q(cp = 2, cp_backend = "ring", router_aux_loss = True, **moe_q))
    os.environ["UNSLOTH_CP_ROUTER_AUX"] = "0"
    try:
        with pytest.raises(
            NotImplementedError, match = r"^Unsloth: MoE x pp / cp: .*router_aux_loss_coef = 0.0"
        ):
            caps.check(aux_cp)
    finally:
        del os.environ["UNSLOTH_CP_ROUTER_AUX"]
    # Pipeline parallel carries the Qwen3-MoE router auxiliary loss (tests/test_pp_moe_aux_gloo.py): gpipe /
    # 1f1b, one stage per rank, aux on or off; other families, full finetuning and checkpointing over more than two
    # stages stay refused.
    for aux in (True, False):
        for schedule in ("gpipe", "1f1b"):
            pp_q = _q(pp = 2, pp_schedule = schedule, router_aux_loss = aux, **moe_q)
            assert caps.cell_status(pp_q)[0] == "supported", (aux, schedule)
            caps.check(pp_q)
    with pytest.raises(
        NotImplementedError, match = r"x pp' lacks .*Qwen2-MoE and Ernie 4.5 MoE only"
    ):
        caps.check(
            _q(pp = 2, pp_schedule = "gpipe", router_aux_loss = True, **{**moe_q, "family": "qwen3_next"})
        )
    with pytest.raises(NotImplementedError, match = r"x pp' lacks .*no gloo parity run"):
        caps.check(_q(pp = 2, pp_schedule = "gpipe", **{**moe_q, "family": "qwen3_next"}))
    # Mixtral / OLMoE / Qwen2-MoE / Ernie 4.5 MoE: carried, aux on or off (test_pp_moe_aux_gloo.py families).
    for family in ("mixtral", "olmoe", "qwen2_moe", "ernie4_5_moe"):
        for aux in (True, False):
            pp_q = _q(pp = 2, pp_schedule = "1f1b", router_aux_loss = aux, **{**moe_q, "family": family})
            assert caps.cell_status(pp_q)[0] == "supported", (family, aux)
    # gpt-oss pp with aux loss off runs; with it on the note names the switch.
    gpt_oss_q = {**moe_q, "family": "gpt_oss", "attention": "eager", "windowed": True}
    for extra in ({}, {"memory": "gc"}, {"memory": "unsloth_offload", "mode": "qlora"}):
        query = _q(pp = 2, pp_schedule = "gpipe", **{**gpt_oss_q, **extra})
        assert caps.cell_status(query)[0] == "supported", extra
        caps.check(query)
    with pytest.raises(NotImplementedError, match = r"x pp' lacks .*router_aux_loss_coef = 0.0"):
        caps.check(
            _q(
                pp = 2,
                pp_schedule = "gpipe",
                router_aux_loss = True,
                memory = "unsloth_offload",
                **gpt_oss_q,
            )
        )
    with pytest.raises(NotImplementedError, match = r"no numeric parity"):
        caps.check(_q(pp = 2, pp_schedule = "gpipe", **{**gpt_oss_q, "attention": "sdpa"}))
    with pytest.raises(NotImplementedError, match = r"^Unsloth: pp x schedule"):
        caps.check(_q(pp = 2, pp_schedule = "interleaved", **moe_q))
    with pytest.raises(NotImplementedError, match = r"^Unsloth: pp x mode"):
        caps.check(_q(pp = 2, pp_schedule = "gpipe", **{**moe_q, "mode": "full"}))
    with pytest.raises(NotImplementedError, match = r"no numeric parity"):
        caps.check(_q(pp = 3, pp_schedule = "gpipe", memory = "gc", **moe_q))
    for stages in (2, 4):  # proven
        caps.check(_q(pp = stages, pp_schedule = "gpipe", memory = "gc", **moe_q))
    with pytest.raises(NotImplementedError, match = r"no numeric parity"):
        caps.check(_q(pp = 2, dp = 2, pp_schedule = "gpipe", **moe_q))
    # Tensor parallel MoE runs (main's tp_native support): reported, not refused.
    assert caps.cell_status(_q(tp = 2, **moe_q))[0] == "unverified"
    caps.check(_q(tp = 2, **moe_q))
    assert caps.cell_status(_q(dp = 2, fsdp2 = True, router_aux_loss = True, **moe_q))[0] == "supported"
    assert (
        caps.cell_status(_q(dp = 2, router_aux_loss = True, **{**moe_q, "family": "gpt_oss"}))[0]
        == "unverified"
    )
    caps.check(
        _q(dp = 2, router_aux_loss = True, **{**moe_q, "family": "gpt_oss"})
    )  # dp alone: reported, runs


def test_aux_loss_is_read_the_way_trl_turns_it_on():
    import types

    from unsloth import parallel_capabilities as caps

    class SFTTrainer:
        pass

    config = types.SimpleNamespace(
        model_type = "qwen3_moe",
        num_experts = 4,
        output_router_logits = False,
        router_aux_loss_coef = 0.001,
    )
    model = types.SimpleNamespace(config = config)
    trl_default = types.SimpleNamespace(router_aux_loss_coef = None)
    assert caps.query_from(None, SFTTrainer, model, trl_default).router_aux_loss is True
    assert (
        caps.query_from(
            None, SFTTrainer, model, types.SimpleNamespace(router_aux_loss_coef = 0.0)
        ).router_aux_loss
        is False
    )
    assert (
        caps.query_from(None, None, model, trl_default).router_aux_loss is False
    )  # a plain Trainer
    config.output_router_logits = True
    assert caps.query_from(None, None, model, None).router_aux_loss is True
    dense = types.SimpleNamespace(
        model_type = "qwen3_next",
        num_experts = 2,
        num_hidden_layers = 2,
        mlp_only_layers = [0, 1],
        output_router_logits = True,
    )
    assert (
        caps.query_from(None, SFTTrainer, types.SimpleNamespace(config = dense), trl_default).moe
        is False
    )


def test_cp_with_native_fsdp2_is_a_supported_cell():
    from unsloth import parallel_capabilities as caps
    status, cell = caps.cell_status(_q(dp = 2, cp = 2, fsdp2 = True, cp_backend = "ulysses"))
    assert status == "supported" and "native FSDP2" in cell.name


# The notebooks launcher (fsdp2_scripts, M4) writes every axis and an agreeing UNSLOTH_FSDP2.

LAUNCHER_KEYS = ("dp", "tp", "pp", "cp", "fsdp", "cp_backend", "pp_schedule")


@pytest.mark.parametrize(
    "flag, world, legacy",
    [
        ("dp=2,tp=1,pp=1,cp=1,fsdp=1", "2", {"UNSLOTH_FSDP2": "1"}),
        ("dp=2,tp=1,pp=1,cp=1,fsdp=0", "2", {"UNSLOTH_FSDP2": "0"}),
        ("dp=1,tp=2,pp=1,cp=1,fsdp=0", "2", {"UNSLOTH_FSDP2": "0", "UNSLOTH_TP_SIZE": "2"}),
        (
            "dp=1,tp=1,pp=2,cp=1,fsdp=0,pp_schedule=1f1b",
            "2",
            {"UNSLOTH_FSDP2": "0", "UNSLOTH_PP_SIZE": "2", "UNSLOTH_PP_SCHEDULE": "1F1B"},
        ),
        (
            "dp=1,tp=1,pp=1,cp=2,fsdp=1,cp_backend=ulysses",
            "2",
            {"UNSLOTH_FSDP2": "true", "UNSLOTH_CP_SIZE": "2", "UNSLOTH_CP_BACKEND": "Ulysses"},
        ),
        (
            "dp=2,tp=2,pp=2,cp=2,fsdp=1",
            "16",
            {
                "UNSLOTH_FSDP2": "1",
                "UNSLOTH_TP_SIZE": "2",
                "UNSLOTH_PP_SIZE": "2",
                "UNSLOTH_CP_SIZE": "2",
            },
        ),
        (
            "dp=2,tp=1,pp=1,cp=1,fsdp=0,cp_backend=auto",
            "2",
            {"UNSLOTH_TP_SIZE": "1", "UNSLOTH_CP_SIZE": "1"},
        ),
    ],
)
def test_launcher_flag_with_agreeing_legacy_variables_is_accepted(clean_env, flag, world, legacy):
    import os

    from unsloth import parallel_env as pe

    clean_env.setenv("WORLD_SIZE", world)
    clean_env.setenv("UNSLOTH_PARALLEL", flag)
    for key, value in legacy.items():
        clean_env.setenv(key, value)
    spec = pe.apply_parallel_env()
    assert set(spec) <= set(LAUNCHER_KEYS)
    assert (
        pe.apply_parallel_env() == spec
    )  # idempotent: the second read agrees with what the first wrote
    fsdp = os.environ.get("UNSLOTH_FSDP2")
    assert fsdp in ("1", "0", "true") and (fsdp in ("1", "true")) == spec["fsdp"]


@pytest.mark.parametrize(
    "flag, legacy, name",
    [
        ("dp=2,tp=1,pp=1,cp=1,fsdp=1", {"UNSLOTH_FSDP2": "0"}, "UNSLOTH_FSDP2"),
        ("dp=1,tp=2,pp=1,cp=1,fsdp=0", {"UNSLOTH_TP_SIZE": "4"}, "UNSLOTH_TP_SIZE"),
        ("dp=1,tp=1,pp=1,cp=2,fsdp=0", {"UNSLOTH_CP_SIZE": "4"}, "UNSLOTH_CP_SIZE"),
        (
            "dp=1,tp=1,pp=1,cp=2,fsdp=0,cp_backend=ring",
            {"UNSLOTH_CP_BACKEND": "ulysses"},
            "UNSLOTH_CP_BACKEND",
        ),
        ("dp=2,tp=1,pp=1,cp=1,fsdp=0", {"UNSLOTH_PP_SIZE": "2"}, "UNSLOTH_PP_SIZE"),
    ],
)
def test_launcher_flag_with_a_disagreeing_legacy_variable_is_refused(clean_env, flag, legacy, name):
    from unsloth import parallel_env as pe

    clean_env.setenv("WORLD_SIZE", "2")
    clean_env.setenv("UNSLOTH_PARALLEL", flag)
    for key, value in legacy.items():
        clean_env.setenv(key, value)
    with pytest.raises(ValueError, match = f"{name}=.*asks for something else"):
        pe.apply_parallel_env()


def test_the_launcher_keys_are_accepted_and_efsdp_is_reserved():
    from unsloth import parallel_env as pe
    assert set(LAUNCHER_KEYS) <= set(pe._KEYS)
    assert "ep" in pe._KEYS and "efsdp" in pe._RESERVED


@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
def test_router_aux_loss_after_init_is_refused_under_cp_for_each_trl_trainer(kind):
    """SFTTrainer writes output_router_logits into the config; DPOTrainer / GRPOTrainer only set aux_loss_enabled
    and pass the flag per forward. The post-init guard reads both; router_aux_loss_coef = 0.0 runs."""
    import types

    from unsloth import context_parallel as cpm
    from unsloth import parallel_capabilities as caps

    def trainer(aux, coef):
        config = types.SimpleNamespace(
            model_type = "qwen3_moe",
            num_experts = 4,
            router_aux_loss_coef = 0.001,
            output_router_logits = aux and kind == "sft",
        )
        model = types.SimpleNamespace(config = config)
        args = types.SimpleNamespace(router_aux_loss_coef = coef)
        return types.SimpleNamespace(model = model, args = args, aux_loss_enabled = aux), model, args

    on, model, args = trainer(True, None)
    with pytest.raises(
        NotImplementedError, match = r"^Unsloth: MoE x pp / cp: .*router_aux_loss_coef = 0.0"
    ):
        cpm._refuse_router_aux_loss_after_init(on, 2)
    assert (
        caps.query_from(None, type(f"{kind.upper()}Trainer", (), {}), model, args).router_aux_loss
        is True
    )
    off, model, args = trainer(False, 0.0)
    cpm._refuse_router_aux_loss_after_init(off, 2)
    assert (
        caps.query_from(None, type(f"{kind.upper()}Trainer", (), {}), model, args).router_aux_loss
        is False
    )


def _strict_sft(monkeypatch, inits):
    """__init__ rejects unknown keywords, like TRL's SFTTrainer: CP option left in kwargs is a TypeError."""
    import trl

    class SFTTrainer:
        def __init__(
            self,
            model = None,
            args = None,
            train_dataset = None,
            peft_config = None,
        ):
            inits.append(args)
            self.model, self.args = model, args

    monkeypatch.setattr(trl, "SFTTrainer", SFTTrainer)
    cp.patch_sft_trainer()
    return SFTTrainer


def _stop_at_cp_runtime(monkeypatch):
    def stop(self, *a, **k):
        raise RuntimeError(
            "stop"
        )  # past the pre-init steps; the CP runtime checks need a process group

    monkeypatch.setattr(cp, "_check_cp_runtime", stop)


@pytest.mark.parametrize("via", ["env", "kwarg"])
def test_cp_without_trainer_args_builds_the_default_config(clean_env, via):
    import trl

    inits = []
    Trainer = _strict_sft(clean_env, inits)
    _stop_at_cp_runtime(clean_env)
    kwargs = {}
    if via == "env":
        clean_env.setenv("UNSLOTH_CP_SIZE", "2")
        clean_env.setenv("UNSLOTH_CP_BACKEND", "ulysses")
    else:
        kwargs = dict(context_parallel_size = 2, context_parallel_backend = "ulysses")
    with pytest.raises(RuntimeError, match = "stop"):
        Trainer(model = torch.nn.Linear(2, 2), train_dataset = [], **kwargs)
    (args,) = inits
    assert isinstance(args, trl.SFTConfig), type(args)
    assert args.context_parallel_size == 2 and args.context_parallel_backend == "ulysses"


def test_auto_backend_reads_the_config_of_a_model_id(clean_env):
    import types

    import transformers

    inits = []
    Trainer = _strict_sft(clean_env, inits)
    _stop_at_cp_runtime(clean_env)
    loaded = []

    def from_pretrained(name, *a, **k):
        loaded.append(name)
        return types.SimpleNamespace(
            num_attention_heads = 6, num_key_value_heads = 6, model_type = "llama"
        )

    clean_env.setattr(transformers.AutoConfig, "from_pretrained", from_pretrained)
    args = types.SimpleNamespace(context_parallel_size = 4, context_parallel_backend = "auto")
    with pytest.raises(RuntimeError, match = "stop"):
        Trainer(model = "org/six-heads", args = args)
    assert loaded == ["org/six-heads"]
    # 6 heads do not split over cp 4: the loaded model would fail Ulysses' divisibility check.
    assert args.context_parallel_backend == "ring", args.context_parallel_backend
    assert args._unsloth_cp_backend_auto is True


def test_pre_init_query_reads_a_pending_peft_config(clean_env):
    import types

    from peft import LoraConfig
    from unsloth import parallel_capabilities as caps

    inits = []
    Trainer = _strict_sft(clean_env, inits)
    _stop_at_cp_runtime(clean_env)
    clean_env.setenv("UNSLOTH_TP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "4")
    clean_env.setenv("UNSLOTH_CP_BACKEND", "ulysses")
    model = _Packable(
        4
    )  # a dense llama, trainable, no adapters yet: full finetuning without the peft_config
    args = lambda: types.SimpleNamespace(context_parallel_size = 1)
    clean_env.setattr(  # one mode refused, so the message tells which mode the query read
        caps, "RULES", (caps.Rule("cp x tp", "full", lambda q: q.mode == "full", "test", "none"),)
    )
    with pytest.raises(NotImplementedError, match = "cp x tp"):
        Trainer(model = model, args = args())
    with pytest.raises(RuntimeError, match = "stop"):
        Trainer(model = model, args = args(), peft_config = LoraConfig(r = 8))


class UnslothDPOConfig:  # what the generated module defines next to UnslothDPOTrainer
    context_parallel_size = 1
    context_parallel_backend = "auto"


def test_rl_cp_without_trainer_args_builds_the_default_config(clean_env):
    inits = []

    class UnslothDPOTrainer:
        def __init__(
            self,
            model = None,
            ref_model = None,
            args = None,
            train_dataset = None,
        ):
            inits.append(args)
            self.model, self.args = model, args

    UnslothDPOTrainer.__module__ = __name__
    cp.patch_rl_trainer(UnslothDPOTrainer, "dpo_trainer")
    _stop_at_cp_runtime(clean_env)
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    with pytest.raises(RuntimeError, match = "stop"):
        UnslothDPOTrainer(model = torch.nn.Linear(2, 2), train_dataset = [])
    (args,) = inits
    assert isinstance(args, UnslothDPOConfig) and args.context_parallel_size == 2


def test_pp_env_refuses_router_aux_loss_split_over_micro_batches():
    # The env pipeline forms the aux loss over the whole split batch (one-GPU objective) only under GPipe, which
    # runs every forward before the first backward; an explicit 1F1B / multi-stage schedule is refused.
    import types

    from unsloth.models import pp_env

    owner = types.SimpleNamespace(
        config = types.SimpleNamespace(output_router_logits = True), router_aux_loss_coef = 0.01
    )
    stage = types.SimpleNamespace(
        ctx = types.SimpleNamespace(moe = types.SimpleNamespace(owner = owner, config = owner.config)),
        env_layout = None,
        num_stages = 2,
        schedule = "1f1b",
    )
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        pp_env._refuse_split_router_aux(stage, 2)
    pp_env._refuse_split_router_aux(stage, 1)
    stage.schedule_auto = True  # UNSLOTH_PP_SCHEDULE unset: the step runs GPipe
    pp_env._refuse_split_router_aux(stage, 2)
    stage.schedule_auto, stage.schedule = False, "gpipe"
    pp_env._refuse_split_router_aux(stage, 2)
    stage.schedule, stage.spec = "gpipe", types.SimpleNamespace(multi = True)
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        pp_env._refuse_split_router_aux(stage, 2)
    del stage.spec
    stage.schedule = "1f1b"
    owner.config.output_router_logits = False
    pp_env._refuse_split_router_aux(stage, 2)

    # A wrapper keeps both settings on its text_config.
    text = types.SimpleNamespace(output_router_logits = True, router_aux_loss_coef = 0.01)
    wrapper = type("Qwen4ExpForConditionalGeneration", (), {})()
    wrapper.config = types.SimpleNamespace(text_config = text)
    stage.ctx.moe = types.SimpleNamespace(owner = wrapper, config = text)
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        pp_env._refuse_split_router_aux(stage, 2)
    text.router_aux_loss_coef = 0.0
    pp_env._refuse_split_router_aux(stage, 2)


def test_pp_env_router_aux_split_is_refused_before_the_trainer_init():
    import types

    import transformers
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from unsloth.models import pp_env

    config = Qwen3MoeConfig(
        vocab_size = 32,
        hidden_size = 8,
        intermediate_size = 8,
        moe_intermediate_size = 8,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 4,
        num_experts = 4,
        num_experts_per_tok = 2,
        router_aux_loss_coef = 0.5,
        output_router_logits = True,
    )
    model = Qwen3MoeForCausalLM(config)

    def layout(
        mb = None,
        schedule = "1f1b",
        auto = False,
    ):
        return types.SimpleNamespace(
            pp = 2,
            microbatches = mb,
            schedule = schedule,
            schedule_auto = auto,
            env_vars = "UNSLOTH_PP_SIZE=2",
        )

    def args(
        bs,
        coef = "absent",
        eval_strategy = "no",
        eval_bs = 1,
    ):
        a = types.SimpleNamespace(
            per_device_train_batch_size = bs,
            eval_strategy = eval_strategy,
            per_device_eval_batch_size = eval_bs,
        )
        if coef != "absent":
            a.router_aux_loss_coef = coef
        return a

    rows = list(range(64))

    def refuse(*a, **k):
        k = {"train_dataset": rows, "eval_dataset": rows, **k}
        return pp_env._refuse_split_router_aux_at_init(*a, **k)

    T, SFT = transformers.Trainer, type("SFTTrainer", (transformers.Trainer,), {})
    # Explicit 1F1B: a split training batch is refused before the split.
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        refuse(T, args(2), layout(), model)
    with pytest.raises(NotImplementedError, match = "into 2 micro-batches"):
        refuse(T, args(1), layout(), model)  # 1F1B pads up to pp
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        refuse(SFT, args(2, coef = None), layout(), model)  # TRL takes the architecture's coefficient
    with pytest.raises(NotImplementedError, match = "only the GPipe schedule does that"):
        refuse(SFT, args(4, coef = 0.1), layout(), model)  # TRL turns it on inside its __init__
    with pytest.raises(NotImplementedError, match = "into 4 micro-batches"):
        refuse(
            T,
            args(8),
            types.SimpleNamespace(**vars(layout()), dp = 2),
            model,
            train_dataset = rows[:16],
        )
    # GPipe, or the default schedule (which then runs GPipe): the aux loss is formed over the whole batch.
    for allowed in (layout(schedule = "gpipe"), layout(auto = True), layout(mb = 4, schedule = "gpipe")):
        refuse(T, args(4), allowed, model)
        refuse(SFT, args(4, coef = 0.1), allowed, model)
        refuse(T, args(1, eval_strategy = "steps", eval_bs = 4), allowed, model)
    refuse(T, args(4), layout(mb = 1), model)
    refuse(T, args(4), layout(mb = 1, schedule = "gpipe"), model)
    refuse(SFT, args(4, coef = 0.0), layout(), model)
    refuse(T, args(4), layout(mb = 3), model)  # the step raises its own error
    model.router_aux_loss_coef = 0.0
    refuse(T, args(4), layout(), model)
    model.router_aux_loss_coef = 0.5
    config.output_router_logits = False
    refuse(T, args(4), layout(), model)
    refuse(T, args(4), layout(), model.model)  # not a carried family: the split decides
    config.output_router_logits = True
    # Evaluation runs forward only: never refused, whatever the schedule.
    eval_only = args(8, eval_strategy = "steps", eval_bs = 4)
    refuse(T, eval_only, layout(), model, train_dataset = None)
    refuse(T, args(8), layout(), model, train_dataset = iter(rows))
    packed = args(8)
    packed.packing = True
    refuse(T, packed, layout(schedule = "gpipe"), model)


def test_pp_env_refusals_know_whether_the_trainer_trains(monkeypatch):
    import types

    import transformers

    from unsloth.models import _utils as unsloth_utils
    from unsloth.models import pp_env, tp_env

    seen = []
    monkeypatch.setenv("UNSLOTH_PP_SIZE", "2")
    monkeypatch.setattr(
        tp_env,
        "env_layout",
        lambda: types.SimpleNamespace(pp = 2, tp = 1, env_vars = "UNSLOTH_PP_SIZE=2"),
    )
    monkeypatch.setattr(
        pp_env,
        "pp_trainer_refusals",
        lambda *a, **k: seen.append((k["train_dataset"], k["eval_dataset"])),
    )
    trainer = object.__new__(transformers.Trainer)
    init = transformers.Trainer.__init__
    a = types.SimpleNamespace()
    unsloth_utils._pipeline_parallel_env_refusals(trainer, init, (), {"args": a})
    unsloth_utils._pipeline_parallel_env_refusals(
        trainer, init, (), {"args": a, "train_dataset": [1]}
    )
    unsloth_utils._pipeline_parallel_env_refusals(trainer, init, (None, a, None, [1]), {})
    unsloth_utils._pipeline_parallel_env_refusals(trainer, init, (None, a), {"eval_dataset": [1]})
    assert seen == [(None, None), ([1], None), ([1], None), (None, [1])]


def test_pending_expert_lora_counts_in_the_capability_query():
    # Failing before: SFTTrainer(peft_config = LoraConfig(target_modules = expert projections)) was queried as
    # attention-only LoRA (expert_lora read only the attached adapters) and hit an unverified cell.
    import types

    import torch
    from unsloth import parallel_capabilities as caps

    class Expert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Linear(4, 4)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)
            self.experts = torch.nn.ModuleList([Expert(), Expert()])

    model = Block()
    assert caps._pending_expert_lora(
        model, types.SimpleNamespace(target_modules = ["down_proj"], target_parameters = None)
    )
    assert caps._pending_expert_lora(
        model, types.SimpleNamespace(target_modules = None, target_parameters = ["x"])
    )
    assert not caps._pending_expert_lora(
        model, types.SimpleNamespace(target_modules = ["q_proj"], target_parameters = None)
    )
    q = caps.query_from(
        model = model,
        peft_config = types.SimpleNamespace(target_modules = ["down_proj"], target_parameters = None),
    )
    assert q.expert_lora


def test_pp_dp_optimizer_hook_takes_self_optimizer_when_create_returns_none():
    import inspect

    from unsloth.models import pp_env

    # The wrapper must not hand None to the step hook (a create_optimizer override may only set self.optimizer).
    src = inspect.getsource(pp_env)
    assert "optimizer = trainer.optimizer" in src


def test_pp_replica_syncs_parameters_trained_before_a_freeze():
    # Failing before: gather_replica synced only parameters that currently require grad, so freezing the model
    # for generate / export dropped the trained adapters from the other stages' copies.
    import types

    import torch
    from unsloth.models import pp_env

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].requires_grad_(False)
    stage = types.SimpleNamespace(model = model)
    pp_env._note_trained(stage)
    model.requires_grad_(False)
    assert pp_env._trained_names(stage) == ["1.weight", "1.bias"]


def test_pp_checkpoint_load_releases_the_replica_first(monkeypatch):
    # Failing before: a replica left by generate made the checkpoint layout check see every stage's parameters.
    import unsloth.models.tp_native as tp_native
    from unsloth.models import pp_env

    order = []
    monkeypatch.setattr(pp_env, "release_replica", lambda model: order.append("release"))
    monkeypatch.setattr(
        tp_native, "_tp_load_from_checkpoint", lambda self, *a, **k: order.append("load")
    )
    trainer = __import__("types").SimpleNamespace(model = object())
    pp_env._pp_load_from_checkpoint(trainer, "ckpt")
    assert order == ["release", "load"]


def test_pp_env_runs_sft_loss_types_the_schedule_skips_in_the_trainers_step():
    # Failing before: SFTConfig(loss_type = "dft") was accepted, and the pipeline step (plain causal LM loss)
    # silently trained with NLL instead of DFT.
    import types

    import trl
    from unsloth.models import pp_env

    if "loss_type" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        # Unsloth drops loss_type with a warning there, so there is nothing to refuse.
        pytest.skip("TRL < 0.23 has no SFTConfig.loss_type")
    layout = types.SimpleNamespace(env_vars = "UNSLOTH_PP_SIZE=2")
    dft = trl.SFTConfig(output_dir = "unused", report_to = "none", loss_type = "dft")
    pp_env.pp_trainer_refusals(trl.SFTTrainer, dft, layout)
    assert "loss_type" in pp_env.driver_reason(trl.SFTTrainer, dft)
    nll = trl.SFTConfig(output_dir = "unused", report_to = "none")
    pp_env.pp_trainer_refusals(trl.SFTTrainer, nll, layout)
    assert pp_env.driver_reason(trl.SFTTrainer, nll) is None


def test_repeated_parallelize_keeps_inherited_variables(clean_env):
    # Failing before: a second call cleared every legacy variable and restored only its own output, so an
    # inherited UNSLOTH_FSDP2=1 left alone by both calls turned a native FSDP2 run into DDP.
    import os

    import unsloth as u
    from unsloth.models import tp_env

    clean_env.setenv("WORLD_SIZE", "4")
    clean_env.setenv("UNSLOTH_FSDP2", "1")
    tp_env._reset_env_layout()
    try:
        assert u.parallelize(tp = 2) == {"UNSLOTH_TP_SIZE": "2"}
        tp_env._reset_env_layout()
        assert u.parallelize(tp = 2) == {"UNSLOTH_TP_SIZE": "2"}
        assert os.environ.get("UNSLOTH_FSDP2") == "1"
        tp_env._reset_env_layout()
        # What the earlier call wrote (cp) still goes away when the next call drops it.
        u.parallelize(tp = 2, cp = 2)
        tp_env._reset_env_layout()
        u.parallelize(tp = 2)
        assert "UNSLOTH_CP_SIZE" not in os.environ and os.environ["UNSLOTH_TP_SIZE"] == "2"
        assert os.environ.get("UNSLOTH_FSDP2") == "1"
    finally:
        for key in _ENV:
            os.environ.pop(key, None)
        tp_env._reset_env_layout()


def test_block_compile_cells_carry_a_torch_floor():
    # torch 2.10 failed the block compile cells' own compile gates (recompiles 6 > 1 under cp x tp, 1 > 0 for MoE
    # under cp), so those cells cover torch >= BLOCK_COMPILE_TORCH only and older versions get the eager cells.
    from unsloth import parallel_capabilities as caps

    assert caps.BLOCK_COMPILE_TORCH == (
        2,
        13,
    )  # tests/test_parallel_cp_compose_gloo.py skips below the same floor
    block = _q(tp = 2, cp = 2, cp_backend = "ulysses", compile = "block")
    eager = _q(tp = 2, cp = 2, cp_backend = "ulysses", compile = "eager")
    assert caps.cell_status(block)[0] == "supported"
    assert caps.cell_status(eager)[0] == "supported"
    old = _q(tp = 2, cp = 2, cp_backend = "ulysses", compile = "block", torch = (2, 10))
    status, reason = caps.cell_status(old)
    assert (
        status == "unverified"
        and "torch 2.10 < 2.13" in reason
        and "UNSLOTH_BLOCK_COMPILE_LEGACY=0" in reason
    ), reason
    assert (
        caps.cell_status(_q(tp = 2, cp = 2, cp_backend = "ulysses", compile = "eager", torch = (2, 10)))[0]
        == "supported"
    )
    moe = dict(family = "qwen3_moe", moe = True, mode = "full", cp = 2, cp_backend = "ulysses")
    assert caps.cell_status(_q(compile = "block", **moe))[0] == "supported"
    assert caps.cell_status(_q(compile = "block", torch = (2, 10), **moe))[0] == "unverified"
    assert caps.cell_status(_q(compile = "eager", torch = (2, 10), **moe))[0] == "supported"


def test_tp_checkpoint_layout_records_the_cp_width(clean_env, monkeypatch):
    # Failing before: dp_mesh is the flattened (dp, cp) mesh, so a tp=2,cp=2 checkpoint (one data replica) and a
    # tp=2 one with two replicas had the same layout, and a resume across them skipped the wrong number of rows.
    from types import SimpleNamespace

    from unsloth.models import tp_env, tp_native

    mesh = SimpleNamespace(size = lambda: 2)
    monkeypatch.setattr(tp_native, "_tp_meshes", lambda model: (mesh, mesh))
    monkeypatch.setattr(tp_native, "_pp_size", lambda model: 1)
    monkeypatch.setattr(tp_native, "_ddp_mesh", lambda model: object())
    trainer = SimpleNamespace(model = torch.nn.Linear(4, 4))
    layouts = {}
    for cp in (1, 2):
        monkeypatch.setattr(tp_env, "_LAYOUT", SimpleNamespace(cp = cp))
        layouts[cp] = tp_native._tp_layout(trainer)
    assert layouts[1] != layouts[2] and layouts[2]["cp"] == 2
    assert "cp" not in layouts[1]  # tp-only checkpoints keep their old keys


def test_cp_x_tp_never_turns_padding_free_on_automatically(clean_env, monkeypatch):
    # Failing before: under tp=2,cp=2 the auto padding-free choice set padding_free = True with packing = False,
    # and the capability check then refused the run as packed, with no setting left for the user to change.
    from types import SimpleNamespace

    import unsloth.trainer as trainer_module

    clean_env.setenv("UNSLOTH_TP_SIZE", "2")
    clean_env.setenv("UNSLOTH_CP_SIZE", "2")
    monkeypatch.setattr(trainer_module, "_auto_padding_choice", lambda *a, **k: (True, "test"))
    monkeypatch.setattr(
        trainer_module, "configure_padding_free", lambda c: setattr(c, "padding_free", True)
    )
    config = SimpleNamespace(packing = False, padding_free = None, max_length = 64)
    _auto_packing(monkeypatch, config, _Packable(4))
    assert config.padding_free is not True and config.packing is False
    # An explicit request stays, so the capability check refuses it with the alternative.
    config = SimpleNamespace(packing = True, padding_free = None, max_length = 64)
    _auto_packing(monkeypatch, config, _Packable(4))
    assert config.packing is True


def test_sft_ring_packing_reaches_the_released_fallback():
    # Failing before: the pre-init capability check refused ring x packing for SFT before the SFT wrapper could
    # turn packing off with its notice (the released behaviour), for explicit ring and for auto choosing ring.
    from types import SimpleNamespace

    from unsloth import parallel_capabilities as caps

    class SFTTrainer:
        pass

    layout = SimpleNamespace(dp = 1, tp = 1, pp = 1, cp = 2, fsdp2 = False, cp_backend = None, schedule = None)
    args = SimpleNamespace(packing = True, padding_free = None)
    caps.check_layout(layout, SFTTrainer, None, args, cp_backend = "ring")
    # Other trainers have no such fallback: still refused before anything runs.
    with pytest.raises(NotImplementedError, match = "ring context parallel with packed rows"):
        caps.check_layout(layout, None, None, args, cp_backend = "ring")


def test_pp_replica_restores_detached_layers_with_the_live_adapter_state():
    # Failing before: gather_replica put the other stages' LoRA layers back with their adapters enabled, so
    # generate inside model.disable_adapter() ran a partly adapted model, a different part on each rank.
    import inspect

    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    from unsloth.models import pp_env

    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(8, 8)
            self.b = torch.nn.Linear(8, 8)

    model = get_peft_model(Two(), LoraConfig(r = 2, target_modules = ["a", "b"]))
    inner = model.base_model.model
    detached = inner.b  # another stage's layer, kept off the model while split
    inner.b = torch.nn.Identity()
    grads = {n: p.requires_grad for n, p in detached.named_parameters()}
    with model.disable_adapter():
        pp_env._apply_adapter_state(detached, pp_env._adapter_state(model))
        assert all(m.disable_adapters for m in detached.modules() if isinstance(m, BaseTunerLayer))
    pp_env._apply_adapter_state(detached, pp_env._adapter_state(model))
    assert not any(m.disable_adapters for m in detached.modules() if isinstance(m, BaseTunerLayer))
    assert {n: p.requires_grad for n, p in detached.named_parameters()} == grads
    assert "_apply_adapter_state(module, adapters)" in inspect.getsource(pp_env.gather_replica)


@pytest.mark.parametrize(
    "schedule, microbatches, expect, auto",
    [
        (None, None, "1f1b", True),
        (None, "1", "gpipe", True),
        (None, "2", "1f1b", True),
        ("gpipe", "1", "gpipe", False),
    ],
)
def test_default_schedule_resolved_in_the_layout(clean_env, schedule, microbatches, expect, auto):
    # Sharded loading records layout.schedule; the low-micro-batch GPipe fallback must already be in it.
    from unsloth import parallel_env as pe
    from unsloth.models import pp_native

    clean_env.setattr(pp_native, "_check_torch_pipelining", lambda: None)
    clean_env.setenv("WORLD_SIZE", "2")
    clean_env.setenv("UNSLOTH_PP_SIZE", "2")
    if schedule:
        clean_env.setenv("UNSLOTH_PP_SCHEDULE", schedule)
    if microbatches:
        clean_env.setenv("UNSLOTH_PP_MICROBATCHES", microbatches)
    layout = pe.read_layout()
    assert layout.schedule == expect
    assert layout.schedule_auto is auto


@pytest.mark.parametrize(
    "cuda, xpu, force_cpu, allow_cpu, expect",
    [
        (True, True, False, False, "cuda"),
        (False, True, False, False, "xpu"),
        (False, False, False, False, None),
        (False, True, True, False, None),
        (True, False, True, False, None),
        (True, False, True, True, "cuda"),
        (False, True, True, True, "xpu"),
    ],
)
def test_local_accelerator_is_cuda_then_xpu(clean_env, cuda, xpu, force_cpu, allow_cpu, expect):
    from unsloth import parallel_env as pe

    clean_env.setattr(torch.cuda, "is_available", lambda: cuda)
    clean_env.setattr(torch.xpu, "is_available", lambda: xpu, raising = False)
    for name, on in (("UNSLOTH_FORCE_CPU", force_cpu), ("UNSLOTH_ALLOW_CPU", allow_cpu)):
        if on:
            clean_env.setenv(name, "1")
        else:
            clean_env.delenv(name, raising = False)
    assert pe._local_accelerator(torch) == expect


@pytest.mark.parametrize(
    "cuda, xpu, force_cpu, backend, device",
    [
        (False, True, False, "cpu:gloo,xpu:xccl", "xpu"),
        (True, False, False, "nccl", "cuda"),
        (False, False, False, "gloo", "cpu"),
        (False, True, True, "gloo", "cpu"),
        (True, False, True, "gloo", "cpu"),
    ],
)
def test_mesh_builds_the_process_group_and_mesh_on_the_rank_device(
    clean_env, cuda, xpu, force_cpu, backend, device
):
    from torch.distributed import device_mesh
    from unsloth import nccl_env
    from unsloth import parallel_env as pe

    calls = {}
    clean_env.delenv("UNSLOTH_ALLOW_CPU", raising = False)
    if force_cpu:
        clean_env.setenv("UNSLOTH_FORCE_CPU", "1")
    else:
        clean_env.delenv("UNSLOTH_FORCE_CPU", raising = False)
    clean_env.setenv("LOCAL_RANK", "1")
    clean_env.setattr(torch.cuda, "is_available", lambda: cuda)
    clean_env.setattr(torch.xpu, "is_available", lambda: xpu, raising = False)
    for name in ("cuda", "xpu"):
        clean_env.setattr(
            getattr(torch, name),
            "set_device",
            lambda i, name = name: calls.setdefault("set_device", (name, i)),
            raising = False,
        )
    clean_env.setattr(torch.distributed, "is_initialized", lambda: "backend" in calls)
    clean_env.setattr(torch.distributed, "get_world_size", lambda *a: 2)
    clean_env.setattr(torch.distributed, "get_rank", lambda *a: 0)
    clean_env.setattr(
        nccl_env, "init_default_process_group", lambda b, **k: calls.setdefault("backend", b)
    )
    clean_env.setattr(
        device_mesh, "init_device_mesh", lambda d, shape, **k: calls.setdefault("mesh", (d, shape))
    )
    layout = pe.ParallelLayout(tp = 2, dp = 1, world = 2, fsdp2 = False)
    clean_env.setattr(layout, "check_backend", lambda: None)
    layout.mesh()
    assert calls["backend"] == backend
    assert calls["mesh"] == (device, (2,))
    assert calls.get("set_device") == (None if device == "cpu" else (device, 1))


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
@pytest.mark.parametrize(
    "device_map, index",
    [
        (lambda kind: None, 3),
        (lambda kind: "auto", 3),
        (lambda kind: 1, 1),
        (lambda kind: f"{kind}:1", 1),
        (lambda kind: torch.device(kind, 1), 1),
        (lambda kind: {"": 1}, 1),
        (lambda kind: {"": f"{kind}:1"}, 1),
        (lambda kind: kind, 3),
        (lambda kind: torch.device(kind), 3),
        (lambda kind: {"": kind}, 3),
    ],
    ids = [
        "none",
        "auto",
        "int",
        "str",
        "device",
        "dict-int",
        "dict-str",
        "str-bare",
        "device-bare",
        "dict-bare",
    ],
)
def test_load_device_honors_an_explicit_device_on_cuda_and_xpu(clean_env, kind, device_map, index):
    import types

    from unsloth.models import tp_native

    clean_env.setattr(getattr(torch, kind), "current_device", lambda: 3, raising = False)
    device_map = device_map(kind)
    mesh = types.SimpleNamespace(device_type = kind)
    assert tp_native._load_device(device_map, mesh) == torch.device(kind, index)
    assert tp_native._load_device(
        device_map, types.SimpleNamespace(device_type = "cpu")
    ) == torch.device("cpu")


def test_gather_agreements_use_no_float64_tensors(clean_env):
    import types

    import torch.distributed as dist
    from unsloth.models import tp_native, tp_replica

    seen = []

    def collective(*args, **kwargs):
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        tensors += [
            t for a in args if isinstance(a, list) for t in a if isinstance(t, torch.Tensor)
        ]
        seen.extend(t.dtype for t in tensors)

    fake = types.SimpleNamespace(get_world_size = lambda *a: 2, get_backend = lambda g = None: "gloo")

    def all_gather(rows, mine):
        collective(rows, mine)
        for row in rows:
            row.copy_(mine)

    fake.all_gather = all_gather
    clean_env.setattr(tp_replica, "_dist", lambda: fake)
    room = tp_replica._room(3 << 30, 5 << 30, torch.device("cpu"))
    assert room[0] == (3 << 30, 5 << 30)

    mesh = types.SimpleNamespace(ndim = 1, get_group = lambda d: "g")
    local = torch.zeros(4)
    shard = types.SimpleNamespace(
        _local_tensor = local, numel = local.numel, element_size = local.element_size, device_mesh = mesh
    )
    from unsloth.models import coalesced_gather

    clean_env.setattr(coalesced_gather, "_enabled", lambda: True)
    clean_env.setattr(tp_native, "_local_free_bytes", lambda device: 1 << 40)
    clean_env.setattr(dist, "is_available", lambda: True)
    clean_env.setattr(dist, "is_initialized", lambda: True)
    clean_env.setattr(dist, "get_rank", lambda g = None: 0)
    clean_env.setattr(dist, "get_backend", lambda g = None: "gloo")
    clean_env.setattr(dist, "all_reduce", lambda t, **k: collective(t))
    assert tp_native._coalesce_agreed([shard]) is True
    assert seen and torch.float64 not in seen


def test_portable_size_vote_uses_no_float64_tensor(clean_env):
    import types

    from unsloth.models import portable_resume, tp_native

    seen = []

    def all_reduce(t, *a, **k):
        seen.append(t.dtype)
        t.mul_(2)

    clean_env.setattr(
        portable_resume, "_dist", lambda: types.SimpleNamespace(all_reduce = all_reduce)
    )
    clean_env.setattr(tp_native, "_flag_device", lambda group = None: torch.device("cpu"))
    clean_env.delenv("UNSLOTH_PORTABLE_RESUME", raising = False)
    model = torch.nn.Linear(4, 4)
    model.bias.requires_grad_(False)
    assert portable_resume.portable_size_decision(model) == (True, None)
    assert seen == [torch.int64]


def test_full_finetuning_on_tensor_parallel_fsdp2_replicas_is_refused_by_the_table():
    from unsloth import parallel_capabilities as caps

    layout = dict(tp = 2, dp = 2, mode = "full")
    with pytest.raises(NotImplementedError, match = r"^Unsloth: tp x mode: .*UNSLOTH_FSDP2=0"):
        caps.check(_q(fsdp2 = True, **layout))
    caps.check(_q(fsdp2 = False, **layout))
    caps.check(_q(fsdp2 = True, **{**layout, "mode": "lora"}))
