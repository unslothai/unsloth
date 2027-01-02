# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402

ENV = L._NO_DRAFTER_PLAN_ENV
QWEN, MUSE, G12 = "qwen38_27b_q4kxl", "muse_glimmer_q4kxl", "gemma4_12b_q4kxl"
MOE = "qwen36_35b_a3b_mtp_q4kxl"
QWEN4 = "qwen4_35b_a3b_iq3xxs"
linux_only = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
FREE = {24: 22800, 16: 15400, 12: 11400}


def _cell(
    model,
    spec,
    ctx,
    free = None,
    group = "cuda-win",
    vram = 24,
    extra = "",
):
    return f"{group}|{model}|v{vram}|g4|r64|{spec}_{ctx}_{free or FREE[vram]}{extra}"


# Set by hand beside the context and the drafter.
BY_HAND = {
    "_np": {"n_parallel": 4},
    "_f16": {"kv": "f16"},
    "_ub": {"n_ubatch": 512},
    "_mlock": {"load_mode": "mlock"},
    "_ngl": {"extra_args": ["-ngl", "99"]},
    "_mtp": {"extra_args": ["--spec-type", "draft-mtp"]},
    "_anp": {"extra_args": ["-np", "4"]},
    "_actk": {"extra_args": ["-ctk", "q8_0", "-ctv", "q8_0"]},
    "_aft": {"extra_args": ["--fit-target", "1024"]},
    "_env": {"env": {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "3"}},
    "_enp": {"env": {"LLAMA_ARG_N_PARALLEL": "4"}},
    "_egg": {"env": {"GGML_CUDA_GRAPH_RESERVE_MIB": "0"}},
    "_two": {"second_gpu": "NVIDIA GeForce RTX 4090|24564|22800|8.9"},
}
BESIDE = {
    "_q8": {"kv": "q8_0"},
    "_novis": {"disable_vision": True},
    "_wsl": {"wsl": True},
    "_one": {"gpu_ids": [0]},
}
HUB = {"_hub": {"from_hub": True}}
OOM = {"_oom": {"gpu_oom_restarts": 1, "gpu_oom_named": 1}}
EXTRAS = {**BY_HAND, **BESIDE, **OOM, **HUB}


def _profiles(*cids):
    out = {}
    for cid in cids:
        name = cid.rsplit("|", 1)[1]
        spec, ctx, free, *more = name.split("_")
        out[name] = {
            "free_mib": int(free),
            "spec": spec,
            **({"ctx": int(ctx)} if int(ctx) else {}),
            **({} if spec in ("auto", "off") else {"depth": 3}),
            **(EXTRAS["_" + more[0]] if more else {}),
        }
    return out


def _facts(argv):
    return tuple(H.flag(argv, f) for f in ("-c", "--fit", "-ngl", "--spec-type"))


def _as_off(cid):
    head, name = cid.rsplit("|", 1)
    return f"{head}|off_" + name.split("_", 1)[1]


@linux_only
def test_the_model_stays_whole_on_the_card(tmp_path):
    cids = [
        _cell(QWEN, "mtp", 131072),
        _cell(QWEN, "mtp", 98304, 22000),
        _cell(MUSE, "dflash", 524288),
        _cell(G12, "mtp", 131072, vram = 12),
        _cell(QWEN, "mtp", 163840, 24100, "cuda-linux"),
        _cell(MUSE, "dflash", 786432, 24100, "cuda-linux"),
        *(
            _cell(QWEN, "mtp", 131072, group = "cuda-linux" if e == "_wsl" else "cuda-win", extra = e)
            for e in BESIDE
        ),
    ]
    plain = [_as_off(c) for c in cids]
    new, old = H.plan_variants(
        tmp_path, [(cids + plain, {}), (cids, {ENV: "0"})], profiles = _profiles(*cids, *plain)
    )
    for cid, off in zip(cids, plain):
        ctx = cid.rsplit("|", 1)[1].split("_")[1]
        assert new[cid][2] == new[off][2], (new[cid][1], new[off][1])
        assert _facts(new[cid][2]) == (ctx, "off", "-1", None), new[cid][1]
        assert _facts(old[cid][2])[:3] == (ctx, "on", None), old[cid][1]
        assert "draft" in _facts(old[cid][2])[3], old[cid][1]


@linux_only
def test_the_named_context_holds_both(tmp_path):
    asked = [_cell(QWEN, "mtp", 131072), _cell(MUSE, "dflash", 524288)]
    for n, cid in enumerate(asked):
        H.plan_variants(tmp_path / f"a{n}", [([cid], {})], profiles = _profiles(cid))
        logs = "".join(p.read_text(errors = "ignore") for p in (tmp_path / f"a{n}").rglob("*.log"))
        limit = int(re.search(r"The draft model is off: .*? Up to (\d+) tokens both fit", logs)[1])
        at = cid.replace(cid.split("_")[-2], str(limit))
        ((row, summ, argv),) = H.plan_variants(
            tmp_path / f"b{n}", [([at], {})], profiles = _profiles(at)
        )[0].values()
        assert limit >= 0.8 * int(cid.split("_")[-2])
        assert _facts(argv)[:3] == (str(limit), "off", "-1") and "draft" in _facts(argv)[3], summ


@linux_only
def test_a_model_from_the_hub_plans_like_the_file(tmp_path):
    hub = [
        _cell(QWEN, "mtp", 163840, 24100, "cuda-linux", extra = "_hub"),
        _cell(MUSE, "dflash", 786432, 24100, "cuda-linux", extra = "_hub"),
    ]
    files = [cid.removesuffix("_hub") for cid in hub]
    plans = H.plan_variants(tmp_path, [(hub + files, {})], profiles = _profiles(*hub, *files))[0]
    for cid, file in zip(hub, files):
        assert _facts(plans[cid][2])[1:] == ("off", "-1", None), (cid, plans[cid][1])
        assert _facts(plans[cid][2]) == _facts(plans[file][2])


@linux_only
def test_16_bit_kv_stays(tmp_path):
    cids = [
        _cell(MUSE, "dflash", 32768, 15900, "cuda-linux", vram = 16),
        _cell(MUSE, "dflash", 4096, 15900, "cuda-linux", vram = 16),
    ]
    for cid, (row, summ, argv) in H.plan_variants(
        tmp_path, [(cids, {})], profiles = _profiles(*cids)
    )[0].items():
        assert _facts(argv)[1:] == ("off", "-1", None), summ
        assert "q8_0" not in argv and "q8_0" not in str(row["env_added"]), summ


@linux_only
def test_drafts_from_the_text_stay(tmp_path):
    both, ngram = _cell(QWEN, "mtp+ngram", 131072), _cell(QWEN, "ngram", 131072)
    profiles = _profiles(both, ngram)
    del profiles[ngram.rsplit("|", 1)[1]]["depth"]
    plans = H.plan_variants(tmp_path, [([both, ngram], {})], profiles = profiles)[0]
    assert plans[both][2] == plans[ngram][2], (plans[both][1], plans[ngram][1])
    assert _facts(plans[both][2]) == ("131072", "off", "-1", "ngram-mod")


@linux_only
def test_a_second_start_reuses_the_server(tmp_path):
    cids = [
        _cell(QWEN, "mtp", 131072),
        _cell(MUSE, "dflash", 524288),
        _cell(QWEN, "mtp", 163840, 24100, "cuda-linux"),
    ]
    profiles = {name: {**p, "server_runs": 1} for name, p in _profiles(*cids).items()}
    for cid, (row, summ, argv) in H.plan_variants(tmp_path, [(cids, {})], profiles = profiles)[
        0
    ].items():
        assert _facts(argv)[3] is None, summ
        assert row["started"]["reused"] is True, cid


@linux_only
def test_no_context_is_named_when_none_holds_both(tmp_path):
    cid = _cell(MUSE, "dflash", 4096, 15900, "cuda-linux", vram = 16)
    row, summ, argv = H.plan_variants(tmp_path, [([cid], {})], profiles = _profiles(cid))[0][cid]
    assert _facts(argv) == ("4096", "off", "-1", None), summ
    assert row["spec_fallback_reason"] == "drafter_off_card"
    logs = "".join(p.read_text(errors = "ignore") for p in tmp_path.rglob("*.log"))
    assert "The draft model is off: " in logs and "tokens both fit" not in logs


@linux_only
def test_every_other_plan_stays(tmp_path):
    cids = [
        # Both fit, or the context is Auto's.
        _cell(QWEN, "mtp", 98304),
        _cell(QWEN, "mtp", 106496),
        _cell(QWEN, "mtp", 0),
        _cell(MUSE, "dflash", 393216),
        _cell(G12, "mtp", 98304, vram = 12),
        _cell(G12, "mtp", 262144, vram = 16),
        # The model alone does not fit either.
        _cell(QWEN, "mtp", 262144),
        _cell(MUSE, "dflash", 1048576),
        _cell(MUSE, "dflash", 65536, vram = 16),
        # The model has no such drafter.
        _cell(QWEN, "dspark", 131072),
        # Without the drafter it fits with 8-bit K/V or one chat only.
        _cell(G12, "mtp", 32768, 9400, vram = 10),
        # Experts in RAM cost less than layers.
        _cell(MOE, "mtp", 262144),
        # An Auto launch of experts that searches its context in steps.
        _cell(QWEN4, "auto", 0, 17360, "cuda-linux"),
        # Too few chats would stay.
        _cell(QWEN, "mtp", 180224, 24100, "cuda-linux"),
        # Auto decides by itself.
        _cell(QWEN, "auto", 131072),
        _cell(MUSE, "auto", 524288),
        # More is set by hand, or there is a second card.
        *(_cell(QWEN, "mtp", 131072, extra = e) for e in BY_HAND),
        _cell(QWEN, "mtp", 131072, group = "rocm-linux"),
        _cell(QWEN, "mtp", 131072, group = "vulkan-win"),
    ]
    new, old = H.plan_variants(
        tmp_path, [(cids, {}), (cids, {ENV: "0"})], profiles = _profiles(*cids)
    )
    for cid in cids:
        assert new[cid][2] == old[cid][2], (cid, new[cid][1], old[cid][1])
    assert "draft" in _facts(new[cids[0]][2])[3]


@linux_only
def test_a_restart_after_a_memory_crash_keeps_the_model_whole(tmp_path):
    cid = _cell(QWEN, "mtp", 131072, extra = "_oom")
    new, old = H.plan_variants(
        tmp_path, [([cid], {}), ([cid], {ENV: "0"})], profiles = _profiles(cid)
    )
    assert _facts(new[cid][0]["restarts"][0][0]) == ("131072", "off", "-1", None)
    assert _facts(old[cid][0]["restarts"][0][0])[:3] == ("131072", "on", None)


def _backend():
    return SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())


TODAY = L._one_card.Plan(131072, 4, True, False, False)


@pytest.mark.parametrize(
    "plan, spilled, kept",
    [
        (TODAY._replace(slots = 3, drafter = False), False, True),
        (TODAY._replace(drafter = False), True, False),
        (TODAY._replace(ctx = 65536, drafter = False), False, False),
        (TODAY._replace(drafter = False, full_kv = True), False, True),
        (TODAY._replace(drafter = False, slots = 2), False, True),
        (TODAY._replace(drafter = False, slots = 1), False, False),
    ],
)
def test_the_plan_without_the_drafter_must_keep_the_context_on_the_card(plan, spilled, kept):
    passes = []

    @L._plan_again_without_drafter
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        again = L._NO_DRAFTER_PLAN.plan
        passes.append(again.on if again else None)
        if again is None:
            raise L._NoDrafterPlan(TODAY)
        again.settle(plan if again.on else TODAY, spilled if again.on else True)
        return True

    assert load(_backend(), None)
    assert passes == ([None, True] if kept else [None, True, False])
    assert L._NO_DRAFTER_PLAN.plan is None


def test_a_cancel_between_the_plans_ends_the_load():
    backend = _backend()

    @L._plan_again_without_drafter
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        self._cancel_event.set()
        raise L._NoDrafterPlan(TODAY)

    assert load(backend, None) is False
    assert L._NO_DRAFTER_PLAN.plan is None
