# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Below sm_61 a step that checks more than 8 tokens makes ggml-cuda unpack the output matrix (GiBs): llama-server ends (#27884)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

CAPS = {"ngram_mod_flavor": "new"}
ROWS = "LLAMA_SPEC_LONG_ROWS"


def _ngram(
    n_min,
    n_max,
    types = "ngram-mod",
):
    return (
        f"--spec-type {types} --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min {n_min} "
        f"--spec-ngram-mod-n-max {n_max}"
    )


def _run(
    argv,
    caps = CAPS,
    user = None,
    shares_rows = True,
):
    found = lc._old_cuda_draft_launch(
        ["llama-server", *argv.split()], caps, user, shares_rows = shares_rows
    )
    return found and (" ".join(found[0][1:]), found[1])


@pytest.mark.parametrize("slots, n_max", [(1, 7), (2, 6), (3, 5), (4, 4)])
def test_all_chats_together_check_eight_tokens(slots, n_max):
    argv, env = _run(f"--parallel {slots} --spec-default --jinja")
    assert argv == f"--parallel {slots} {_ngram(4, n_max)} --jinja"
    # llama.cpp: rows a step = one a chat + the shared ones, at least one shared row a chat.
    shared = int(env.get(ROWS, 0))
    assert shared >= slots or slots == 1
    assert slots + (shared or n_max) == 8


@pytest.mark.parametrize("slots, want", [(1, (4, 7)), (2, (3, 3)), (3, None), (4, None)])
def test_a_llama_cpp_without_shared_rows(slots, want):
    argv, env = _run(f"--parallel {slots} --spec-default", shares_rows = False)
    assert env == {}
    assert _ngram(*want) in argv if want else "--spec-type none" in argv


@pytest.mark.parametrize("shares_rows", [True, False])
def test_more_than_four_chats_get_no_drafts(shares_rows):
    argv, env = _run("--parallel 5 --spec-default", shares_rows = shares_rows)
    assert "--spec-type none" in argv and env == {}


@pytest.mark.parametrize(
    "slots, depth, want",
    [(1, 3, 3), (1, 15, 7), (2, 3, 3), (2, 7, 3), (3, 2, 1), (4, 2, 1), (4, 1, 1)],
)
def test_a_drafter_fits_when_all_chats_write(slots, depth, want):
    argv, env = _run(f"--parallel {slots} --spec-type draft-mtp --spec-draft-n-max {depth}")
    assert argv == f"--parallel {slots} --spec-type draft-mtp --spec-draft-n-max {want}"
    assert slots * (1 + want) <= 8 and env == {ROWS: "0", "LLAMA_SPEC_EXTEND": "0"}


def test_a_drafter_without_a_depth_gets_one():
    argv, _env = _run("--parallel 4 --spec-type draft-mtp")
    assert argv.endswith("--spec-type draft-mtp --spec-draft-n-max 1")


@pytest.mark.parametrize("slots, want", [(1, (4, 7)), (2, (3, 3)), (4, None)])
def test_a_chain_keeps_its_drafter(slots, want):
    types = "ngram-mod,draft-dflash"
    argv, _env = _run(f"--parallel {slots} --spec-draft-n-max 3 {_ngram(48, 64, types)}")
    if want:
        assert argv == f"--parallel {slots} --spec-draft-n-max 3 {_ngram(*want, types)}"
    else:
        assert "--spec-type draft-dflash " in argv and "--spec-draft-n-max 1 " in argv


def test_more_than_four_chats_load_no_drafter():
    argv, _env = _run("--parallel 5 --model-draft d.gguf --spec-type draft-mtp --jinja")
    assert argv == "--parallel 5 --spec-type none --jinja"


@pytest.mark.parametrize(
    "user", [["--spec-ngram-mod-n-max", "32"], ["--spec-default"], ["--spec-type=ngram-mod"]]
)
def test_typed_drafts_win(user):
    assert _run("--spec-default", user = user) is None


@pytest.mark.parametrize("user", [["-md", "d.gguf"], ["--model-draft=d.gguf"]])
def test_a_typed_drafter_wins(user):
    assert _run("--parallel 5 --spec-default -md d.gguf", user = user) is None


@pytest.mark.parametrize(
    "user", [["--top-k", "40"], ["--temp", "-1"], ["--no-mmap"], ["--alias", ""]]
)
def test_other_typed_arguments_keep_the_limit(user):
    assert _run("--parallel 4 --spec-default", user = user) == _run("--parallel 4 --spec-default")


@pytest.mark.parametrize(
    "slots, shares_rows, want", [(1, True, 7), (4, True, 4), (4, False, None), (5, True, None)]
)
def test_ngram_simple_is_limited_too(slots, shares_rows, want):
    argv, env = _run(f"--parallel {slots} --spec-type ngram-simple", shares_rows = shares_rows)
    tail = f"ngram-simple --spec-ngram-simple-size-m {want}" if want else "none"
    assert argv == f"--parallel {slots} --spec-type {tail}"
    assert env == ({ROWS: "4"} if want == 4 else {})


def test_other_builds_drafters_and_the_switch(monkeypatch):
    assert _run("--spec-default", caps = {"ngram_mod_flavor": "legacy"}) is None
    assert _run("--jinja") is None
    monkeypatch.setenv(lc._OLD_CUDA_DRAFTS_ENV, "0")
    assert _run("--spec-default") is None


def _backend(
    monkeypatch,
    cards,
    code = (50, 52, 60, 61),
):
    b = lc.LlamaCppBackend()
    monkeypatch.setattr(b, "_cuda_compute_caps", lambda: cards)
    monkeypatch.setattr(b, "_GPU_IDS_ARE_PCI_INDICES", True, raising = False)
    monkeypatch.setattr(b, "_visibility_mask_is_unmappable", lambda: False)
    monkeypatch.setattr(b, "_resolve_visible_physical_ids", lambda: None)
    monkeypatch.setattr(b, "_installed_llama_cuda_sms", lambda *_: frozenset(code))
    monkeypatch.setattr(b, "probe_server_capabilities", lambda *_: CAPS)
    monkeypatch.setattr(b, "_installed_ggml_backends", lambda *_: frozenset({"cpu", "cuda"}))
    monkeypatch.setattr(lc, "_lib_reads_env", lambda *_: True)
    monkeypatch.delenv(ROWS, raising = False)
    return b


CMD = ["llama-server", "--parallel", "4", "--spec-default"]
SHORT = ["llama-server", "--parallel", "4", *_ngram(4, 4).split()]


@pytest.mark.parametrize("sm", [50, 52, 60])
def test_cards_below_61_get_the_limit(monkeypatch, sm):
    b = _backend(monkeypatch, {0: sm})
    env = {"A": "1"}
    assert b._old_cuda_spawn(CMD, env, (0,), None) == (SHORT, {"A": "1", ROWS: "4"})
    assert b._old_cuda_spawn(CMD, env, None, None)[0] == SHORT
    assert b._old_cuda_spawn(CMD, env, (0,), ["--top-k", "40"])[0] == SHORT
    assert env == {"A": "1"}


@pytest.mark.parametrize("sm", [61, 70, 75, 89])
def test_newer_cards_keep_the_launch(monkeypatch, sm):
    b = _backend(monkeypatch, {0: sm})
    assert b._old_cuda_spawn(CMD, {}, (0,), None) == (CMD, {})


def test_one_old_card_counts_only_if_the_launch_uses_it(monkeypatch):
    b = _backend(monkeypatch, {0: 60, 1: 89}, (50, 61, 75, 86, 89))
    order = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert b._old_cuda_spawn(CMD, {}, (0, 1), None)[0] == SHORT
    assert b._old_cuda_spawn(CMD, {}, (1,), None)[0] is CMD
    for device, short in (("CUDA0", True), ("CUDA1", False), ("none", False)):
        cmd = [*CMD, "--device", device]
        assert (b._old_cuda_spawn(cmd, order, None, None)[0] is not cmd) == short


def test_other_backends_keep_the_launch(monkeypatch):
    b = _backend(monkeypatch, {0: 52})
    for libs in ({"base", "cpu"}, {"cpu", "vulkan"}):
        monkeypatch.setattr(b, "_installed_ggml_backends", lambda *_, _l = libs: frozenset(_l))
        assert b._old_cuda_spawn(CMD, {}, (0,), None) == (CMD, {})
    assert b._old_cuda_spawn(CMD, {}, (), None) == (CMD, {})


def test_a_drafter_loses_only_studios_longer_rows(monkeypatch):
    b = _backend(monkeypatch, {0: 60})
    cmd = ["llama-server", "--parallel", "2", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    env: dict = {}
    assert b._old_cuda_spawn(cmd, env, (0,), None) == (cmd, env)
    assert b._old_cuda_spawn(cmd, {ROWS: "128"}, (0,), None) == (cmd, {ROWS: "0"})


def test_both_spawn_paths_shorten():
    source = Path(lc.__file__).read_text(encoding = "utf-8")
    assert source.count("self._old_cuda_spawn(") == 2
