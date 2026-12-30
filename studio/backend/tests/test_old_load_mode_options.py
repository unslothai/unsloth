# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama.cpp removed --mlock, --mmap, --no-mmap and --direct-io: a typed one stopped every model."""

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference.llama_server_args import (  # noqa: E402
    old_load_mode_as_load_mode as translate,
    resolve_effective_load_state,
)

NOW = {"--load-mode", "-lm", "--model"}
BOTH = NOW | {"--mlock", "--mmap", "--no-mmap", "--direct-io", "-dio", "--no-direct-io", "-ndio"}
OLD = BOTH - {"--load-mode", "-lm"}

FORMS = [
    (["--mlock"], "mmap+mlock"),
    (["-mlock"], "mmap+mlock"),
    (["--mmap"], "mmap"),
    (["--no-mmap"], "none"),
    (["-no-mmap"], "none"),
    (["--direct-io"], "dio"),
    (["-dio"], "dio"),
    (["--no-direct-io"], "none"),
    (["-ndio"], "none"),
    (["--no-mmap", "--mlock"], "mlock"),
    (["--load-mode", "none", "--mlock"], "mlock"),
    # The last one decides, as it did in llama.cpp.
    (["--mlock", "--no-mmap"], "none"),
    (["--no-mmap", "--load-mode", "mmap"], "mmap"),
    (["--no-mmap", "-lm", "dio"], "dio"),
    (["--load-mode=mmap", "--no-mmap"], "none"),
]


@pytest.mark.parametrize("typed,mode", FORMS)
def test_an_old_option_becomes_the_load_mode_it_means(typed, mode):
    argv = ["llama-server", "-m", "m.gguf", *typed, "--jinja"]
    new, env = translate(argv, {"PATH": "x"}, NOW)
    assert new == ["llama-server", "-m", "m.gguf", "--load-mode", mode, "--jinja"]
    assert env == {"PATH": "x"}
    # Everything that plans RAM reads the same meaning before and after.
    assert resolve_effective_load_state(new) == resolve_effective_load_state(argv)


@pytest.mark.parametrize("known", [BOTH, OLD, set(), None])
def test_a_server_that_knows_the_old_names_gets_them_unchanged(known):
    argv = ["llama-server", "--mlock", "--no-mmap", "--direct-io"]
    assert translate(argv, {"LLAMA_ARG_MLOCK": "1"}, known) is None


def test_a_launch_without_an_old_option_stays_as_it_is():
    for argv in (["llama-server"], ["llama-server", "--load-mode", "none"]):
        assert translate(argv, {"LLAMA_ARG_LOAD_MODE": "mmap"}, NOW) is None


@pytest.mark.parametrize(
    "env,mode",
    [
        ({"LLAMA_ARG_MLOCK": "1"}, "mmap+mlock"),
        ({"LLAMA_ARG_MLOCK": "0"}, None),
        ({"LLAMA_ARG_MMAP": "1"}, "mmap"),
        ({"LLAMA_ARG_MMAP": "0"}, "none"),
        ({"LLAMA_ARG_NO_MMAP": "1"}, "none"),
        ({"LLAMA_ARG_DIO": "1"}, "dio"),
        ({"LLAMA_ARG_NO_DIO": "1"}, "none"),
        ({"LLAMA_ARG_NO_MMAP": "1", "LLAMA_ARG_LOAD_MODE": "mmap"}, "mmap"),
    ],
)
def test_an_old_variable_becomes_the_load_mode_it_means(env, mode):
    argv, new = translate(["llama-server"], env, NOW)
    assert argv == ["llama-server"]
    assert new == ({} if mode is None else {"LLAMA_ARG_LOAD_MODE": mode})
    assert resolve_effective_load_state([], new) == resolve_effective_load_state([], env)
    # An option on the line still wins over a variable.
    argv, new = translate(["llama-server", "--mmap"], env, NOW)
    assert resolve_effective_load_state(argv, new) == (False, False, False)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_studio_hands_no_old_option_to_the_server(tmp_path):
    typed = {
        "mlock": ["--mlock"],
        "mmap": ["--mmap"],
        "no_mmap": ["--no-mmap", "--no-warmup"],
        "dio": ["-dio"],
        "nothing": [],
    }
    profiles = {name: {"extra_args": args} for name, args in typed.items()}
    cells = {name: f"cpu-linux|qwen35_9b_q4kxl|v0|g4|r32|{name}" for name in typed}
    [plans] = H.plan_variants(tmp_path, [(list(cells.values()), {})], profiles = profiles)
    for name, cell in cells.items():
        argv = plans[cell][2]
        assert not {"--mlock", "--mmap", "--no-mmap", "-dio"} & set(argv), (name, argv)
    assert H.flag(plans[cells["mmap"]][2], "--load-mode") == "mmap"
    assert H.flag(plans[cells["dio"]][2], "--load-mode") == "dio"
    assert "mlock" in H.flag(plans[cells["mlock"]][2], "--load-mode")
