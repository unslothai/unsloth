# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk on a 24 GB card: a longer context where unused chat memory is lent to the experts."""

import sys

import _launch_plan_harness as H
import core.inference.llama_cpp as lc
import pytest

pytestmark = pytest.mark.xdist_group("nemochonk_24gb_long_ctx")
linux_only = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")

SWITCH = lc._NEMOCHONK_LONG_CTX_24GB_ENV
IQ2, DRAFT = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "/m/mtp-NemoChonk-Q8_0.gguf"
# The fixtures have UD-Q4_K_XL only; its context falls in the same way.
FILES = {"constants": {"_NEMOCHONK_LONG_CTX_24GB_FILES": ["ud-q4_k_xl", "q8_0"]}}
NEMO = "nemochonk_95b_a7b_q4kxl|v24|g4|r64"


def _card(
    free,
    name = "NVIDIA GeForce RTX 3090",
    cc = "8.6",
    total = 24576,
    **more,
):
    return {"cuda_card": (name, cc), "total_mib": total, "free_mib": free, **FILES, **more}


CHANGES = {
    "linux_20200": ("cuda-linux", _card(20200)),
    "linux_22600": ("cuda-linux", _card(22600)),
    "linux_4090": ("cuda-linux", _card(23800, "NVIDIA GeForce RTX 4090", "8.9", 24564)),
}
STAYS = {
    "win_20800": ("cuda-win", _card(20800)),
    "win_23400": ("cuda-win", _card(23400)),
    "other_file": ("cuda-linux", {**_card(22600), "constants": {}}),
    "half_used_32gb": ("cuda-linux", _card(22600, "NVIDIA GeForce RTX 5090", "12.0", 32607)),
    "wsl": ("cuda-linux", _card(22600, wsl = True)),
    "set_ctx": ("cuda-linux", _card(22600, ctx = 65536)),
    "set_ubatch": ("cuda-linux", _card(22600, n_ubatch = 1024)),
    "set_chats": ("cuda-linux", _card(22600, n_parallel = 2)),
    "set_kv": ("cuda-linux", _card(22600, kv = "f16")),
    "typed_ctx": ("cuda-linux", _card(22600, extra_args = ["-c", "65536"])),
    "typed_ubatch": ("cuda-linux", _card(22600, extra_args = ["-ub", "1024"])),
    "typed_fit": ("cuda-linux", _card(22600, extra_args = ["--fit-target", "2048"])),
    "env_ctx": ("cuda-linux", _card(22600, env = {"LLAMA_ARG_CTX_SIZE": "65536"})),
    "env_lend": ("cuda-linux", _card(22600, env = {"LLAMA_KV_LEND": "0"})),
    "after_a_memory_crash": ("cuda-linux", _card(22600, oom_headroom_mib = 1024)),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = {**CHANGES, **STAYS}
    ids = {k: f"{group}|{NEMO}|nemo24_{k}" for k, (group, _p) in cells.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(
        tmp_path_factory.mktemp("nemo24"),
        [(list(ids.values()), env, release) for env in ({}, {SWITCH: "0"})],
        profiles = {f"nemo24_{k}": p for k, (_g, p) in cells.items()},
    )
    return [{k: run[i] for k, i in ids.items()} for run in runs]


def _without(argv, *flags):
    return [x for i, x in enumerate(argv) if x not in flags and (not i or argv[i - 1] not in flags)]


@linux_only
@pytest.mark.parametrize("name", CHANGES)
def test_the_context_grows_by_up_to_131072_tokens(plans, name):
    on, off = (p[name][2] for p in plans)
    assert H.flag(on, "--ubatch-size") == H.flag(off, "--ubatch-size") == "1024"
    more = int(H.flag(on, "-c")) - int(H.flag(off, "-c"))
    assert more == lc._NEMOCHONK_LONG_CTX_24GB_MORE == 131072
    # Only what follows from the context moves: the room in RAM for saved chats.
    sized = ("-c", "--cache-ram", "--ctx-checkpoints")
    assert _without(on, *sized) == _without(off, *sized)


@linux_only
@pytest.mark.parametrize("name", STAYS)
def test_other_launches_stay(plans, name):
    on, off = (p[name] for p in plans)
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]


def test_the_range(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc, "_lib_reads_env", lambda *_: True)
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda _: None)
    longer = lambda free, total = 24576, model = IQ2, draft = DRAFT: lc._nemochonk_24gb_longer_ctx(
        "nemochonk", "/b/llama-server", model, draft, free, total
    )
    assert not longer(17408) and longer(17409) and longer(24576) and not longer(24577)
    assert not longer(20000, 32607) and not longer(20000, 20470)
    assert not longer(20000, model = IQ2.replace("IQ2_XXS", "Q4_K_XL"))
    assert not longer(20000, draft = None)
    monkeypatch.setenv(SWITCH, "0")
    assert not longer(20000)
    monkeypatch.delenv(SWITCH)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert not longer(20000)
