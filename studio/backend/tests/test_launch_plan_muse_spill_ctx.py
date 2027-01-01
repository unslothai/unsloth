# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

NAME = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
SWITCH = "UNSLOTH_MUSE_SPILL_CTX"


def _ctx(
    monkeypatch,
    platform = "win32",
    name = NAME,
    cards = ((0, 11182),),
    **kw,
):
    monkeypatch.setattr(lc.sys, "platform", platform)
    args = dict(total_mib = 12227, backend = lambda: "cuda", cache_type_kv = None, extra_args = ())
    return lc._muse_spill_ctx(f"/m/{name}", cards, **{**args, **kw})


def test_only_the_timed_file_and_cards(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    for free in (9217, 10240, 11182, 12226):
        assert _ctx(monkeypatch, cards = ((0, free),)) == 65536
    assert _ctx(monkeypatch, cards = ((0, 9216),)) == 0
    assert _ctx(monkeypatch, total_mib = 16303) == 0  # a 16 GB card with other programs on it
    assert _ctx(monkeypatch, platform = "linux") == 0
    assert _ctx(monkeypatch, name = "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf") == 0
    assert _ctx(monkeypatch, cards = ((0, 11182), (1, 11182))) == 0
    assert _ctx(monkeypatch, backend = lambda: "rocm") == 0
    assert _ctx(monkeypatch, cache_type_kv = "f16") == 65536
    assert _ctx(monkeypatch, cache_type_kv = "q8_0") == 0
    assert _ctx(monkeypatch, extra_args = ("--fit-target", "2048")) == 0
    monkeypatch.setenv(SWITCH, "off")
    assert _ctx(monkeypatch) == 0


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_twice_the_context_gives_up_less_than_a_layer(tmp_path):
    cell = "cuda-{}|muse_glimmer_q4kxl|v{}|g4|r64|auto".format
    win, moved = [cell("win", gb) for gb in (10, 12)], ("-c", "--fit-target", "--port")
    still = [cell("linux", 12), cell("win", 8), cell("win", 16)]
    on, off = H.plan_variants(tmp_path, [(win + still, {}), (win + still, {SWITCH: "off"})])

    def rest(argv):
        return [a for i, a in enumerate(argv) if a not in moved and argv[i - 1] not in moved]

    for cid in win:
        new, old = on[cid][2], off[cid][2]
        assert (H.flag(old, "-c"), H.flag(old, "--fit-target")) == ("32768", None)
        # 1,024 MiB less the 250 that the longer context may take
        assert (H.flag(new, "-c"), H.flag(new, "--fit-target")) == ("65536", "774")
        assert H.flag(new, "--parallel") == "1"
        assert len(rest(new)) == len(rest(old))
    for cid in still:
        assert on[cid][1] == off[cid][1]
