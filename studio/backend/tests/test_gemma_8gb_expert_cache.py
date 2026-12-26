# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

SWITCH = "UNSLOTH_GEMMA_8GB_CACHE"
LEND = "LLAMA_KV_LEND"
SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"
CELL = "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g{}|r{}|"
CTX = 91648


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (SWITCH, LEND, SHARE, f"{LEND}_KEEP", "UNSLOTH_KV_LEND"):
        monkeypatch.delenv(name, raising = False)
    _clear()
    yield
    _clear()


def _server(tmp_path, name, body):
    d = tmp_path / name
    d.mkdir()
    (d / "libllama.so.1.2.0").write_bytes(b"\x7fELF\0" + body)
    (d / "llama-server").write_bytes(b"")
    return str(d / "llama-server")


FIXED = b"LLAMA_KV_LEND\0%s: KV lend: a MoE cache of %.2f MiB leaves only\0"
KEPT = FIXED + b"%s: KV lend: MoE cache kept (LLAMA_KV_LEND_KEEP): %zu of %zu experts stay\0"


def _lends(
    binary,
    free = (7841,),
    ctx = CTX,
    link = 31.5,
    arch = "gemma4",
):
    return lc._gemma_small_card_lends(arch, binary, free, ctx, link)


def test_which_launches_lend(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    binary = _server(tmp_path, "kept", KEPT)
    assert _lends(binary) and _lends(binary, link = lambda: 15.75) and _lends(binary, (6657,))
    for free in (None, (), (6656,), (8193,), (9900,), (7841, 7841)):
        assert not _lends(binary, free), free
    assert not _lends(binary, ctx = 40959) and not _lends(None)
    for link in (None, 7.9, lambda: None):
        assert not _lends(binary, link = link)
    for arch in ("qwen4exp", "nemochonk", None):
        assert not _lends(binary, arch = arch)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not _lends(binary)


def test_only_builds_that_keep_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert not _lends(_server(tmp_path, "old", b"LLAMA_KV_LEND\0"))
    assert not _lends(_server(tmp_path, "none", b""))
    assert not _lends(_server(tmp_path, "fixed", FIXED))


@pytest.mark.parametrize(
    "name, value",
    [
        (SWITCH, "0"),
        (SWITCH, "off"),
        ("UNSLOTH_KV_LEND", "off"),
        (LEND, "0"),
        (LEND, "8192"),
        (f"{LEND}_KEEP", "0"),
        (SHARE, "1"),
    ],
)
def test_a_users_setting_wins(tmp_path, monkeypatch, name, value):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(name, value)
    assert not _lends(_server(tmp_path, "kept", KEPT))


def _cmd(
    target = "512",
    cache = ("--moe-cache-mib", "auto"),
    fit = "on",
):
    return ["llama-server", "-m", "m.gguf", "--fit", fit, "--fit-target", target, *cache]


ON = {LEND: "20480"}


def test_the_lending_plan_keeps_more_vram_free():
    want = str(lc._GEMMA_SMALL_CARD_FIT_TARGET_MIB)
    assert lc._gemma_lend_fit_target_argv(_cmd(), ON, "gemma4", (7841,)) == _cmd(want)


@pytest.mark.parametrize(
    "cmd, env, arch, free",
    [
        (_cmd(), {}, "gemma4", (7841,)),
        (_cmd(), {LEND: "0"}, "gemma4", (7841,)),
        (_cmd(), {LEND: "x"}, "gemma4", (7841,)),
        (_cmd(), ON, "qwen4exp", (7841,)),
        (_cmd(), ON, "gemma4", (12015,)),
        (_cmd(), ON, "gemma4", None),
        (_cmd(), ON, "gemma4", (7841, 7841)),
        (_cmd("1024"), ON, "gemma4", (7841,)),
        (_cmd(cache = ()), ON, "gemma4", (7841,)),
        (_cmd(fit = "off"), ON, "gemma4", (7841,)),
    ],
)
def test_other_launches_keep_their_target(cmd, env, arch, free):
    assert lc._gemma_lend_fit_target_argv(cmd, env, arch, free) is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_planned_launches(tmp_path):
    lib = {"pin_oi_lib": True}
    profiles = {
        "lend_auto": lib,
        "lend_no_keep": {**lib, "pin_oi_no_keep": True},
        "lend_marks": {**lib, "pin_oi_no_markers": True},
        "lend_user_cache": {**lib, "extra_args": ["--moe-cache-mib", "0"]},
        "lend_picked": {**lib, "ctx": 32768},
        "lend_x4": {**lib, "width": 4},
        "lend_desktop": {**lib, "free_mib": 7000},
    }
    r32, r64, r16 = (CELL.format(4, r) for r in (32, 64, 16))
    new = [r + "lend_auto" for r in (r32, r64, r16)] + [
        r64 + p for p in profiles if p != "lend_auto"
    ]
    # 32 GB of RAM can only mmap these experts, whose uploads are too slow to change the plan.
    lends = (r64 + "lend_auto",)
    on, off = H.plan_variants(tmp_path, [(new, {}), (new, {SWITCH: "0"})], profiles)
    for cell in lends:
        (row, summ, argv), (row0, _, argv0) = on[cell], off[cell]
        assert H.flag(argv, "--moe-cache-mib") == "auto", summ
        env = {k: v for k, v in row["env_added"].items() if k.startswith(LEND) or k == SHARE}
        assert env == {LEND: "8192", **dict(lc._KV_LEND_KEEP_SETS)}
        # -ub 1120 (images) keeps layer-major prompts with a batch it divides.
        assert (H.flag(argv, "--ubatch-size"), H.flag(argv, "--batch-size")) == ("1120", "2240")
        assert not H.flag(argv0, "--batch-size")
        assert H.flag(argv, "--fit-target") == str(lc._GEMMA_SMALL_CARD_FIT_TARGET_MIB), summ
        assert H.flag(argv, "--moe-cache-mib") != H.flag(argv0, "--moe-cache-mib")
        assert LEND not in row0["env_added"]
        for name in ("-c", "--spec-type", "--ubatch-size", "--parallel"):
            assert H.flag(argv, name) == H.flag(argv0, name), name
        assert int(H.flag(argv, "--cache-ram") or 8192) >= 1024, summ
    for cell in new:
        if cell in lends:
            continue
        assert LEND not in on[cell][0]["env_added"], cell
        assert on[cell][2] == off[cell][2], cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_picked_q8_keeps_gemma_lending(tmp_path):
    """Q8_0 chosen by hand is Auto's own type here, so UNSLOTH_OWN_VALUES_AS_AUTO keeps Auto's launch."""
    prefix = CELL.format(4, 64)
    auto = {"pin_oi_lib": True}
    profiles = {}
    for name, own in {"": {}, "_8000": {"free_mib": 8000}, "_slow_link": {"width": 4}}.items():
        profiles["automatic" + name] = {**auto, **own}
        profiles["picked" + name] = {**auto, **own, "kv": "q8_0"}
    cells = [prefix + name for name in profiles]
    before, after = H.plan_variants(
        tmp_path, [(cells, {lc._AS_AUTO_ENV: "0"}), (cells, {})], profiles
    )

    def ctx(plan):
        return int(H.flag(plan[2], "-c"))

    assert ctx(before[prefix + "picked"]) < 2 * lc._KV_LEND_CELLS
    for name in ("", "_8000"):
        assert ctx(before[prefix + "picked" + name]) < ctx(after[prefix + "picked" + name])
        assert after[prefix + "picked" + name][0]["env_added"][LEND] == "8192"
    for name in ("", "_8000", "_slow_link"):
        picked, automatic = after[prefix + "picked" + name], after[prefix + "automatic" + name]
        assert picked[2] == automatic[2] and picked[1] == automatic[1], name
