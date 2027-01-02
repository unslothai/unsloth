# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

ENV = "UNSLOTH_QWEN4_LONG_CONTEXT"


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (
        ENV,
        "UNSLOTH_KV_LEND",
        "LLAMA_KV_LEND",
        "LLAMA_KV_RESIDENT",
        "LLAMA_ARG_KV_RESIDENT",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv("LLAMA_SHARE_COMPUTE_BUFFERS", raising = False)
    _clear()
    yield
    _clear()


def _cmd(
    ctx,
    *more,
    np = 1,
):
    return [
        "llama-server", "--parallel", str(np), "--flash-attn", "on", "-c", str(ctx), "--fit", "on",
        "--load-mode", "none", "--moe-cache-mib", "auto", *more,
    ]  # fmt: skip


CARD12 = (12288, 12282)


def _plan(
    cmd,
    env = None,
    explicit = False,
    total = 12288,
    free = 11700,
    ram = 58 * 1024,
):
    # Windows has its own, narrower rule.
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sys, "platform", "linux")
        return lc._qwen4_long_context(
            cmd,
            env or {},
            explicit_ctx = explicit,
            total_mib = total,
            free_mib = free,
            available_mib = ram,
        )


MTP = ("--spec-type", "draft-mtp", "--spec-draft-n-max", "1")
Q8 = ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")


@pytest.mark.parametrize("total", CARD12)
@pytest.mark.parametrize("more", [MTP, (*MTP, *Q8), ("--spec-type", "none")])
def test_12gb_auto_gets_128k_from_20k_cells(total, more):
    assert _plan(_cmd(32768, *more), total = total) == (131072, 20480)
    assert _plan(_cmd(49152, *more), total = total) == (131072, 20480)
    assert _plan(_cmd(131072, *more), total = total) is None


def test_a_context_the_user_picked_stays_and_starts_small():
    for ctx in (61440, 114688, 131072):
        assert _plan(_cmd(ctx, *MTP), explicit = True) == (ctx, 20480)
    for ctx in (32768, 49152, 262144):
        assert _plan(_cmd(ctx, *MTP), explicit = True) is None


@pytest.mark.parametrize("ram, on", [(None, 0), (27 * 1024, 0), (48 * 1024 - 1, 0), (48 * 1024, 1)])
def test_auto_grows_only_with_ram_for_the_longer_saved_prompts(ram, on):
    assert bool(_plan(_cmd(32768, *MTP), ram = ram)) == bool(on)
    # A context the user picked is as long without lending, so its saved prompts are too.
    assert _plan(_cmd(131072, *MTP), explicit = True, ram = ram) == (131072, 20480)


@pytest.mark.parametrize("total", [None, 8188, 10240, 16311, 24564])
def test_unmeasured_cards_keep_their_plan(total):
    for explicit in (False, True):
        assert _plan(_cmd(65536, *MTP), explicit = explicit, total = total) is None


@pytest.mark.parametrize(
    "cmd, env",
    [
        (_cmd(65536, np = 2), {}),
        (_cmd(16384), {}),
        (_cmd(32768, "--kv-resident", "16384"), {}),
        (_cmd(32768), {"LLAMA_ARG_KV_RESIDENT": "8192"}),
        (_cmd(32768), {"LLAMA_ARG_CTX_SIZE": "32768"}),
        (_cmd(32768)[:-2], {}),  # no expert cache to lend to
        ([x if x != "auto" else "4096" for x in _cmd(32768)], {}),
        (_cmd(32768, "--no-kv-offload"), {}),
    ],
)
def test_other_launches_keep_their_plan(cmd, env):
    assert _plan(cmd, env) is None


def test_a_card_other_programs_fill_keeps_its_plan():
    for explicit in (False, True):
        assert _plan(_cmd(65536, *MTP), explicit = explicit, free = 10800)
        for free in (None, 4000, 10239):
            assert _plan(_cmd(65536, *MTP), explicit = explicit, free = free) is None


@pytest.mark.parametrize(
    "kv, more, free, ram, want",
    [
        (Q8, ("--spec-type", "none"), 10239, 48, 131072),
        (Q8, ("--spec-type", "none"), 8193, 48, 131072),
        (Q8, ("--spec-type", "none"), 8192, 48, None),
        (Q8, MTP, 8193, 48, 131072),
        ((), MTP, 10239, 48, 98304),
        ((), MTP, 8650, 48, 65536),
        ((), ("--spec-type", "none"), 9600, 48, 131072),
        ((), MTP, 11000, 47, 131072),
        ((), MTP, 11000, 31, None),
        ((), ("--spec-type", "draft-dflash"), 9600, 48, None),
        (Q8, MTP, 10239, None, None),
    ],
)
def test_a_fuller_card_or_less_ram_steps_down(monkeypatch, kv, more, free, ram, want):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)

    def plan(ctx = 32768, **kw):
        have = {"explicit_ctx": False, "total_mib": 11264, "host_peak_bytes": 24 * 1024**3}
        return lc._qwen4_long_context(
            _cmd(ctx, *more, *kv, "-m", Q4),
            {},
            free_mib = free,
            available_mib = ram and ram * 1024,
            **{**have, **kw},
        )

    assert plan() == (want and (want, 20480))
    assert plan(want or 32768) is None
    assert plan(host_peak_bytes = None) is None and plan(total_mib = 12282) is None
    if free < 10240:
        assert plan(ctx = 65536, explicit_ctx = True) is None
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert plan() is None


def test_the_step_down_matches_a_growth_that_failed(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_QWEN4_LEND_STEP_MIN_FREE_MIB", 0)
    monkeypatch.setattr(lc, "_QWEN4_LEND_STEPS", tuple(range(131072, 65536, -4096)))
    cmd = _cmd(32768, "--spec-type", "none", "-m", Q4)
    fits = lc._qwen4_lend_step_ctx(
        cmd,
        {},
        total_mib = 8192,
        free_mib = 7704,
        available_mib = 57 * 1024,
        host_peak_bytes = 24 * 1024**3,
    )
    assert fits in (90112, 94208)


def test_the_step_down_needs_room_for_a_long_saved_chat(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    cmd = _cmd(32768, *MTP, "-m", Q4)
    got = [
        lc._qwen4_lend_step_ctx(
            cmd,
            {},
            total_mib = 11264,
            free_mib = 11000,
            available_mib = 40 * 1024,
            host_peak_bytes = gib * 1024**3,
        )
        for gib in (32, 33, 34, 36)
    ]
    assert got == [131072, 98304, 65536, None]


def test_an_11gb_card_keeps_a_long_context_when_other_programs_use_it(tmp_path):
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 2080 Ti", "7.5"),
        "total_mib": 11264,
        "width": 16,
        "avail_mib": 57 * 1024,
    }
    q4, iq3 = (f"cuda-linux|qwen4_35b_a3b_{q}|v11|g3|r64|" for q in ("q4kxl", "iq3xxs"))
    profiles = {
        "roomy": {**card, "free_mib": 10240},
        "busy": {**card, "free_mib": 10239},
        "fuller": {**card, "free_mib": 8900},
        "full": {**card, "free_mib": 8192},
        "ram": {**card, "free_mib": 10500, "avail_mib": 36 * 1024},
        "less_ram": {**card, "free_mib": 10500, "avail_mib": 31 * 1024},
        "slots": {**card, "free_mib": 10239, "n_parallel": 2},
    }
    want = {
        q4: ("131072", "131072", "131072", "32768", "131072", "32768"),
        iq3: ("131072", "98304", "131072", "32768", "131072", "32768"),
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    cells = [quant + p for quant in (q4, iq3) for p in profiles]
    on, off = H.plan_variants(
        tmp_path, [(cells, {}, release), (cells, {ENV: "0"}, release)], profiles
    )
    for quant, contexts in want.items():
        for name, ctx in zip(profiles, contexts):
            row, _, argv = on[quant + name]
            assert _flag(argv, "-c") == ctx, quant + name
            assert ("LLAMA_KV_LEND" in row["env_added"]) == (ctx != "32768"), quant + name
        assert on[quant + "slots"][2] == off[quant + "slots"][2]
        for name in profiles:
            # 16-bit K/V (more than 10 GiB free here) kept 299 MiB without it.
            env = on[quant + name][0]["env_added"]
            floor = env.get("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB")
            step = name in ("fuller", "slots") or quant == q4
            assert floor == ("344" if step else None), quant + name
            if step and quant == iq3:
                assert env["LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX"] == "0.10", quant + name
    assert _flag(on[q4 + "busy"][2], "--fit-target") == "768"
    assert _flag(on[iq3 + "busy"][2], "--fit-target") == "1104"


@pytest.mark.parametrize("quant", ["q4kxl", "iq3xxs"])
def test_a_failed_launch_starts_again_without_lending(tmp_path, quant):
    profiles = {
        "lend_auto": {"pin_oi_lib": True},
        # Its own plan alone: a failed start of Auto's launch goes back to it, not to a retry.
        "lend_picked": {
            "pin_oi_lib": True,
            "ctx": 131072,
            "env": {"UNSLOTH_OWN_VALUES_AS_AUTO": "0"},
        },
        "lend_full_card": {"pin_oi_lib": True, "free_mib": 4000},
    }
    cell = f"cuda-linux|qwen4_35b_a3b_{quant}|v12|g4|r64|"
    fails, off = H.plan_variants(
        tmp_path,
        [
            ([cell + p for p in profiles], {}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
            ([cell + p for p in profiles], {ENV: "0"}),
        ],
        profiles,
    )
    assert "LLAMA_KV_LEND" not in fails[cell + "lend_full_card"][0]["env_added"]
    for name in ("lend_auto", "lend_picked"):
        row, _, argv = fails[cell + name]
        assert row["env_added"]["LLAMA_KV_LEND"] == "20480"
        assert argv[argv.index("-c") + 1] == "131072"
        assert "LLAMA_KV_LEND" not in row["retry_env_added"]
        want = off[cell + name][2]
        # Any retry drops Studio's own lookup-table and prompt batch flags.
        for pair in (["--lazy-mode", "off"], ["--batch-size", "3072"]):
            want = lc._without_subsequence(want, pair)
        assert H.normalize(row["retry_argv"], str(tmp_path / "models")) == want


@pytest.mark.parametrize("files", ["", "_v35"])
def test_iq3_on_a_12gb_card_with_more_free_keeps_its_settings_at_2048(tmp_path, files):
    card = {"total_mib": 12288, "width": 16, "avail_mib": 57 * 1024}
    profiles = {
        "empty_3060": {**card, "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"), "free_mib": 11962},
        "more_3060": {**card, "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"), "free_mib": 12250},
        "more_4070": {**card, "cuda_card": ("NVIDIA GeForce RTX 4070", "8.9"), "free_mib": 12250},
    }
    cells = [f"cuda-linux|qwen4_35b_a3b_iq3xxs{files}|v12|g4|r64|{name}" for name in profiles]
    rows = H.plan_variants(tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    empty, more, rtx40 = (rows[cell] for cell in cells)
    assert [H.flag(r[2], "--ubatch-size") for r in (empty, more, rtx40)] == ["1536", "2048", "2048"]
    assert {H.flag(r[2], "-c") for r in (empty, more, rtx40)} == {"131072"}
    # Reading ahead is measured at 1536 only.
    ahead = {
        "LLAMA_MOE_PROMPT_CHAIN",
        "LLAMA_MOE_EXPERTS_AT",
        "LLAMA_MOE_PROMPT_CHAIN_LAYER",
        "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
        "GGML_CUDA_GRAPH_RESERVE_MIB",
    }
    at_1536 = empty[0]["env_added"]
    assert ahead <= at_1536.keys()
    assert more[0]["env_added"] == {k: v for k, v in at_1536.items() if k not in ahead}
    for name in ("GGML_CUDA_CACHE_ASSIGN_QUICK", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_STEP"):
        assert name in more[0]["env_added"], name
        assert name not in rtx40[0]["env_added"], name


def test_iq3_keeps_more_vram_free_while_it_lends():
    def target(
        quant,
        env,
        have = "512",
    ):
        cmd = _cmd(
            131072,
            *MTP,
            "--fit-target",
            have,
            "-m",
            f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
        )
        out = lc._cache_fit_target_argv(cmd, env, "qwen4exp")
        return out and out[out.index("--fit-target") + 1]

    lend = {"LLAMA_KV_LEND": "20480"}
    assert target("UD-IQ3_XXS", lend) == "1104"
    assert target("UD-IQ3_XXS", {}) == target("UD-Q4_K_XL", lend) == "1024"
    assert target("UD-IQ3_XXS", lend, "2048") is None


def _build(tmp_path, body):
    (tmp_path / "libllama.so.1.2.0").write_bytes(b"\x7fELF\0" + body)
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    return str(binary)


Q4 = "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
FIXED = b"LLAMA_KV_LEND\0%s: KV lend: a MoE cache of %.2f MiB leaves only\0"


@pytest.mark.parametrize("system", ["linux", "win32"])
def test_iq3_keeps_its_expert_cache_while_the_kv_cache_grows(tmp_path, monkeypatch, system):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.delenv("UNSLOTH_QWEN4_LONG_CONTEXT_Q8", raising = False)

    def keep(
        ctx = 131072,
        spec = MTP,
        quant = "UD-IQ3_XXS",
        env = {},
        body = b"MoE cache kept (LLAMA_KV_LEND_KEEP)\0LLAMA_KV_LEND_DRAFT",
        more = ("--ubatch-size", "1536"),
    ):
        _clear()
        (tmp_path / "libllama.so.1.2.0").write_bytes(b"\x7fELF\0" + body)
        cmd = _cmd(ctx, *spec, *more, "-m", f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")
        return lc._qwen4_keep_env(cmd, env, tmp_path)

    kept = {
        "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
        "LLAMA_KV_LEND_KEEP": "2",
        "LLAMA_KV_LEND_SHRINK": "1",
        "LLAMA_KV_LEND_SHRINK_FIRST": "1",
        "LLAMA_KV_LEND_STEP": "8192",
    }
    assert keep() == kept
    assert not keep(body = b"MoE cache kept (LLAMA_KV_LEND_KEEP)")
    assert not keep(quant = "UD-Q4_K_XL") and not keep(ctx = 98304) and not keep(body = b"")
    assert not keep(spec = ("--spec-type", "none")) and not keep(more = ("--ubatch-size", "1024"))
    assert not keep(env = {"LLAMA_KV_LEND_KEEP": "0"})
    assert not keep(env = {"LLAMA_KV_LEND_STEP": "4096"})
    # Windows also keeps it with a chosen q8_0 cache (#28448).
    q8 = ("--ubatch-size", "1536", "--cache-type-k", "q8_0")
    assert keep(more = q8) == (kept if system == "win32" else {})
    monkeypatch.setenv("UNSLOTH_QWEN4_LONG_CONTEXT_Q8", "0")
    assert keep(more = q8) == {}


def test_q4_leaves_room_beside_its_prompt_groups(tmp_path, monkeypatch):
    pool, graphs = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB"
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    q8 = ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")

    def room(
        ctx = 131072,
        spec = MTP,
        quant = "UD-Q4_K_XL",
        ubatch = "1536",
        kv = q8,
        env = {},
        llama = pool,
        cuda = graphs,
    ):
        _clear()
        (tmp_path / "libllama.so.1.2.0").write_bytes(b"\x7fELF\0" + llama.encode() + b"\0")
        (tmp_path / "libggml-cuda.so.1.2.0").write_bytes(b"\x7fELF\0" + cuda.encode() + b"\0")
        model = f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
        cmd = _cmd(ctx, *spec, *kv, "--ubatch-size", ubatch, "-m", model)
        return lc._qwen4_prompt_room_env(cmd, env, tmp_path)

    assert room() == {pool: "384", graphs: "384"}
    assert room(ubatch = "2048") == room()  # no desktop on the card: 140 -> 376 MiB free
    for ctx in (65536, 98304):
        assert room(ctx = ctx) == room()
    assert not room(ctx = 65535) and not room(ctx = 131328)
    assert not room(quant = "UD-IQ3_XXS") and not room(ubatch = "1024")
    assert not room(kv = ()) and not room(spec = ("--spec-type", "none"))
    assert not room(llama = "") and not room(cuda = "")
    for name in (pool, graphs, "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"):
        assert not room(env = {name: "128"})
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert not room()
    monkeypatch.delenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR")
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert not room()


KEEP = b"MoE cache kept (LLAMA_KV_LEND_KEEP)\0LLAMA_KV_LEND_DRAFT\0LLAMA_MOE_LAYER_MAJOR_POOL_MIB\0"


def test_32gb_pcs_get_64k_only_with_the_measured_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    ub = ("--ubatch-size", "1536")

    def lean(
        ctx = 32768,
        more = (*MTP, *Q8, *ub),
        quant = "UD-Q4_K_XL",
        np = 1,
        free = 11520,
        ram = 27 * 1024,
        env = {},
        llama = KEEP,
        cuda = b"GGML_CUDA_GRAPH_RESERVE_MIB",
        explicit = False,
    ):
        _clear()
        (tmp_path / "libllama.so.1.2.0").write_bytes(b"\x7fELF\0" + llama)
        (tmp_path / "libggml-cuda.so.1.2.0").write_bytes(b"\x7fELF\0" + cuda + b"\0")
        return lc._qwen4_long_context(
            _cmd(ctx, *more, "-m", f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf", np = np),
            env,
            explicit_ctx = explicit,
            total_mib = 12288,
            free_mib = free,
            available_mib = ram,
            lib_dir = tmp_path,
        )

    assert lean() == lean(ram = 48 * 1024 - 1) == (65536, 8192)
    assert lean(ram = 48 * 1024) == (131072, 20480)
    assert lean(free = 10241) == (65536, 8192) and not lean(free = 10240)
    assert not lean(ram = 27 * 1024 - 1) and not lean(ram = None)
    assert not lean(ctx = 20480) and not lean(ctx = 49152) and not lean(np = 2)
    assert not lean(quant = "UD-IQ3_XXS") and not lean(more = (*MTP, *ub))
    assert not lean(more = (*Q8, *ub, "--spec-type", "none"))
    assert not lean(more = (*MTP, *Q8, "--ubatch-size", "1024"))
    for name in (b"MoE cache kept", b"LLAMA_KV_LEND_DRAFT", b"LLAMA_MOE_LAYER_MAJOR_POOL_MIB"):
        assert not lean(llama = KEEP.replace(name, b"-"))
    assert not lean(cuda = b"")
    assert not lean(env = {"LLAMA_KV_LEND_KEEP": "0"})
    assert not lean(env = {"GGML_CUDA_GRAPH_RESERVE_MIB": "128"})
    assert lean(ctx = 65536, explicit = True) == (65536, 20480)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert lean() == (65536, 8192) and not lean(free = 11519)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert not lean()


@pytest.mark.parametrize("profile", ["auto", "lend_picked"])
def test_32gb_pcs_plan_64k_and_go_back_when_it_does_not_start(tmp_path, profile):
    cell = f"cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|{profile}"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [
            ([cell], {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
            ([cell], {ENV: "0"}, release),
        ],
        {"lend_picked": {"ctx": 65536}},
    )
    row, _, argv = on[cell]
    env = row["env_added"]
    assert argv[argv.index("-c") + 1] == "65536"
    assert {k: v for k, v in env.items() if k.startswith(("LLAMA_KV_LEND", "LLAMA_SHARE"))} == {
        "LLAMA_KV_LEND": "8192",
        "LLAMA_KV_LEND_KEEP": "2",
        "LLAMA_KV_LEND_SHRINK": "1",
        "LLAMA_KV_LEND_SHRINK_FIRST": "1",
        "LLAMA_KV_LEND_STEP": "8192",
        "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    }
    assert env["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == env["GGML_CUDA_GRAPH_RESERVE_MIB"] == "384"
    if profile != "auto":
        assert row["retry_env_added"]["LLAMA_KV_LEND"] == "20480"
        retry = row["retry_argv"]
        assert retry[retry.index("-c") + 1] == "65536"
    else:
        assert "LLAMA_KV_LEND" not in row["retry_env_added"]
        was = off[cell][2]
        assert was[was.index("-c") + 1] == "32768"
        assert [x if i != argv.index("-c") + 1 else "32768" for i, x in enumerate(argv)] == was
        retry = row["retry_argv"]
        assert retry[retry.index("-c") + 1] == "32768"


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def test_a_32gb_pc_keeps_64k_when_nothing_else_is_on_the_card(tmp_path):
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|"
    card = {"cuda_card": ("NVIDIA GeForce RTX 4070", "8.9"), "total_mib": 12282}
    profiles = {
        "desktop": {**card, "free_mib": 11916},
        "empty": {**card, "free_mib": 12050},
        "picked": {**card, "free_mib": 12050, "ctx": 32768, "kv": "q8_0"},
        "named": {**card, "free_mib": 12050, "extra_args": ("--ubatch-size", "2048")},
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [([cell + p for p in profiles], {}, release), ([cell + "empty"], {ENV: "0"}, release)],
        profiles,
    )
    desktop, empty = (on[cell + p] for p in ("desktop", "empty"))
    assert _flag(empty[2], "-c") == "65536" and _flag(empty[2], "--ubatch-size") == "1536"
    assert empty[2] == desktop[2]
    assert empty[0]["env_added"] == desktop[0]["env_added"]
    # Without the longer context the larger micro-batch stays.
    for argv in (off[cell + "empty"][2], on[cell + "picked"][2]):
        assert _flag(argv, "-c") == "32768" and _flag(argv, "--ubatch-size") == "2048"
    assert _flag(on[cell + "named"][2], "--ubatch-size") == "2048"


W12 = {
    "cuda_card": ("NVIDIA GeForce RTX 5070", "12.0"),
    "total_mib": 12227,
    "free_mib": 11700,
    "width": 16,
}
W12_40 = {**W12, "cuda_card": ("NVIDIA GeForce RTX 4070", "8.9")}
W12_30 = {**W12, "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6")}


def test_windows_grows_only_the_launches_timed_on_a_12gb_card(tmp_path):
    iq3, q4 = (f"cuda-win|qwen4_35b_a3b_{q}|v12|g4|" for q in ("iq3xxs", "q4kxl"))
    grow = {
        "w50": W12,
        "whole": {**W12, "free_mib": 12227},
        "desktop": {**W12, "free_mib": 11520},
        "busy": {**W12, "free_mib": 11000},
        "least": {**W12, "free_mib": 10600},
        "w40": W12_40,
        "w40_busy": {**W12_40, "free_mib": 11000},
        "w30": W12_30,
        "w30_least": {**W12_30, "free_mib": 10600},
    }
    keep = {
        "full": {**W12, "free_mib": 10499},
        "w40_full": {**W12_40, "free_mib": 10499},
        "x4": {**W12, "width": 4},
        "picked": {**W12, "ctx": 65536},
        "slots": {**W12, "n_parallel": 2},
        "busy_slots": {**W12, "free_mib": 10800, "n_parallel": 2},
        "target": {**W12, "extra_args": ("--fit-target", "1536")},
    }
    by_hand = {
        "ctx": {"ctx": 32768},
        "ctx_arg": {"extra_args": ("-c", "32768")},
        "ubatch": {"n_ubatch": 2048},
        "ubatch_arg": {"extra_args": ("--ubatch-size", "1024")},
        "batch": {"n_batch": 4096},
        "bf16": {"kv": "bf16"},
        "few_cpus": {"cpus": 4, "phys": 2},
        "env_kv": {"env": {"LLAMA_ARG_CACHE_TYPE_K": "q8_0"}},
        "env_step": {"env": {"LLAMA_KV_LEND_STEP": "4096"}},
    }
    keep |= {
        f"{name}_{free}": {**W12, "free_mib": free, **asked}
        for name, asked in by_hand.items()
        for free in (10600, 11000)
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    grown = [f"{quant}r64|{p}" for quant in (iq3, q4) for p in grow]
    kept = [f"{quant}r64|{p}" for quant in (iq3, q4) for p in keep] + [q4 + "r32|w50"]
    on, off = H.plan_variants(
        tmp_path,
        [
            (grown + kept, {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
            (grown + kept, {ENV: "0"}, release),
        ],
        {**grow, **keep},
    )
    for cell in grown:
        row, _, argv = on[cell]
        was = off[cell][2]
        name = cell.rsplit("|", 1)[1]
        assert _flag(was, "-c") == "32768" and _flag(argv, "-c") == "131072", cell
        assert _flag(argv, "--batch-size") == "3072" and _flag(argv, "--ubatch-size") == "1536"
        drafts = _flag(argv, "--spec-draft-n-max"), _flag(argv, "--spec-draft-n-ubatch")
        assert _flag(argv, "--spec-type") == "draft-mtp", cell
        if cell.startswith(iq3):
            assert _flag(argv, "--cache-type-k") is None and drafts == ("2", None), cell
            assert _flag(argv, "--fit-target") == "1104", cell
        else:
            few = grow[name]["free_mib"] < 11430
            assert _flag(was, "--spec-type") == ("none" if few else "draft-mtp"), cell
            assert _flag(argv, "--cache-type-k") == "q8_0", cell
            assert drafts == (("2", "256") if few else ("1", None)), cell
            assert _flag(argv, "--fit-target") == ("1280" if few else "1024"), cell
        assert "--batch-size" not in was and "--fit-target" not in was
        new = dict(row["env_added"].items() - off[cell][0]["env_added"].items())
        want = {
            "LLAMA_KV_LEND": "20480",
            "LLAMA_KV_LEND_KEEP": "2",
            "LLAMA_KV_LEND_SHRINK": "1",
            "LLAMA_KV_LEND_SHRINK_FIRST": "1",
            "LLAMA_KV_LEND_STEP": "8192",
            "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
        }
        if cell.startswith(q4) or not name.startswith(("w40", "w30")):
            want |= {
                "LLAMA_MOE_EXPERTS_AT": "1",
                "LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "384",
                "LLAMA_MOE_PROMPT_CHAIN": "1",
                "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1",
            }
        assert new == want, cell
        retry = row["retry_argv"]
        assert _flag(retry, "-c") == "32768", cell
        assert "LLAMA_KV_LEND" not in row["retry_env_added"]
    for cell in kept:
        assert on[cell][0]["env_added"] == off[cell][0]["env_added"], cell
        assert on[cell][2] == off[cell][2], cell


def test_a_chosen_8_bit_cache_keeps_autos_context_on_windows(tmp_path):
    cell = "cuda-win|qwen4_35b_a3b_iq3xxs_v35|v12|g4|r64|"
    q8 = {"page": {"kv": "q8_0"}, "typed": {"extra_args": ("-ctk", "q8_0", "-ctv", "q8_0")}}
    profiles = {
        f"{card}_{how}": {**have, **asked, "server_runs": 1}
        for card, have in (("w30", {**W12_30, "free_mib": 10600}), ("w50", W12))
        for how, asked in q8.items()
    }
    profiles["least"] = {**W12_30, "free_mib": 10499, "kv": "q8_0"}
    cells = [cell + name for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_QWEN4_LONG_CONTEXT_Q8": "0"}, release)],
        profiles,
    )
    for name in profiles:
        (row, _, argv), was = on[cell + name], off[cell + name][2]
        assert _flag(was, "-c") == "32768", name
        if name == "least":
            assert argv == was
            continue
        assert _flag(argv, "-c") == "131072" and _flag(argv, "--fit-target") == "1104", name
        assert _flag(argv, "-ctk" if "-ctk" in argv else "--cache-type-k") == "q8_0", name
        assert _flag(argv, "--spec-type") == "draft-mtp", name
        assert row["env_added"]["LLAMA_KV_LEND"] == "20480", name
        assert row["env_added"]["LLAMA_KV_LEND_KEEP"] == "2", name
        assert row["started"]["reused"], name


def test_a_32gb_windows_pc_gets_the_prompt_switches_without_the_longer_context(tmp_path):
    iq3, q4 = (f"cuda-win|qwen4_35b_a3b_{q}|v12|g4|r32|" for q in ("iq3xxs", "q4kxl"))
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 5070", "12.0"),
        "total_mib": 12227,
        "free_mib": 11700,
        "width": 16,
    }
    profiles = {
        "w50": card,
        "own": {**card, "n_ubatch": 1536, "ctx": 32768, "n_parallel": 1},
        "desktop": {**card, "free_mib": 11520},
        "w40": {**card, "cuda_card": ("NVIDIA GeForce RTX 4070", "8.9")},
        "x4": {**card, "width": 4},
        "slots": {**card, "n_parallel": 2},
        "target": {**card, "extra_args": ("--fit-target", "1536")},
        "batch": {**card, "n_batch": 1536},
        "own_batch": {**card, "n_batch": 3072},
        "saved_batch": {**card, "n_batch": 2048},
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [
            ([f"{q}{p}" for q in (iq3, q4) for p in profiles], {}, dict(release)),
            (
                [f"{q}{p}" for q in (iq3, q4) for p in profiles],
                {"UNSLOTH_MOE_PROMPT_CHAIN": "off"},
                release,
            ),
        ],
        profiles,
    )
    for cell in on:
        argv, was = on[cell][2], off[cell][2]
        new = dict(on[cell][0]["env_added"].items() - off[cell][0]["env_added"].items())
        if cell in (q4 + "own", q4 + "target"):
            # The model file stays mapped here, and an RTX 50 reads long prompts faster from it too.
            chain = {"LLAMA_MOE_PROMPT_CHAIN": "1", "LLAMA_MOE_PROMPT_CHAIN_MAPPED": "1"}
            assert (argv, new) == (was, chain), cell
            continue
        if cell not in (iq3 + "w50", iq3 + "own", iq3 + "own_batch"):
            assert (argv, new) == (was, {}), cell
            if cell == iq3 + "saved_batch":
                assert _flag(argv, "--ubatch-size") == "1536", cell
            continue
        assert _flag(argv, "-c") == _flag(was, "-c") == "32768"
        assert _flag(argv, "--batch-size") == "3072" and _flag(argv, "--fit-target") == "1152"
        assert "own_batch" in cell or "--batch-size" not in was
        assert "--fit-target" not in was
        assert new == {
            "LLAMA_MOE_EXPERTS_AT": "1",
            "LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "384",
            "LLAMA_MOE_PROMPT_CHAIN": "1",
        }


def test_a_32gb_windows_pc_gets_no_larger_reserve_without_the_prompt_switches(tmp_path):
    cell = "cuda-win|qwen4_35b_a3b_iq3xxs|v12|g4|r32|w50"
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 5070", "12.0"),
        "total_mib": 12227,
        "free_mib": 11700,
        "width": 16,
    }
    offs = [
        {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "1"},
        {"UNSLOTH_MOE_PROMPT_CHAIN": "off"},
        {"UNSLOTH_MOE_EXPERTS_AT": "off"},
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(tmp_path, [([cell], env, release) for env in ({}, *offs)], {"w50": card})
    assert _flag(runs[0][cell][2], "--fit-target") == "1152"
    for env, run in zip(offs, runs[1:]):
        assert "LLAMA_MOE_EXPERTS_AT" not in run[cell][0]["env_added"], env
        assert "--fit-target" not in run[cell][2] and "--batch-size" not in run[cell][2], env


def test_a_shorter_context_set_by_hand_keeps_autos_prompt_settings(tmp_path):
    cards = {
        "50": ("NVIDIA GeForce RTX 5070", "12.0"),
        "40": ("NVIDIA GeForce RTX 4070", "8.9"),
        "30": ("NVIDIA GeForce RTX 3060", "8.6"),
    }
    at = {"total_mib": 12282, "free_mib": 11700, "cpus": 16, "phys": 8}
    profiles = {
        f"{name}_{ctx}": {**at, "cuda_card": card, "ctx": ctx}
        for name, card in cards.items()
        for ctx in (0, 49152, 65536, 98304)
    }
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [([cell + p for p in profiles], {}, release)], profiles)[0]
    env = {p: plans[cell + p][0]["env_added"] for p in profiles}
    for name in cards:
        auto = env[f"{name}_0"]
        assert auto["LLAMA_MOE_PROMPT_CHAIN"] == "1"
        assert auto["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == "384"
        # An RTX 40 reads in groups of 6,144 tokens only with the context that Studio picks.
        groups = dict(lc._QWEN4_12GB_GROUP_SETS, LLAMA_MOE_PROMPT_JOIN = "2") if name == "40" else {}
        assert groups.items() <= auto.items()
        by_hand = {k: v for k, v in auto.items() if k not in groups}
        assert env[f"{name}_65536"] == env[f"{name}_98304"] == by_hand
        assert "LLAMA_MOE_PROMPT_CHAIN" not in env[f"{name}_49152"]
    for ctx in ("65536", "98304"):
        short, auto = (plans[f"{cell}50_{c}"][0]["argv"] for c in (ctx, 0))
        assert H.normalize([x.replace(ctx, "131072") for x in short], None) == H.normalize(
            auto, None
        )


def test_32gb_pcs_keep_the_launch_of_a_shorter_context_the_user_set(tmp_path):
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|q8_32k"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    before = {ENV: "0", "UNSLOTH_OWN_VALUES_AS_AUTO": "0"}
    on, off = H.plan_variants(
        tmp_path,
        [([cell], {}, release), ([cell], before, release)],
        {"q8_32k": {"ctx": 32768, "kv": "q8_0"}},
    )
    assert "LLAMA_KV_LEND" not in on[cell][0]["env_added"]
    assert on[cell][2] == off[cell][2]


def test_only_builds_with_the_growth_fix_lend(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for name, body, want in (
        ("fixed", FIXED, True),
        ("old", b"LLAMA_KV_LEND\0", False),
        ("none", b"", False),
    ):
        (tmp_path / name).mkdir()
        _clear()
        assert lc._qwen4_lends(_build(tmp_path / name, body), 12288, Q4) is want
    binary = str(tmp_path / "fixed" / "llama-server")
    _clear()
    for switch in (ENV, "UNSLOTH_KV_LEND"):
        monkeypatch.setenv(switch, "0")
        assert not lc._qwen4_lends(binary, 12288, Q4)
        monkeypatch.delenv(switch)
    for name in ("LLAMA_KV_LEND", "LLAMA_KV_RESIDENT", "LLAMA_ARG_KV_RESIDENT"):
        monkeypatch.setenv(name, "0")
        assert not lc._qwen4_lends(binary, 12288, Q4)
        monkeypatch.delenv(name)
    assert lc._qwen4_lends(binary, 12288, Q4) and not lc._qwen4_lends(None, 12288, Q4)
    # llama.cpp does not lend with shared compute buffers.
    monkeypatch.setenv("LLAMA_SHARE_COMPUTE_BUFFERS", "1")
    assert not lc._qwen4_lends(binary, 12288, Q4)
    monkeypatch.delenv("LLAMA_SHARE_COMPUTE_BUFFERS")
    assert lc._qwen4_lends(binary, 12288, Q4.replace("Q4_K_XL", "IQ3_XXS"))
    assert not lc._qwen4_lends(binary, 12288, Q4.replace("Q4_K_XL", "Q5_K_XL"))
    assert not lc._qwen4_lends(binary, 12288, None)
    assert not any(
        lc._qwen4_lends(binary, total, Q4) for total in (None, 8188, 10240, 16311, 24564)
    )
    monkeypatch.setattr(sys, "platform", "win32")
    assert not lc._qwen4_lends(binary, 12288, Q4)


def test_a_saved_thread_count_of_the_older_auto_keeps_the_long_context(tmp_path):
    base = "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|"
    profiles = {
        name: {
            "cpus": 20,
            "phys": 8,
            "halves": 4,
            "width": 8,
            "avail_mib": 58368,
            "extra_args": args,
        }
        for name, args in (
            ("prompt", ["-tb", "4"]),
            ("draft", ["-td", "4"]),
            ("mixed", ["-t", "4", "--fit-target", "2048"]),
        )
    }
    cells = [base + name for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_QWEN4_LEND_THREADS": "0"}, release)],
        profiles,
    )
    for name in ("prompt", "draft"):
        cmd = on[base + name][2]
        assert _flag(cmd, profiles[name]["extra_args"][0]) == "4"
        assert _flag(cmd, "-c") == "131072"
        assert _flag(cmd, "--batch-size") == "3072"
        assert _flag(off[base + name][2], "-c") == "32768"
    assert on[base + "mixed"][2] == off[base + "mixed"][2]
