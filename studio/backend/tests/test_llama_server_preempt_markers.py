# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--preempt-ram follows the bundled build's markers: the KV preemption change (common/) for every
multi-slot plan, plus libllama's row pool preemption for DeepSeek-V4 / V4.1."""

from __future__ import annotations

import difflib
import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import llama_server_preempt as preempt  # noqa: E402

import test_embedded_mtp_ctx_and_reasoning_slots as slots_mod  # noqa: E402
import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402, F401 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)

GIB = 1024**3
# Before any test wraps it (the Qwen4 helper patches placement._launch).
_ORIG_LAUNCH = placement._launch


@pytest.fixture(autouse = True)
def _auto(monkeypatch):
    monkeypatch.delenv(preempt.PREEMPT_ENV, raising = False)
    monkeypatch.delenv(preempt.DSV4_POOL_ENV, raising = False)
    monkeypatch.delenv("LLAMA_ARG_PREEMPT_RECOMPUTE", raising = False)
    # binary_scan keys every answer on the file's identity (path, inode, size, mtime): fresh files reprobe.


# ------------------------------------------------------------------ marker probe


def _build(
    root: Path,
    *,
    preempt_in: str | None,
    pool: bool,
    shared: bool = True,
    common_name: str = "libllama-common.so.0",
    core_name: str = "libllama.so.0",
):
    """A fake bundled build: llama-server naming its libs (DT_NEEDED stand-in) and the libs beside it.
    ``preempt_in``: "server", "common", "impl" or None; ``pool``: libllama (or the static server) has the row pool."""
    root.mkdir(parents = True, exist_ok = True)
    pre = b"\0.set_env LLAMA_ARG_PREEMPT_RAM\0"
    pool_bytes = b"\0LLAMA_DSV4_PREEMPT_POOL\0"
    server = b"\x7fELF fake llama-server\0"
    if shared:
        server += (
            b"libllama-server-impl.so\0" + common_name.encode() + b"\0" + core_name.encode() + b"\0"
        )
        (root / "libllama-server-impl.so").write_bytes(
            b"impl\0" + common_name.encode() + b"\0" + (pre if preempt_in == "impl" else b"")
        )
        (root / common_name).write_bytes(b"common\0" + (pre if preempt_in == "common" else b""))
        (root / core_name).write_bytes(b"libllama\0" + (pool_bytes if pool else b""))
    elif pool:
        server += pool_bytes
    if preempt_in == "server":
        server += pre
    path = root / "llama-server"
    path.write_bytes(server)
    return str(path)


@pytest.mark.parametrize(
    "preempt_in,pool,expected",
    [
        ("common", True, (True, True, False)),
        ("impl", True, (True, True, False)),
        ("server", True, (True, True, False)),
        ("common", False, (True, False, False)),
        (None, False, (False, False, False)),
        # The pool marker alone parks nothing: the server has no --preempt-ram.
        (None, True, (False, False, False)),
    ],
)
def test_markers_in_a_shared_library_build(tmp_path, preempt_in, pool, expected):
    assert (
        lc._server_preempt_markers(_build(tmp_path, preempt_in = preempt_in, pool = pool)) == expected
    )


@pytest.mark.parametrize(
    "common_name,core_name",
    [
        ("libllama-common.so.1", "libllama.so.1"),
        ("libllama-common.0.dylib", "libllama.0.dylib"),
        ("llama-common.dll", "llama.dll"),
    ],
)
def test_markers_across_library_names(tmp_path, common_name, core_name):
    binary = _build(
        tmp_path, preempt_in = "common", pool = True, common_name = common_name, core_name = core_name
    )
    assert lc._server_preempt_markers(binary) == (True, True, False)


@pytest.mark.parametrize("pool", [True, False])
def test_markers_in_a_static_build(tmp_path, pool):
    binary = _build(tmp_path, preempt_in = "server", pool = pool, shared = False)
    assert lc._server_preempt_markers(binary) == (True, pool, False)


def test_missing_or_unreadable_build_fails_closed(tmp_path):
    assert lc._server_preempt_markers(None) == (False, False, False)
    assert lc._server_preempt_markers(str(tmp_path / "nope")) == (False, False, False)


def test_a_rebuilt_library_is_reprobed(tmp_path):
    """The cache keys on (path, mtime, size): swapping the bundled build is seen without a restart."""
    binary = _build(tmp_path, preempt_in = "common", pool = False)
    assert lc._server_preempt_markers(binary) == (True, False, False)
    core = tmp_path / "libllama.so.0"
    core.write_bytes(b"libllama rebuilt\0LLAMA_DSV4_PREEMPT_POOL\0")
    st = core.stat()
    os.utime(core, ns = (st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert lc._server_preempt_markers(binary) == (True, True, False)


# ------------------------------------------------------------------ launch plans

# (preemption, DeepSeek-V4 row pool, resident-window pins, waits for a free recurrent row). "parking_no_resident" is r14.2: it
# parks, but without --kv-resident-seqs every slot keeps its own sliding window, so Studio stays dormant.
MARKER_CASES = {
    "neither": (False, False, False, False),
    "parking_no_resident": (True, False, False, False),
    "hybrid_unfixed": (True, True, True, False),
    "preempt_only": (True, False, True, True),
    "both": (True, True, True, True),
}


def _with_markers(monkeypatch, markers):
    has_preempt, has_pool, has_resident, waits = markers
    monkeypatch.setattr(lc, "_server_waits_for_a_free_row", lambda _binary: waits)
    monkeypatch.setattr(
        lc,
        "_server_preempt_markers",
        lambda _binary: (has_preempt, has_preempt and has_pool, has_preempt and has_resident),
    )
    monkeypatch.setattr(lc.LlamaCppBackend, "_parking_measured", lambda *_: True)


def _norm(cmd, tmp_path):
    out = [str(a).replace(str(tmp_path), "T") for a in cmd]
    for flag in ("--port", "--api-key-file"):
        if flag in out:
            out[out.index(flag) + 1] = flag.upper()
    return out


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def _without_preempt(cmd):
    out = list(cmd)
    for flag in ("--preempt-ram", "--kv-resident-seqs"):
        if flag in out:
            i = out.index(flag)
            out = out[:i] + out[i + 2 :]
    return out


def _dsv41_160k(
    tmp_path,
    monkeypatch,
    markers,
    *,
    kill = None,
    pool_kill = None,
):
    """DeepSeek-V4.1-Flash UD-IQ1_S on one RTX 5090 (32 GB), 241 GiB host, 160K context, 2 slots."""
    (tmp_path).mkdir(parents = True, exist_ok = True)
    if kill is not None:
        monkeypatch.setenv(preempt.PREEMPT_ENV, kill)
    if pool_kill is not None:
        monkeypatch.setenv(preempt.DSV4_POOL_ENV, pool_kill)
    _with_markers(monkeypatch, markers)
    backend, gguf, sidecar = placement._dsv41_spilled_backend(tmp_path, monkeypatch)
    # The DSV4 KV pool at 160K: priced, not left to the host bound.
    backend._estimate_kv_cache_bytes = lambda n, *a, n_parallel = 1, **k: int(n) * 48 * 1024
    result = _ORIG_LAUNCH(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = "auto",
        n_ctx = 163840,
        n_parallel = 2,
        n_parallel_from_default = True,
    )
    return backend, _norm(result["cmd"], tmp_path), result


def _qwen4_hybrid(
    tmp_path,
    monkeypatch,
    markers,
    *,
    kill = None,
    n_parallel = 2,
    from_default = False,
    n_ctx = 65536,
):
    """A spilled hybrid (Gated DeltaNet + attention) Qwen4 MoE on a 24 GB card, 128 GiB host."""
    tmp_path.mkdir(parents = True, exist_ok = True)
    if kill is not None:
        monkeypatch.setenv(preempt.PREEMPT_ENV, kill)
    _with_markers(monkeypatch, markers)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: 128 * 1024)
    )
    orig_launch = _ORIG_LAUNCH

    def launch(backend, gguf, **kw):
        read = backend._read_gguf_metadata

        def read_qwen4(path):
            read(path)
            backend._architecture = "qwen4exp"

        backend._read_gguf_metadata = read_qwen4
        return orig_launch(backend, gguf, **kw)

    monkeypatch.setattr(placement, "_launch", launch)
    backend, result = slots_mod._spilled(
        tmp_path, n_parallel = n_parallel, from_default = from_default, n_ctx = n_ctx
    )
    assert backend._architecture == "qwen4exp"
    return backend, _norm(result["cmd"], tmp_path), result


@pytest.fixture
def _floor_case(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    monkeypatch.setenv(lc._MOE_SPILL_SLOTS_ENV, "off")
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    placement._ubatch_sized_compute_buffer(monkeypatch, 1.5)


class TestDeepSeekV41:
    @pytest.mark.parametrize("case", list(MARKER_CASES))
    def test_only_both_markers_park(self, tmp_path, monkeypatch, case):
        (tmp_path / "base").mkdir()
        _, base, _ = _dsv41_160k(tmp_path / "base", monkeypatch, MARKER_CASES["neither"])
        backend, cmd, _ = _dsv41_160k(tmp_path / case, monkeypatch, MARKER_CASES[case])
        assert _flag(base, "--parallel") == "2" and "--kv-unified" in base, base
        if case == "both":
            assert int(_flag(cmd, "--preempt-ram")) > 0, cmd
            # Per-sequence row streams: libllama would refuse the resident cap.
            assert "--kv-resident-seqs" not in cmd
            assert _without_preempt(cmd) == base
            assert backend._preempt_dsv4_pool is True
        else:
            # Today's plan exactly.
            assert cmd == base
            assert backend._preempt_dsv4_pool is False
        assert "--preempt-recompute" not in cmd

    @pytest.mark.parametrize("kill,pool_kill", [("0", None), ("off", None), (None, "0")])
    def test_kill_switches_keep_todays_plan(self, tmp_path, monkeypatch, kill, pool_kill):
        _, base, _ = _dsv41_160k(tmp_path / "base", monkeypatch, MARKER_CASES["neither"])
        backend, cmd, _ = _dsv41_160k(
            tmp_path / "off", monkeypatch, MARKER_CASES["both"], kill = kill, pool_kill = pool_kill
        )
        assert cmd == base
        assert backend._preempt_dsv4_pool is False


class TestQwen4Hybrid:
    @pytest.mark.parametrize("case", list(MARKER_CASES))
    def test_preempt_marker_alone_parks(
        self, tmp_path, monkeypatch, _moe_cache_host, _floor_case, case
    ):
        _, base, _ = _qwen4_hybrid(tmp_path / "base", monkeypatch, MARKER_CASES["neither"])
        _, cmd, _ = _qwen4_hybrid(tmp_path / case, monkeypatch, MARKER_CASES[case])
        assert _flag(base, "--parallel") == "2" and "--preempt-ram" not in base
        if case in ("neither", "parking_no_resident", "hybrid_unfixed"):
            assert cmd == base
        else:
            # The pool marker is DeepSeek's alone: a Qwen4 plan is the same with or without it. No
            # sliding window to reprice and two slots keep their two recurrent rows: no resident cap.
            assert int(_flag(cmd, "--preempt-ram")) > 0, cmd
            assert "--kv-resident-seqs" not in cmd, cmd
            assert _without_preempt(cmd) == base

    @pytest.mark.parametrize("kill", ["0", "false"])
    def test_kill_switch_keeps_todays_plan(
        self, tmp_path, monkeypatch, _moe_cache_host, _floor_case, kill
    ):
        _, base, _ = _qwen4_hybrid(tmp_path / "base", monkeypatch, MARKER_CASES["neither"])
        _, cmd, _ = _qwen4_hybrid(tmp_path / "off", monkeypatch, MARKER_CASES["both"], kill = kill)
        assert cmd == base

    def test_default_slots_keep_todays_slot_floor(
        self, tmp_path, monkeypatch, _moe_cache_host, _floor_case
    ):
        """Parking never changes today's slot choice (single-user settings and context ride on it): the
        reasoning C/N floor still cuts the default 4 slots to 2, and the 2 slots park."""
        _, base, _ = _qwen4_hybrid(
            tmp_path / "base",
            monkeypatch,
            MARKER_CASES["neither"],
            n_parallel = 4,
            from_default = True,
            n_ctx = 0,
        )
        _, cmd, _ = _qwen4_hybrid(
            tmp_path / "on",
            monkeypatch,
            MARKER_CASES["preempt_only"],
            n_parallel = 4,
            from_default = True,
            n_ctx = 0,
        )
        assert _flag(base, "--parallel") == "2", base
        assert _flag(cmd, "--parallel") == "2", cmd
        assert int(_flag(cmd, "--preempt-ram")) > 0
        assert _without_preempt(cmd) == base


# ------------------------------------------------------------------ golden argv diff


def _diff(name, base, cmd):
    lines = list(
        difflib.unified_diff(
            base, cmd, f"{name} markers absent", f"{name} markers present", n = 1, lineterm = ""
        )
    )
    return "\n".join(lines) if lines else f"{name}: identical"


def test_golden_argv_diff(tmp_path, monkeypatch, _moe_cache_host, _floor_case, capsys):
    """Markers absent: the argv equals the markerless (main) plan. Markers present: the only change is
    --preempt-ram (single slot: none). The diff is printed (pytest -s) for review."""
    report = []

    # Single slot: nothing to park, byte-identical either way.
    _, single_base, _ = _qwen4_hybrid(
        tmp_path / "s0", monkeypatch, MARKER_CASES["neither"], n_parallel = 1
    )
    _, single_on, _ = _qwen4_hybrid(
        tmp_path / "s1", monkeypatch, MARKER_CASES["both"], n_parallel = 1
    )
    assert single_on == single_base and "--preempt-ram" not in single_on
    report.append(_diff("qwen4exp 1 slot", single_base, single_on))

    _, q_base, _ = _qwen4_hybrid(tmp_path / "q0", monkeypatch, MARKER_CASES["neither"])
    _, q_on, _ = _qwen4_hybrid(tmp_path / "q1", monkeypatch, MARKER_CASES["both"])
    assert _without_preempt(q_on) == q_base
    report.append(_diff("qwen4exp 2 slots", q_base, q_on))

    monkeypatch.delenv("UNSLOTH_MOE_CACHE", raising = False)
    _, d_base, _ = _dsv41_160k(tmp_path / "d0", monkeypatch, MARKER_CASES["neither"])
    _, d_on, _ = _dsv41_160k(tmp_path / "d1", monkeypatch, MARKER_CASES["both"])
    assert _without_preempt(d_on) == d_base
    report.append(_diff("deepseek41 2 slots 160K", d_base, d_on))

    text = "\n\n".join(report)
    with capsys.disabled():
        print("\n" + text)
    out = os.environ.get("UNSLOTH_PREEMPT_GOLDEN_OUT")
    if out:
        Path(out).write_text(
            text + "\n\n# deepseek41 2 slots 160K, markers present, argv:\n" + " ".join(d_on) + "\n"
        )
    for diff in report[1:]:
        changed = [
            l for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))
        ]
        assert changed and all(l.startswith("+") for l in changed), diff
        assert changed[0] == "+--preempt-ram", diff
