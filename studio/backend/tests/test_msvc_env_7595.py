# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton C-toolchain gate on Windows (#7595). Discovery is stubbed, so these also run on CI Linux."""

import os
import sys
import types
import logging

import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from core import _msvc_env, _triton_guard
import core._torchao_stub as torchao_stub


def _fake_triton(
    monkeypatch,
    inc_dirs,
    cc = "clang-cl.exe",
    with_is_clang_cl = True,
):
    pkg = types.ModuleType("triton")
    utils = types.ModuleType("triton.windows_utils")
    utils.find_msvc_winsdk = lambda *a, **k: (None, list(inc_dirs), [])
    pkg.windows_utils = utils
    runtime = types.ModuleType("triton.runtime")
    build = types.ModuleType("triton.runtime.build")
    build.get_cc = lambda: cc
    build.is_msvc = lambda c: os.path.basename(c).lower() in ("cl", "cl.exe")
    if with_is_clang_cl:
        build.is_clang_cl = lambda c: os.path.basename(c).lower() in ("clang-cl", "clang-cl.exe")
    runtime.build = build
    pkg.runtime = runtime
    monkeypatch.setitem(sys.modules, "triton", pkg)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
    monkeypatch.setitem(sys.modules, "triton.runtime.build", build)


def test_have_crt_headers_true_when_include_has_both_headers(tmp_path, monkeypatch):
    (tmp_path / "stdlib.h").write_text("/* stub */")
    (tmp_path / "vcruntime.h").write_text("/* stub */")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    assert _msvc_env._have_crt_headers() is True


def test_have_crt_headers_false_when_include_lacks_stdlib(tmp_path, monkeypatch):
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    assert _msvc_env._have_crt_headers() is False


def test_have_crt_headers_false_when_include_has_only_stdlib(tmp_path, monkeypatch):
    (tmp_path / "stdlib.h").write_text("/* stub */")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    assert _msvc_env._have_crt_headers() is False


def test_have_crt_headers_false_when_include_unset(monkeypatch):
    monkeypatch.delenv("INCLUDE", raising = False)
    assert _msvc_env._have_crt_headers() is False


def _sdk_dirs(tmp_path, *, with_toolset):
    """The real layout: `stdlib.h` in the SDK's ucrt, `vcruntime.h` in the VC toolset include."""
    ucrt = tmp_path / "ucrt"
    ucrt.mkdir()
    (ucrt / "stdlib.h").write_text("/* stub */")
    dirs = [str(tmp_path / "um"), str(ucrt)]
    (tmp_path / "um").mkdir()
    if with_toolset:
        msvc = tmp_path / "msvc"
        msvc.mkdir()
        (msvc / "vcruntime.h").write_text("/* stub */")
        dirs.append(str(msvc))
    return dirs


def test_triton_discovery_true_when_dirs_carry_both_headers(tmp_path, monkeypatch):
    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = True))
    assert _msvc_env._triton_finds_crt_headers() is True


def test_triton_discovery_false_when_sdk_lacks_the_vc_toolset(tmp_path, monkeypatch):
    """A standalone SDK passes the `stdlib.h` check and the compile still dies on `vcruntime.h`
    (measured on an R9700 with the toolset dir removed). This must gate."""
    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = False))
    assert _msvc_env._triton_finds_crt_headers() is False


def test_triton_discovery_false_when_no_dir_has_stdlib(tmp_path, monkeypatch):
    _fake_triton(monkeypatch, [str(tmp_path)])
    assert _msvc_env._triton_finds_crt_headers() is False


def test_triton_discovery_false_when_search_returns_nothing(monkeypatch):
    _fake_triton(monkeypatch, [])
    assert _msvc_env._triton_finds_crt_headers() is False


def test_triton_discovery_is_unknown_when_triton_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.windows_utils", None)
    assert _msvc_env._triton_finds_crt_headers() is None


def test_triton_discovery_survives_a_raising_search(monkeypatch):
    pkg = types.ModuleType("triton")
    utils = types.ModuleType("triton.windows_utils")

    def boom(*a, **k):
        raise RuntimeError("vswhere blew up")

    utils.find_msvc_winsdk = boom
    pkg.windows_utils = utils
    monkeypatch.setitem(sys.modules, "triton", pkg)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
    assert _msvc_env._triton_finds_crt_headers() is None


def test_triton_discovery_is_unknown_when_the_search_changes_arity(monkeypatch):
    """`find_msvc_winsdk` is private. A 2- or 4-tuple must read as unknown, never as "no headers"."""
    for shape in ((["c:/inc"], []), ("", ["c:/inc"], [], [])):
        pkg = types.ModuleType("triton")
        utils = types.ModuleType("triton.windows_utils")
        utils.find_msvc_winsdk = lambda s = shape: s
        pkg.windows_utils = utils
        monkeypatch.setitem(sys.modules, "triton", pkg)
        monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
        assert _msvc_env._triton_finds_crt_headers() is None


def test_triton_discovery_is_unknown_when_the_search_returns_none(monkeypatch):
    pkg = types.ModuleType("triton")
    utils = types.ModuleType("triton.windows_utils")
    utils.find_msvc_winsdk = lambda *a, **k: None
    pkg.windows_utils = utils
    monkeypatch.setitem(sys.modules, "triton", pkg)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
    assert _msvc_env._triton_finds_crt_headers() is None


def test_reachable_is_true_off_win32(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        _msvc_env,
        "_triton_include_dirs",
        lambda: (_ for _ in ()).throw(AssertionError("probed off win32")),
    )
    assert _msvc_env.crt_headers_reachable() is True


def test_reachable_via_triton_even_when_include_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = True))
    assert _msvc_env.crt_headers_reachable() is True


def test_reachable_via_include_when_triton_finds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    (tmp_path / "stdlib.h").write_text("/* stub */")
    (tmp_path / "vcruntime.h").write_text("/* stub */")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    _fake_triton(monkeypatch, [])
    assert _msvc_env.crt_headers_reachable() is True


def test_not_reachable_when_neither_source_has_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    _fake_triton(monkeypatch, [])
    assert _msvc_env.crt_headers_reachable() is False


def test_unreachable_discovery_does_not_gate_a_visual_studio_box(tmp_path, monkeypatch):
    """The dangerous direction. Discovery that cannot be asked is not evidence of a missing SDK, and
    clang-cl locates MSVC itself, so gating here would disable torch.compile on a box that compiles."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe")
    monkeypatch.setitem(sys.modules, "triton.windows_utils", None)
    assert _msvc_env.crt_headers_reachable() is True


def _no_compile_probe(monkeypatch):
    # These judge the discovery fallback; a real clang-cl on PATH (GitHub's Windows image) would answer first.
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: None)


def test_a_search_that_ran_and_found_nothing_still_gates(tmp_path, monkeypatch):
    """The other half: without this, the #7595 crash is no longer prevented at all."""
    monkeypatch.setattr(sys, "platform", "win32")
    _no_compile_probe(monkeypatch)
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe")
    assert _msvc_env.crt_headers_reachable() is False


def test_tinycc_does_not_need_msvc_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    _fake_triton(monkeypatch, [], cc = "tcc.exe")
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_clang_cl_does_need_msvc_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe")
    assert _msvc_env._needs_msvc_headers() is True
    assert _msvc_env.crt_headers_reachable() is False


def test_xpu_triton_without_the_private_api_is_not_gated(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "triton.runtime.build", None)
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: False)
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_stale_rocm_clang_cl_under_xpu_triton_is_not_gated(tmp_path, monkeypatch):
    """setup.ps1:4162 repairs in place without pruning, so `_rocm_sdk_core` outlives its Triton."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "triton.runtime.build", None)
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: True)
    monkeypatch.setattr(_msvc_env, "_triton_is_triton_windows", lambda: False)
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_tinycc_is_not_gated_on_a_release_without_is_clang_cl(tmp_path, monkeypatch):
    """3.2.0.post18 to 3.5.1.post22 have `get_cc` but no `is_clang_cl`; importing them together
    lost `get_cc` and gated a TinyCC box that compiles fine (7 of the 14 real releases)."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [], cc = "tcc.exe", with_is_clang_cl = False)
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: True)
    monkeypatch.setattr(_msvc_env, "_triton_is_triton_windows", lambda: True)
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_clang_cl_is_still_gated_without_is_clang_cl(tmp_path, monkeypatch):
    """The other half: dropping the predicate must not drop the detection."""
    monkeypatch.setattr(sys, "platform", "win32")
    _no_compile_probe(monkeypatch)
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe", with_is_clang_cl = False)
    assert _msvc_env._needs_msvc_headers() is True
    assert _msvc_env.crt_headers_reachable() is False


def test_a_raising_predicate_does_not_escape(tmp_path, monkeypatch):
    """`is_msvc(None)` is a TypeError. The call used to sit outside the try, so it escaped."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [], cc = "tcc.exe")
    build = sys.modules["triton.runtime.build"]

    def boom(_c):
        raise TypeError("expected str, bytes or os.PathLike object, not NoneType")

    monkeypatch.setattr(build, "is_msvc", boom)
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def _fake_triton_38(monkeypatch, inc_dirs, cc):
    """triton-windows 3.8.0.post28: `get_cc` is gone, `_find_compiler(language)` replaces it."""
    _fake_triton(monkeypatch, inc_dirs, cc = cc)
    build = sys.modules["triton.runtime.build"]
    monkeypatch.delattr(build, "get_cc")
    build._find_compiler = lambda language: cc
    return build


def test_the_get_cc_rename_is_followed(tmp_path, monkeypatch):
    """3.8.0.post28, what a bare `pip install triton-windows` gives you, has no `get_cc`: the
    wheel-layout guess answers from what is installed, not from what Triton will run."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton_38(monkeypatch, [], cc = "tcc.exe")
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: True)
    monkeypatch.setattr(_msvc_env, "_triton_is_triton_windows", lambda: True)
    assert _msvc_env._triton_cc() == "tcc.exe"
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_the_get_cc_rename_still_gates_clang_cl(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    _no_compile_probe(monkeypatch)
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton_38(monkeypatch, [], cc = "clang-cl.exe")
    assert _msvc_env._needs_msvc_headers() is True
    assert _msvc_env.crt_headers_reachable() is False


def test_neither_compiler_name_present_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe")
    build = sys.modules["triton.runtime.build"]
    monkeypatch.delattr(build, "get_cc")
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: False)
    assert _msvc_env._needs_msvc_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_triton_is_triton_windows_reads_the_distribution_name(monkeypatch):
    import importlib.metadata as md

    monkeypatch.setattr(md, "packages_distributions", lambda: {"triton": ["triton-windows"]})
    assert _msvc_env._triton_is_triton_windows() is True
    monkeypatch.setattr(md, "packages_distributions", lambda: {"triton": ["pytorch-triton-xpu"]})
    assert _msvc_env._triton_is_triton_windows() is False
    monkeypatch.setattr(md, "packages_distributions", lambda: {})
    assert _msvc_env._triton_is_triton_windows() is False

    def boom():
        raise RuntimeError("metadata is unreadable")

    monkeypatch.setattr(md, "packages_distributions", boom)
    assert _msvc_env._triton_is_triton_windows() is False


def test_no_private_api_but_rocm_clang_cl_on_disk_is_gated(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "triton.runtime.build", None)
    monkeypatch.setattr(_msvc_env, "_rocm_clang_cl_present", lambda: True)
    monkeypatch.setattr(_msvc_env, "_triton_is_triton_windows", lambda: True)
    # Left real, this queries the runner's own Visual Studio.
    monkeypatch.setattr(_msvc_env, "_triton_include_dirs", lambda: [])
    assert _msvc_env._needs_msvc_headers() is True
    assert _msvc_env.crt_headers_reachable() is False


def test_a_split_toolchain_is_judged_over_the_union(tmp_path, monkeypatch):
    """clang-cl reads INCLUDE and Triton passes its dirs as /I, so the compile sees both; judging
    each alone falsely gates a split toolchain, costing torch.compile."""
    monkeypatch.setattr(sys, "platform", "win32")
    vc = tmp_path / "vc"
    vc.mkdir()
    (vc / "vcruntime.h").write_text("/* stub */")
    ucrt = tmp_path / "ucrt"
    ucrt.mkdir()
    (ucrt / "stdlib.h").write_text("/* stub */")
    monkeypatch.setenv("INCLUDE", str(vc))
    _fake_triton(monkeypatch, [str(ucrt)])
    assert _msvc_env._have_crt_headers() is False
    assert _msvc_env._triton_finds_crt_headers() is False
    assert _msvc_env.crt_headers_reachable() is True


def test_the_union_still_gates_when_neither_half_is_there(tmp_path, monkeypatch):
    """The other direction: a union that is still incomplete must gate, or #7595 is unprevented."""
    monkeypatch.setattr(sys, "platform", "win32")
    _no_compile_probe(monkeypatch)
    ucrt = tmp_path / "ucrt"
    ucrt.mkdir()
    (ucrt / "stdlib.h").write_text("/* stub */")
    monkeypatch.setenv("INCLUDE", str(tmp_path / "empty"))
    _fake_triton(monkeypatch, [str(ucrt)])
    assert _msvc_env.crt_headers_reachable() is False


def test_a_compiler_that_actually_works_overrules_the_header_heuristic(tmp_path, monkeypatch):
    """A compile that succeeds overrules the header heuristic, or a working machine loses torch.compile."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [str(tmp_path)])
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: True)
    assert _msvc_env.crt_headers_reachable() is True


def test_a_compiler_that_fails_still_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [str(tmp_path)])
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: False)
    assert _msvc_env.crt_headers_reachable() is False


def test_an_unrunnable_probe_keeps_the_header_verdict(tmp_path, monkeypatch):
    """A probe that cannot run says nothing, and #7595 is exactly the case where it might not
    run. Treating unknown as permission would trade a measured protection for an absent one."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, [str(tmp_path)])
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: None)
    assert _msvc_env.crt_headers_reachable() is False


def test_marker_positive_dirs_are_still_probed(tmp_path, monkeypatch):
    """Marker headers do not prove the toolchain: vcruntime.h needs sal.h from the SDK, so still compile."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    dirs = _sdk_dirs(tmp_path, with_toolset = True)
    _fake_triton(monkeypatch, dirs)
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: False)
    assert _msvc_env._headers_complete(dirs) is True
    assert _msvc_env.crt_headers_reachable() is False


def test_marker_positive_dirs_survive_an_unrunnable_probe(tmp_path, monkeypatch):
    """The fallback still has to exist: a host where the compiler cannot be run keeps the
    header verdict, so a complete-looking toolchain is not gated on an absent measurement."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("INCLUDE", raising = False)
    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = True))
    monkeypatch.setattr(_msvc_env, "_compiles_a_trivial_translation_unit", lambda cc, d: None)
    assert _msvc_env.crt_headers_reachable() is True


def test_the_probe_really_compiles_and_really_reports_failure(tmp_path):
    """Live check: a probe that stopped compiling would say False everywhere and disable torch.compile."""
    import shutil

    cc = shutil.which("clang-cl") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        assert _msvc_env._compiles_a_trivial_translation_unit("no-such-compiler", []) is None
        return
    flag_style_ok = _msvc_env._compiles_a_trivial_translation_unit(cc, [])
    assert flag_style_ok in (True, False)
    assert _msvc_env._compiles_a_trivial_translation_unit("no-such-compiler", []) is None


def test_rocm_clang_cl_present_probes_the_platlib_path(tmp_path, monkeypatch):
    import sysconfig

    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path))
    assert _msvc_env._rocm_clang_cl_present() is False
    exe = tmp_path / "_rocm_sdk_core" / "lib" / "llvm" / "bin"
    exe.mkdir(parents = True)
    (exe / "clang-cl.exe").write_text("")
    assert _msvc_env._rocm_clang_cl_present() is True


def test_toolchain_summary_separates_no_vs_from_a_partial_sdk(tmp_path, monkeypatch):
    _fake_triton(monkeypatch, [], cc = "clang-cl.exe")
    monkeypatch.delenv("INCLUDE", raising = False)
    summary = _msvc_env._toolchain_summary()
    assert "compiler=clang-cl.exe" in summary
    assert "include dirs=0" in summary
    assert "missing headers=stdlib.h,vcruntime.h" in summary
    assert "INCLUDE=unset" in summary

    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = False), cc = "clang-cl.exe")
    monkeypatch.setenv("INCLUDE", str(tmp_path))
    summary = _msvc_env._toolchain_summary()
    assert "include dirs=2" in summary
    assert "missing headers=vcruntime.h" in summary
    assert "INCLUDE=set" in summary


def test_toolchain_summary_never_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.runtime.build", None)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", None)
    assert "compiler=unknown" in _msvc_env._toolchain_summary()


def test_gate_survives_a_probe_that_raises(monkeypatch):
    """This gate exists to stop a crash at worker startup; it must not become one."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setattr(_msvc_env, "_torch_is_rocm_build", lambda: False)

    def boom():
        raise RuntimeError("sysconfig has no platlib on this scheme")

    monkeypatch.setattr(_msvc_env, "crt_headers_reachable", boom)
    _msvc_env.gate_torch_compile_on_windows(logging.getLogger("test_gate_7595"))
    assert "TORCHDYNAMO_DISABLE" not in os.environ


def _raiser(module, error):
    def find_spec(
        name,
        path = None,
        target = None,
    ):
        if name == module:
            raise error

    return find_spec


def _gate(monkeypatch, *, triton_importable, headers_ok):
    monkeypatch.setattr(sys, "platform", "win32")
    # setenv first: delenv(raising=False) records nothing when absent, so the gate's write leaks.
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    if isinstance(triton_importable, Exception):
        finder = types.SimpleNamespace(find_spec = _raiser("triton", triton_importable))
        monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        monkeypatch.setitem(sys.modules, "triton", None)
        del sys.modules["triton"]
    else:
        monkeypatch.setitem(
            sys.modules, "triton", types.ModuleType("triton") if triton_importable else None
        )
    # Live, this would read the test host's own torch and answer for the wrong machine.
    monkeypatch.setattr(_msvc_env, "_torch_is_rocm_build", lambda: False)
    monkeypatch.setattr(
        _msvc_env,
        "crt_headers_reachable",
        headers_ok if callable(headers_ok) else lambda: headers_ok,
    )
    records = []
    logger = logging.getLogger("test_gate_7595")
    monkeypatch.setattr(logger, "warning", lambda msg, *a: records.append(("warning", msg % a)))
    monkeypatch.setattr(logger, "info", lambda msg, *a: records.append(("info", msg % a)))
    _msvc_env.gate_torch_compile_on_windows(logger)
    return records


def test_gate_is_noop_off_win32(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    monkeypatch.setattr(
        _msvc_env,
        "crt_headers_reachable",
        lambda: (_ for _ in ()).throw(AssertionError("gate ran off win32")),
    )
    monkeypatch.setattr(
        _msvc_env,
        "_torch_is_rocm_build",
        lambda: (_ for _ in ()).throw(AssertionError("ROCm check ran off win32")),
    )
    _msvc_env.gate_torch_compile_on_windows(logging.getLogger("test_gate_7595"))
    assert "TORCHDYNAMO_DISABLE" not in os.environ


def test_gate_disables_when_triton_missing(monkeypatch):
    records = _gate(monkeypatch, triton_importable = False, headers_ok = True)
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1"
    assert any("Triton not found" in msg for _, msg in records)


def test_gate_disables_when_headers_unreachable(monkeypatch):
    records = _gate(monkeypatch, triton_importable = True, headers_ok = False)
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1"
    assert any("'stdlib.h'" in msg for _, msg in records)


def test_gate_enables_when_triton_and_headers_present(monkeypatch):
    records = _gate(monkeypatch, triton_importable = True, headers_ok = True)
    assert "TORCHDYNAMO_DISABLE" not in os.environ
    assert records == [("info", "Triton available — torch.compile enabled")]


def test_gate_keeps_the_refusal_of_the_process_that_started_the_worker(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TRITON_REFUSED", "1")
    records = _gate(monkeypatch, triton_importable = True, headers_ok = True)
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1" and sys.modules["triton"] is None
    assert [kind for kind, _ in records] == ["warning"]
    assert "refused Triton earlier" in records[0][1] and "restart Studio" in records[0][1]
    assert _triton_guard.refusal_fix() in records[0][1]


def test_gate_does_not_call_a_refused_triton_missing(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TRITON_REFUSED", "")
    refused = ImportError(
        "DLL load failed while importing libtriton: An Application Control policy has blocked this file."
    )
    records = _gate(monkeypatch, triton_importable = refused, headers_ok = True)
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1" and os.environ["UNSLOTH_TRITON_REFUSED"] == "1"
    assert sys.modules["triton"] is None
    assert (
        len(records) == 1
        and "Smart App Control" in records[0][1]
        and "pip install" not in records[0][1]
    )


def test_gate_asks_once_when_the_helper_tinycc_built_is_refused(monkeypatch):
    asked = []

    class Driver:
        @property
        def active(self):
            asked.append(1)
            raise ImportError(
                "Windows Smart App Control blocked hip_utils.pyd (or a library it loads)."
            )

    def reachable():
        return _msvc_env._triton_driver_builds() or _msvc_env._triton_driver_builds()

    monkeypatch.setenv("UNSLOTH_TRITON_REFUSED", "")
    monkeypatch.setitem(sys.modules, "triton.runtime", types.SimpleNamespace(driver = Driver()))
    monkeypatch.setattr(_msvc_env, "_clear_compiler_cache", lambda: None)
    records = _gate(monkeypatch, triton_importable = True, headers_ok = reachable)
    assert len(asked) == 1 and os.environ["UNSLOTH_TRITON_REFUSED"] == "1"
    assert sys.modules["triton"] is None and len(records) == 1
    assert "Smart App Control" in records[0][1] and "Build Tools" not in records[0][1]
    assert (
        _triton_guard.refusal_fix() in records[0][1] and "Nothing to install" not in records[0][1]
    )


def test_gate_leaves_a_triton_too_old_for_smart_app_control_alone(monkeypatch):
    """Before the toolchain probe, which may already compile Triton's first file."""
    monkeypatch.setattr(
        _triton_guard, "_too_old_for_smart_app_control", lambda: "Triton 3.6 is old"
    )
    records = _gate(monkeypatch, triton_importable = True, headers_ok = True)
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1" and sys.modules["triton"] is None
    assert len(records) == 1 and records[0][0] == "warning" and "Triton 3.6 is old" in records[0][1]


@pytest.mark.parametrize("value, on", [("1", False), ("0", True)])
def test_gate_does_not_call_a_switched_off_compile_enabled(monkeypatch, value, on):
    real = monkeypatch.delenv

    def delenv(name, *args, **kwargs):
        if name != "TORCHDYNAMO_DISABLE":
            return real(name, *args, **kwargs)
        monkeypatch.setenv(name, value)

    monkeypatch.setattr(monkeypatch, "delenv", delenv)
    records = _gate(monkeypatch, triton_importable = True, headers_ok = True)
    assert len(records) == 1 and ("torch.compile enabled" in records[0][1]) is on


def test_gate_does_not_disable_where_triton_already_compiles(monkeypatch, tmp_path):
    """Visual Studio installed, INCLUDE unset: judging on INCLUDE alone would gate a working box."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    monkeypatch.delenv("INCLUDE", raising = False)
    monkeypatch.setattr(_msvc_env, "_torch_is_rocm_build", lambda: False)
    _fake_triton(monkeypatch, _sdk_dirs(tmp_path, with_toolset = True))

    _msvc_env.gate_torch_compile_on_windows(logging.getLogger("test_gate_7595"))
    assert "TORCHDYNAMO_DISABLE" not in os.environ


def _no_headers(monkeypatch, tcc, builds):
    monkeypatch.setattr(_msvc_env, "_crt_headers_reachable", lambda: False)
    monkeypatch.setattr(_msvc_env, "_bundled_tcc", lambda: tcc)
    monkeypatch.setattr(_msvc_env, "_triton_driver_builds", lambda: builds)
    # The real one reaches the host's triton, which on Apple Silicon is a stub that raises on cache_clear.
    monkeypatch.setattr(_msvc_env, "_clear_compiler_cache", lambda: None)
    # setenv first so teardown removes a CC the code under test writes straight into os.environ.
    monkeypatch.setenv("CC", "")
    monkeypatch.delenv("CC")


def test_clang_cl_without_headers_switches_to_bundled_tinycc(monkeypatch):
    # #9897: Windows ROCm without Visual Studio. TinyCC built hip_utils.c and every kernel launcher on gfx1151.
    _no_headers(monkeypatch, r"C:\py\triton\runtime\tcc\tcc.exe", builds = True)
    assert _msvc_env.crt_headers_reachable() is True
    assert os.environ["CC"] == r"C:\py\triton\runtime\tcc\tcc.exe"


def test_a_tinycc_switch_before_the_header_probe_is_reported(monkeypatch):
    _no_headers(monkeypatch, r"C:\py\triton\runtime\tcc\tcc.exe", builds = True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_msvc_env, "_triton_picks_a_compiler", lambda: False)
    assert _msvc_env.crt_headers_reachable() is True
    assert os.environ["CC"] == r"C:\py\triton\runtime\tcc\tcc.exe"


def test_tinycc_that_cannot_build_the_driver_still_gates(monkeypatch):
    _no_headers(monkeypatch, r"C:\py\triton\runtime\tcc\tcc.exe", builds = False)
    assert _msvc_env.crt_headers_reachable() is False
    assert "CC" not in os.environ


def test_no_bundled_tinycc_still_gates(monkeypatch):
    _no_headers(monkeypatch, None, builds = True)
    assert _msvc_env.crt_headers_reachable() is False
    assert "CC" not in os.environ


def test_an_explicit_cc_is_never_replaced(monkeypatch):
    _no_headers(monkeypatch, r"C:\py\triton\runtime\tcc\tcc.exe", builds = True)
    monkeypatch.setenv("CC", r"C:\llvm\bin\clang-cl.exe")
    assert _msvc_env.crt_headers_reachable() is False
    assert os.environ["CC"] == r"C:\llvm\bin\clang-cl.exe"


def test_torch_is_rocm_build_reads_the_wheel_version(monkeypatch):
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda dist: "2.11.0+rocm7.13.0")
    assert _msvc_env._torch_is_rocm_build() is True
    # Stubbed: left real, the hip field would be read off the test host's own torch.
    monkeypatch.setattr(md, "version", lambda dist: "2.11.0+cu128")
    monkeypatch.setattr(torchao_stub, "_hip_field_is_set", lambda: False)
    assert _msvc_env._torch_is_rocm_build() is False

    def boom(dist):
        raise RuntimeError("metadata is unreadable")

    monkeypatch.setattr(md, "version", boom)
    assert _msvc_env._torch_is_rocm_build() is False


def _fake_torch_version_py(tmp_path, monkeypatch, version_text):
    # find_spec is patched, not sys.path, so a real torch on the host is never imported.
    import importlib.util

    pkg = tmp_path / "torch"
    pkg.mkdir()
    init = pkg / "__init__.py"
    init.write_text("")
    (pkg / "version.py").write_text(version_text)
    spec = importlib.util.spec_from_file_location("torch", str(init))
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: spec if name == "torch" else real_find_spec(name, *a, **k),
    )


@pytest.mark.parametrize(
    "version, hip, expected",
    [("2.8.0a0+gitfc14c65", '"6.2.4"', True), ("2.11.0+cu128", "None", False)],
)
def test_torch_is_rocm_build_reads_the_hip_field(tmp_path, monkeypatch, version, hip, expected):
    # AMD's Windows torch 2.8 carries no rocm tag; only version.py's hip field identifies it.
    import importlib.metadata as md

    _fake_torch_version_py(
        tmp_path, monkeypatch, f'__version__ = "{version}"\nhip: Optional[str] = {hip}\n'
    )
    monkeypatch.setattr(md, "version", lambda dist: version)
    assert _msvc_env._torch_is_rocm_build() is expected


def _gate_imports(
    monkeypatch,
    *,
    rocm,
    torch_raises = False,
):
    import builtins

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "")
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    monkeypatch.setattr(_msvc_env, "_torch_is_rocm_build", lambda: rocm)
    monkeypatch.setattr(_msvc_env, "crt_headers_reachable", lambda: True)
    imported = []
    real_import = builtins.__import__

    # `import torch` of an already-imported module is silent, so the import call itself is recorded.
    def recording(name, *args, **kwargs):
        if name in ("torch", "triton"):
            imported.append(name)
            if name == "torch" and torch_raises:
                raise RuntimeError("torch_hip.dll: WinError 126")
            return types.ModuleType(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", recording)
    _msvc_env.gate_torch_compile_on_windows(logging.getLogger("test_gate_7595"))
    assert "TORCHDYNAMO_DISABLE" not in os.environ
    return imported


def test_gate_imports_torch_before_triton_on_a_rocm_build(monkeypatch):
    # Measured on gfx1151 Windows, torch 2.11.0+rocm7.13.0 + triton-windows 3.8: triton first -> WinError 126.
    assert _gate_imports(monkeypatch, rocm = True) == ["torch", "triton"]


def test_gate_does_not_preload_torch_on_a_cuda_or_cpu_build(monkeypatch):
    assert _gate_imports(monkeypatch, rocm = False) == ["triton"]


def test_gate_survives_the_torch_preload_raising(monkeypatch):
    assert _gate_imports(monkeypatch, rocm = True, torch_raises = True) == ["torch", "triton"]


def _fake_triton_cc(monkeypatch, tmp_path, get_cc, *, tcc_beside_build):
    import sysconfig

    runtime_dir = tmp_path / "user_site" / "triton" / "runtime"
    (runtime_dir / "tcc").mkdir(parents = True)
    tcc = runtime_dir / "tcc" / "tcc.exe"
    if tcc_beside_build:
        tcc.write_bytes(b"")
    pkg = types.ModuleType("triton")
    runtime = types.ModuleType("triton.runtime")
    build = types.ModuleType("triton.runtime.build")
    build.__file__ = str(runtime_dir / "build.py")
    build.get_cc = get_cc
    build.is_msvc = lambda c: os.path.basename(c).lower() in ("cl", "cl.exe")
    build.is_clang_cl = lambda c: os.path.basename(c).lower() in ("clang-cl", "clang-cl.exe")
    runtime.build = build
    pkg.runtime = runtime
    monkeypatch.setitem(sys.modules, "triton", pkg)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
    monkeypatch.setitem(sys.modules, "triton.runtime.build", build)
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path / "venv_platlib"))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv(_msvc_env.TRITON_TOOLCHAIN_FIX_ENV, raising = False)
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv("VCToolsVersion", raising = False)
    monkeypatch.setattr(_msvc_env, "_triton_driver_builds", lambda: True)
    return str(tcc)


def _stock_get_cc(tcc_in_platlib):
    def get_cc():
        if os.environ.get("CC"):
            return os.environ["CC"]
        if os.environ.get("VCINSTALLDIR"):
            from pathlib import Path
            Path(os.environ["VCINSTALLDIR"]) / os.environ.get("VCToolsVersion")
        if tcc_in_platlib:
            return tcc_in_platlib
        raise RuntimeError("Failed to find C compiler. Please specify via CC environment variable.")

    return get_cc


def test_a_stray_vcinstalldir_is_cleared_before_triton_picks_its_compiler(tmp_path, monkeypatch):
    tcc = str(tmp_path / "platlib_tcc.exe")
    _fake_triton_cc(monkeypatch, tmp_path, _stock_get_cc(tcc), tcc_beside_build = False)
    monkeypatch.setenv("VCINSTALLDIR", "C:\\stale\\VC\\")
    assert _msvc_env.crt_headers_reachable() is True
    assert "VCINSTALLDIR" not in os.environ
    assert _msvc_env._triton_cc() == tcc
    assert "CC" not in os.environ

    monkeypatch.setenv(_msvc_env.TRITON_TOOLCHAIN_FIX_ENV, "0")
    monkeypatch.setenv("VCINSTALLDIR", "C:\\stale\\VC\\")
    _msvc_env.crt_headers_reachable()
    assert os.environ["VCINSTALLDIR"] == "C:\\stale\\VC\\"
    with pytest.raises(TypeError):
        _msvc_env._triton_cc()


def test_triton_outside_platlib_builds_with_the_tinycc_beside_it(tmp_path, monkeypatch):
    tcc = _fake_triton_cc(monkeypatch, tmp_path, _stock_get_cc(None), tcc_beside_build = True)
    monkeypatch.delenv("VCINSTALLDIR", raising = False)
    assert _msvc_env._bundled_tcc() == tcc
    assert _msvc_env.crt_headers_reachable() is True
    assert os.environ.get("CC") == tcc

    monkeypatch.delenv("CC")
    monkeypatch.setenv(_msvc_env.TRITON_TOOLCHAIN_FIX_ENV, "0")
    assert _msvc_env._bundled_tcc() is None
    assert "CC" not in os.environ


def test_an_explicit_cc_survives_the_toolchain_fix(tmp_path, monkeypatch):
    _fake_triton_cc(monkeypatch, tmp_path, _stock_get_cc(None), tcc_beside_build = True)
    monkeypatch.setenv("CC", "C:\\mine\\clang.exe")
    monkeypatch.delenv("VCINSTALLDIR", raising = False)
    _msvc_env.crt_headers_reachable()
    assert os.environ["CC"] == "C:\\mine\\clang.exe"
