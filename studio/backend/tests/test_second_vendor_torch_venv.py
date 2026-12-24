# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_SECOND_VENDOR_TORCH=1 adds a venv with the other vendor's torch on a mixed host (#12248)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from utils.second_torch_venv import RECORD_NAME, second_torch_venv

if sys.platform == "win32":
    pytest.skip("install.sh runs on Linux, macOS and WSL only", allow_module_level = True)

_HERE = Path(__file__).resolve().parent
_INSTALL_SH = _HERE.parents[2] / "install.sh"


def _load_sibling(name: str):
    spec = importlib.util.spec_from_file_location(f"_unsloth_{name}", _HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# The get_torch_index_url harness and host stubs the UNSLOTH_FORCE_ROCM_TORCH tests already use.
_rocm = _load_sibling("test_rocm_torch_explicit_request")
_fn = _rocm._shell_function


def _run(
    script: str,
    env: "dict | None" = None,
    shell: str = "bash",
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [shell, "-c", script], capture_output = True, text = True, env = _rocm._clean_env(env)
    )


@pytest.mark.parametrize("value", ["1", "true", " YES ", "on"])
def test_the_request_is_recognised(value):
    out = _run(
        _fn("_second_vendor_torch_requested") + "\n_second_vendor_torch_requested",
        {"UNSLOTH_SECOND_VENDOR_TORCH": value},
    )
    assert out.returncode == 0


@pytest.mark.parametrize("value", [None, "", "0", "false", "no"])
def test_anything_else_is_not_a_request(value):
    """The default install must never see the flag as set."""
    env = dict(os.environ)
    env.pop("UNSLOTH_SECOND_VENDOR_TORCH", None)
    if value is not None:
        env["UNSLOTH_SECOND_VENDOR_TORCH"] = value
    out = subprocess.run(
        ["bash", "-c", _fn("_second_vendor_torch_requested") + "\n_second_vendor_torch_requested"],
        env = env,
    )
    assert out.returncode == 1


def test_the_install_step_is_gated_on_the_request():
    """The only call site sits behind the flag, so a default install runs none of it."""
    text = _INSTALL_SH.read_text(encoding = "utf-8")
    calls = [l for l in text.splitlines() if "_install_second_vendor_torch " in l and "()" not in l]
    assert len(calls) == 1, calls
    gate = text.splitlines()[text.splitlines().index(calls[0]) - 1]
    assert "_second_vendor_torch_requested" in gate, gate
    # ROCm-on-WSL is a supported install, beside an NVIDIA card too.
    assert '"$OS" = "linux"' in gate and '"$OS" = "wsl"' in gate, gate


def test_the_second_venv_is_built_after_the_main_one_can_no_longer_roll_back():
    """Built earlier, a failed setup restored the old main venv beside the new second one."""
    lines = _INSTALL_SH.read_text(encoding = "utf-8").splitlines()
    step = next(i for i, l in enumerate(lines) if l.startswith("    _install_second_vendor_torch "))
    assert lines.index("    _commit_studio_venv_replacement") < step
    assert (
        lines.index('    exit "$_SETUP_EXIT"')
        < step
        < lines.index('if [ "$TAURI_MODE" = true ]; then', step)
    )


_LEAF_DEFS = "\n".join(
    [
        _fn("_torch_index_url_leaf"),
        _fn("_torch_index_url_is_rocm"),
        _fn("_second_vendor_for_index"),
    ]
)


@pytest.mark.parametrize(
    "main_index, expected",
    [
        ("https://download.pytorch.org/whl/cu128", "rocm"),
        ("https://download.pytorch.org/whl/cu130/", "rocm"),
        ("https://download.pytorch.org/whl/rocm7.0", "cuda"),
        ("https://repo.amd.com/rocm/whl/gfx120X-all/", "cuda"),
        ("https://download.pytorch.org/whl/cpu", None),
        ("https://download.pytorch.org/whl/xpu", None),
    ],
)
def test_the_second_vendor_is_the_one_the_main_venv_did_not_get(main_index, expected):
    out = _run(
        _fn("_run_bounded") + "\n" + _LEAF_DEFS + f"\n_second_vendor_for_index '{main_index}'"
    )
    if expected is None:
        assert out.returncode != 0, out.stdout
    else:
        assert out.returncode == 0 and out.stdout.strip() == expected, out


def _second_index(
    vendor: str,
    stubs: str,
    env: str = "",
) -> "str | None":
    """_second_vendor_torch_index_url under a stubbed host; None when it declines."""
    script = "\n".join(
        [
            'uname() { case "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac; }',
            _fn("_rocm_torch_explicitly_requested"),
            stubs,
            *_rocm._wheel_route_defs(arch_family = False),
            _rocm._shell_constant("_ROCM_BNB_GENERIC_FLOOR_TAG"),
            _fn("_rocm_bnb_compatible_generic_tag"),
            _fn("_trim_index_path_slashes"),
            _fn("get_torch_index_url"),
            "SKIP_TORCH=false; _ARCH=x86_64",
            _fn("_nvidia_gpu_wins_over_amd"),
            _fn("_hsa_spoofed_physical_gfx"),
            _fn("_strip_index_url_credentials"),
            _fn("_amd_reroute_without_rocm_version"),
            _LEAF_DEFS,
            _fn("_second_vendor_torch_index_url"),
            f"{env} _second_vendor_torch_index_url {vendor}",
        ]
    )
    out = _run(script)
    return out.stdout.strip() if out.returncode == 0 else None


def test_a_cuda_main_venv_gets_a_rocm_second_index_on_a_mixed_host():
    url = _second_index("rocm", _rocm._MIXED_HOST)
    assert url and "/rocm" in url, url


def test_a_rocm_main_venv_gets_a_cuda_second_index_on_a_mixed_host():
    """The main venv was forced to ROCm; the second one must still find the NVIDIA card's index."""
    url = _second_index("cuda", _rocm._MIXED_HOST, "UNSLOTH_FORCE_ROCM_TORCH=1")
    # The harness's nvidia-smi is a shell function _run_bounded cannot exec, so the leaf is the
    # cu126 fallback; the point is that it is a CUDA leaf at all.
    assert url and url.rsplit("/", 1)[-1].startswith("cu"), url


def test_the_main_venvs_index_pin_does_not_leak_into_the_second():
    """A cu128 pin for the main venv would otherwise come back verbatim as the 'ROCm' index."""
    url = _second_index(
        "rocm",
        _rocm._MIXED_HOST,
        "UNSLOTH_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 UNSLOTH_TORCH_INDEX_FAMILY=cu128",
    )
    assert url and "/rocm" in url, url


def test_an_unreadable_rocm_version_still_gets_the_per_arch_index():
    """get_torch_index_url answers /cpu there, and the main venv reroutes it to AMD's wheels."""
    host = _rocm._MIXED_HOST.replace("echo rocm7.0", ":")
    url = _second_index("rocm", host)
    assert url and url.rstrip("/").endswith("/gfx120X-all"), url


def test_no_amd_card_means_no_rocm_second_index():
    assert _second_index("rocm", _rocm._NO_AMD_CARD) is None


def test_no_nvidia_card_means_no_cuda_second_index():
    pure_amd = _rocm._MIXED_HOST.replace(
        "_has_usable_nvidia_gpu() { return 0; }", "_has_usable_nvidia_gpu() { return 1; }"
    )
    assert _second_index("cuda", pure_amd) is None


def test_the_second_index_override_is_used_verbatim():
    url = _second_index(
        "rocm",
        _rocm._NO_AMD_CARD,
        "UNSLOTH_SECOND_VENDOR_TORCH_INDEX_URL=' https://example.invalid/whl/rocm7.2/ '",
    )
    assert url == "https://example.invalid/whl/rocm7.2", url


_ROUTE_HELPERS = (
    "_rocm_leaf_below",
    "_rocminfo_gpu_records",
    "_amd_smi_gpu_records",
    "_gfx_arch_slots",
    "_amd_smi_hip_order",
    "_amd_prefer_discrete_gfx",
    "_hsa_override_gfx_arch",
    "_amd_gfx_is_shadowing_integrated",
    "_amd_gfx_has_wheel_route",
    "_amd_arch_index_family_for_gfx",
    "_amd_generic_tag_carries_gfx",
    "_amd_route_rocm_torch_index",
)


def _plan(
    vendor: str,
    host: str,
    *,
    routing: bool = True,
    cu130: str = "no",
    env: str = "",
) -> "list[str] | None":
    """_second_vendor_torch_plan with the index lookup stubbed to the generic pick."""
    generic = {
        "rocm": "https://download.pytorch.org/whl/rocm7.1",
        "cuda": "https://download.pytorch.org/whl/cu130",
    }
    script = "\n".join(
        [
            "set -euo pipefail",
            "_TORCH_CEILING=2.12.0; _TORCHVISION_CEILING=0.27.0; _TORCHAUDIO_CEILING=2.12.0",
            _rocm._shell_constant("_CU130_NEW_INSTALL_TORCH"),
            _rocm._shell_constant("_CU130_NEW_INSTALL_VISION"),
            "SKIP_TORCH=false; VENV_DIR=/nonexistent",
            "unset HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES",
            "unset UNSLOTH_ROCM_GFX_ARCH UNSLOTH_PYTORCH_MIRROR UNSLOTH_AMD_ROCM_MIRROR",
            host,
            _LEAF_DEFS,
            _fn("_trim_index_path_slashes"),
            "_ensure_rocm_probe_env() { :; }",
            *([_fn(name) for name in _ROUTE_HELPERS] if routing else []),
            f"_second_vendor_torch_index_url() {{ echo {generic[vendor]}; }}",
            f"_cu130_torch213_route() {{ echo {cu130}; }}",
            _fn("_second_vendor_torch_plan"),
            f"{env} _second_vendor_torch_plan {vendor}",
        ]
    )
    out = _run(script)
    return out.stdout.strip().splitlines() if out.returncode == 0 else None


def _rocminfo_gfx(gfx: str) -> str:
    return f"rocminfo() {{ printf 'Name: {gfx}\\n'; }}"


def test_an_rdna4_second_venv_gets_the_per_arch_index_main_would_pick():
    """Fails without the routing: the generic rocm7.1 wheels lack RDNA 4's _grouped_mm kernel."""
    plan = _plan("rocm", _rocminfo_gfx("gfx1201"))
    assert plan and plan[0].rstrip("/").endswith("/gfx120X-all"), plan
    assert plan[1] == "torch>=2.11.0,<2.12.0", plan


def test_a_gfx906_second_venv_gets_rocm63_and_its_window():
    plan = _plan("rocm", _rocminfo_gfx("gfx906"))
    assert plan and plan[0].endswith("/rocm6.3") and plan[1] == "torch>=2.4,<2.11.0", plan


def test_every_arch_without_generic_kernels_gets_its_amd_index():
    """install_python_stack.py moves the main venv for these; nothing runs it for the second one."""
    spec = importlib.util.spec_from_file_location(
        "_unsloth_stack_second_venv", _INSTALL_SH.parent / "studio" / "install_python_stack.py"
    )
    stack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stack)
    # gfx1033 computes wrong results under ROCm, so get_torch_index_url never offers it an index.
    missing = set(stack._GFX_TO_AMD_INDEX_ARCH) - stack._GENERIC_ROCM_WHEEL_GFX - {"gfx1033"}
    assert "gfx1103" in missing
    for gfx in sorted(missing):
        plan = _plan("rocm", _rocminfo_gfx(gfx))
        family = stack._GFX_TO_AMD_INDEX_ARCH[gfx]
        assert plan and plan[0].endswith(f"/{family}/"), (gfx, plan)
        assert plan[1] == "torch>=2.11.0,<2.12.0", (gfx, plan)


def test_a_card_with_no_reroute_keeps_the_generic_index():
    plan = _plan("rocm", _rocminfo_gfx("gfx1100"))
    assert plan and plan[0].endswith("/rocm7.1") and plan[1] == "torch>=2.4,<2.12.0", plan


def test_a_pinned_main_index_makes_the_rocm_plan_ask_for_an_override():
    """The routing function is only defined when the main index is not pinned."""
    assert _plan("rocm", _rocminfo_gfx("gfx1201"), routing = False) is None


def test_the_override_skips_routing():
    plan = _plan(
        "rocm",
        _rocminfo_gfx("gfx1201"),
        routing = False,
        env = "UNSLOTH_SECOND_VENDOR_TORCH_INDEX_URL=https://example.invalid/whl/rocm7.2",
    )
    assert plan and plan[1] == "torch>=2.4,<2.12.0", plan


def test_a_cu130_second_venv_gets_the_cu130_window():
    """Fails without it: torch<2.12 / torchvision<0.27 exclude the wheels main installs on cu130."""
    plan = _plan("cuda", "", cu130 = "yes")
    assert plan and plan[1:3] == ["torch>=2.14.1,<2.15.0", "torchvision>=0.29.0,<0.30.0"], plan


def test_a_cuda_second_venv_off_the_cu130_route_keeps_the_default_window():
    plan = _plan("cuda", "", cu130 = "no")
    assert plan and plan[1:3] == ["torch>=2.4,<2.12.0", "torchvision>=0.19,<0.27.0"], plan


def _fake_python(tmp_path: Path, version: str) -> Path:
    """A python that imports a stub torch; -I is dropped so the stub's PYTHONPATH applies."""
    pkg = tmp_path / "fake_site" / "torch"
    pkg.mkdir(parents = True)
    hip = "'7.0'" if "rocm" in version else "None"
    cuda = "'13.0'" if "+cu" in version else "None"
    (pkg / "__init__.py").write_text(
        f"__version__ = {version!r}\nclass version:\n    hip = {hip}\n    cuda = {cuda}\n"
    )
    wrapper = tmp_path / "python-wrapper"
    wrapper.write_text(
        "#!/bin/sh\n"
        '[ "$1" = -I ] && shift\n'
        f'PYTHONPATH="{tmp_path / "fake_site"}" exec "{sys.executable}" "$@"\n'
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


@pytest.mark.parametrize(
    "main_torch, expected",
    [("2.11.0+rocm7.0", "cuda"), ("2.11.0+cu128", "rocm"), ("2.11.0+cpu", None)],
)
def test_a_mirror_leaf_with_no_flavor_asks_the_main_venvs_torch(tmp_path, main_torch, expected):
    """Fails without the probe: a mirror ending in /current read as neither vendor and skipped."""
    python = _fake_python(tmp_path, main_torch)
    out = _run(
        _fn("_run_bounded")
        + "\n"
        + _LEAF_DEFS
        + f"\n_second_vendor_for_index https://mirror.example/whl/current '{python}'"
    )
    if expected is None:
        assert out.returncode != 0, out
    else:
        assert out.returncode == 0 and out.stdout.strip() == expected, out


def _install(
    tmp_path: Path,
    *,
    torch_version: str,
    pip_fails: bool = False,
    errexit: bool = False,
    no_rollback: bool = False,
    marker_fails: bool = False,
    shell: str = "bash",
) -> subprocess.CompletedProcess:
    """_install_second_vendor_torch with uv and the index lookup stubbed, in a scratch STUDIO_HOME."""
    wrapper = _fake_python(tmp_path, torch_version)
    pip_rc = 1 if pip_fails else 0
    script = "\n".join(
        [
            "set -e" if errexit else ":",
            f'STUDIO_HOME="{tmp_path / "studio"}"; mkdir -p "$STUDIO_HOME"',
            "_TORCH_CEILING=2.12.0; _TORCHVISION_CEILING=0.27.0; _TORCHAUDIO_CEILING=2.12.0; C_WARN=",
            f"_NO_ROLLBACK={str(no_rollback).lower()}",
            'step() { echo "STEP $*"; }',
            'substep() { echo "SUB $1"; }',
            '_run_bounded() { shift 2; "$@"; }',
            _fn("_strip_index_url_credentials"),
            _LEAF_DEFS,
            "_second_vendor_torch_plan() { printf '%s\\n' https://download.pytorch.org/whl/rocm7.0 "
            "'torch>=2.4,<2.12.0' 'torchvision>=0.19,<0.27.0' 'torchaudio>=2.4,<2.12.0'; }",
            # uv venv: lay out bin/python as the stub python; uv pip install: succeed or fail.
            "run_install_cmd() { shift; [ \"$1 $2\" = 'uv venv' ] || return 1; "
            f'eval "_d=\\${{$#}}"; mkdir -p "$_d/bin"; ln -s "{wrapper}" "$_d/bin/python"; '
            + ('mkdir "$_d/.unsloth-second-torch-owned"; }' if marker_fails else "}"),
            f"run_install_cmd_retry() {{ return {pip_rc}; }}",
            '_run_uv_venv() { _l="$1"; shift; run_install_cmd "$_l" uv venv "$@"; }',
            _fn("_install_second_vendor_torch"),
            f'_install_second_vendor_torch "{sys.executable}" https://download.pytorch.org/whl/cu128; echo "RC=$?"',
        ]
    )
    return _run(script, shell = shell)


def test_the_install_step_records_a_venv_the_helper_reads(tmp_path):
    out = _install(tmp_path, torch_version = "2.11.0+rocm7.0")
    assert "RC=0" in out.stdout, out
    studio = tmp_path / "studio"
    assert (studio / "unsloth_studio_rocm" / ".unsloth-second-torch-owned").is_file()
    record = json.loads((studio / RECORD_NAME).read_text())
    assert record["vendor"] == "rocm" and record["torch_version"] == "2.11.0+rocm7.0", record
    found = second_torch_venv(studio, main_vendor = "cuda")
    assert found is not None and found.vendor == "rocm"


def test_an_unwritable_marker_does_not_end_the_installer(tmp_path):
    """install.sh runs under /bin/sh, where a failed redirection on `:` exits the whole shell."""
    out = _install(tmp_path, torch_version = "2.11.0+rocm7.0", marker_fails = True, shell = "sh")
    assert "RC=0" in out.stdout and "main install is unaffected" in out.stdout, out
    assert not (tmp_path / "studio" / "unsloth_studio_rocm").exists()


def test_a_wrong_vendor_torch_is_not_recorded(tmp_path):
    """A cpu or CUDA wheel that slipped in from a mirror must not be handed out as the ROCm venv."""
    out = _install(tmp_path, torch_version = "2.11.0+cpu")
    assert "RC=0" in out.stdout and "not recording it" in out.stdout, out
    assert not (tmp_path / "studio" / RECORD_NAME).exists()


def _write_record(root: Path, **fields) -> None:
    data = {"schema": 1, "vendor": "rocm", "torch_version": "2.11.0+rocm7.0", **fields}
    (root / RECORD_NAME).write_text(json.dumps(data))


def _recorded_venv(studio: Path, vendor: str = "rocm") -> Path:
    """A second venv from an earlier run, with the record naming it."""
    venv = studio / f"unsloth_studio_{vendor}"
    (venv / "bin").mkdir(parents = True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    (venv / ".unsloth-second-torch-owned").write_text("")
    _write_record(studio, vendor = vendor, python = str(venv / "bin" / "python"), venv = str(venv))
    return venv


@pytest.mark.parametrize(
    "failure",
    [
        {"torch_version": "2.11.0+rocm7.0", "pip_fails": True},
        {"torch_version": "2.11.0+cpu"},
    ],
    ids = ["download-fails", "wrong-vendor"],
)
def test_a_failed_rebuild_keeps_the_working_venv(tmp_path, failure):
    """The old venv used to be deleted before the download, so a network error left none."""
    studio = tmp_path / "studio"
    old = _recorded_venv(studio)
    out = _install(tmp_path, **failure)
    assert "RC=0" in out.stdout and "[WARN]" in out.stdout, out
    found = second_torch_venv(studio, main_vendor = "cuda")
    assert found is not None and found.venv == old, out
    assert not (studio / "unsloth_studio_rocm.alt").exists()


def test_rebuilds_alternate_directories_and_leave_one_venv(tmp_path):
    studio = tmp_path / "studio"
    first = _recorded_venv(studio)
    second = studio / "unsloth_studio_rocm.alt"
    for run, (built, replaced) in enumerate([(second, first), (first, second)]):
        scratch = tmp_path / str(run)
        scratch.mkdir()
        (scratch / "studio").symlink_to(studio)
        out = _install(scratch, torch_version = "2.11.0+rocm7.0")
        assert "recorded in" in out.stdout, out
        found = second_torch_venv(studio)
        assert found is not None and found.venv.name == built.name, out
        assert built.is_dir() and not replaced.exists(), out


def test_a_vendor_switch_removes_the_other_vendors_old_venv(tmp_path):
    """The main venv went from ROCm to CUDA, so the CUDA second venv is no longer the other one."""
    studio = tmp_path / "studio"
    old = _recorded_venv(studio, vendor = "cuda")
    out = _install(tmp_path, torch_version = "2.11.0+rocm7.0")
    found = second_torch_venv(studio, main_vendor = "cuda")
    assert found is not None and found.venv.name == "unsloth_studio_rocm", out
    assert not old.exists(), out


def test_no_rollback_frees_the_old_venv_before_the_download(tmp_path):
    studio = tmp_path / "studio"
    old = _recorded_venv(studio)
    out = _install(tmp_path, torch_version = "2.11.0+rocm7.0", pip_fails = True, no_rollback = True)
    assert "RC=0" in out.stdout, out
    assert not old.exists() and not (studio / RECORD_NAME).exists()


def test_a_directory_the_installer_did_not_make_is_left_alone(tmp_path):
    keep = tmp_path / "studio" / "unsloth_studio_rocm" / "precious.txt"
    keep.parent.mkdir(parents = True)
    keep.write_text("mine")
    out = _install(tmp_path, torch_version = "2.11.0+rocm7.0")
    assert "RC=0" in out.stdout and "not made by this installer" in out.stdout, out
    assert keep.read_text() == "mine"


@pytest.mark.skipif(os.geteuid() == 0, reason = "root removes anything")
def test_a_venv_that_cannot_be_removed_does_not_abort_the_installer(tmp_path):
    """Under set -e an unguarded rm of a venv another user built ended the whole install."""
    stuck = tmp_path / "studio" / "unsloth_studio_rocm" / "lib"
    stuck.mkdir(parents = True)
    (stuck.parent / ".unsloth-second-torch-owned").write_text("")
    (stuck / "file").write_text("")
    stuck.chmod(0o555)
    try:
        out = _install(tmp_path, torch_version = "2.11.0+rocm7.0", errexit = True)
    finally:
        stuck.chmod(0o755)
    assert "RC=0" in out.stdout and "could not clear" in out.stdout, out


def _record(root: Path, **overrides) -> Path:
    py = root / "venv" / "bin" / "python"
    py.parent.mkdir(parents = True, exist_ok = True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    _write_record(root, **{"python": str(py), "venv": str(root / "venv"), **overrides})
    return py


def test_the_helper_reads_a_valid_record(tmp_path):
    py = _record(tmp_path)
    found = second_torch_venv(tmp_path)
    assert found is not None
    assert (found.vendor, found.python, found.torch_version) == ("rocm", py, "2.11.0+rocm7.0")


def test_no_record_means_no_second_venv(tmp_path):
    assert second_torch_venv(tmp_path) is None


@pytest.mark.parametrize(
    "overrides",
    [{"schema": 2}, {"vendor": "xpu"}, {"python": None}, {"python": "/nonexistent/bin/python"}],
    ids = ["future-schema", "unknown-vendor", "no-python", "python-gone"],
)
def test_a_bad_record_is_ignored(tmp_path, overrides):
    _record(tmp_path, **overrides)
    assert second_torch_venv(tmp_path) is None


def test_a_malformed_record_is_ignored(tmp_path):
    (tmp_path / RECORD_NAME).write_text("{not json")
    assert second_torch_venv(tmp_path) is None


def test_a_record_for_the_main_venvs_own_vendor_is_stale(tmp_path):
    """The main venv was reinstalled for the AMD card; a ROCm 'second' venv is no longer the other one."""
    _record(tmp_path)
    assert second_torch_venv(tmp_path, main_vendor = "rocm") is None
    assert second_torch_venv(tmp_path, main_vendor = "cuda") is not None
