# SPDX-License-Identifier: AGPL-3.0-only
"""AMD ROCm support tests across install pathways (all mocked, no AMD HW)."""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch, PropertyMock

import pytest
from unsloth_pwsh_runner import run_pwsh


PACKAGE_ROOT = Path(__file__).resolve().parents[3]

_PREBUILT_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"
_PREBUILT_SPEC = importlib.util.spec_from_file_location(
    "studio_install_llama_prebuilt", _PREBUILT_PATH
)
assert _PREBUILT_SPEC is not None and _PREBUILT_SPEC.loader is not None
prebuilt_mod = importlib.util.module_from_spec(_PREBUILT_SPEC)
sys.modules[_PREBUILT_SPEC.name] = prebuilt_mod
_PREBUILT_SPEC.loader.exec_module(prebuilt_mod)

HostInfo = prebuilt_mod.HostInfo
AssetChoice = prebuilt_mod.AssetChoice
PrebuiltFallback = prebuilt_mod.PrebuiltFallback
resolve_upstream_asset_choice = prebuilt_mod.resolve_upstream_asset_choice
runtime_patterns_for_choice = prebuilt_mod.runtime_patterns_for_choice
_apply_host_overrides = prebuilt_mod._apply_host_overrides
_normalize_forwarded_gfx = prebuilt_mod._normalize_forwarded_gfx

_STACK_PATH = PACKAGE_ROOT / "studio" / "install_python_stack.py"
_STACK_SPEC = importlib.util.spec_from_file_location("studio_install_python_stack", _STACK_PATH)
assert _STACK_SPEC is not None and _STACK_SPEC.loader is not None
stack_mod = importlib.util.module_from_spec(_STACK_SPEC)
sys.modules[_STACK_SPEC.name] = stack_mod
_STACK_SPEC.loader.exec_module(stack_mod)

# Mocked probe stdout must carry this marker.
_MARK = stack_mod._TORCH_PROBE_MARKER

_detect_rocm_version = stack_mod._detect_rocm_version
_ensure_rocm_torch = stack_mod._ensure_rocm_torch
_has_rocm_gpu = stack_mod._has_rocm_gpu
_has_usable_nvidia_gpu = stack_mod._has_usable_nvidia_gpu
_ROCM_TORCH_INDEX = stack_mod._ROCM_TORCH_INDEX
_windows_rocm_index_url = stack_mod._windows_rocm_index_url
_detect_windows_gfx_arch = stack_mod._detect_windows_gfx_arch
_install_bnb_windows_rocm = stack_mod._install_bnb_windows_rocm


@pytest.fixture(autouse = True)
def _reset_torch_runtime_probe():
    """Both probes are memoized per install run, so they must not leak between tests."""
    stack_mod._invalidate_torch_runtime_probe()
    stack_mod._invalidate_rocm_version_probe()
    yield
    stack_mod._invalidate_torch_runtime_probe()
    stack_mod._invalidate_rocm_version_probe()


def _extract_sh_function_body(source: str, name: str) -> str:
    needle = f"{name}() {{"
    start = source.find(needle)
    # Raise, not return '': an empty body makes callers fail on the wrong subject.
    assert start >= 0, f"install.sh defines no {name}()"
    depth = 0
    i = start + len(needle) - 1
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
        i += 1
    return source[start:]


def _gpu_record_helpers(source: str) -> str:
    """A missing helper fails silently: || true swallows the error and no GPUs are seen."""
    return "\n".join(
        _extract_sh_function_body(source, name)
        for name in (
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
        )
    )


def _visibility_mask_names(source: str) -> tuple[str, ...]:
    """Read from install.sh so tests clear every mask it honours, not the host's."""
    match = re.search(r'^\s*_vis_masks="([^"]+)"', source, re.M)
    assert match, "could not find _vis_masks in install.sh -- did the gfx block move?"
    names = tuple(match.group(1).split())
    assert names, "_vis_masks is empty"
    return ("ROCR_VISIBLE_DEVICES", *names)


# Renders whatever showformat it is handed, so this tests how production ASKS.
_DPKG_QUERY_STUB = r"""#!/bin/sh
_entries='__ENTRIES__'
_fmt=''
_requested=''
_has_rocm_core=0
_has_hsa_runtime=0
while [ $# -gt 0 ]; do
    case "$1" in
        -f=*)            _fmt=${1#-f=} ;;
        --showformat=*)  _fmt=${1#--showformat=} ;;
        -f|--showformat) shift; _fmt=$1 ;;
        -*)              : ;;
        rocm-core)
            _requested="$_requested $1"
            _has_rocm_core=1
            ;;
        libhsa-runtime64-1)
            _requested="$_requested $1"
            _has_hsa_runtime=1
            ;;
    esac
    shift
done
[ "$_has_rocm_core" -eq 1 ] && [ "$_has_hsa_runtime" -eq 1 ] || exit 1
[ -n "$_fmt" ] || _fmt='${Package}\t${Version}\n'
# Unrecognised fields render empty, like the real dpkg-query.
_emit() {
    _package=$1
    _status=$2
    _ver=$3
    # dpkg's Status field is "<want> <error-flag> <status>".
    case "$_status" in installed) _want=install ;; *) _want=deinstall ;; esac
    _out=$(printf '%s' "$_fmt" | sed \
        -e "s|\${Package}|$_package|g" \
        -e "s|\${Status}|$_want ok $_status|g" \
        -e "s|\${db:Status-Status}|$_status|g" \
        -e "s|\${db:Status-Want}|$_want|g" \
        -e "s|\${db:Status-Eflag}|ok|g" \
        -e "s|\${Version}|$_ver|g" \
        -e "s|\${[^}]*}||g")
    # Terminate the record explicitly. $(...) strips trailing newlines, so a caller
    # whose showformat ends in a REAL newline (Python's "\n") otherwise gets every
    # package concatenated onto one line, and a multi-package assertion silently
    # tests only the first record. install.sh passes a literal backslash-n, which
    # printf re-expands, so that caller just sees one blank line between records and
    # both parsers skip those.
    printf "$_out"
    printf '\n'
}
_missing=0
for _wanted in $_requested; do
    _found=0
    while IFS='|' read -r _package _status _ver; do
        [ "$_package" = "$_wanted" ] && _found=1
    done <<EOF
$_entries
EOF
    [ "$_found" -eq 1 ] || _missing=1
done
# Entries, not requested-argument order, determine stdout order. This proves the
# parser collects every valid line rather than assuming a particular package order.
while IFS='|' read -r _package _status _ver; do
    case " $_requested " in
        *" $_package "*) _emit "$_package" "$_status" "$_ver" ;;
    esac
done <<EOF
$_entries
EOF
exit "$_missing"
"""


def _write_dpkg_query_stub(
    path: str,
    version: str,
    status: str = "installed",
    package: str = "rocm-core",
    packages: dict[str, tuple[str, str]] | None = None,
) -> None:
    entries = packages or {package: (status, version)}
    rendered_entries = "\n".join(
        f"{name}|{entry_status}|{entry_version}"
        for name, (entry_status, entry_version) in entries.items()
    )
    with open(path, "w", encoding = "utf-8") as f:
        f.write(_DPKG_QUERY_STUB.replace("__ENTRIES__", rendered_entries))
    os.chmod(path, 0o755)


_needs_exec_stub = pytest.mark.skipif(os.name == "nt", reason = "shell stubs need a POSIX exec")


def _run_bash_script(shell: str, script: str, **kwargs) -> subprocess.CompletedProcess:
    # Run from a file: Git Bash's argv globbing truncates a quoted -c argument at 8K chars.
    fd, path = tempfile.mkstemp(suffix = ".sh")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8", newline = "\n") as f:
            f.write(script)
        return subprocess.run([shell, path.replace("\\", "/")], **kwargs)
    finally:
        os.unlink(path)


_LINUX_X64 = dict(
    system = "Linux",
    machine = "x86_64",
    is_windows = False,
    is_linux = True,
    is_macos = False,
    is_x86_64 = True,
    is_arm64 = False,
)
_WINDOWS_X64 = dict(
    system = "Windows",
    machine = "amd64",
    is_windows = True,
    is_linux = False,
    is_macos = False,
    is_x86_64 = True,
    is_arm64 = False,
)
_MACOS_ARM64 = dict(
    system = "Darwin",
    machine = "arm64",
    is_windows = False,
    is_linux = False,
    is_macos = True,
    is_x86_64 = False,
    is_arm64 = True,
)
_NO_GPU = dict(
    nvidia_smi = None,
    driver_cuda_version = None,
    compute_caps = [],
    visible_cuda_devices = None,
    has_physical_nvidia = False,
    has_usable_nvidia = False,
    has_rocm = False,
)


def _host(platform: dict, gpu: dict, **overrides) -> HostInfo:
    return HostInfo(**{**platform, **_NO_GPU, **gpu, **overrides})


def nvidia_host(**overrides) -> HostInfo:
    gpu = dict(
        nvidia_smi = "/usr/bin/nvidia-smi",
        driver_cuda_version = (12, 6),
        compute_caps = ["89"],
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )
    return _host(_LINUX_X64, gpu, **overrides)


def rocm_host(**overrides) -> HostInfo:
    return _host(_LINUX_X64, dict(has_rocm = True), **overrides)


def cpu_host(**overrides) -> HostInfo:
    return _host(_LINUX_X64, {}, **overrides)


def macos_host(**overrides) -> HostInfo:
    return _host(_MACOS_ARM64, {}, **overrides)


def windows_host(**overrides) -> HostInfo:
    return _host(_WINDOWS_X64, {}, **overrides)


def windows_rocm_host(**overrides) -> HostInfo:
    return _host(_WINDOWS_X64, dict(has_rocm = True), **overrides)


LLAMA_TAG = "b8508"

UPSTREAM_ASSETS = {
    f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz": f"https://example.com/{LLAMA_TAG}-linux-cpu.tar.gz",
    f"llama-{LLAMA_TAG}-bin-ubuntu-rocm-7.2-x64.tar.gz": f"https://example.com/{LLAMA_TAG}-linux-rocm.tar.gz",
    f"llama-{LLAMA_TAG}-bin-win-cpu-x64.zip": f"https://example.com/{LLAMA_TAG}-win-cpu.zip",
    f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip": f"https://example.com/{LLAMA_TAG}-win-cuda.zip",
    f"llama-{LLAMA_TAG}-bin-win-hip-radeon-x64.zip": f"https://example.com/{LLAMA_TAG}-win-hip.zip",
    f"llama-{LLAMA_TAG}-bin-macos-arm64.tar.gz": f"https://example.com/{LLAMA_TAG}-macos-arm64.tar.gz",
    f"llama-{LLAMA_TAG}-bin-macos-x64.tar.gz": f"https://example.com/{LLAMA_TAG}-macos-x64.tar.gz",
}


class TestResolveUpstreamAssetChoice:
    # Plain routing cases live in test_selection_logic.py.

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_nvidia_linux_gets_cpu_asset(self, mock_assets):
        host = nvidia_host()
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "linux-cpu"
        assert "ubuntu-x64" in choice.name
        assert "rocm" not in choice.name

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_rocm_linux_gets_rocm_prebuilt(self, mock_assets):
        host = rocm_host()
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "linux-rocm"
        assert "rocm" in choice.name

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_windows_rocm_gets_hip_asset(self, mock_assets):
        host = windows_rocm_host()
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "windows-hip"
        assert "hip" in choice.name

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_mixed_nvidia_rocm_prefers_nvidia(self, mock_assets):
        host = nvidia_host(has_rocm = True)
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "linux-cpu"
        assert "rocm" not in choice.name

    @patch.object(prebuilt_mod, "github_release_assets")
    def test_rocm_linux_no_prebuilt_falls_back(self, mock_assets):
        assets_without_rocm = {k: v for k, v in UPSTREAM_ASSETS.items() if "rocm" not in k}
        mock_assets.return_value = assets_without_rocm
        host = rocm_host()
        with pytest.raises(PrebuiltFallback, match = "ROCm detected"):
            resolve_upstream_asset_choice(host, LLAMA_TAG)

    @patch.object(prebuilt_mod, "github_release_assets")
    def test_windows_rocm_no_hip_falls_to_cpu(self, mock_assets):
        assets_no_hip = {k: v for k, v in UPSTREAM_ASSETS.items() if "hip" not in k}
        mock_assets.return_value = assets_no_hip
        host = windows_rocm_host()
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "windows-cpu"

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_macos_rocm_impossible_has_rocm_false(self, mock_assets):
        host = macos_host(has_rocm = True)
        choice = resolve_upstream_asset_choice(host, LLAMA_TAG)
        assert choice.install_kind == "macos-arm64"

    @patch.object(prebuilt_mod, "github_release_assets", return_value = UPSTREAM_ASSETS)
    def test_linux_aarch64_rocm_gets_prebuilt_fallback(self, mock_assets):
        host = rocm_host(machine = "aarch64", is_x86_64 = False, is_arm64 = True)
        with pytest.raises(PrebuiltFallback):
            resolve_upstream_asset_choice(host, LLAMA_TAG)


class TestRuntimePatterns:
    def test_linux_cpu_patterns(self):
        choice = AssetChoice(
            repo = "", tag = "", name = "", url = "", source_label = "", install_kind = "linux-cpu"
        )
        patterns = runtime_patterns_for_choice(choice)
        assert "llama-server" in patterns
        assert "llama-quantize" in patterns
        # lib*.so* must cover the libllama-*-impl.so split from ggml-org/llama.cpp #23462.
        assert "lib*.so*" in patterns

    def test_linux_cuda_patterns(self):
        choice = AssetChoice(
            repo = "", tag = "", name = "", url = "", source_label = "", install_kind = "linux-cuda"
        )
        patterns = runtime_patterns_for_choice(choice)
        assert "lib*.so*" in patterns

    def test_linux_rocm_patterns(self):
        choice = AssetChoice(
            repo = "", tag = "", name = "", url = "", source_label = "", install_kind = "linux-rocm"
        )
        patterns = runtime_patterns_for_choice(choice)
        assert "lib*.so*" in patterns
        assert "llama-server" in patterns

    def test_windows_hip_patterns(self):
        choice = AssetChoice(
            repo = "",
            tag = "",
            name = "",
            url = "",
            source_label = "",
            install_kind = "windows-hip",
        )
        patterns = runtime_patterns_for_choice(choice)
        assert "llama-server.exe" in patterns
        assert "llama-quantize.exe" in patterns
        assert "*.dll" in patterns

    def test_macos_patterns(self):
        choice = AssetChoice(
            repo = "",
            tag = "",
            name = "",
            url = "",
            source_label = "",
            install_kind = "macos-arm64",
        )
        patterns = runtime_patterns_for_choice(choice)
        assert "lib*.dylib" in patterns

    def test_diffusion_visual_server_kept(self):
        for kind, name in (
            ("linux-cuda", "llama-diffusion-gemma-visual-server"),
            ("macos-arm64", "llama-diffusion-gemma-visual-server"),
            ("windows-cuda", "llama-diffusion-gemma-visual-server.exe"),
        ):
            choice = AssetChoice(
                repo = "", tag = "", name = "", url = "", source_label = "", install_kind = kind
            )
            assert name in runtime_patterns_for_choice(choice)

    def test_fit_params_kept_on_macos(self):
        for kind in ("macos-arm64", "macos-x64"):
            choice = AssetChoice(
                repo = "", tag = "", name = "", url = "", source_label = "", install_kind = kind
            )
            assert "llama-fit-params" in runtime_patterns_for_choice(choice)


class TestHostInfoRocm:
    def test_has_rocm_default_false(self):
        host = HostInfo(
            system = "Linux",
            machine = "x86_64",
            is_windows = False,
            is_linux = True,
            is_macos = False,
            is_x86_64 = True,
            is_arm64 = False,
            nvidia_smi = None,
            driver_cuda_version = None,
            compute_caps = [],
            visible_cuda_devices = None,
            has_physical_nvidia = False,
            has_usable_nvidia = False,
        )
        assert host.has_rocm is False

    def test_has_rocm_explicit_true(self):
        host = rocm_host()
        assert host.has_rocm is True

    def test_nvidia_host_no_rocm(self):
        host = nvidia_host()
        assert host.has_rocm is False
        assert host.has_usable_nvidia is True

    def test_detect_host_has_rocm_detection_logic(self):
        import inspect
        source = inspect.getsource(prebuilt_mod.detect_host)
        assert "rocminfo" in source or "amd-smi" in source

    def test_detect_host_windows_rocm_detection(self):
        import inspect
        source = inspect.getsource(prebuilt_mod.detect_host)
        assert "hipinfo" in source or "amd-smi" in source


class TestDetectRocmVersion:
    def test_no_rocm_returns_none(self, tmp_path):
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", return_value = None):
                result = _detect_rocm_version()
                assert result is None

    # which() is patched to None so a real ROCm install is not detected.
    def test_version_from_file(self, tmp_path):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("7.1.0-12345\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", return_value = None):
                result = _detect_rocm_version()
                assert result == (7, 1)

    def test_version_62(self, tmp_path):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("6.2.0\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", return_value = None):
                result = _detect_rocm_version()
                assert result == (6, 2)

    def test_hipconfig_fallback(self, tmp_path):
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = b"6.3.21234.2\n"
            with patch("shutil.which", return_value = "/usr/bin/hipconfig"):
                with patch("subprocess.run", return_value = mock_result):
                    result = _detect_rocm_version()
                    assert result == (6, 3)

    @_needs_exec_stub
    def test_dpkg_fallback_without_hipconfig(self, tmp_path):
        """Regression: a shadowing local re import raised UnboundLocalError."""
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(str(dpkg), "1:6.3.0-1")

        def which(cmd):
            return str(dpkg) if cmd == "dpkg-query" else None

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() == (6, 3)

    def test_empty_version_file(self, tmp_path):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", return_value = None):
                result = _detect_rocm_version()
                assert result is None

    def test_multiple_version_sources_highest_wins(self, tmp_path):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("5.7.0\n")

        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"6.4.0\n"

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", return_value = mock_result):
                    assert _detect_rocm_version() == (6, 4)

    @_needs_exec_stub
    def test_removed_dpkg_rocm_core_is_ignored(self, tmp_path):
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(
            str(dpkg),
            "1:7.0.0-1",
            "config-files",
        )

        def which(cmd):
            return str(dpkg) if cmd == "dpkg-query" else None

        with patch.dict(
            os.environ,
            {"ROCM_PATH": str(tmp_path / "nonexistent")},
        ):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() is None

    @_needs_exec_stub
    def test_debian_split_runtime_uses_installed_hsa_runtime(self, tmp_path):
        hipconfig = tmp_path / "hipconfig"
        hipconfig.write_text("#!/bin/sh\necho '5.7.31921-0'\n", encoding = "utf-8")
        hipconfig.chmod(0o755)
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(
            str(dpkg),
            "unused",
            packages = {"libhsa-runtime64-1": ("installed", "1:6.1.2-2")},
        )

        def which(cmd):
            if cmd == "hipconfig":
                return str(hipconfig)
            if cmd == "dpkg-query":
                return str(dpkg)
            return None

        with patch.dict(
            os.environ,
            {"ROCM_PATH": str(tmp_path / "nonexistent")},
        ):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() == (6, 1)

    @_needs_exec_stub
    def test_installed_rocm_core_outranks_the_distro_hsa_package(self, tmp_path):
        """HSA is emitted first and reads higher, so first-line or highest-wins picking fails here."""
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(
            str(dpkg),
            "unused",
            packages = {
                "libhsa-runtime64-1": ("installed", "6.4.3+dfsg-4"),
                "rocm-core": ("installed", "1:6.1.2-2"),
            },
        )

        def which(cmd):
            return str(dpkg) if cmd == "dpkg-query" else None

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() == (6, 1)

    @_needs_exec_stub
    def test_distro_hsa_package_does_not_manufacture_a_disagreement(self, capsys, tmp_path):
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(
            str(dpkg),
            "unused",
            packages = {
                "libhsa-runtime64-1": ("installed", "5.7.1-2build1"),
                "rocm-core": ("installed", "7.2.1.70201-81~24.04"),
            },
        )

        def which(cmd):
            return str(dpkg) if cmd == "dpkg-query" else None

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() == (7, 2)
        assert "ROCm version sources disagree" not in capsys.readouterr().err

    @_needs_exec_stub
    def test_removed_dpkg_hsa_runtime_is_ignored(self, tmp_path):
        dpkg = tmp_path / "dpkg-query"
        _write_dpkg_query_stub(
            str(dpkg),
            "unused",
            packages = {"libhsa-runtime64-1": ("config-files", "1:7.0.0-1")},
        )

        def which(cmd):
            return str(dpkg) if cmd == "dpkg-query" else None

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", side_effect = which):
                assert _detect_rocm_version() is None

    def test_disagreeing_sources_emit_one_warning(self, tmp_path, capsys):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("5.7.0\n", encoding = "utf-8")

        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        hipconfig = MagicMock(returncode = 0, stdout = b"6.1.0\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", return_value = hipconfig):
                    assert _detect_rocm_version() == (6, 1)
        stderr = capsys.readouterr().err
        assert stderr.count("ROCm version sources disagree") == 1
        assert "using the highest, rocm6.1" in stderr

    def test_rocm10_hip_715_is_not_a_disagreement(self, tmp_path, capsys):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("10.0.0-1\n", encoding = "utf-8")

        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        hipconfig = MagicMock(returncode = 0, stdout = b"7.15.26333-0000000\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", return_value = hipconfig):
                    assert _detect_rocm_version() == (10, 0)
        assert "ROCm version sources disagree" not in capsys.readouterr().err

    def test_hipconfig_alone_still_reads_on_rocm10(self, tmp_path):
        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        hipconfig = MagicMock(returncode = 0, stdout = b"7.15.26333-0000000\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", return_value = hipconfig):
                    assert _detect_rocm_version() == (7, 15)

    def test_agreeing_sources_emit_no_disagreement_warning(self, tmp_path, capsys):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("6.1.0\n", encoding = "utf-8")

        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        hipconfig = MagicMock(returncode = 0, stdout = b"6.1.0\n")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", return_value = hipconfig):
                    assert _detect_rocm_version() == (6, 1)
        assert "ROCm version sources disagree" not in capsys.readouterr().err

    def test_detection_is_memoized_so_the_warning_prints_once(self, tmp_path, capsys):
        """_ensure_rocm_torch() runs twice on Linux, so the sources must be probed once."""
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("5.7.0\n", encoding = "utf-8")
        calls = []

        def which(cmd):
            return "/usr/bin/hipconfig" if cmd == "hipconfig" else None

        def run(cmd, *a, **kw):
            calls.append(cmd)
            return MagicMock(returncode = 0, stdout = b"6.1.0\n")

        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", side_effect = which):
                with patch("subprocess.run", side_effect = run):
                    assert _detect_rocm_version() == (6, 1)
                    probes_after_first = len(calls)
                    assert _detect_rocm_version() == (6, 1)
                    assert (
                        len(calls) == probes_after_first
                    ), f"second call re-probed: {calls[probes_after_first:]}"
        assert capsys.readouterr().err.count("ROCm version sources disagree") == 1

    def test_memo_reset_reprobes(self, tmp_path):
        info_dir = tmp_path / ".info"
        info_dir.mkdir()
        (info_dir / "version").write_text("6.1.0\n", encoding = "utf-8")
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path)}):
            with patch("shutil.which", return_value = None):
                assert _detect_rocm_version() == (6, 1)
                (info_dir / "version").write_text("7.0.0\n", encoding = "utf-8")
                assert _detect_rocm_version() == (6, 1)
                stack_mod._invalidate_rocm_version_probe()
                assert _detect_rocm_version() == (7, 0)

    def test_hipconfig_multiline_output(self, tmp_path):
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = b"6.3.21234.2\nSome extra info\n"
            with patch("shutil.which", return_value = "/usr/bin/hipconfig"):
                with patch("subprocess.run", return_value = mock_result):
                    result = _detect_rocm_version()
                    assert result == (6, 3)

    def test_hipconfig_timeout(self, tmp_path):
        with patch.dict(os.environ, {"ROCM_PATH": str(tmp_path / "nonexistent")}):
            with patch("shutil.which", return_value = "/usr/bin/hipconfig"):
                with patch(
                    "subprocess.run",
                    side_effect = subprocess.TimeoutExpired("hipconfig", 5),
                ):
                    result = _detect_rocm_version()
                    assert result is None


def _named_arch_only():
    """Drops product-name inference, so tests never see the runner's board."""
    return (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower() or None


_real_bnb_provenance = stack_mod._installed_bnb_provenance


@pytest.fixture(autouse = True)
def _no_bnb_on_the_test_host(monkeypatch):
    """A bitsandbytes at the floor is kept, so the runner's own would decide the install tests."""
    monkeypatch.setattr(stack_mod, "_installed_bnb_provenance", lambda: None)


def _bnb_split(pip: MagicMock):
    """A pip_install stand-in that records bitsandbytes installs on pip.bnb, so pip sees only torch."""
    pip.bnb = MagicMock()

    def route(*args, **kwargs):
        return (pip.bnb if any("bitsandbytes" in str(a) for a in args) else pip)(*args, **kwargs)

    return route


def run_ensure_rocm_torch(
    probe: str = "",
    *,
    env = None,
    isdir = True,
    timeout = False,
    attrs = None,
    return_result = False,
    **stubs,
):
    """An empty probe means CPU torch, with no marker printed."""
    pip = MagicMock()
    pip_try = MagicMock(return_value = True)
    result = MagicMock(returncode = 0, stdout = (_MARK + probe + "\n") if probe else "\n")
    with contextlib.ExitStack() as stack:
        # Pin Linux x86_64: on macOS or aarch64 the repair is a no-op.
        stack.enter_context(patch("platform.machine", return_value = "x86_64"))
        for name, value in {"IS_WINDOWS": False, "IS_MACOS": False, **(attrs or {})}.items():
            stack.enter_context(patch.object(stack_mod, name, value))
        stack.enter_context(patch.object(stack_mod, "pip_install", _bnb_split(pip)))
        stack.enter_context(patch.object(stack_mod, "pip_install_try", pip_try))
        for name, value in {"_has_usable_nvidia_gpu": False, **stubs}.items():
            stack.enter_context(patch.object(stack_mod, name, return_value = value))
        if env is not None:
            stack.enter_context(patch.dict(os.environ, env, clear = False))
        stack.enter_context(patch("os.path.isdir", return_value = isdir))
        if timeout:
            stack.enter_context(
                patch("subprocess.run", side_effect = subprocess.TimeoutExpired("python", 30))
            )
        else:
            stack.enter_context(patch("subprocess.run", return_value = result))
        repair_ok = _ensure_rocm_torch()
    return (pip, pip_try, repair_ok) if return_result else (pip, pip_try)


class TestEnsureRocmTorch:
    @pytest.fixture(autouse = True)
    def _isolate_host(self, monkeypatch):
        """No case may inherit the host GPU."""
        for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_mask, raising = False)
        with (
            patch.object(stack_mod, "_kfd_gfx_targets", return_value = []),
            patch.object(stack_mod, "_infer_linux_amd_gfx_arch", _named_arch_only),
        ):
            yield

    # On a real Strix host live /proc/cpuinfo would take the inferred-install path.
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_infer_linux_amd_gfx_arch", return_value = None)
    def test_no_rocm_skips(self, mock_infer, mock_nvidia, mock_pip):
        # Pinned so a real AMD host's WMI fallback cannot defeat the premise.
        with patch.object(stack_mod, "_detect_windows_gfx_arch", return_value = None):
            with patch("os.path.isdir", return_value = False):
                with patch("shutil.which", return_value = None):
                    _ensure_rocm_torch()
        mock_pip.assert_not_called()

    def test_inferred_gfx_without_rocm_runtime_installs_amd_index(self):
        """Strix Halo without /dev/kfd must still get AMD gfx1151 wheels (unslothai#7301)."""
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+cpu||",
            _has_rocm_gpu = False,
            _infer_linux_amd_gfx_arch = "gfx1151",
            _detect_rocm_version = None,
        )
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1151" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    def test_inferred_gfx_not_overwritten_when_rocm_userland_readable(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+cpu||",
            _has_rocm_gpu = False,
            _infer_linux_amd_gfx_arch = "gfx1151",
            _detect_amd_gfx_codes = [],
            _detect_rocm_version = (7, 1),
        )
        assert mock_pip.call_count == 1, mock_pip.call_args_list
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1151" in torch_call
        assert "rocm7.1" not in torch_call
        assert "download.pytorch.org" not in torch_call

    def test_inference_yields_to_runtime_visible_gpu(self):
        mock_pip, mock_pip_try = run_ensure_rocm_torch(
            "2.10.0+cpu||",
            _has_rocm_gpu = True,
            _infer_linux_amd_gfx_arch = "gfx1151",
            _detect_amd_gfx_codes = ["gfx1100"],
            _detect_rocm_version = (7, 1),
        )
        all_calls = str(mock_pip.call_args_list) + str(mock_pip_try.call_args_list)
        assert "gfx1151" not in all_calls, all_calls
        assert "rocm7.1" in all_calls, all_calls

    def test_gfx_override_installs_despite_visible_rocm(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+cpu||",
            env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151"},
            _has_rocm_gpu = True,
            _detect_amd_gfx_codes = [],
            _detect_rocm_version = None,
        )
        assert mock_pip.call_count == 1, mock_pip.call_args_list
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1151" in torch_call
        assert "download.pytorch.org" not in torch_call

    def test_cuda_torch_on_amd_host_reinstalls(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+cu126||", _has_rocm_gpu = True, _detect_rocm_version = (7, 1)
        )
        assert mock_pip.call_count == 1
        assert "rocm7.1" in str(mock_pip.call_args_list[0])

    @staticmethod
    def _windows_repair(
        installed_family,
        gfx = "gfx1200",
        dists = (),
    ):
        probe = MagicMock(returncode = 0, stdout = _MARK + "2.10.0+rocm7.1|7.1|\n")
        pip_try = MagicMock(return_value = True)
        from importlib.metadata import PackageNotFoundError
        from types import SimpleNamespace

        packages = {d.metadata["Name"].lower().replace("_", "-"): d for d in dists}
        for package in ("torch", "torchvision"):
            packages[package] = SimpleNamespace(
                metadata = {"Name": package},
                requires = [f'amd-{package}-device-{gfx}==2.11.0; extra == "device-{gfx}"'],
            )

        def distribution(name):
            if name not in packages:
                raise PackageNotFoundError(name)
            return packages[name]

        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("UNSLOTH_ROCM_TORCH_INSTALLED", None)
            with (
                patch.object(stack_mod, "IS_WINDOWS", True),
                patch.object(stack_mod, "IS_MACOS", False),
                patch.object(stack_mod, "_TORCH_BACKEND", ""),
                patch.object(stack_mod, "_explicit_rocm_torch_index_url", return_value = None),
                patch.object(
                    stack_mod, "_explicit_unknown_family_torch_index_url", return_value = None
                ),
                patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False),
                patch.object(stack_mod, "_detect_windows_gfx_arch", return_value = gfx),
                patch.object(
                    stack_mod, "_installed_rocm_wheel_family", return_value = installed_family
                ),
                patch.object(stack_mod, "_install_bnb_windows_rocm", return_value = True),
                patch.object(stack_mod, "pip_install_try", pip_try),
                patch("subprocess.run", return_value = probe),
                patch("importlib.metadata.distributions", return_value = list(dists)),
                patch("importlib.metadata.distribution", side_effect = distribution),
            ):
                _ensure_rocm_torch()
        return pip_try

    def test_wheel_family_change_forces_a_reinstall(self):
        # torch.version.hip only says 'ROCm', so it cannot tell wheel families apart (#7776).
        pip_try = self._windows_repair("gfx103x-all")
        assert pip_try.call_count == 1
        assert "torch[device-gfx1200]" in str(pip_try.call_args)
        assert "whl-multi-arch" in str(pip_try.call_args)

    def test_matching_wheel_family_is_left_alone(self):
        assert self._windows_repair("gfx103x-all", gfx = "gfx1033").call_count == 0

    def test_unknown_wheel_family_is_left_alone(self):
        # Older wheels predate the split runtime; guessing forces a multi-GB reinstall per update.
        assert self._windows_repair(None, gfx = "gfx1033").call_count == 0

    def test_swapped_card_on_a_multiarch_install_gets_its_device_pack(self):
        dists = self._dists("amd-torch-device-gfx1151", "amd_torchvision_device_gfx1151")
        pip_try = self._windows_repair(None, gfx = "gfx1200", dists = dists)
        assert pip_try.call_count == 1
        assert "torch[device-gfx1200]" in str(pip_try.call_args)
        assert "torchvision[device-gfx1200]" in str(pip_try.call_args)

    def test_multiarch_install_with_this_cards_packs_is_left_alone(self):
        dists = self._dists("amd-torch-device-gfx1200", "amd-torchvision-device-gfx1200")
        assert self._windows_repair(None, gfx = "gfx1200", dists = dists).call_count == 0

    def test_multiarch_install_without_the_torchvision_pack_is_repaired(self):
        dists = self._dists("amd-torch-device-gfx1200")
        assert self._windows_repair(None, gfx = "gfx1200", dists = dists).call_count == 1

    @staticmethod
    def _dists(*names):
        out = []
        for n in names:
            d = MagicMock()
            d.metadata = {"Name": n}
            d.version = "2.11.0"
            d.requires = []
            out.append(d)
        return out

    def test_installed_wheel_family_reads_the_rocm_metapackage(self):
        reqs = [
            "rocm-sdk-core==7.13.0",
            'rocm-sdk-libraries-gfx120X-all==7.13.0; extra == "libraries"',
        ]
        with patch("importlib.metadata.requires", return_value = reqs):
            assert stack_mod._installed_rocm_wheel_family() == "gfx120x-all"

    def test_orphaned_runtime_does_not_masquerade_as_the_active_family(self):
        # pip never uninstalls the old rocm-sdk-libraries-<family>, so orphans stay on disk.
        reqs = ['rocm-sdk-libraries-gfx120X-all==7.13.0; extra == "libraries"']
        dists = self._dists("rocm_sdk_libraries_gfx103X-all", "rocm_sdk_libraries_gfx120X-all")
        with patch("importlib.metadata.requires", return_value = reqs):
            with patch("importlib.metadata.distributions", return_value = dists):
                assert stack_mod._installed_rocm_wheel_family() == "gfx120x-all"

    def test_two_runtimes_without_a_metapackage_are_unknowable(self):
        dists = self._dists("rocm_sdk_libraries_gfx103X-all", "rocm_sdk_libraries_gfx120X-all")
        with patch("importlib.metadata.requires", return_value = None):
            with patch("importlib.metadata.distributions", return_value = dists):
                assert stack_mod._installed_rocm_wheel_family() is None

    def test_single_runtime_without_a_metapackage_still_reads(self):
        dists = self._dists("rocm_sdk_libraries_gfx1151")
        with patch("importlib.metadata.requires", return_value = None):
            with patch("importlib.metadata.distributions", return_value = dists):
                assert stack_mod._installed_rocm_wheel_family() == "gfx1151"
        with patch("importlib.metadata.requires", return_value = None):
            with patch("importlib.metadata.distributions", return_value = []):
                assert stack_mod._installed_rocm_wheel_family() is None

    def test_switched_host_does_not_reinstall_on_every_update(self):
        dists = self._dists(
            "rocm_sdk_libraries_gfx103X-all",
            "rocm_sdk_libraries_gfx120X-all",
            "amd-torch-device-gfx1200",
            "amd-torchvision-device-gfx1200",
        )
        assert self._windows_repair("gfx103x-all", dists = dists).call_count == 0

    def test_a_per_family_install_on_a_multiarch_arch_migrates_once(self):
        pip_try = self._windows_repair("gfx120x-all")
        assert pip_try.call_count == 1
        assert "torchvision[device-gfx1200]" in str(pip_try.call_args)

    def test_torch_already_has_hip_skips(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+rocm7.1|7.1.12345|",
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 1),
        )
        mock_pip.assert_not_called()

    def test_cpu_torch_probe_line_not_read_as_hip(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.10.0+cpu||", _has_rocm_gpu = True, _detect_rocm_version = (7, 1)
        )
        assert mock_pip.call_count == 1
        assert "rocm7.1" in str(mock_pip.call_args_list[0])

    def test_cpu_torch_gets_rocm_reinstall(self):
        mock_pip, mock_pip_try = run_ensure_rocm_torch(
            _has_rocm_gpu = True, _detect_rocm_version = (7, 1)
        )
        assert mock_pip.call_count == 1
        assert "rocm7.1" in str(mock_pip.call_args_list[0])
        # bnb comes from PyPI: continuous-release_main is rebuilt under fixed names.
        assert stack_mod._BNB_ROCM_PYPI_FALLBACK in mock_pip.bnb.call_args.args

    def test_rocm_63_selects_correct_tag(self):
        """The bnb-compatible floor needs the arch declared as non-gfx906."""
        mock_pip, _ = run_ensure_rocm_torch(
            _has_rocm_gpu = True,
            _detect_rocm_version = (6, 3),
            _detect_amd_gfx_codes = ["gfx1100"],
            _infer_linux_amd_gfx_arch = None,
        )
        torch_call = mock_pip.call_args_list[0]
        assert "rocm6.4" in str(torch_call)

    def test_query_pytorch_mirror_skips_the_generic_rocm_pin(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_TORCH_INDEX_URL", raising = False)
        monkeypatch.delenv("UNSLOTH_TORCH_INDEX_FAMILY", raising = False)
        attrs = {"_TORCH_BACKEND": "", "_PYTORCH_WHL_BASE": "https://mirror.example/whl?token=abc"}
        mock_pip, _, repair_ok = run_ensure_rocm_torch(
            _has_rocm_gpu = True,
            _detect_rocm_version = (6, 3),
            attrs = attrs,
            return_result = True,
        )
        mock_pip.assert_not_called()
        assert repair_ok is False

        monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "rocm6.3")
        _, _, repair_ok = run_ensure_rocm_torch(
            _detect_rocm_version = (6, 3), attrs = attrs, return_result = True
        )
        assert repair_ok is False

    def test_old_rocm_skips(self):
        mock_pip, _ = run_ensure_rocm_torch(_has_rocm_gpu = True, _detect_rocm_version = (5, 0))
        mock_pip.assert_not_called()

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_infer_linux_amd_gfx_arch", return_value = None)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = None)
    @patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = None)
    @patch.object(stack_mod, "_torch_requires_rocm_sdk", return_value = False)
    def test_version_unreadable_prints_warning(
        self,
        _mock_owns_sdk,
        _mock_family,
        mock_ver,
        mock_infer,
        mock_gpu,
        mock_nvidia,
        mock_pip,
        mock_machine,
        capsys,
    ):
        with patch("os.path.isdir", return_value = True):
            _ensure_rocm_torch()
        mock_pip.assert_not_called()
        captured = capsys.readouterr()
        assert "unreadable" in captured.out

    def test_rocm_72_selects_72_tag(self):
        mock_pip, _ = run_ensure_rocm_torch(_has_rocm_gpu = True, _detect_rocm_version = (7, 2))
        torch_call = mock_pip.call_args_list[0]
        assert "rocm7.2" in str(torch_call)

    def test_rocm_714_strix_routes_to_amd_arch_index(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.11.0+rocm7.2|7.14.60850|",
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 14),
            _detect_amd_gfx_codes = ["gfx1150"],
        )
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1150" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    @pytest.mark.parametrize("gfx", ("gfx1200", "gfx1201"))
    def test_rocm_714_rdna4_routes_to_amd_arch_index(self, gfx):
        mock_pip, _ = run_ensure_rocm_torch(
            "2.11.0+rocm7.2|7.14.60850|",
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 14),
            _detect_amd_gfx_codes = [gfx],
        )
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm/whl-multi-arch/" in torch_call
        assert "torch[device-gfx1200,device-gfx1201]>=2.11.0,<2.12.0" in torch_call

    def test_rocm_714_rdna3_stays_on_generic_cap(self):
        mock_pip, _ = run_ensure_rocm_torch(
            "",
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 14),
            _detect_amd_gfx_codes = ["gfx1100"],
        )
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm7.2" in torch_call
        assert "repo.amd.com" not in torch_call

    @pytest.mark.parametrize(
        ("gfx", "pending"), (("gfx1201", True), ("gfx1200", True), ("gfx1100", False))
    )
    def test_rdna4_generic_wheel_is_a_pending_reroute(self, gfx, pending, monkeypatch):
        monkeypatch.setattr(stack_mod, "_installed_rocm_wheel_family", lambda: None)
        got = stack_mod._rocm_compat_reroute_pending(gfx, (7, 14), "2.11.0+rocm7.2")
        assert bool(got) is pending

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 14))
    @patch.object(
        stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1100", "gfx1100", "gfx1151"]
    )
    def test_mask_indexes_devices_not_deduplicated_arches(
        self, mock_gfx, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        # The mask names an ordinal; a deduplicated arch list reads index 1 as the Strix.
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.11.0+rocm7.2|7.14.60850|\n"
        buf = io.StringIO()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}, clear = False):
            for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                os.environ.pop(_v, None)
            with contextlib.redirect_stdout(buf):
                with patch("os.path.isdir", return_value = True):
                    with patch("subprocess.run", return_value = mock_probe):
                        _ensure_rocm_torch()
        calls = str(mock_pip.call_args_list) + str(mock_pip_try.call_args_list)
        assert "gfx1151" not in calls
        assert "selects another runtime target (gfx1100)" in buf.getvalue()

    # _already_on_amd_arch_leaf reads this interpreter's metadata, so mock it.
    @patch.object(stack_mod, "_installed_rocm_wheel_family", lambda: None)
    @patch.object(stack_mod, "_torch_requires_rocm_sdk", lambda: False)
    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 14))
    @patch.object(
        stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1100", "gfx1100", "gfx1151"]
    )
    def test_mask_naming_the_strix_device_still_reroutes(
        self, mock_gfx, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.11.0+rocm7.2|7.14.60850|\n"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear = False):
            for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                os.environ.pop(_v, None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    _ensure_rocm_torch()
        calls = str(mock_pip.call_args_list) + str(mock_pip_try.call_args_list)
        assert "gfx1151" in calls

    # rocminfo repeats the gfx token per agent, so a flat findall miscounts GPUs.
    _ROCMINFO = """
*******
Agent 1
*******
  Name:                    AMD Ryzen 9 7950X
  Marketing Name:          AMD Ryzen 9 7950X
*******
Agent 2
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  ISA Info:
    ISA 1
      Name:                amdgcn-amd-amdhsa--gfx1100
*******
Agent 3
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  ISA Info:
    ISA 1
      Name:                amdgcn-amd-amdhsa--gfx1100
*******
Agent 4
*******
  Name:                    gfx1151
  Marketing Name:          AMD Radeon 8060S
  ISA Info:
    ISA 1
      Name:                amdgcn-amd-amdhsa--gfx1151
"""

    @staticmethod
    def _probe_gfx(out, dedup):
        which = lambda n: "/usr/bin/rocminfo" if n == "rocminfo" else None  # noqa: E731
        with patch("shutil.which", side_effect = which):
            with patch("subprocess.run", return_value = MagicMock(returncode = 0, stdout = out)):
                return stack_mod._detect_amd_gfx_codes(dedup = dedup)

    def test_gfx_probe_returns_one_entry_per_agent_not_per_token(self):
        assert self._probe_gfx(self._ROCMINFO, False) == ["gfx1100", "gfx1100", "gfx1151"]
        assert self._probe_gfx(self._ROCMINFO, True) == ["gfx1100", "gfx1151"]

    def test_gfx_probe_falls_back_for_flat_output(self):
        # amd-smi and test stubs emit no agent headers.
        flat = "Name: gfx1100\nName: gfx1100\nName: gfx1151\n"
        assert self._probe_gfx(flat, False) == ["gfx1100", "gfx1151"]
        assert self._probe_gfx(flat, True) == ["gfx1100", "gfx1151"]

    _AMD_SMI_ASIC = """GPU: 0
    ASIC:
        MARKET_NAME: Radeon RX 7900 XTX
        TARGET_GRAPHICS_VERSION: gfx1100
GPU: 1
    ASIC:
        MARKET_NAME: Radeon RX 7900 XTX
        TARGET_GRAPHICS_VERSION: gfx1100
GPU: 2
    ASIC:
        MARKET_NAME: Radeon RX 9060
        TARGET_GRAPHICS_VERSION: gfx1200
"""

    @staticmethod
    def _probe_gfx_amd_smi(out, dedup):
        which = lambda n: "/usr/bin/amd-smi" if n == "amd-smi" else None  # noqa: E731
        with patch("shutil.which", side_effect = which):
            with patch.object(stack_mod, "_amd_smi_allowed", return_value = True):
                with patch("subprocess.run", return_value = MagicMock(returncode = 0, stdout = out)):
                    return stack_mod._detect_amd_gfx_codes(dedup = dedup)

    def test_gfx_probe_splits_amd_smi_gpu_headers(self):
        assert self._probe_gfx_amd_smi(self._AMD_SMI_ASIC, False) == [
            "gfx1100",
            "gfx1100",
            "gfx1200",
        ]
        assert self._probe_gfx_amd_smi(self._AMD_SMI_ASIC, True) == ["gfx1100", "gfx1200"]

    def test_gfx_probe_splits_amd_smi_bracket_headers(self):
        bracket = "GPU[0]  : gfx1100\nGPU[1]  : gfx1100\nGPU[2]  : gfx1200\n"
        assert self._probe_gfx_amd_smi(bracket, False) == ["gfx1100", "gfx1100", "gfx1200"]

    def test_gfx_probe_records_which_tool_answered(self):
        # Only rocminfo is mask-filtered, and only by ROCR, so the reroute needs this.
        self._probe_gfx(self._ROCMINFO, False)
        assert stack_mod._LAST_AMD_GFX_PROBE == "rocminfo"

    def test_first_set_visible_mask_is_first_set_wins(self):
        with patch.dict(os.environ, {}, clear = False):
            for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                os.environ.pop(_v, None)
            assert stack_mod._first_set_visible_mask() is None
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            assert stack_mod._first_set_visible_mask() == "CUDA_VISIBLE_DEVICES"
            os.environ["ROCR_VISIBLE_DEVICES"] = ""
            assert stack_mod._first_set_visible_mask() == "ROCR_VISIBLE_DEVICES"
            os.environ["HIP_VISIBLE_DEVICES"] = "0"
            assert stack_mod._first_set_visible_mask() == "HIP_VISIBLE_DEVICES"

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (6, 4))
    def test_explicit_gfx_index_honored_and_skips_strix_reroute(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = "\n"  # cpu torch -> reinstall
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx1151"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1151"]):
                        _ensure_rocm_torch()
        torch_calls = [c for c in mock_pip.call_args_list if "bitsandbytes" not in str(c)]
        assert len(torch_calls) == 1
        torch_call = str(torch_calls[0])
        assert "gfx1151" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    # The pin is compared against THIS interpreter's `rocm` meta-package first, so stub it.
    @patch.object(stack_mod, "_installed_rocm_wheel_family", lambda: None)
    def test_rocm_pin_family_mismatch_helper(self):
        f = stack_mod._rocm_pin_family_mismatch
        base = "https://download.pytorch.org/whl"
        amd = "https://repo.amd.com/rocm/whl"
        assert f(f"{base}/rocm7.2", "2.11.0+rocm7.2") is False
        assert f(f"{base}/rocm7.2", "2.10.0+rocm6.4") is True
        assert f(f"{base}/rocm6.4", "2.10.0+rocm6.4") is False
        assert f(f"{base}/rocm7.2", "2.12.0+rocm7.2") is True
        assert f(f"{base}/rocm7.2", "2.13.0+rocm7.2") is True
        assert f(f"{base}/rocm7.2", "2.11.5+rocm7.2") is False
        # An unknown newer rocm is not floored to 2.11.
        assert f(f"{base}/rocm8.0", "2.12.0+rocm8.0") is False
        assert f(f"{amd}/gfx1151", "2.10.0+rocm6.4") is True
        assert f(f"{amd}/gfx1151", "2.11.0+rocm7.13.0") is False
        assert f(f"{base}/rocm7.2", "2.10.0") is True
        assert f(f"{base}/rocm7.2", "2.11.0") is True
        assert f(f"{base}/rocm6.4", "2.10.0") is True
        # A 2.11 gfx pin wants AMD's three-part per-arch wheel, not the generic two-part one.
        assert f(f"{amd}/gfx1151", "2.11.0+rocm7.2") is True
        assert f(f"{amd}/gfx120X-all", "2.11.0+rocm7.2") is True
        assert f(f"{amd}/gfx120X-all", "2.11.0+rocm7.13.0") is False
        assert f(f"{amd}/gfx1150", "2.11.0+rocm7.13.0") is False
        assert f(f"{amd}/gfx90a", "2.10.0+rocm6.3") is False
        assert f(f"{amd}/gfx908", "2.10.0+rocm7.0") is False
        assert f(f"{amd}/gfx90a", "2.11.0+rocm7.2") is True
        # gfx103X-all and gfx110X-all are floored at torch 2.11.
        assert f(f"{amd}/gfx103X-all", "2.10.0+rocm7.13.0") is True
        assert f(f"{amd}/gfx110X-all", "2.10.0+rocm6.4") is True
        assert f(f"{amd}/gfx103X-all", "2.11.0+rocm7.13.0") is False
        assert f(f"{amd}/gfx110X-all", "2.11.0+rocm7.13.0") is False
        assert f(f"{amd}/gfx908", "2.10.0") is True
        assert f(f"{amd}/gfx90a", "2.10.0") is True
        assert f(f"{base}/rocm7", "2.10.0+rocm6.4") is True
        assert f(f"{base}/rocm7", "2.11.0+rocm7.2") is False
        assert f(f"{base}/rocm7", "2.11.0+rocm7.13.0") is False
        assert f(f"{base}/rocm7", "2.10.0") is True
        assert f(f"{base}/rocm7", "2.10.0+rocm") is False

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 2))
    def test_rocm_pin_mismatch_over_installed_rocm_reinstalls(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.10.0+rocm6.4|6.4.12345|\n"
        env = {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm7.2"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_URL", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    _ensure_rocm_torch()
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm7.2" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (6, 4))
    def test_gfx_pin_over_installed_pre211_rocm_reinstalls(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.10.0+rocm6.4|6.4.12345|\n"
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx1151"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1151"]):
                        _ensure_rocm_torch()
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1151" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 2))
    def test_rocm_pin_matches_installed_no_torch_reinstall(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.11.0+rocm7.2|7.2.12345|\n"
        env = {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm7.2"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_URL", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    _ensure_rocm_torch()
        for _call in mock_pip.call_args_list:
            _args = [str(a) for a in _call.args]
            if "--index-url" in _args:
                _url = _args[_args.index("--index-url") + 1]
                assert "rocm7.2" not in _url or "torch" not in " ".join(
                    _args
                ), "torch must not be reinstalled when the pin already matches"
        assert not any(
            any(str(a).startswith("torch") for a in _c.args) for _c in mock_pip.call_args_list
        )

    # Staleness is judged against the installed family first, so stub it.
    @patch.object(stack_mod, "_installed_rocm_wheel_family", lambda: None)
    @patch.object(stack_mod, "_torch_requires_rocm_sdk", lambda: False)
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (6, 4))
    def test_non211_gfx_pin_over_210_rocm_no_reinstall(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.10.0+rocm6.4|6.4.12345|\n"
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx90a"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    _ensure_rocm_torch()
        assert not any(
            any(str(a).startswith("torch") for a in _c.args) for _c in mock_pip.call_args_list
        )

    @patch.object(stack_mod, "IS_MACOS", False)
    @patch("platform.machine", return_value = "x86_64")
    @patch.object(stack_mod, "IS_WINDOWS", False)
    @patch.object(stack_mod, "pip_install_try", return_value = True)
    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 2))
    def test_gfx_pin_over_generic_rocm211_reinstalls(
        self, mock_ver, mock_gpu, mock_nvidia, mock_pip, mock_pip_try, mock_machine
    ):
        mock_probe = MagicMock()
        mock_probe.returncode = 0
        mock_probe.stdout = _MARK + "2.11.0+rocm7.2|7.2.12345|\n"
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx1151"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
            with patch("os.path.isdir", return_value = True):
                with patch("subprocess.run", return_value = mock_probe):
                    # The gfx probe may run for the bnb-skip flag; Strix must not reroute the pin.
                    with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1151"]):
                        _ensure_rocm_torch()
        torch_call = str(mock_pip.call_args_list[0])
        assert "gfx1151" in torch_call
        assert "torch>=2.11.0,<2.12.0" in torch_call

    def test_radeon_url_not_classified_as_pip_rocm_family(self):
        """A repo.radeon.com find-links leaf starts with "rocm" but is not a pip index family."""
        leaf_f = stack_mod._is_pip_rocm_family_leaf
        assert leaf_f("rocm7.2") is True
        assert leaf_f("rocm6.4") is True
        assert leaf_f("gfx120x-all") is True
        assert leaf_f("gfx1151") is True
        assert leaf_f("rocm7") is True
        assert leaf_f("rocm-rel-7.2.1") is False
        assert leaf_f("simple") is False
        assert leaf_f("current") is False
        assert leaf_f("cpu") is False
        assert leaf_f("cu128") is False
        # A rocm<digit>-SUFFIX private mirror is a custom pin, so match the family EXACTLY.
        assert leaf_f("rocm7.2-private") is False
        assert leaf_f("rocm7-current") is False
        assert leaf_f("rocm7.2.1") is False

        radeon = "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1"
        pip_rocm = "https://download.pytorch.org/whl/rocm7.2"
        amd_gfx = "https://repo.amd.com/rocm/whl/gfx120X-all"

        def _classify(url, fn):
            with patch.dict(stack_mod.os.environ, {"UNSLOTH_TORCH_INDEX_URL": url}, clear = False):
                stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
                return fn()

        rocm_fn = stack_mod._explicit_rocm_torch_index_url
        unk_fn = stack_mod._explicit_unknown_family_torch_index_url
        assert _classify(pip_rocm, rocm_fn) == pip_rocm
        assert _classify(amd_gfx, rocm_fn) == amd_gfx
        assert _classify(pip_rocm, unk_fn) is None
        assert _classify(amd_gfx, unk_fn) is None
        assert _classify(radeon, rocm_fn) is None
        assert _classify(radeon, unk_fn) == radeon

        suffixed = "https://co.internal/whl/rocm7.2-private"
        assert _classify(suffixed, rocm_fn) is None
        assert _classify(suffixed, unk_fn) == suffixed

    @patch.object(stack_mod, "pip_install")
    def test_ensure_cpu_torch_broken_probe_reinstalls(self, mock_pip):
        mock_probe = MagicMock()
        mock_probe.returncode = 1
        mock_probe.stdout = ""
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://mirror.local/cpu"}
        with patch.dict(stack_mod.os.environ, env, clear = False):
            stack_mod.os.environ.pop("UNSLOTH_TORCH_INDEX_FAMILY", None)
            with patch("subprocess.run", return_value = mock_probe):
                with patch.object(stack_mod, "NO_TORCH", False):
                    stack_mod._ensure_cpu_torch()
        assert mock_pip.call_count == 1
        assert "https://mirror.local/cpu" in str(mock_pip.call_args)

    def test_probe_timeout_triggers_reinstall(self):
        mock_pip, mock_pip_try = run_ensure_rocm_torch(
            timeout = True, _has_rocm_gpu = True, _detect_rocm_version = (7, 1)
        )
        assert mock_pip.call_count == 1
        assert "rocm7.1" in str(mock_pip.call_args_list[0])
        assert stack_mod._BNB_ROCM_PYPI_FALLBACK in mock_pip.bnb.call_args.args

    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False)
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = False)
    @patch.object(stack_mod, "_infer_linux_amd_gfx_arch", return_value = None)
    def test_no_gpu_with_rocm_tools_skips(self, mock_infer, mock_gpu, mock_nvidia, mock_pip):
        # Pin to None so a real AMD host's WMI fallback cannot defeat the premise.
        with patch.object(stack_mod, "_detect_windows_gfx_arch", return_value = None):
            with patch("os.path.isdir", return_value = True):
                _ensure_rocm_torch()
        mock_pip.assert_not_called()

    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = True)
    def test_torch_backend_cuda_env_skips_entirely(self, mock_nvidia, mock_gpu, mock_pip):
        with patch.dict(os.environ, {"UNSLOTH_TORCH_BACKEND": "cuda"}):
            with patch.object(stack_mod, "_TORCH_BACKEND", "cuda"):
                _ensure_rocm_torch()
        mock_pip.assert_not_called()

    @patch.object(stack_mod, "pip_install")
    @patch.object(stack_mod, "_has_rocm_gpu", return_value = True)
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = True)
    def test_torch_backend_cpu_env_skips_entirely(self, mock_nvidia, mock_gpu, mock_pip):
        with patch.dict(os.environ, {"UNSLOTH_TORCH_BACKEND": "cpu"}):
            with patch.object(stack_mod, "_TORCH_BACKEND", "cpu"):
                _ensure_rocm_torch()
        mock_pip.assert_not_called()


# Generic wheels after rocm6.3 lack gfx906 code objects; torch must come from rocm6.3.


class TestGfx906LegacyReroute:
    @pytest.fixture(autouse = True)
    def _isolate_host(self, monkeypatch):
        for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_mask, raising = False)
        with (
            patch.object(stack_mod, "_kfd_gfx_targets", return_value = []),
            patch.object(stack_mod, "_infer_linux_amd_gfx_arch", _named_arch_only),
            # On the gfx1151 runner an unpatched read finds a real per-arch wheel in the venv.
            patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = None),
            patch.object(stack_mod, "_torch_requires_rocm_sdk", return_value = False),
        ):
            yield

    @staticmethod
    def _gfx906_reroute_block(source: str) -> str:
        start = source.find("MI50 / Radeon VII (gfx906")
        assert start >= 0, "gfx906 reroute block not found in install.sh"
        end = source.find("\n        ;;", start)
        assert end >= 0, "end of gfx906 case arm not found"
        return source[start:end]

    @staticmethod
    def _reroute(gfx_codes, *, probe = ""):
        return run_ensure_rocm_torch(
            probe,
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 2),
            _detect_amd_gfx_codes = gfx_codes,
        )

    def test_gfx906_needs_legacy_index_floor(self):
        f = stack_mod._gfx906_needs_legacy_index
        assert f((6, 3)) is False
        assert f((6, 0)) is False
        assert f((5, 0)) is False
        assert f((6, 4)) is True
        assert f((7, 2)) is True
        assert f((7, 14)) is True

    def test_runtime_target_is_gfx906_selection(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx906"]):
            assert stack_mod._runtime_target_is_gfx906() is True
        # De-dup loses ordinals, so never downgrade a non-gfx906 selection on a mixed host.
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx906", "gfx1100"]):
            assert stack_mod._runtime_target_is_gfx906() is False
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = []):
            assert stack_mod._runtime_target_is_gfx906() is False
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx906")
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = []):
            assert stack_mod._runtime_target_is_gfx906() is True
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1100")
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx906"]):
            assert stack_mod._runtime_target_is_gfx906() is False
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx906:sramecc-:xnack-")
        with patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = []):
            assert stack_mod._runtime_target_is_gfx906() is True

    def test_gfx906_on_rocm72_routes_to_rocm63(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        mock_pip, mock_pip_try = self._reroute(["gfx906"])
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm6.3" in torch_call
        assert "rocm7.2" not in torch_call
        # The rocm6.3 index has torch <= 2.9.x, so the 2.11 floor cannot apply.
        assert "torch>=2.4,<2.11.0" in torch_call
        # gfx906 has no prebuilt bnb -- the generic wheel must not be installed.
        assert not any("bitsandbytes" in str(c).lower() for c in mock_pip_try.call_args_list)

    def test_query_pytorch_mirror_skips_the_gfx906_legacy_pin(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_TORCH_INDEX_URL", raising = False)
        monkeypatch.delenv("UNSLOTH_TORCH_INDEX_FAMILY", raising = False)
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        mock_pip, mock_pip_try, repair_ok = run_ensure_rocm_torch(
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 2),
            _detect_amd_gfx_codes = ["gfx906"],
            attrs = {
                "_TORCH_BACKEND": "",
                "_PYTORCH_WHL_BASE": "https://mirror.example/whl?token=abc",
            },
            return_result = True,
        )
        mock_pip.assert_not_called()
        mock_pip_try.assert_not_called()
        assert repair_ok is False

    def test_gfx906_repairs_existing_rocm72_torch(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        mock_pip, mock_pip_try = self._reroute(["gfx906"], probe = "2.11.0+rocm7.2|7.2.12345|")
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm6.3" in torch_call
        assert "torch>=2.4,<2.11.0" in torch_call

    def test_gfx906_already_on_rocm63_left_alone(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        mock_pip, mock_pip_try = self._reroute(["gfx906"], probe = "2.7.0+rocm6.3|6.3.42131|")
        mock_pip.assert_not_called()
        mock_pip_try.assert_not_called()

    def test_mixed_host_gfx906_not_sole_arch_skips_reroute(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        mock_pip, _ = self._reroute(["gfx1100", "gfx906"])
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm7.2" in torch_call
        assert "rocm6.3" not in torch_call

    def test_gfx906_env_override_forces_reroute(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx906")
        mock_pip, _ = self._reroute([])
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm6.3" in torch_call
        assert "rocm7.2" not in torch_call

    def test_gfx906_bnb_skipped_even_when_index_pinned(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx906")
        monkeypatch.setenv("UNSLOTH_TORCH_INDEX_URL", "https://download.pytorch.org/whl/rocm6.3")
        mock_pip, mock_pip_try = self._reroute(["gfx906"])
        assert any("rocm6.3" in str(c) for c in mock_pip.call_args_list)
        assert not any("bitsandbytes" in str(c).lower() for c in mock_pip_try.call_args_list)

    def test_gfx906_override_wins_over_strix_probe(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx906")
        mock_pip, mock_pip_try = self._reroute(["gfx1151", "gfx906"])
        torch_call = str(mock_pip.call_args_list[0])
        assert "rocm6.3" in torch_call
        assert "gfx1151" not in torch_call
        assert not any("bitsandbytes" in str(c).lower() for c in mock_pip_try.call_args_list)

    def test_gfx906_bnb_skipped_on_pinned_index_without_env_override(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        monkeypatch.setenv("UNSLOTH_TORCH_INDEX_URL", "https://download.pytorch.org/whl/rocm6.3")
        mock_pip, mock_pip_try = self._reroute(["gfx906"])
        assert any("rocm6.3" in str(c) for c in mock_pip.call_args_list)
        assert not any("bitsandbytes" in str(c).lower() for c in mock_pip_try.call_args_list)

    def test_install_sh_gfx906_env_suppresses_strix(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        assert 'if [ "$_gfx906_env" != "gfx906" ]; then' in source

    def test_install_sh_gfx906_normalizes_override_and_clears_radeon(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        assert "_gfx906_env=${_gfx906_env%%:*}" in source
        assert "_bnb_gfx_env=${_bnb_gfx_env%%:*}" in source
        assert source.count("tr -d '[:space:]'") >= 2
        block = self._gfx906_reroute_block(source)
        clear_pos = block.find("_amd_gpu_radeon=false")
        leaf_gate_pos = block.find("_rocm_leaf_below")
        assert clear_pos >= 0 and leaf_gate_pos >= 0
        # the unconditional clear must precede the >=6.4 leaf-gated reroute.
        assert clear_pos < leaf_gate_pos

    def test_install_sh_bnb_skip_probes_under_pin(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        start = source.find("_is_gfx906_bnb_skip() {")
        assert start >= 0
        body = source[start : start + 900]
        assert "_torch_index_pinned" in body
        assert "_probe_amd_gfx_arch" in body

    def test_install_sh_has_gfx906_reroute(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        block = self._gfx906_reroute_block(source)
        assert "_gfx906_target=" in block
        assert "UNSLOTH_ROCM_GFX_ARCH" in block
        assert "/rocm6.3" in block
        for spec in stack_mod._ROCM_TORCH_PKG_SPECS["_default"]:
            assert spec in block
        assert "_is_gfx906_bnb_skip" in source

    def test_device_type_defaults_compile_off_on_gfx906(self):
        source = (PACKAGE_ROOT / "unsloth" / "device_type.py").read_text(encoding = "utf-8")
        gate_start = source.find("gfx906")
        assert gate_start >= 0
        gate_body = source[gate_start : gate_start + 800]
        assert 'setdefault("TORCHDYNAMO_DISABLE", "1")' in gate_body
        assert 'setdefault("TORCH_COMPILE_DISABLE", "1")' in gate_body
        assert 'setdefault("UNSLOTH_COMPILE_DISABLE", "1")' in gate_body


# Per-arch floors from Tensile library names; gfx1200/1201 match _GENERIC_WHEEL_GFX_MIN_ROCM.
_GFX_FLOOR_TAG = {"gfx1102": "rocm6.3", "gfx1200": "rocm6.4", "gfx1201": "rocm6.4"}
# RDNA 4 below 7.13 lands here instead of the rocm6.4 floor.
_RDNA4_LEAF = "gfx120x-all"


class TestGfx1102Rocm64Floor:
    @staticmethod
    def _ensure_for_gfx(
        gfx: str,
        monkeypatch,
        *,
        pinned: bool = False,
        rocm_ver: tuple = (6, 1),
        probe_stdout: str = "\n",
        wheel_family = None,
        kfd = None,
    ):
        m = stack_mod
        for name in (
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "UNSLOTH_ROCM_GFX_ARCH",
            "UNSLOTH_TORCH_INDEX_FAMILY",
            "UNSLOTH_TORCH_INDEX_URL",
        ):
            monkeypatch.delenv(name, raising = False)
        if pinned:
            monkeypatch.setenv(
                "UNSLOTH_TORCH_INDEX_URL", "https://download.pytorch.org/whl/rocm6.1"
            )
        probe = MagicMock(returncode = 0, stdout = probe_stdout)
        pip = MagicMock()
        with (
            patch.object(m, "IS_WINDOWS", False),
            patch.object(m, "IS_MACOS", False),
            patch.object(m, "_TORCH_RUNTIME_PROBE", None),
            patch.object(m, "_TORCH_BACKEND", ""),
            patch.object(m, "_LAST_AMD_GFX_PROBE", None),
            patch.object(m, "pip_install", _bnb_split(pip)),
            patch.object(m, "pip_install_try", return_value = True),
            patch.object(m, "_has_usable_nvidia_gpu", return_value = False),
            patch.object(m, "_has_rocm_gpu", return_value = True),
            # Generic wheels pull no rocm[libraries]; unpatched, a gfx1151 runner's real torch leaks in.
            patch.object(m, "_torch_requires_rocm_sdk", return_value = wheel_family is not None),
            patch.object(m, "_installed_rocm_wheel_family", return_value = wheel_family),
            patch.object(m, "_infer_linux_amd_gfx_arch", return_value = None),
            patch.object(m, "_detect_rocm_version", return_value = rocm_ver),
            patch.object(m, "_detect_amd_gfx_codes", return_value = [gfx] if gfx else []),
            # None leaves KFD sysfs unpatched; a list stands in for the topology.
            (
                contextlib.nullcontext()
                if kfd is None
                else patch.object(m, "_kfd_gfx_targets", return_value = kfd)
            ),
            patch("platform.machine", return_value = "x86_64"),
            patch("subprocess.run", return_value = probe),
        ):
            _ensure_rocm_torch()
        return pip

    def test_the_shared_kernel_table_knows_gfx1102(self):
        assert stack_mod._GENERIC_WHEEL_GFX_MIN_ROCM["gfx1102"] == (6, 3)
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (6, 0)) is True
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (6, 1)) is True
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (6, 2)) is True
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (6, 3)) is False
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (6, 4)) is False
        assert stack_mod._generic_tag_lacks_kernels("gfx1102", (7, 2)) is False

    def test_the_kernel_table_leaves_the_older_arches_alone(self):
        for unaffected in ("gfx1030", "gfx1100", "gfx1101", "gfx906"):
            assert unaffected not in stack_mod._GENERIC_WHEEL_GFX_MIN_ROCM
            assert stack_mod._generic_tag_lacks_kernels(unaffected, (6, 0)) is False

    def test_debian_split_gfx1100_stays_generic_at_the_bnb_floor(self, monkeypatch):
        torch_call = str(self._ensure_for_gfx("gfx1100", monkeypatch).call_args_list[0])
        assert "rocm6.4" in torch_call
        assert "repo.amd.com" not in torch_call

    @pytest.mark.parametrize(
        "gfx, index",
        (
            ("gfx1102", "gfx110X-all"),
            ("gfx1200", "rocm/whl-multi-arch/"),
            ("gfx1201", "rocm/whl-multi-arch/"),
        ),
    )
    def test_debian_split_affected_gfx_leaves_the_kernel_less_generic_wheel(
        self, gfx, index, monkeypatch
    ):
        torch_call = str(self._ensure_for_gfx(gfx, monkeypatch).call_args_list[0])
        assert index in torch_call
        assert "whl/rocm6.1" not in torch_call

    def test_a_gfx1102_host_on_rocm63_stays_generic(self, monkeypatch):
        torch_call = str(
            self._ensure_for_gfx("gfx1102", monkeypatch, rocm_ver = (6, 3)).call_args_list[0]
        )
        assert "whl/rocm6.4" in torch_call
        assert "repo.amd.com" not in torch_call

    def test_explicit_rocm61_pin_remains_authoritative(self, monkeypatch):
        torch_call = str(
            self._ensure_for_gfx("gfx1102", monkeypatch, pinned = True).call_args_list[0]
        )
        assert "whl/rocm6.1" in torch_call
        assert "repo.amd.com" not in torch_call

    def test_installed_64_wheel_left_alone_on_newer_host(self, monkeypatch):
        pip = self._ensure_for_gfx(
            "gfx1102",
            monkeypatch,
            rocm_ver = (6, 4),
            probe_stdout = _MARK + "2.8.0+rocm6.4|6.4.43482|\n",
        )
        pip.assert_not_called()

    def test_rdna4_generic_64_wheel_moves_to_amd_arch_index(self, monkeypatch):
        pip = self._ensure_for_gfx(
            "gfx1200",
            monkeypatch,
            rocm_ver = (6, 4),
            probe_stdout = _MARK + "2.8.0+rocm6.4|6.4.43482|\n",
        )
        torch_call = str(pip.call_args_list[0])
        assert "rocm/whl-multi-arch/" in torch_call
        assert "torch[device-gfx1200,device-gfx1201]>=2.11.0,<2.12.0" in torch_call

    def test_rdna4_already_on_amd_arch_wheel_is_left_alone(self, monkeypatch):
        pip = self._ensure_for_gfx(
            "gfx1201",
            monkeypatch,
            rocm_ver = (7, 14),
            probe_stdout = _MARK + "2.11.0+rocm7.13.0|7.13.99004|\n",
            wheel_family = "gfx120x-all",
        )
        pip.assert_not_called()

    def test_rdna4_pinned_index_stays_authoritative(self, monkeypatch):
        torch_call = str(
            self._ensure_for_gfx("gfx1201", monkeypatch, pinned = True).call_args_list[0]
        )
        assert "whl/rocm6.1" in torch_call
        assert "repo.amd.com" not in torch_call

    def test_kernel_unaffected_arch_is_still_repaired_below_the_bnb_floor(self, monkeypatch):
        pip = self._ensure_for_gfx(
            "gfx1100",
            monkeypatch,
            rocm_ver = (6, 4),
            probe_stdout = _MARK + "2.8.0+rocm6.1|6.1.40093|\n",
        )
        torch_call = str(pip.call_args_list[0])
        assert "whl/rocm6.4" in torch_call
        assert "repo.amd.com" not in torch_call

    def test_kfd_only_gfx906_keeps_the_literal_generic_tag(self, monkeypatch):
        """Moving a gfx906 MI50 to rocm6.4 loses the BLAS kernels."""
        torch_call = str(self._ensure_for_gfx("", monkeypatch, kfd = ["gfx906"]).call_args_list[0])
        assert "whl/rocm6.1" in torch_call
        assert "whl/rocm6.4" not in torch_call

    def test_unreadable_arch_keeps_the_literal_generic_tag(self, monkeypatch):
        """An unknown arch may be gfx906, so the bnb floor is skipped."""
        pip = self._ensure_for_gfx("", monkeypatch, kfd = [])
        for call in pip.call_args_list:
            assert "whl/rocm6.4" not in str(call)

    def test_install_sh_floors_resolved_rocm61_by_runtime_gfx(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute install.sh architecture routing")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        leaf_helper = _extract_sh_function_body(source, "_rocm_leaf_below")
        start = source.find('case "$_torch_index_leaf" in\n    rocm[0-9]*)')
        end = source.find("\nfi  # _torch_index_pinned guard", start)
        assert leaf_helper and start >= 0 and end >= 0
        routing_block = source[start:end]
        floor_pos = routing_block.find("_amd_rocm64_base")
        pin_start = source.rfind('if [ "$_torch_index_pinned" = false ]; then', 0, start)
        assert floor_pos >= 0 and pin_start >= 0 and pin_start < start

        for gfx, expected_url, expected in (
            ("gfx1100", "rocm6.1", "rocm6.1"),
            ("gfx1102", "rocm6.3", "rocm6.3"),
            ("gfx1200", "gfx120X-all", _RDNA4_LEAF),
            ("gfx1201", "gfx120X-all", _RDNA4_LEAF),
        ):
            script = (
                "set -euo pipefail\n"
                + leaf_helper
                + "\n"
                + 'TORCH_INDEX_URL="https://download.pytorch.org/whl/rocm6.1"\n'
                + '_torch_index_leaf="rocm6.1"\n'
                + "_torch_index_pinned=false\nSKIP_TORCH=false\n_amd_gpu_radeon=false\n"
                + f'UNSLOTH_ROCM_GFX_ARCH="{gfx}"\n'
                + "unset HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES UNSLOTH_PYTORCH_MIRROR\n"
                + routing_block
                + '\nprintf "URL:%s LEAF:%s\\n" "$TORCH_INDEX_URL" "$_torch_index_leaf"\n'
            )
            result = _run_bash_script(shell, script, capture_output = True, text = True)
            assert result.returncode == 0, result.stderr
            out = result.stdout.strip()
            assert out.endswith(f"/{expected_url} LEAF:{expected}") or out.endswith(
                f"/{expected_url}/ LEAF:{expected}"
            ), out

    @staticmethod
    def _install_sh_routing_result(
        preamble: str,
        leaf: str = "rocm6.1",
        radeon_in: str = "false",
    ) -> tuple:
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute install.sh architecture routing")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        leaf_helper = _extract_sh_function_body(source, "_rocm_leaf_below")
        gfx_helper = _gpu_record_helpers(source)
        start = source.find('case "$_torch_index_leaf" in\n    rocm[0-9]*)')
        end = source.find("\nfi  # _torch_index_pinned guard", start)
        assert leaf_helper and gfx_helper and start >= 0 and end >= 0
        script = (
            "set -euo pipefail\n"
            + leaf_helper
            + "\n"
            + gfx_helper
            + "\n"
            + f'TORCH_INDEX_URL="https://download.pytorch.org/whl/{leaf}"\n'
            + f'_torch_index_leaf="{leaf}"\n'
            + f"_torch_index_pinned=false\nSKIP_TORCH=false\n_amd_gpu_radeon={radeon_in}\n"
            + "_gfx_rocm64_target=false\n"
            + "unset HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES\n"
            + "unset CUDA_VISIBLE_DEVICES UNSLOTH_ROCM_GFX_ARCH UNSLOTH_PYTORCH_MIRROR\n"
            + preamble
            + "\n"
            + source[start:end]
            + '\nprintf "LEAF:%s TARGET:%s RADEON:%s\\n" '
            '"$_torch_index_leaf" "$_gfx_rocm64_target" "$_amd_gpu_radeon"\n'
        )
        result = _run_bash_script(shell, script, capture_output = True, text = True)
        assert result.returncode == 0, result.stderr
        tail = result.stdout.strip().rsplit("LEAF:", 1)[-1]
        _leaf, _rest = tail.split(" TARGET:")
        _target, _radeon = _rest.split(" RADEON:")
        return _leaf, _target, _radeon

    @classmethod
    def _run_install_sh_routing(cls, preamble: str) -> str:
        return cls._install_sh_routing_result(preamble)[0]

    @pytest.mark.parametrize(
        ("mask", "expected"),
        (
            ("CUDA_VISIBLE_DEVICES=1", _RDNA4_LEAF),
            ("HIP_VISIBLE_DEVICES=1", _RDNA4_LEAF),
            ("CUDA_VISIBLE_DEVICES=0", "rocm6.1"),
            # a set-but-empty hip mask selects no gpu instead of deferring to cuda
            ("HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=1", "rocm6.1"),
        ),
    )
    def test_install_sh_runtime_target_honors_cuda_visible_devices(self, mask, expected):
        preamble = "rocminfo() { printf 'Name: gfx1100\\nName: gfx1200\\n'; }\n" + "".join(
            f"export {assignment}\n" for assignment in mask.split()
        )
        assert self._run_install_sh_routing(preamble) == expected

    @pytest.mark.parametrize(
        ("arches", "mask", "expected"),
        (
            (("gfx1036", "gfx1201"), "", _RDNA4_LEAF),
            (("gfx1103", "gfx1201"), "", _RDNA4_LEAF),
            (("gfx1201", "gfx1036"), "", _RDNA4_LEAF),
            # A mask names the device, so the iGPU it selects keeps the route.
            (("gfx1036", "gfx1201"), "HIP_VISIBLE_DEVICES=0", "rocm6.1"),
            (("gfx1036", "gfx1201"), "CUDA_VISIBLE_DEVICES=0", "rocm6.1"),
            (("gfx1036",), "", "rocm6.1"),
        ),
    )
    def test_install_sh_prefers_the_discrete_gpu_over_a_leading_igpu(self, arches, mask, expected):
        preamble = (
            "rocminfo() { printf '"
            + "".join(f"Name: {a}\\n" for a in arches)
            + "'; }\n"
            + "".join(f"export {assignment}\n" for assignment in mask.split())
        )
        assert self._run_install_sh_routing(preamble) == expected

    @staticmethod
    def _rocminfo_stub(*arches: str) -> str:
        blocks = [
            "Agent 1",
            "  Name:                    AMD Ryzen 9 7950X",
            "  Device Type:             CPU",
        ]
        for n, gfx in enumerate(arches, start = 2):
            blocks += [
                "*******",
                f"Agent {n}",
                "*******",
                f"  Name:                    {gfx}",
                "  Marketing Name:          AMD Radeon Graphics",
                f"      Name:                amdgcn-amd-amdhsa--{gfx}",
            ]
        body = "\\n".join(blocks)
        return f"rocminfo() {{ printf '{body}\\n'; }}\n"

    @staticmethod
    def _amd_smi_stub(*arches, hip_ids = None):
        """Routing declines without a HIP_ID map; hip_ids defaults to discovery order."""
        asic = "\\n".join(
            line
            for n, gfx in enumerate(arches)
            for line in (f"GPU: {n}", f"        TARGET_GRAPHICS_VERSION: {gfx}")
        )
        hip_ids = range(len(arches)) if hip_ids is None else hip_ids
        hip_map = "\\n".join(
            line
            for n, hip in enumerate(hip_ids)
            for line in (f"GPU: {n}", f"        HIP_ID: {hip}")
        )
        return (
            "amd-smi() {\n"
            '    case "$*" in\n'
            f"        *'list -e'*) printf '{hip_map}\\n' ;;\n"
            f"        *) printf '{asic}\\n' ;;\n"
            "    esac\n"
            "}\n"
        )

    @pytest.mark.parametrize(
        ("mask", "expected"),
        (
            ("HIP_VISIBLE_DEVICES=2", _RDNA4_LEAF),
            ("CUDA_VISIBLE_DEVICES=2", _RDNA4_LEAF),
            ("HIP_VISIBLE_DEVICES=1", "rocm6.1"),
            ("HIP_VISIBLE_DEVICES=0", "rocm6.1"),
        ),
    )
    def test_install_sh_mask_indexes_devices_not_arches(self, mask, expected):
        preamble = self._rocminfo_stub("gfx1100", "gfx1100", "gfx1200") + f"export {mask}"
        assert self._run_install_sh_routing(preamble) == expected

    @pytest.mark.parametrize(
        ("rocr", "arches", "expected"),
        (
            ("1,0", ("gfx1200", "gfx1100"), _RDNA4_LEAF),
            ("1", ("gfx1200",), _RDNA4_LEAF),
            ("0,1", ("gfx1100", "gfx1200"), "rocm6.1"),
        ),
    )
    def test_install_sh_does_not_reapply_a_rocr_mask_rocminfo_already_applied(
        self, rocr, arches, expected
    ):
        """rocminfo output is already filtered and ordered by ROCR_VISIBLE_DEVICES."""
        preamble = self._rocminfo_stub(*arches) + f"export ROCR_VISIBLE_DEVICES={rocr}"
        assert self._run_install_sh_routing(preamble) == expected

    @pytest.mark.parametrize(
        ("mask", "expected"),
        (("HIP_VISIBLE_DEVICES=2", _RDNA4_LEAF), ("HIP_VISIBLE_DEVICES=1", "rocm6.1")),
    )
    def test_install_sh_splits_amd_smi_gpu_headers(self, mask, expected):
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1100", "gfx1100", "gfx1200")
            + f"export {mask}"
        )
        assert self._run_install_sh_routing(preamble) == expected

    def test_install_sh_still_indexes_amd_smi_output_under_a_rocr_mask(self):
        """amd-smi ignores ROCR_VISIBLE_DEVICES, so its output still needs indexing."""
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1200", "gfx1100")
            + "export ROCR_VISIBLE_DEVICES=1"
        )
        assert self._run_install_sh_routing(preamble) == "rocm6.1"

    def test_install_sh_layers_rocr_under_hip_for_amd_smi(self):
        """ROCr decides which devices exist; HIP indexes the survivors, not the whole list."""
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1100", "gfx1200", "gfx1100")
            + "export ROCR_VISIBLE_DEVICES=1,0; export HIP_VISIBLE_DEVICES=1"
        )
        assert self._run_install_sh_routing(preamble) == "rocm6.1"

    @pytest.mark.parametrize("rocr, hip", (("0,0,1", "2"), ("0,99,1", "1")))
    def test_install_sh_ends_rocr_survivors_at_a_repeated_or_missing_ordinal(self, rocr, hip):
        """Only card 0 survives the ROCR mask, so the HIP index falls back to it."""
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1100", "gfx1200")
            + f"export ROCR_VISIBLE_DEVICES={rocr}; export HIP_VISIBLE_DEVICES={hip}"
        )
        assert self._run_install_sh_routing(preamble) == "rocm6.1"

    def test_install_sh_declines_a_rocr_uuid_mask_over_unlike_amd_smi_adapters(self):
        """A UUID names a device but no position, so no survivor is known to be it."""
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1200", "gfx1100")
            + "export ROCR_VISIBLE_DEVICES=GPU-deadbeefdeadbeef"
        )
        assert self._run_install_sh_routing(preamble) == "rocm6.1"

    def test_install_sh_keeps_routing_on_a_rocr_uuid_mask_over_like_adapters(self):
        preamble = (
            "rocminfo() { return 1; }\n"
            + self._amd_smi_stub("gfx1200", "gfx1200")
            + "export ROCR_VISIBLE_DEVICES=GPU-deadbeefdeadbeef"
        )
        assert self._run_install_sh_routing(preamble) == _RDNA4_LEAF

    def test_install_sh_declines_an_ordinal_when_amd_smi_gives_no_hip_map(self):
        """No HIP order without list -e, so routing declines rather than indexing by discovery."""
        preamble = (
            "rocminfo() { return 1; }\n"
            "amd-smi() { printf 'GPU: 0\\n        TARGET_GRAPHICS_VERSION: gfx1100\\n"
            "GPU: 1\\n        TARGET_GRAPHICS_VERSION: gfx1200\\n'; }\n"
            "export HIP_VISIBLE_DEVICES=1"
        )
        assert self._run_install_sh_routing(preamble) == "rocm6.1"

    @pytest.mark.parametrize(
        ("gfx", "leaf", "expected_leaf", "expected_target"),
        (
            ("gfx1200", "rocm6.4", _RDNA4_LEAF, "true"),
            ("gfx1200", "rocm7.2", _RDNA4_LEAF, "true"),
            ("gfx1200", "rocm6.1", _RDNA4_LEAF, "true"),
            ("gfx1100", "rocm6.4", "rocm6.4", "false"),
            ("gfx1100", "rocm6.1", "rocm6.1", "false"),
        ),
    )
    def test_install_sh_marks_the_floor_target_independently_of_the_leaf(
        self, gfx, leaf, expected_leaf, expected_target
    ):
        result = self._install_sh_routing_result(f'export UNSLOTH_ROCM_GFX_ARCH="{gfx}"', leaf)
        assert result[:2] == (expected_leaf, expected_target)

    @pytest.mark.parametrize(
        ("gfx", "leaf", "expected_radeon"),
        (
            # repo.radeon.com rocm-rel-6.4/7.2 trios lack gfx1102 Tensile libraries.
            ("gfx1102", "rocm6.1", "false"),
            ("gfx1200", "rocm6.1", "false"),
            ("gfx1201", "rocm6.1", "false"),
            # Cleared even when the leaf satisfies the floor and the reroute is a no-op.
            ("gfx1102", "rocm6.4", "false"),
            ("gfx1102", "rocm7.2", "false"),
            ("gfx1100", "rocm6.1", "true"),
            ("gfx1101", "rocm6.4", "true"),
        ),
    )
    def test_install_sh_floor_arches_leave_the_radeon_branch(self, gfx, leaf, expected_radeon):
        result = self._install_sh_routing_result(
            f'export UNSLOTH_ROCM_GFX_ARCH="{gfx}"', leaf, radeon_in = "true"
        )
        assert result[2] == expected_radeon, result

    @staticmethod
    def _run_migrated_rocm_repair(
        torch_version: str,
        hip: str,
        gfx_target: str,
        floor: "tuple[int, int]" = (6, 4),
        arch_routed: str = "false",
        venv_family: str = "",
        routed_family: str = "",
    ) -> str:
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the migrated repair block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        start = source.find("        # Repair ROCm torch if overwritten during migrated install")
        end = source.find("        _gfx906_bnb_prune", start)
        assert start >= 0 and end >= 0
        with tempfile.TemporaryDirectory() as d:
            venv_py = os.path.join(d, "python")
            with open(venv_py, "w", encoding = "utf-8") as fh:
                fh.write(
                    "#!/bin/sh\n"
                    # install.sh probes the venv with `-I -c CODE`; the stub only reads CODE.
                    'if [ "$1" = "-I" ]; then shift; fi\n'
                    f'exec \'{sys.executable.replace(os.sep, "/")}\' -c "\n'
                    "import sys, types\n"
                    "t = types.ModuleType('torch')\n"
                    f"t.__version__ = '{torch_version}'\n"
                    "v = types.ModuleType('torch.version')\n"
                    f"v.hip = '{hip}'\n"
                    "t.version = v\n"
                    "sys.modules['torch'] = t\n"
                    "sys.modules['torch.version'] = v\n"
                    "import importlib.metadata as md\n"
                    f"fam = '{venv_family}'\n"
                    # Always stubbed: an AMD host's own rocm package must not leak in.
                    "md.requires = lambda n: ['rocm-sdk-libraries-' + fam + '==7.13.0'] if fam and n == 'rocm' else []\n"
                    "exec(sys.argv[1])\n"
                    '" "$2"\n'
                )
            os.chmod(venv_py, 0o755)
            script = (
                "set -euo pipefail\n"
                + _extract_sh_function_body(source, "_rocm_leaf_below")
                + "\n"
                + _extract_sh_function_body(source, "_venv_torch_rocm_below")
                + "\n"
                + _extract_sh_function_body(source, "_venv_torch_amd_family")
                + "\n"
                + "substep() { :; }\n"
                + '_install_torch_default_index() { printf "REINSTALL\\n"; }\n'
                + f'_VENV_PY="{venv_py.replace(os.sep, "/")}"\n'
                + f"_gfx_rocm64_target={gfx_target}\n"
                + f"_gfx_rocm64_floor_maj={floor[0]}\n_gfx_rocm64_floor_min={floor[1]}\n"
                + f"_amd_arch_index_routed={arch_routed}\n"
                + f'_amd_arch_index_family="{routed_family}"\n'
                + f'_torch_index_leaf="rocm{floor[0]}.{floor[1]}"\n'
                + source[start:end]
                + '\nprintf "DONE\\n"\n'
            )
            r = _run_bash_script(shell, script, capture_output = True, text = True)
            assert r.returncode == 0, r.stderr
            return r.stdout

    @pytest.mark.parametrize(
        ("torch_version", "hip", "gfx_target", "floor", "reinstalls"),
        (
            ("2.5.1+rocm6.1", "6.1.40093", "true", (6, 4), True),
            ("2.7.0+rocm6.3", "6.3.42131", "true", (6, 4), True),
            ("2.8.0+rocm6.4", "6.4.43482", "true", (6, 4), False),
            ("2.11.0+rocm7.13.0", "7.13.0", "true", (6, 4), False),
            # gfx1102 floors at 6.3, so a 6.3 wheel already has its kernels.
            ("2.5.1+rocm6.1", "6.1.40093", "true", (6, 3), True),
            ("2.7.0+rocm6.3", "6.3.42131", "true", (6, 3), False),
            ("2.8.0+rocm6.4", "6.4.43482", "true", (6, 3), False),
            ("2.5.1+rocm6.1", "6.1.40093", "false", (6, 4), False),
            ("2.5.1+cpu", "", "false", (6, 4), True),
        ),
    )
    def test_install_sh_migrated_repair_honors_the_rocm64_floor(
        self, torch_version, hip, gfx_target, floor, reinstalls
    ):
        out = self._run_migrated_rocm_repair(torch_version, hip, gfx_target, floor)
        assert "DONE" in out, out
        assert ("REINSTALL" in out) is reinstalls, out

    @pytest.mark.parametrize(
        ("torch_version", "arch_routed", "reinstalls"),
        (
            ("2.11.0+rocm7.2", "true", True),
            ("2.9.1+rocm6.4", "true", True),
            ("2.11.0+rocm7.13.0", "true", False),
            ("2.11.0+rocm7.2", "false", False),
        ),
    )
    def test_install_sh_migrated_repair_honors_the_arch_index_route(
        self, torch_version, arch_routed, reinstalls
    ):
        out = self._run_migrated_rocm_repair(
            torch_version, "7.2.0", "true", (6, 4), arch_routed = arch_routed
        )
        assert "DONE" in out, out
        assert ("REINSTALL" in out) is reinstalls, out

    @pytest.mark.parametrize(
        ("venv_family", "routed_family", "reinstalls"),
        (
            # A 7.13 wheel for another family has no kernels.
            ("gfx1151", "gfx120x-all", True),
            ("gfx120X-all", "gfx1151", True),
            ("gfx120X-all", "gfx120x-all", False),
            ("gfx1151", "gfx1151", False),
            ("", "gfx120x-all", False),
        ),
    )
    def test_install_sh_migrated_repair_honors_the_arch_index_family(
        self, venv_family, routed_family, reinstalls
    ):
        out = self._run_migrated_rocm_repair(
            "2.11.0+rocm7.13.0",
            "7.13.0",
            "true",
            (6, 4),
            arch_routed = "true",
            venv_family = venv_family,
            routed_family = routed_family,
        )
        assert "DONE" in out, out
        assert ("REINSTALL" in out) is reinstalls, out

    @pytest.mark.parametrize(
        "override",
        ("gfx1200:xnack-", "GFX1200:XNACK-", " gfx1200 ", "gfx1201:sramecc+:xnack-"),
    )
    def test_install_sh_normalizes_gcn_arch_name_override(self, override):
        preamble = f'export UNSLOTH_ROCM_GFX_ARCH="{override}"'
        assert self._run_install_sh_routing(preamble) == _RDNA4_LEAF

    @pytest.mark.parametrize(
        ("gfx", "leaf", "expected"),
        (
            ("gfx1201", "rocm7.2", _RDNA4_LEAF),
            ("gfx1200", "rocm7.2", _RDNA4_LEAF),
            ("gfx1201", "rocm7.13", "rocm7.13"),
            ("gfx1100", "rocm7.2", "rocm7.2"),
        ),
    )
    def test_install_sh_routes_rdna4_below_713_to_amd_arch_index(self, gfx, leaf, expected):
        preamble = f'export UNSLOTH_ROCM_GFX_ARCH="{gfx}"'
        assert self._install_sh_routing_result(preamble, leaf = leaf)[0] == expected

    @pytest.mark.parametrize(("py", "expected"), (("3.9", "rocm6.4"), ("3.12", _RDNA4_LEAF)))
    def test_install_sh_keeps_rdna4_generic_on_python_39(self, tmp_path, py, expected):
        """gfx120X-all has no cp39 wheels."""
        (tmp_path / "bin").mkdir()
        stub = tmp_path / "bin" / "python"
        stub.write_text(f"#!/bin/sh\necho {py}\n")
        stub.chmod(0o755)
        preamble = f'export UNSLOTH_ROCM_GFX_ARCH="gfx1201"\nVENV_DIR="{tmp_path}"'
        assert self._install_sh_routing_result(preamble, leaf = "rocm6.4")[0] == expected


class TestHasRocmGpuKfdVendorGuard:
    def _src(self) -> str:
        import inspect
        return inspect.getsource(stack_mod._has_rocm_gpu)

    def test_vendor_id_check_present(self):
        src = self._src()
        assert "vendor_id" in src, (
            "_has_rocm_gpu KFD sysfs fallback must read the properties file "
            "to check vendor_id and exclude NVIDIA KFD nodes"
        )
        assert "4098" in src, (
            "_has_rocm_gpu must require AMD vendor_id 4098 (0x1002) in the "
            "KFD node properties to avoid false positives on NVIDIA systems"
        )

    def test_vendor_regex_pattern_anchored(self):
        import re as _re
        src = self._src()
        # Word boundary so "vendor_id 41098" doesn't match "vendor_id 4098".
        assert (
            _re.search(r"\\b.*vendor_id.*\\b", src) or "\\bvendor_id" in src
        ), "_has_rocm_gpu vendor_id check should use word boundary anchors"

    def test_sysfs_fallback_guarded_by_non_win32(self):
        src = self._src()
        assert "win32" in src, "_has_rocm_gpu sysfs fallback must be guarded by sys.platform check"

    def test_cpu_node_excluded(self):
        src = self._src()
        assert (
            '!= "0"' in src or "== '0'" in src or "!= '0'" in src or '"0"' in src
        ), "_has_rocm_gpu must skip gpu_id 0 nodes (CPU nodes)"

    def test_install_sh_has_vendor_check(self):
        """Tests lift _has_amd_rocm_gpu by name, so the check must be inside it."""
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_body = _extract_sh_function_body(source, "_has_amd_rocm_gpu")
        assert "vendor_id" in func_body, "_has_amd_rocm_gpu sysfs fallback must check vendor_id"
        assert "4098" in func_body, "_has_amd_rocm_gpu must require AMD vendor_id 4098 (0x1002)"

    def test_has_rocm_gpu_returns_false_when_nvidia_present(self):
        with patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = True):
            with patch("shutil.which", return_value = "/usr/bin/rocminfo"):
                mock_result = MagicMock()
                mock_result.returncode = 0
                mock_result.stdout = "Name: gfx1100\n"
                with patch("subprocess.run", return_value = mock_result):
                    assert not stack_mod._has_rocm_gpu(), (
                        "_has_rocm_gpu must return False when NVIDIA GPU is detected, "
                        "regardless of what rocminfo reports"
                    )

    def test_install_sh_has_rocm_gpu_nvidia_guard(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("_has_amd_rocm_gpu()")
        func_end = source.find("\n}", func_start)
        func_body = source[func_start:func_end]
        assert (
            "_has_usable_nvidia_gpu" in func_body
        ), "_has_amd_rocm_gpu must call _has_usable_nvidia_gpu to block NVIDIA hosts"
        assert (
            "return 1" in func_body
        ), "_has_amd_rocm_gpu must return 1 (false) when NVIDIA GPU is detected"

    def test_has_usable_nvidia_gpu_proc_fallback_present(self):
        import inspect
        src = inspect.getsource(stack_mod._has_usable_nvidia_gpu)
        assert "/proc/driver/nvidia" in src, (
            "_has_usable_nvidia_gpu must fall back to /proc/driver/nvidia/gpus when "
            "nvidia-smi subprocess fails, to handle PATH gaps and driver init races"
        )

    def test_install_sh_has_usable_nvidia_gpu_proc_fallback(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("_has_usable_nvidia_gpu()")
        func_end = source.find("\n}", func_start)
        func_body = source[func_start:func_end]
        assert "/proc/driver/nvidia" in func_body, (
            "_has_usable_nvidia_gpu in install.sh must fall back to "
            "/proc/driver/nvidia/gpus when nvidia-smi fails"
        )


class TestRocmTorchIndex:
    def test_mapping_is_sorted_descending(self):
        keys = list(_ROCM_TORCH_INDEX.keys())
        assert keys == sorted(keys, reverse = True)

    def test_rocm_72_in_mapping(self):
        assert (7, 2) in _ROCM_TORCH_INDEX
        assert _ROCM_TORCH_INDEX[(7, 2)] == "rocm7.2"

    def test_rocm_71_maps_correctly(self):
        assert _ROCM_TORCH_INDEX[(7, 1)] == "rocm7.1"

    def test_rocm_63_maps_correctly(self):
        assert _ROCM_TORCH_INDEX[(6, 3)] == "rocm6.3"

    def test_rocm_60_maps_correctly(self):
        assert _ROCM_TORCH_INDEX[(6, 0)] == "rocm6.0"

    def test_all_tags_use_download_pytorch(self):
        for tag in _ROCM_TORCH_INDEX.values():
            assert tag.startswith("rocm")
            assert "radeon" not in tag

    def test_newer_rocm_selects_best_match(self):
        ver = (7, 2)
        tag = next(
            (
                t
                for (maj, mn), t in sorted(_ROCM_TORCH_INDEX.items(), reverse = True)
                if ver >= (maj, mn)
            ),
            None,
        )
        assert tag == "rocm7.2"

    def test_rocm_64_selects_64(self):
        ver = (6, 4)
        tag = next(
            (
                t
                for (maj, mn), t in sorted(_ROCM_TORCH_INDEX.items(), reverse = True)
                if ver >= (maj, mn)
            ),
            None,
        )
        assert tag == "rocm6.4"

    @pytest.mark.parametrize(
        "ver, published, automatic",
        [
            ((6, 0), "rocm6.0", "rocm6.4"),
            ((6, 1), "rocm6.1", "rocm6.4"),
            ((6, 2), "rocm6.2", "rocm6.4"),
            ((6, 3), "rocm6.3", "rocm6.4"),
            ((6, 4), "rocm6.4", "rocm6.4"),
            ((7, 0), "rocm7.0", "rocm7.0"),
            ((7, 1), "rocm7.1", "rocm7.1"),
            ((7, 2), "rocm7.2", "rocm7.2"),
        ],
    )
    def test_automatic_generic_tag_adds_only_the_bnb_floor(self, ver, published, automatic):
        assert stack_mod._generic_pytorch_rocm_tag(ver) == published
        assert stack_mod._automatic_generic_pytorch_rocm_tag(ver) == automatic

    def test_shell_and_python_automatic_floor_are_in_parity(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        constant = re.search(r"^_ROCM_BNB_GENERIC_FLOOR_TAG=.*$", source, re.M)
        helper = _extract_sh_function_body(source, "_rocm_bnb_compatible_generic_tag")
        assert constant and helper
        shell = shutil.which("sh")
        if not shell:
            pytest.skip("POSIX shell needed for resolver parity")
        tags = tuple(_ROCM_TORCH_INDEX.values())
        script = (
            "set -eu\n"
            + constant.group(0)
            + "\n"
            + helper
            + "\n"
            + "for tag in "
            + " ".join(tags)
            + '; do _rocm_bnb_compatible_generic_tag "$tag"; done\n'
        )
        result = subprocess.run([shell, "-c", script], capture_output = True, text = True)
        assert result.returncode == 0, result.stderr
        shell_tags = result.stdout.splitlines()
        python_tags = [
            stack_mod._automatic_generic_pytorch_rocm_tag(ver)
            for ver, tag in _ROCM_TORCH_INDEX.items()
            if tag in tags
        ]
        # The dict is ordered newest-first, as is the shell input above.
        assert shell_tags == python_tags


class TestHardwareRocmFlag:
    def test_hardware_py_has_is_rocm(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert "IS_ROCM: bool" in source and "False" in source

    def test_hardware_py_sets_is_rocm_on_hip(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert 'torch.version, "hip"' in source or "torch.version.hip" in source

    def test_hardware_py_still_returns_cuda_for_rocm(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        enum_section = source.split("class DeviceType")[1].split("\n\n")[0]
        assert "ROCM" not in enum_section

    def test_hardware_py_has_rocm_in_package_versions(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert '"rocm"' in source

    def test_hardware_py_device_type_cuda_references_intact(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert "DeviceType.CUDA" in source
        assert "DEVICE = DeviceType.CUDA" in source

    def test_is_rocm_exported_from_init(self):
        init_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "__init__.py"
        source = init_path.read_text(encoding = "utf-8")
        assert "IS_ROCM" in source

    def test_is_rocm_in_all_list(self):
        init_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "__init__.py"
        source = init_path.read_text(encoding = "utf-8")
        assert '"IS_ROCM"' in source

    def test_get_package_versions_returns_rocm_key(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def get_package_versions")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert '"cuda"' in func_body
        assert '"rocm"' in func_body

    def test_distributed_stubs_cover_is_torchelastic_launched(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert "is_torchelastic_launched" in source

    def test_distributed_stubs_cover_core_helpers(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        for attr in ("is_initialized", "is_available", "get_rank", "get_world_size"):
            assert attr in source, f"distributed stub for '{attr}' missing from hardware.py"


class TestTokenizerErrorMessage:
    def test_no_old_amd_message(self):
        tu_path = PACKAGE_ROOT / "unsloth" / "tokenizer_utils.py"
        source = tu_path.read_text(encoding = "utf-8")
        assert "We do not support AMD" not in source


class TestInstallShStructure:
    def test_no_here_strings(self):
        import re

        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        for i, line in enumerate(source.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            unquoted = re.sub(r"'[^']*'", "", line)
            unquoted = re.sub(r'"[^"]*"', "", unquoted)
            assert "<<<" not in unquoted, f"install.sh:{i} uses non-POSIX <<< here-string"

    def test_rocm_detection_present(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert "amd-smi" in source

    def test_cpu_index_note_respects_explicit_pin(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        self._assert_guarded_by_pin_arm(
            source,
            'substep "AMD GPU detected, but no usable ROCm/HIP install',
            'substep "CPU-only PyTorch (index pinned via UNSLOTH_TORCH_INDEX_URL / _FAMILY)."',
            "elif _has_amd_rocm_gpu; then",
            "the */cpu note must check the explicit pin before diagnosing ROCm",
        )
        assert (
            '[ "$OS" = "wsl" ] && [ "$_torch_index_pinned" = false ]' in source
        ), "ROCm-on-WSL guidance is detection advice; skip it for pinned installs"
        self._assert_guarded_by_pin_arm(
            source,
            'step "gpu" "AMD GPU (no usable ROCm -- CPU fallback)"',
            'step "gpu" "AMD GPU (torch index pinned: $_torch_index_leaf)"',
            "else",
            "the gpu summary must not claim no usable ROCm for a pinned index",
        )

    _PIN_ARM = 'if [ "$_torch_index_pinned" = true ]'

    # `fi` after `;` too: install.sh closes chains inline (`else :; fi`).
    _CLOSER = re.compile(r"(?:^|;)\s*fi\b")

    # install.sh indents in 4-space steps.
    _INDENT_STEP = 4

    @staticmethod
    def _indent(line):
        return len(line) - len(line.lstrip())

    @classmethod
    def _assert_guarded_by_pin_arm(cls, source, needle, pinned_note, arm, message):
        lines = source.splitlines()
        # Skip comments: a commented-out `substep` is not a message users ever see.
        hits = [
            i
            for i, line in enumerate(lines)
            if needle in line and not line.lstrip().startswith("#")
        ]
        assert len(hits) == 1, f"expected exactly one {needle!r} in install.sh, found {len(hits)}"
        message_line = hits[0]

        opens = [i for i in range(message_line) if lines[i].strip() == cls._PIN_ARM + "; then"]
        assert opens, f"{message}\nno pin check appears anywhere above the message"
        pin_line = opens[-1]
        indent = cls._indent(lines[pin_line])
        between = range(pin_line + 1, message_line)

        closed = [
            i + 1
            for i in between
            if cls._CLOSER.search(lines[i].strip())
            and cls._indent(lines[i]) < indent + cls._INDENT_STEP
        ]
        assert not closed, (
            f"{message}\ninstall.sh:{pin_line + 1} opens on the pin check but the chain "
            f"closes at install.sh:{closed[0]}, before the message at "
            f"install.sh:{message_line + 1}, so the two are unrelated"
        )
        later_arms = [
            i
            for i in between
            if re.match(r"^(elif|else)\b", lines[i].strip()) and cls._indent(lines[i]) == indent
        ]
        assert later_arms, (
            f"{message}\nthe message at install.sh:{message_line + 1} is inside the pin "
            f"arm opened at install.sh:{pin_line + 1}, so a pinned host still reaches it"
        )
        enclosing_arm = lines[later_arms[-1]].strip()
        assert enclosing_arm == arm, (
            f"{message}\nthe message at install.sh:{message_line + 1} sits in "
            f"`{enclosing_arm}` at install.sh:{later_arms[-1] + 1}, not in the expected "
            f"`{arm}`, so the chain guarding it is not the one this test describes"
        )
        pin_body = lines[pin_line + 1 : later_arms[0]]
        assert any(
            pinned_note in line and not line.lstrip().startswith("#") for line in pin_body
        ), (
            f"{message}\nthe pin arm at install.sh:{pin_line + 1} no longer says "
            f"{pinned_note!r}, so a pinned host is told nothing at all"
        )

    _ROCM_VERSION_SOURCES = (
        "_rocm_tag_from_amd_smi",
        "_rocm_tag_from_version_file",
        "_rocm_tag_from_hipconfig",
        "_rocm_tag_from_dpkg",
        "_rocm_tag_from_rpm",
    )

    def _rocm_version_detection_script(self, source: str, rocm_prefix: str) -> str:
        """Redirects /opt/rocm so a real ROCm install cannot answer the probes."""
        parts = []
        # _run_bounded first: _rocm_tag_from_rpm routes through it.
        for name in (
            "_run_bounded",
            *self._ROCM_VERSION_SOURCES,
            "_highest_rocm_tag",
            "_detect_rocm_version_tag",
        ):
            body = _extract_sh_function_body(source, name)
            assert body, f"install.sh no longer defines {name}()"
            parts.append(body)
        assignment = re.search(
            r'^        _rocm_tag=\$\(_detect_rocm_version_tag.*?\|\| _rocm_tag=""\n',
            source,
            re.S | re.M,
        )
        assert assignment, "could not extract the guarded _rocm_tag assignment"
        parts.append(assignment.group(0))
        return "\n".join(parts).replace("/opt/rocm", rocm_prefix.replace("\\", "/"))

    def test_rocm_version_chain_survives_no_source_under_set_e(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the version chain")
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        with tempfile.TemporaryDirectory() as d:
            script_body = self._rocm_version_detection_script(source, os.path.join(d, "rocm"))
            for name in ("amd-smi", "hipconfig", "dpkg-query", "rpm"):
                p = os.path.join(d, name)
                with open(p, "w", encoding = "utf-8") as f:
                    f.write("#!/bin/sh\nexit 1\n")
                os.chmod(p, 0o755)
            script = (
                "set -euo pipefail\n" + script_body + '\nprintf "SURVIVED:%s\\n" "$_rocm_tag"\n'
            )
            env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
            r = _run_bash_script(shell, script, env = env, capture_output = True, text = True)
            assert r.returncode == 0, f"version detection aborted under set -e: {r.stderr}"
            assert r.stdout.strip() == "SURVIVED:", r.stdout
        assert "rocm" in source.lower()

    def test_rocm_version_detection_takes_the_highest_source(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the version chain")
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        # version-file is /opt/rocm/.info/version.
        outputs = {
            "amd-smi": "AMDSMI Tool: 25.0.1 | ROCm version: {v}",
            "version-file": "{v}.1-98",
            "hipconfig": "{v}.31921-0",
            "dpkg-query": "1:{v}.4-1",
            "rpm": "{v}.4-1",
        }
        for winner in outputs:
            with tempfile.TemporaryDirectory() as d:
                rocm_prefix = os.path.join(d, "rocm")
                script_body = self._rocm_version_detection_script(source, rocm_prefix)
                for name, template in outputs.items():
                    line = template.format(v = "6.4" if name == winner else "5.7")
                    if name == "version-file":
                        os.makedirs(os.path.join(rocm_prefix, ".info"), exist_ok = True)
                        with open(
                            os.path.join(rocm_prefix, ".info", "version"), "w", encoding = "utf-8"
                        ) as f:
                            f.write(line + "\n")
                        continue
                    if name == "dpkg-query":
                        _write_dpkg_query_stub(os.path.join(d, name), line, "installed")
                        continue
                    p = os.path.join(d, name)
                    with open(p, "w", encoding = "utf-8") as f:
                        f.write(f"#!/bin/sh\necho '{line}'\n")
                    os.chmod(p, 0o755)
                script = "set -euo pipefail\n" + script_body + '\nprintf "TAG:%s\\n" "$_rocm_tag"\n'
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                r = _run_bash_script(shell, script, env = env, capture_output = True, text = True)
                assert r.returncode == 0, r.stderr
                assert r.stdout.strip() == "TAG:rocm6.4", (
                    f"{winner} reported 6.4 while every other source reported 5.7, "
                    f"but detection resolved {r.stdout.strip()}"
                )

    def test_debian_split_runtime_uses_installed_hsa_runtime_package(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the version chain")
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")

        with tempfile.TemporaryDirectory() as d:
            rocm_prefix = os.path.join(d, "rocm")
            script_body = self._rocm_version_detection_script(source, rocm_prefix)

            hipconfig = os.path.join(d, "hipconfig")
            with open(hipconfig, "w", encoding = "utf-8") as f:
                f.write("#!/bin/sh\necho '5.7.31921-0'\n")
            os.chmod(hipconfig, 0o755)

            _write_dpkg_query_stub(
                os.path.join(d, "dpkg-query"),
                "1:6.1.2-2",
                "installed",
                package = "libhsa-runtime64-1",
            )

            for name in ("amd-smi", "rpm"):
                p = os.path.join(d, name)
                with open(p, "w", encoding = "utf-8") as f:
                    f.write("#!/bin/sh\nexit 1\n")
                os.chmod(p, 0o755)

            script = "set -euo pipefail\n" + script_body + '\nprintf "TAG:%s\\n" "$_rocm_tag"\n'
            env = dict(
                os.environ,
                PATH = d + os.pathsep + os.environ.get("PATH", ""),
            )
            r = _run_bash_script(
                shell,
                script,
                env = env,
                capture_output = True,
                text = True,
            )
            assert r.returncode == 0, r.stderr
            assert r.stdout.strip() == "TAG:rocm6.1", r.stdout

    def test_removed_dpkg_rocm_core_cannot_pick_the_wheels(self):
        """A removed (config-files) rocm-core keeps its old version and would win."""
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the version chain")
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        for status, expected in (("config-files", "TAG:rocm6.1"), ("installed", "TAG:rocm7.0")):
            with tempfile.TemporaryDirectory() as d:
                rocm_prefix = os.path.join(d, "rocm")
                script_body = self._rocm_version_detection_script(source, rocm_prefix)
                os.makedirs(os.path.join(rocm_prefix, ".info"), exist_ok = True)
                with open(
                    os.path.join(rocm_prefix, ".info", "version"), "w", encoding = "utf-8"
                ) as f:
                    f.write("6.1.2-98\n")
                _write_dpkg_query_stub(os.path.join(d, "dpkg-query"), "1:7.0.0-1", status)
                # Silence the rest so a real ROCm on the test host cannot answer.
                for name in ("amd-smi", "hipconfig", "rpm"):
                    p = os.path.join(d, name)
                    with open(p, "w", encoding = "utf-8") as f:
                        f.write("#!/bin/sh\nexit 1\n")
                    os.chmod(p, 0o755)
                script = "set -euo pipefail\n" + script_body + '\nprintf "TAG:%s\\n" "$_rocm_tag"\n'
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                r = _run_bash_script(shell, script, env = env, capture_output = True, text = True)
                assert r.returncode == 0, r.stderr
                assert r.stdout.strip() == expected, (
                    f"dpkg rocm-core 7.0 in state {status!r} next to a 6.1 version file "
                    f"resolved {r.stdout.strip()}, expected {expected}"
                )

    def test_cuda_precedence(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        body = _extract_sh_function_body(source, "get_torch_index_url")
        nvidia_call = body.find("_has_usable_nvidia_gpu")
        # _nvidia_detected, not -z $_smi: proc-only NVIDIA hosts have no nvidia-smi.
        no_nvidia_branch = body.find('if [ "$_nvidia_detected" -eq 0 ]')
        if no_nvidia_branch < 0:
            no_nvidia_branch = body.find('if [ -z "$_smi" ]')
        assert nvidia_call >= 0, "get_torch_index_url should call _has_usable_nvidia_gpu"
        assert no_nvidia_branch >= 0, "get_torch_index_url should gate ROCm on no-nvidia branch"
        assert (
            nvidia_call < no_nvidia_branch
        ), "NVIDIA detection should run before the no-NVIDIA branch"

        assert (
            body.find("_has_amd_rocm_gpu", no_nvidia_branch) > no_nvidia_branch
        ), "ROCm detection should sit inside the 'no NVIDIA' branch"

        # Drop comments (they name the probe) and join continuations (guard and probe straddle a backslash).
        lines = [
            line
            for line in body[:no_nvidia_branch].splitlines()
            if not line.lstrip().startswith("#")
        ]
        statement, guarded = [], []
        for line in lines:
            statement.append(line)
            if not line.rstrip().endswith("\\"):
                guarded.append(" ".join(statement))
                statement = []
        for stmt in guarded:
            if "_has_amd_rocm_gpu" not in stmt:
                continue
            assert "_rocm_torch_explicitly_requested" in stmt, (
                "an AMD probe before the no-NVIDIA branch must be guarded by "
                f"_rocm_torch_explicitly_requested, got: {stmt.strip()!r}"
            )

    def test_bitsandbytes_amd_install(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert "bitsandbytes" in source
        assert "rocm*)" in source

    def test_cpu_hint_mentions_amd(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert "ROCm" in source

    def test_rocm72_supported_future_capped(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert 'echo "$_base/rocm7.2"' in source
        assert "_rocm_bnb_compatible_generic_tag" in source
        assert "rocm6.*" in source
        assert "rocm7.0" in source
        assert "rocm7.1" in source
        assert "rocm7.2" in source

    def test_rocm_tag_validation_guard_exists(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert "rocm[1-9]*.[0-9]*)" in source
        assert '_rocm_tag=""' in source

    def test_dpkg_epoch_handling(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        assert 'sub(/^[0-9]+:/, "", v)' in source

    def test_no_double_bracket_in_rocm_block(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("get_torch_index_url()")
        func_end = source.find("\n}", func_start)
        func_body = source[func_start:func_end]
        import re

        for i, line in enumerate(func_body.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            cleaned = re.sub(r"\[\[:[a-z]+:\]\]", "", line)
            assert "[[" not in cleaned, f"get_torch_index_url line {i} uses non-POSIX [["

    def test_no_arithmetic_expansion_in_rocm_block(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("get_torch_index_url()")
        func_end = source.find("\n}", func_start)
        func_body = source[func_start:func_end]
        for i, line in enumerate(func_body.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            assert (
                "((" not in line or "))" not in line or "$(()" in line
            ), f"get_torch_index_url line {i} may use non-POSIX (( ))"

    def test_macos_returns_cpu_before_rocm_check(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("get_torch_index_url()")
        func_body = source[func_start:]
        darwin_pos = func_body.find("Darwin")
        rocm_pos = func_body.find("amd-smi")
        assert darwin_pos < rocm_pos, "macOS check should come before ROCm detection"

    def test_unsloth_torch_backend_exported_after_get_torch_index_url(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        torch_url_pos = source.find("TORCH_INDEX_URL=$(get_torch_index_url)")
        # The export itself, since a comment above the block mentions the name too.
        backend_pos = source.find("export UNSLOTH_TORCH_BACKEND=")
        assert backend_pos > 0, "UNSLOTH_TORCH_BACKEND must be set in install.sh"
        assert (
            backend_pos > torch_url_pos
        ), "UNSLOTH_TORCH_BACKEND must be set AFTER TORCH_INDEX_URL is resolved"
        assert '"cuda"' in source[backend_pos : backend_pos + 500]
        assert '"rocm"' in source[backend_pos : backend_pos + 500]
        assert '"cpu"' in source[backend_pos : backend_pos + 500]
        assert "export UNSLOTH_TORCH_BACKEND" in source

    def test_kfd_sysfs_amd_vendor_check_in_has_amd_rocm_gpu(self):
        """nvidia-open registers KFD nodes too."""
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_body = _extract_sh_function_body(source, "_has_amd_rocm_gpu")
        assert (
            "vendor_id" in func_body
        ), "_has_amd_rocm_gpu sysfs fallback must check vendor_id to exclude NVIDIA KFD nodes"
        assert (
            "4098" in func_body
        ), "_has_amd_rocm_gpu sysfs fallback must require AMD vendor_id 4098 (0x1002)"

    def test_kfd_awk_vendor_check_is_per_line(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_body = _extract_sh_function_body(source, "_has_amd_rocm_gpu")
        assert "$2 == 4098" in func_body, (
            "_has_amd_rocm_gpu KFD awk must match `vendor_id 4098` as a single-line "
            "condition so no per-node state can leak across KFD nodes"
        )
        assert "/gpu_id/" not in func_body, (
            "_has_amd_rocm_gpu KFD awk must not key on a gpu_id line: gpu_id is a "
            "sibling sysfs file, not a line in properties, so it never matches there"
        )

    def test_setup_sh_kfd_awk_matches_install_sh(self):
        source = (PACKAGE_ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
        assert (
            "$2 == 4098" in source
        ), "setup.sh KFD awk must match `vendor_id 4098` as a single-line condition"
        assert (
            "/gpu_id/" not in source
        ), "setup.sh KFD awk must not key on a gpu_id line inside properties"

    def test_kfd_only_torch_falls_back_to_cpu(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        body = _extract_sh_function_body(source, "get_torch_index_url")
        probe = body.find("_amd_gfx_probe=$(_probe_amd_gfx_arch)")
        assert probe >= 0, "get_torch_index_url must probe the gfx arch before picking a rocm index"
        helper = _extract_sh_function_body(source, "_probe_amd_gfx_arch")
        assert helper, "install.sh must define the shared _probe_amd_gfx_arch helper"
        assert (
            "rocminfo 2>/dev/null) | grep -oE 'gfx" in helper
        ), "probe must read gfx from rocminfo"
        assert (
            "amd-smi list 2>/dev/null) | grep -oE 'gfx" in helper
        ), "probe must read gfx from amd-smi"
        # Clearing the masks keeps ROCR_VISIBLE_DEVICES=-1 from blinding KFD detection.
        assert (
            '_pg_strip="ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES"' in helper
        ), "the gfx probe must clear the visibility masks so a mask can't force CPU"
        assert "unset $_pg_strip" in helper, "the strip list must reach unset"
        cpu_guard = body.find('if [ -z "$_amd_gfx_probe" ]')
        assert cpu_guard >= 0, "unreadable gfx must fall back to CPU"
        assert cpu_guard < body.find(
            "_rocm_tag="
        ), "the gfx gate must run before the ROCm version/index selection"

    def test_kfd_only_llama_requires_hipcc(self):
        source = (PACKAGE_ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
        idx = source.find("_PREBUILT_CMD+=(--has-rocm)")
        assert idx >= 0, "setup.sh must still be able to forward --has-rocm"
        window = source[max(0, idx - 900) : idx]
        assert (
            "hipcc" in window
        ), "the gfx-unknown --has-rocm branch must gate on hipcc (a usable HIP toolchain)"
        assert (
            "command -v hipcc" in window or "/opt/rocm/bin/hipcc" in window
        ), "hipcc presence must be checked via command -v or the rocm bin path"
        assert (
            "/opt/rocm-*/bin/hipcc" in window
        ), "the hipcc gate must also accept a versioned /opt/rocm-*/bin/hipcc toolchain"

    def test_gfx_unknown_guard_honors_override(self):
        source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
        helper = _extract_sh_function_body(source, "_probe_amd_gfx_arch")
        assert helper, "install.sh must define the shared _probe_amd_gfx_arch helper"
        seed = helper.find("$(printf")
        assert seed >= 0, "the gfx probe must seed from UNSLOTH_ROCM_GFX_ARCH"
        assert "UNSLOTH_ROCM_GFX_ARCH" in helper[seed : seed + 80]
        assert seed < helper.find(
            "rocminfo 2>/dev/null) | grep -oE 'gfx"
        ), "the override must be read before probing rocminfo"
        body = _extract_sh_function_body(source, "get_torch_index_url")
        call = body.find("_amd_gfx_probe=$(_probe_amd_gfx_arch)")
        assert call >= 0, "get_torch_index_url must call the shared probe"
        assert call < body.find(
            'if [ -z "$_amd_gfx_probe" ]; then'
        ), "the probe must run before the CPU fallback guard"

    def test_gfx_override_seeds_reroute_without_tools(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the probe block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        block = re.search(
            r'^        _gfx_all=\$\(printf[^\n]*\n.*?(?=^        _strix_gfx="")',
            source,
            re.S | re.M,
        )
        assert block, "could not extract the gfx-detection block"
        with tempfile.TemporaryDirectory() as d:
            for name in ("rocminfo", "amd-smi"):
                p = os.path.join(d, name)
                with open(p, "w", encoding = "utf-8") as f:
                    f.write("#!/bin/sh\nexit 0\n")
                os.chmod(p, 0o755)
            script = (
                'set -euo pipefail\nHIP_VISIBLE_DEVICES=""\nROCR_VISIBLE_DEVICES=""\n'
                + block.group(0)
                + '\nprintf "OK:%s\\n" "$_gfx_all"\n'
            )

            def run(**extra):
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""), **extra)
                return _run_bash_script(shell, script, env = env, capture_output = True, text = True)

            r = run(UNSLOTH_ROCM_GFX_ARCH = "GFX1151")
            assert r.returncode == 0, f"override probe aborted: {r.stderr}"
            assert "OK:gfx1151" in r.stdout, f"override not honoured/lowercased: {r.stdout!r}"
            r2 = run()
            assert r2.returncode == 0, f"empty probe aborted: {r2.stderr}"
            assert (
                "OK:\n" in r2.stdout or r2.stdout.strip() == "OK:"
            ), f"no override + no tools must leave gfx empty: {r2.stdout!r}"

    def test_gfx_probe_ignores_visibility_mask(self):
        """KFD ignores env masks, but rocminfo honours them."""
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the probe block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        probe_fn = _extract_sh_function_body(source, "_probe_amd_gfx_arch")
        assert probe_fn, "could not extract _probe_amd_gfx_arch"
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "rocminfo"), "w", encoding = "utf-8") as f:
                f.write(
                    "#!/bin/sh\n"
                    'if [ "${ROCR_VISIBLE_DEVICES:-}" = "-1" ]; then echo "no agents"; exit 0; fi\n'
                    'echo "  Name:  gfx1151"\n'
                )
            os.chmod(os.path.join(d, "rocminfo"), 0o755)
            script = (
                "set -euo pipefail\n"
                "_ensure_rocm_probe_env() { :; }\n"
                + probe_fn
                + '\n_amd_gfx_probe=$(_probe_amd_gfx_arch)\nprintf "OK:%s\\n" "$_amd_gfx_probe"\n'
            )

            def run(**extra):
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""), **extra)
                return _run_bash_script(shell, script, env = env, capture_output = True, text = True)

            r = run(ROCR_VISIBLE_DEVICES = "-1")
            assert r.returncode == 0, f"masked probe aborted: {r.stderr}"
            assert (
                "OK:gfx1151" in r.stdout
            ), f"a visibility mask must not blind the gfx probe: {r.stdout!r}"

    def test_kfd_only_inferable_gfx_defers_to_reroute(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute get_torch_index_url")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        fn = _extract_sh_function_body(source, "get_torch_index_url")
        probe_fn = _extract_sh_function_body(source, "_probe_amd_gfx_arch")
        family_fn = _extract_sh_function_body(source, "_amd_arch_index_family_for_gfx")
        arch_fns = "\n".join(
            _extract_sh_function_body(source, _n)
            for _n in (
                "_amd_probe_arches",
                "_amd_agreed_index_family",
                "_amd_sole_index_arch",
            )
        )
        assert fn and probe_fn and family_fn and arch_fns
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "uname"), "w", encoding = "utf-8", newline = "\n") as f:
                f.write('#!/bin/sh\ncase "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
            for name in ("rocminfo", "amd-smi"):
                with open(os.path.join(d, name), "w", encoding = "utf-8", newline = "\n") as f:
                    f.write("#!/bin/sh\nexit 0\n")
            for name in ("uname", "rocminfo", "amd-smi"):
                os.chmod(os.path.join(d, name), 0o755)

            def run(infer_stub):
                script = (
                    "set -euo pipefail\n"
                    "_ensure_rocm_probe_env() { :; }\n"
                    "_trim_index_path_slashes() { printf '%s\\n' \"$1\"; }\n"
                    "_has_usable_nvidia_gpu() { return 1; }\n"
                    "_has_amd_rocm_gpu() { return 0; }\n"
                    + infer_stub
                    + "\n"
                    + probe_fn
                    + "\n"
                    + family_fn
                    + "\n"
                    + arch_fns
                    + "\n"
                    + fn
                    + "\n"
                    "get_torch_index_url\n"
                )
                # Run from a file, not -c: Windows bash mangles multi-KB -c strings.
                sp = os.path.join(d, "gtiu.sh")
                with open(sp, "w", encoding = "utf-8", newline = "\n") as f:
                    f.write(script)
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                for var in (
                    "UNSLOTH_ROCM_GFX_ARCH",
                    "UNSLOTH_TORCH_INDEX_URL",
                    "UNSLOTH_TORCH_INDEX_FAMILY",
                    "UNSLOTH_PYTORCH_MIRROR",
                    "ROCR_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                ):
                    env.pop(var, None)
                return subprocess.run(
                    [shell, sp.replace("\\", "/")], env = env, capture_output = True, text = True
                )

            r = run("_infer_linux_amd_gfx_arch() { echo gfx1100; }")
            assert r.returncode == 0, f"inferable case aborted: {r.stderr}"
            assert r.stdout.strip().endswith(
                "/cpu"
            ), f"must hand */cpu to the reroute: {r.stdout!r}"
            assert (
                "inferring gfx1100" in r.stderr
            ), f"must announce the inference handoff: {r.stderr!r}"
            assert (
                "installing CPU-only PyTorch" not in r.stderr
            ), f"must not promise a CPU-only install the reroute will override: {r.stderr!r}"
            r2 = run("_infer_linux_amd_gfx_arch() { return 1; }")
            assert r2.returncode == 0, f"uninferable case aborted: {r2.stderr}"
            assert r2.stdout.strip().endswith("/cpu")
            assert (
                "installing CPU-only PyTorch" in r2.stderr
            ), f"uninferable gfx must keep the actionable CPU warning: {r2.stderr!r}"
            r3 = run("_infer_linux_amd_gfx_arch() { echo gfx906; }")
            assert r3.returncode == 0, f"unsupported-family case aborted: {r3.stderr}"
            assert r3.stdout.strip().endswith("/cpu")
            assert (
                "installing CPU-only PyTorch" in r3.stderr
            ), f"an inferred arch with no wheel family must keep the CPU warning: {r3.stderr!r}"

    def test_no_version_cpu_warning_respects_gfx_override(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute get_torch_index_url")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        fn = _extract_sh_function_body(source, "get_torch_index_url")
        probe_fn = _extract_sh_function_body(source, "_probe_amd_gfx_arch")
        family_fn = _extract_sh_function_body(source, "_amd_arch_index_family_for_gfx")
        bnb_floor_constant = re.search(r"^_ROCM_BNB_GENERIC_FLOOR_TAG=.*$", source, re.M)
        bnb_floor_fn = _extract_sh_function_body(source, "_rocm_bnb_compatible_generic_tag")
        arch_fns = "\n".join(
            _extract_sh_function_body(source, _n)
            for _n in (
                "_amd_probe_arches",
                "_amd_agreed_index_family",
                "_amd_sole_index_arch",
            )
        )
        # Without version helpers, the guarded assignment swallows 127 and gives a false pass.
        version_fns = [
            _extract_sh_function_body(source, name)
            for name in (
                "_rocm_tag_from_amd_smi",
                "_rocm_tag_from_version_file",
                "_rocm_tag_from_hipconfig",
                "_rocm_tag_from_dpkg",
                "_rocm_tag_from_rpm",
                "_highest_rocm_tag",
                "_detect_rocm_version_tag",
            )
        ]
        assert fn and probe_fn and family_fn and arch_fns and bnb_floor_constant and bnb_floor_fn
        assert all(version_fns), "ROCm version helpers not found in install.sh"
        with tempfile.TemporaryDirectory() as d:
            # The version file is read in _rocm_tag_from_version_file, so rewrite the helper text.
            version_fns = [
                body.replace("/opt/rocm/.info/version", Path(d, "no-rocm-version").as_posix())
                for body in version_fns
            ]
            with open(os.path.join(d, "uname"), "w", encoding = "utf-8", newline = "\n") as f:
                f.write('#!/bin/sh\ncase "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
            # A dev box with real hipconfig/dpkg would resolve a version otherwise.
            with open(os.path.join(d, "amd-smi"), "w", encoding = "utf-8", newline = "\n") as f:
                f.write("#!/bin/sh\nexit 0\n")
            for name in ("hipconfig", "dpkg-query", "rpm"):
                with open(os.path.join(d, name), "w", encoding = "utf-8", newline = "\n") as f:
                    f.write("#!/bin/sh\nexit 1\n")
            for name in ("uname", "amd-smi", "hipconfig", "dpkg-query", "rpm"):
                os.chmod(os.path.join(d, name), 0o755)
            script = (
                "set -euo pipefail\n"
                "_ensure_rocm_probe_env() { :; }\n"
                "_trim_index_path_slashes() { printf '%s\\n' \"$1\"; }\n"
                "_has_usable_nvidia_gpu() { return 1; }\n"
                "_has_amd_rocm_gpu() { return 0; }\n"
                "_infer_linux_amd_gfx_arch() { return 1; }\n"
                + probe_fn
                + "\n"
                + family_fn
                + "\n"
                + arch_fns
                + "\n"
                + "\n".join(version_fns)
                + "\n"
                + bnb_floor_constant.group(0)
                + "\n"
                + bnb_floor_fn
                + "\n"
                + fn
                + "\n"
                "get_torch_index_url\n"
            )
            sp = os.path.join(d, "gtiu.sh")
            with open(sp, "w", encoding = "utf-8", newline = "\n") as f:
                f.write(script)

            def run(rocminfo_body, **extra):
                with open(os.path.join(d, "rocminfo"), "w", encoding = "utf-8", newline = "\n") as f:
                    f.write("#!/bin/sh\n" + rocminfo_body)
                os.chmod(os.path.join(d, "rocminfo"), 0o755)
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""), **extra)
                for var in (
                    "UNSLOTH_TORCH_INDEX_URL",
                    "UNSLOTH_TORCH_INDEX_FAMILY",
                    "UNSLOTH_PYTORCH_MIRROR",
                    "ROCR_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                ):
                    env.pop(var, None)
                if "UNSLOTH_ROCM_GFX_ARCH" not in extra:
                    env.pop("UNSLOTH_ROCM_GFX_ARCH", None)
                return subprocess.run(
                    [shell, sp.replace("\\", "/")], env = env, capture_output = True, text = True
                )

            r = run("exit 0\n", UNSLOTH_ROCM_GFX_ARCH = "gfx1151")
            assert r.returncode == 0, f"override case aborted: {r.stderr}"
            assert r.stdout.strip().endswith("/cpu")
            assert (
                "falling back to CPU-only PyTorch" not in r.stderr
            ), f"a supported override must not get the false CPU warning: {r.stderr!r}"
            assert (
                "UNSLOTH_ROCM_GFX_ARCH=gfx1151 is set" in r.stderr
            ), f"the override deferral must be announced: {r.stderr!r}"
            r2 = run("exit 0\n", UNSLOTH_ROCM_GFX_ARCH = "gfx906")
            assert r2.returncode == 0, f"unsupported-override case aborted: {r2.stderr}"
            assert (
                "falling back to CPU-only PyTorch" in r2.stderr
            ), f"an unmappable override must keep the CPU warning: {r2.stderr!r}"
            # gfx1151 has its own index, so a missing version is a detection miss, not a decision.
            r3 = run('echo "  Name:  gfx1151"\n')
            assert r3.returncode == 0, f"readable-gfx case aborted: {r3.stderr}"
            assert r3.stdout.strip().endswith("/cpu")
            assert (
                "falling back to CPU-only PyTorch" not in r3.stderr
            ), f"a mapped arch must not get the CPU warning: {r3.stderr!r}"
            assert (
                "routing to AMD per-arch wheels" in r3.stderr
            ), f"a mapped arch with no version defers to the reroute: {r3.stderr!r}"
            # No per-arch index: picking a generic leaf needs a version.
            r4 = run('echo "  Name:  gfx906"\n')
            assert r4.returncode == 0, f"unmapped readable-gfx case aborted: {r4.stderr}"
            assert (
                "falling back to CPU-only PyTorch" in r4.stderr
            ), f"an unmapped arch without a version keeps the CPU warning: {r4.stderr!r}"

    def test_reroute_gate_covers_kfd_only(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the reroute block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        block = re.search(
            r'^if \[ "\$_torch_index_pinned" = false \] && \[ "\$SKIP_TORCH" = false \] && \\\n'
            r".*?^fi\n",
            source,
            re.S | re.M,
        )
        assert block, "could not extract the runtime-less reroute block"
        family_fn = _extract_sh_function_body(source, "_amd_arch_index_family_for_gfx")
        arch_fns = "\n".join(
            _extract_sh_function_body(source, _n)
            for _n in (
                "_amd_probe_arches",
                "_amd_agreed_index_family",
                "_amd_sole_index_arch",
            )
        )
        assert family_fn and arch_fns
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "uname"), "w", encoding = "utf-8", newline = "\n") as f:
                f.write('#!/bin/sh\ncase "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
            os.chmod(os.path.join(d, "uname"), 0o755)

            def run(gpu_stub, probe_stub):
                script = (
                    "set -euo pipefail\n"
                    "_has_usable_nvidia_gpu() { return 1; }\n"
                    f"_has_amd_rocm_gpu() {{ {gpu_stub}; }}\n"
                    f"_probe_amd_gfx_arch() {{ {probe_stub}; }}\n"
                    "_infer_linux_amd_gfx_arch() { echo gfx1100; }\n"
                    "_strip_index_url_credentials() { printf '%s\\n' \"$1\"; }\n"
                    + family_fn
                    + "\n"
                    + arch_fns
                    + "\n"
                    "_torch_index_pinned=false\nSKIP_TORCH=false\n_ARCH=x86_64\n"
                    "TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu\n"
                    + block.group(0)
                    + 'printf "URL:%s GFX:%s\\n" "$TORCH_INDEX_URL" "${UNSLOTH_ROCM_GFX_ARCH:-}"\n'
                )
                # Run from a file, not -c: Windows bash mangles multi-KB -c strings.
                sp = os.path.join(d, "reroute.sh")
                with open(sp, "w", encoding = "utf-8", newline = "\n") as f:
                    f.write(script)
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                for var in ("UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_AMD_ROCM_MIRROR"):
                    env.pop(var, None)
                return subprocess.run(
                    [shell, sp.replace("\\", "/")], env = env, capture_output = True, text = True
                )

            r = run("return 0", "printf '\\n'")
            assert r.returncode == 0, f"kfd-only reroute aborted: {r.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx110X-all/ GFX:gfx1100" in r.stdout
            ), f"KFD-only host must reach the AMD arch index: {r.stdout!r}"
            # KFD visibility is what detected this host, so do not claim /dev/kfd is missing.
            assert (
                "ROCm runtime not visible" not in r.stderr
            ), f"KFD-only reroute must not claim /dev/kfd is missing: {r.stderr!r}"
            assert (
                "visible via the kernel driver (KFD)" in r.stderr
            ), f"KFD-only reroute must name the tooling gap: {r.stderr!r}"
            r2 = run("return 0", "echo gfx1151")
            assert r2.returncode == 0, f"readable-gfx case aborted: {r2.stderr}"
            assert (
                "URL:https://download.pytorch.org/whl/cpu GFX:" in r2.stdout
            ), f"a deliberate CPU fallback must not be rerouted: {r2.stdout!r}"
            r3 = run("return 1", "printf '\\n'")
            assert r3.returncode == 0, f"undetected-GPU case aborted: {r3.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx110X-all/ GFX:gfx1100" in r3.stdout
            ), f"the original undetected-GPU reroute must keep working: {r3.stdout!r}"
            assert (
                "ROCm runtime not visible" in r3.stderr
            ), f"a truly runtime-invisible host keeps the original diagnostic: {r3.stderr!r}"

    @staticmethod
    def _family_for_probed(arch):
        return {"gfx1151": "gfx1151", "gfx1100": "gfx110X-all"}.get(arch, "")

    def test_no_version_reroute_routes_on_the_probed_arch(self):
        """Route on the probed arch, not lspci names: APU+dGPU hosts differ (unslothai#8731)."""
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the reroute block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        block = re.search(
            r'^if \[ "\$_torch_index_pinned" = false \] && \[ "\$SKIP_TORCH" = false \] && \\\n'
            r".*?^fi\n",
            source,
            re.S | re.M,
        )
        assert block, "could not extract the runtime-less reroute block"
        family_fn = _extract_sh_function_body(source, "_amd_arch_index_family_for_gfx")
        arch_fns = "\n".join(
            _extract_sh_function_body(source, _n)
            for _n in (
                "_amd_probe_arches",
                "_amd_agreed_index_family",
                "_amd_sole_index_arch",
            )
        )
        assert family_fn and arch_fns
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "uname"), "w", encoding = "utf-8", newline = "\n") as f:
                f.write('#!/bin/sh\ncase "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
            os.chmod(os.path.join(d, "uname"), 0o755)

            def run(
                no_version_state,
                probed_first,
                probe_stub = "echo gfx1151",
                probed_family = None,
                inferred = "gfx1100",
                override = "",
            ):
                script = (
                    "set -euo pipefail\n"
                    "_has_usable_nvidia_gpu() { return 1; }\n"
                    "_has_amd_rocm_gpu() { return 0; }\n"
                    f"_probe_amd_gfx_arch() {{ {probe_stub}; }}\n"
                    f"_infer_linux_amd_gfx_arch() {{ echo {inferred}; }}\n"
                    "_strip_index_url_credentials() { printf '%s\\n' \"$1\"; }\n"
                    + family_fn
                    + "\n"
                    + arch_fns
                    + "\n"
                    "_torch_index_pinned=false\nSKIP_TORCH=false\n_ARCH=x86_64\n"
                    f"_amd_no_rocm_version_reroute={no_version_state}\n"
                    f'_amd_probed_gfx_first="{probed_first}"\n'
                    f'_amd_probed_family="{probed_family if probed_family is not None else self._family_for_probed(probed_first)}"\n'
                    "TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu\n"
                    + block.group(0)
                    + 'printf "URL:%s GFX:%s\\n" "$TORCH_INDEX_URL" "${UNSLOTH_ROCM_GFX_ARCH:-}"\n'
                )
                sp = os.path.join(d, "reroute_probe.sh")
                with open(sp, "w", encoding = "utf-8", newline = "\n") as f:
                    f.write(script)
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                for var in ("UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_AMD_ROCM_MIRROR"):
                    env.pop(var, None)
                if override:
                    env["UNSLOTH_ROCM_GFX_ARCH"] = override
                return subprocess.run(
                    [shell, sp.replace("\\", "/")], env = env, capture_output = True, text = True
                )

            r = run("true", "gfx1151")
            assert r.returncode == 0, f"no-version reroute aborted: {r.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx1151/ GFX:gfx1151" in r.stdout
            ), f"the probed arch must win over lspci inference here: {r.stdout!r}"
            r_bad = run("true", "gfx1033", probed_family = "gfx103X-all")
            assert r_bad.returncode == 0, f"gfx1033 no-version reroute aborted: {r_bad.stderr}"
            assert (
                "URL:https://download.pytorch.org/whl/cpu GFX:\n" in r_bad.stdout
            ), f"the no-version reroute must not bypass the gfx1033 gate: {r_bad.stdout!r}"
            # setup.sh prefers UNSLOTH_ROCM_GFX_ARCH and would build llama.cpp for a guessed card.
            r_pair = run("true", "", probed_family = "gfx120X-all")
            assert r_pair.returncode == 0, f"same-family pair aborted: {r_pair.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx120X-all/ GFX:\n" in r_pair.stdout
            ), f"a same-family pair routes but must not export a card: {r_pair.stdout!r}"
            r_mixed = run("true", "", probed_family = "gfx103X-all")
            assert r_mixed.returncode == 0, f"mixed gfx103X pair aborted: {r_mixed.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx103X-all/ GFX:\n" in r_mixed.stdout
            ), f"a healthy same-family GPU beside gfx1033 must keep ROCm: {r_mixed.stdout!r}"
            r2 = run("false", "", probe_stub = "printf '\\n'")
            assert r2.returncode == 0, f"inferred-arch case aborted: {r2.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx110X-all/ GFX:gfx1100" in r2.stdout
            ), f"an empty-probe reroute keeps the inferred arch: {r2.stdout!r}"
            r3 = run("false", "")
            assert r3.returncode == 0, f"deliberate-fallback case aborted: {r3.stderr}"
            assert (
                "URL:https://download.pytorch.org/whl/cpu GFX:" in r3.stdout
            ), f"a deliberate CPU fallback must stay un-rerouted: {r3.stdout!r}"
            # The index case table has no arm for the :sramecc+:xnack- suffix.
            r4 = run(
                "false",
                "",
                inferred = "gfx1201:sramecc+:xnack-",
                override = "gfx1201:sramecc+:xnack-",
            )
            assert r4.returncode == 0, f"suffixed override aborted: {r4.stderr}"
            assert (
                "URL:https://repo.amd.com/rocm/whl/gfx120X-all/ GFX:gfx1201" in r4.stdout
            ), f"a gcnArchName suffix must not cost the reroute: {r4.stdout!r}"

    def test_get_torch_index_url_uses_nvidia_detected_flag(self):
        sh_path = PACKAGE_ROOT / "install.sh"
        source = sh_path.read_text(encoding = "utf-8")
        func_start = source.find("get_torch_index_url()")
        func_end = source.find("\n}", func_start)
        func_body = source[func_start:func_end]
        assert "_nvidia_detected" in func_body, (
            "get_torch_index_url must use a _nvidia_detected flag (separate from "
            "_smi) so that proc-only NVIDIA detection still selects CUDA wheels"
        )
        assert (
            '_nvidia_detected" -eq 0' in func_body or "_nvidia_detected" in func_body
        ), "get_torch_index_url AMD branch must be skipped when _nvidia_detected=1"


class TestLiveRegression:
    def test_get_torch_index_url_returns_cuda_on_nvidia(self):
        import shutil

        if not shutil.which("nvidia-smi"):
            pytest.skip("No nvidia-smi available")
        # nvidia-smi may exist without a driver and list no GPU.
        check = subprocess.run(
            [
                "bash",
                "-c",
                "nvidia-smi -L 2>/dev/null | awk '/^GPU[[:space:]]+[0-9]+:/{f=1} END{exit !f}'",
            ],
            capture_output = True,
        )
        if check.returncode != 0:
            pytest.skip("nvidia-smi is on PATH but no GPU is listed")

        sh_path = PACKAGE_ROOT / "install.sh"
        extract_cmd = (
            f"sed -n '/^_has_amd_rocm_gpu()/,/^}}$/p; "
            f"/^_has_usable_nvidia_gpu()/,/^}}$/p; "
            f"/^get_torch_index_url()/,/^}}$/p' '{sh_path}'"
        )
        result = subprocess.run(
            ["bash", "-c", f'eval "$({extract_cmd})"; get_torch_index_url'],
            capture_output = True,
            text = True,
            timeout = 30,
        )
        if result.returncode != 0:
            pytest.skip("Could not extract get_torch_index_url for live test")
        url = result.stdout.strip()
        assert "cu1" in url or "cuda" in url.lower(), f"Expected CUDA URL, got: {url}"


_WORKER_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "training" / "worker.py"
_EXPORT_WORKER_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "export" / "worker.py"
_TORCHAO_STUB_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "_torchao_stub.py"
_EMBEDDINGS_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "rag" / "embeddings.py"
_WHEEL_UTILS_PATH = PACKAGE_ROOT / "studio" / "backend" / "utils" / "wheel_utils.py"


class TestWorkerRocmMambaSsm:
    def test_probe_returns_hip_version_field(self):
        assert "hip_version" in _WHEEL_UTILS_PATH.read_text(encoding = "utf-8")
        assert "hip_version" in _WORKER_PATH.read_text(encoding = "utf-8")

    def test_probe_script_has_getattr_hip(self):
        source = _WHEEL_UTILS_PATH.read_text(encoding = "utf-8")
        assert "getattr(torch.version, 'hip', None)" in source

    def test_direct_wheel_url_returns_none_without_cuda_major(self, monkeypatch):
        _worker_spec = importlib.util.spec_from_file_location("test_worker", _WORKER_PATH)
        assert _worker_spec is not None and _worker_spec.loader is not None
        worker_mod = importlib.util.module_from_spec(_worker_spec)

        # Via monkeypatch so the fake 'utils' is undone for later tests.
        loggers_mock = MagicMock()
        loggers_mock.get_logger = MagicMock(return_value = MagicMock())
        monkeypatch.setitem(sys.modules, "structlog", MagicMock())
        monkeypatch.setitem(sys.modules, "loggers", loggers_mock)
        monkeypatch.setitem(sys.modules, "utils", MagicMock())
        monkeypatch.setitem(sys.modules, "utils.hardware", MagicMock())

        try:
            _worker_spec.loader.exec_module(worker_mod)
        except Exception:
            pytest.skip("Could not load worker module in test environment")

        env_rocm = {
            "python_tag": "cp312",
            "torch_mm": "2.6",
            "cuda_major": "",
            "hip_version": "7.1.12345",
            "cxx11abi": "TRUE",
        }
        result = worker_mod.direct_wheel_url(
            filename_prefix = "causal_conv1d",
            package_version = "1.6.1",
            release_tag = "v1.6.1.post4",
            release_base_url = "https://github.com/Dao-AILab/causal-conv1d/releases/download",
            env = env_rocm,
        )
        assert result is None

    def test_hipcc_check_exists_in_source(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "hipcc" in source

    def test_rocm_source_build_status_message(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "Compiling" in source and "from source for ROCm" in source

    def test_rocm_build_failure_message(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "Failed to compile" in source and "for ROCm" in source

    def test_timeout_on_install(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "TimeoutExpired" in source
        assert "timeout" in source


class TestAmdGpuMonitoring:
    def test_amd_py_exists(self):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        assert amd_path.exists()

    def test_amd_py_has_required_functions(self):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        source = amd_path.read_text(encoding = "utf-8")
        assert "def get_physical_gpu_count" in source
        assert "def get_primary_gpu_utilization" in source
        assert "def get_visible_gpu_utilization" in source

    def test_amd_smi_json_parsing(self, monkeypatch):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        _amd_spec = importlib.util.spec_from_file_location("test_amd", amd_path)
        assert _amd_spec is not None and _amd_spec.loader is not None
        amd_mod = importlib.util.module_from_spec(_amd_spec)

        loggers_mock = MagicMock()
        loggers_mock.get_logger = MagicMock(return_value = MagicMock())
        monkeypatch.setitem(sys.modules, "loggers", loggers_mock)

        try:
            _amd_spec.loader.exec_module(amd_mod)
        except Exception:
            pytest.skip("Could not load amd module in test environment")

        gpu_data = {
            "usage": {"gfx_activity": "85"},
            "temperature": {"edge": "72"},
            "power": {
                "current_socket_power": "200.5",
                "power_cap": "300",
            },
            "vram": {
                "vram_used": 8192,  # MB
                "vram_total": 16384,
            },
        }
        metrics = amd_mod._extract_gpu_metrics(gpu_data)
        assert metrics["gpu_utilization_pct"] == 85.0
        assert metrics["temperature_c"] == 72.0
        assert metrics["power_draw_w"] == 200.5
        assert metrics["power_limit_w"] == 300.0
        assert metrics["vram_used_gb"] == round(8192 / 1024, 2)
        assert metrics["vram_total_gb"] == round(16384 / 1024, 2)
        assert metrics["vram_utilization_pct"] is not None
        assert metrics["power_utilization_pct"] is not None

    def test_amd_primary_gpu_with_mock(self, monkeypatch):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        _amd_spec = importlib.util.spec_from_file_location("test_amd2", amd_path)
        assert _amd_spec is not None and _amd_spec.loader is not None
        amd_mod = importlib.util.module_from_spec(_amd_spec)

        loggers_mock = MagicMock()
        loggers_mock.get_logger = MagicMock(return_value = MagicMock())
        monkeypatch.setitem(sys.modules, "loggers", loggers_mock)

        try:
            _amd_spec.loader.exec_module(amd_mod)
        except Exception:
            pytest.skip("Could not load amd module")

        # CI often sets CUDA_VISIBLE_DEVICES='', which hides every GPU.
        for var in (
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ):
            monkeypatch.delenv(var, raising = False)

        # amd-smi is gated off on Windows without a HIP SDK.
        monkeypatch.setenv("UNSLOTH_ENABLE_AMD_SMI", "1")

        mock_json = json.dumps(
            [
                {
                    "usage": {"gfx_activity": "50"},
                    "temperature": {"edge": "65"},
                    "power": {"current_socket_power": "150", "power_cap": "250"},
                    "vram": {"vram_used": 4096, "vram_total": 16384},
                }
            ]
        )
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = mock_json

        with patch.object(amd_mod.shutil, "which", return_value = "/usr/bin/amd-smi"):
            with patch.object(subprocess, "run", return_value = mock_result):
                result = amd_mod.get_primary_gpu_utilization()
        assert result["available"] is True
        assert result["gpu_utilization_pct"] == 50.0
        assert result["temperature_c"] == 65.0

    def test_amd_smi_not_found_returns_unavailable(self, monkeypatch):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        _amd_spec = importlib.util.spec_from_file_location("test_amd3", amd_path)
        assert _amd_spec is not None and _amd_spec.loader is not None
        amd_mod = importlib.util.module_from_spec(_amd_spec)

        loggers_mock = MagicMock()
        loggers_mock.get_logger = MagicMock(return_value = MagicMock())
        monkeypatch.setitem(sys.modules, "loggers", loggers_mock)

        try:
            _amd_spec.loader.exec_module(amd_mod)
        except Exception:
            pytest.skip("Could not load amd module")

        with (
            patch.dict(os.environ, {"UNSLOTH_ENABLE_AMD_SMI": "1"}),
            patch.object(subprocess, "run", side_effect = OSError("amd-smi not found")),
        ):
            result = amd_mod.get_primary_gpu_utilization()
        assert result["available"] is False

    def test_amd_timeout_returns_unavailable(self, monkeypatch):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        _amd_spec = importlib.util.spec_from_file_location("test_amd4", amd_path)
        assert _amd_spec is not None and _amd_spec.loader is not None
        amd_mod = importlib.util.module_from_spec(_amd_spec)

        loggers_mock = MagicMock()
        loggers_mock.get_logger = MagicMock(return_value = MagicMock())
        monkeypatch.setitem(sys.modules, "loggers", loggers_mock)

        try:
            _amd_spec.loader.exec_module(amd_mod)
        except Exception:
            pytest.skip("Could not load amd module")

        with (
            patch.dict(os.environ, {"UNSLOTH_ENABLE_AMD_SMI": "1"}),
            patch.object(
                subprocess,
                "run",
                side_effect = subprocess.TimeoutExpired("amd-smi", 5),
            ),
        ):
            result = amd_mod.get_primary_gpu_utilization()
        assert result["available"] is False


class TestHardwareAmdBranching:
    def test_hardware_imports_amd_module(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        assert "from . import amd" in source

    def test_hardware_branches_on_is_rocm_for_utilization(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def get_gpu_utilization")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "_smi_visible_utilization(" in func_body
        assert "_reconcile_rocm_unified_memory" in func_body
        helper_start = source.find("def _smi_visible_utilization")
        helper = source[helper_start : source.find("\ndef ", helper_start + 1)]
        assert re.search(r'_smi_query\(\s*"get_visible_gpu_utilization"', helper)
        smi = source[
            source.find("def _smi_query") : source.find("\ndef ", source.find("def _smi_query") + 1)
        ]
        assert "IS_ROCM" in smi
        assert "from . import amd" in smi

    def test_hardware_branches_on_is_rocm_for_visible(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def get_visible_gpu_utilization")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "_smi_visible_utilization(" in func_body
        helper_start = source.find("def _smi_visible_utilization")
        helper = source[helper_start : source.find("\ndef ", helper_start + 1)]
        assert re.search(r'_smi_query\(\s*"get_visible_gpu_utilization"', helper)
        smi = source[
            source.find("def _smi_query") : source.find("\ndef ", source.find("def _smi_query") + 1)
        ]
        assert "IS_ROCM" in smi
        assert "from . import amd" in smi

    def test_hardware_branches_on_is_rocm_for_physical_count(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def get_physical_gpu_count")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "IS_ROCM" in func_body
        assert "from . import amd" in func_body


class TestApplyGpuIdsRocmFallback:
    def test_apply_gpu_ids_falls_back_to_torch_version_hip(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def apply_gpu_ids")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert 'getattr(_torch.version, "hip", None)' in func_body

    def test_apply_gpu_ids_sets_hip_but_not_rocr_visible_devices(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def apply_gpu_ids")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert 'os.environ["HIP_VISIBLE_DEVICES"] = value' in func_body
        assert 'os.environ["ROCR_VISIBLE_DEVICES"] = value' not in func_body

    def test_apply_gpu_ids_rocm_fallback_is_guarded_by_try_except(self):
        hw_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"
        source = hw_path.read_text(encoding = "utf-8")
        func_start = source.find("def apply_gpu_ids")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "import torch as _torch" in func_body
        assert "except Exception" in func_body


class TestWindowsRocmWarning:
    def test_windows_amd_warning_in_source(self):
        source = _STACK_PATH.read_text(encoding = "utf-8")
        assert "AMD GPU detected" in source

    def test_windows_amd_warning_checks_hipinfo_or_amdsmi(self):
        source = _STACK_PATH.read_text(encoding = "utf-8")
        assert "hipinfo" in source
        assert "amd-smi" in source

    def test_windows_amd_warning_has_docs_link(self):
        source = _STACK_PATH.read_text(encoding = "utf-8")
        assert "unsloth.ai/docs/get-started/install/amd" in source


class TestIsRdnaExpansion:
    def test_is_rdna_source_has_rdna2(self):
        utils_path = PACKAGE_ROOT / "unsloth" / "kernels" / "utils.py"
        source = utils_path.read_text(encoding = "utf-8")
        func_start = source.find("def is_rdna()")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "gfx1030" in func_body
        assert "gfx1031" in func_body
        assert "gfx1032" in func_body
        assert "gfx1033" in func_body
        assert "gfx1034" in func_body
        assert "gfx1035" in func_body
        assert "gfx1036" in func_body

    def test_is_rdna_source_has_rdna3(self):
        utils_path = PACKAGE_ROOT / "unsloth" / "kernels" / "utils.py"
        source = utils_path.read_text(encoding = "utf-8")
        func_start = source.find("def is_rdna()")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "gfx1100" in func_body
        assert "gfx1101" in func_body
        assert "gfx1102" in func_body
        assert "gfx1103" in func_body

    def test_is_rdna_source_has_rdna35(self):
        utils_path = PACKAGE_ROOT / "unsloth" / "kernels" / "utils.py"
        source = utils_path.read_text(encoding = "utf-8")
        func_start = source.find("def is_rdna()")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "gfx1150" in func_body
        assert "gfx1151" in func_body
        assert "gfx1152" in func_body

    def test_is_rdna_source_has_rdna4(self):
        utils_path = PACKAGE_ROOT / "unsloth" / "kernels" / "utils.py"
        source = utils_path.read_text(encoding = "utf-8")
        func_start = source.find("def is_rdna()")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "gfx1200" in func_body
        assert "gfx1201" in func_body

    def test_is_cdna_not_changed(self):
        utils_path = PACKAGE_ROOT / "unsloth" / "kernels" / "utils.py"
        source = utils_path.read_text(encoding = "utf-8")
        func_start = source.find("def is_cdna()")
        func_body = source[func_start : source.find("\ndef ", func_start + 1)]
        assert "gfx940" in func_body
        assert "gfx941" in func_body
        assert "gfx942" in func_body
        assert "gfx950" in func_body
        assert "gfx1030" not in func_body
        assert "gfx1100" not in func_body


class TestWindowsRocmIndexUrl:
    @pytest.fixture(autouse = True)
    def _no_mirror(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_WINDOWS_MIRROR", raising = False)
        monkeypatch.delenv("UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR", raising = False)
        monkeypatch.setattr(stack_mod, "_ROCM_WINDOWS_INDEX_BASE", "https://repo.amd.com/rocm/whl")

    @pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201", "gfx1151", "gfx1150", "gfx1100"])
    def test_rdna_maps_to_the_multiarch_index(self, gfx):
        url = stack_mod._windows_rocm_index_url(gfx)
        assert url == "https://repo.amd.com/rocm/whl-multi-arch/"

    @pytest.mark.parametrize(
        "gfx,leaf",
        [
            ("gfx1200", "gfx120X-all"),
            ("gfx1201", "gfx120X-all"),
            ("gfx1151", "gfx1151"),
            ("gfx1150", "gfx1150"),
            ("gfx1100", "gfx110X-all"),
        ],
    )
    def test_family_mirror_keeps_the_family_leaf(self, gfx, leaf, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_WINDOWS_MIRROR", "https://mirror.example/whl")
        monkeypatch.setattr(stack_mod, "_ROCM_WINDOWS_INDEX_BASE", "https://mirror.example/whl")
        assert stack_mod._windows_rocm_index_url(gfx) == f"https://mirror.example/whl/{leaf}/"

    def test_cdna_keeps_its_family(self):
        assert (
            stack_mod._windows_rocm_index_url("gfx90a") == "https://repo.amd.com/rocm/whl/gfx90a/"
        )

    def test_unknown_arch_returns_none(self):
        assert stack_mod._windows_rocm_index_url("gfx9999") is None

    def test_none_arch_returns_none(self):
        assert stack_mod._windows_rocm_index_url(None) is None

    def test_url_ends_with_slash(self):
        url = stack_mod._windows_rocm_index_url("gfx1200")
        assert url is not None
        assert url.endswith("/")

    def test_base_url_uses_repo_amd_com_by_default(self):
        url = stack_mod._windows_rocm_index_url("gfx1200")
        assert url is not None
        assert "repo.amd.com" in url

    def test_mirror_env_var_overrides_base(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_WINDOWS_MIRROR", "https://my-mirror.example.com/rocm/whl")
        url = stack_mod._windows_rocm_index_url("gfx1200")
        # The env var is read at import for _ROCM_WINDOWS_INDEX_BASE.
        assert url is not None


class TestDetectWindowsGfxArch:
    def test_returns_none_when_hipinfo_not_on_path(self):
        # The suite may run on a real AMD host where WMI would answer.
        with patch("shutil.which", return_value = None):
            with patch("os.path.isfile", return_value = False):
                with patch("subprocess.run", side_effect = FileNotFoundError):
                    result = stack_mod._detect_windows_gfx_arch()
        assert result is None

    def test_parses_gcnarchname_from_hipinfo_output(self):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1200\nsome other line\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1200"

    def test_returns_arch_on_crash_with_gcnarchname_in_output(self):
        # hipinfo may crash (0xC0000005 on RDNA 4) after gcnArchName; accept on any exit code.
        mock_result = MagicMock()
        mock_result.returncode = -1073741819  # 0xC0000005 STATUS_ACCESS_VIOLATION
        mock_result.stdout = b"gcnArchName : gfx1200\nsome other line\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1200"

    def test_mixed_igpu_dgpu_prefers_discrete(self, monkeypatch):
        # HIP enumerates the Raphael iGPU (gfx1036) before the dGPU.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1200"

    def test_mixed_igpu_dgpu_reports_the_override_env_var(self, monkeypatch, capsys):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                stack_mod._detect_windows_gfx_arch()
        out = capsys.readouterr().out
        assert "HIP_VISIBLE_DEVICES" in out
        assert "gfx1036" in out and "gfx1200" in out

    def test_explicit_visible_devices_still_wins_over_igpu_preference(self, monkeypatch):
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1036"

    def test_strix_igpu_selection_is_unchanged(self, monkeypatch):
        # gfx1151 is a training target, not a shadowing APU.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1151\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1151"

    def test_single_igpu_host_is_unchanged(self, monkeypatch):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1036"

    def test_unsupported_discrete_does_not_depose_a_supported_igpu(self, monkeypatch):
        # Preferring a wheel-less dGPU resolves to no index and falls back to CPU.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        assert stack_mod._windows_rocm_index_url("gfx803") is None
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx803\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1036"
        assert stack_mod._windows_rocm_index_url(result) is not None

    def test_unsupported_igpu_still_yields_to_the_discrete_card(self, monkeypatch):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        assert stack_mod._windows_rocm_index_url("gfx1013") is None
        assert stack_mod._windows_rocm_index_url("gfx803") is None
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1013\ngcnArchName : gfx803\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx803"

    def test_cuda_visible_devices_also_pins_the_igpu(self, monkeypatch):
        # HIP honours CUDA_VISIBLE_DEVICES like its own masks.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1036"

    def test_cuda_visible_devices_indexes_the_enumeration(self, monkeypatch):
        # hipinfo output is already mask-filtered and renumbered; re-indexing applies the mask twice.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1200"

    def test_a_reordering_mask_is_not_applied_twice(self, monkeypatch):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1200\ngcnArchName : gfx1036\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1200"

    def test_cuda_visible_devices_index_matches_the_other_masks(self, monkeypatch):
        for _var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_var, raising = False)
        for _value, _expected in (
            ("1", 1),
            ("1,0", 1),
            ("7", 0),
            ("-1", 0),
            ("", 0),
            ("GPU-abc", 0),
        ):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _value)
            assert stack_mod._pick_visible_index(2) == _expected, _value

    @pytest.mark.parametrize("spelling", ["", "-1"])
    def test_all_hiding_masks_count_as_a_selection(self, monkeypatch, spelling):
        # '' and '-1' deliberately select no GPU.
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", spelling)
        assert stack_mod._visible_devices_pinned() is True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"gcnArchName : gfx1036\ngcnArchName : gfx1200\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1036"

    def _hipinfo_pick(self, arches):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "".join(f"gcnArchName : {a}\n" for a in arches).encode()
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                return stack_mod._detect_windows_gfx_arch()

    def test_an_all_hiding_hip_mask_shadows_a_later_cuda_mask(self, monkeypatch):
        # clr uses a HIP mask even when empty, so it shadows CUDA's.
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        for _spelling in ("", "-1"):
            monkeypatch.setenv("HIP_VISIBLE_DEVICES", _spelling)
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
            assert stack_mod._pick_visible_index(2) == 0
            assert self._hipinfo_pick(["gfx1036", "gfx1200"]) == "gfx1036"

    def test_gcn_arch_feature_suffix_is_stripped(self, monkeypatch):
        for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_m, raising = False)
        assert self._hipinfo_pick(["gfx1036:xnack-", "gfx1200:xnack-"]) == "gfx1200"

    def test_prefers_a_wheel_backed_discrete_over_an_unsupported_one(self, monkeypatch):
        # gfx803 has no Windows wheel index.
        for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_m, raising = False)
        assert stack_mod._windows_rocm_index_url("gfx803") is None
        assert self._hipinfo_pick(["gfx1036", "gfx803", "gfx1200"]) == "gfx1200"
        assert self._hipinfo_pick(["gfx1013", "gfx803", "gfx1200"]) == "gfx1200"

    def test_pinning_a_wheelless_gpu_says_why_torch_will_be_cpu(self, monkeypatch, capsys):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert self._hipinfo_pick(["gfx803", "gfx1036"]) == "gfx803"
        out = capsys.readouterr().out
        assert "no AMD Windows wheels" in out
        assert "gfx1036" in out

    def test_deduplicated_callers_do_not_get_a_bogus_range_warning(self, monkeypatch, capsys):
        # _detect_amd_gfx_codes() dedupes, so a valid index can read as out of range.
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
        assert stack_mod._pick_visible_index(1, warn = False) == 0
        assert capsys.readouterr().out == ""
        assert stack_mod._pick_visible_index(1) == 0
        assert "out of range" in capsys.readouterr().out

    def test_advisory_names_the_selected_gpus_real_index(self, monkeypatch, capsys):
        for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_m, raising = False)
        assert self._hipinfo_pick(["gfx1036", "gfx803", "gfx1200"]) == "gfx1200"
        out = capsys.readouterr().out
        assert "HIP_VISIBLE_DEVICES 2" in out
        assert "HIP_VISIBLE_DEVICES 1" not in out

    def test_shadowing_set_holds_only_apu_arches(self):
        # gfx1037 is not an AMDGPU target in LLVM, so no Windows tool emits it.
        assert "gfx1037" not in stack_mod._SHADOWING_INTEGRATED_GFX
        # gfx1033 (Van Gogh) is integrated despite having a wheel family.
        assert "gfx1033" in stack_mod._SHADOWING_INTEGRATED_GFX
        assert self._hipinfo_pick(["gfx1036", "gfx1033"]) == "gfx1036"

    def test_returns_none_on_nonzero_returncode_without_gcnarchname(self):
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = b"HIP runtime error: no device detected\n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result is None

    def test_returns_none_when_no_gcnarchname_in_output(self):
        # The WMI fallback must get nothing so the mocked name cannot resolve.
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"deviceName : SomeUnknownDevice\n"

        def _run(cmd, **kwargs):
            if cmd and "powershell" in str(cmd[0]).lower():
                raise FileNotFoundError(cmd[0])
            return mock_result

        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", side_effect = _run):
                result = stack_mod._detect_windows_gfx_arch()
        assert result is None

    def test_returns_none_on_timeout(self):
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch(
                "subprocess.run",
                side_effect = subprocess.TimeoutExpired("hipinfo", 10),
            ):
                result = stack_mod._detect_windows_gfx_arch()
        assert result is None

    def test_strips_whitespace_from_arch(self):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b"  gcnArchName :   gfx1201  \n"
        with patch("shutil.which", return_value = "/usr/bin/hipinfo"):
            with patch("subprocess.run", return_value = mock_result):
                result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1201"


class TestGfxArchNameFallback:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("AMD Radeon(TM) 8060S Graphics", "gfx1151"),
            ("AMD Radeon(TM) 8065S Graphics", "gfx1151"),
            ("AMD Ryzen AI MAX+ 395 w/ Radeon 8060S", "gfx1151"),
            ("AMD Radeon(TM) 890M", "gfx1150"),
            ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "gfx1150"),
            ("AMD Radeon RX 9070 XT", "gfx1201"),
            ("AMD Radeon RX 9070", "gfx1201"),  # Navi 48 like the XT, not Navi 44
            # Navi 48 workstation card
            ("AMD Radeon AI PRO R9700", "gfx1201"),
            ("ATI Radeon 9700 PRO", None),  # a bare "9700" arm would claim this 2002 card
            ("AMD Radeon RX 9060 XT", "gfx1200"),
            ("AMD Radeon RX 7700S", "gfx1102"),  # (?!S) lookahead must not hit gfx1101
            ("AMD Radeon RX 7700 XT", "gfx1101"),
            ("AMD Radeon RX 7900 XTX", "gfx1100"),
            ("AMD Radeon(TM) 780M", "gfx1103"),
            ("NVIDIA GeForce RTX 4090", None),
            ("Microsoft Basic Display Adapter", None),
            ("", None),
        ],
    )
    def test_name_to_arch_mapping(self, name, expected):
        assert stack_mod._gfx_arch_from_gpu_name(name) == expected

    def test_wmi_fallback_resolves_arch_without_any_tools(self):
        ps_result = MagicMock()
        ps_result.returncode = 0
        ps_result.stdout = b"AMD Radeon(TM) 8060S Graphics\r\nMicrosoft Basic Display Adapter\r\n"

        def _run(cmd, **kwargs):
            if cmd and "powershell.exe" in str(cmd[0]).lower():
                return ps_result
            raise FileNotFoundError(cmd[0])

        with patch.dict(os.environ, {}, clear = False):
            for _v in (
                "HIP_PATH",
                "ROCM_PATH",
                "UNSLOTH_ROCM_GFX_ARCH",
                "UNSLOTH_ENABLE_AMD_SMI",
            ):
                os.environ.pop(_v, None)
            with patch("shutil.which", return_value = None):
                with patch("os.path.isfile", return_value = False):
                    with patch("subprocess.run", side_effect = _run):
                        result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1151"

    def test_wmi_fallback_returns_none_for_non_amd_hosts(self):
        ps_result = MagicMock()
        ps_result.returncode = 0
        ps_result.stdout = b"NVIDIA GeForce RTX 4090\r\n"

        def _run(cmd, **kwargs):
            if cmd and "powershell.exe" in str(cmd[0]).lower():
                return ps_result
            raise FileNotFoundError(cmd[0])

        with patch.dict(os.environ, {}, clear = False):
            for _v in ("HIP_PATH", "ROCM_PATH", "UNSLOTH_ROCM_GFX_ARCH"):
                os.environ.pop(_v, None)
            with patch("shutil.which", return_value = None):
                with patch("os.path.isfile", return_value = False):
                    with patch("subprocess.run", side_effect = _run):
                        result = stack_mod._detect_windows_gfx_arch()
        assert result is None

    @staticmethod
    def _wmi_arch(names, env):
        ps_result = MagicMock()
        ps_result.returncode = 0
        amd = [n for n in names if re.search(r"AMD|Radeon", n, re.IGNORECASE)]
        ps_result.stdout = ("\r\n".join(amd) + "\r\n").encode()

        def _run(cmd, **kwargs):
            if cmd and "powershell.exe" in str(cmd[0]).lower():
                return ps_result
            raise FileNotFoundError(cmd[0])

        buf = io.StringIO()
        with patch.dict(os.environ, {}, clear = False):
            for _v in (
                "HIP_PATH",
                "ROCM_PATH",
                "UNSLOTH_ROCM_GFX_ARCH",
                "UNSLOTH_ENABLE_AMD_SMI",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
            ):
                os.environ.pop(_v, None)
            os.environ.update(env)
            with contextlib.redirect_stdout(buf):
                with patch("shutil.which", return_value = None):
                    with patch("os.path.isfile", return_value = False):
                        with patch("subprocess.run", side_effect = _run):
                            result = stack_mod._detect_windows_gfx_arch()
        return result, buf.getvalue()

    @pytest.mark.parametrize(
        "name",
        [
            "NVIDIA GeForce RTX 4090",
            "Intel(R) Arc(TM) A770 Graphics",
            "Microsoft Basic Display Adapter",
            "Apple M3 Max",
        ],
    )
    def test_non_amd_adapters_produce_no_amd_output(self, name):
        # A non-AMD adapter passing the PowerShell vendor filter would shift the mask index.
        arch, out = self._wmi_arch([name], {"CUDA_VISIBLE_DEVICES": "0"})
        assert arch is None
        assert out == ""

    @pytest.mark.parametrize("code", ["22", "45", "43", "1"])
    def test_sole_unhealthy_adapter_still_yields_its_arch(self, code):
        # Code 45 is routine on muxless laptops.
        arch, _ = self._wmi_arch([f"AMD Radeon RX 9060 XT|{code}"], {})
        assert arch == "gfx1200"

    def test_unhealthy_adapter_still_cannot_depose_a_healthy_one(self):
        arch, _ = self._wmi_arch(["AMD Radeon(TM) 780M Graphics|0", "AMD Radeon RX 9060 XT|22"], {})
        assert arch == "gfx1103"

    def test_mask_out_of_range_is_reported_once(self):
        # _dedup_pick re-resolves the masks, so without warn=False warnings print twice.
        _, out = self._wmi_arch(["AMD Radeon RX 9060 XT|0"], {"HIP_VISIBLE_DEVICES": "1"})
        assert out.count("is out of range") == 1

    def test_wmi_probe_lists_only_amd_adapters(self):
        # The masks index AMD devices only; same -match filter as setup.ps1's $wmiGpus.
        source = _STACK_PATH.read_text(encoding = "utf-8")
        assert "$_.Name -match 'AMD|Radeon'" in source
        arch, _ = self._wmi_arch(
            ["Intel(R) UHD Graphics", "AMD Radeon RX 9060 XT"], {"HIP_VISIBLE_DEVICES": "0"}
        )
        assert arch == "gfx1200"

    def test_wmi_unmappable_adapter_suppresses_the_repick(self):
        # Like setup.ps1, repick only when every adapter name maps to an arch.
        arch, out = self._wmi_arch(
            ["AMD Radeon Graphics", "AMD Radeon 780M Graphics", "AMD Radeon RX 9060 XT"], {}
        )
        assert arch == "gfx1103"
        assert "setx HIP_VISIBLE_DEVICES" not in out

    def test_wmi_repicks_the_dgpu_when_every_adapter_maps(self):
        arch, out = self._wmi_arch(["AMD Radeon 780M Graphics", "AMD Radeon RX 9060 XT"], {})
        assert arch == "gfx1200"
        assert "setx HIP_VISIBLE_DEVICES 1" in out

    def test_wmi_masked_unmappable_adapter_warns_instead_of_substituting(self):
        arch, out = self._wmi_arch(
            ["AMD Radeon Graphics", "AMD Radeon RX 9060 XT"], {"HIP_VISIBLE_DEVICES": "0"}
        )
        assert arch is None
        assert "UNSLOTH_ROCM_GFX_ARCH" in out and "AMD Radeon Graphics" in out

    def test_wmi_unpinned_unmappable_adapter_still_infers(self):
        arch, _ = self._wmi_arch(["AMD Radeon Graphics", "AMD Radeon RX 9060 XT"], {})
        assert arch == "gfx1200"

    def test_wmi_mask_selects_the_adapter_it_names(self):
        arch, _ = self._wmi_arch(
            ["AMD Radeon 780M Graphics", "AMD Radeon RX 9060 XT"], {"HIP_VISIBLE_DEVICES": "0"}
        )
        assert arch == "gfx1103"

    def test_wmi_fallback_skips_disabled_adapters(self):
        captured = {}

        ps_result = MagicMock()
        ps_result.returncode = 0
        ps_result.stdout = b"AMD Radeon(TM) 780M Graphics\r\n"

        def _run(cmd, **kwargs):
            if cmd and "powershell.exe" in str(cmd[0]).lower():
                captured["cmd"] = cmd[-1]
                return ps_result
            raise FileNotFoundError(cmd[0])

        with patch.dict(os.environ, {}, clear = False):
            for _v in (
                "HIP_PATH",
                "ROCM_PATH",
                "UNSLOTH_ROCM_GFX_ARCH",
                "UNSLOTH_ENABLE_AMD_SMI",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
            ):
                os.environ.pop(_v, None)
            with patch("shutil.which", return_value = None):
                with patch("os.path.isfile", return_value = False):
                    with patch("subprocess.run", side_effect = _run):
                        result = stack_mod._detect_windows_gfx_arch()
        assert result == "gfx1103"
        assert "ConfigManagerErrorCode" in captured["cmd"]

    @pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh not installed")
    def test_wmi_adapter_filter_is_valid_powershell(self):
        # A null error code (some drivers) counts as healthy, like 0.
        source = _STACK_PATH.read_text(encoding = "utf-8")
        assert "ConfigManagerErrorCode" in source
        script = """
class FakeAdapter { [string]$Name; [object]$ConfigManagerErrorCode }
$adapters = @(
    [FakeAdapter]@{ Name = 'AMD Radeon(TM) 780M Graphics'; ConfigManagerErrorCode = 0 }
    [FakeAdapter]@{ Name = 'AMD Radeon RX 9060 XT';        ConfigManagerErrorCode = 22 }
    [FakeAdapter]@{ Name = 'AMD Radeon RX 7900 XTX';       ConfigManagerErrorCode = $null }
)
($adapters | Where-Object { ($null -eq $_.ConfigManagerErrorCode) -or (
    $_.ConfigManagerErrorCode -eq 0) }).Name
"""
        # run_pwsh: a crashed interpreter would read as a malformed filter.
        out = run_pwsh(
            ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
            check = True,
            capture_output = True,
            text = True,
        ).stdout.split()
        assert "9060" not in " ".join(out)
        assert "780M" in " ".join(out) and "7900" in " ".join(out)

    @pytest.mark.parametrize("mod", [stack_mod, prebuilt_mod], ids = ["stack", "prebuilt"])
    def test_hipinfo_lookup_skips_the_venv_copies(self, mod, tmp_path):
        venv = tmp_path / "venv"
        scripts = venv / "Scripts"
        sdk_core = venv / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin"
        sdk = tmp_path / "HIP" / "6.4"
        for d in (scripts, sdk_core, sdk / "bin"):
            d.mkdir(parents = True)
            exe = d / "hipinfo"
            exe.write_text("")
            exe.chmod(0o755)
            (d / "hipinfo.exe").write_text("")
        env = {
            "PATH": os.pathsep.join([str(scripts), str(sdk_core)]),
            "ROCM_PATH": str(sdk_core.parent),
        }
        with (
            patch.object(mod.sys, "prefix", str(venv)),
            patch.object(mod.sys, "executable", str(scripts / "python.exe")),
            patch.dict(os.environ, env, clear = False),
        ):
            os.environ.pop("HIP_PATH", None)
            assert mod._hip_sdk_hipinfo() is None
            os.environ["HIP_PATH"] = str(sdk)
            assert mod._hip_sdk_hipinfo() == str(sdk / "bin" / "hipinfo.exe")
            os.environ["PATH"] += os.pathsep + str(sdk / "bin")
            assert Path(mod._hip_sdk_hipinfo()).parent == sdk / "bin"

    @pytest.mark.parametrize("path", [_STACK_PATH, _PREBUILT_PATH], ids = ["stack", "prebuilt"])
    def test_no_bare_hipinfo_lookup(self, path):
        import ast

        tree = ast.parse(path.read_text(encoding = "utf-8"))
        helper = {
            id(c)
            for f in ast.walk(tree)
            if isinstance(f, ast.FunctionDef) and f.name == "_hip_sdk_hipinfo"
            for c in ast.walk(f)
        }
        bare = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and id(n) not in helper
            and ast.unparse(n.func) == "shutil.which"
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and str(n.args[0].value).lower().startswith("hipinfo")
        ]
        assert bare == [], f"use _hip_sdk_hipinfo() instead of shutil.which at lines {bare}"

    def test_runtime_monitor_guards_amd_smi_absence(self):
        amd_path = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "amd.py"
        source = amd_path.read_text(encoding = "utf-8")
        assert 'shutil.which("amd-smi") is None' in source


class TestSetupPs1ShadowingParity:
    @staticmethod
    def _setup_ps1() -> str:
        return (PACKAGE_ROOT / "studio" / "setup.ps1").read_text(encoding = "utf-8")

    def test_repick_is_wheel_aware(self):
        source = self._setup_ps1()
        body = source[source.index("function Resolve-ShadowingGfxPick") :]
        body = body[: body.index("\n}\n")]
        assert "archFamilyMap" in body, "repick must consult the wheel index map"
        assert "pickedHasWheels" in body

    def test_arch_family_map_precedes_the_repick(self):
        source = self._setup_ps1()
        assert source.index("$archFamilyMap = @{") < source.index(
            "function Resolve-ShadowingGfxPick"
        )

    def test_wmi_fallback_keeps_every_amd_adapter(self):
        # WMI order follows driver enumeration, so first-AMD-match reintroduced #7776.
        source = self._setup_ps1()
        block = source[source.index("$amdGpus = @(Get-CimInstance Win32_VideoController") :]
        block = block[: block.index("$ROCmGpuLabel = $script:ROCmGpuLabels[0]")]
        assert "Select-Object -First 1" not in block
        assert "ConfigManagerErrorCode" in block
        # @() around the WHOLE if: a one-element CimInstance .Count is $null on PS 5.1 (#8335).
        assert "@(if ($healthyGpus.Count -gt 0) { $healthyGpus } else { $amdGpus })" in block

    def test_index_picks_read_the_same_masks_as_the_pin_check(self):
        source = self._setup_ps1()
        helper = source[source.index("function Resolve-VisibleGpuIndex") :]
        helper = helper[: helper.index("\n}\n")]
        for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            assert _mask in helper
        assert (
            source.count("Resolve-VisibleGpuIndex $") + source.count("Resolve-VisibleGpuIndex ")
            >= 2
        )
        assert "$_hipVisIdx = if (" not in source
        assert "$visGpu = if (" not in source

    def test_hipinfo_is_not_reindexed(self):
        # hipinfo already applied the mask; only amd-smi and WMI may call the resolver.
        source = self._setup_ps1()
        hipinfo = source[source.index("$_hipAllArches.Count -gt 0") :]
        hipinfo = hipinfo[: hipinfo.index("Resolve-ShadowingGfxPick")]
        assert "Resolve-VisibleGpuIndex" not in hipinfo
        assert "$_hipAllArches[0]" in hipinfo

    def test_unknown_selected_wmi_adapter_is_not_substituted(self):
        # Under a mask, borrowing another adapter's arch installs for a masked-away GPU.
        source = self._setup_ps1()
        block = source[source.index("$pickedName = Get-GfxArchFromGpuName") :]
        block = block[: block.index("if ($pickedName) {")]
        assert "Test-VisibleDevicesPinned" in block

    def test_name_inference_runs_the_shadowing_pick(self):
        source = self._setup_ps1()
        assert "Get-GfxArchFromGpuName" in source
        infer = source[source.index("$nameArches = @()") :]
        infer = infer[: infer.index("Tip: set UNSLOTH_ROCM_GFX_ARCH")]
        assert "Resolve-ShadowingGfxPick" in infer


@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh not installed")
class TestSetupPs1ShadowingBehaviour:
    """Helpers are sliced out of setup.ps1 by AST; the script is never dot-sourced."""

    _HARNESS = r"""
$ErrorActionPreference = "Stop"
$errors = $null; $tokens = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:SETUP_PS1, [ref]$tokens, [ref]$errors)
if ($errors -and $errors.Count -gt 0) { throw "setup.ps1 has $($errors.Count) parse errors" }
function substep { param([string]$Message, [string]$Color = "DarkGray") }
foreach ($n in @("Test-VisibleDevicesPinned", "Resolve-VisibleGpuIndex", "Resolve-ShadowingGfxPick")) {
    $f = $ast.Find({ param($x) $x -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq $n }, $true)
    if (-not $f) { throw "$n not found" }
    Invoke-Expression $f.Extent.Text
}
foreach ($v in @('$script:ShadowingIntegratedGfx', '$archFamilyMap')) {
    $a = $ast.FindAll({ param($x) $x -is [System.Management.Automation.Language.AssignmentStatementAst] }, $true) |
        Where-Object { $_.Left.Extent.Text -eq $v } | Select-Object -First 1
    if (-not $a) { throw "$v not found" }
    Invoke-Expression $a.Extent.Text
}
"""

    def _run(
        self,
        body: str,
        env: "dict[str, str] | None" = None,
    ) -> str:
        merged = {k: v for k, v in os.environ.items() if not k.endswith("_VISIBLE_DEVICES")}
        merged["SETUP_PS1"] = str(PACKAGE_ROOT / "studio" / "setup.ps1")
        merged.update(env or {})
        # run_pwsh: a crashed interpreter returns no stdout, read as a wrong pick.
        out = run_pwsh(
            ["pwsh", "-NoProfile", "-NonInteractive", "-Command", self._HARNESS + body],
            check = True,
            capture_output = True,
            text = True,
            env = merged,
        )
        return out.stdout.strip()

    _MIXED = 'Resolve-ShadowingGfxPick -Picked "gfx1036" -AllArches @("gfx1036","gfx1200")'

    def test_unpinned_mixed_host_picks_the_discrete_gpu(self):
        assert self._run(self._MIXED) == "gfx1200"

    def test_explicit_pin_is_honoured(self):
        assert self._run(self._MIXED, {"HIP_VISIBLE_DEVICES": "0"}) == "gfx1036"

    def test_strix_is_not_deposed(self):
        body = 'Resolve-ShadowingGfxPick -Picked "gfx1151" -AllArches @("gfx1151","gfx1200")'
        assert self._run(body) == "gfx1151"

    def test_all_hiding_spellings_count_as_a_selection(self):
        for _val in ("", "-1"):
            assert self._run(self._MIXED, {"HIP_VISIBLE_DEVICES": _val}) == "gfx1036"

    @pytest.mark.parametrize("mask", ["1", "1,0", " 1 "])
    def test_index_resolves_every_mask_spelling(self, mask):
        for _var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            assert self._run("Resolve-VisibleGpuIndex 2", {_var: mask}) == "1"

    def test_out_of_range_and_unparseable_masks_fall_back_to_zero(self):
        for _val in ("7", "GPU-abc123", "-1", ""):
            assert self._run("Resolve-VisibleGpuIndex 2", {"HIP_VISIBLE_DEVICES": _val}) == "0"

    def test_an_all_hiding_hip_mask_shadows_a_later_cuda_mask(self):
        # First-set-wins: the runtime lets an empty HIP mask shadow CUDA_VISIBLE_DEVICES.
        env = {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "1"}
        assert self._run("Resolve-VisibleGpuIndex 2", env) == "0"

    def test_wheelless_discrete_does_not_depose_a_supported_igpu(self):
        body = 'Resolve-ShadowingGfxPick -Picked "gfx1036" -AllArches @("gfx1036","gfx1010")'
        assert self._run(body) == "gfx1036"

    def test_wheelless_igpu_still_prefers_a_wheel_backed_discrete(self):
        # gfx90c, gfx1013 and gfx1153 have no Windows wheel index.
        for _igpu in ("gfx90c", "gfx1013", "gfx1153"):
            body = (
                f'Resolve-ShadowingGfxPick -Picked "{_igpu}" '
                f'-AllArches @("{_igpu}","gfx1010","gfx1200")'
            )
            assert self._run(body) == "gfx1200", _igpu
        body = 'Resolve-ShadowingGfxPick -Picked "gfx90c" -AllArches @("gfx90c","gfx1010")'
        assert self._run(body) == "gfx1010"

    def test_advisory_names_the_selected_gpus_real_index(self):
        body = (
            '$null = Resolve-ShadowingGfxPick -Picked "gfx1036" '
            '-AllArches @("gfx1036","gfx1010","gfx1200"); '
            '($script:Msgs -join " ")'
        )
        harness = self._HARNESS.replace(
            'function substep { param([string]$Message, [string]$Color = "DarkGray") }',
            'function substep { param([string]$Message, [string]$Color = "DarkGray") '
            "$script:Msgs += $Message }\n$script:Msgs = @()",
        )
        merged = {k: v for k, v in os.environ.items() if not k.endswith("_VISIBLE_DEVICES")}
        merged["SETUP_PS1"] = str(PACKAGE_ROOT / "studio" / "setup.ps1")
        # run_pwsh: a pwsh killed at startup looks like a lost index.
        out = run_pwsh(
            ["pwsh", "-NoProfile", "-NonInteractive", "-Command", harness + body],
            check = True,
            capture_output = True,
            text = True,
            env = merged,
        ).stdout
        assert "HIP_VISIBLE_DEVICES 2" in out
        assert "HIP_VISIBLE_DEVICES 1" not in out

    def test_degenerate_inputs_do_not_throw(self):
        for _all in ("$null", "@()", '@("gfx1036")'):
            body = f'Resolve-ShadowingGfxPick -Picked "gfx1036" -AllArches {_all}'
            assert self._run(body) == "gfx1036"


class TestInstallBnbWindowsRocm:
    @pytest.fixture(autouse = True)
    def _isolate_sitecustomize_persistence(self, monkeypatch, request):
        if request.node.name.startswith("test_persist"):
            return
        monkeypatch.setattr(
            stack_mod,
            "_persist_bnb_rocm_version",
            lambda version: True,
        )

    # A pinned stand-in: the real table is empty since continuous-release_main moves.
    PINNED_URL = (
        "https://example.invalid/bitsandbytes-0.50.2-py3-none-win_amd64.whl#sha256=" + "0" * 64
    )

    def test_installs_the_pypi_floor_not_a_release_url(self):
        """bnb's continuous-release_main is rebuilt per commit."""
        with patch.object(stack_mod, "pip_install_try", return_value = True) as mock_pip:
            stack_mod._install_bnb_windows_rocm()
        assert mock_pip.call_count == 1
        assert stack_mod._BNB_ROCM_PYPI_FALLBACK in mock_pip.call_args.args
        assert "continuous-release" not in str(mock_pip.call_args)

    def test_a_listed_wheel_is_installed_with_plain_pip(self):
        """A wheel listed for win_amd64 goes through plain pip, never uv."""
        with patch.dict(stack_mod._BNB_ROCM_PRERELEASE_URLS, {"win_amd64": self.PINNED_URL}):
            with patch.object(stack_mod, "pip_install_try", return_value = True) as mock_pip:
                stack_mod._install_bnb_windows_rocm()
        assert self.PINNED_URL in mock_pip.call_args.args
        assert mock_pip.call_args.kwargs.get("force_pip") is True

    def test_does_not_touch_uv_skip_env_var(self):
        observed = {}

        def _capture(*args, **kwargs):
            observed["during"] = os.environ.get("UV_SKIP_WHEEL_FILENAME_CHECK")
            return True

        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("UV_SKIP_WHEEL_FILENAME_CHECK", None)
            with patch.object(stack_mod, "pip_install_try", side_effect = _capture):
                stack_mod._install_bnb_windows_rocm()
            assert observed.get("during") is None
            assert "UV_SKIP_WHEEL_FILENAME_CHECK" not in os.environ

    def test_returns_false_on_pip_failure(self):
        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            with patch.object(stack_mod, "pip_install_try", return_value = False):
                result = stack_mod._install_bnb_windows_rocm()
            assert result is False
            assert "BNB_ROCM_VERSION" not in os.environ

    def test_falls_back_to_pypi_when_win_amd64_url_missing(self):
        """PyPI bitsandbytes >=0.50.0 ships ROCm DLLs, so the fallback is a real ROCm build."""
        with patch.object(stack_mod, "_BNB_ROCM_PRERELEASE_URLS", {}):
            with patch.object(stack_mod, "pip_install_try", return_value = True) as mock_pip:
                stack_mod._install_bnb_windows_rocm()
        assert mock_pip.call_count == 1
        assert stack_mod._BNB_ROCM_PYPI_FALLBACK in mock_pip.call_args.args

    def test_falls_back_to_pypi_when_prerelease_install_fails(self):
        """A blocked GitHub pre-release URL must fall through to the PyPI floor rather
        than leaving Windows ROCm with no working bitsandbytes."""
        with (
            patch.dict(stack_mod._BNB_ROCM_PRERELEASE_URLS, {"win_amd64": self.PINNED_URL}),
            patch.object(stack_mod, "pip_install_try", side_effect = [False, True]) as mock_pip,
            patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = "72"),
        ):
            result = stack_mod._install_bnb_windows_rocm()
        assert result is True
        assert mock_pip.call_count == 2
        assert "win_amd64" in str(mock_pip.call_args_list[0])
        assert stack_mod._BNB_ROCM_PYPI_FALLBACK in mock_pip.call_args_list[1].args

    def test_returns_false_only_when_both_paths_fail(self):
        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            with (
                patch.dict(stack_mod._BNB_ROCM_PRERELEASE_URLS, {"win_amd64": self.PINNED_URL}),
                patch.object(stack_mod, "pip_install_try", return_value = False) as mock_pip,
            ):
                result = stack_mod._install_bnb_windows_rocm()
        assert result is False
        assert mock_pip.call_count == 2

    def test_sets_bnb_rocm_version_from_detected_dll(self):
        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = "72"):
                    stack_mod._install_bnb_windows_rocm()
            assert os.environ.get("BNB_ROCM_VERSION") == "72"

    def test_sets_bnb_rocm_version_from_newer_dll(self):
        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = "713"):
                    stack_mod._install_bnb_windows_rocm()
            assert os.environ.get("BNB_ROCM_VERSION") == "713"

    def test_falls_back_to_72_when_detection_fails(self):
        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = None):
                    stack_mod._install_bnb_windows_rocm()
            assert os.environ.get("BNB_ROCM_VERSION") == "72"

    def test_does_not_override_existing_bnb_rocm_version(self):
        with patch.dict(os.environ, {"BNB_ROCM_VERSION": "60"}):
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                stack_mod._install_bnb_windows_rocm()
            assert os.environ.get("BNB_ROCM_VERSION") == "60"

    def test_does_not_persist_existing_bnb_rocm_version(self):
        with patch.dict(os.environ, {"BNB_ROCM_VERSION": "60"}):
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver") as mock_detect:
                    with patch.object(
                        stack_mod, "_persist_bnb_rocm_version", return_value = True
                    ) as mock_persist:
                        stack_mod._install_bnb_windows_rocm()

            assert os.environ.get("BNB_ROCM_VERSION") == "60"
            mock_detect.assert_not_called()
            mock_persist.assert_not_called()

    def test_redetects_when_bnb_rocm_version_came_from_sitecustomize(self):
        with patch.dict(
            os.environ,
            {
                "BNB_ROCM_VERSION": "72",
                stack_mod._BNB_ROCM_VERSION_SOURCE_ENV: (
                    stack_mod._BNB_ROCM_VERSION_SOURCE_SITECUSTOMIZE
                ),
            },
        ):
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = "713"):
                    with patch.object(
                        stack_mod, "_persist_bnb_rocm_version", return_value = True
                    ) as mock_persist:
                        stack_mod._install_bnb_windows_rocm()

            assert os.environ.get("BNB_ROCM_VERSION") == "713"
            assert (
                os.environ.get(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV)
                == stack_mod._BNB_ROCM_VERSION_SOURCE_DETECTED
            )
            mock_persist.assert_called_once_with("713")

    def test_persists_bnb_rocm_version_for_direct_venv_python(self, tmp_path):
        site_packages = tmp_path / "site-packages"

        with patch.dict(os.environ, {}, clear = False):
            os.environ.pop("BNB_ROCM_VERSION", None)
            os.environ.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
            with patch.object(stack_mod, "pip_install_try", return_value = True):
                with patch.object(stack_mod, "_detect_bnb_rocm_dll_ver", return_value = "72"):
                    with patch.object(
                        stack_mod.sysconfig, "get_path", return_value = str(site_packages)
                    ):
                        stack_mod._install_bnb_windows_rocm()

        sitecustomize = site_packages / "sitecustomize.py"
        source = sitecustomize.read_text(encoding = "utf-8")
        assert "BNB_ROCM_VERSION" in source
        assert stack_mod._BNB_ROCM_VERSION_SOURCE_ENV in source
        assert "'72'" in source

        probe_env = os.environ.copy()
        probe_env.pop("BNB_ROCM_VERSION", None)
        probe_env.pop(stack_mod._BNB_ROCM_VERSION_SOURCE_ENV, None)
        probe_env["PYTHONPATH"] = str(site_packages)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import os; "
                    "print(os.environ.get('BNB_ROCM_VERSION', ''), "
                    "os.environ.get('UNSLOTH_BNB_ROCM_VERSION_SOURCE', ''))"
                ),
            ],
            env = probe_env,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            text = True,
            check = True,
        )
        assert result.stdout.strip() == "72 sitecustomize"

    def test_persist_bnb_rocm_version_replaces_existing_managed_block(self, tmp_path):
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir()
        sitecustomize = site_packages / "sitecustomize.py"
        sitecustomize.write_text(
            "EXISTING = True\n"
            "# BEGIN Unsloth BNB_ROCM_VERSION\n"
            "import os as _unsloth_os\n"
            "_unsloth_os.environ.setdefault('BNB_ROCM_VERSION', '72')\n"
            "# END Unsloth BNB_ROCM_VERSION\n",
            encoding = "utf-8",
        )

        with patch.object(stack_mod.sysconfig, "get_path", return_value = str(site_packages)):
            assert stack_mod._persist_bnb_rocm_version("713") is True

        source = sitecustomize.read_text(encoding = "utf-8")
        assert source.count("# BEGIN Unsloth BNB_ROCM_VERSION") == 1
        assert "EXISTING = True" in source
        assert "'713'" in source
        assert "'72'" not in source

    def test_persist_bnb_rocm_version_handles_non_utf8_sitecustomize(self, tmp_path):
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir()
        sitecustomize = site_packages / "sitecustomize.py"
        sitecustomize.write_bytes(b"\xff\xfe\x00")

        with patch.object(stack_mod.sysconfig, "get_path", return_value = str(site_packages)):
            assert stack_mod._persist_bnb_rocm_version("72") is False

    def test_persist_bnb_rocm_version_repairs_truncated_block(self, tmp_path):
        """A managed block missing its END marker is replaced, not duplicated."""
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir()
        sitecustomize = site_packages / "sitecustomize.py"
        sitecustomize.write_text(
            "EXISTING = True\n"
            "# BEGIN Unsloth BNB_ROCM_VERSION\n"
            "import os as _unsloth_os\n"
            "_unsloth_os.environ.setdefault('BNB_ROCM_VERSION', '72')\n",
            encoding = "utf-8",
        )

        with patch.object(stack_mod.sysconfig, "get_path", return_value = str(site_packages)):
            assert stack_mod._persist_bnb_rocm_version("713") is True

        source = sitecustomize.read_text(encoding = "utf-8")
        assert source.count("# BEGIN Unsloth BNB_ROCM_VERSION") == 1
        assert source.count("# END Unsloth BNB_ROCM_VERSION") == 1
        assert "EXISTING = True" in source
        assert "'713'" in source
        assert "'72'" not in source

    def test_persist_bnb_rocm_version_dedupes_duplicate_blocks(self, tmp_path):
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir()
        sitecustomize = site_packages / "sitecustomize.py"
        block = (
            "# BEGIN Unsloth BNB_ROCM_VERSION\n"
            "import os as _unsloth_os\n"
            "_unsloth_os.environ.setdefault('BNB_ROCM_VERSION', '72')\n"
            "# END Unsloth BNB_ROCM_VERSION\n"
        )
        sitecustomize.write_text(block + "USER_MID = 1\n" + block, encoding = "utf-8")

        with patch.object(stack_mod.sysconfig, "get_path", return_value = str(site_packages)):
            assert stack_mod._persist_bnb_rocm_version("713") is True

        source = sitecustomize.read_text(encoding = "utf-8")
        assert source.count("# BEGIN Unsloth BNB_ROCM_VERSION") == 1
        assert source.count("# END Unsloth BNB_ROCM_VERSION") == 1
        assert "USER_MID = 1" in source
        assert "'713'" in source
        assert "'72'" not in source

    def test_persist_bnb_rocm_version_atomic_no_leftover_tmp(self, tmp_path):
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir()

        with patch.object(stack_mod.sysconfig, "get_path", return_value = str(site_packages)):
            assert stack_mod._persist_bnb_rocm_version("72") is True

        leftovers = [p.name for p in site_packages.iterdir() if "unsloth-tmp" in p.name]
        assert leftovers == []
        assert (site_packages / "sitecustomize.py").exists()


class TestRuntimeBnbRocmSourceGuards:
    _MAIN_PATH = PACKAGE_ROOT / "studio" / "backend" / "main.py"
    _TRAINING_WORKER_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "training" / "worker.py"

    def test_main_gate_redetects_persisted_default(self):
        source = self._MAIN_PATH.read_text(encoding = "utf-8")
        assert 'os.environ.get("UNSLOTH_BNB_ROCM_VERSION_SOURCE") == "sitecustomize"' in source
        assert 'os.environ["UNSLOTH_BNB_ROCM_VERSION_SOURCE"] = "detected"' in source

    def test_worker_gate_redetects_persisted_default(self):
        source = self._TRAINING_WORKER_PATH.read_text(encoding = "utf-8")
        assert 'os.environ.get("UNSLOTH_BNB_ROCM_VERSION_SOURCE") == "sitecustomize"' in source
        assert 'os.environ["UNSLOTH_BNB_ROCM_VERSION_SOURCE"] = "detected"' in source

    def test_fallback_prefers_seeded_value_over_hardcoded_72(self):
        for path in (self._MAIN_PATH, self._TRAINING_WORKER_PATH):
            source = path.read_text(encoding = "utf-8")
            assert (
                '_bnb_rocm_ver or os.environ.get("BNB_ROCM_VERSION") or "72"' in source
            ), path.name

    def test_main_requires_found_rocm_dll(self):
        source = self._MAIN_PATH.read_text(encoding = "utf-8")
        assert "if _found_rocm_bnb:" in source
        assert "_hip_env" not in source

    def test_worker_requires_found_rocm_dll(self):
        source = self._TRAINING_WORKER_PATH.read_text(encoding = "utf-8")
        assert "if _found_rocm_bnb:" in source


class TestDetectBnbRocmDllVer:
    def test_returns_none_when_bnb_not_installed(self):
        import importlib.util
        with patch.object(importlib.util, "find_spec", return_value = None):
            assert stack_mod._detect_bnb_rocm_dll_ver() is None

    def test_detects_rocm72_dll(self, tmp_path):
        (tmp_path / "libbitsandbytes_rocm72.dll").write_text("")
        mock_spec = MagicMock()
        mock_spec.submodule_search_locations = [str(tmp_path)]
        import importlib.util

        with patch.object(importlib.util, "find_spec", return_value = mock_spec):
            assert stack_mod._detect_bnb_rocm_dll_ver() == "72"

    def test_detects_rocm713_dll(self, tmp_path):
        (tmp_path / "libbitsandbytes_rocm713.dll").write_text("")
        mock_spec = MagicMock()
        mock_spec.submodule_search_locations = [str(tmp_path)]
        import importlib.util

        with patch.object(importlib.util, "find_spec", return_value = mock_spec):
            assert stack_mod._detect_bnb_rocm_dll_ver() == "713"

    def test_returns_none_when_only_cuda_dlls(self, tmp_path):
        (tmp_path / "libbitsandbytes_cuda121.dll").write_text("")
        mock_spec = MagicMock()
        mock_spec.submodule_search_locations = [str(tmp_path)]
        import importlib.util

        with patch.object(importlib.util, "find_spec", return_value = mock_spec):
            assert stack_mod._detect_bnb_rocm_dll_ver() is None

    def test_picks_highest_suffix_when_multiple_dlls(self, tmp_path):
        (tmp_path / "libbitsandbytes_rocm72.dll").write_text("")
        (tmp_path / "libbitsandbytes_rocm713.dll").write_text("")
        mock_spec = MagicMock()
        mock_spec.submodule_search_locations = [str(tmp_path)]
        import importlib.util

        with patch.object(importlib.util, "find_spec", return_value = mock_spec):
            assert stack_mod._detect_bnb_rocm_dll_ver() == "713"


class TestRocmTorchInstalledEnvVar:
    @staticmethod
    def _ok_torch_probe(*a, **kw):
        # A non-empty HIP version marks the build as ROCm.
        rv = MagicMock()
        rv.returncode = 0
        rv.stdout = _MARK + "2.10.0+rocm7.1|7.1|\n"
        return rv

    @patch.object(stack_mod, "_install_bnb_windows_rocm")
    @patch.object(stack_mod, "pip_install")
    def test_env_var_skips_main_pip_install(self, mock_pip, mock_bnb):
        with (
            patch.dict(os.environ, {"UNSLOTH_ROCM_TORCH_INSTALLED": "1"}),
            patch.object(stack_mod.subprocess, "run", side_effect = self._ok_torch_probe),
        ):
            stack_mod._ensure_rocm_torch()
        mock_pip.assert_not_called()

    @patch.object(stack_mod, "_install_bnb_windows_rocm")
    @patch.object(stack_mod, "pip_install")
    def test_env_var_calls_bnb_install(self, mock_pip, mock_bnb):
        with (
            patch.dict(os.environ, {"UNSLOTH_ROCM_TORCH_INSTALLED": "1"}),
            patch.object(stack_mod.subprocess, "run", side_effect = self._ok_torch_probe),
        ):
            stack_mod._ensure_rocm_torch()
        mock_bnb.assert_called_once()

    @patch.object(stack_mod, "_install_bnb_windows_rocm")
    @patch.object(stack_mod, "pip_install")
    def test_env_var_sets_rocm_windows_flag(self, mock_pip, mock_bnb):
        stack_mod._rocm_windows_torch_installed = False
        with (
            patch.dict(os.environ, {"UNSLOTH_ROCM_TORCH_INSTALLED": "1"}),
            patch.object(stack_mod.subprocess, "run", side_effect = self._ok_torch_probe),
        ):
            stack_mod._ensure_rocm_torch()
        assert stack_mod._rocm_windows_torch_installed is True

    @patch.object(stack_mod, "_install_bnb_windows_rocm")
    @patch.object(stack_mod, "pip_install")
    def test_env_var_falls_through_when_torch_missing(self, mock_pip, mock_bnb):
        stack_mod._rocm_windows_torch_installed = False

        def _bad_probe(*a, **kw):
            rv = MagicMock()
            rv.returncode = 1
            return rv

        with (
            patch.dict(os.environ, {"UNSLOTH_ROCM_TORCH_INSTALLED": "1"}),
            patch.object(stack_mod.subprocess, "run", side_effect = _bad_probe),
            patch.object(stack_mod, "IS_WINDOWS", False),
            patch.object(stack_mod, "IS_MACOS", True),
        ):
            stack_mod._ensure_rocm_torch()
        # macOS branch is the next exit; the point is the early-return did NOT fire.
        mock_bnb.assert_not_called()


class TestWindowsRocmTorchaoGuard:
    def test_installed_torch_is_windows_rocm_accepts_rocm_probe(self):
        rv = MagicMock()
        rv.returncode = 0
        rv.stdout = _MARK + "2.10.0+rocm7.1|7.1|"
        with (
            patch.object(stack_mod, "IS_WINDOWS", True),
            patch.object(stack_mod.subprocess, "run", return_value = rv),
        ):
            assert stack_mod._installed_torch_is_windows_rocm() is True

    def test_installed_torch_is_windows_rocm_rejects_non_rocm_probe(self):
        rv = MagicMock()
        rv.returncode = 0
        rv.stdout = ""
        with (
            patch.object(stack_mod, "IS_WINDOWS", True),
            patch.object(stack_mod.subprocess, "run", return_value = rv),
        ):
            assert stack_mod._installed_torch_is_windows_rocm() is False

    def test_installed_torch_is_windows_rocm_is_non_windows_noop(self):
        with patch.object(stack_mod, "IS_WINDOWS", False):
            assert stack_mod._installed_torch_is_windows_rocm() is False

    @patch.object(stack_mod, "_repair_bad_accelerate")
    @patch.object(stack_mod, "_repair_bad_anyio")
    @patch.object(stack_mod, "_ensure_rocm_torch")
    @patch.object(stack_mod, "_ensure_cuda_torch")
    @patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = True)
    @patch.object(stack_mod, "run")
    @patch.object(stack_mod, "pip_install")
    def test_install_python_stack_installs_pypi_torchao_when_windows_rocm_torch_is_installed(
        self,
        mock_pip,
        mock_run,
        mock_has_nvidia,
        mock_cuda,
        mock_rocm,
        mock_anyio,
        mock_accelerate,
        tmp_path,
    ):
        unstructured_plugin = tmp_path / "unstructured"
        github_plugin = tmp_path / "github"
        unstructured_plugin.mkdir()
        github_plugin.mkdir()

        subprocess_result = MagicMock()
        subprocess_result.returncode = 0
        subprocess_result.stdout = ""

        with (
            patch.dict(os.environ, {"SKIP_STUDIO_BASE": "1"}),
            patch.object(stack_mod, "IS_WINDOWS", True),
            patch.object(stack_mod, "IS_MACOS", False),
            patch.object(stack_mod, "IS_MAC_ARM", False),
            patch.object(stack_mod, "NO_TORCH", False),
            patch.object(stack_mod, "_rocm_windows_torch_installed", False),
            patch.object(stack_mod, "_bootstrap_uv", return_value = False),
            patch.object(stack_mod, "_installed_torch_is_windows_rocm", return_value = True),
            patch.object(stack_mod, "LOCAL_DD_UNSTRUCTURED_PLUGIN", unstructured_plugin),
            patch.object(stack_mod, "LOCAL_DD_GITHUB_PLUGIN", github_plugin),
            patch.object(stack_mod.install_manifest, "installed_versions", return_value = ["0"]),
            patch.object(stack_mod.install_manifest, "damaged_payload_files", return_value = []),
            patch.object(stack_mod.subprocess, "run", return_value = subprocess_result),
            patch.object(stack_mod, "pip_install_try", return_value = True) as mock_try,
        ):
            assert stack_mod.install_python_stack() == 0

        torchao_calls = [
            [str(arg) for arg in call.args]
            for call in mock_pip.call_args_list + mock_try.call_args_list
            if any(str(arg).startswith("torchao") for arg in call.args)
        ]
        # download.pytorch.org's rocm indexes serve Linux only.
        assert torchao_calls
        assert all("--index-url" not in c for c in torchao_calls)


class TestProgressStepCountMatchesTotal:
    def _run_stack(
        self,
        tmp_path,
        *,
        is_windows,
        is_macos,
        is_mac_arm,
        skip_base = True,
        no_torch = False,
    ):
        unstructured_plugin = tmp_path / "unstructured"
        github_plugin = tmp_path / "github"
        unstructured_plugin.mkdir()
        github_plugin.mkdir()
        sub = MagicMock()
        sub.returncode = 0
        sub.stdout = ""
        with (
            patch.dict(os.environ, {"SKIP_STUDIO_BASE": "1" if skip_base else "0"}),
            patch.object(stack_mod, "_report_mlx_stack_health"),
            patch.object(stack_mod, "_bitsandbytes_installed", return_value = False),
            patch.object(stack_mod, "IS_WINDOWS", is_windows),
            patch.object(stack_mod, "IS_MACOS", is_macos),
            patch.object(stack_mod, "IS_MAC_ARM", is_mac_arm),
            # No-torch pair probe (#16157) needs stubs; one patch stays under 20 nested blocks.
            patch.multiple(
                stack_mod,
                NO_TORCH = no_torch,
                _no_torch_pair = MagicMock(return_value = ("2026.11.1", "2026.11.1", 0)),
            ),
            patch.object(stack_mod, "_rocm_windows_torch_installed", False),
            patch.object(stack_mod, "_bootstrap_uv", return_value = True),
            patch.object(stack_mod, "_installed_torch_is_windows_rocm", return_value = False),
            patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = True),
            patch.object(stack_mod, "_repair_bad_anyio"),
            patch.object(stack_mod, "_repair_bad_accelerate"),
            patch.object(stack_mod, "_ensure_cuda_torch"),
            patch.object(stack_mod, "_ensure_rocm_torch"),
            patch.object(stack_mod, "_ensure_cpu_torch"),
            patch.object(stack_mod, "LOCAL_DD_UNSTRUCTURED_PLUGIN", unstructured_plugin),
            patch.object(stack_mod, "LOCAL_DD_GITHUB_PLUGIN", github_plugin),
            patch.object(stack_mod.install_manifest, "installed_versions", return_value = ["0"]),
            patch.object(stack_mod.install_manifest, "damaged_payload_files", return_value = []),
            patch.object(stack_mod.subprocess, "run", return_value = sub),
        ):
            assert stack_mod.install_python_stack() == 0
            return stack_mod._STEP, stack_mod._TOTAL

    def test_windows_progress_reaches_total(self, tmp_path):
        step, total = self._run_stack(tmp_path, is_windows = True, is_macos = False, is_mac_arm = False)
        assert step == total, f"Windows progress {step} != total {total} (final step uncounted)"

    def test_linux_progress_reaches_total(self, tmp_path):
        step, total = self._run_stack(tmp_path, is_windows = False, is_macos = False, is_mac_arm = False)
        assert step == total, f"Linux progress {step} != total {total}"

    @pytest.mark.parametrize("skip_base", [True, False])
    @pytest.mark.parametrize(
        "is_windows, is_macos, is_mac_arm",
        [(False, False, False), (True, False, False), (False, True, True), (False, True, False)],
        ids = ["linux", "windows", "macos_arm", "macos_intel"],
    )
    def test_progress_reaches_total_on_both_core_paths(
        self, tmp_path, is_windows, is_macos, is_mac_arm, skip_base
    ):
        """Covers the installer handoff and `studio update` on every platform."""
        step, total = self._run_stack(
            tmp_path,
            is_windows = is_windows,
            is_macos = is_macos,
            is_mac_arm = is_mac_arm,
            skip_base = skip_base,
        )
        assert step == total, f"progress {step} != total {total}"

    @pytest.mark.parametrize("skip_base", [True, False])
    @pytest.mark.parametrize(
        "is_windows, is_macos, is_mac_arm",
        [(False, False, False), (True, False, False), (False, True, True)],
        ids = ["linux", "windows", "macos_arm"],
    )
    def test_progress_reaches_total_without_torch(
        self, tmp_path, is_windows, is_macos, is_mac_arm, skip_base
    ):
        step, total = self._run_stack(
            tmp_path,
            is_windows = is_windows,
            is_macos = is_macos,
            is_mac_arm = is_mac_arm,
            skip_base = skip_base,
            no_torch = True,
        )
        assert step == total, f"progress {step} != total {total}"


class TestAccelerateRepair:
    """accelerate 1.15 needs torch._C._distributed_c10d, absent from AMD's Windows ROCm wheels (#4249)."""

    def _repair(
        self,
        installed,
        *,
        is_windows = True,
        succeeds = True,
    ):
        with (
            patch.object(stack_mod, "IS_WINDOWS", is_windows),
            patch.object(stack_mod, "_installed_version", return_value = installed),
            patch.object(stack_mod, "pip_install_try", return_value = succeeds) as mock_pip,
        ):
            stack_mod._repair_bad_accelerate()
        return mock_pip

    def test_a_failed_repair_does_not_abort_the_install(self):
        mock_pip = self._repair((1, 15), succeeds = False)
        assert mock_pip.call_count == 1

    def test_the_repair_is_never_the_fatal_variant(self):
        """At source level: swapping the call back changes nothing the mock above sees."""
        src = (PACKAGE_ROOT / "studio" / "install_python_stack.py").read_text(encoding = "utf-8")
        body = src.split("def _repair_bad_accelerate()")[1].split("\ndef ")[0]
        assert "pip_install_try(" in body
        assert "\n    pip_install(" not in body

    @pytest.mark.parametrize("installed", [(1, 15), (1, 16), (2, 0)])
    def test_repairs_a_capped_out_accelerate_on_windows(self, installed):
        mock_pip = self._repair(installed)
        args = [str(a) for a in mock_pip.call_args.args]
        assert "accelerate<1.15.0" in args

    @pytest.mark.parametrize("installed", [None, (1, 14), (1, 9), (0, 34)])
    def test_leaves_a_good_or_missing_accelerate_alone(self, installed):
        """(1, 9) guards a string compare, where "1.9" sorts above "1.15"."""
        assert self._repair(installed).call_count == 0

    @pytest.mark.parametrize("is_windows", [False, True])
    def test_only_windows_is_touched(self, is_windows):
        assert self._repair((1, 15), is_windows = is_windows).call_count == int(is_windows)

    def test_repair_is_no_deps(self):
        """accelerate requires torch, so installing with deps could replace the ROCm wheel."""
        args = [str(a) for a in self._repair((1, 15)).call_args.args]
        assert "--no-deps" in args
        assert "--force-reinstall" not in args

    def test_repair_survives_flag_translation_to_uv(self):
        args = ("--no-cache-dir", "--no-deps", "accelerate<1.15.0")
        assert "--no-deps" in stack_mod._translate_pip_args_for_uv(args)
        assert "--no-deps" in stack_mod._build_pip_cmd(args)

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("1.15.0", (1, 15)),
            ("1.15", (1, 15)),
            ("1.15.0.dev0", (1, 15)),
            ("1.14.0", (1, 14)),
            ("1.9.0", (1, 9)),
            ("unknown", None),
        ],
    )
    def test_version_parsing(self, raw, expected):
        with patch.object(stack_mod, "_installed_version", wraps = stack_mod._installed_version):
            with patch("importlib.metadata.version", return_value = raw):
                assert stack_mod._installed_version("accelerate") == expected

    def test_constraints_file_caps_accelerate_on_win32_only(self):
        text = (
            PACKAGE_ROOT / "studio" / "backend" / "requirements" / "single-env" / "constraints.txt"
        ).read_text(encoding = "utf-8")
        line = next(
            ln
            for ln in text.splitlines()
            if ln.strip().startswith("accelerate") and not ln.strip().startswith("#")
        )
        assert line.strip() == 'accelerate<1.15.0; sys_platform == "win32"'


class TestWorkerWindowsRocmPatches:
    def test_grouped_mm_dispatch_patch_present(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert '_gm_lib.impl("_grouped_mm"' in source

    def test_grouped_mm_patch_targets_cuda_dispatch_key(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert '"_grouped_mm", _grouped_mm_safe_impl, "CUDA"' in source

    def test_grouped_mm_lib_kept_alive(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "_WINDOWS_ROCM_GROUPED_MM_LIB" in source

    def test_grouped_mm_handles_offs_grouped_case(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "offs_list" in source
        assert "offs.tolist()" in source

    def test_worker_calls_shared_torchao_stub(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "install_torchao_windows_rocm_stub()" in source

    def test_export_worker_calls_shared_torchao_stub(self):
        source = _EXPORT_WORKER_PATH.read_text(encoding = "utf-8")
        assert "install_torchao_windows_rocm_real_or_stub()" in source

    def test_embedder_calls_shared_torchao_stub(self):
        source = _EMBEDDINGS_PATH.read_text(encoding = "utf-8")
        assert "install_torchao_windows_rocm_stub()" in source

    def test_torchao_stub_uses_stub_type_meta(self):
        source = _TORCHAO_STUB_PATH.read_text(encoding = "utf-8")
        assert "_StubTypeMeta" in source

    def test_stub_type_meta_has_instancecheck(self):
        source = _TORCHAO_STUB_PATH.read_text(encoding = "utf-8")
        assert "__instancecheck__" in source

    def test_stub_subpackage_finder_registered(self):
        source = _TORCHAO_STUB_PATH.read_text(encoding = "utf-8")
        assert "sys.meta_path.append(_StubSubpackageFinder())" in source

    def test_torchao_key_submodules_pre_stubbed(self):
        source = _TORCHAO_STUB_PATH.read_text(encoding = "utf-8")
        assert "torchao.dtypes" in source
        assert "torchao.quantization" in source

    def test_torchdynamo_disabled_on_windows_rocm(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "TORCHDYNAMO_DISABLE" in source

    def test_bnb_rocm_version_set_on_windows_rocm(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "BNB_ROCM_VERSION" in source
        assert "_detect_bnb_rocm_dll_ver" in source or "libbitsandbytes_rocm" in source
        assert '_bnb_rocm_ver or os.environ.get("BNB_ROCM_VERSION")' in source

    def test_bnb_rocm_version_set_before_ml_imports(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        idx_bnb = source.find("BNB_ROCM_VERSION")
        # The full marker avoids matching the trainer helper's own "# ── 2." comment.
        idx_sec2 = source.find("# ── 2. Now import ML libraries")
        assert idx_bnb != -1, "BNB_ROCM_VERSION not found in worker.py"
        assert idx_sec2 != -1, "'# ── 2. Now import ML libraries' marker not found in worker.py"
        assert idx_bnb < idx_sec2, (
            "BNB_ROCM_VERSION must be set before section 2 ML imports "
            f"(found at {idx_bnb}, section 2 at {idx_sec2})"
        )

    def test_grouped_mm_patch_guarded_by_windows_and_hip_check(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert 'sys.platform == "win32"' in source
        assert '"version"' in source and '"hip"' in source

    def test_hip_ver_at_least_helper_defined(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "def _hip_ver_at_least(major: int, minor: int)" in source

    def test_grouped_mm_patch_gated_on_hip_lt_713(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "_hip_ver_at_least(7, 13)" in source
        assert "if not _hip_ver_at_least(7, 13):" in source

    def test_grouped_mm_hip_713_skip_message_present(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert "HIP >= 7.13" in source
        assert "7.13" in source

    def test_grouped_mm_patch_else_branch_present(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        gate_idx = source.find("if not _hip_ver_at_least(7, 13):")
        assert gate_idx != -1, "Version gate not found in worker.py"
        else_idx = source.find("else:", gate_idx)
        assert else_idx != -1, "else: branch after _hip_ver_at_least gate not found"

    def test_hip_ver_at_least_handles_amd_version_format(self):
        source = _WORKER_PATH.read_text(encoding = "utf-8")
        assert 'split(".")[:2]' in source or ".split('.')[:2]" in source


class TestRocmTorchPkgSpecs:
    def test_rocm72_has_torch_211(self):
        specs = stack_mod._ROCM_TORCH_PKG_SPECS.get("rocm7.2")
        assert specs is not None
        torch_spec = specs[0]
        assert "2.11" in torch_spec

    def test_default_caps_below_211(self):
        specs = stack_mod._ROCM_TORCH_PKG_SPECS.get("_default")
        assert specs is not None
        torch_spec = specs[0]
        assert "<2.11" in torch_spec

    def test_rocm71_repair_matches_install_sh_default_range(self):
        specs = stack_mod._ROCM_TORCH_PKG_SPECS.get("rocm7.1")
        assert specs is not None, "rocm7.1 must have its own repair spec"
        assert specs == (
            "torch>=2.4,<2.12.0",
            "torchvision>=0.19,<0.27.0",
            "torchaudio>=2.4,<2.12.0",
        )
        assert specs != stack_mod._ROCM_TORCH_PKG_SPECS["rocm7.2"]

    def test_rocm71_is_not_a_known_211_floor_version(self):
        assert (7, 1) not in stack_mod._ROCM_KNOWN_TORCH211_VERSIONS
        assert (7, 2) in stack_mod._ROCM_KNOWN_TORCH211_VERSIONS

    def test_specs_have_torch_vision_audio(self):
        for tag, specs in stack_mod._ROCM_TORCH_PKG_SPECS.items():
            assert len(specs) == 3, f"{tag}: expected (torch, torchvision, torchaudio)"
            assert "torch" in specs[0]
            assert "torchvision" in specs[1]
            assert "torchaudio" in specs[2]

    def test_gfx_to_amd_index_covers_rdna4(self):
        mapping = stack_mod._GFX_TO_AMD_INDEX_ARCH
        assert mapping.get("gfx1200") == "gfx120X-all"
        assert mapping.get("gfx1201") == "gfx120X-all"

    def test_gfx_to_amd_index_covers_strix_halo(self):
        mapping = stack_mod._GFX_TO_AMD_INDEX_ARCH
        assert mapping.get("gfx1151") == "gfx1151"
        assert mapping.get("gfx1150") == "gfx1150"

    def test_gfx_to_amd_index_covers_rdna3(self):
        mapping = stack_mod._GFX_TO_AMD_INDEX_ARCH
        for arch in ("gfx1100", "gfx1101", "gfx1102", "gfx1103"):
            assert mapping.get(arch) == "gfx110X-all", f"{arch} missing from mapping"


_SETUP_PS1_PATH = PACKAGE_ROOT / "studio" / "setup.ps1"
_INSTALL_PS1_PATH = PACKAGE_ROOT / "install.ps1"


class TestStrixHaloGfxArchDetection:
    def test_amd_smi_never_runs_in_windows_installers(self):
        """amd-smi pops a UAC/DiskPart prompt on Windows."""
        for path in (_SETUP_PS1_PATH, _INSTALL_PS1_PATH):
            assert "static','--asic" not in path.read_text(encoding = "utf-8")

    def test_env_var_override_in_setup(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "UNSLOTH_ROCM_GFX_ARCH" in source

    def test_env_var_override_in_install(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "UNSLOTH_ROCM_GFX_ARCH" in source

    def test_name_arch_table_covers_strix_halo_in_setup(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "gfx1151" in source
        assert "890M" in source or "Strix Halo" in source

    def test_name_arch_table_covers_strix_halo_in_install(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "gfx1151" in source
        assert "890M" in source or "Strix Halo" in source

    def test_name_arch_table_covers_strix_point_in_setup(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "gfx1150" in source
        assert "880M" in source or "Strix Point" in source

    def test_name_arch_table_covers_strix_point_in_install(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "gfx1150" in source
        assert "880M" in source or "Strix Point" in source

    def test_name_arch_table_covers_rdna3_phoenix_in_setup(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "gfx1103" in source
        assert "780M" in source or "Phoenix" in source

    def test_wmi_does_not_set_hasrocm_in_setup(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        wmi_idx = source.find("Win32_VideoController")
        assert wmi_idx != -1, "WMI block not found in setup.ps1"
        wmi_context = source[wmi_idx : wmi_idx + 300]
        assert "$HasROCm = $true" not in wmi_context


class TestHipSdkEnvPathResolution:
    @staticmethod
    def _assert_accepts_partial_hipinfo_output(source: str):
        hipout_idx = source.find("$hipOut = & $hipinfoExe.Source")
        assert hipout_idx != -1
        # Bound at the probe's own `catch`, since a char count drifts as the block grows.
        end_idx = source.find("} catch {", hipout_idx)
        assert end_idx != -1
        hipinfo_block = source[hipout_idx:end_idx]
        assert 'if ($hipOut -match "(?i)gcnArchName")' in hipinfo_block
        assert "$LASTEXITCODE -eq 0 -and $hipOut -match" not in hipinfo_block
        assert "but reported gcnArchName" in hipinfo_block

    def test_setup_checks_hip_path_for_hipinfo(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP_PATH" in source
        assert "hipinfo" in source

    def test_install_checks_hip_path_for_hipinfo(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP_PATH" in source
        assert "hipinfo" in source

    def test_setup_checks_rocm_path_as_hipinfo_fallback(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCM_PATH" in source
        assert "ROCM_PATH" in source and "HIP_PATH" in source

    def test_install_checks_rocm_path_as_hipinfo_fallback(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCM_PATH" in source
        assert "ROCM_PATH" in source and "HIP_PATH" in source

    def test_setup_resolves_hipinfo_via_bin_subdir(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert r"bin\hipinfo.exe" in source

    def test_install_resolves_hipinfo_via_bin_subdir(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert r"bin\hipinfo.exe" in source

    def test_setup_warns_when_hipinfo_not_on_path(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "hipinfo not on PATH" in source

    def test_install_warns_when_hipinfo_not_on_path(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "hipinfo not on PATH" in source

    def test_setup_warns_when_hip_path_set_but_exe_missing(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "incomplete" in source or "not found at" in source

    def test_install_warns_when_hip_path_set_but_exe_missing(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "incomplete" in source or "not found at" in source

    def test_setup_warns_on_hipinfo_nonzero_exit(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP runtime error" in source or "runtime error" in source.lower()

    def test_install_warns_on_hipinfo_nonzero_exit(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP runtime error" in source or "runtime error" in source.lower()

    def test_setup_accepts_hipinfo_gcnarchname_on_nonzero_exit(self):
        """hipinfo can print gcnArchName and still exit nonzero (#6043)."""
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        self._assert_accepts_partial_hipinfo_output(source)

    def test_install_accepts_hipinfo_gcnarchname_on_nonzero_exit(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        self._assert_accepts_partial_hipinfo_output(source)

    def test_setup_resolves_hipconfig_via_bin_subdir(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert r"bin\hipconfig.exe" in source

    def test_install_resolves_hipconfig_via_bin_subdir(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert r"bin\hipconfig.exe" in source

    def test_setup_warns_when_hipconfig_not_on_path(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "hipconfig not on PATH" in source

    def test_install_warns_when_hipconfig_not_on_path(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "hipconfig not on PATH" in source

    def test_setup_provides_path_fix_hint(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "PATH" in source and ("SetEnvironmentVariable" in source or "Add" in source)

    def test_install_provides_path_fix_hint(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "PATH" in source and ("SetEnvironmentVariable" in source or "Add" in source)


class TestHipSdkDetectedSubstep:
    def test_setup_prints_hip_sdk_path_substep(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP SDK:" in source

    def test_install_prints_hip_sdk_path_substep(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP SDK:" in source

    def test_setup_shows_hipconfig_full_version(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCmVersionFull" in source or "hipconfig:" in source

    def test_install_shows_hipconfig_full_version(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCmVersionFull" in source or "hipconfig:" in source

    def test_setup_captures_full_version_not_just_major_minor(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCmVersionFull" in source

    def test_install_captures_full_version_not_just_major_minor(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCmVersionFull" in source

    def test_setup_uses_hip_path_or_rocm_path_for_sdk_display(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP_PATH" in source and "ROCM_PATH" in source

    def test_install_uses_hip_path_or_rocm_path_for_sdk_display(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HIP_PATH" in source and "ROCM_PATH" in source

    def test_setup_rocm_step_uses_full_version(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "ROCmVersionFull" in source and "rocm" in source


_INSTALL_SH_PATH = PACKAGE_ROOT / "install.sh"
_SETUP_SH_PATH = PACKAGE_ROOT / "studio" / "setup.sh"


class TestStrixRocm71Override:
    def test_linux_gfx_inference_helpers_present(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "_infer_linux_amd_gfx_arch" in source
        assert "_amd_arch_index_family_for_gfx" in source
        assert "_amd_gpu_present_via_pci" in source
        assert "unslothai#7301" in source

    def test_infer_linux_amd_gfx_from_cpuinfo(self):
        assert stack_mod._linux_amd_gfx_from_cpuinfo is not None
        with patch.object(
            Path,
            "read_text",
            return_value = "model name : AMD Ryzen AI Max+ 395 w/ Radeon 8060S\n",
        ):
            assert stack_mod._linux_amd_gfx_from_cpuinfo() == "gfx1151"
        with patch.object(Path, "read_text", return_value = "model name : AMD Radeon 8065S\n"):
            assert stack_mod._linux_amd_gfx_from_cpuinfo() == "gfx1151"

    def test_infer_gfx_gated_out_of_wsl_without_runtime(self):
        m = stack_mod
        with (
            patch.object(m, "_linux_amd_gfx_from_cpuinfo", return_value = "gfx1151"),
            patch.object(m, "_linux_amd_gfx_from_lspci", return_value = None),
            patch.object(m, "_linux_amd_display_device_present", return_value = True),
            patch.dict(os.environ, {"UNSLOTH_ROCM_GFX_ARCH": ""}),
        ):
            with (
                patch.object(m, "_is_wsl", return_value = True),
                patch.object(m, "_wsl_rocm_runtime_present", return_value = False),
            ):
                assert m._infer_linux_amd_gfx_arch() is None
            with (
                patch.object(m, "_is_wsl", return_value = True),
                patch.object(m, "_wsl_rocm_runtime_present", return_value = True),
            ):
                assert m._infer_linux_amd_gfx_arch() == "gfx1151"
            with (
                patch.object(m, "_is_wsl", return_value = False),
                patch.object(m, "_wsl_rocm_runtime_present", return_value = False),
            ):
                assert m._infer_linux_amd_gfx_arch() == "gfx1151"
        with (
            patch.object(m, "_is_wsl", return_value = True),
            patch.object(m, "_wsl_rocm_runtime_present", return_value = False),
            patch.dict(os.environ, {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151"}),
        ):
            assert m._infer_linux_amd_gfx_arch() == "gfx1151"

    def test_infer_gfx_requires_amd_display_device_on_native_linux(self):
        """VMs show the host CPU, so native Linux inference needs an AMD PCI display device."""
        m = stack_mod
        with (
            patch.object(m, "_linux_amd_gfx_from_cpuinfo", return_value = "gfx1151"),
            patch.object(m, "_linux_amd_gfx_from_lspci", return_value = None),
            patch.object(m, "_is_wsl", return_value = False),
            patch.dict(os.environ, {"UNSLOTH_ROCM_GFX_ARCH": ""}),
        ):
            with patch.object(m, "_linux_amd_display_device_present", return_value = False):
                assert m._infer_linux_amd_gfx_arch() is None
            with patch.object(m, "_linux_amd_display_device_present", return_value = True):
                assert m._infer_linux_amd_gfx_arch() == "gfx1151"
        with (
            patch.object(m, "_is_wsl", return_value = False),
            patch.object(m, "_linux_amd_display_device_present", return_value = False),
            patch.dict(os.environ, {"UNSLOTH_ROCM_GFX_ARCH": "GFX1151"}),
        ):
            assert m._infer_linux_amd_gfx_arch() == "gfx1151"

    def test_install_sh_cpuinfo_inference_requires_pci_evidence(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        body = _extract_sh_function_body(source, "_infer_linux_amd_gfx_arch")
        assert body, "could not extract _infer_linux_amd_gfx_arch"
        pci = body.find("_amd_gpu_present_via_pci")
        infer = body.find("grep -qiE 'Ryzen AI Max")
        assert pci >= 0 and infer >= 0
        assert pci < infer, "the PCI evidence check must run before the cpuinfo inference"
        assert body.count("grep -qiE") == body.count(
            '[ -n "$_gpu_evidence" ] && grep -qiE'
        ), "every cpuinfo grep (gfx1151/gfx1150/gfx1152) must be gated on _gpu_evidence"

    def test_lspci_scan_covers_all_display_controllers(self):
        """Non-AMD cards often enumerate first, and NVIDIA must not map."""
        m = stack_mod

        def fake_lspci(stdout):
            result = SimpleNamespace(returncode = 0, stdout = stdout)
            return (
                patch.object(m.shutil, "which", return_value = "/usr/bin/lspci"),
                patch.object(m.subprocess, "run", return_value = result),
            )

        intel_then_amd = (
            "00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-S GT1 [8086:a780]\n"
            "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI]"
            " Navi 31 [Radeon RX 7900 XT] [1002:744c]\n"
        )
        nvidia_only = "01:00.0 3D controller [0302]: NVIDIA Corporation GM107M [GeForce GTX 860M] [10de:1392]\n"
        domain_prefixed = (
            "0000:c5:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI]"
            " Strix Halo [Radeon Graphics / Radeon 8060S] [1002:150e]\n"
        )
        unmapped_then_mapped = (
            "03:00.0 Display controller [0380]: Advanced Micro Devices, Inc. [AMD/ATI]"
            " Cape Verde [FirePro W600] [1002:6821]\n"
            "04:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI]"
            " Navi 33 [Radeon RX 7600] [1002:7480]\n"
        )
        for stdout, expected in (
            (intel_then_amd, "gfx1100"),
            (nvidia_only, None),
            (domain_prefixed, "gfx1151"),
            (unmapped_then_mapped, "gfx1102"),
        ):
            w, r = fake_lspci(stdout)
            with w, r:
                assert m._linux_amd_gfx_from_lspci() == expected, stdout

    def test_install_sh_lspci_scan_covers_all_display_controllers(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the probe block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        name_fn = re.search(
            r"^_infer_amd_gfx_arch_from_gpu_name\(\) \{\n.*?\n\}\n", source, re.S | re.M
        )
        scan = re.search(
            r"^    if command -v lspci[^\n]*\n.*?\nEOF\n    fi\n.*?    return 1\n",
            source,
            re.S | re.M,
        )
        assert name_fn and scan, "could not extract the lspci scan block"
        cases = (
            (
                "00:02.0 VGA compatible controller [0300]: Intel Corporation UHD [8086:a780]\n"
                "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI]"
                " Navi 31 [Radeon RX 7900 XT] [1002:744c]",
                "OK:gfx1100",
            ),
            (
                "01:00.0 3D controller [0302]: NVIDIA Corporation GM107M [GeForce GTX 860M] [10de:1392]",
                "OK:",
            ),
            (
                "0000:c5:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc."
                " [AMD/ATI] Strix Halo [Radeon 8060S] [1002:150e]",
                "OK:gfx1151",
            ),
        )
        for lspci_out, expected in cases:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "lspci")
                with open(p, "w", encoding = "utf-8") as f:
                    f.write(f'#!/bin/sh\ncat <<"EOT"\n{lspci_out}\nEOT\n')
                os.chmod(p, 0o755)
                script = (
                    "set -euo pipefail\n"
                    + name_fn.group(0)
                    + "probe() {\n"
                    + scan.group(0)
                    + "}\nprintf 'OK:%s\\n' \"$(probe || true)\"\n"
                )
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                r = _run_bash_script(shell, script, env = env, capture_output = True, text = True)
                assert r.returncode == 0, f"scan aborted: {r.stderr}"
                assert (
                    r.stdout.splitlines()[-1] == expected
                ), f"lspci scan wrong for {lspci_out!r}: {r.stdout!r}"

    def test_install_sh_infer_gfx_gated_on_wsl_runtime(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        body = _extract_sh_function_body(source, "_infer_linux_amd_gfx_arch")
        assert body, "could not extract _infer_linux_amd_gfx_arch"
        override = body.find("UNSLOTH_ROCM_GFX_ARCH")
        dxg = body.find("/dev/dxg")
        rocdxg = body.find("librocdxg")
        # Anchor on the cpuinfo grep itself, not on a comment that mentions it.
        infer = body.find("grep -qiE 'Ryzen AI Max")
        assert override >= 0 and dxg >= 0 and rocdxg >= 0 and infer >= 0
        assert "microsoft" in body, "WSL gate must also detect WSL via /proc/version"
        assert override < dxg, "the explicit override must return before the WSL gate"
        assert (
            dxg < infer and rocdxg < infer
        ), "the WSL/librocdxg gate must run before the cpuinfo/lspci inference"

    def test_install_sh_reroute_is_x86_64_only(self):
        """ROCm torch wheels are not published for arm64."""
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        idx = source.find("_linux_inferred_gfx=$(_infer_linux_amd_gfx_arch")
        assert idx >= 0, "reroute consumer not found"
        window = source[max(0, idx - 400) : idx]
        assert (
            'case "$_ARCH" in x86_64|amd64)' in window
        ), "the inferred-gfx reroute must guard on x86_64|amd64 arch"

    def test_install_sh_reroute_skips_visible_rocm_gpu(self):
        """A */cpu index with visible ROCm GPUs is deliberate."""
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        idx = source.find("_linux_inferred_gfx=$(_infer_linux_amd_gfx_arch")
        assert idx >= 0, "reroute consumer not found"
        window = source[max(0, idx - 700) : idx]
        assert (
            "! _has_amd_rocm_gpu" in window
        ), "the reroute must be gated on _has_amd_rocm_gpu being false"
        assert (
            '[ -n "${UNSLOTH_ROCM_GFX_ARCH:-}" ] || ! _has_amd_rocm_gpu' in window
        ), "an explicit UNSLOTH_ROCM_GFX_ARCH override must bypass the visible-GPU gate"

    def test_install_sh_reroute_exports_gfx_for_setup_sh(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assign = source.find('TORCH_INDEX_URL="${_amd_mirror}/${_amd_family}/"')
        assert assign >= 0, "inferred-gfx index assignment not found"
        block_end = source.find("esac", assign)
        assert (
            'export UNSLOTH_ROCM_GFX_ARCH="$_linux_inferred_gfx"' in source[assign:block_end]
        ), "the reroute must export the inferred gfx for the setup.sh handoff"
        setup_source = (PACKAGE_ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
        assert "UNSLOTH_ROCM_GFX_ARCH" in setup_source

    def test_amd_arch_index_url_linux_honors_amd_mirror(self):
        m = stack_mod
        with (
            patch.object(m, "IS_WINDOWS", False),
            patch.dict(os.environ, {"UNSLOTH_AMD_ROCM_MIRROR": "https://mirror.local/rocm"}),
        ):
            assert m._amd_arch_index_url("gfx1151") == "https://mirror.local/rocm/gfx1151/"
        with (
            patch.object(m, "IS_WINDOWS", False),
            patch.dict(os.environ, {"UNSLOTH_AMD_ROCM_MIRROR": ""}),
        ):
            assert m._amd_arch_index_url("gfx1151") == "https://repo.amd.com/rocm/whl/gfx1151/"
            assert m._amd_arch_index_url("gfx9999") is None
        with patch.object(m, "IS_WINDOWS", True):
            assert m._amd_arch_index_url("gfx1151") == m._windows_rocm_index_url("gfx1151")

    def test_amd_arch_index_url_refuses_miscomputing_arch(self):
        """gfx1033 miscomputes, so it gets no ROCm index even with an override."""
        m = stack_mod
        with (
            patch.object(m, "IS_WINDOWS", False),
            patch.dict(os.environ, {"UNSLOTH_AMD_ROCM_MIRROR": ""}),
        ):
            assert m._amd_arch_index_url("gfx1033") is None
            assert m._amd_arch_index_url("GFX1033") is None
            for _gfx in ("gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1036"):
                assert m._amd_arch_index_url(_gfx) == "https://repo.amd.com/rocm/whl/gfx103X-all/"

    def test_a_windows_mirror_token_ending_in_a_slash_survives_the_join(self):
        _mirror = "https://mirror.example/whl?token=YWJj/"
        # The Windows mirror base is read once at import, so set the env before loading.
        with patch.dict(os.environ, {"UNSLOTH_ROCM_WINDOWS_MIRROR": _mirror}):
            _spec = importlib.util.spec_from_file_location("stack_mirror_query", _STACK_PATH)
            m = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(m)
        with patch.object(m, "IS_WINDOWS", True):
            assert m._windows_rocm_index_url("gfx1151") == (
                "https://mirror.example/whl/gfx1151/?token=YWJj/"
            )
        with (
            patch.object(m, "IS_WINDOWS", False),
            patch.dict(os.environ, {"UNSLOTH_AMD_ROCM_MIRROR": _mirror}),
        ):
            assert m._amd_arch_index_url("gfx1151") == (
                "https://mirror.example/whl/gfx1151/?token=YWJj/"
            )
        with patch.object(stack_mod, "_ROCM_WINDOWS_INDEX_BASE", "https://mirror.example/whl/"):
            assert stack_mod._windows_rocm_index_url("gfx1151") == (
                "https://mirror.example/whl/gfx1151/"
            )

    def test_a_query_authenticated_mirror_says_pip_cannot_use_it(self):
        """pip joins package names as path, so a query or fragment mirror URL cannot resolve."""
        m = stack_mod
        for _base in ("https://mirror.example/whl?token=x", "https://mirror.example/whl#tok"):
            m._WARNED_QUERY_INDEX_BASES.discard(_base)
            _said = []
            with patch.object(m, "_safe_print", side_effect = _said.append):
                m._index_url_join(_base, "gfx110X-all")
                m._index_url_join(_base, "gfx110X-all")
            assert len(_said) == 1, _said
            assert "netrc" in _said[0] and "credential" in _said[0], _said
        # Userinfo lives in the netloc, which the join never touches.
        _plain = "https://user:token@mirror.example/whl"
        _quiet = []
        with patch.object(m, "_safe_print", side_effect = _quiet.append):
            assert m._index_url_join(_plain, "gfx110X-all") == (
                "https://user:token@mirror.example/whl/gfx110X-all/"
            )
        assert _quiet == [], _quiet

    def test_strix_gfx_detection_in_install_sh(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "gfx1151" in source and "gfx1150" in source

    def test_rocm71_override_to_amd_arch_index_in_install_sh(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "repo.amd.com/rocm/whl" in source
        assert "_strix_gfx" in source
        strix_idx = source.find("_amd_strix_base")
        assert strix_idx != -1
        ctx = source[strix_idx : strix_idx + 500]
        assert "_strix_gfx" in ctx

    def test_radeon_repo_bypassed_for_strix_in_install_sh(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "_amd_gpu_radeon=false" in source

    def test_strix_override_warns_with_moe_utils_reference(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "moe_utils" in source or "_grouped_mm" in source

    def test_strix_override_scoped_below_arch_floor(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        # Switch on the index LEAF: a mirror base path may contain its own rocm token.
        assert 'case "$_torch_index_leaf" in' in source
        assert '_rocm_leaf_below "$_torch_index_leaf" 7 13' in source
        shell = shutil.which("sh") or shutil.which("bash")
        if not shell:
            pytest.skip("no POSIX shell to execute _rocm_leaf_below")
        match = re.search(r"^_rocm_leaf_below\(\) \{.*?^\}", source, re.S | re.M)
        assert match, "could not extract _rocm_leaf_below from install.sh"
        fn = match.group(0)

        def below(leaf):
            return (
                subprocess.run(
                    [shell, "-c", f'{fn}\n_rocm_leaf_below "$1" 7 13', "_", leaf]
                ).returncode
                == 0
            )

        for leaf in ("rocm6.0", "rocm7.0", "rocm7.1", "rocm7.2", "rocm7.12"):
            assert below(leaf), f"{leaf} must reroute (below arch floor 7.13)"
        for leaf in ("rocm7.13", "rocm7.14", "rocm8.0", "gfx1151", "cu128", "cpu"):
            assert not below(leaf), f"{leaf} must NOT reroute (>= floor or non-rocm)"

    def test_gfx_probe_survives_no_match_under_set_e(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the probe block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        block = re.search(
            r'^        _gfx_all=\$\(printf[^\n]*\n.*?(?=^        _strix_gfx="")',
            source,
            re.S | re.M,
        )
        assert block, "could not extract the gfx-detection block"
        with tempfile.TemporaryDirectory() as d:
            # Real `amd-smi list` carries no arch; the shim proves `static --asic` answers.
            amd_smi = (
                '#!/bin/sh\ncase "$1" in\n'
                '  list) printf "GPU: 0\\n    BDF: 0000:03:00.0\\n" ;;\n'
                '  *) printf "GPU: 0\\n    TARGET_GRAPHICS_VERSION: gfx1151\\n" ;;\n'
                "esac\n"
            )
            for name, body in (
                ("rocminfo", '#!/bin/sh\ncat <<"EOT"\nno gpu here\nEOT\n'),
                ("amd-smi", amd_smi),
            ):
                p = os.path.join(d, name)
                with open(p, "w", encoding = "utf-8") as f:
                    f.write(body)
                os.chmod(p, 0o755)
            script = (
                'set -euo pipefail\nHIP_VISIBLE_DEVICES=""\nROCR_VISIBLE_DEVICES=""\n'
                + _gpu_record_helpers(source)
                + "\n"
                + block.group(0)
                + '\nprintf "OK:%s\\n" "$_gfx_all"\n'
            )
            env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
            r = _run_bash_script(shell, script, env = env, capture_output = True, text = True)
            assert r.returncode == 0, f"probe aborted under set -e: {r.stderr}"
            assert "OK:gfx1151" in r.stdout, f"amd-smi fallback not reached: {r.stdout!r}"

    def test_strix_reroute_reprobes_when_mask_hides_all(self):
        shell = shutil.which("bash")
        if not shell:
            pytest.skip("bash needed to execute the probe block")
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        block = re.search(
            r'^        _gfx_all=\$\(printf[^\n]*\n.*?(?=^        _strix_gfx="")',
            source,
            re.S | re.M,
        )
        assert block, "could not extract the gfx-detection block"
        with tempfile.TemporaryDirectory() as d:
            # The fake rocminfo honours ROCR_VISIBLE_DEVICES like the real tool.
            rocminfo = (
                "#!/bin/sh\n"
                'case "${ROCR_VISIBLE_DEVICES-__unset__}" in\n'
                '  __unset__) printf "Name: gfx1151\\nName: gfx1201\\n" ;;\n'
                '  ""|-1) echo "no visible agents" ;;\n'
                '  1) printf "Name: gfx1201\\n" ;;\n'
                '  *) printf "Name: gfx1151\\nName: gfx1201\\n" ;;\n'
                "esac\n"
            )
            for name, body in (("rocminfo", rocminfo), ("amd-smi", "#!/bin/sh\nexit 0\n")):
                p = os.path.join(d, name)
                with open(p, "w", encoding = "utf-8") as f:
                    f.write(body)
                os.chmod(p, 0o755)
            script = (
                "set -euo pipefail\n"
                + _gpu_record_helpers(source)
                + "\n"
                + block.group(0)
                + '\nprintf "OK:%s\\n" "$_runtime_gfx"\n'
            )

            def run(**extra):
                env = dict(os.environ, PATH = d + os.pathsep + os.environ.get("PATH", ""))
                env.pop("UNSLOTH_ROCM_GFX_ARCH", None)
                # CUDA_VISIBLE_DEVICES is HIP's alias; leaving it set makes the test depend on the host.
                for name in _visibility_mask_names(source):
                    env.pop(name, None)
                env.update(extra)
                return _run_bash_script(shell, script, env = env, capture_output = True, text = True)

            r = run(ROCR_VISIBLE_DEVICES = "-1")
            assert r.returncode == 0, f"masked probe aborted: {r.stderr}"
            assert "OK:gfx1151" in r.stdout, f"reroute blinded by full mask: {r.stdout!r}"
            # A set-but-empty mask hides every agent too.
            r0 = run(ROCR_VISIBLE_DEVICES = "")
            assert r0.returncode == 0, f"empty-mask probe aborted: {r0.stderr}"
            assert "OK:gfx1151" in r0.stdout, f"reroute blinded by empty mask: {r0.stdout!r}"
            # A partial mask is already reflected; no unmasked re-probe may override the pick.
            r2 = run(ROCR_VISIBLE_DEVICES = "1")
            assert r2.returncode == 0, f"partial-mask probe aborted: {r2.stderr}"
            assert "OK:gfx1201" in r2.stdout, f"partial mask selection lost: {r2.stdout!r}"

    def test_the_probe_clears_every_visibility_mask_production_reads(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        names = _visibility_mask_names(source)
        assert set(names) == {
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        }, names
        for name in names:
            assert name in source, name

    def test_strix_routing_helpers_cover_rocm714(self):
        # Mirrors install.sh _rocm_leaf_below: reroute only below the 7.13 arch floor.
        assert stack_mod._generic_pytorch_rocm_tag((7, 14)) == "rocm7.2"
        assert stack_mod._strix_needs_amd_arch_index((7, 14)) is True
        assert stack_mod._strix_needs_amd_arch_index((7, 0)) is True
        assert stack_mod._strix_needs_amd_arch_index((6, 0)) is True
        # No generic tag below 6.0, so the per-arch index is the only route.
        assert stack_mod._strix_needs_amd_arch_index((5, 0)) is True

    def test_torch_constraint_updated_for_strix_amd_index(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "TORCH_CONSTRAINT" in source and "2.11" in source

    def test_torch_constraint_211_matches_leaf_not_whole_url(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        # Only _grouped_mm-bug families get torch>=2.11; gfx90a/908 stay bare.
        assert (
            'case "$_torch_index_leaf" in\n    rocm7.2|gfx120x-all|gfx1151|gfx1150|gfx1152|gfx103x-all|gfx110x-all)'
            in source
        ), (
            "the torch>=2.11 constraint must match the specific gfx leaves that need "
            "it (rocm7.2|gfx120x-all|gfx1151|gfx1150|gfx1152|gfx103x-all|gfx110x-all), not a bare gfx* or the URL"
        )

    def test_amd_rocm_mirror_env_var_respected(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "UNSLOTH_AMD_ROCM_MIRROR" in source

    def test_tauri_family_recognises_amd_arch_url(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "rocm/whl/gfx" in source


class TestSetupShGccInstallDir:
    def test_gcc_install_dir_search_loop_present(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "_GCC_INSTALL_DIR" in source
        assert "/usr/lib/gcc/x86_64-linux-gnu" in source

    def test_gcc_install_dir_checks_include_dir(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "include" in source and "_GCC_INSTALL_DIR" in source

    def test_gcc_install_dir_appended_to_cmake_hip_flags(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "CMAKE_HIP_FLAGS" in source
        assert "gcc-install-dir" in source

    def test_gcc_install_dir_only_applied_in_hip_build_block(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        hip_idx = source.find("GGML_HIP=ON")
        gcc_idx = source.find("gcc-install-dir")
        assert hip_idx != -1 and gcc_idx != -1
        assert hip_idx < gcc_idx

    def test_gcc_install_dir_logs_substep(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "gcc install dir" in source or "GCC_INSTALL_DIR" in source


_MAIN_PY_PATH = PACKAGE_ROOT / "studio" / "backend" / "main.py"
_HARDWARE_PY_PATH = PACKAGE_ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py"


class TestServerStartupRocmFixes:
    def test_main_py_sets_bnb_rocm_version(self):
        source = _MAIN_PY_PATH.read_text(encoding = "utf-8")
        assert "BNB_ROCM_VERSION" in source

    def test_main_py_bnb_detection_scoped_to_win32(self):
        source = _MAIN_PY_PATH.read_text(encoding = "utf-8")
        win32_idx = source.find('sys.platform == "win32"')
        bnb_idx = source.find("BNB_ROCM_VERSION")
        assert win32_idx != -1 and bnb_idx != -1
        assert win32_idx < bnb_idx

    def test_main_py_bnb_dll_detection_uses_glob(self):
        source = _MAIN_PY_PATH.read_text(encoding = "utf-8")
        assert "libbitsandbytes_rocm" in source

    def test_main_py_bnb_falls_back_to_72(self):
        source = _MAIN_PY_PATH.read_text(encoding = "utf-8")
        assert '"72"' in source or "'72'" in source

    def test_main_py_bnb_only_set_when_not_already_in_env(self):
        source = _MAIN_PY_PATH.read_text(encoding = "utf-8")
        assert '"BNB_ROCM_VERSION" not in os.environ' in source

    # The venv hipInfo.exe is an unsigned uv launcher Smart App Control blocks; keep its dir off PATH.

    @pytest.mark.parametrize("path_attr", ["_MAIN_PY_PATH", "_WORKER_PATH", "_STACK_PATH"])
    def test_no_venv_scripts_prepended_to_path(self, path_attr):
        source = globals()[path_attr].read_text(encoding = "utf-8")
        assert "_scripts_dir + os.pathsep" not in source

    def test_hardware_py_injects_distributed_c10d_stub(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "_distributed_c10d" in source

    def test_hardware_py_stub_injected_before_distributed_import(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        c10d_idx = source.find("_distributed_c10d")
        dist_idx = source.find("import torch.distributed")
        assert c10d_idx != -1 and dist_idx != -1
        assert c10d_idx < dist_idx

    def test_hardware_py_stub_uses_types_moduletype(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "ModuleType" in source

    def test_hardware_py_stub_scoped_to_win32(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert 'platform == "win32"' in source or "win32" in source

    def test_hardware_py_stub_exposes_fake_process_group(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "FakeProcessGroup" in source

    def test_hardware_py_stub_exposes_process_group(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "ProcessGroup" in source

    def test_hardware_py_stub_uses_setattr_for_symbols(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "setattr" in source

    def test_hardware_py_stub_all_c10d_siblings_covered(self):
        source = _HARDWARE_PY_PATH.read_text(encoding = "utf-8")
        assert "_distributed_c10d" in source
        assert "_distributed_autograd" in source
        assert "_distributed_rpc" in source


class TestHipSdkInstalledButDeviceInaccessible:
    def test_install_ps1_has_hip_sdk_installed_flag(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HipSdkInstalled" in source

    def test_setup_ps1_has_hip_sdk_installed_flag(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HipSdkInstalled" in source

    def test_install_ps1_sets_flag_when_hipinfo_binary_found(self):
        """The gate may carry more conditions, but must still test $hipinfoExe itself."""
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        gate = re.search(r"^(\s*)if \(\$hipinfoExe\b[^\n]*\) \{\n", source, re.MULTILINE)
        assert gate, "install.ps1: no 'if ($hipinfoExe ...)' block"
        body = [line.strip() for line in source[gate.end() :].splitlines() if line.strip()]
        assert body[0].startswith("$HipSdkInstalled = $true"), body[:2]

    def test_setup_ps1_sets_flag_when_hipinfo_binary_found(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        hipinfo_block_idx = source.find("if ($hipinfoExe)")
        sdk_flag_idx = source.find("$HipSdkInstalled = $true", hipinfo_block_idx)
        assert hipinfo_block_idx != -1 and sdk_flag_idx != -1
        assert sdk_flag_idx > hipinfo_block_idx

    def test_install_ps1_version_capture_runs_when_sdk_installed(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "HasROCm -or $HipSdkInstalled" in source or "$HipSdkInstalled" in source

    def test_setup_ps1_version_capture_runs_when_sdk_installed(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "HasROCm -or $HipSdkInstalled" in source or "$HipSdkInstalled" in source

    def test_install_ps1_distinct_message_for_sdk_found_but_device_inaccessible(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "not ROCm-accessible" in source

    def test_setup_ps1_distinct_message_for_sdk_found_but_device_inaccessible(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "not ROCm-accessible" in source

    def test_install_ps1_driver_guidance_in_sdk_found_branch(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "driver issue" in source

    def test_setup_ps1_driver_guidance_in_sdk_found_branch(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "driver issue" in source

    def test_install_ps1_cpu_hint_distinguishes_driver_vs_no_sdk(self):
        source = _INSTALL_PS1_PATH.read_text(encoding = "utf-8")
        assert "GPU not ROCm-accessible" in source


class TestNormalizeForwardedGfx:
    def test_plain_token(self):
        assert _normalize_forwarded_gfx("gfx1151") == "gfx1151"

    def test_uppercase_normalized(self):
        assert _normalize_forwarded_gfx("GFX1151") == "gfx1151"

    def test_extracts_from_noise(self):
        assert _normalize_forwarded_gfx("gcnArchName: gfx942") == "gfx942"

    def test_malformed_is_ignored(self):
        assert _normalize_forwarded_gfx("not-a-gpu") is None

    def test_empty_and_none(self):
        assert _normalize_forwarded_gfx("") is None
        assert _normalize_forwarded_gfx(None) is None


class TestApplyHostOverrides:
    def test_forwarded_gfx_fills_empty_probe(self):
        host = rocm_host(rocm_gfx_target = None)
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1151")
        assert out.has_rocm is True
        assert out.rocm_gfx_target == "gfx1151"

    def test_forwarded_gfx_implies_rocm(self):
        out = _apply_host_overrides(cpu_host(), override_rocm_gfx = "gfx1200")
        assert out.has_rocm is True
        assert out.rocm_gfx_target == "gfx1200"

    def test_forwarded_gfx_does_not_clobber_probed_arch(self, monkeypatch):
        # setup.ps1's amd-smi branch drops comma masks, so its pick may be another physical GPU.
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1010", rocm_gfx_targets = ["gfx1100", "gfx1010"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1100")
        assert out.rocm_gfx_target == "gfx1010"
        assert out.rocm_gfx_targets == ["gfx1100", "gfx1010"]
        assert out.has_rocm is True

    def test_shadowing_igpu_does_not_veto_the_forwarded_dgpu(self, monkeypatch):
        # Setup skips a leading APU but _pick_rocm_gfx_target() reads it as device 0 (#7776).
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_v, raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1103", rocm_gfx_targets = ["gfx1103", "gfx1200"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1200")
        assert out.rocm_gfx_target == "gfx1200"
        assert out.rocm_gfx_targets == ["gfx1103", "gfx1200"]

    def test_masked_host_still_keeps_the_probed_arch(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        host = rocm_host(rocm_gfx_target = "gfx1103", rocm_gfx_targets = ["gfx1103", "gfx1200"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1200")
        assert out.rocm_gfx_target == "gfx1103"

    def test_shadowing_exception_needs_a_probed_dgpu(self, monkeypatch):
        # A family label is a bundle name, so gfx103X over a gfx1033 APU stays advisory.
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_v, raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1033", rocm_gfx_targets = ["gfx1033"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx103X")
        assert out.rocm_gfx_target == "gfx1033"

    def test_forwarded_gfx_absent_from_host_stays_authoritative(self, monkeypatch):
        # An arch no probe reported is an explicit override for a stale probe, so it wins.
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1100", rocm_gfx_targets = ["gfx1100"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1151")
        assert out.rocm_gfx_target == "gfx1151"
        # HIP names the target arch, not the cards present, so the probed gfx1100 stays listed.
        assert out.rocm_gfx_targets == ["gfx1100", "gfx1151"]
        assert out.has_rocm is True

    def test_forwarded_family_label_never_overrides_a_probed_arch(self, monkeypatch):
        # The update path derives --rocm-gfx from a family-named asset, so it stays advisory.
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1033", rocm_gfx_targets = ["gfx1033"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx103X")
        assert out.rocm_gfx_target == "gfx1033"
        assert out.has_rocm is True

    def test_forwarded_family_label_still_fills_an_unprobed_arch(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        out = _apply_host_overrides(cpu_host(), override_rocm_gfx = "gfx110X")
        assert out.rocm_gfx_target == "gfx110x"
        assert out.has_rocm is True

    def test_forwarded_gfx_matching_active_keeps_physical_gfx_list(self, monkeypatch):
        # Collapsing the list would hide other AMD cards from the auto-Vulkan floor check.
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        host = rocm_host(rocm_gfx_target = "gfx1010", rocm_gfx_targets = ["gfx1100", "gfx1010"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1010")
        assert out.rocm_gfx_target == "gfx1010"
        assert out.rocm_gfx_targets == ["gfx1100", "gfx1010"]

    def test_forwarded_gfx_never_drops_a_probed_physical_gpu(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        host = rocm_host(rocm_gfx_target = "gfx803", rocm_gfx_targets = ["gfx1100", "gfx803"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx900")
        assert out.rocm_gfx_target == "gfx900"
        assert out.rocm_gfx_targets == ["gfx1100", "gfx803", "gfx900"]

    def test_forwarded_gfx_not_duplicated_when_already_probed(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx803")
        host = rocm_host(rocm_gfx_target = "gfx1100", rocm_gfx_targets = ["gfx1100", "gfx803"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx803")
        assert out.rocm_gfx_target == "gfx803"
        assert out.rocm_gfx_targets == ["gfx1100", "gfx803"]

    def test_forwarded_gfx_on_an_unprobed_host_lists_only_itself(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
        out = _apply_host_overrides(cpu_host(), override_rocm_gfx = "gfx803")
        assert out.rocm_gfx_target == "gfx803"
        assert out.rocm_gfx_targets == ["gfx803"]

    def test_manual_env_override_still_wins_over_probe(self, monkeypatch):
        # UNSLOTH_ROCM_GFX_ARCH is the manual escape hatch for wrong probes, so it stays authoritative.
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1151")
        host = rocm_host(rocm_gfx_target = "gfx1100", rocm_gfx_targets = ["gfx1100"])
        out = _apply_host_overrides(host, override_rocm_gfx = "gfx1151")
        assert out.rocm_gfx_target == "gfx1151"
        assert out.rocm_gfx_targets == ["gfx1100", "gfx1151"]

    def test_has_rocm_only_keeps_probe_gfx(self):
        out = _apply_host_overrides(cpu_host(), override_has_rocm = True)
        assert out.has_rocm is True
        assert out.rocm_gfx_target is None

    def test_malformed_forwarded_gfx_falls_back_to_has_rocm(self):
        out = _apply_host_overrides(cpu_host(), override_has_rocm = True, override_rocm_gfx = "junk")
        assert out.has_rocm is True
        assert out.rocm_gfx_target is None

    def test_no_overrides_leaves_host_unchanged(self):
        host = nvidia_host()
        assert _apply_host_overrides(host) is host


class TestRocmGfxForwarding:
    def test_installer_exposes_rocm_gfx_arg(self):
        source = _PREBUILT_PATH.read_text(encoding = "utf-8")
        assert '"--rocm-gfx"' in source
        assert 'os.environ.get("UNSLOTH_ROCM_GFX_ARCH")' in source

    def test_setup_sh_forwards_rocm_gfx(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "--rocm-gfx" in source
        assert '"$_setup_gfx"' in source

    def test_setup_sh_forwards_has_rocm(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert "--has-rocm" in source
        assert "_setup_amd_detected" in source

    def test_setup_ps1_forwards_rocm_gfx(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert "--rocm-gfx" in source
        assert "$script:ROCmGfxArch" in source

    def test_setup_sh_routes_unconditionally_to_fork(self):
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        assert '_HELPER_RELEASE_REPO="unslothai/llama.cpp"' in source
        assert '_HELPER_RELEASE_REPO="ggml-org/llama.cpp"' not in source

    def test_setup_ps1_routes_unconditionally_to_fork(self):
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        assert '$HelperReleaseRepo = "unslothai/llama.cpp"' in source
        assert "$HelperReleaseRepo = if (" not in source

    @staticmethod
    def _resolve_setup_sh_repo(
        host_machine,
        nvidia_usable,
        setup_gfx,
        rocm_gfx_arch_env = "",
    ):
        """PATH is emptied so tooling probes miss."""
        import shutil

        bash = shutil.which("bash")
        if bash is None:
            pytest.skip("bash not available")
        source = _SETUP_SH_PATH.read_text(encoding = "utf-8")
        start = source.index('\n_HELPER_RELEASE_REPO="unslothai/llama.cpp"\n') + 1
        end = source.index("\n_LLAMA_PR=", start)
        block = source[start:end]
        assert "_HELPER_RELEASE_REPO" in block, "setup.sh routing anchors not found"
        env = {
            "PATH": "",
            "ROUTING_BLOCK": block,
            "_HOST_SYSTEM": "Linux",
            "_HOST_MACHINE": host_machine,
            "_setup_nvidia_usable": "true" if nvidia_usable else "false",
            "_setup_gfx": setup_gfx,
            "UNSLOTH_ROCM_GFX_ARCH": rocm_gfx_arch_env,
        }
        result = subprocess.run(
            [bash, "-c", 'eval "$ROUTING_BLOCK"; printf "%s" "$_HELPER_RELEASE_REPO"'],
            capture_output = True,
            text = True,
            timeout = 30,
            env = env,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    @pytest.mark.parametrize(
        "machine, nvidia_usable, setup_gfx, env_gfx",
        [
            ("x86_64", False, "", ""),
            ("aarch64", False, "", ""),
            ("x86_64", False, "gfx1100", ""),
            ("x86_64", False, "", "gfx1100"),
            ("x86_64", True, "", ""),
        ],
    )
    def test_setup_sh_routing_block_always_resolves_to_fork(
        self, machine, nvidia_usable, setup_gfx, env_gfx
    ):
        assert (
            self._resolve_setup_sh_repo(
                machine, nvidia_usable, setup_gfx, rocm_gfx_arch_env = env_gfx
            )
            == "unslothai/llama.cpp"
        )

    @staticmethod
    def _resolve_setup_ps1_repo():
        import shutil

        pwsh = shutil.which("pwsh")
        if pwsh is None:
            pytest.skip("pwsh not available")
        source = _SETUP_PS1_PATH.read_text(encoding = "utf-8")
        line = next(
            (ln for ln in source.splitlines() if ln.strip().startswith("$HelperReleaseRepo =")),
            None,
        )
        assert line is not None, "$HelperReleaseRepo selection not found in setup.ps1"
        harness = f"{line}\nWrite-Output $HelperReleaseRepo"
        # run_pwsh: a killed pwsh would read as $HelperReleaseRepo failing.
        result = run_pwsh(
            [pwsh, "-NoProfile", "-Command", harness],
            capture_output = True,
            text = True,
            timeout = 60,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def test_setup_ps1_routing_resolves_to_fork(self):
        assert self._resolve_setup_ps1_repo() == "unslothai/llama.cpp"


_pick_rocm_gfx_target = prebuilt_mod._pick_rocm_gfx_target


def test_pick_rocm_gfx_target_honors_cuda_visible_devices(monkeypatch):
    # rocminfo really does report each token twice.
    probe_out = "gfx1151\ngfx1151\ngfx1100\ngfx1100"
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _pick_rocm_gfx_target(probe_out) == "gfx1100"


def test_pick_rocm_gfx_target_cuda_visible_devices_minus_one_returns_none(monkeypatch):
    probe_out = "gfx1151\ngfx1100"
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert _pick_rocm_gfx_target(probe_out) is None


def test_pick_rocm_gfx_target_same_arch_multi_gpu(monkeypatch):
    """Regression: same-arch GPUs must not be collapsed (no dict.fromkeys)."""
    probe_out = (
        "***\nAgent 1\n***\n  gfx1100 some info\n  gfx1100\n"
        "***\nAgent 2\n***\n  gfx1100 some info\n  gfx1100\n"
        "***\nAgent 3\n***\n  gfx1151 some info\n  gfx1151\n"
    )
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2")
    assert _pick_rocm_gfx_target(probe_out) == "gfx1151"


_LLAMA_CPP_PATH = PACKAGE_ROOT / "studio" / "backend" / "core" / "inference" / "llama_cpp.py"


class TestWslSystemRocmLibDirs:
    def test_empty_without_dev_dxg(self):
        with patch("os.path.exists", return_value = False):
            assert prebuilt_mod._wsl_system_rocm_lib_dirs() == []

    def test_empty_on_bare_metal_linux(self):
        with patch("os.path.exists", lambda p: p == "/dev/dxg"):
            with patch(
                "builtins.open",
                mock_open(read_data = "Linux version 6.8.0-generic"),
            ):
                assert prebuilt_mod._wsl_system_rocm_lib_dirs() == []

    def test_returns_system_lib_on_wsl_with_librocdxg(self):
        # os.path.join uses "\" on a Windows test host.
        def _exists(p):
            p = str(p).replace("\\", "/")
            return p in ("/dev/dxg", "/opt/rocm/lib/librocdxg.so")

        with patch("os.path.exists", _exists):
            with patch(
                "builtins.open",
                mock_open(read_data = "Linux version 5.15.0-microsoft-standard-WSL2"),
            ):
                assert prebuilt_mod._wsl_system_rocm_lib_dirs() == ["/opt/rocm/lib"]

    def test_empty_on_wsl_without_librocdxg(self):
        with patch("os.path.exists", lambda p: p == "/dev/dxg"):
            with patch(
                "builtins.open",
                mock_open(read_data = "microsoft-standard-WSL2"),
            ):
                assert prebuilt_mod._wsl_system_rocm_lib_dirs() == []


class TestBinaryEnvWslOrdering:
    @staticmethod
    def _linux_host():
        return HostInfo(
            system = "Linux",
            machine = "x86_64",
            is_windows = False,
            is_linux = True,
            is_macos = False,
            is_x86_64 = True,
            is_arm64 = False,
            nvidia_smi = None,
            driver_cuda_version = None,
            compute_caps = [],
            visible_cuda_devices = None,
            has_physical_nvidia = False,
            has_usable_nvidia = False,
            has_rocm = True,
        )

    def test_wsl_prepends_system_rocm_and_sets_hsa(self, tmp_path):
        binary = tmp_path / "bundle" / "llama-server"
        binary.parent.mkdir(parents = True)
        binary.write_text("")
        # dedupe_existing_dirs drops non-existent dirs, so use a real dir.
        sys_rocm = tmp_path / "sysrocm"
        sys_rocm.mkdir()
        with patch.object(prebuilt_mod, "_wsl_system_rocm_lib_dirs", return_value = [str(sys_rocm)]):
            with patch.dict(os.environ, {}, clear = True):
                env = prebuilt_mod.binary_env(binary, tmp_path, self._linux_host())
        ld = env["LD_LIBRARY_PATH"].split(os.pathsep)
        # Compare resolved paths (dedupe_existing_dirs calls Path.resolve()).
        ld_resolved = [str(Path(p).resolve()) for p in ld]
        assert ld_resolved[0] == str(sys_rocm.resolve())
        assert str(binary.parent.resolve()) in ld_resolved
        assert ld_resolved.index(str(sys_rocm.resolve())) < ld_resolved.index(
            str(binary.parent.resolve())
        )
        assert env.get("HSA_ENABLE_DXG_DETECTION") == "1"

    def test_bare_metal_linux_unchanged(self, tmp_path):
        binary = tmp_path / "bundle" / "llama-server"
        binary.parent.mkdir(parents = True)
        binary.write_text("")
        with patch.object(prebuilt_mod, "_wsl_system_rocm_lib_dirs", return_value = []):
            with patch.dict(os.environ, {}, clear = True):
                env = prebuilt_mod.binary_env(binary, tmp_path, self._linux_host())
        ld = env["LD_LIBRARY_PATH"].split(os.pathsep)
        assert ld[0] == str(binary.parent)
        assert "HSA_ENABLE_DXG_DETECTION" not in env


class TestInstallShDropinPersistence:
    def test_has_persist_helper(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        assert "_persist_rocm_wsl_dropin()" in source

    def test_gate5_early_return_persists_dropin(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        gate = source.find("Name:[[:space:]]*gfx[1-9]/ && !/generic/")
        assert gate != -1
        window = source[gate : gate + 900]
        assert "_persist_rocm_wsl_dropin" in window
        assert window.find("_persist_rocm_wsl_dropin") < window.find("return 0")

    def test_persist_helper_gated_on_librocdxg(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        body_start = source.find("_persist_rocm_wsl_dropin()")
        body = source[body_start : body_start + 1200]
        assert "librocdxg.so" in body
        assert "profile.d/unsloth-rocm-wsl.sh" in body


_STRIXHALO_WSL_PATH = PACKAGE_ROOT / "scripts" / "install_rocm_wsl_strixhalo.sh"


class TestWslRerouteNvidiaGuard:
    def test_reroute_calls_nvidia_helper_before_amd_signal(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        start = source.find("_maybe_reroute_strixhalo_to_2404()")
        assert start != -1
        end = source.find("\n}", start)
        assert end != -1
        body = source[start:end]
        nv = body.find("_has_usable_nvidia_gpu")
        wmi = body.find("_wsl_amd_gpu_name")
        assert nv != -1, "reroute must consult _has_usable_nvidia_gpu before deciding to reroute"
        assert wmi != -1
        assert nv < wmi
        assert body.find("return 0", nv) < wmi

    def test_nvidia_helper_and_deps_defined_before_reroute_callsite(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        call = source.find("\n_maybe_reroute_strixhalo_to_2404 || true")
        assert call != -1
        for fn in ("_run_bounded() {", "_cvd_hides_nvidia() {", "_has_usable_nvidia_gpu() {"):
            idx = source.find(fn)
            assert idx != -1 and idx < call, f"{fn} must be defined before the reroute call"


class TestStrixhaloGfxOverridePipefail:
    """grep -q under pipefail can SIGPIPE printf and misreport the arch on large output."""

    def test_gfx_override_uses_consuming_grep(self):
        source = _STRIXHALO_WSL_PATH.read_text(encoding = "utf-8")
        idx = source.find('grep -E "Name:[[:space:]]*${GFX}')
        assert idx != -1, "GFX override must use a consuming grep -E (not grep -q)"
        line = source[idx : source.find("\n", idx)]
        assert ">/dev/null" in line
        assert 'grep -qE "Name:[[:space:]]*${GFX}' not in source


class TestLlamaCppRuntimeWslOrdering:
    def test_has_wsl_helper(self):
        source = _LLAMA_CPP_PATH.read_text(encoding = "utf-8")
        assert "_wsl_system_rocm_lib_dirs" in source

    def test_prepends_before_binary_dir(self):
        source = _LLAMA_CPP_PATH.read_text(encoding = "utf-8")
        idx_helper = source.find("lib_dirs.extend(_wsl_system_rocm_lib_dirs())")
        idx_binary = source.find("lib_dirs.append(binary_dir)")
        assert idx_helper != -1 and idx_binary != -1
        assert idx_helper < idx_binary


class TestRocmWslSupplyChainPins:
    """Unattended sudo: fetched code must use an immutable ref; a branch means root execution."""

    def test_helper_is_fetched_from_a_pinned_commit_not_a_branch(self):
        source = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        start = source.find("_maybe_bootstrap_rocm_wsl()")
        assert start != -1
        body = source[start : source.find("\n}", start)]
        assert (
            "unsloth/main/scripts/install_rocm_wsl_strixhalo.sh" not in body
        ), "the helper must not be fetched from the mutable main branch"
        ref = re.search(r'_ROCM_WSL_HELPER_REF="([0-9a-f]+)"', body)
        assert ref is not None, "the helper fetch must pin a full commit SHA"
        assert len(ref.group(1)) == 40
        assert "${_ROCM_WSL_HELPER_REF}/scripts/install_rocm_wsl_strixhalo.sh" in body
        assert 'grep -q "^UNSLOTH_ROCM_WSL_HELPER_CONTRACT=2$" "$_rw_helper"' in body
        assert "predates the pinned-source check" in body

    def test_librocdxg_ref_is_pinned_and_verified_before_build(self):
        source = _STRIXHALO_WSL_PATH.read_text(encoding = "utf-8")
        assert (
            "UNSLOTH_LIBROCDXG_REF:-develop" not in source
        ), "librocdxg must not default to a moving branch"
        sha = re.search(r'LIBROCDXG_SHA="\$\{UNSLOTH_LIBROCDXG_SHA:-([0-9a-f]{40})\}"', source)
        assert sha is not None, "librocdxg must default to a pinned commit SHA"
        # The ref is that commit, so even a helper with no SHA check gets an immutable revision.
        ref = re.search(r'LIBROCDXG_REF="\$\{UNSLOTH_LIBROCDXG_REF:-([0-9a-f]{40})\}"', source)
        assert ref is not None and ref.group(1) == sha.group(1)
        # A failed checkout must not fall through to the default branch.
        assert "_co_failed=1" in source
        assert "Refusing to build the repository's default branch instead" in source
        idx_check = source.find("git rev-parse HEAD")
        idx_cmake = source.find("cmake .. -DWIN_SDK")
        idx_install = source.find("$SUDO make install")
        assert idx_check != -1 and idx_check < idx_cmake < idx_install

    def test_install_sh_forwards_the_same_librocdxg_pin_as_the_helper(self):
        # The pin copies must never disagree, or a bumped helper builds a stale rev.
        install_sh = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        helper = _STRIXHALO_WSL_PATH.read_text(encoding = "utf-8")
        fwd_ref = re.search(r'_rw_dxg_ref="([0-9a-f]{40})"', install_sh)
        fwd_sha = re.search(r'_rw_dxg_sha="\$_rw_dxg_ref"', install_sh)
        own_ref = re.search(r'LIBROCDXG_REF="\$\{UNSLOTH_LIBROCDXG_REF:-([0-9a-f]{40})\}"', helper)
        own_sha = re.search(r'LIBROCDXG_SHA="\$\{UNSLOTH_LIBROCDXG_SHA:-([0-9a-f]{40})\}"', helper)
        assert None not in (fwd_ref, fwd_sha, own_ref, own_sha)
        assert fwd_ref.group(1) == own_ref.group(1) == own_sha.group(1)
        # A SHA is forwarded as the ref, for helpers that ignore UNSLOTH_LIBROCDXG_SHA.
        assert 'if [ -n "$_rw_dxg_sha" ]; then\n        _rw_dxg_ref="$_rw_dxg_sha"' in install_sh
        assert '_rw_dxg_ref="${UNSLOTH_LIBROCDXG_REF:-}"' in install_sh
        assert (
            'UNSLOTH_LIBROCDXG_REF="$_rw_dxg_ref" UNSLOTH_LIBROCDXG_SHA="$_rw_dxg_sha"'
            in install_sh
        )

    def test_helper_contract_matches_what_install_sh_requires(self):
        install_sh = _INSTALL_SH_PATH.read_text(encoding = "utf-8")
        helper = _STRIXHALO_WSL_PATH.read_text(encoding = "utf-8")
        required = re.search(r'grep -q "\^UNSLOTH_ROCM_WSL_HELPER_CONTRACT=(\d+)\$"', install_sh)
        declared = re.search(r"^UNSLOTH_ROCM_WSL_HELPER_CONTRACT=(\d+)$", helper, re.M)
        assert required is not None and declared is not None
        assert required.group(1) == declared.group(1)
        assert "git rev-parse HEAD" in helper
        assert "_co_failed=1" in helper


class TestRocmMiscomputingArchDemotion:
    def _demotion_calls(
        self,
        monkeypatch,
        label,
        archs,
        env = None,
        codes_fn = None,
        kfd = (),
        return_result = False,
    ):
        calls = []
        monkeypatch.setattr(stack_mod, "_kfd_gfx_targets", lambda: list(kfd))
        monkeypatch.setattr(stack_mod, "NO_TORCH", False)
        monkeypatch.setattr(stack_mod, "IS_WINDOWS", False)
        monkeypatch.setattr(stack_mod, "IS_MACOS", False)
        monkeypatch.setattr(stack_mod, "_installed_torch_label_on_disk", lambda: label)
        monkeypatch.setattr(
            stack_mod, "_detect_amd_gfx_codes", codes_fn or (lambda **_kw: list(archs))
        )
        monkeypatch.setattr(stack_mod, "_infer_linux_amd_gfx_arch", lambda: None)
        monkeypatch.setattr(
            stack_mod,
            "_probe_torch_runtime",
            lambda: (True, True, label, "7.1" if "+rocm" in label else "", ""),
        )
        monkeypatch.setattr(stack_mod, "pip_install", lambda *a, **k: calls.append((a, k)))
        for _var in (
            "UNSLOTH_TORCH_INDEX_URL",
            "UNSLOTH_TORCH_INDEX_FAMILY",
            "UNSLOTH_ROCM_GFX_ARCH",
        ):
            monkeypatch.delenv(_var, raising = False)
        for _var, _val in (env or {}).items():
            monkeypatch.setenv(_var, _val)
        result = stack_mod._ensure_cpu_torch()
        return (calls, result) if return_result else calls

    def test_installed_rocm_torch_on_gfx1033_is_demoted(self, monkeypatch):
        calls = self._demotion_calls(monkeypatch, "2.10.0+rocm7.1", ["gfx1033"])
        assert len(calls) == 1, "gfx1033 kept its ROCm torch across the upgrade"
        assert "--force-reinstall" in calls[0][0]
        assert "download.pytorch.org/whl/cpu" in str(calls[0])

    @pytest.mark.parametrize("family", ["cpu", "current"])
    def test_an_unusable_non_rocm_family_still_requires_the_demotion(self, monkeypatch, family):
        monkeypatch.setattr(stack_mod, "_PYTORCH_WHL_BASE", "https://mirror.example/whl?token=abc")
        calls, repair_ok = self._demotion_calls(
            monkeypatch,
            "2.10.0+rocm7.1",
            ["gfx1033"],
            env = {"UNSLOTH_TORCH_INDEX_FAMILY": family},
            return_result = True,
        )
        assert calls == []
        assert repair_ok is False

    def test_an_unusable_rocm_family_may_explicitly_retain_rocm(self, monkeypatch):
        monkeypatch.setattr(stack_mod, "_PYTORCH_WHL_BASE", "https://mirror.example/whl?token=abc")
        calls, repair_ok = self._demotion_calls(
            monkeypatch,
            "2.10.0+rocm7.1",
            ["gfx1033"],
            env = {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm7.2"},
            return_result = True,
        )
        assert calls == []
        assert repair_ok is not False

    def test_hsa_spoofed_gfx1033_is_still_demoted(self, monkeypatch):
        """HSA_OVERRIDE_GFX_VERSION=10.3.0 makes rocminfo report gfx1033 as gfx1030; the probe must ignore it."""
        seen = {}

        def _codes(**kw):
            seen.update(kw)
            return ["gfx1030"] if not kw.get("ignore_hsa_override") else ["gfx1033"]

        calls = self._demotion_calls(monkeypatch, "2.10.0+rocm7.1", [], codes_fn = _codes)
        assert seen.get("ignore_hsa_override") is True
        assert len(calls) == 1

    def test_a_mask_cannot_shrink_the_host_to_its_bad_gpu(self, monkeypatch):
        """A mask hiding the healthy GPU must not leave only the bad one."""
        seen = {}

        def _codes(**kw):
            seen.update(kw)
            return ["gfx1033"] if not kw.get("ignore_visible_masks") else ["gfx1033", "gfx1100"]

        calls = self._demotion_calls(
            monkeypatch,
            "2.10.0+rocm7.1",
            [],
            env = {"ROCR_VISIBLE_DEVICES": "0"},
            codes_fn = _codes,
        )
        assert seen.get("ignore_visible_masks") is True
        assert calls == [], "a mask shrank the host to its miscomputing GPU"

    def test_kfd_topology_names_the_arch_when_no_runtime_does(self, monkeypatch):
        calls = self._demotion_calls(monkeypatch, "2.10.0+rocm7.1", [], kfd = ["gfx1033"])
        assert len(calls) == 1, "gfx1033 kept its ROCm torch with only KFD to name it"
        assert "--force-reinstall" in calls[0][0]
        assert "download.pytorch.org/whl/cpu" in str(calls[0])

    def test_kfd_reports_every_node_so_a_mixed_host_keeps_rocm(self, monkeypatch):
        assert (
            self._demotion_calls(monkeypatch, "2.10.0+rocm7.1", [], kfd = ["gfx1033", "gfx1100"])
            == []
        )

    def test_the_runtime_probe_still_wins_over_kfd(self, monkeypatch):
        assert (
            self._demotion_calls(monkeypatch, "2.10.0+rocm7.1", ["gfx1100"], kfd = ["gfx1033"]) == []
        )

    def test_a_declared_arch_does_not_outrank_the_silicon(self, monkeypatch):
        """Probes run first, so a stale declared arch cannot outrank them."""
        calls = self._demotion_calls(
            monkeypatch,
            "2.10.0+rocm7.1",
            ["gfx1033"],
            env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1030"},
        )
        assert len(calls) == 1, "a declared arch hid the silicon from the demotion"

    def test_kfd_outranks_a_declared_arch(self, monkeypatch):
        """_infer_linux_amd_gfx_arch() returns the declared arch first, so KFD must be consulted before it."""
        calls = self._demotion_calls(
            monkeypatch,
            "2.10.0+rocm7.1",
            [],
            kfd = ["gfx1033"],
            env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1030"},
        )
        assert len(calls) == 1, "the declared arch outranked the kernel"

    def test_env_override_names_the_arch(self, monkeypatch):
        calls = self._demotion_calls(
            monkeypatch, "2.10.0+rocm7.1", [], env = {"UNSLOTH_ROCM_GFX_ARCH": "GFX1033"}
        )
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "label, archs, env, why",
        [
            ("2.10.0+rocm7.1", ["gfx1030"], None, "gfx1030 demoted"),
            ("2.10.0+rocm7.1", ["gfx906"], None, "gfx906 demoted"),
            ("2.10.0+rocm7.1", ["gfx1033", "gfx1100"], None, "mixed host demoted"),
            ("2.10.0+cu128", ["gfx1033"], None, "CUDA torch demoted"),
            ("2.10.0", ["gfx1033"], None, "CPU torch reinstalled for nothing"),
            (
                "2.10.0+rocm7.1",
                ["gfx1033"],
                {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm7.2"},
                "explicit ROCm pin overridden",
            ),
            (
                "2.10.0+rocm7.1",
                ["gfx1033"],
                {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm7.2"},
                "explicit family pin overridden",
            ),
        ],
    )
    def test_no_demotion_outside_the_measured_case(self, monkeypatch, label, archs, env, why):
        assert self._demotion_calls(monkeypatch, label, archs, env) == [], why

    @pytest.mark.parametrize(
        "codes, expect_install",
        [
            (["gfx1033"], False),
            (["gfx1100"], True),
        ],
    )
    def test_ensure_rocm_torch_declines_a_miscomputing_target(
        self, monkeypatch, codes, expect_install
    ):
        calls = []
        monkeypatch.setattr(stack_mod, "IS_WINDOWS", False)
        monkeypatch.setattr(stack_mod, "IS_MACOS", False)
        monkeypatch.setattr("platform.machine", lambda: "x86_64")
        monkeypatch.setattr(stack_mod, "_TORCH_BACKEND", "")
        monkeypatch.setattr(stack_mod, "_has_usable_nvidia_gpu", lambda: False)
        monkeypatch.setattr(stack_mod, "_has_rocm_gpu", lambda: True)
        monkeypatch.setattr(stack_mod, "_detect_amd_gfx_codes", lambda **_kw: list(codes))
        monkeypatch.setattr(stack_mod, "_kfd_gfx_targets", lambda: [])
        monkeypatch.setattr(stack_mod, "_infer_linux_amd_gfx_arch", lambda: None)
        monkeypatch.setattr(stack_mod, "_detect_rocm_version", lambda: (7, 1))
        monkeypatch.setattr(stack_mod, "pip_install_try", lambda *a, **k: True)
        monkeypatch.setattr(stack_mod, "pip_install", lambda *a, **k: calls.append((a, k)))
        for _var in (
            "UNSLOTH_TORCH_INDEX_URL",
            "UNSLOTH_TORCH_INDEX_FAMILY",
            "UNSLOTH_ROCM_GFX_ARCH",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ):
            monkeypatch.delenv(_var, raising = False)
        _probe = MagicMock(returncode = 0, stdout = _MARK + "2.10.0+cpu||\n")
        with patch("os.path.isdir", return_value = True):
            with patch("subprocess.run", return_value = _probe):
                stack_mod._ensure_rocm_torch()
        assert bool(calls) is expect_install, calls

    def test_a_stale_override_does_not_start_a_rocm_to_cpu_cycle(self, monkeypatch):
        """A stale override must not win the inferred path, or updates cycle ROCm/CPU torch."""
        calls = []
        monkeypatch.setattr(stack_mod, "IS_WINDOWS", False)
        monkeypatch.setattr(stack_mod, "IS_MACOS", False)
        monkeypatch.setattr(stack_mod, "NO_TORCH", False)
        monkeypatch.setattr(stack_mod, "_TORCH_BACKEND", "")
        monkeypatch.setattr(stack_mod, "_has_usable_nvidia_gpu", lambda: False)
        monkeypatch.setattr(stack_mod, "_has_rocm_gpu", lambda: False)
        monkeypatch.setattr(stack_mod, "_detect_amd_gfx_codes", lambda **_kw: ["gfx1033"])
        monkeypatch.setattr(stack_mod, "_kfd_gfx_targets", lambda: [])
        monkeypatch.setattr(stack_mod, "pip_install", lambda *a, **k: calls.append(a))
        monkeypatch.setattr(stack_mod, "pip_install_try", lambda *a, **k: True)
        monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1030")
        for _var in ("UNSLOTH_TORCH_INDEX_URL", "UNSLOTH_TORCH_INDEX_FAMILY"):
            monkeypatch.delenv(_var, raising = False)
        _probe = MagicMock(returncode = 0, stdout = _MARK + "2.10.0+cpu||\n")
        with patch("os.path.isdir", return_value = True):
            with patch("subprocess.run", return_value = _probe):
                stack_mod._ensure_rocm_torch()
        assert calls == [], f"a stale override still bought the ROCm stack: {calls}"

    def test_probe_is_skipped_when_no_rocm_torch_is_installed(self, monkeypatch):
        monkeypatch.setattr(stack_mod, "IS_WINDOWS", False)
        monkeypatch.setattr(stack_mod, "IS_MACOS", False)
        monkeypatch.setattr(stack_mod, "_installed_torch_label_on_disk", lambda: "2.10.0+cu128")

        def _boom(**_kw):
            raise AssertionError("probed the AMD arch on a host with no ROCm torch")

        monkeypatch.setattr(stack_mod, "_detect_amd_gfx_codes", _boom)
        monkeypatch.setattr(stack_mod, "_infer_linux_amd_gfx_arch", _boom)
        monkeypatch.setattr(stack_mod, "_kfd_gfx_targets", _boom)
        for _var in ("UNSLOTH_TORCH_INDEX_URL", "UNSLOTH_TORCH_INDEX_FAMILY"):
            monkeypatch.delenv(_var, raising = False)
        assert stack_mod._rocm_miscomputing_host() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_the_shell_extractor_says_so_when_a_function_is_gone():
    source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
    with pytest.raises(AssertionError, match = "_amd_rocm_gpu_visible"):
        _extract_sh_function_body(source, "_amd_rocm_gpu_visible")


def test_the_extractor_still_returns_the_probe_it_does_define():
    source = (PACKAGE_ROOT / "install.sh").read_text(encoding = "utf-8")
    body = _extract_sh_function_body(source, "_has_amd_rocm_gpu")
    assert body.startswith("_has_amd_rocm_gpu() {") and "vendor_id" in body


class TestBnbRocmProvenance:
    """--force-reinstall downloads before checking, so a no-op update must not refetch bnb."""

    URL = "https://example.invalid/bitsandbytes-1.33.7.preview-py3-none-manylinux.whl"
    # ETag and size
    ASSET = '"3f2a"|43000000'

    @pytest.fixture(autouse = True)
    def _healthy_payload(self, monkeypatch):
        monkeypatch.setattr(stack_mod, "_installed_bnb_provenance", _real_bnb_provenance)
        monkeypatch.setattr(stack_mod.install_manifest, "damaged_payload_files", lambda *a, **k: [])
        monkeypatch.setattr(stack_mod, "_bnb_asset_identity", lambda _url: self.ASSET)
        monkeypatch.setattr(stack_mod, "_BNB_ROCM_PASS_ASSET", None)

    def _evidence(self, monkeypatch, **extra):
        monkeypatch.setattr(
            stack_mod,
            "_PASS_EVIDENCE",
            {"bnb_rocm": f"url:{self.URL}", "bnb_rocm_asset": self.ASSET, **extra},
        )

    def test_a_republished_wheel_at_the_same_url_is_fetched_again(self, monkeypatch):
        """continuous-release_main replaces the file, so a recorded URL cannot identify it."""
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        monkeypatch.setattr(stack_mod, "_bnb_asset_identity", lambda _url: '"9c1d"|43100000')
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_an_unreachable_release_page_keeps_the_recorded_build(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        monkeypatch.setattr(stack_mod, "_bnb_asset_identity", lambda _url: None)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is True
        assert stack_mod._BNB_ROCM_PASS_ASSET == self.ASSET

    def test_a_run_that_recorded_no_asset_identity_reinstalls_once(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", {"bnb_rocm": f"url:{self.URL}"})
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_the_kept_asset_identity_is_what_the_pass_records(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is True
        assert stack_mod._BNB_ROCM_PASS_ASSET == self.ASSET
        monkeypatch.setattr(
            stack_mod,
            "_bnb_asset_identity",
            lambda _url: (_ for _ in ()).throw(AssertionError("second HEAD")),
        )
        stack_mod._record_bnb_rocm_provenance()
        assert stack_mod._BNB_ROCM_PASS_ASSET == self.ASSET

    def _installed(self, monkeypatch, version, direct_url):
        monkeypatch.setattr(stack_mod, "_installed_distribution_version", lambda _n: version)
        monkeypatch.setattr(stack_mod, "_installed_direct_url", lambda _n: direct_url)

    def test_a_matching_direct_url_recorded_last_run_is_kept(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is True

    def test_a_forced_pass_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", None)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_the_escape_hatch_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        monkeypatch.setenv(stack_mod._FULL_DEPS_ENV, "1")
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_a_damaged_payload_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(
            stack_mod.install_manifest,
            "damaged_payload_files",
            lambda *a, **k: ["bitsandbytes/libbitsandbytes_rocm.so"],
        )
        self._evidence(monkeypatch)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_an_absent_bitsandbytes_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, None, None)
        self._evidence(monkeypatch)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_a_wheel_url_that_moved_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        self._evidence(monkeypatch)
        assert stack_mod._bnb_rocm_install_is_current(self.URL + ".new") is False

    def test_a_wheel_nobody_recorded_reinstalls(self, monkeypatch):
        self._installed(monkeypatch, "0.50.2", None)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", {"bnb_rocm": None})
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_a_recorded_pypi_fallback_is_kept(self, monkeypatch):
        self._installed(monkeypatch, "0.50.2", None)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", {"bnb_rocm": "version:0.50.2"})
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is True

    MOVING = (
        "https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/"
        "continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl"
    )

    @pytest.mark.parametrize("recorded", [None, "url", "version:0.51.0"])
    @pytest.mark.parametrize(
        "version,direct_url,kept",
        [
            ("0.51.1.dev0", MOVING, False),
            ("0.50.0", None, False),
            ("0.50.2", None, True),
            ("0.51.0", None, True),
            ("0.52.0", None, True),
            ("0.52.0.dev0", "file:///home/me/bitsandbytes", True),
            ("0.49.2", "file:///home/me/bitsandbytes", False),
        ],
    )
    def test_pypi_replaces_only_the_moving_release_and_builds_below_the_floor(
        self, monkeypatch, version, direct_url, kept, recorded
    ):
        """With or without evidence of an earlier pass, which every Studio release discards."""
        self._installed(monkeypatch, version, direct_url)
        monkeypatch.setattr(stack_mod, "_BNB_ROCM_PASS_PROVENANCE", None)
        evidence = f"url:{self.MOVING}" if recorded == "url" else recorded
        monkeypatch.setattr(
            stack_mod, "_PASS_EVIDENCE", None if recorded is None else {"bnb_rocm": evidence}
        )
        assert stack_mod._bnb_rocm_install_is_current(None) is kept

    def test_pypi_is_reinstalled_when_damaged_or_when_all_dependencies_are_asked_for(
        self, monkeypatch
    ):
        self._installed(monkeypatch, "0.51.0", None)
        monkeypatch.setattr(stack_mod, "_BNB_ROCM_PASS_PROVENANCE", None)
        monkeypatch.setenv(stack_mod._FULL_DEPS_ENV, "1")
        assert stack_mod._bnb_rocm_install_is_current(None) is False
        monkeypatch.delenv(stack_mod._FULL_DEPS_ENV)
        assert stack_mod._bnb_rocm_install_is_current(None) is True
        monkeypatch.setattr(
            stack_mod.install_manifest, "damaged_payload_files", lambda *a, **k: ["x.so"]
        )
        assert stack_mod._bnb_rocm_install_is_current(None) is False

    def test_a_filename_version_match_stands_in_for_a_missing_direct_url(self, monkeypatch):
        """1.33.7.preview in the filename is 1.33.7rc0 in the metadata."""
        assert stack_mod._bnb_wheel_version(self.URL) == "1.33.7.preview"
        assert stack_mod._versions_are_same_release("1.33.7rc0", "1.33.7.preview") is True
        assert stack_mod._bnb_provenance_matches_request("version:1.33.7rc0", self.URL) is True

    def test_the_second_call_of_one_pass_does_not_repeat_the_install(self, monkeypatch):
        """_ensure_rocm_torch runs twice per dependency pass."""
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", None)
        monkeypatch.setattr(stack_mod, "_BNB_ROCM_PASS_PROVENANCE", None)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False
        stack_mod._record_bnb_rocm_provenance()
        assert stack_mod._BNB_ROCM_PASS_PROVENANCE == f"url:{self.URL}"
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is True

    def test_a_clobber_between_the_two_calls_is_still_repaired(self, monkeypatch):
        """With-deps steps between the two calls can re-resolve bnb to a generic wheel."""
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(stack_mod, "_PASS_EVIDENCE", None)
        monkeypatch.setattr(stack_mod, "_BNB_ROCM_PASS_PROVENANCE", None)
        stack_mod._record_bnb_rocm_provenance()
        self._installed(monkeypatch, "0.50.2", None)
        assert stack_mod._bnb_rocm_install_is_current(self.URL) is False

    def test_a_kept_wheel_is_still_recorded_for_the_next_update(self, monkeypatch):
        import ast

        source = _STACK_PATH.read_text(encoding = "utf-8")
        calls = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_record_bnb_rocm_provenance"
        ]
        # Two per platform path: the install arm and the keep arm.
        assert len(calls) == 4
        assert '"bnb_rocm": _BNB_ROCM_PASS_PROVENANCE,' in source

    def test_a_current_wheel_makes_the_linux_path_install_nothing(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setattr(stack_mod, "_bnb_rocm_prerelease_url", lambda: self.URL)
        self._evidence(monkeypatch)
        pip, pip_try = run_ensure_rocm_torch(
            probe = json.dumps({"version": "2.10.0+rocm7.1", "hip": "7.1", "cuda": None}),
            _has_rocm_gpu = True,
            _detect_rocm_version = (7, 1),
        )
        assert pip.call_count == 0
        assert pip_try.call_count == 0

    def test_a_current_wheel_makes_the_windows_path_install_nothing(self, monkeypatch):
        self._installed(monkeypatch, "1.33.7rc0", self.URL)
        monkeypatch.setitem(stack_mod._BNB_ROCM_PRERELEASE_URLS, "win_amd64", self.URL)
        self._evidence(monkeypatch)
        monkeypatch.setattr(stack_mod, "_persist_bnb_rocm_version", lambda _v: True)
        monkeypatch.setattr(stack_mod, "_detect_bnb_rocm_dll_ver", lambda: "72")
        with patch.object(stack_mod, "pip_install_try", return_value = True) as mock_pip:
            assert stack_mod._install_bnb_windows_rocm() is True
        assert mock_pip.call_count == 0


class _Py39(tuple):
    major, minor, micro = 3, 9, 18


def test_python_39_keeps_rdna4_off_the_amd_arch_index(monkeypatch):
    monkeypatch.setattr(sys, "version_info", _Py39((3, 9, 18, "final", 0)))
    spec = importlib.util.spec_from_file_location("studio_install_python_stack_py39", _STACK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not {"gfx1200", "gfx1201"} & mod._AMD_ARCH_INDEX_FLOOR_GFX
    assert {"gfx1150", "gfx1151", "gfx1152"} <= mod._AMD_ARCH_INDEX_FLOOR_GFX
    assert {"gfx1200", "gfx1201"} <= stack_mod._AMD_ARCH_INDEX_FLOOR_GFX
