# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The llama.cpp source-build fallback ships ggml-rpc-server (setup.sh / setup.ps1)."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason = "setup.sh assumes a POSIX host")
from unsloth_pwsh_runner import run_pwsh

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
SETUP_SH = PACKAGE_ROOT / "studio" / "setup.sh"
SETUP_PS1 = PACKAGE_ROOT / "studio" / "setup.ps1"
MODULE_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"

BASH = "/bin/bash"
PWSH = "/usr/bin/pwsh"
PWSH_AVAILABLE = os.path.isfile(PWSH) and os.access(PWSH, os.X_OK)
requires_pwsh = pytest.mark.skipif(not PWSH_AVAILABLE, reason = "pwsh not available")

SH_FUNCTIONS = ("_llama_rpc_server_target", "_llama_macos_rdma_gate_ok", "_llama_build_rpc_server")
CPU_FALLBACK_COPY = 'CPU_FALLBACK_CMAKE_ARGS="$CMAKE_ARGS"'


def _sh() -> str:
    return SETUP_SH.read_text(encoding = "utf-8")


def _ps1() -> str:
    return SETUP_PS1.read_text(encoding = "utf-8")


def _bash_function(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", text, re.S | re.M)
    assert match is not None, f"{name} is not defined in setup.sh"
    return match.group(0)


def _source_build_block(text: str) -> str:
    start = text.index("# ── 9. Build llama.cpp binaries")
    end = text.index("fi  # end _SKIP_GGUF_BUILD check", start)
    return text[start:end]


def _ps1_step_f(text: str) -> str:
    start = text.index("# -- Step G: Build the RPC server")
    end = text.index("# Swap temp build dir into final location", start)
    return text[start:end]


class TestSetupShConfigure:
    def test_rpc_on_and_rdma_off_are_set_once_before_the_cpu_fallback_copy(self):
        """Both flags on the shared CMAKE_ARGS, BEFORE CPU_FALLBACK_CMAKE_ARGS copies it, so every
        configure carries them."""
        block = _source_build_block(_sh())
        assert block.count("-DGGML_RPC=ON") == 1
        assert block.count("-DGGML_RPC_RDMA=OFF") == 1
        flags = 'CMAKE_ARGS="$CMAKE_ARGS -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF"'
        assert block.index(flags) < block.index(CPU_FALLBACK_COPY)
        base = block.index('CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release')
        darwin = block.index('if [ "$_HOST_SYSTEM" = "Darwin" ]; then')
        assert base < block.index(flags) < darwin

    def test_backend_selection_is_untouched(self):
        block = _source_build_block(_sh())
        assert (
            'CMAKE_ARGS="$CMAKE_ARGS -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"'
            in block
        )
        assert 'CMAKE_ARGS="$CMAKE_ARGS -DGGML_HIP=ON"' in block
        assert (
            'CMAKE_ARGS="$CMAKE_ARGS -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON '
            '-DGGML_METAL_USE_BF16=ON -DCMAKE_INSTALL_RPATH=@loader_path -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"'
        ) in block
        assert 'CPU_FALLBACK_CMAKE_ARGS="$CPU_FALLBACK_CMAKE_ARGS -DGGML_METAL=OFF"' in block


class TestSetupShTargets:
    def test_rpc_server_follows_every_visual_server_build(self):
        lines = _source_build_block(_sh()).splitlines()
        visual = [
            i
            for i, line in enumerate(lines)
            if "--target llama-diffusion-gemma-visual-server" in line
        ]
        assert len(visual) == 2
        assert lines[visual[0] + 1].strip() == '_llama_build_rpc_server ""'
        assert "(cpu fallback)" in lines[visual[1]]
        assert lines[visual[1] + 1].strip() == '_llama_build_rpc_server " (cpu fallback)"'

    def test_required_targets_are_exactly_as_before(self):
        lines = _source_build_block(_sh()).splitlines()
        server = [line for line in lines if "--target llama-server" in line]
        assert len(server) == 3
        for line in server:
            assert (
                "|| BUILD_OK=false" in line or 'if ! run_quiet_no_exit "build llama-server"' in line
            )
        quantize = [line for line in lines if "--target llama-quantize" in line]
        assert len(quantize) == 2
        assert all(line.rstrip().endswith("|| true") for line in quantize)

    def test_rpc_target_is_optional(self):
        """The RPC build line is best-effort; BUILD_OK=false in the helper is only the macOS no-RPC
        rebuild of llama-server, i.e. a failed required target."""
        helper = _bash_function(_sh(), "_llama_build_rpc_server")
        rpc = [line for line in helper.splitlines() if '--target "$_target"' in line]
        assert len(rpc) == 1
        assert rpc[0].rstrip().endswith("|| true")
        for line in helper.splitlines():
            if "BUILD_OK=false" in line:
                assert "--target llama-server" in line or line.strip() == "BUILD_OK=false"
        assert "-DGGML_RPC=OFF" in helper

    def test_no_root_level_link_for_the_rpc_server(self):
        """rpc_server_binary() searches build/bin first; the prebuilt path made the same call
        (install_from_archives links nothing at the root either)."""
        for line in _source_build_block(_sh()).splitlines():
            if "ln -sf" in line:
                assert "rpc-server" not in line

    def test_gate_reads_the_cache_and_otool(self):
        gate = _bash_function(_sh(), "_llama_macos_rdma_gate_ok")
        assert "GGML_RPC_RDMA" in gate and "CMakeCache.txt" in gate
        assert "otool -L" in gate and "librdma" in gate
        assert "grep -qi 'librdma'" not in gate


_PRELUDE = textwrap.dedent(
    """
    set -euo pipefail
    C_WARN=; C_ERR=; C_DIM=; C_OK=; C_RST=
    step() { printf 'step %s: %s\\n' "$1" "$2"; }
    substep() { printf 'substep %s\\n' "$1"; }
    verbose_substep() { printf 'verbose %s\\n' "$1"; }
    run_quiet_no_exit() { shift; "$@"; }
    """
)

_STUB_CMAKE = textwrap.dedent(
    """\
    #!/bin/bash
    printf '%s\\n' "$*" >> "$CMAKE_LOG"
    case " $* " in
        *" --target ggml-rpc-server "*|*" --target rpc-server "*)
            [ "${FAIL_RPC:-0}" = 1 ] && exit 1 ;;
        *" --target llama-server "*)
            [ "${FAIL_SERVER:-0}" = 1 ] && exit 1 ;;
        *" -S "*)
            mkdir -p "$STUB_BUILD_DIR"
            printf 'GGML_RPC_RDMA:BOOL=OFF\\n' > "$STUB_BUILD_DIR/CMakeCache.txt" ;;
    esac
    exit 0
    """
)

_STUB_OTOOL = "#!/bin/bash\nprintf '%s\\n' \"${OTOOL_OUT:-}\"\n"


@pytest.fixture
def sh_env(tmp_path):
    tree = tmp_path / "tree"
    (tree / "tools" / "rpc").mkdir(parents = True)
    (tree / "tools" / "rpc" / "CMakeLists.txt").write_text("set(TARGET ggml-rpc-server)\n")
    (tree / "build").mkdir()
    (tree / "build" / "CMakeCache.txt").write_text("GGML_RPC_RDMA:BOOL=OFF\n")
    (tree / "build" / "bin").mkdir()
    (tree / "build" / "bin" / "libggml-rpc.dylib").write_bytes(b"")
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    for name, body in (("cmake", _STUB_CMAKE), ("otool", _STUB_OTOOL)):
        stub = stub_bin / name
        stub.write_text(body)
        stub.chmod(0o755)
    log = tmp_path / "cmake.log"
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{stub_bin}:{env['PATH']}",
            "CMAKE_LOG": str(log),
            "STUB_BUILD_DIR": str(tree / "build"),
        }
    )
    return tree, log, env


def _run_helpers(env: dict, script: str, **extra_env) -> subprocess.CompletedProcess:
    text = _sh()
    functions = "".join(_bash_function(text, name) for name in SH_FUNCTIONS)
    run_env = dict(env)
    run_env.update(extra_env)
    return subprocess.run(
        [BASH, "-c", _PRELUDE + functions + textwrap.dedent(script)],
        capture_output = True,
        text = True,
        timeout = 60,
        env = run_env,
    )


def _build_script(
    tree: Path,
    host: str,
    metal: str = "false",
) -> str:
    return f"""
        _BUILD_TMP='{tree}'; NCPU=3; CMAKE_GENERATOR_ARGS=""
        CMAKE_ARGS="-DGGML_METAL=ON -DGGML_RPC=ON"; CPU_FALLBACK_CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_RPC=ON"
        _TRY_METAL_CPU_FALLBACK={metal}; _HOST_SYSTEM={host}; BUILD_OK=true
        _llama_build_rpc_server " (label)"
        echo "BUILD_OK=$BUILD_OK"
    """


@_POSIX_ONLY
class TestSetupShHelpersRun:
    @pytest.mark.parametrize(
        ("layout", "expected"),
        [
            ("tools/rpc:set(TARGET ggml-rpc-server)", "ggml-rpc-server"),
            ("tools/rpc:set(TARGET rpc-server)", "rpc-server"),
            ("examples/rpc:add_executable(rpc-server rpc-server.cpp)", "rpc-server"),
            ("", ""),
        ],
        ids = ["current", "older-tools", "legacy-examples", "no-rpc-tool"],
    )
    def test_target_name_follows_the_tree(self, tmp_path, layout, expected):
        tree = tmp_path / "tree"
        tree.mkdir()
        if layout:
            sub, content = layout.split(":", 1)
            (tree / sub).mkdir(parents = True)
            (tree / sub / "CMakeLists.txt").write_text(content + "\n")
        result = _run_helpers(os.environ.copy(), f"_llama_rpc_server_target '{tree}'; echo")
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected

    def test_builds_the_resolved_target_on_linux(self, sh_env):
        tree, log, env = sh_env
        result = _run_helpers(env, _build_script(tree, "Linux"))
        assert result.returncode == 0, result.stderr
        calls = log.read_text(encoding = "utf-8").splitlines()
        assert calls == [f"--build {tree}/build --config Release --target ggml-rpc-server -j3"]
        assert "BUILD_OK=true" in result.stdout

    def test_a_failed_rpc_build_keeps_the_build_ok(self, sh_env):
        tree, log, env = sh_env
        result = _run_helpers(env, _build_script(tree, "Linux"), FAIL_RPC = "1")
        assert result.returncode == 0, result.stderr
        assert "BUILD_OK=true" in result.stdout
        assert len(log.read_text(encoding = "utf-8").splitlines()) == 1

    def test_a_tree_without_the_tool_builds_nothing_and_stays_ok(self, sh_env):
        tree, log, env = sh_env
        (tree / "tools" / "rpc" / "CMakeLists.txt").unlink()
        result = _run_helpers(env, _build_script(tree, "Linux"))
        assert result.returncode == 0, result.stderr
        assert not log.exists()
        assert "BUILD_OK=true" in result.stdout

    def test_macos_with_rdma_off_and_nothing_linked_passes(self, sh_env):
        tree, log, env = sh_env
        result = _run_helpers(
            env, _build_script(tree, "Darwin"), OTOOL_OUT = "\t@rpath/libggml-base.0.dylib"
        )
        assert result.returncode == 0, result.stderr
        assert len(log.read_text(encoding = "utf-8").splitlines()) == 1
        assert "rebuilding without GGML_RPC" not in result.stdout
        assert "BUILD_OK=true" in result.stdout

    @pytest.mark.parametrize("cache", ["GGML_RPC_RDMA:BOOL=OFF", "GGML_RPC_RDMA:UNINITIALIZED=OFF"])
    def test_gate_accepts_an_off_cache_of_either_type(self, sh_env, cache):
        tree, _log, env = sh_env
        (tree / "build" / "CMakeCache.txt").write_text(cache + "\n")
        result = _run_helpers(env, f"_llama_macos_rdma_gate_ok '{tree}/build'; echo gate=$?")
        assert result.stdout.strip() == "gate=0", result.stderr

    @pytest.mark.parametrize(
        ("cache", "otool_out"),
        [
            ("GGML_RPC_RDMA:BOOL=ON", ""),
            ("GGML_RPC_RDMA:BOOL=OFF", "\t/usr/lib/librdma.dylib (compatibility version 1.0.0)"),
        ],
        ids = ["cache-on", "librdma-linked"],
    )
    def test_gate_rejects_rdma(self, sh_env, cache, otool_out):
        tree, _log, env = sh_env
        (tree / "build" / "CMakeCache.txt").write_text(cache + "\n")
        result = _run_helpers(
            env,
            f"_llama_macos_rdma_gate_ok '{tree}/build' && echo gate=0 || echo gate=1",
            OTOOL_OUT = otool_out,
        )
        assert result.stdout.strip() == "gate=1", result.stderr

    @pytest.mark.parametrize(
        "metal", ["true", "false"], ids = ["metal-config", "cpu-fallback-config"]
    )
    def test_macos_rdma_leak_rebuilds_without_rpc_from_the_active_args(self, sh_env, metal):
        tree, log, env = sh_env
        result = _run_helpers(
            env, _build_script(tree, "Darwin", metal = metal), OTOOL_OUT = "\t/usr/lib/librdma.dylib"
        )
        assert result.returncode == 0, result.stderr
        assert "rebuilding without GGML_RPC" in result.stdout
        calls = log.read_text(encoding = "utf-8").splitlines()
        expected_args = (
            "-DGGML_METAL=ON -DGGML_RPC=ON" if metal == "true" else "-DGGML_METAL=OFF -DGGML_RPC=ON"
        )
        assert calls == [
            f"--build {tree}/build --config Release --target ggml-rpc-server -j3",
            f"-S {tree} -B {tree}/build {expected_args} -DGGML_RPC=OFF",
            f"--build {tree}/build --config Release --target llama-server -j3",
            f"--build {tree}/build --config Release --target llama-quantize -j3",
            f"--build {tree}/build --config Release --target llama-fit-params -j3",
            f"--build {tree}/build --config Release --target llama-diffusion-gemma-visual-server -j3",
        ]
        assert "BUILD_OK=true" in result.stdout

    def test_only_a_failed_llama_server_rebuild_fails_the_build(self, sh_env):
        tree, _log, env = sh_env
        result = _run_helpers(
            env,
            _build_script(tree, "Darwin"),
            OTOOL_OUT = "\t/usr/lib/librdma.dylib",
            FAIL_SERVER = "1",
        )
        assert result.returncode == 0, result.stderr
        assert "BUILD_OK=false" in result.stdout


class TestSetupPs1:
    def test_rpc_on_and_rdma_off_are_common_flags(self):
        """Once each, between the shared flags and the CUDA selection, so both the CUDA and the CPU
        configure carry them."""
        text = _ps1()
        native = text.index("$CmakeArgs += '-DGGML_NATIVE=ON'")
        cuda = text.index("if ($HasNvidiaDriverEvidence -and $NvccPath) {", native)
        for flag in ("$CmakeArgs += '-DGGML_RPC=ON'", "$CmakeArgs += '-DGGML_RPC_RDMA=OFF'"):
            assert text.count(flag) == 1
            assert native < text.index(flag) < cuda
        # The reuse backfill reconfigures an old build on its own; the build configures it once.
        start = text.index("function Backfill-LlamaRpcServer")
        text = text[:start] + text[text.index("\n}\n", start) :]
        assert text.count("GGML_RPC_RDMA") == 1
        assert text.count("$CmakeArgs += '-DGGML_CUDA=ON'") == 1
        assert text.count("$CmakeArgs += '-DGGML_CUDA=OFF'") == 2

    def test_step_f_builds_the_resolved_target_best_effort(self):
        step_f = _ps1_step_f(_ps1())
        assert "Get-LlamaRpcServerTarget -SourceDir $LlamaCppDir" in step_f
        assert (
            "cmake --build $BuildDir --config Release --target $RpcServerTarget -j $NumCpu"
            in step_f
        )
        assert "$BuildOk = $false" not in step_f
        assert "$FailedStep" not in step_f
        assert "Copy-Item" not in step_f and "New-Item" not in step_f

    def test_step_f_follows_the_visual_server(self):
        text = _ps1()
        assert text.index("--target llama-diffusion-gemma-visual-server") < text.index(
            "# -- Step G: Build the RPC server"
        )

    def test_required_targets_are_exactly_as_before(self):
        text = _ps1()
        assert (
            text.count("cmake --build $BuildDir --config Release --target llama-server -j $NumCpu")
            == 1
        )
        assert (
            text.count(
                "cmake --build $BuildDir --config Release --target llama-quantize -j $NumCpu"
            )
            == 1
        )

    def test_target_resolver_reads_both_tree_layouts(self):
        text = _ps1()
        start = text.index("function Get-LlamaRpcServerTarget")
        body = text[start : text.index("\n}\n", start)]
        assert "tools\\rpc\\CMakeLists.txt" in body and "examples\\rpc\\CMakeLists.txt" in body
        assert "return 'ggml-rpc-server'" in body and "return 'rpc-server'" in body

    def test_summary_looks_in_the_release_dir(self):
        text = _ps1()
        assert 'Join-Path $BuildDir "bin\\Release\\$rpcName.exe"' in text
        assert "@('ggml-rpc-server', 'rpc-server')" in text

    @requires_pwsh
    @pytest.mark.parametrize(
        ("layout", "expected"),
        [
            ("tools/rpc:set(TARGET ggml-rpc-server)", "ggml-rpc-server"),
            ("tools/rpc:set(TARGET rpc-server)", "rpc-server"),
            ("examples/rpc:add_executable(rpc-server rpc-server.cpp)", "rpc-server"),
            ("", ""),
        ],
        ids = ["current", "older-tools", "legacy-examples", "no-rpc-tool"],
    )
    def test_target_resolver_runs(self, tmp_path, layout, expected):
        tree = tmp_path / "tree"
        tree.mkdir()
        if layout:
            sub, content = layout.split(":", 1)
            (tree / sub).mkdir(parents = True)
            (tree / sub / "CMakeLists.txt").write_text(content + "\n")
        text = _ps1()
        start = text.index("function Get-LlamaRpcServerTarget")
        function = text[start : text.index("\n}\n", start) + 3]
        script = (
            function
            + f"\nWrite-Output ('<' + (Get-LlamaRpcServerTarget -SourceDir '{tree}') + '>')\n"
        )
        result = run_pwsh(
            [PWSH, "-NoProfile", "-Command", script],
            capture_output = True,
            text = True,
            timeout = 60,
        )
        assert result.returncode == 0, result.stderr
        assert f"<{expected}>" in result.stdout


def test_both_scripts_resolve_the_same_names():
    sh_helper = _bash_function(_sh(), "_llama_rpc_server_target")
    text = _ps1()
    start = text.index("function Get-LlamaRpcServerTarget")
    ps1_helper = text[start : text.index("\n}\n", start)]
    for name in ("ggml-rpc-server", "rpc-server"):
        assert name in sh_helper and name in ps1_helper
    for path in ("tools/rpc/CMakeLists.txt", "examples/rpc/CMakeLists.txt"):
        assert path in sh_helper and path.replace("/", "\\") in ps1_helper


def test_rpc_server_is_not_a_health_requirement():
    """runtime_payload_health_groups drives the staged validation and the existing install health
    check; a source or prebuilt tree without the RPC server must not start failing (or
    re-installing) because of it."""
    spec = importlib.util.spec_from_file_location(
        "studio_install_llama_prebuilt_rpc_source_build", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kinds = (
        "linux-cpu",
        "linux-cuda",
        "linux-arm64-cuda",
        "linux-rocm",
        "linux-arm64",
        "linux-vulkan",
        "macos-arm64",
        "macos-x64",
        "windows-cpu",
        "windows-cuda",
        "windows-hip",
        "windows-vulkan",
        "windows-rocm",
        "windows-arm64",
    )
    names = set(module.RPC_SERVER_NAMES) | {name + ".exe" for name in module.RPC_SERVER_NAMES}
    for kind in kinds:
        for source_label in (None, "published", "upstream"):
            groups = module.runtime_payload_health_groups(kind, source_label = source_label)
            required = {entry for group in groups for entry in group}
            assert not (required & names), (kind, source_label, required & names)


# ── the upgrade path ──────────────────────────────────────────────────────────── A clean install
# builds the RPC server; an EXISTING install at the canonical location is reused verbatim, which is
# right for llama-server and wrong for RPC.

UPGRADE_FUNCTIONS = (
    "_llama_rpc_server_target",
    "_has_local_rpc_server",
    "_llama_build_relocated",
    "_llama_rpc_needs_rebuild",
    "_backfill_local_rpc_server",
)


def _upgrade_harness(tmp_path: Path, *, tree: Path, cmake_writes: str | None) -> str:
    """Run `_backfill_local_rpc_server` for real, with cmake and the reporters stubbed."""
    text = _sh()
    body = "\n".join(_bash_function(text, name) for name in UPGRADE_FUNCTIONS)
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir(exist_ok = True)
    cmake = fake_bin / "cmake"
    if cmake_writes is None:
        cmake.write_text("#!/bin/sh\nexit 1\n", encoding = "utf-8")
    else:
        cmake.write_text(
            "#!/bin/sh\n"
            f'echo "$@" >> "{tmp_path}/cmake.log"\n'
            f'mkdir -p "{tree}/build/bin"\n'
            f'printf x > "{tree}/build/bin/{cmake_writes}"\n'
            f'chmod +x "{tree}/build/bin/{cmake_writes}"\n'
            "exit 0\n",
            encoding = "utf-8",
        )
    cmake.chmod(0o755)
    script = textwrap.dedent(
        f"""
        set -u
        C_WARN=""
        NCPU=1
        step() {{ echo "STEP $1 $2"; }}
        substep() {{ echo "SUBSTEP $1"; }}
        verbose_substep() {{ echo "VERBOSE $1"; }}
        run_quiet_no_exit() {{ shift; "$@" >/dev/null 2>&1; }}
        PATH="{fake_bin}:$PATH"
        {body}
        echo "REBUILD=$(_llama_rpc_needs_rebuild "{tree}" && echo yes || echo no)"
        _backfill_local_rpc_server "{tree}"
        echo "PRESENT=$(_has_local_rpc_server "{tree}" && echo yes || echo no)"
        """
    )
    return subprocess.run([BASH, "-c", script], capture_output = True, text = True, check = True).stdout


def _old_install(
    tmp_path: Path,
    *,
    configured: bool = True,
    rpc_target: bool = True,
    rpc_on: bool = True,
    configured_in: Path | None = None,
) -> Path:
    """An install from before the RPC server was built: llama-server and nothing else new."""
    tree = tmp_path / "llama.cpp"
    (tree / "build" / "bin").mkdir(parents = True)
    server = tree / "build" / "bin" / "llama-server"
    server.write_text("binary", encoding = "utf-8")
    server.chmod(0o755)
    if configured:
        cached = "GGML_RPC:BOOL=ON\n" if rpc_on else "GGML_CUDA:BOOL=ON\n"
        if configured_in is not None:
            cached += f"CMAKE_CACHEFILE_DIR:INTERNAL={configured_in}\n"
        (tree / "build" / "CMakeCache.txt").write_text(cached, encoding = "utf-8")
    if rpc_target:
        (tree / "tools" / "rpc").mkdir(parents = True)
        (tree / "tools" / "rpc" / "CMakeLists.txt").write_text(
            "add_executable(ggml-rpc-server rpc-server.cpp)\n", encoding = "utf-8"
        )
    return tree


@_POSIX_ONLY
def test_reusing_an_existing_install_backfills_the_rpc_server(tmp_path) -> None:
    """The upgrade case, which a fresh-install test cannot reach."""
    tree = _old_install(tmp_path)
    assert not (tree / "build" / "bin" / "ggml-rpc-server").exists()

    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = "ggml-rpc-server")
    assert "PRESENT=yes" in out, out
    assert "STEP rpc-server built (ggml-rpc-server)" in out, out


@_POSIX_ONLY
def test_a_build_configured_before_rpc_is_reconfigured_with_it_first(tmp_path) -> None:
    """Without GGML_RPC in its cache the generated build system has no RPC target to build."""
    tree = _old_install(tmp_path, rpc_on = False)
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = "ggml-rpc-server")
    assert "PRESENT=yes" in out, out
    calls = (tmp_path / "cmake.log").read_text(encoding = "utf-8").splitlines()
    assert "-DGGML_RPC=ON" in calls[0] and "-DGGML_RPC_RDMA=OFF" in calls[0], calls
    assert "--build" in calls[1], calls

    (tmp_path / "cmake.log").unlink()
    tree2 = _old_install(tmp_path / "second")
    _upgrade_harness(tmp_path, tree = tree2, cmake_writes = "ggml-rpc-server")
    calls = (tmp_path / "cmake.log").read_text(encoding = "utf-8").splitlines()
    assert len(calls) == 1 and "--build" in calls[0], calls


@_POSIX_ONLY
def test_an_install_that_already_has_it_is_left_alone(tmp_path) -> None:
    """No rebuild, no output: reuse must stay reuse when there is nothing to add."""
    tree = _old_install(tmp_path)
    existing = tree / "build" / "bin" / "ggml-rpc-server"
    existing.write_text("binary", encoding = "utf-8")
    existing.chmod(0o755)

    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = None)
    assert "PRESENT=yes" in out, out
    assert "SUBSTEP" not in out, out


@_POSIX_ONLY
def test_a_failed_backfill_says_so_and_keeps_the_reused_build(tmp_path) -> None:
    tree = _old_install(tmp_path)
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = None)
    assert "PRESENT=no" in out, out
    assert "RPC serving will be unavailable" in out, out
    assert (tree / "build" / "bin" / "llama-server").exists(), "the reused build was damaged"


@_POSIX_ONLY
def test_an_unconfigured_tree_points_at_the_way_out(tmp_path) -> None:
    tree = _old_install(tmp_path, configured = False)
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = "ggml-rpc-server")
    assert "UNSLOTH_LLAMA_FORCE_COMPILE=1" in out, out


@_POSIX_ONLY
def test_a_tree_with_no_rpc_target_is_not_an_error(tmp_path) -> None:
    """Older llama.cpp has no RPC tool at all; that is a skip, not a warning."""
    tree = _old_install(tmp_path, rpc_target = False)
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = None)
    assert "VERBOSE no RPC server target" in out, out


@_POSIX_ONLY
def test_a_moved_build_is_not_reconfigured_in_place(tmp_path) -> None:
    """setup.sh stages source builds in llama.cpp.build.$$ and moves them: cmake refuses that cache."""
    tree = _old_install(
        tmp_path, rpc_on = False, configured_in = tmp_path / "llama.cpp.build.4242" / "build"
    )
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = "ggml-rpc-server")
    assert "REBUILD=yes" in out, out
    assert "UNSLOTH_LLAMA_FORCE_COMPILE=1" in out and "PRESENT=no" in out, out
    assert not (tmp_path / "cmake.log").exists(), "cmake was run against a moved cache"


@_POSIX_ONLY
def test_a_build_configured_in_place_still_backfills(tmp_path) -> None:
    tree = tmp_path / "llama.cpp"
    tree = _old_install(tmp_path, rpc_on = False, configured_in = tree / "build")
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = "ggml-rpc-server")
    assert "REBUILD=no" in out and "PRESENT=yes" in out, out


@_POSIX_ONLY
@pytest.mark.parametrize("why", ["rpc_on", "disabled", "has_server", "no_target"])
def test_a_moved_build_is_rebuilt_at_most_once(tmp_path, why) -> None:
    """A rebuild that enabled RPC, a macOS build that turned it off on purpose, a tree that has the
    server or cannot build one: none of them is rebuilt again on every setup run."""
    tree = _old_install(
        tmp_path,
        rpc_on = why == "rpc_on",
        rpc_target = why != "no_target",
        configured_in = tmp_path / "llama.cpp.build.4242" / "build",
    )
    if why == "disabled":
        (tree / "build" / ".unsloth_rpc_disabled").write_text("", encoding = "utf-8")
    if why == "has_server":
        server = tree / "build" / "bin" / "ggml-rpc-server"
        server.write_text("binary", encoding = "utf-8")
        server.chmod(0o755)
    out = _upgrade_harness(tmp_path, tree = tree, cmake_writes = None)
    assert "REBUILD=no" in out, out


def _ps1_functions(*names: str) -> str:
    text = _ps1()
    out = []
    for name in names:
        start = text.index(f"function {name} {{")
        out.append(text[start : text.index("\n}\n", start) + 3])
    return "\n".join(out)


@pytest.mark.skipif(not PWSH_AVAILABLE, reason = "needs pwsh")
@pytest.mark.parametrize(
    "where, rpc_on, expected",
    [
        ("staged", False, "True/True"),
        ("staged", True, "True/False"),
        ("here", False, "False/False"),
    ],
    ids = ["moved-pre-rpc", "moved-rpc-on", "in-place"],
)
def test_windows_finds_a_moved_build_and_rebuilds_it_once(tmp_path, where, rpc_on, expected):
    tree = tmp_path / "llama.cpp"
    build = tree / "build"
    (build / "bin" / "Release").mkdir(parents = True)
    (tree / "tools" / "rpc").mkdir(parents = True)
    (tree / "tools" / "rpc" / "CMakeLists.txt").write_text(
        "add_executable(ggml-rpc-server x.cpp)\n"
    )
    recorded = (tmp_path / "llama.cpp.build.77" / "build") if where == "staged" else build
    cache = f"CMAKE_CACHEFILE_DIR:INTERNAL={recorded.as_posix()}\n"
    cache += "GGML_RPC:BOOL=ON\n" if rpc_on else "GGML_CUDA:BOOL=ON\n"
    (build / "CMakeCache.txt").write_text(cache)
    # setup.ps1's Test-PathQuiet also tells "denied" from "absent"; plain Test-Path is enough here.
    stub = (
        "function Test-PathQuiet { param([string]$Path, [string]$PathType = 'Any')\n"
        "  if ($PathType -eq 'Leaf') { return (Test-Path -LiteralPath $Path -PathType Leaf) }\n"
        "  return (Test-Path -LiteralPath $Path) }\n"
    )
    script = (
        stub
        + _ps1_functions(
            "Get-LlamaRpcServerTarget",
            "Test-LlamaBuildRelocated",
            "Test-LlamaRpcNeedsRebuild",
        )
        + f"\n$a = Test-LlamaBuildRelocated -BuildDir '{build}'"
        + f"\n$b = Test-LlamaRpcNeedsRebuild -SourceDir '{tree}' -BuildDir '{build}'"
        + "\nWrite-Output ('<' + $a + '/' + $b + '>')\n"
    )
    result = run_pwsh(
        [PWSH, "-NoProfile", "-Command", script], capture_output = True, text = True, timeout = 60
    )
    assert result.returncode == 0, result.stderr
    assert f"<{expected}>" in result.stdout, result.stdout


@pytest.mark.skipif(not PWSH_AVAILABLE, reason = "needs pwsh")
@pytest.mark.parametrize("declined", [True, False], ids = ["tools-declined", "tools-present"])
def test_windows_keeps_a_working_build_when_the_rpc_rebuild_cannot_run(tmp_path, declined):
    """A moved pre-RPC build is rebuilt only when a build can run. With the build tools declined the
    old llama-server still works, so it must be reused, not reported as unavailable."""
    tree = tmp_path / "llama.cpp"
    build = tree / "build"
    (build / "bin" / "Release").mkdir(parents = True)
    server = build / "bin" / "Release" / "llama-server.exe"
    server.write_text("binary")
    (tree / "tools" / "rpc").mkdir(parents = True)
    (tree / "tools" / "rpc" / "CMakeLists.txt").write_text(
        "add_executable(ggml-rpc-server x.cpp)\n"
    )
    staged = tmp_path / "llama.cpp.build.77" / "build"
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_CACHEFILE_DIR:INTERNAL={staged.as_posix()}\nGGML_CUDA:BOOL=OFF\n"
    )
    text = _ps1()
    start = text.index("$CanReuseLlamaBuild = (Test-PathQuiet $LlamaServerBin")
    block = text[start : text.index("} elseif (-not $HasGitForBuild) {", start)] + "}\n"
    stubs = (
        "function Test-PathQuiet { param([string]$Path, [string]$PathType = 'Any')\n"
        "  if ($PathType -eq 'Leaf') { return (Test-Path -LiteralPath $Path -PathType Leaf) }\n"
        "  return (Test-Path -LiteralPath $Path) }\n"
        "function Test-LlamaTreeStillHealthy { param($d) return $true }\n"
        'function step { param($a, $b, $c) Write-Output "step: $a $b" }\n'
        'function substep { param($a, $b) Write-Output "substep: $a" }\n'
        "function Write-StudioLine { param($a) }\n"
        "function Get-LlamaBuildJobs { return 1 }\n"
        "function Ensure-BuildToolsForLlamaSourceBuild { }\n"
    )
    script = (
        stubs
        + _ps1_functions(
            "Get-LlamaRpcServerTarget",
            "Test-LlamaBuildRelocated",
            "Test-LlamaRpcNeedsRebuild",
            "Backfill-LlamaRpcServer",
        )
        + f"\n$LlamaCppDir = '{tree}'; $BuildDir = '{build}'; $LlamaServerBin = '{server}'"
        + "\n$NeedRebuild = $false; $RequestedLlamaTag = 'b12966'; $NeedLlamaSourceBuild = $true"
        + "\n$LocalLlamaCppLinked = $false; $HasGitForBuild = $true; $HasCmakeForBuild = $true"
        + "\n$script:LlamaCppDegraded = $false"
        + f"\n$script:LlamaBuildToolsDeclined = ${'true' if declined else 'false'}\n"
        + block
        + "\nWrite-Output ('<' + $CanReuseLlamaBuild + '/' + $script:LlamaCppDegraded + '>')\n"
    )
    result = run_pwsh(
        [PWSH, "-NoProfile", "-Command", script], capture_output = True, text = True, timeout = 60
    )
    if declined:
        assert result.returncode == 0, result.stderr
        assert "<True/False>" in result.stdout, result.stdout
        assert "already built" in result.stdout, result.stdout
        assert "UNSLOTH_LLAMA_FORCE_COMPILE=1" in result.stdout, result.stdout
    else:
        # The build itself is past the extracted block; the decision to rebuild is what matters.
        assert "rebuilding once to add it" in result.stdout, result.stdout
        assert "already built" not in result.stdout, result.stdout


def test_the_windows_reuse_decision_rebuilds_a_moved_pre_rpc_tree() -> None:
    text = _ps1()
    gate = text.index("(Test-LlamaRpcNeedsRebuild -SourceDir $LlamaCppDir -BuildDir $BuildDir)")
    assert text.index("$CanReuseLlamaBuild = Test-LlamaTreeStillHealthy") < gate
    assert gate < text.index("$WillBuildLlamaFromSource = $NeedLlamaSourceBuild")
    assert "$CanReuseLlamaBuild = $false" in text[gate : gate + 400]
    backfill = _ps1_functions("Backfill-LlamaRpcServer")
    assert backfill.index("Test-LlamaBuildRelocated") < backfill.index("cmake -S")


def test_the_reuse_decision_rebuilds_a_moved_pre_rpc_tree() -> None:
    text = _sh()
    gate = text.index('_llama_rpc_needs_rebuild "$LLAMA_CPP_DIR"; then')
    reuse = text.index('"existing source build found; skipping rebuild"')
    assert gate < reuse
    assert "_LLAMA_REUSE_EXISTING=false" in text[gate:reuse]


def test_the_macos_no_rpc_fallback_marks_its_build() -> None:
    body = _bash_function(_sh(), "_llama_build_rpc_server")
    assert body.index("-DGGML_RPC=OFF") < body.index(".unsloth_rpc_disabled")


@_POSIX_ONLY
@pytest.mark.skipif(shutil.which("cmake") is None, reason = "needs cmake")
def test_cmake_really_refuses_a_moved_build_and_the_check_sees_it(tmp_path) -> None:
    """The premise, on a real cmake: configure in a staging dir, move it, build again."""
    staged = tmp_path / "proj.build.4242"
    staged.mkdir()
    (staged / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.14)\nproject(p NONE)\nadd_custom_target(t)\n",
        encoding = "utf-8",
    )
    subprocess.run(
        ["cmake", "-S", str(staged), "-B", str(staged / "build")], check = True, capture_output = True
    )
    final = tmp_path / "proj"
    staged.rename(final)
    rebuilt = subprocess.run(
        ["cmake", "-S", str(final), "-B", str(final / "build")], capture_output = True, text = True
    )
    assert rebuilt.returncode != 0, rebuilt.stdout
    body = _bash_function(_sh(), "_llama_build_relocated")
    probe = subprocess.run(
        [BASH, "-c", f'{body}\n_llama_build_relocated "{final}" && echo moved || echo here'],
        capture_output = True,
        text = True,
        check = True,
    )
    assert probe.stdout.strip() == "moved"


def test_the_reuse_branch_actually_calls_the_backfill() -> None:
    """The function is only worth having if the reuse path reaches it."""
    text = _sh()
    start = text.index("already holds a build; reusing it")
    window = text[start : start + 400]
    assert "_backfill_local_rpc_server" in window, window


def test_the_generic_source_build_reuse_also_backfills() -> None:
    """A failed prebuilt that falls back to a healthy source tree skips the build section too."""
    text = _sh()
    start = text.index('"existing source build found; skipping rebuild"')
    end = text.index("_NEED_LLAMA_SOURCE_BUILD=false", start)
    assert '_backfill_local_rpc_server "$LLAMA_CPP_DIR"' in text[start:end]


def test_the_windows_already_built_branch_backfills() -> None:
    text = _ps1()
    assert "function Backfill-LlamaRpcServer" in text
    start = text.index('step "llama.cpp" "already built"')
    end = text.index("} elseif", start)
    assert "Backfill-LlamaRpcServer" in text[start:end]
    body = text[text.index("function Backfill-LlamaRpcServer") :]
    body = body[: body.index("\n}\n")]
    # Same contract as the bash backfill: keep an existing tool, reconfigure only without RPC.
    assert "Get-LlamaRpcServerTarget" in body
    assert "-DGGML_RPC=ON" in body and "-DGGML_RPC_RDMA=OFF" in body
    assert "GGML_RPC:BOOL=ON" in body
