# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A CUDA install with no cudart anywhere gets NVIDIA's runtime wheels; anything else gets none."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "studio"))

import install_llama_prebuilt as ip  # noqa: E402


def _install(tmp_path, asset, kind):
    # The fields the installer's marker has: it records the backend and the asset, no install kind.
    (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps({"asset": asset, "backend": ip.backend_for_install_kind(kind)})
    )
    return tmp_path


def _host(
    system = "Linux",
    machine = "x86_64",
    driver = (13, 0),
    caps = ("86",),
    nvidia = True,
):
    return ip.HostInfo(
        system = system,
        machine = machine,
        is_windows = system == "Windows",
        is_linux = system == "Linux",
        is_macos = False,
        is_x86_64 = machine == "x86_64",
        is_arm64 = machine == "aarch64",
        nvidia_smi = "nvidia-smi" if nvidia else None,
        driver_cuda_version = driver if nvidia else None,
        compute_caps = list(caps) if nvidia else [],
        visible_cuda_devices = None,
        has_physical_nvidia = nvidia,
        has_usable_nvidia = nvidia,
    )


@pytest.fixture(autouse = True)
def _no_host_runtime(monkeypatch, tmp_path_factory):
    site = tmp_path_factory.mktemp("site")
    monkeypatch.setattr(ip.sysconfig, "get_paths", lambda: {"purelib": str(site)})
    monkeypatch.delenv("CUDA_PATH", raising = False)
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: ([], {}))
    monkeypatch.setattr(ip, "windows_runtime_dirs", lambda: [])
    # The arm64 tests describe an Ubuntu 24.04, whatever runs them.
    monkeypatch.setattr(ip.os, "confstr", lambda name: "glibc 2.39", raising = False)
    return site


@pytest.mark.parametrize(
    "asset, kind, wheels",
    [
        (
            "app-b1-windows-x64-cuda13-newer.zip",
            "windows-cuda",
            ("nvidia-cuda-runtime", "nvidia-cublas"),
        ),
        (
            "app-b1-windows-x64-cuda12-newer.zip",
            "windows-cuda",
            ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12==12.9.2.10"),
        ),
        (
            "app-b1-linux-x64-cuda12-newer.tar.gz",
            "linux-cuda",
            ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"),
        ),
        (
            "llama-b1-bin-win-cuda-12.4-x64.zip",
            "windows-cuda",
            ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12==12.9.2.10"),
        ),
        ("app-b1-windows-x64-cpu.zip", "windows-cpu", ()),
        (
            "app-b1-linux-arm64-cuda13-portable.tar.gz",
            "linux-arm64-cuda",
            ("nvidia-cuda-runtime", "nvidia-cublas"),
        ),
        ("app-b1-linux-arm64-cpu.tar.gz", "linux-arm64", ()),
        ("app-b1-windows-arm64-cuda13-portable.zip", "windows-arm64-cuda", ()),
    ],
)
def test_wheels_for_a_bare_install(tmp_path, asset, kind, wheels):
    assert ip._missing_cuda_runtime_wheels(_install(tmp_path, asset, kind)) == wheels


def test_bundled_cudart_needs_nothing(tmp_path):
    install = _install(tmp_path, "app-b1-windows-x64-cuda13-newer.zip", "windows-cuda")
    (install / "build" / "bin" / "Release").mkdir(parents = True)
    (install / "build" / "bin" / "Release" / "cudart64_13.dll").touch()
    (install / "build" / "bin" / "Release" / "cublas64_13.dll").touch()
    (install / "build" / "bin" / "Release" / "cublasLt64_13.dll").touch()
    assert ip._missing_cuda_runtime_wheels(install) == ()


def test_torch_runtime_needs_nothing(tmp_path, _no_host_runtime):
    (_no_host_runtime / "torch" / "lib").mkdir(parents = True)
    (_no_host_runtime / "torch" / "lib" / "cudart64_12.dll").touch()
    (_no_host_runtime / "torch" / "lib" / "cublas64_12.dll").touch()
    (_no_host_runtime / "torch" / "lib" / "cublasLt64_12.dll").touch()
    install = _install(tmp_path, "app-b1-windows-x64-cuda12-newer.zip", "windows-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ()


def test_other_major_does_not_count(tmp_path, _no_host_runtime):
    (_no_host_runtime / "torch" / "lib").mkdir(parents = True)
    (_no_host_runtime / "torch" / "lib" / "cudart64_12.dll").touch()
    install = _install(tmp_path, "app-b1-windows-x64-cuda13-newer.zip", "windows-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ("nvidia-cuda-runtime", "nvidia-cublas")


def test_the_marker_the_installer_writes_is_recognised(tmp_path):
    # Use the real writer; a hand-written marker can pass while real installs go unnoticed.
    choice = ip.AssetChoice(
        repo = "unslothai/llama.cpp",
        tag = "b1",
        name = "app-b1-windows-x64-cuda13-newer.zip",
        url = "https://example.invalid/app-b1-windows-x64-cuda13-newer.zip",
        source_label = "published",
        is_ready_bundle = True,
        install_kind = "windows-cuda",
        runtime_line = "cuda13",
        expected_sha256 = "a" * 64,
    )
    checksums = ip.ApprovedReleaseChecksums(
        repo = choice.repo,
        release_tag = "b1",
        upstream_tag = "b1",
        artifacts = {
            choice.name: ip.ApprovedArtifactHash(
                choice.name, "a" * 64, choice.repo, choice.install_kind
            )
        },
    )
    ip.write_prebuilt_metadata(
        tmp_path,
        requested_tag = "latest",
        llama_tag = "b1",
        release_tag = "b1",
        choice = choice,
        approved_checksums = checksums,
        prebuilt_fallback_used = False,
    )
    assert ip._missing_cuda_runtime_wheels(tmp_path) == ("nvidia-cuda-runtime", "nvidia-cublas")


def test_linux_runtime_selection_can_see_needs_nothing(tmp_path, monkeypatch):
    # Wherever selection found it (a versioned toolkit dir, Ollama's), not just the env.
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: (["cuda12"], {}))
    install = _install(tmp_path, "app-b1-linux-x64-cuda12-newer.tar.gz", "linux-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ()


@pytest.mark.parametrize(
    "host, detected, wheels",
    [
        (_host(driver = (13, 0)), [], ("nvidia-cuda-runtime", "nvidia-cublas")),
        (_host(driver = (12, 8)), [], ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")),
        # CUDA 13 dropped pre-Turing GPUs.
        (
            _host(driver = (13, 0), caps = ("61",)),
            [],
            ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"),
        ),
        # A runtime the driver cannot run is no runtime.
        (_host(driver = (12, 8)), ["cuda13"], ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")),
        (_host(driver = (13, 0)), ["cuda12"], ()),
        (_host(driver = (13, 0)), ["cuda13", "cuda12"], ()),
        # A CUDA 13 runtime cannot serve a pre-Turing GPU either.
        (
            _host(driver = (13, 0), caps = ("61",)),
            ["cuda13"],
            ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"),
        ),
        (_host(driver = (13, 0), caps = ("61",)), ["cuda13", "cuda12"], ()),
        (_host(nvidia = False), [], ()),
        (_host(system = "Windows"), [], ()),
    ],
)
def test_wheels_a_linux_host_needs_before_selection(monkeypatch, host, detected, wheels):
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: (list(detected), {}))
    monkeypatch.setattr(ip, "iter_resolved_published_releases", lambda *a: pytest.fail("no lookup"))
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == wheels


def _arm64_release(*lines):
    sms = ["90", "100", "103", "120", "121"]
    artifacts = [
        ip.PublishedLlamaArtifact(
            f"app-b1-linux-arm64-{line}-portable.tar.gz",
            "linux-arm64-cuda",
            line,
            "portable",
            sms,
            90,
            121,
            f"{line}-portable",
            60,
        )
        for line in lines
    ]
    artifacts.append(
        ip.PublishedLlamaArtifact(
            "app-b1-linux-x64-cuda12-newer.tar.gz",
            "linux-cuda",
            "cuda12",
            "newer",
            [*sms, "80", "101"],
            80,
            121,
            "cuda12-newer",
            40,
        )
    )
    bundle = ip.PublishedReleaseBundle("unslothai/llama.cpp", "b1", "b1", artifacts = artifacts)
    return ip.ResolvedPublishedRelease(bundle = bundle, checksums = None)


CUDA13 = ("nvidia-cuda-runtime", "nvidia-cublas")
CUDA12 = ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")


@pytest.mark.parametrize(
    "driver, caps, detected, lines, wheels",
    [
        ((13, 5), ("121",), [], ["cuda13"], CUDA13),
        ((13, 0), ("90",), [], ["cuda13"], CUDA13),
        ((13, 0), (), [], ["cuda13"], CUDA13),
        # PyTorch 2.11.0+cu128 on an RTX Spark: its CUDA 12 runtime fits no ARM64 bundle.
        ((13, 5), ("121",), ["cuda12"], ["cuda13"], CUDA13),
        ((13, 5), ("121",), ["cuda12"], ["cuda13", "cuda12"], ()),
        ((13, 5), ("121",), ["cuda13"], ["cuda13"], ()),
        ((12, 8), ("90",), [], ["cuda13"], ()),
        ((12, 8), ("90",), [], ["cuda13", "cuda12"], CUDA12),
        ((13, 0), ("80",), [], ["cuda13"], ()),
        ((13, 0), ("101",), [], ["cuda13"], ()),
        ((13, 5), ("121",), [], [], ()),
    ],
)
def test_arm64_gets_the_runtime_of_a_bundle_published_for_its_gpu(
    monkeypatch, driver, caps, detected, lines, wheels
):
    monkeypatch.setattr(ip, "_is_tegra", lambda: False)
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: (list(detected), {}))
    monkeypatch.setattr(
        ip, "iter_resolved_published_releases", lambda *a: iter([_arm64_release(*lines)])
    )
    host = _host(machine = "aarch64", driver = driver, caps = caps)
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == wheels


@pytest.mark.parametrize(
    "host, tegra",
    [
        (_host(machine = "aarch64", nvidia = False), False),
        (_host(machine = "aarch64", driver = (12, 6), caps = ("87",)), True),
    ],
)
def test_arm64_hosts_without_a_use_for_it_do_not_even_look(monkeypatch, host, tegra):
    monkeypatch.setattr(ip, "_is_tegra", lambda: tegra)
    monkeypatch.setattr(ip, "iter_resolved_published_releases", lambda *a: pytest.fail("no lookup"))
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == ()


@pytest.mark.parametrize(
    "backend, installs", [(None, 1), ("auto", 1), ("cuda", 1), ("vulkan", 0), ("cpu", 0)]
)
def test_only_a_cuda_bound_request_supplies_the_runtime(monkeypatch, backend, installs):
    calls = []
    monkeypatch.setattr(ip, "_install_cuda_runtime_wheels", lambda wheels: calls.append(wheels))
    route = ip.BackendRoute(
        backend = backend,
        host = _host(),
        published_repo = "unslothai/llama.cpp",
        published_release_tag = "",
        persist_llama_backend = None,
        persist_rocm_gfx = None,
    )
    ip.ensure_linux_cuda_runtime_before_selection(route)
    assert len(calls) == installs


def test_a_failing_wheel_step_does_not_stop_the_install(monkeypatch):
    def boom(wheels):
        raise OSError("no network")

    monkeypatch.setattr(ip, "_install_cuda_runtime_wheels", boom)
    route = ip.BackendRoute(
        backend = "auto",
        host = _host(),
        published_repo = "unslothai/llama.cpp",
        published_release_tag = "",
        persist_llama_backend = None,
        persist_rocm_gfx = None,
    )
    ip.ensure_linux_cuda_runtime_before_selection(route)


def test_cudart_without_cublas_still_installs(tmp_path, monkeypatch):
    toolkit = tmp_path / "toolkit"
    (toolkit / "bin").mkdir(parents = True)
    (toolkit / "bin" / "cudart64_13.dll").touch()
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    install = tmp_path / "install"
    install.mkdir()
    _install(install, "app-b1-windows-x64-cuda13-newer.zip", "windows-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ("nvidia-cuda-runtime", "nvidia-cublas")


def test_windows_loader_dirs_count(tmp_path, monkeypatch):
    on_path = tmp_path / "on_path"
    on_path.mkdir()
    (on_path / "cudart64_13.dll").touch()
    (on_path / "cublas64_13.dll").touch()
    (on_path / "cublasLt64_13.dll").touch()
    monkeypatch.setattr(ip, "windows_runtime_dirs", lambda: [str(on_path)])
    install = tmp_path / "install"
    install.mkdir()
    _install(install, "app-b1-windows-x64-cuda13-newer.zip", "windows-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ()


def test_cublas_without_cublaslt_still_installs(tmp_path, monkeypatch):
    on_path = tmp_path / "on_path"
    on_path.mkdir()
    (on_path / "cudart64_13.dll").touch()
    (on_path / "cublas64_13.dll").touch()
    monkeypatch.setattr(ip, "windows_runtime_dirs", lambda: [str(on_path)])
    install = tmp_path / "install"
    install.mkdir()
    _install(install, "app-b1-windows-x64-cuda13-newer.zip", "windows-cuda")
    assert ip._missing_cuda_runtime_wheels(install) == ("nvidia-cuda-runtime", "nvidia-cublas")


def test_uv_off_path_is_still_used(tmp_path, monkeypatch):
    # A Desktop-started backend can lack uv's dir on PATH, and the uv-made venv has no pip.
    name = "uv.exe" if ip.os.name == "nt" else "uv"
    uv = tmp_path / ".local" / "bin" / name
    uv.parent.mkdir(parents = True)
    uv.write_text("")
    uv.chmod(0o755)
    monkeypatch.setattr(ip.shutil, "which", lambda _name: None)
    monkeypatch.setattr(ip.Path, "home", classmethod(lambda cls: tmp_path))
    calls = []
    monkeypatch.setattr(
        ip.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd) or ip.subprocess.CompletedProcess(cmd, 0),
    )
    assert ip._install_cuda_runtime_wheels(("nvidia-cuda-runtime",))
    assert calls[0][:3] == [str(uv), "pip", "install"]


def _tiny_wheel(directory):
    import zipfile

    wheel = directory / "unsloth_uv_probe-1.0-py3-none-any.whl"
    dist = "unsloth_uv_probe-1.0.dist-info"
    files = {
        "unsloth_uv_probe.py": "OK = True\n",
        f"{dist}/METADATA": "Metadata-Version: 2.1\nName: unsloth-uv-probe\nVersion: 1.0\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(wheel, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
        zf.writestr(f"{dist}/RECORD", "".join(f"{n},,\n" for n in [*files, f"{dist}/RECORD"]))
    return wheel


def test_a_pipless_uv_venv_with_uv_off_path_gets_the_wheels(tmp_path):
    import os
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv")
    venv = tmp_path / "venv"
    subprocess.run([uv, "venv", str(venv), "--python", sys.executable], check = True)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents = True)
    # lint-allow: AV009 copies the uv found on PATH, not a system binary; System32 only goes on the child's PATH below
    shutil.copy2(uv, home / ".local" / "bin" / pathlib.Path(uv).name)
    system_dirs = [
        os.environ.get("SystemRoot", ""),
        os.path.join(os.environ.get("SystemRoot", ""), "System32"),
    ]
    env = dict(
        os.environ,
        PATH = os.pathsep.join([str(py.parent), *(d for d in system_dirs if os.name == "nt")]),
        HOME = str(home),
        USERPROFILE = str(home),
        UV_CACHE_DIR = str(tmp_path / "uv-cache"),
        UV_OFFLINE = "1",
    )
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'studio')!r}); "
        "import install_llama_prebuilt as ip; "
        f"sys.exit(0 if ip._install_cuda_runtime_wheels(({str(_tiny_wheel(tmp_path))!r},)) else 1)"
    )
    assert subprocess.run([str(py), "-c", code], env = env, timeout = 300).returncode == 0
    assert subprocess.run([str(py), "-c", "import unsloth_uv_probe"], env = env).returncode == 0


@pytest.mark.parametrize(
    "installed, still_missing, says_cpu",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_a_runtime_still_missing_after_its_install_is_reported(
    monkeypatch, tmp_path, installed, still_missing, says_cpu
):
    answers = iter([("nvidia-cuda-runtime",), ("nvidia-cuda-runtime",) if still_missing else ()])
    monkeypatch.setattr(ip, "_missing_cuda_runtime_wheels", lambda d: next(answers))
    monkeypatch.setattr(ip, "_install_cuda_runtime_wheels", lambda wheels: installed)
    logged = []
    monkeypatch.setattr(ip, "log", logged.append)
    ip.ensure_cuda_runtime_wheels(tmp_path)
    assert any("llama.cpp will run on the CPU" in line for line in logged) is says_cpu


@pytest.fixture
def arm64_cpu_install(tmp_path, monkeypatch):
    import test_install_llama_prebuilt_logic as logic

    L = logic.INSTALL_LLAMA_PREBUILT
    resolve = L.resolve_simple_install_release_plans
    install_dir, *_, harness = logic._backend_switch_harness(tmp_path, monkeypatch)
    monkeypatch.setattr(L, "resolve_simple_install_release_plans", resolve)
    state = type("State", (), {})()
    state.runtime, state.pip, state.pip_works, state.torch_line = [], [], True, None
    state.asked = []
    host = logic.linux_host(
        machine = "aarch64",
        is_x86_64 = False,
        is_arm64 = True,
        nvidia_smi = "nvidia-smi",
        driver_cuda_version = (13, 5),
        compute_caps = ["121"],
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )
    cpu = logic.asset_choice(name = "app-b1-linux-arm64-cpu.tar.gz", install_kind = "linux-arm64")
    release = _arm64_release("cuda13")
    cuda = release.bundle.artifacts[0].asset_name
    checksums = logic.release_checksums(
        (cpu.name, "a" * 64, logic.PREBUILT), (cuda, "d" * 64, logic.PREBUILT), upstream_tag = "b1"
    )
    bundle = L.PublishedReleaseBundle(
        "unslothai/llama.cpp",
        "release-1",
        "b1",
        assets = {cuda: f"https://example.com/{cuda}", cpu.name: cpu.url},
        artifacts = release.bundle.artifacts,
    )

    def pip(wheels):
        state.pip.append(wheels)
        if state.pip_works:
            state.runtime.append("cuda13")
        return state.pip_works

    monkeypatch.setattr(L, "detect_host", lambda: host)
    monkeypatch.setattr(L, "_is_tegra", lambda: False)
    monkeypatch.setattr(L, "detected_linux_runtime_lines", lambda: (list(state.runtime), {}))
    monkeypatch.setattr(L, "_install_cuda_runtime_wheels", pip)
    monkeypatch.setattr(
        L,
        "detect_torch_cuda_runtime_preference",
        lambda host: L.CudaRuntimePreference(state.torch_line, []),
    )

    def releases(tag, *args, **kwargs):
        state.asked.append(tag)
        return iter([L.ResolvedPublishedRelease(bundle = bundle, checksums = checksums)])

    monkeypatch.setattr(L, "iter_resolved_published_releases", releases)
    logic.write_metadata(install_dir, cpu, checksums, llama_tag = "b1")
    state.asset = lambda: L.load_prebuilt_metadata(install_dir)["asset"]
    state.update = lambda tag = "latest", release_tag = "": L.install_prebuilt(
        install_dir, tag, "unslothai/llama.cpp", release_tag
    )
    state.names = cpu.name, cuda
    state.downloads = harness["downloads"]

    def offer_cpu(name):
        bundle.artifacts = [
            *release.bundle.artifacts,
            L.PublishedLlamaArtifact(name, "linux-arm64", None, None, [], None, None, None, 10),
        ]
        bundle.assets[name] = f"https://example.com/{name}"
        checksums.artifacts[name] = logic._artifact_hash(name, "e" * 64, logic.PREBUILT)

    state.offer_cpu = offer_cpu
    return state


def test_an_arm64_runtime_for_the_newest_line_needs_no_lookup(monkeypatch):
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: (["cuda13"], {}))
    monkeypatch.setattr(ip, "iter_resolved_published_releases", lambda *a: pytest.fail("no lookup"))
    host = _host(machine = "aarch64", driver = (13, 5), caps = ("121",))
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == ()


@pytest.mark.parametrize("torch_line", [None, "cuda12"])
def test_the_next_update_moves_an_arm64_cpu_install_to_cuda_and_then_rests(
    arm64_cpu_install, torch_line
):
    arm64_cpu_install.torch_line = torch_line
    arm64_cpu_install.runtime.extend([torch_line] if torch_line else [])
    cpu, cuda = arm64_cpu_install.names
    assert arm64_cpu_install.asset() == cpu
    arm64_cpu_install.update()
    assert arm64_cpu_install.asset() == cuda
    arm64_cpu_install.update()
    assert arm64_cpu_install.asset() == cuda
    assert arm64_cpu_install.pip == [CUDA13]


@pytest.mark.skipif(
    sys.platform == "win32", reason = "simulates a Linux install, which needs POSIX file modes"
)
def test_an_arm64_wheel_that_does_not_install_leaves_the_cpu_install(arm64_cpu_install):
    arm64_cpu_install.pip_works = False
    arm64_cpu_install.update()
    assert arm64_cpu_install.asset() == arm64_cpu_install.names[0]


def test_a_pinned_llama_cpp_version_is_the_one_asked_for_a_bundle(arm64_cpu_install):
    arm64_cpu_install.update("b1")
    assert arm64_cpu_install.asset() == arm64_cpu_install.names[1]
    assert set(arm64_cpu_install.asked) == {"b1"}


def test_an_arm64_system_too_old_for_the_cuda_bundle_downloads_no_runtime(monkeypatch):
    monkeypatch.setattr(ip, "_is_tegra", lambda: False)
    monkeypatch.setattr(
        ip, "iter_resolved_published_releases", lambda *a: iter([_arm64_release("cuda13")])
    )
    host = _host(machine = "aarch64", caps = ("121",))
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == CUDA13
    monkeypatch.setattr(ip.os, "confstr", lambda name: "glibc 2.35", raising = False)
    assert ip._linux_cuda_runtime_wheels_to_supply(host) == ()


@pytest.mark.parametrize(
    "driver, caps, tegra, detected, glibc, failure, says",
    [
        ((13, 0), "121", False, [], "2.35", "", "use Ubuntu 24.04 or newer"),
        # A newer Ubuntu or driver would not help these cards, so the sentence must not ask for one.
        ((13, 0), "80", False, [], "2.35", "", "no CUDA build for this graphics card"),
        ((12, 6), "87", True, [], "2.35", "", "no CUDA build for this graphics card"),
        ((13, 0), "75", False, [], "2.39", "", "no CUDA build for this graphics card"),
        ((12, 8), "90", False, [], "2.39", "", "supports CUDA 12.8: update the driver"),
        ((13, 0), "121", False, [], "2.39", "", "libraries are not on this computer"),
        ((13, 0), "121", False, ["cuda13"], "2.39", "x: missing=libgomp.so.1 y", "libgomp.so.1"),
        ((13, 0), "121", False, ["cuda13"], "2.39", "libcuda.so.1: cannot open", "libcuda.so.1"),
        (
            (13, 0),
            "121",
            False,
            ["cuda13"],
            "2.39",
            "x could not\nbe downloaded",
            "not be downloaded",
        ),
    ],
)
def test_the_reason_there_is_no_cuda_prebuilt(
    monkeypatch, driver, caps, tegra, detected, glibc, failure, says
):
    monkeypatch.setattr(ip, "_is_tegra", lambda: tegra)
    monkeypatch.setattr(ip.os, "confstr", lambda name: f"glibc {glibc}", raising = False)
    monkeypatch.setattr(ip, "detected_linux_runtime_lines", lambda: (detected, {}))
    monkeypatch.setattr(
        ip, "iter_resolved_published_releases", lambda *a: iter([_arm64_release("cuda13")])
    )
    host = _host(machine = "aarch64", driver = driver, caps = (caps,))
    assert says in ip._no_cuda_prebuilt_reason(host, "latest", "", "", failure)
    assert ip._no_cuda_prebuilt_reason(_host(), "latest", "", "", failure) is None


@pytest.mark.parametrize(
    "driver, caps, tegra, glibc, hint",
    [
        ((13, 5), "121", False, "2.39", None),
        ((13, 5), "121", False, "2.35", "use Ubuntu 24.04 or newer"),
        ((12, 6), "87", True, "2.39", "no CUDA build for this graphics card"),
        ((11, 4), "90", False, "2.39", "supports CUDA 11.4: update the driver"),
    ],
)
def test_settings_offers_cuda_on_arm64_only_where_it_starts_and_says_why_not(
    arm64_cpu_install, monkeypatch, driver, caps, tegra, glibc, hint
):
    import test_install_llama_prebuilt_logic as logic

    L = logic.INSTALL_LLAMA_PREBUILT
    host = L.dataclasses_replace(L.detect_host(), driver_cuda_version = driver, compute_caps = [caps])
    monkeypatch.setattr(L, "detect_host", lambda **kwargs: host)
    monkeypatch.setattr(L, "_is_tegra", lambda: tegra)
    monkeypatch.setattr(L.os, "confstr", lambda name: f"glibc {glibc}", raising = False)
    arm64_cpu_install.runtime.append("cuda13")
    args = L.argparse.Namespace(
        published_repo = "unslothai/llama.cpp",
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )
    entries = L.resolve_backends_payload("latest", args = args)["backends"]
    cuda = next(entry for entry in entries if entry["backend"] == "cuda")
    assert cuda["available"] is (hint is None)
    assert (hint or "") in (cuda.get("hint") or "")


@pytest.mark.skipif(
    sys.platform == "win32", reason = "simulates a Linux install, which needs POSIX file modes"
)
@pytest.mark.parametrize("pin", [(), ("b1", ""), ("latest", "release-1")])
def test_an_arm64_cpu_install_that_cannot_use_cuda_still_gets_the_newer_cpu_build(
    arm64_cpu_install, capsys, pin
):
    arm64_cpu_install.pip_works = False
    newer = "app-b1-linux-arm64-cpu-newer.tar.gz"
    arm64_cpu_install.offer_cpu(newer)
    # Returning is exit 0; a SystemExit fails the test.
    arm64_cpu_install.update(*pin)
    assert arm64_cpu_install.asset() == newer
    arm64_cpu_install.update(*pin)
    assert arm64_cpu_install.downloads == [newer]
    out = "".join(capsys.readouterr())
    assert (
        out.count("no CUDA prebuilt for the NVIDIA card: NVIDIA's CUDA libraries are not on") == 2
    )
    assert out.count("already matches selected release") == 1
