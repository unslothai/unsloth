# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Drives run.sh, build.sh and the entrypoint with stub docker, rocm-smi and python: no AMD GPU."""

import os
import re
import shutil
import stat
import subprocess

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_DOCKER = os.path.join(_REPO, "docker")
_RUN_SH = os.path.join(_DOCKER, "run.sh")
_BUILD_SH = os.path.join(_DOCKER, "build.sh")
_ENTRYPOINT = os.path.join(_DOCKER, "entrypoint-rocm.sh")
_DOCKERFILE = os.path.join(_DOCKER, "Dockerfile.rocm")
_SMOKE = os.path.join(_DOCKER, "smoke_test_rocm.py")
_WORKFLOW = os.path.join(_REPO, ".github", "workflows", "docker-publish-rocm.yml")
_STUDIO_LAUNCH = os.path.join(_DOCKER, "studio_launch_rocm.sh")
_STUDIO_DOCKERFILE = os.path.join(_DOCKER, "Dockerfile.studio-rocm")
_HUB_PAGE = os.path.join(_DOCKER, "DOCKERHUB-ROCM.md")
_README = os.path.join(_REPO, "README.md")

_posix_shell = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None,
    reason = "POSIX shell required",
)


def _stub(path, body):
    with open(path, "w", encoding = "utf-8") as f:
        f.write("#!/usr/bin/env bash\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def _run_sh(
    tmp_path,
    args,
    *,
    kfd = True,
    dri = True,
    dxg = False,
    librocdxg = False,
    wsl_lib = True,
    nvidia = False,
    groups = "both",
    extra_env = None,
):
    tmp_path = tmp_path / f"run{len(os.listdir(tmp_path))}"
    tmp_path.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    argv_log = tmp_path / "argv"
    _stub(
        str(bindir / "docker"),
        'if [ "$1" = "info" ]; then echo " Runtimes: io.containerd.runc.v2 runc"; exit 0; fi\n'
        'printf "%s\\n" "$@" > ' + str(argv_log) + "\nexit 0\n",
    )
    if nvidia:
        _stub(str(bindir / "nvidia-smi"), 'echo "GPU 0: NVIDIA H100 (UUID: GPU-abc)"\n')
    else:
        _stub(str(bindir / "nvidia-smi"), "exit 1\n")
    known = {"both": ("44", "992"), "none": (None, None)}
    vid, ren = known[groups]
    _stub(
        str(bindir / "getent"),
        'case "$2" in\n'
        + (f'  video)  echo "video:x:{vid}:"; exit 0 ;;\n' if vid else "  video)  exit 2 ;;\n")
        + (f'  render) echo "render:x:{ren}:"; exit 0 ;;\n' if ren else "  render) exit 2 ;;\n")
        + "esac\nexit 2\n",
    )
    dev_root = tmp_path / "root"
    (dev_root / "dev").mkdir(parents = True)
    if nvidia:
        (dev_root / "dev" / "nvidiactl").write_text("")
    if kfd:
        (dev_root / "dev" / "kfd").write_text("")
        if dri:
            (dev_root / "dev" / "dri").mkdir()
    if dxg:
        (dev_root / "dev" / "dxg").write_text("")
    if librocdxg:
        lib = dev_root / "opt" / "rocm" / "lib"
        lib.mkdir(parents = True)
        (lib / "librocdxg.so.1.2.1").write_text("")
    if wsl_lib:
        (dev_root / "usr" / "lib" / "wsl" / "lib").mkdir(parents = True)
    env = dict(os.environ)
    env["PATH"] = str(bindir) + ":/usr/bin:/bin"
    env["UNSLOTH_DEV_ROOT"] = str(dev_root)
    env["HOME"] = str(tmp_path / "home")
    env["UNSLOTH_WORKDIR"] = str(tmp_path)
    for leak in (
        "HF_TOKEN",
        "WANDB_API_KEY",
        "UNSLOTH_GPUS",
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_STUDIO_VOLUME",
        "UNSLOTH_WORKSPACE_VOLUME",
        "UNSLOTH_IMAGE",
        "UNSLOTH_ROCM",
        "HSA_OVERRIDE_GFX_VERSION",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        env.pop(leak, None)
    env.update(extra_env or {})
    proc = subprocess.run(
        [shutil.which("bash") or "/bin/bash", _RUN_SH, *args],
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert proc.returncode == 0, f"run.sh failed: {proc.stderr}"
    argv = argv_log.read_text().splitlines()
    return argv, proc.stderr


def _image_and_cmd(argv):
    """The positional tail of `docker run`: image, then the container command."""
    flags_with_value = {
        "--device",
        "--group-add",
        "--ulimit",
        "-v",
        "-e",
        "-p",
        "--gpus",
        "--stop-timeout",
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("run", "--rm", "-it", "--ipc=host"):
            i += 1
        elif a in flags_with_value:
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            return argv[i], argv[i + 1 :]
    raise AssertionError(f"no image in {argv}")


@_posix_shell
class TestRunShRocm:
    def test_rocm_passes_the_device_nodes_and_numeric_gids_not_gpus(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["--rocm", "true"])
        assert "--gpus" not in argv
        assert "/dev/kfd" in argv and "/dev/dri" in argv
        gids = [argv[i + 1] for i, a in enumerate(argv) if a == "--group-add"]
        assert gids == ["44", "992"], argv
        image, cmd = _image_and_cmd(argv)
        assert image == "unsloth/unsloth-rocm:latest"
        assert cmd == ["true"]

    def test_a_missing_dri_node_is_left_out_so_docker_still_starts(self, tmp_path):
        """docker rejects a --device path that does not exist on the host."""
        argv, err = _run_sh(tmp_path, ["--rocm", "true"], dri = False)
        assert "/dev/kfd" in argv and "/dev/dri" not in argv, argv
        assert "/dev/dri is not" in err, err

    def test_the_wrapper_option_is_only_taken_from_the_front(self, tmp_path):
        """A container command's own --rocm belongs to that command."""
        argv, _ = _run_sh(tmp_path, ["--rocm", "python", "train.py", "--rocm"])
        _, cmd = _image_and_cmd(argv)
        assert cmd == ["python", "train.py", "--rocm"], argv

    def test_a_later_rocm_is_not_the_wrapper_option(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["python", "train.py", "--rocm"], nvidia = True)
        assert "--gpus" in argv, argv
        image, cmd = _image_and_cmd(argv)
        assert image == "unsloth/unsloth:latest"
        assert cmd == ["python", "train.py", "--rocm"]

    def test_the_env_form_selects_rocm_too(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["true"], extra_env = {"UNSLOTH_ROCM": "1"})
        image, _ = _image_and_cmd(argv)
        assert image == "unsloth/unsloth-rocm:latest"
        assert "/dev/kfd" in argv

    def test_no_kfd_and_no_dxg_warns_and_starts_without_devices(self, tmp_path):
        """A host with neither node has no GPU to pass: the container must still start
        rather than docker failing on a missing device."""
        argv, stderr = _run_sh(tmp_path, ["--rocm", "true"], kfd = False)
        assert "--device" not in argv and "--gpus" not in argv, argv
        assert "/dev/kfd is not present" in stderr, stderr
        assert "/dev/dxg" in stderr, stderr

    def test_wsl_passes_dxg_instead_of_kfd(self, tmp_path):
        """WSL2 has no /dev/kfd: the card is reached over the DXG bridge, so the flags
        are the device plus the runtime's opt-in, and librocdxg off the host (its cmake
        build needs Windows SDK headers, so no Linux image build can carry it)."""
        argv, stderr = _run_sh(
            tmp_path,
            ["--rocm", "true"],
            kfd = False,
            dxg = True,
            librocdxg = True,
        )
        assert "/dev/dxg" in argv, argv
        assert "/dev/kfd" not in argv, argv
        assert "HSA_ENABLE_DXG_DETECTION=1" in argv, argv
        assert any("librocdxg.so" in a for a in argv), argv
        # librocdxg dlopens libdxcore from here; without the mount hsa_init fails.
        assert "/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro" in argv, argv
        assert "LD_LIBRARY_PATH=/usr/lib/wsl/lib" in argv, argv
        assert "--gpus" not in argv, argv
        assert "DXG" in stderr or "dxg" in stderr, stderr

    def test_a_missing_wsl_lib_dir_is_named_not_silently_dropped(self, tmp_path):
        argv, stderr = _run_sh(
            tmp_path,
            ["--rocm", "true"],
            kfd = False,
            dxg = True,
            librocdxg = True,
            wsl_lib = False,
        )
        assert "LD_LIBRARY_PATH=/usr/lib/wsl/lib" not in argv, argv
        assert "/usr/lib/wsl/lib is missing" in stderr, stderr

    def test_dxg_without_librocdxg_warns_and_points_at_the_helper(self, tmp_path):
        """/dev/dxg alone is not enough: without the bridge library the runtime cannot
        reach the card, and the fix is the WSL ROCm helper, not a docker flag."""
        argv, stderr = _run_sh(tmp_path, ["--rocm", "true"], kfd = False, dxg = True)
        assert "librocdxg" in stderr, stderr
        assert "install_rocm_wsl_strixhalo.sh" in stderr, stderr

    def test_a_mixed_host_is_not_offered_the_nvidia_toolkit(self, tmp_path):
        """An NVIDIA + AMD box under --rocm runs the ROCm image through the AMD nodes;
        the toolkit prompt is for the --gpus path only."""
        argv, stderr = _run_sh(
            tmp_path, ["--rocm", "true"], nvidia = True, extra_env = {"UNSLOTH_INSTALL_TOOLKIT": "0"}
        )
        assert "--gpus" not in argv
        assert "/dev/kfd" in argv
        assert "Container Toolkit" not in stderr and "no NVIDIA GPU" not in stderr, stderr

    def test_missing_groups_degrade_to_the_devices_alone(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["--rocm", "true"], groups = "none")
        assert "/dev/kfd" in argv and "--group-add" not in argv, argv

    def test_the_gfx_overrides_are_forwarded_only_when_set(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["--rocm", "true"])
        assert "HSA_OVERRIDE_GFX_VERSION" not in argv and "UNSLOTH_ROCM_GFX_ARCH" not in argv
        argv, _ = _run_sh(
            tmp_path,
            ["--rocm", "true"],
            extra_env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "UNSLOTH_ROCM_GFX_ARCH": "gfx1151"},
        )
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        # Dash-only form: docker reads the value from the environment, not argv.
        assert "HSA_OVERRIDE_GFX_VERSION" in env_flags and "UNSLOTH_ROCM_GFX_ARCH" in env_flags

    def test_the_studio_volume_and_caches_are_mounted_like_the_cuda_path(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["--rocm", "true"])
        mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
        assert "unsloth-studio:/opt/unsloth-studio" in mounts, mounts
        assert any(m.endswith(":/workspace/.cache/huggingface") for m in mounts), mounts

    def test_the_workspace_volume_is_not_shared_with_the_cuda_image(self, tmp_path):
        rocm, _ = _run_sh(tmp_path, ["--rocm", "true"])
        cuda, _ = _run_sh(tmp_path, ["true"], nvidia = True)
        ws = lambda argv: [
            argv[i + 1]
            for i, a in enumerate(argv)
            if a == "-v" and argv[i + 1].endswith(":/workspace")
        ]
        assert ws(rocm) == ["unsloth-workspace-rocm:/workspace"], rocm
        assert ws(cuda) == ["unsloth-workspace:/workspace"], cuda

    def test_the_smoke_test_commands_skip_the_workspace_volume(self):
        # a kept volume serves the first image's smoke test, not the one just built
        for name in ("run.sh", "build.sh", "smoke_test_rocm.py"):
            with open(os.path.join(_DOCKER, name), encoding = "utf-8") as f:
                lines = [l for l in f if "run.sh --rocm python /workspace/smoke_test_rocm.py" in l]
            assert lines, name
            for line in lines:
                assert "UNSLOTH_WORKSPACE_VOLUME= " in line, (name, line)

    def test_a_custom_image_is_kept(self, tmp_path):
        argv, _ = _run_sh(tmp_path, ["--rocm", "true"], extra_env = {"UNSLOTH_IMAGE": "me/rocm:dev"})
        image, _ = _image_and_cmd(argv)
        assert image == "me/rocm:dev"

    def test_no_mapfile(self):
        """run.sh runs on the host, and macOS ships bash 3.2, which has no mapfile."""
        code = "\n".join(
            ln
            for ln in open(_RUN_SH, encoding = "utf-8").read().splitlines()
            if not ln.lstrip().startswith("#")
        )
        assert "mapfile" not in code and "readarray" not in code

    def test_the_plain_nvidia_path_is_unchanged(self, tmp_path):
        argv, stderr = _run_sh(tmp_path, ["true"], nvidia = True)
        assert argv[argv.index("--gpus") + 1] == "all"
        assert "/dev/kfd" not in argv and "--group-add" not in argv
        assert "rocm" not in stderr.lower(), stderr


_SHA_U = "a" * 40
_SHA_Z = "b" * 40


def _build_sh(
    tmp_path,
    args,
    extra_env = None,
    expect_rc = 0,
):
    tmp_path = tmp_path / f"build{len(os.listdir(tmp_path))}"
    tmp_path.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    args_file = tmp_path / "docker-args.txt"
    _stub(str(bindir / "docker"), f'printf "%s\\n" "$@" > {args_file}\n')
    _stub(
        str(bindir / "git"),
        'if [ "$1" = "ls-remote" ]; then\n'
        '  case "$2" in\n'
        f'    *unsloth-zoo*) echo -e "{_SHA_Z}\\tHEAD" ;;\n'
        '    *notebooks*) echo "ls-remote notebooks should not run for --rocm" >&2; exit 3 ;;\n'
        f'    *) echo -e "{_SHA_U}\\tHEAD" ;;\n'
        "  esac\n  exit 0\nfi\nexit 0\n",
    )
    _stub(str(bindir / "curl"), 'echo "curl should not run for --rocm" >&2; exit 1\n')
    env = dict(os.environ)
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    for leak in ("ROCM_GFX", "ROCM_VERSION", "TORCH_INDEX_URL", "TAG", "IMAGE_NAME"):
        env.pop(leak, None)
    env.update(extra_env or {})
    proc = subprocess.run(
        ["bash", _BUILD_SH, *args], env = env, capture_output = True, text = True, cwd = str(tmp_path)
    )
    assert proc.returncode == expect_rc, proc.stdout + proc.stderr
    argv = args_file.read_text(encoding = "utf-8").splitlines() if args_file.exists() else []
    return proc, argv


def _build_arg(argv, name):
    for i, item in enumerate(argv):
        if item == "--build-arg" and argv[i + 1].startswith(f"{name}="):
            return argv[i + 1].split("=", 1)[1]
    raise AssertionError(f"--build-arg {name} was never passed: {argv}")


@_posix_shell
class TestBuildShRocm:
    def test_defaults_are_rocm72_frozen_refs_and_no_cuda_lookups(self, tmp_path):
        proc, argv = _build_sh(tmp_path, ["--rocm"])
        assert "Dockerfile.rocm" in argv
        assert _build_arg(argv, "ROCM_VERSION") == "7.2.4"
        assert _build_arg(argv, "TORCH_INDEX_URL") == "https://download.pytorch.org/whl/rocm7.2"
        assert _build_arg(argv, "ROCM_GFX") == ""
        assert _build_arg(argv, "PYTHON_VERSION") == "3.12"
        assert _build_arg(argv, "UNSLOTH_REF") == _SHA_U
        assert _build_arg(argv, "UNSLOTH_ZOO_REF") == _SHA_Z
        assert argv[argv.index("-t") + 1] == "unsloth-rocm:latest"
        assert "should not run" not in proc.stderr
        assert "run.sh --rocm" in proc.stdout

    def test_gfx_selects_the_per_arch_wheels(self, tmp_path):
        _, argv = _build_sh(tmp_path, ["--rocm", "--gfx", "gfx1151"])
        assert _build_arg(argv, "ROCM_GFX") == "gfx1151"
        _, argv = _build_sh(tmp_path, ["--rocm", "--gfx=gfx1201"])
        assert _build_arg(argv, "ROCM_GFX") == "gfx1201"
        _, argv = _build_sh(tmp_path, ["--rocm"], extra_env = {"ROCM_GFX": "gfx1150"})
        assert _build_arg(argv, "ROCM_GFX") == "gfx1150"

    def test_the_index_follows_the_rocm_version_unless_named(self, tmp_path):
        """ROCM_VERSION=6.3.4 alone must not pair a 6.3 base with the 7.2 wheels: the
        build would pass (torch.version.hip is set either way) and not run."""
        _, argv = _build_sh(tmp_path, ["--rocm"], extra_env = {"ROCM_VERSION": "6.3.4"})
        assert _build_arg(argv, "ROCM_VERSION") == "6.3.4"
        assert _build_arg(argv, "TORCH_INDEX_URL") == "https://download.pytorch.org/whl/rocm6.3"
        _, argv = _build_sh(
            tmp_path,
            ["--rocm"],
            extra_env = {"ROCM_VERSION": "6.3.4", "TORCH_INDEX_URL": "https://example/whl/custom"},
        )
        assert _build_arg(argv, "TORCH_INDEX_URL") == "https://example/whl/custom"
        body = open(_WORKFLOW, encoding = "utf-8").read()
        assert "https://download.pytorch.org/whl/rocm${ROCM%.*}" in body
        local = open(os.path.join(_DOCKER, "test_locally-rocm.sh"), encoding = "utf-8").read()
        assert "rocm${ROCM_VERSION%.*}" in local

    def test_the_local_end_to_end_script_builds_through_build_sh(self):
        """A bare docker build there passed mutable main refs, so a rerun after main
        moved could reuse the install layer and validate stale code."""
        local = open(os.path.join(_DOCKER, "test_locally-rocm.sh"), encoding = "utf-8").read()
        code = "\n".join(ln for ln in local.splitlines() if not ln.lstrip().startswith("#"))
        assert (
            "docker buildx build" not in code and "docker build" not in code
        ), "builds outside build.sh"
        assert 'bash "$BUILD_SH" --rocm' in code

    def test_gfx_without_rocm_is_refused(self, tmp_path):
        proc, argv = _build_sh(tmp_path, ["--gfx", "gfx1151"], expect_rc = 2)
        assert argv == [], "docker build ran anyway"
        assert "--rocm" in proc.stderr

    def test_an_unknown_option_is_refused(self, tmp_path):
        proc, argv = _build_sh(tmp_path, ["--rocm", "--bogus"], expect_rc = 2)
        assert argv == []
        assert "unknown option" in proc.stderr

    def test_the_dockerfile_defaults_match(self):
        body = open(_DOCKERFILE, encoding = "utf-8").read()
        assert "ARG ROCM_VERSION=7.2.4" in body
        assert "ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm7.2" in body
        assert "FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION}" in body
        assert "bitsandbytes>=0.49" not in body
        assert "bitsandbytes>=0.50.0" in body

    def test_the_workflow_defaults_match_and_its_main_group_is_per_commit(self):
        body = open(_WORKFLOW, encoding = "utf-8").read()
        assert "DEFAULT_ROCM_VERSION: '7.2.4'" in body
        assert "DEFAULT_TORCH_INDEX_URL: 'https://download.pytorch.org/whl/rocm7.2'" in body
        # Strip comments and runs-on first: pinned action comments contain `v6.2.0`.
        meaningful = "\n".join(line.split("#", 1)[0] for line in body.splitlines()).replace(
            "ubuntu-22.04", ""
        )
        assert "6.2" not in meaningful
        assert "github.ref == 'refs/heads/main' && github.run_id" in body
        assert "-r{0}', github.run_id" in body, "override sha tags need the run id suffix"
        assert "git ls-remote https://github.com/unslothai/unsloth-zoo" in body
        assert "needs.prepare.outputs.stable == 'true'" in body
        assert "org.opencontainers.image.licenses=Apache-2.0 AND AGPL-3.0-only" in body

    @pytest.mark.parametrize(
        "ref, stable, newest, expected",
        [
            ("refs/heads/main", "true", "false", {"nightly", "nightly-studio"}),
            ("refs/tags/v0.1.916-beta", "true", "true", {"latest", "studio"}),
            ("refs/tags/v0.1.900-beta", "true", "false", set()),
            ("refs/heads/main", "false", "false", set()),
            ("refs/tags/v0.1.916-beta", "false", "true", set()),
            ("refs/heads/other", "true", "false", set()),
        ],
    )
    def test_release_and_nightly_aliases_move_on_their_own_events(
        self, ref, stable, newest, expected
    ):
        # unslothai/unsloth#17470: the weekly main build moved :latest and :studio too.
        import yaml

        jobs = yaml.safe_load(open(_WORKFLOW, encoding = "utf-8"))["jobs"]
        context = {
            "github.event.repository.default_branch": "'main'",
            "github.ref": repr(ref),
            "needs.prepare.outputs.stable": repr(stable),
            "steps.newest_release.outputs.newest": repr(newest),
        }
        moved = set()
        for job in ("tag", "tag-studio"):
            meta = next(s for s in jobs[job]["steps"] if s.get("id") == "meta")
            assert meta["with"].get("flavor") == "latest=false", job
            for line in meta["with"]["tags"].splitlines():
                m = re.fullmatch(r"\s*type=raw,value=([\w-]+),enable=\$\{\{(.*)\}\}\s*", line)
                if not m or m.group(1) not in {"latest", "studio", "nightly", "nightly-studio"}:
                    continue
                expr = re.sub(
                    r"format\('refs/heads/\{0\}', ([\w.]+)\)", r"'refs/heads/' + \1", m.group(2)
                )
                expr = re.sub(r"startsWith\(([\w.]+), ('[^']*')\)", r"\1.startswith(\2)", expr)
                for name, value in context.items():
                    expr = expr.replace(name, value)
                if eval(expr.replace("&&", " and ").replace("||", " or ")):
                    moved.add(m.group(1))
        assert moved == expected


class TestTheUserFacingDocsCoverWsl:
    """docker/DOCKERHUB-ROCM.md is synced to the Docker Hub page and README.md is the
    first thing a Windows user reads. Both said the image needs native Linux, and the
    Hub quick start passed --device /dev/kfd unconditionally, which the daemon rejects
    on WSL before the entrypoint runs."""

    def test_the_hub_page_gives_the_same_wsl_flags_as_run_sh(self):
        text = open(_HUB_PAGE, encoding = "utf-8").read()
        for needle in (
            "--device /dev/dxg",
            "HSA_ENABLE_DXG_DETECTION=1",
            "librocdxg.so.1:/usr/lib/x86_64-linux-gnu/librocdxg.so:ro",
            "-v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro",
            "LD_LIBRARY_PATH=/usr/lib/wsl/lib",
            "ROCM_GFX=<your gfx> bash docker/build.sh --rocm",
            # run.sh defaults to the published image, which is refused on DXG.
            "UNSLOTH_IMAGE=unsloth-rocm:latest bash run.sh --rocm",
            # Dockerfile.rocm maps no RDNA3 arch to a per-arch index.
            "RDNA3 cards (`gfx1100` to `gfx1103`) have no bridge path yet",
        ):
            assert needle in text, needle

    def test_the_readme_no_longer_says_native_linux_only(self):
        # README must not restore the claim that sent Windows users away, nor drop the Hub link.
        text = open(_README, encoding = "utf-8").read()
        assert "needs native Linux" not in text
        assert "native Linux only" not in text
        assert "https://hub.docker.com/r/unsloth/unsloth-rocm" in text


def _entrypoint(
    tmp_path,
    *,
    kfd = True,
    readable = True,
    dxg = False,
    smi_sees_gpu = True,
    python_body = None,
    env_extra = None,
    build_info_gfx = "",
    build_info_text = None,
    command = "echo ran",
):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    dev_root = tmp_path / "root"
    (dev_root / "dev").mkdir(parents = True)
    if kfd:
        (dev_root / "dev" / "kfd").write_text("")
        if not readable:
            os.chmod(dev_root / "dev" / "kfd", 0)
    if dxg:
        (dev_root / "dev" / "dxg").write_text("")
    _stub(
        str(bindir / "rocm-smi"),
        'echo "GPU[0] : GPU ID: 0x1586"\n' if smi_sees_gpu else "echo 'No AMD GPUs specified'\n",
    )
    _stub(str(bindir / "python"), python_body or "cat > /dev/null\nexit 0\n")
    build_info = tmp_path / "build-info"
    build_info.write_text(
        build_info_text or f"TORCH_INDEX_URL=x\nROCM_GFX={build_info_gfx}\nROCM_VERSION=7.2.4\n"
    )
    dump = tmp_path / "ran"
    env = {
        "PATH": str(bindir) + ":/usr/bin:/bin",
        "HOME": str(tmp_path),
        "UNSLOTH_DEV_ROOT": str(dev_root),
        "UNSLOTH_ROCM_BUILD_INFO": str(build_info),
    }
    env.update(env_extra or {})
    proc = subprocess.run(
        [shutil.which("bash") or "/bin/bash", _ENTRYPOINT, "bash", "-c", f"{command} > {dump}"],
        env = env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    return proc.returncode, dump.exists(), proc.stderr


@_posix_shell
def _fake_rocm_torch(
    tmp_path,
    libnames,
    available = True,
):
    """A ROCm torch on a supported arch whose lib/ holds exactly `libnames`."""
    fake = tmp_path / "fake"
    (fake / "torch" / "cuda").mkdir(parents = True)
    (fake / "torch" / "lib").mkdir()
    for name in libnames:
        (fake / "torch" / "lib" / name).write_text("")
    (fake / "torch" / "__init__.py").write_text(
        "__version__ = '2.11.0+rocm7.2'\n"
        "class version:\n    hip = '7.2.53211'\n"
        "from . import cuda\n"
    )
    (fake / "torch" / "cuda" / "__init__.py").write_text(
        "class _P:\n    gcnArchName = 'gfx1201'\n"
        f"def is_available(): return {available}\n"
        "def device_count(): return 1\n"
        "def get_device_name(i): return 'AMD Radeon AI PRO R9700'\n"
        "def get_device_properties(i): return _P()\n"
        "def is_bf16_supported(): return True\n"
    )
    return f'PYTHONPATH="{fake}" exec python3 "$@"\n'


class TestRocmEntrypoint:
    def test_no_kfd_refuses_and_names_docker_desktop(self, tmp_path):
        rc, ran, err = _entrypoint(tmp_path, kfd = False)
        assert rc == 1 and not ran
        assert "/dev/kfd not found" in err and "Docker Desktop" in err, err
        assert "modprobe" not in err, err
        assert "run.sh --rocm" in err

    @pytest.mark.skipif(
        os.name != "posix" or os.geteuid() == 0,
        reason = "needs POSIX mode bits, and root reads a mode-0 file regardless",
    )
    def test_an_unreadable_kfd_names_the_group_ids(self, tmp_path):
        rc, ran, err = _entrypoint(tmp_path, readable = False)
        assert rc == 1 and not ran
        assert "not readable" in err and "--group-add" in err and "NUMERIC" in err, err

    def test_no_gpu_for_rocm_smi_is_a_note_not_a_refusal(self, tmp_path):
        """Measured on a gfx1151 runner: rocm-smi lists nothing inside the container
        while HIP torch drives the card. torch is the gate; rocm-smi only advises."""
        rc, ran, err = _entrypoint(tmp_path, smi_sees_gpu = False)
        assert rc == 0 and ran, err
        assert "rocm-smi lists no GPU" in err and "/dev/dri" in err, err

    def test_the_skip_flag_runs_the_command_without_probing(self, tmp_path):
        rc, ran, err = _entrypoint(tmp_path, kfd = False, env_extra = {"UNSLOTH_SKIP_GPU_CHECK": "1"})
        assert rc == 0 and ran, err

    def test_a_happy_host_runs_the_command(self, tmp_path):
        rc, ran, err = _entrypoint(tmp_path)
        assert rc == 0 and ran, err

    def test_dxg_is_accepted_when_kfd_is_absent(self, tmp_path):
        """WSL2 never has /dev/kfd. /dev/dxg plus librocdxg is the same GPU evidence
        install.sh gates a WSL host on, so the run must proceed, not refuse."""
        lib = tmp_path / "rocmlib"
        lib.mkdir()
        (lib / "librocdxg.so.1").write_text("")
        rc, ran, err = _entrypoint(
            tmp_path,
            kfd = False,
            dxg = True,
            env_extra = {"UNSLOTH_ROCM_DXG_LIBDIRS": str(lib)},
        )
        assert rc == 0 and ran, err
        assert "DXG bridge" in err, err

    def test_dxg_skips_the_rocm_smi_advice(self, tmp_path):
        """rocm-smi reads the amdgpu sysfs, which the bridge has none of (measured in the
        container: "Driver not initialized"), and its advice is /dev/dri and group ids,
        neither of which exists on WSL."""
        lib = tmp_path / "rocmlib"
        lib.mkdir()
        (lib / "librocdxg.so.1").write_text("")
        rc, ran, err = _entrypoint(
            tmp_path,
            kfd = False,
            dxg = True,
            smi_sees_gpu = False,
            env_extra = {"UNSLOTH_ROCM_DXG_LIBDIRS": str(lib)},
        )
        assert rc == 0 and ran, err
        assert "--group-add" not in err and "/dev/dri" not in err, err

    def test_dxg_without_the_bridge_library_refuses(self, tmp_path):
        """/dev/dxg alone cannot reach the card: the HSA runtime needs librocdxg."""
        rc, ran, err = _entrypoint(
            tmp_path,
            kfd = False,
            dxg = True,
            env_extra = {"UNSLOTH_ROCM_DXG_LIBDIRS": str(tmp_path / "empty")},
        )
        assert rc == 1 and not ran
        assert "librocdxg" in err, err
        # librocdxg dlopens libdxcore from WSL's lib dir, so the recovery must mount it.
        assert "-v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro" in err, err
        assert "LD_LIBRARY_PATH=/usr/lib/wsl/lib" in err, err
        # The bridge refuses the published image, so the recovery must name the per-arch build.
        assert "UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm" in err, err
        assert "unsloth/unsloth-rocm:latest" not in err, err

    def _dxg_with_torch(
        self,
        tmp_path,
        libnames,
        available = True,
    ):
        lib = tmp_path / "dxglib"
        lib.mkdir()
        (lib / "librocdxg.so.1").write_text("")
        return _entrypoint(
            tmp_path,
            kfd = False,
            dxg = True,
            python_body = _fake_rocm_torch(tmp_path, libnames, available),
            env_extra = {"UNSLOTH_ROCM_DXG_LIBDIRS": str(lib)},
        )

    def test_dxg_torch_failure_gives_bridge_advice_not_amdgpu_advice(self, tmp_path):
        """WSL has no host amdgpu stack, so rocm-smi, dkms and rebuild advice is wrong there; the
        librocdxg bridge has its own two causes: the libdxcore mount and the Windows driver."""
        rc, ran, err = self._dxg_with_torch(
            tmp_path,
            ["librocprofiler-register.so"],
            available = False,
        )
        assert rc == 1 and not ran, err
        assert "libdxcore" in err and "Windows AMD driver" in err, err
        assert "dkms" not in err and "amdgpu driver has to be" not in err, err

    def test_dxg_refuses_a_torch_bundling_librocprofiler_sdk(self, tmp_path):
        """That library enumerates GPUs from a KFD topology WSL does not have, and aborts."""
        rc, ran, err = self._dxg_with_torch(
            tmp_path,
            ["librocprofiler-register.so", "librocprofiler-sdk.so"],
        )
        assert rc == 1 and not ran, err
        assert "librocprofiler-sdk.so" in err, err
        assert "UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm" in err, err

    def test_dxg_accepts_a_torch_carrying_only_librocprofiler_register(self, tmp_path):
        """torch 2.11+rocm7.2 ships -register.so and runs on the bridge (measured on an
        R9700), so matching every "rocprof" name refused a build that works."""
        rc, ran, err = self._dxg_with_torch(tmp_path, ["librocprofiler-register.so"])
        assert rc == 0 and ran, err

    def test_a_failing_torch_check_stops_before_the_command(self, tmp_path):
        rc, ran, _ = _entrypoint(tmp_path, python_body = "cat > /dev/null\nexit 1\n")
        assert rc == 1 and not ran

    def test_the_torch_check_asserts_a_hip_build_first(self):
        """A CUDA or CPU torch must be named as the image's fault, not the host's."""
        body = open(_ENTRYPOINT, encoding = "utf-8").read()
        check3 = body[body.index("Check 3") : body.index("Check 4")]
        assert "hip_ver is None" in check3 and "not a ROCm build" in check3
        assert "6.2" not in check3, "the ROCm version is read from the build, not hardcoded"

    def test_gfx1033_is_refused_not_spoofed(self, tmp_path):
        """Van Gogh (Steam Deck) computes wrong results under ROCm (studio/ROCM_RDNA2_APU.md);
        install.sh routes it to CPU torch. A HIP-only image can only refuse, and must not
        advise HSA_OVERRIDE_GFX_VERSION, which would hide the silicon from this check."""
        fake = tmp_path / "fake"
        (fake / "torch" / "cuda").mkdir(parents = True)
        (fake / "torch" / "__init__.py").write_text(
            "__version__ = '2.12.1+rocm7.2'\n"
            "class version:\n    hip = '7.2.53211'\n"
            "from . import cuda\n"
        )
        (fake / "torch" / "cuda" / "__init__.py").write_text(
            "class _P:\n    gcnArchName = 'gfx1033:xnack-'\n"
            "def is_available(): return True\n"
            "def device_count(): return 1\n"
            "def get_device_name(i): return 'AMD Custom GPU 0405'\n"
            "def get_device_properties(i): return _P()\n"
            "def is_bf16_supported(): return False\n"
        )
        python_body = f'PYTHONPATH="{fake}" exec python3 "$@"\n'
        rc, ran, err = _entrypoint(tmp_path, python_body = python_body)
        assert rc == 1 and not ran, err
        assert "gfx1033" in err and "refuses" in err, err
        assert "HSA_OVERRIDE_GFX_VERSION=10.3.0" not in err, err
        (fake / "torch" / "cuda" / "__init__.py").write_text(
            (fake / "torch" / "cuda" / "__init__.py")
            .read_text()
            .replace("gfx1033:xnack-", "gfx1100:sramecc+")
        )
        (tmp_path / "ok").mkdir()
        rc, ran, err = _entrypoint(tmp_path / "ok", python_body = python_body)
        assert rc == 0 and ran, err
        assert "RDNA 3" in err, err

    def _fake_torch(self, tmp_path, arch):
        fake = tmp_path / "fake"
        (fake / "torch" / "cuda").mkdir(parents = True)
        (fake / "torch" / "__init__.py").write_text(
            "__version__ = '2.12.1+rocm7.2'\nclass version:\n    hip = '7.2.53211'\nfrom . import cuda\n"
        )
        (fake / "torch" / "cuda" / "__init__.py").write_text(
            f"class _P:\n    gcnArchName = '{arch}'\n"
            "def is_available(): return True\ndef device_count(): return 1\n"
            "def get_device_name(i): return 'AMD GPU'\ndef get_device_properties(i): return _P()\n"
            "def is_bf16_supported(): return False\n"
        )
        return f'PYTHONPATH="{fake}" exec python3 "$@"\n'

    def test_a_spoofed_gfx1033_is_caught_from_the_kernels_topology(self, tmp_path):
        """HSA_OVERRIDE_GFX_VERSION=10.3.0 makes ROCr report gfx1030 for a Steam Deck,
        and run.sh forwards that variable, so gcnArchName alone would wave it through.
        amdkfd's gfx_target_version (100303) is immune to the userland spoof."""
        topo = tmp_path / "topo" / "1"
        topo.mkdir(parents = True)
        (topo / "properties").write_text("vendor_id 4098\ngfx_target_version 100303\n")
        (tmp_path / "topo" / "0").mkdir()
        (tmp_path / "topo" / "0" / "properties").write_text("vendor_id 0\ngfx_target_version 0\n")
        body = self._fake_torch(tmp_path, "gfx1030")
        rc, ran, err = _entrypoint(
            tmp_path,
            python_body = body,
            env_extra = {
                "UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo"),
                "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
            },
        )
        assert rc == 1 and not ran, err
        assert "kernel reports a gfx1033" in err and "10.3.0" in err, err
        (tmp_path / "b").mkdir()
        rc, ran, err = _entrypoint(
            tmp_path / "b",
            python_body = self._fake_torch(tmp_path / "b", "gfx1033"),
            env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo")},
        )
        assert rc == 1 and not ran and "refuses" in err, err
        (tmp_path / "c").mkdir()
        (tmp_path / "topo" / "1" / "properties").write_text(
            "vendor_id 4098\ngfx_target_version 100300\n"
        )
        rc, ran, err = _entrypoint(
            tmp_path / "c",
            python_body = self._fake_torch(tmp_path / "c", "gfx1030"),
            env_extra = {
                "UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo"),
                "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
            },
        )
        assert rc == 0 and ran, err
        assert "KFD reports: gfx1030" in err, err

    @staticmethod
    def _gfx103x_host(
        tmp_path,
        *gtvs,
        archs = "gfx1030 gfx1100",
    ):
        """A KFD topology holding `gtvs` (plus the CPU node), and a torch whose wheels carry
        `archs` and that, like ROCr, reports gfx1030 for a gfx103X card under the override."""
        for i, gtv in enumerate(("0",) + gtvs):
            node = tmp_path / "topo" / str(i)
            node.mkdir(parents = True)
            vendor = "0" if gtv == "0" else "4098"
            (node / "properties").write_text(f"vendor_id {vendor}\ngfx_target_version {gtv}\n")
        fake = tmp_path / "fake"
        (fake / "torch" / "cuda").mkdir(parents = True)
        (fake / "torch" / "__init__.py").write_text(
            "__version__ = '2.11.0+rocm7.2'\nclass version:\n    hip = '7.2.26015'\nfrom . import cuda\n"
        )
        g = int(gtvs[0])
        physical = "gfx%d%d%x" % (g // 10000, g // 100 % 100, g % 100)
        (fake / "torch" / "cuda" / "__init__.py").write_text(
            "import os\n"
            "class _P:\n"
            "    gcnArchName = ('gfx1030' if os.environ.get('HSA_OVERRIDE_GFX_VERSION') == '10.3.0'"
            f" else '{physical}')\n"
            "def is_available(): return True\ndef device_count(): return 1\n"
            "def get_device_name(i): return 'AMD GPU'\ndef get_device_properties(i): return _P()\n"
            "def is_bf16_supported(): return True\n"
            f"def get_arch_list(): return {archs.split()!r}\n"
        )
        return {
            "python_body": f'PYTHONPATH="{fake}" exec python3 "$@"\n',
            "command": "echo ${HSA_OVERRIDE_GFX_VERSION:-unset}",
        }

    def test_a_gfx1031_runs_as_gfx1030_when_the_wheels_lack_it(self, tmp_path):
        """The generic wheels carry gfx1030 but not gfx1031, whose first kernel launch
        segfaults; ROCm runs the card as gfx1030, so the entrypoint exports that."""
        kw = self._gfx103x_host(tmp_path, "100301")
        rc, ran, err = _entrypoint(
            tmp_path, env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo")}, **kw
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == "10.3.0"
        assert "running it as" in err and "HSA_OVERRIDE_GFX_VERSION=10.3.0" in err, err
        assert "KFD reports: gfx1031" in err and "arch=gfx1030" in err, err

    def test_the_gfx103x_override_leaves_every_other_host_alone(self, tmp_path):
        """No override when the user set one, when torch carries the card or lacks
        gfx1030, on a gfx1030, on a per-arch image, or for a gfx1033 (check 4 refuses it)."""
        cases = [
            ("user-set", "100301", {"HSA_OVERRIDE_GFX_VERSION": "10.3.1"}, {}, "10.3.1"),
            ("native", "100301", {}, {"archs": "gfx1030 gfx1031"}, "unset"),
            ("no-gfx1030", "100301", {}, {"archs": "gfx1100"}, "unset"),
            ("gfx1030", "100300", {}, {}, "unset"),
            ("per-arch", "100301", {}, {"build_info_gfx": "gfx1151"}, "unset"),
        ]
        for name, gtv, env, opts, want in cases:
            d = tmp_path / name
            d.mkdir()
            kw = self._gfx103x_host(d, gtv, archs = opts.pop("archs", "gfx1030 gfx1100"))
            env = {"UNSLOTH_KFD_TOPOLOGY": str(d / "topo"), **env}
            rc, ran, err = _entrypoint(d, env_extra = env, **kw, **opts)
            assert rc == 0 and ran, (name, err)
            assert (d / "ran").read_text().strip() == want, (name, err)
            assert "running it as" not in err, (name, err)
        d = tmp_path / "steamdeck"
        d.mkdir()
        kw = self._gfx103x_host(d, "100303")
        rc, ran, err = _entrypoint(d, env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(d / "topo")}, **kw)
        assert rc == 1 and not ran and "refuses" in err and "running it as" not in err, err

    def test_a_mixed_host_is_warned_not_spoofed(self, tmp_path):
        """A global override would also present the gfx1100 as gfx1030."""
        kw = self._gfx103x_host(tmp_path, "100301", "110000")
        rc, ran, err = _entrypoint(
            tmp_path, env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo")}, **kw
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == "unset"
        assert "gfx1031 has no kernels" in err and "also apply to gfx1100" in err, err
        assert "-> RDNA 2" not in err and "than gfx1030: 10.3.0" in err, err

    def test_an_igpu_spoofs_only_on_an_apu_only_host(self, tmp_path):
        """A spoofed gfx1036 iGPU reads as covered and Studio could then select it over the
        card, so beside any card it is left alone (a gfx1031 is warned); alone, it is run as gfx1030."""
        for name, gtvs, want, warned in [
            ("beside-gfx1100", ("100306", "110000"), "unset", False),
            ("beside-gfx1030", ("100306", "100300"), "unset", False),
            ("beside-gfx1031", ("100301", "100306"), "unset", True),
            ("alone", ("100306",), "10.3.0", False),
        ]:
            d = tmp_path / name
            d.mkdir()
            kw = self._gfx103x_host(d, *gtvs)
            rc, ran, err = _entrypoint(d, env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(d / "topo")}, **kw)
            assert rc == 0 and ran, (name, err)
            assert (d / "ran").read_text().strip() == want, (name, err)
            assert ("running it as" in err) == (want == "10.3.0"), (name, err)
            assert ("also apply to gfx1036" in err) == warned, (name, err)

    def test_a_per_arch_image_on_a_generic_card_points_at_the_generic_image(self, tmp_path):
        """Dockerfile.rocm refuses ROCM_GFX outside the per-arch families, so the advice
        must not be a rebuild command that fails on the spot."""
        body = self._fake_torch(tmp_path, "gfx1100:sramecc+")
        rc, ran, err = _entrypoint(tmp_path, python_body = body, build_info_gfx = "gfx1151")
        assert rc == 0 and ran, err
        assert "no per-arch index" in err and "ROCM_GFX=gfx1100" not in err, err
        (tmp_path / "d").mkdir()
        rc, ran, err = _entrypoint(
            tmp_path / "d",
            python_body = self._fake_torch(tmp_path / "d", "gfx1201"),
            build_info_gfx = "gfx1151",
        )
        assert rc == 0 and "ROCM_GFX=gfx1201 bash docker/build.sh --rocm" in err, err

    def test_a_per_arch_image_drops_a_stale_gfx_override_and_a_generic_one_keeps_it(self, tmp_path):
        """HSA_OVERRIDE_GFX_VERSION=11.0.0 is the generic-wheel workaround on Strix; a
        gfx1151 image has native kernels the override would hide (install.sh clears it)."""
        body = self._fake_torch(tmp_path, "gfx1151")
        rc, ran, err = _entrypoint(
            tmp_path,
            python_body = body,
            build_info_gfx = "gfx1151",
            env_extra = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
            command = "echo ${HSA_OVERRIDE_GFX_VERSION:-unset}",
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == "unset"
        assert "ignoring HSA_OVERRIDE_GFX_VERSION=11.0.0" in err, err
        (tmp_path / "g").mkdir()
        rc, ran, err = _entrypoint(
            tmp_path / "g",
            python_body = self._fake_torch(tmp_path / "g", "gfx1100"),
            env_extra = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
            command = "echo ${HSA_OVERRIDE_GFX_VERSION:-unset}",
        )
        assert rc == 0 and (tmp_path / "g" / "ran").read_text().strip() == "11.0.0", err

    def test_the_skip_flag_still_drops_a_stale_override_on_a_per_arch_image(self, tmp_path):
        """UNSLOTH_SKIP_GPU_CHECK=1 skips the diagnostics, not the override cleanup."""
        rc, ran, err = _entrypoint(
            tmp_path,
            kfd = False,
            build_info_gfx = "gfx1151",
            env_extra = {"UNSLOTH_SKIP_GPU_CHECK": "1", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
            command = "echo ${HSA_OVERRIDE_GFX_VERSION:-unset}",
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == "unset"
        assert "ignoring HSA_OVERRIDE_GFX_VERSION" in err and "/dev/kfd" not in err, err

    @staticmethod
    def _build_args(tmp_path, **inputs):
        """Run the prepare job's build_args step as the workflow would."""
        import yaml

        wf = yaml.safe_load(open(_WORKFLOW, encoding = "utf-8"))
        step = next(s for s in wf["jobs"]["prepare"]["steps"] if s.get("id") == "build_args")
        out = tmp_path / f"out{len(os.listdir(tmp_path))}"
        out.write_text("")
        env = {"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(out)}
        env.update({k: str(v) for k, v in wf["env"].items()})
        env.update(
            {
                "IN_UNSLOTH": "",
                "IN_ZOO": "",
                "IN_NOTEBOOKS": "",
                "IN_ROCM": "",
                "IN_INDEX": "",
                "IN_GFX": "",
            }
        )
        env.update(inputs)
        proc = subprocess.run(
            ["bash", "-e", "-c", step["run"]], env = env, capture_output = True, text = True
        )
        got = dict(ln.split("=", 1) for ln in out.read_text().splitlines() if "=" in ln)
        return proc.returncode, got, proc.stdout + proc.stderr

    def test_gfx906_defaults_to_the_last_rocm_that_carries_it(self, tmp_path):
        """The public :gfx906 tag must name a 6.3 build: a gfx906 dispatch on the
        7.2.4 default would be tagged and fail on the first matmul."""
        rc, got, log = self._build_args(tmp_path, IN_GFX = "gfx906")
        assert rc == 0, log
        assert got["rocm_version"] == "6.3.4" and got["torch_index_url"].endswith("/rocm6.3"), got
        assert got["gfx_tag"] == "true" and got["stable"] == "false", got
        rc, got, log = self._build_args(tmp_path, IN_GFX = "gfx906", IN_ROCM = "6.3.4")
        assert rc == 0 and got["gfx_tag"] == "true", (got, log)
        rc, got, log = self._build_args(tmp_path, IN_GFX = "gfx906", IN_ROCM = "7.2.4")
        assert rc != 0 and "needs a ROCm 6.3 base" in log, log
        rc, got, log = self._build_args(
            tmp_path, IN_GFX = "gfx906", IN_ROCM = "6.3.4", IN_UNSLOTH = "feature"
        )
        assert rc == 0 and got["gfx_tag"] == "false", got
        rc, got, log = self._build_args(tmp_path, IN_GFX = "gfx1151")
        assert rc == 0 and got["rocm_version"] == "7.2.4" and got["gfx_tag"] == "true", got
        rc, got, log = self._build_args(tmp_path)
        assert rc == 0 and got["stable"] == "true" and got["gfx_tag"] == "false", got

    def test_only_the_newest_release_tag_moves_latest(self, tmp_path):
        """Re-running an older release must not roll :latest/:studio back to it."""
        import yaml

        wf = yaml.safe_load(open(_WORKFLOW, encoding = "utf-8"))
        # Checked in each publishing job, right before its tags resolve.
        steps = {}
        for job in ("tag", "tag-studio"):
            ids = [s.get("id") for s in wf["jobs"][job]["steps"]]
            assert ids.index("newest_release") == ids.index("meta") - 1, (job, ids)
            steps[job] = wf["jobs"][job]["steps"][ids.index("newest_release")]
        assert steps["tag"] == steps["tag-studio"]
        assert all(s.get("id") != "newest_release" for s in wf["jobs"]["prepare"]["steps"])
        step = steps["tag"]
        fake = tmp_path / "bin"
        fake.mkdir()
        (fake / "git").write_text(
            '#!/bin/sh\n[ -n "$GIT_FAIL" ] && exit 128\n'
            "printf 'a\\trefs/tags/v0.1.99-beta\\nb\\trefs/tags/v0.1.930-beta\\n"
            "c\\trefs/tags/v0.1.916-beta\\n'\n"
        )
        (fake / "git").chmod(0o755)

        def newest(tag, **extra):
            out = tmp_path / f"out{len(os.listdir(tmp_path))}"
            out.write_text("")
            env = {
                "PATH": f"{fake}:{os.environ['PATH']}",
                "GITHUB_OUTPUT": str(out),
                "TAG_NAME": tag,
            }
            env.update(extra)
            proc = subprocess.run(
                ["bash", "-e", "-c", step["run"]], env = env, capture_output = True, text = True
            )
            return proc.returncode, out.read_text().strip()

        assert newest("v0.1.930-beta") == (0, "newest=true")
        assert newest("v0.1.916-beta") == (0, "newest=false")
        assert newest("v0.1.99-beta") == (0, "newest=false")
        assert newest("") == (0, "newest=false")
        assert newest("v0.1.930-beta", GIT_FAIL = "1")[0] != 0
        (fake / "git").write_text(
            "#!/bin/sh\nprintf 'a\\trefs/tags/v0.1.930\\nb\\trefs/tags/v0.1.930-beta\\n'\n"
        )
        assert newest("v0.1.930") == (0, "newest=true")
        assert newest("v0.1.930-beta") == (0, "newest=false")
        (fake / "git").write_text(
            "#!/bin/sh\nprintf 'a\\trefs/tags/v0.1.930-beta10\\nb\\trefs/tags/v0.1.930-beta2\\n"
            "c\\trefs/tags/v0.1.929\\nd\\trefs/tags/vnext\\n'\n"
        )
        assert newest("v0.1.930-beta2") == (0, "newest=true")
        assert newest("v0.1.930-beta10") == (0, "newest=false")

    def test_the_workflow_accepts_a_gfx906_dispatch(self):
        """Dockerfile.rocm relies on ROCM_GFX=gfx906 to leave out bitsandbytes, so the
        dispatch validation must let it through (with a 6.3 base)."""
        body = open(_WORKFLOW, encoding = "utf-8").read()
        assert '""|gfx906|gfx1150|gfx1151|gfx1152|gfx1200|gfx1201) ;;' in body
        docker = open(_DOCKERFILE, encoding = "utf-8").read()
        assert (
            "--build-arg UNSLOTH_REF=<sha>" in docker
        ), "the bare docker build line must not suggest mutable refs"

    def test_a_gfx906_build_ships_without_bitsandbytes(self):
        """No prebuilt bitsandbytes wheel has gfx906 kernels; install.sh skips it for
        gfx906 and the image must too, or its own 4-bit smoke test cannot run."""
        docker = open(_DOCKERFILE, encoding = "utf-8").read()
        assert "gfx906) ;;" in docker
        assert "grep -q '^ROCM_GFX=gfx906$' /etc/unsloth-rocm-build" in docker
        assert "pip uninstall -y bitsandbytes" in docker
        assert 'WANT_BNB = BUILD_GFX != "gfx906"' in docker
        smoke = open(_SMOKE, encoding = "utf-8").read()
        assert "load_in_4bit = four_bit" in smoke and "ROCM_GFX=gfx906" in smoke
        entry = open(_ENTRYPOINT, encoding = "utf-8").read()
        assert "ROCM_GFX=gfx906 ROCM_VERSION=6.3.4" in entry
        # Pinned index skips the gfx906 reroute and the builder has no GPU, so forward the arch.
        studio = open(os.path.join(_DOCKER, "Dockerfile.studio-rocm"), encoding = "utf-8").read()
        install = studio[
            studio.index(". /etc/unsloth-rocm-build") : studio.index("bash install.sh --local")
        ]
        assert 'UNSLOTH_TORCH_INDEX_URL="${TORCH_INDEX_URL}"' in install
        assert 'UNSLOTH_ROCM_GFX_ARCH="${ROCM_GFX}"' in install

    def test_the_studio_image_is_published_from_the_base_digest_with_the_same_refs(self):
        """Neither tag set moves until both digests exist, so a failed Studio build cannot strand
        :studio."""
        import yaml

        wf = yaml.safe_load(open(_WORKFLOW, encoding = "utf-8"))
        build = wf["jobs"]["build-studio"]
        assert "build" in build["needs"] and "tag" not in build["needs"], build["needs"]
        assert "build-studio" in wf["jobs"]["tag"]["needs"], wf["jobs"]["tag"]["needs"]
        step = next(s for s in build["steps"] if s.get("id") == "build")
        assert step["with"]["file"] == "./docker/Dockerfile.studio-rocm"
        args = dict(ln.split("=", 1) for ln in step["with"]["build-args"].splitlines() if ln)
        assert args["BASE_IMAGE"].endswith("@${{ needs.build.outputs.digest }}"), args
        assert args["UNSLOTH_STUDIO_REF"] == "${{ needs.prepare.outputs.unsloth_ref }}"
        assert args["UNSLOTH_STUDIO_ZOO_REF"] == "${{ needs.prepare.outputs.zoo_ref }}"
        assert args["UNSLOTH_NOTEBOOKS_REF"] == "${{ needs.prepare.outputs.notebooks_commit }}"
        prepare = wf["jobs"]["prepare"]
        assert prepare["outputs"]["notebooks_commit"] == "${{ steps.notebooks.outputs.commit }}"
        resolve = next(s for s in prepare["steps"] if s.get("id") == "notebooks")
        assert "git ls-remote https://github.com/unslothai/notebooks" in resolve["run"]

        def tag_lines(job):
            meta = next(s for s in wf["jobs"][job]["steps"] if s.get("id") == "meta")
            return [ln for ln in meta["with"]["tags"].splitlines() if ln.strip()]

        tag = wf["jobs"]["tag-studio"]
        assert "build-studio" in tag["needs"] and "tag" in tag["needs"], tag["needs"]
        studio, base = tag_lines("tag-studio"), tag_lines("tag")
        assert len(studio) == len(base) == 5
        for s_ln, b_ln in zip(studio, base):
            assert "studio" in s_ln, s_ln
            assert s_ln.split(",enable=", 1)[1:] == b_ln.split(",enable=", 1)[1:], (s_ln, b_ln)
        assert "tag-studio" in wf["jobs"]["hub-readme"]["needs"]

    def test_each_tag_job_has_one_release_alias(self):
        import yaml
        wf = yaml.safe_load(open(_WORKFLOW, encoding = "utf-8"))
        for job in ("tag", "tag-studio"):
            meta = next(s for s in wf["jobs"][job]["steps"] if s.get("id") == "meta")
            lines = meta["with"]["tags"].splitlines()
            alias = [ln for ln in lines if re.search(r"value=(latest|studio),", ln)]
            assert len(alias) == 1, (job, alias)
            assert "steps.newest_release.outputs.newest == 'true'" in alias[0], alias[0]

    def test_a_notebooks_override_gets_sha_tags_only(self, tmp_path):
        """A dispatch that bakes another notebooks ref is an experiment like any
        other override: :studio and :latest name the default build only."""
        for ref in ("", "main"):
            rc, got, out = self._build_args(tmp_path, IN_NOTEBOOKS = ref)
            assert rc == 0 and got["stable"] == "true", (ref, out)
        rc, got, out = self._build_args(tmp_path, IN_NOTEBOOKS = "some-branch")
        assert rc == 0 and got["stable"] == "false", out
        rc, got, out = self._build_args(tmp_path, IN_NOTEBOOKS = "some-branch", IN_GFX = "gfx1151")
        assert rc == 0 and got["gfx_tag"] == "false", out

    def test_the_gfx_tag_needs_every_other_input_at_its_default(self):
        """A feature-branch ref plus rocm_gfx=gfx1151 must not replace the public
        gfx1151 image: the gfx tag is gated like latest, minus the gfx itself."""
        body = open(_WORKFLOW, encoding = "utf-8").read()
        assert "gfx_tag=${GFX_TAG}" in body
        assert (
            'GFX_TAG=false\n          [ "$DEFAULTS" = "true" ] && [ -n "$GFX" ] && GFX_TAG=true'
            in body
        )
        raw = [
            ln
            for ln in body.splitlines()
            if "type=raw,value=${{ needs.prepare.outputs.rocm_gfx }}" in ln
        ]
        assert len(raw) == 1 and "needs.prepare.outputs.gfx_tag == 'true'" in raw[0], raw

    def test_the_arch_table_carries_no_marketing_names(self):
        """Card-name tables live in install.sh and studio/ under a parity test; a
        seventh copy here would drift. Families only."""
        body = open(_ENTRYPOINT, encoding = "utf-8").read()
        import re

        assert not re.search(r"RX\s*\d{4}", body), "marketing names in the entrypoint's arch table"
        assert "gfx906" in body and "6.3" in body, "gfx906 needs the version-aware note"


def _studio_launch(
    tmp_path,
    *,
    password = None,
    stored = False,
):
    """Drive the launcher with unsloth-studio-run stubbed: `--stored` answers from a
    marker, and the real call records the env and the initial-password file it saw."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    initial = tmp_path / "initial-password"
    seen = tmp_path / "seen"
    if stored:
        (tmp_path / "stored").write_text("")
    _stub(str(bindir / "unsloth-studio-home"), "echo home-linked\n")
    _stub(
        str(bindir / "unsloth-studio-run"),
        f'if [[ "${{1:-}}" == "--stored" ]]; then [[ -e "{tmp_path / "stored"}" ]]; exit; fi\n'
        f"printf 'env=%s\\nfile=%s\\n' \"${{UNSLOTH_STUDIO_PASSWORD:-unset}}\" "
        f'"$(cat "{initial}" 2>/dev/null || echo none)" > "{seen}"\n',
    )
    env = {
        "PATH": str(bindir) + ":/usr/bin:/bin",
        "HOME": str(tmp_path),
        "UNSLOTH_STUDIO_INITIAL_PASSWORD_FILE": str(initial),
        "UNSLOTH_STUDIO_PORT": "8123",
    }
    if password is not None:
        env["UNSLOTH_STUDIO_PASSWORD"] = password
    proc = subprocess.run(
        [shutil.which("bash") or "/bin/bash", _STUDIO_LAUNCH],
        env = env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    recorded = (
        dict(ln.split("=", 1) for ln in seen.read_text().splitlines()) if seen.exists() else {}
    )
    return proc, recorded, initial


@_posix_shell
class TestStudioLaunchRocm:
    """UNSLOTH_STUDIO_PASSWORD only sets the FIRST admin password and `unsloth studio`
    exits 1 when handed one afterwards, so the launcher must hand it over through the
    file unsloth-studio-run reads while nothing is stored, and never as env."""

    def test_the_first_boot_hands_the_password_over_by_file_not_env(self, tmp_path):
        proc, seen, initial = _studio_launch(tmp_path, password = "s3cret pw")
        assert proc.returncode == 0, proc.stderr
        assert seen == {"env": "unset", "file": "s3cret pw"}, seen
        assert stat.S_IMODE(os.stat(initial).st_mode) == 0o600
        assert "password from UNSLOTH_STUDIO_PASSWORD env" in proc.stdout
        assert "http://localhost:8123" in proc.stdout

    def test_a_restart_with_the_variable_still_set_does_not_replay_it(self, tmp_path):
        proc, seen, initial = _studio_launch(tmp_path, password = "s3cret pw", stored = True)
        assert proc.returncode == 0, proc.stderr
        assert seen == {"env": "unset", "file": "none"}, seen
        assert not initial.exists()
        assert "set on an earlier boot" in proc.stdout

    def test_no_password_starts_studio_and_says_one_is_generated(self, tmp_path):
        proc, seen, initial = _studio_launch(tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert seen == {"env": "unset", "file": "none"}, seen
        assert not initial.exists()
        assert "generated on first boot" in proc.stdout

    def test_a_stale_file_from_an_earlier_boot_is_cleared_first(self, tmp_path):
        (tmp_path / "initial-password").write_text("old")
        proc, seen, initial = _studio_launch(tmp_path, stored = True)
        assert proc.returncode == 0, proc.stderr
        assert not initial.exists() and seen["file"] == "none"

    def test_the_image_runs_the_launcher_and_ships_the_run_helper(self):
        body = open(_STUDIO_DOCKERFILE, encoding = "utf-8").read()
        assert 'CMD ["/usr/local/bin/unsloth-studio-launch"]' in body
        assert "COPY studio_run.sh /usr/local/bin/unsloth-studio-run" in body
        assert "COPY studio_launch.sh /usr/local/bin/unsloth-studio-launch" in body
        assert "COPY supervisord.conf /etc/supervisor/supervisord.conf" in body
        assert 'UNSLOTH_ROCM_GFX_ARCH="${ROCM_GFX}"' in body
        ignore = open(os.path.join(_DOCKER, ".dockerignore"), encoding = "utf-8").read()
        assert "!studio_launch.sh" in ignore and "!studio_run.sh" in ignore


class TestStudioRocmGgufOnTheGpu:
    """#5405: GGUF chat in the ROCm Studio image ran on the CPU (CPU llama.cpp bundle)."""

    def _body(self):
        return open(_STUDIO_DOCKERFILE, encoding = "utf-8").read()

    def test_llama_cpp_is_installed_as_the_vulkan_bundle(self):
        body = self._body()
        install = body[
            body.index(". /etc/unsloth-rocm-build") : body.index("bash install.sh --local")
        ]
        assert "UNSLOTH_LLAMA_CPP_BACKEND=vulkan" in install, install
        assert "UNSLOTH_LLAMA_CPP_BACKEND=cpu" not in body
        # install.sh falls back to the CPU bundle on a failed Vulkan install
        assert "assert m.get('backend') == 'vulkan'" in body

    def test_the_radv_driver_is_installed(self):
        body = self._body()
        apt = re.search(r"apt-get install -y --no-install-recommends \\\n\s+([^\n]+)", body).group(
            1
        )
        assert "libvulkan1" in apt and "mesa-vulkan-drivers" in apt, apt


def _resolve_torch_source(
    tmp_path,
    rocm_version,
    rocm_gfx = "",
):
    """Run Dockerfile.rocm's torch-source RUN step as the build would, writing the
    build record into tmp_path instead of /etc."""
    lines = open(_DOCKERFILE, encoding = "utf-8").read().splitlines()
    start = next(
        i for i, ln in enumerate(lines) if ln.startswith("RUN set -eu;") and "IDX=" in lines[i + 1]
    )
    step = []
    for ln in lines[start:]:
        step.append(ln[:-1] if ln.endswith("\\") else ln)
        if not ln.endswith("\\"):
            break
    record = tmp_path / f"record{len(os.listdir(tmp_path))}"
    script = "".join(step)[len("RUN ") :].replace("/etc/unsloth-rocm-build", str(record))
    env = {
        "PATH": os.environ["PATH"],
        "ROCM_VERSION": rocm_version,
        "ROCM_GFX": rocm_gfx,
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm7.2",
    }
    proc = subprocess.run(["sh", "-c", script], env = env, capture_output = True, text = True)
    return proc.returncode, record.read_text() if record.exists() else "", proc.stderr


_WHL_NEXT = "https://stable.repo.amd.com/rocm/whl-next/"
_ROCM10_SET = (
    "torch[{x}]==2.14.0+rocm10.1.0",
    "torchvision[{x}]==0.29.0a0+rocm10.1.0",
    "torchaudio==2.11.0.3+rocm10.1.0",
)


@_posix_shell
class TestRocm10:
    def test_build_sh_takes_rocm101_to_the_full_base_and_whl_next(self, tmp_path):
        proc, argv = _build_sh(tmp_path, ["--rocm"], extra_env = {"ROCM_VERSION": "10.1.0"})
        assert _build_arg(argv, "ROCM_VERSION") == "10.1.0"
        assert _build_arg(argv, "TORCH_INDEX_URL") == _WHL_NEXT
        assert _build_arg(argv, "ROCM_BASE_SUFFIX") == "-full"
        assert "rocm/dev-ubuntu-24.04:10.1.0-full" in proc.stdout
        _, argv = _build_sh(
            tmp_path, ["--rocm", "--gfx", "gfx1200"], extra_env = {"ROCM_VERSION": "10.1.0"}
        )
        assert _build_arg(argv, "ROCM_GFX") == "gfx1200"

    def test_the_default_build_passes_no_base_suffix(self, tmp_path):
        """The 7.2.4 base has no -full tag: the default command must not change."""
        _, argv = _build_sh(tmp_path, ["--rocm"])
        assert not any(a.startswith("ROCM_BASE_SUFFIX=") for a in argv), argv

    @pytest.mark.parametrize("version", ["10.0.0", "10.2.0", "10.1", "10.1.1", "10.3.0"])
    def test_build_sh_refuses_a_rocm10_release_with_no_pinned_set(self, tmp_path, version):
        proc, argv = _build_sh(
            tmp_path, ["--rocm"], extra_env = {"ROCM_VERSION": version}, expect_rc = 2
        )
        assert argv == [], "docker build ran anyway"
        assert "no pinned torch set" in proc.stderr and "10.1" in proc.stderr, proc.stderr

    def test_build_sh_refuses_another_index_or_gfx906_on_rocm10(self, tmp_path):
        proc, argv = _build_sh(
            tmp_path,
            ["--rocm"],
            extra_env = {
                "ROCM_VERSION": "10.1.0",
                "TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm10.1",
            },
            expect_rc = 2,
        )
        assert argv == [] and _WHL_NEXT in proc.stderr, proc.stderr
        proc, argv = _build_sh(
            tmp_path,
            ["--rocm", "--gfx", "gfx906"],
            extra_env = {"ROCM_VERSION": "10.1.0"},
            expect_rc = 2,
        )
        assert argv == [] and "6.3" in proc.stderr, proc.stderr

    def test_the_default_build_record_is_unchanged(self, tmp_path):
        """Byte for byte what upstream main writes for the default, gfx906 and per-arch builds."""
        cases = {
            (
                "7.2.4",
                "",
            ): 'TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm7.2\nTORCH_SPEC="torch torchvision torchaudio"\nROCM_GFX=\nROCM_VERSION=7.2.4\n',
            (
                "6.3.4",
                "gfx906",
            ): 'TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm7.2\nTORCH_SPEC="torch torchvision torchaudio"\nROCM_GFX=gfx906\nROCM_VERSION=6.3.4\n',
            (
                "7.2.4",
                "gfx1201",
            ): 'TORCH_INDEX_URL=https://repo.amd.com/rocm/whl/gfx120X-all/\nTORCH_SPEC="torch>=2.11.0,<2.12.0 torchvision>=0.26.0,<0.27.0 torchaudio>=2.11.0,<2.12.0"\nROCM_GFX=gfx1201\nROCM_VERSION=7.2.4\n',
        }
        for (ver, gfx), want in cases.items():
            rc, record, err = _resolve_torch_source(tmp_path, ver, gfx)
            assert rc == 0 and record == want, (ver, gfx, record, err)
        rc, _, err = _resolve_torch_source(tmp_path, "7.2.4", "gfx1100")
        assert rc == 1 and "no per-arch wheel index" in err, err

    def test_rocm101_pins_amds_set_on_whl_next_with_a_device_extra_per_arch(self, tmp_path):
        rc, record, err = _resolve_torch_source(tmp_path, "10.1.0")
        assert rc == 0, err
        assert f"TORCH_INDEX_URL={_WHL_NEXT}\n" in record, record
        spec = re.search(r'^TORCH_SPEC="(.*)"$', record, re.M).group(1).split()
        devs = re.search(r"torch\[(.*?)\]", spec[0]).group(1)
        assert spec == [t.format(x = devs) for t in _ROCM10_SET], spec
        archs = {d.removeprefix("device-") for d in devs.split(",")}
        assert {"gfx1030", "gfx1100", "gfx1151", "gfx1200", "gfx1201", "gfx942"} <= archs, archs
        assert "gfx906" not in archs and "gfx1033" not in archs, archs
        rc, record, err = _resolve_torch_source(tmp_path, "10.1.0", "gfx1151")
        assert rc == 0 and 'TORCH_SPEC="torch[device-gfx1151]==2.14.0+rocm10.1.0 ' in record, (
            record,
            err,
        )
        assert "ROCM_GFX=gfx1151\nROCM_VERSION=10.1.0\n" in record, record

    @pytest.mark.parametrize(
        "version, gfx, msg",
        [
            ("10.2.0", "", "no pinned torch set"),
            ("10.0.0", "", "no pinned torch set"),
            ("10.1.1", "", "no pinned torch set"),
            ("10.1.0", "gfx906", "no torch device extra"),
            ("10.1.0", "gfx1300", "no torch device extra"),
            ("10.1.0", "gfx1033", "entrypoint refuses Van Gogh"),
        ],
    )
    def test_the_dockerfile_fails_fast_on_what_whl_next_cannot_serve(
        self, tmp_path, version, gfx, msg
    ):
        rc, record, err = _resolve_torch_source(tmp_path, version, gfx)
        assert rc == 1 and record == "" and msg in err, (record, err)

    def test_the_base_tag_takes_the_suffix(self):
        body = open(_DOCKERFILE, encoding = "utf-8").read()
        assert "ARG ROCM_BASE_SUFFIX=\n" in body
        assert "FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION}${ROCM_BASE_SUFFIX}\n" in body

    @pytest.mark.parametrize(
        "rocm, gfx, removed",
        [("10.1.0", "", False), ("10.1.0", "gfx1151", False), ("6.3.4", "gfx906", True)],
    )
    def test_only_a_gfx906_build_removes_bitsandbytes(self, tmp_path, rocm, gfx, removed):
        """ROCm 10.1 torch reports HIP 7.16, which bitsandbytes serves with its rocm715 library."""
        docker = open(_DOCKERFILE, encoding = "utf-8").read()
        start = docker.index("RUN if grep -q '^ROCM_GFX=gfx906$'")
        step = docker[start + len("RUN ") : docker.index("\n\n", start)]
        rc, record, err = _resolve_torch_source(tmp_path, rocm, gfx)
        assert rc == 0, err
        (tmp_path / "rec").write_text(record)
        venv = tmp_path / "venv"
        (venv / "bin").mkdir(parents = True)
        _stub(str(venv / "bin" / "python"), f'echo "$@" >> "{tmp_path}/pip"\n')
        script = step.replace("/etc/unsloth-rocm-build", str(tmp_path / "rec"))
        env = {"PATH": os.environ["PATH"], "VENV": str(venv)}
        subprocess.run(["sh", "-c", script], env = env, check = True, capture_output = True)
        calls = (tmp_path / "pip").read_text()
        assert ("uninstall -y bitsandbytes" in calls) is removed, calls
        assert ("--force-reinstall" in calls) is not removed, calls
        assert 'WANT_BNB = BUILD_GFX != "gfx906"\n' in docker

    @pytest.mark.parametrize(
        "gfx, gtvs, want",
        [
            ("", ("100302",), "10.3.0"),
            ("", ("100300",), "unset"),
            ("", ("100302", "110000"), "unset"),
            ("gfx1032", ("100302",), "unset"),
        ],
    )
    def test_a_gfx103x_runs_as_gfx1030_unless_its_kernels_are_installed(
        self, tmp_path, gfx, gtvs, want
    ):
        """AMD's ROCm 10 torch lists gfx1031-1036 whichever device wheels are installed."""
        _, record, _ = _resolve_torch_source(tmp_path, "10.1.0", gfx)
        kw = TestRocmEntrypoint._gfx103x_host(
            tmp_path, *gtvs, archs = "gfx1030 gfx1031 gfx1032 gfx1034 gfx1035 gfx1036 gfx1100"
        )
        rc, ran, err = _entrypoint(
            tmp_path,
            env_extra = {"UNSLOTH_KFD_TOPOLOGY": str(tmp_path / "topo")},
            build_info_text = record,
            **kw,
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == want, err

    @pytest.mark.parametrize(
        "gfx, override, want",
        [
            ("gfx1032", "10.3.0", "unset"),
            ("gfx1100", "10.3.0", "unset"),
            ("gfx1151", "11.0.0", "unset"),
            ("gfx1030", "10.3.0", "10.3.0"),
            ("gfx90a", "9.0.10", "9.0.10"),
            ("", "10.3.0", "10.3.0"),
        ],
    )
    def test_a_single_arch_image_drops_an_override_naming_another_arch(
        self, tmp_path, gfx, override, want
    ):
        """An override to the image's own arch stays: it runs a sibling card on those kernels."""
        _, record, _ = _resolve_torch_source(tmp_path, "10.1.0", gfx)
        rc, ran, err = _entrypoint(
            tmp_path,
            build_info_text = record,
            env_extra = {"HSA_OVERRIDE_GFX_VERSION": override},
            command = "echo ${HSA_OVERRIDE_GFX_VERSION:-unset}",
        )
        assert rc == 0 and ran, err
        assert (tmp_path / "ran").read_text().strip() == want, err

    def test_the_local_script_routes_rocm10_to_whl_next(self):
        local = open(os.path.join(_DOCKER, "test_locally-rocm.sh"), encoding = "utf-8").read()
        assert f'10.*) TORCH_INDEX_URL="${{TORCH_INDEX_URL:-{_WHL_NEXT}}}"' in local

    def _fake_torch(self, tmp_path, arch):
        fake = tmp_path / "fake"
        (fake / "torch" / "cuda").mkdir(parents = True)
        (fake / "torch" / "__init__.py").write_text(
            "__version__ = '2.14.0+rocm10.1.0'\nclass version:\n    hip = '7.16.26385'\nfrom . import cuda\n"
        )
        (fake / "torch" / "cuda" / "__init__.py").write_text(
            f"class _P:\n    gcnArchName = '{arch}'\n"
            "def is_available(): return True\ndef device_count(): return 1\n"
            "def get_device_name(i): return 'AMD GPU'\ndef get_device_properties(i): return _P()\n"
            "def is_bf16_supported(): return True\n"
        )
        return f'PYTHONPATH="{fake}" exec python3 "$@"\n'

    def test_the_entrypoint_reads_the_device_extras_not_the_rocm7_per_arch_advice(self, tmp_path):
        """A ROCm 10 image already is AMD's wheels, so "build the per-arch image" is wrong advice."""
        rc, record, _ = _resolve_torch_source(tmp_path, "10.1.0")
        assert rc == 0
        (tmp_path / "a").mkdir()
        rc, ran, err = _entrypoint(
            tmp_path / "a",
            python_body = self._fake_torch(tmp_path / "a", "gfx1201"),
            build_info_text = record,
        )
        assert rc == 0 and ran, err
        assert "AMD device kernels for gfx1201 on ROCm 10.1.0" in err, err
        assert "runs best on AMD's per-arch wheels" not in err, err
        assert "load_in_4bit" not in err, err
        (tmp_path / "b").mkdir()
        _, record_one, _ = _resolve_torch_source(tmp_path, "10.1.0", "gfx1151")
        rc, ran, err = _entrypoint(
            tmp_path / "b",
            python_body = self._fake_torch(tmp_path / "b", "gfx1100"),
            build_info_text = record_one,
        )
        assert rc == 0 and ran, err
        assert "ROCM_VERSION=10.1.0 ROCM_GFX=gfx1100 bash docker/build.sh --rocm" in err, err

    @pytest.mark.parametrize(
        "arch, hint",
        [
            ("gfx906", "ROCM_VERSION=6.3.4 bash docker/build.sh --rocm --gfx gfx906"),
            ("gfx940", "No prebuilt ROCm 7 wheels carry gfx940 either"),
            ("gfx900", "No prebuilt ROCm 7 wheels carry gfx900 either"),
            ("gfx803", "No prebuilt ROCm 7 wheels carry gfx803 either"),
        ],
    )
    def test_an_arch_whl_next_lacks_is_not_told_to_rebuild_on_rocm10(self, tmp_path, arch, hint):
        """The Dockerfile refuses ROCM_GFX=gfx906 on 10.1.0, so the rebuild line must not name it."""
        rc, record, _ = _resolve_torch_source(tmp_path, "10.1.0")
        assert rc == 0
        (tmp_path / "e").mkdir()
        rc, ran, err = _entrypoint(
            tmp_path / "e",
            python_body = self._fake_torch(tmp_path / "e", arch),
            build_info_text = record,
        )
        assert rc == 0 and ran, err
        assert f"no device kernels for {arch}" in err and hint in err, err
        assert f"ROCM_GFX={arch} bash docker/build.sh" not in err, err
        assert "Use the ROCm 7 image" not in err, err

    def test_a_rocm7_image_keeps_its_advice(self, tmp_path):
        rc, ran, err = _entrypoint(tmp_path, python_body = self._fake_torch(tmp_path, "gfx1201"))
        assert rc == 0 and ran, err
        assert "runs best on AMD's per-arch wheels" in err and "load_in_4bit" not in err, err
