# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_SECOND_VENDOR_TORCH=1 adds a venv with the other vendor's torch on a mixed host (#12248).

The real install_second_torch.py and install_python_stack.py run here; only uv and the GPU tools
are stubs. The uv stub creates real venvs and installs a torch that names its vendor.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

if sys.platform != "linux":
    pytest.skip("install.sh builds the second venv on Linux and WSL only", allow_module_level = True)

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = _REPO / "studio" / "install_second_torch.py"

_UV = r"""#!/bin/bash
echo "$*" >> "$STUB_LOG"
if [ "$1" = venv ]; then
    "$STUB_PYTHON" -m venv --without-pip "${@: -1}"
    [ -z "$STUB_SEED_FAIL" ]; exit
fi
[ "$2" = install ] || exit 0
[ -z "$STUB_FAIL" ] || exit 1
index="" python="" bnb=""
case "$*" in *bitsandbytes*) bnb=1 ;; esac
while [ $# -gt 0 ]; do
    case "$1" in --index-url|--default-index) index="$2" ;; --python) python="$2" ;; esac
    shift
done
if [ -n "$bnb" ]; then
    "$python" - <<'PY'
import pathlib, sysconfig
info = pathlib.Path(sysconfig.get_path("purelib")) / "bitsandbytes-1.33.7.preview.dist-info"
info.mkdir(exist_ok=True)
(info / "METADATA").write_text("Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 1.33.7.preview\n")
(info / "RECORD").write_text("bitsandbytes-1.33.7.preview.dist-info/METADATA,,\n")
PY
    exit
fi
[ -n "$index" ] || exit 0
"$python" - "$index" <<'PY'
import pathlib, sys, sysconfig
rocm = "rocm" in sys.argv[1]
pkg = pathlib.Path(sysconfig.get_path("purelib")) / "torch"
pkg.mkdir(exist_ok=True)
(pkg / "__init__.py").write_text(
    "__version__ = %r\nclass version:\n    hip = %r\n    cuda = %r\n"
    % (("2.11.0+rocm7.2", "7.2", None) if rocm else ("2.11.0+cu130", None, "13.0"))
)
PY
"""
_NVIDIA_SMI = """#!/bin/sh
case "$*" in
    -L) echo "GPU 0: NVIDIA RTX 4090 (UUID: GPU-0)" ;;
    *compute_cap*) echo 8.9 ;;
    *) echo "NVIDIA-SMI 595.10  Driver Version: 595.10  CUDA Version: 13.0" ;;
esac
"""


class Host:
    def __init__(self, tmp_path: Path):
        self.root = tmp_path / "studio"
        self.root.mkdir()
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.log = tmp_path / "uv.log"
        self.main = tmp_path / "main"
        self.tool("uv", _UV)
        self.tool("nvidia-smi", _NVIDIA_SMI)
        self.amd("gfx1201")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
        for mask in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            self.env.pop(mask, None)
        self.env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        self.env.update(
            PATH = f"{self.bin}:/usr/bin:/bin", STUB_LOG = str(self.log), STUB_PYTHON = sys.executable
        )
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", self.main], check = True)

    def tool(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(body)
        path.chmod(0o755)

    def amd(self, gfx: str) -> None:
        self.tool("rocminfo", f"#!/bin/sh\necho '  Name:                    {gfx}'\n")

    def main_torch(self, vendor: str) -> None:
        index = {"cuda": "whl/cu130", "rocm": "whl/rocm7.2"}[vendor]
        python = str(self.main / "bin" / "python")
        cmd = [self.bin / "uv", "pip", "install", "--python", python, "--index-url", index]
        subprocess.run(cmd, env = self.env, check = True)
        self.log.write_text("")

    def run(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.main / "bin" / "python"), str(_SCRIPT), str(self.root)],
            env = {**self.env, **env},
            capture_output = True,
            text = True,
        )

    def torch_installs(self) -> list[str]:
        lines = self.log.read_text().splitlines()
        return [l for l in lines if l.startswith("pip install") and "torch>=" in l]


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


def test_a_cuda_install_gets_a_rocm_venv_from_the_index_a_main_venv_would_use(host):
    host.main_torch("cuda")
    out = host.run()
    assert out.returncode == 0, out
    (install,) = host.torch_installs()
    assert "/gfx120X-all/" in install and "torch>=2.11.0,<2.12.0" in install
    assert (host.root / "unsloth_studio_rocm" / "bin" / "python").exists()


def test_a_card_missing_from_the_generic_wheels_gets_its_per_arch_index(host):
    host.main_torch("cuda")
    host.amd("gfx1103")
    out = host.run()
    assert out.returncode == 0, out
    assert "/gfx110X-all/" in host.torch_installs()[0]


def test_a_rocm_install_gets_a_cuda_venv(host):
    host.main_torch("rocm")
    out = host.run(UNSLOTH_FORCE_ROCM_TORCH = "1", UNSLOTH_TORCH_BACKEND = "rocm")
    assert out.returncode == 0, out
    (install,) = host.torch_installs()
    assert "/whl/cu130" in install
    assert (host.root / "unsloth_studio_cuda" / "bin" / "python").exists()


def test_the_main_venvs_index_pin_does_not_reach_the_second_one(host):
    host.main_torch("cuda")
    out = host.run(
        UNSLOTH_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128",
        UNSLOTH_TORCH_INDEX_FAMILY = "cu128",
        UNSLOTH_TORCH_BACKEND = "cuda",
    )
    assert out.returncode == 0, out
    assert "/gfx120X-all/" in host.torch_installs()[0]


def test_a_host_without_the_other_card_keeps_no_empty_venv(host):
    host.main_torch("cuda")
    host.tool("rocminfo", "#!/bin/sh\nexit 1\n")
    host.tool("amd-smi", "#!/bin/sh\nexit 1\n")
    host.tool("lspci", "#!/bin/sh\nexit 0\n")
    out = host.run()
    assert out.returncode == 1 and "no rocm PyTorch could be installed" in out.stdout, out
    assert not host.torch_installs() and not (host.root / "unsloth_studio_rocm").exists()


def test_a_re_run_does_not_download_a_healthy_venv_again(host):
    host.main_torch("rocm")
    assert host.run().returncode == 0
    host.log.write_text("")
    assert host.run().returncode == 0
    assert not host.torch_installs()


def test_a_re_run_does_not_download_the_rocm_bitsandbytes_again(host):
    host.main_torch("cuda")
    assert host.run().returncode == 0
    assert "bitsandbytes" in host.log.read_text()
    host.log.write_text("")
    assert host.run().returncode == 0
    assert "bitsandbytes" not in host.log.read_text()


def test_a_cuda_torch_that_no_longer_imports_is_reinstalled(host):
    host.main_torch("rocm")
    assert host.run().returncode == 0
    host.log.write_text("")
    (init,) = (host.root / "unsloth_studio_cuda").glob(
        "lib/python*/site-packages/torch/__init__.py"
    )
    init.write_text("raise ImportError")
    assert host.run().returncode == 0
    (install,) = host.torch_installs()
    assert " --reinstall " in install


def test_a_failed_update_keeps_the_working_venv(host):
    host.main_torch("cuda")
    assert host.run().returncode == 0
    host.amd("gfx1103")
    out = host.run(STUB_FAIL = "1")
    assert out.returncode == 0, out
    assert (host.root / "unsloth_studio_rocm" / ".unsloth-second-torch").is_file()


def test_a_failed_venv_creation_can_be_retried(host):
    """uv leaves the directory behind when --seed cannot fetch pip."""
    host.main_torch("cuda")
    assert host.run(STUB_SEED_FAIL = "1").returncode == 1
    assert not (host.root / "unsloth_studio_rocm").exists()
    assert host.run().returncode == 0


def test_the_callers_python_settings_do_not_reach_the_second_venv(host):
    host.main_torch("rocm")
    assert host.run(PYTHONSAFEPATH = "1").returncode == 0
    host.log.write_text("")
    site = next((host.main / "lib").glob("python*/site-packages"))
    assert host.run(PYTHONPATH = str(site)).returncode == 0
    assert not host.torch_installs(), "the main venv's ROCm torch was read as the second venv's"


def test_a_vendor_switch_removes_the_old_second_venv(host):
    host.main_torch("cuda")
    assert host.run().returncode == 0
    host.main_torch("rocm")
    out = host.run()
    assert out.returncode == 0, out
    assert (host.root / "unsloth_studio_cuda").is_dir()
    assert not (host.root / "unsloth_studio_rocm").exists()


def test_a_directory_the_installer_did_not_make_is_left_alone(host):
    keep = host.root / "unsloth_studio_rocm" / "precious.txt"
    keep.parent.mkdir()
    keep.write_text("mine")
    host.main_torch("cuda")
    out = host.run()
    assert out.returncode == 1 and "not made by this installer" in out.stdout, out
    assert keep.read_text() == "mine"


@pytest.mark.parametrize(
    "value, expected",
    [(None, ""), ("", ""), ("0", ""), ("false", ""), ("1", "RAN"), (" YES ", "RAN"), ("on", "RAN")],
)
def test_install_sh_runs_it_only_on_request_and_survives_its_failure(tmp_path, value, expected):
    text = (_REPO / "install.sh").read_text(encoding = "utf-8")
    start = text.index("# ── Opt-in: the other vendor's torch in its own venv")
    end = text.index("# ── Tauri mode: done", start)
    assert text.index('    exit "$_SETUP_EXIT"') < start, "the main install must be committed first"
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_text("#!/bin/sh\necho RAN\nexit 1\n")
    python.chmod(0o755)
    script = (
        "set -e; step() { :; }; substep() { :; }; _ensure_rocm_probe_env() { :; }; C_WARN=\n"
        f"SKIP_TORCH=false; OS=linux; VENV_DIR='{tmp_path}'; SETUP_SH=/x/setup.sh; STUDIO_HOME=/x\n"
        f"{text[start:end]}\necho ALIVE"
    )
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_SECOND_VENDOR_TORCH"}
    if value is not None:
        env["UNSLOTH_SECOND_VENDOR_TORCH"] = value
    out = subprocess.run(["sh", "-c", script], env = env, capture_output = True, text = True)
    assert out.stdout.split() == [*expected.split(), "ALIVE"], out
