# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TabbyAPI, the ExLlamaV3 server: EXL3 and full-precision checkpoints on NVIDIA GPUs."""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import Optional

from .engine_specs import Command, Launch, ServerEngine, register

_REPOSITORY = "https://github.com/theroyallab/tabbyAPI"
# The commit pins exllamav3's wheels through its pyproject.toml.
_FETCH = """
import io, sys, tarfile, urllib.request
url, target = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(url, timeout = 120) as response:
    archive = tarfile.open(fileobj = io.BytesIO(response.read()), mode = "r:gz")
root = archive.getnames()[0].split("/")[0]
archive.extractall(target, filter = "data")
import os
os.rename(os.path.join(target, root), os.path.join(target, "src"))
print("Downloaded TabbyAPI source")
"""
_ARCH_STRING = re.compile(r'^\s+arch_string\s*=\s*"(\w+)"', re.M)


class TabbyAPI(ServerEngine):
    id = "tabbyapi"
    name = "ExLlamaV3"
    version = "5c1dcef"
    commit = "5c1dcef04a1049481a7f1aad4b27a51f396f51f1"
    # The exllamav3 that this commit's pyproject.toml installs.
    exllamav3 = "1.7.2"
    formats = ("exl3", "safetensors")
    systems = ("Linux", "Windows")
    exact_token_count = True
    fingerprint = (
        "/health",
        lambda body: body.get("status") in ("healthy", "unhealthy") and "issues" in body,
    )

    def accepts_hub_repo(
        self,
        repo_id,
        *,
        is_gguf = False,
        quant_method = None,
    ):
        # ExLlamaV3 loads EXL3 or plain safetensors; any other declared quant
        # method is refused at load validation, so hide those rows here (#23159).
        method = str(quant_method or "").strip().lower()
        if method and method not in ("exl3", "safetensors"):
            return False
        return None

    def _cuda_extra(self) -> str:
        """CUDA 13 wheels need driver 580; older drivers get the CUDA 12 build."""
        from .engine_install import _driver_rows

        try:
            rows = _driver_rows(None) or ()
            if rows and all(int(row[0].strip().split(".")[0]) >= 580 for row in rows):
                return "cu13"
        except (ValueError, TypeError, IndexError):
            pass
        return "cu12"

    @staticmethod
    def _python(env_path: Path) -> Path:
        return (
            env_path
            / "venv"
            / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
        )

    def install(self, env_path, run, progress):
        from .engine_install import _uv_executable, package_link_mode

        uv = _uv_executable()
        if uv is None:
            raise RuntimeError("uv is unavailable. Repair the Unsloth installation and retry.")
        progress("downloading", "Downloading ExLlamaV3")
        run(
            [
                sys.executable,
                "-I",
                "-c",
                _FETCH,
                f"{_REPOSITORY}/archive/{self.commit}.tar.gz",
                env_path,
            ]
        )
        progress("creating", "Creating the engine environment")
        run([uv, "venv", "--python", "3.12", env_path / "venv"])
        progress("installing", "Installing ExLlamaV3 and its PyTorch")
        python = self._python(env_path)
        run(
            [
                uv,
                "pip",
                "install",
                "--link-mode",
                package_link_mode(env_path),
                "--python",
                python,
                f"{env_path / 'src'}[{self._cuda_extra()}]",
            ]
        )
        progress("checking", "Checking the installed engine")
        run(
            [
                python,
                "-I",
                "-c",
                "import exllamav3, torch\n"
                "if not torch.cuda.is_available():\n"
                "    raise RuntimeError('ExLlamaV3 could not initialize CUDA with the installed driver.')\n"
                "print(torch.__version__)",
            ]
        )

    def _installed_exllamav3(self) -> Optional[tuple[str, Path]]:
        from importlib import metadata
        from .engine_install import installed

        info = installed(self.id)
        if not info or info.get("host") == "wsl":
            return None
        venv = Path(info["path"]) / "venv"
        for site in (*venv.glob("Lib/site-packages"), *venv.glob("lib/python*/site-packages")):
            for dist in metadata.distributions(name = "exllamav3", path = [str(site)]):
                return dist.version, site / "exllamav3"
        return None

    def check_config(self, config: dict) -> None:
        # exllamav3 asserts "Unknown architecture" at startup; it never checks the quant's version.
        architectures = config.get("architectures")
        if not (isinstance(architectures, list) and len(architectures) == 1):
            return
        found = self._installed_exllamav3()
        if found is None:
            return
        from packaging.version import InvalidVersion, Version

        version, package = found
        try:
            if Version(version).release >= Version(self.exllamav3).release:
                return
        except InvalidVersion:
            return
        known = set()
        for source in (package / "architecture").glob("*.py"):
            try:
                known.update(_ARCH_STRING.findall(source.read_text(encoding = "utf-8")))
            except (OSError, UnicodeDecodeError):
                return
        if not known or architectures[0] in known:
            return
        raise ValueError(
            f"The installed ExLlamaV3 engine has exllamav3 {Version(version).public}, which does not "
            f"support this model's architecture ({architectures[0]}). Update ExLlamaV3 in Settings "
            f"(it brings exllamav3 {self.exllamav3}), then load the model again."
        )

    def command(self, launch: Launch) -> Command:
        source = launch.env_path / "src"
        model = Path(launch.model_path)
        windows = platform.system() == "Windows"
        for name in ("templates", "sampler_overrides"):
            if not (source / name).is_dir():
                continue
            if windows:
                shutil.copytree(source / name, launch.workdir / name)
            else:
                os.symlink(source / name, launch.workdir / name)
        tokens = launch.workdir / "api_tokens.yml"
        tokens.touch(mode = 0o600)
        tokens.write_text(f"api_key: {launch.key}\nadmin_key: {launch.key}\n", encoding = "utf-8")
        cache_size = max(256, -(-int(launch.context) // 256) * 256)
        return Command(
            [
                self._python(launch.env_path),
                source / "main.py",
                "--host",
                "127.0.0.1",
                "--port",
                launch.port,
                "--model-dir",
                model.parent,
                "--model-name",
                model.name,
                "--max-seq-len",
                launch.context,
                "--cache-size",
                cache_size,
                "--chunk-size",
                min(2048, cache_size),
                "--api-servers",
                "OAI",
                "--log-auth-keys",
                "false",
                *(["--vision", "true"] if launch.options.get("is_vision") else []),
            ],
            cwd = str(launch.workdir),
        )

    def ready(self, health, get) -> bool:
        # /health is up before the model loads; /v1/model only answers after.
        current = get("/v1/model")
        return isinstance(current, dict) and bool(current.get("id"))

    def count_tokens(self, post, model, body) -> int:
        text = body.get("messages") if body.get("messages") is not None else body.get("prompt", "")
        template_vars = dict(body.get("chat_template_kwargs") or {})
        if body.get("tools"):
            template_vars["tools"] = body["tools"]
        request = (
            {"text": text, "template_vars": template_vars} if template_vars else {"text": text}
        )
        return int(post("/v1/token/encode", request)["length"])

    def progress(self, line: str):
        lowered = line.lower()
        if "loading model" in lowered or "loading" in lowered and "modules" in lowered:
            return "loading_weights"
        return None


register(TabbyAPI())
