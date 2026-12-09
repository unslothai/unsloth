# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

from .engine_specs import Command, Launch, ServerEngine, register

_LISTENER_FILE = "listener.json"

_RELEASES = "https://github.com/Niko1221/Strata/releases/download"
# Release assets are mutable: pin the installers of `Strata.version`; each checks the rest itself.
_INSTALLER_SHA256 = {
    "install.sh": "d67f9fb21904dad2f19909452e67b79ba7f0fc93454b9447c3a02b91fc0002e4",
    "install.ps1": "231b6323ecd99b42ac645056a9c5d162b2e1610ad6d4a8956b24de996c86dde9",
}
_FETCH = """
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout = 120) as response:
    open(sys.argv[2], "wb").write(response.read())
print("Downloaded the Strata installer")
"""


def _homes(env_path: Path) -> dict:
    homes = {
        "STRATA_DATA_DIR": str(env_path / "share" / "strata"),
        "STRATA_BIN_DIR": str(env_path / "bin"),
        "XDG_DATA_HOME": str(env_path / "share"),
        "XDG_CONFIG_HOME": str(env_path / "config"),
        "XDG_STATE_HOME": str(env_path / "state"),
        "XDG_CACHE_HOME": str(env_path / "cache"),
    }
    if platform.system() == "Windows":
        # Windows Strata keeps settings.json and profiles under %APPDATA%, shared with a standalone Strata.
        homes["APPDATA"] = homes["XDG_CONFIG_HOME"]
    return homes


def qwen4_catalog_build(model, gguf_file):
    """Only the official Hub selection may be resolved through Strata's signed catalog."""
    if model != "unsloth/Qwen4-35B-A3B-GGUF":
        return None
    for build in ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS"):
        if gguf_file == f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf":
            return build
    return None


FULL_INSTALL_REQUIRED = (
    "Strata needs the full Unsloth install. In the desktop app, open "
    "Settings > General > Install type > Upgrade to full install."
)


class Strata(ServerEngine):
    id = "strata"
    name = "Strata"
    version = "0.2.28"
    systems = ("Linux", "Windows")
    formats = ("gguf",)
    gpu_platforms = ("cuda", "rocm")
    exact_token_count = True
    stop_timeout = 60.0
    fingerprint = ("/health", lambda body: body.get("service") == "strata")

    def install_reason(self) -> str | None:
        from importlib.util import find_spec

        from utils.hardware.hardware import _installed_without_torch

        if _installed_without_torch() or find_spec("torch") is None:
            return FULL_INSTALL_REQUIRED
        return None

    def install(self, env_path, run, progress):
        feed = f"{_RELEASES}/v{self.version}"
        windows = platform.system() == "Windows"
        installer = env_path / ("install.ps1" if windows else "install.sh")
        progress("downloading", "Downloading Strata")
        run([sys.executable, "-I", "-c", _FETCH, f"{feed}/{installer.name}", installer])
        digest = hashlib.sha256(installer.read_bytes()).hexdigest()
        if digest != _INSTALLER_SHA256[installer.name]:
            installer.unlink(missing_ok = True)
            raise RuntimeError(
                f"The Strata {self.version} installer does not match its pinned checksum."
            )
        progress("installing", "Installing Strata")
        argv = (
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ]
            if windows
            else ["sh"]
        )
        env = {**_homes(env_path), "STRATA_FEED": feed, "STRATA_NO_PATH": "1"}
        if windows:
            # The feed check otherwise writes under %LOCALAPPDATA%\Strata.
            env["STRATA_COMPONENTS_DIR"] = str(env_path / "components")
            env["STRATA_RUNTIME_DIR"] = str(env_path / "runtime")
        run([*argv, installer], env = env)

    def command(self, launch: Launch) -> Command:
        windows = platform.system() == "Windows"
        env = _homes(launch.env_path)
        cli = [launch.env_path / "bin" / "strata"]
        if windows:
            from utils.child_stdio import utf8_child_env

            # The CLI inherits redirected stdout and prints Unicode, even in plain launch mode.
            env = utf8_child_env(env)
            current = Path(env["STRATA_DATA_DIR"]) / "terminal" / "current"
            pointer = current / "current.txt"
            if pointer.is_file():
                current = Path(pointer.read_text(encoding = "utf-8", errors = "replace").strip())
            cli = [current / "python" / "python.exe", current / "strata.py"]
            env["STRATA_COMPONENTS_DIR"] = str(launch.env_path / "components")
            # Scope launch --stop to this load, including when another terminal is serving.
            env["LOCALAPPDATA"] = str(launch.workdir)
            from .strata_native_server import LISTENER_ENV

            env[LISTENER_ENV] = str(launch.workdir / _LISTENER_FILE)
        build = qwen4_catalog_build(launch.served_name, launch.options.get("gguf_file"))
        model_args = (
            ["--family", "qwen4-35b-a3b", "--model", build]
            if build and not launch.model_path
            else ["--model-path", launch.model_path]
        )
        return Command(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name(
                    "strata_native_server.py" if windows else "strata_server.py"
                ),
                *cli,
                *(["--", "--data-dir", launch.env_path / "models"] if windows else []),
                "--feed",
                f"{_RELEASES}/v{self.version}/strata-feed.json",
                *model_args,
                "--context",
                launch.context,
                "--port",
                launch.port,
                "--gpu",
                ",".join(str(gpu) for gpu in launch.gpu_ids),
                "--access",
                "local",
                "--tune",
                "skip",
                "--api-key-env",
                "STRATA_API_KEY",
                "--yes",
                "--no-tui",
            ],
            env = {**env, "STRATA_API_KEY": launch.key},
        )

    def owns_listener(self, workdir, port) -> bool:
        import psutil

        from .strata_native_server import listens
        try:
            record = json.loads((workdir / _LISTENER_FILE).read_text(encoding = "utf-8"))
            process = psutil.Process(int(record["pid"]))
            # A reused pid has another creation time.
            if process.create_time() != record["created"]:
                return False
            return listens(process, port)
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            return False

    def ready(self, health, get) -> bool:
        return (
            isinstance(health, dict) and health.get("status") == "ok" and bool(health.get("loaded"))
        )

    def count_tokens(self, post, model, body) -> int:
        # Strata's Anthropic-shaped endpoint takes the system prompt as a field.
        messages = body.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": body.get("prompt", "")}]
        system = "\n\n".join(
            m["content"]
            for m in messages
            if m.get("role") == "system" and isinstance(m.get("content"), str)
        )
        request = {"model": model, "messages": [m for m in messages if m.get("role") != "system"]}
        if system:
            request["system"] = system
        if body.get("tools"):
            request["tools"] = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "input_schema": tool["function"].get("parameters") or {"type": "object"},
                }
                for tool in body["tools"]
                if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
            ]
        return int(post("/v1/messages/count_tokens", request)["input_tokens"])


register(Strata())
