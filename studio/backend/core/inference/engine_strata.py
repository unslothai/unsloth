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
    return {
        "STRATA_DATA_DIR": str(env_path / "share" / "strata"),
        "STRATA_BIN_DIR": str(env_path / "bin"),
        "XDG_DATA_HOME": str(env_path / "share"),
        "XDG_CONFIG_HOME": str(env_path / "config"),
        "XDG_STATE_HOME": str(env_path / "state"),
        "XDG_CACHE_HOME": str(env_path / "cache"),
    }


# Byte counts from the pinned Strata qwen4_family catalog. A plausible filename
# alone is insufficient: an interrupted download can still have its final name.
_QWEN4_FIRST_SHARD_BYTES = {
    "UD-Q4_K_XL": 24_719_106_144,
    "UD-IQ4_XS": 20_516_282_464,
    "UD-IQ3_XXS": 17_214_963_808,
}
_QWEN4_SECOND_SHARD_BYTES = 11_520_258_240


def qwen4_catalog_build(model, gguf_file):
    """Only the official Hub selection may be resolved through Strata's signed catalog."""
    if model != "unsloth/Qwen4-35B-A3B-GGUF":
        return None
    for build in _QWEN4_FIRST_SHARD_BYTES:
        if gguf_file == f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf":
            return build
    return None


def cached_qwen4_shard(model, gguf_file, build, hub_cache):
    from hub.utils.gguf import iter_hf_cache_snapshots
    from hub.utils.gguf_sources import cached_gguf_source_partial

    # The request's cache can be on a different drive or scoped to an account.
    # Never combine snapshots, or consult another account's model folders.
    for snapshot in iter_hf_cache_snapshots(model, root = hub_cache):
        first = snapshot / gguf_file
        second = first.with_name(first.name.replace("-00001-of-", "-00002-of-"))
        try:
            if (
                first.stat().st_size == _QWEN4_FIRST_SHARD_BYTES[build]
                and second.stat().st_size == _QWEN4_SECOND_SHARD_BYTES
                and not cached_gguf_source_partial(model, build, snapshot)
            ):
                return first
        except OSError:
            continue
    return None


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
        gguf_file = launch.options.get("gguf_file")
        build = qwen4_catalog_build(launch.served_name, gguf_file)
        if build and not launch.model_path:
            model_args = ["--family", "qwen4-35b-a3b", "--model", build]
            if launch.hub_cache is not None:
                shard = cached_qwen4_shard(launch.served_name, gguf_file, build, launch.hub_cache)
                if shard is not None:
                    # The generic GGUF importer cannot infer every Qwen4 build.
                    # Keep the signed catalog identity and point setup at its own shards.
                    model_args.extend(["--model-path", str(shard.parent)])
        else:
            model_args = ["--model-path", launch.model_path]
        return Command(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name(
                    "strata_native_server.py" if windows else "strata_server.py"
                ),
                *cli,
                *(["--"] if windows else []),
                *(
                    ["--data-dir", launch.model_data_dir or launch.env_path / "models"]
                    if windows or launch.model_data_dir else []
                ),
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
