# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Strata: GGUF models from the families it ships an engine for, on NVIDIA and AMD GPUs."""

from __future__ import annotations

import sys
from pathlib import Path

from .engine_specs import Command, Launch, ServerEngine, register

_RELEASES = "https://github.com/Niko1221/Strata/releases/download"
_FETCH = """
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout = 120) as response:
    open(sys.argv[2], "wb").write(response.read())
print("Downloaded the Strata installer")
"""


def _homes(env_path: Path) -> dict:
    """Strata keeps its Terminal, engines and run state under these; all inside this install."""
    return {
        "STRATA_DATA_DIR": str(env_path / "share" / "strata"),
        "STRATA_BIN_DIR": str(env_path / "bin"),
        "XDG_DATA_HOME": str(env_path / "share"),
        "XDG_CONFIG_HOME": str(env_path / "config"),
        "XDG_STATE_HOME": str(env_path / "state"),
        "XDG_CACHE_HOME": str(env_path / "cache"),
    }


class Strata(ServerEngine):
    id = "strata"
    name = "Strata"
    version = "0.2.23"
    formats = ("gguf",)
    gpu_platforms = ("cuda", "rocm")
    exact_token_count = True
    fingerprint = ("/health", lambda body: body.get("service") == "strata")

    def install(self, env_path, run, progress):
        feed = f"{_RELEASES}/v{self.version}"
        installer = env_path / "install.sh"
        progress("downloading", "Downloading Strata")
        run([sys.executable, "-I", "-c", _FETCH, f"{feed}/install.sh", installer])
        progress("installing", "Installing Strata")
        # The installer checks the download's checksum and the release's signature itself.
        run(["sh", installer], env = {**_homes(env_path), "STRATA_FEED": feed})

    def command(self, launch: Launch) -> Command:
        return Command(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name("strata_server.py"),
                launch.env_path / "bin" / "strata",
                "--model-path",
                launch.model_path,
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
            env = {**_homes(launch.env_path), "STRATA_API_KEY": launch.key},
        )

    def ready(self, health, get) -> bool:
        return (
            isinstance(health, dict) and health.get("status") == "ok" and bool(health.get("loaded"))
        )

    def count_tokens(self, post, model, body) -> int:
        # Strata counts through its Anthropic-shaped endpoint, where the system prompt is a field.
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
