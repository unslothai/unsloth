# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Optional

from pydantic import AfterValidator


@dataclass
class Launch:
    env_path: Path
    model_path: str
    served_name: str
    port: int
    key: str
    context: int
    gpu_ids: list
    workdir: Path
    options: dict = field(default_factory = dict)
    hub_cache: Optional[Path] = None
    model_data_dir: Optional[Path] = None
    cancelled: Optional[Callable[[], bool]] = None


@dataclass
class Command:
    argv: list
    env: dict = field(default_factory = dict)
    cwd: Optional[str] = None


# Written last, so an interrupted install never has it.
INSTALLED_MARKER = ".unsloth-engine"


class ServerEngine:
    id = ""
    name = ""
    # False: the user runs this engine; Studio never installs or loads it.
    managed = True
    version = ""
    formats: tuple = ()
    systems: tuple = ("Linux",)
    gpu_platforms: tuple = ("cuda",)
    health_path = "/health"
    stop_timeout = 5.0
    exact_token_count = False
    fingerprint: tuple = ()
    # Request fields a strict server rejects.
    body_omit: tuple = ()
    prompt_progress = False
    # The engine sets its own CUDA/HIP_VISIBLE_DEVICES from card numbers, so Studio sets no mask.
    sets_device_mask = False
    picks_context = False

    def digest(self) -> str:
        return hashlib.sha256(f"{self.id}:{self.version}".encode()).hexdigest()

    def support_reason(self, gpu_platform: str) -> Optional[str]:
        if platform.system() not in self.systems or platform.machine() not in ("x86_64", "AMD64"):
            return f"{self.name} runs on {' and '.join(self.systems)} x86_64."
        if gpu_platform not in self.gpu_platforms:
            vendor = "NVIDIA" if self.gpu_platforms == ("cuda",) else "NVIDIA or AMD"
            return f"{self.name} requires a supported {vendor} GPU."
        return None

    def install_reason(self) -> Optional[str]:
        return None

    def install(
        self, env_path: Path, run: Callable[..., str], progress: Callable[..., None]
    ) -> None:
        raise NotImplementedError

    def accepts_hub_repo(
        self,
        repo_id: str,
        *,
        is_gguf: bool = False,
        quant_method: Optional[str] = None,
    ) -> Optional[bool]:
        """Cheap Hub-row verdict for the Discover engine facet (#23159).

        True/False when the engine can tell from repo id + format hints alone,
        None when it cannot (the row stays unfiltered). The decision lives here,
        next to formats/check_model, so it tracks the pinned engine release.
        """
        return None

    def check_model(self, model_dir: Optional[Path], config: Any) -> None:
        """Raise ValueError for a model this engine cannot load; nothing is unloaded before this."""

    def check_config(self, config: dict) -> None:
        """Raise ValueError when the installed engine cannot read this config.json; nothing is unloaded before this."""

    def command(self, launch: Launch) -> Command:
        raise NotImplementedError

    def ready(self, health: Any, get: Callable[[str], Any]) -> bool:
        return True

    def served_context(self, health: Any, get: Callable[[str], Any]) -> int:
        return 0

    def owns_listener(self, workdir: Path, port: int) -> bool:
        """True when this load's launcher recorded the process listening on port (it outlived the launcher)."""
        return False

    def count_tokens(self, post: Callable[[str, dict], Any], model: str, body: dict) -> int:
        raise RuntimeError("Exact prompt token counting is unavailable for this engine.")

    def progress(self, line: str) -> Optional[str]:
        lowered = line.lower()
        if "loading" in lowered:
            return "loading_weights"
        return None

    def download(self, line: str) -> Optional[tuple]:
        """(bytes done, bytes total) when the line reports a download the engine runs itself."""
        return None


def model_format(model_dir: Optional[Path], model_path: str = "") -> Optional[str]:
    if model_path.lower().endswith(".gguf"):
        return "gguf"
    if model_dir is None:
        return None
    if model_dir.is_file():
        return "gguf" if model_dir.suffix.lower() == ".gguf" else None
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        config = None
    if isinstance(config, dict):
        quant = config.get("quantization_config")
        if isinstance(quant, dict) and quant.get("quant_method") == "exl3":
            return "exl3"
        return "safetensors"
    if any(model_dir.glob("*.gguf")):
        return "gguf"
    return None


SERVER_ENGINES: dict[str, ServerEngine] = {}
STACK_ENGINES = ("vllm", "sglang")


def is_managed_engine(name: Any) -> bool:
    return isinstance(name, str) and (name in STACK_ENGINES or name in managed_server_engines())


def managed_server_engines() -> dict:
    return {name: engine for name, engine in SERVER_ENGINES.items() if engine.managed}


def managed_engine_ids() -> tuple:
    return (*STACK_ENGINES, *managed_server_engines())


def checked_engine(name: Any, *, allow_auto: bool = True) -> str:
    if (allow_auto and name == "auto") or is_managed_engine(name):
        return name
    raise ValueError("Unknown inference engine")


EngineChoice = Annotated[str, AfterValidator(checked_engine)]
EngineName = Annotated[str, AfterValidator(lambda name: checked_engine(name, allow_auto = False))]


def register(engine: ServerEngine) -> ServerEngine:
    SERVER_ENGINES[engine.id] = engine
    return engine


def server_engine(name: Any) -> Optional[ServerEngine]:
    return SERVER_ENGINES.get(name) if isinstance(name, str) else None


def engine_names() -> dict[str, str]:
    return {engine.id: engine.name for engine in SERVER_ENGINES.values()}


def identify(probe: Callable[[str], Any]) -> Optional[ServerEngine]:
    seen: dict[str, Any] = {}
    for engine in SERVER_ENGINES.values():
        if not engine.fingerprint:
            continue
        path, matches = engine.fingerprint
        if path not in seen:
            seen[path] = probe(path)
        body = seen[path]
        try:
            if body is not None and matches(body):
                return engine
        except Exception:
            continue
    return None


from . import engine_maya, engine_strata, engine_tabbyapi  # noqa: E402,F401
