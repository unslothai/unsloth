# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

DRAFTER_MANIFEST = "drafter.json"
EAGLE3_DIRNAME = "eagle3"
DSPARK_DIRNAME = "dspark"
_STRATEGIES = ("mtp", "eagle3", "dspark")
_DRAFTER_DIRS = {"eagle3": EAGLE3_DIRNAME, "dspark": DSPARK_DIRNAME}


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding = "utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _hub_adapter_snapshot(
    repo_id: str,
    token = None,
    revision = None,
    local_files_only = False,
) -> Optional[str]:
    if os.path.isabs(repo_id) or repo_id.count("/") != 1:
        return None
    kwargs = {"token": token}
    if revision:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id, DRAFTER_MANIFEST, **kwargs)
        for name in ("adapter_config.json", "mtp_head.safetensors"):
            try:
                hf_hub_download(repo_id, name, **kwargs)
            except Exception:
                pass
        return os.path.dirname(path)
    except Exception:
        return None


def training_manifest(
    checkpoint_dir: Optional[str],
    token = None,
    revision = None,
    local_files_only = False,
) -> Optional[dict]:
    """token is the credential the checkpoint was loaded with, for a private Hub adapter."""
    if checkpoint_dir and not os.path.isdir(checkpoint_dir):
        checkpoint_dir = _hub_adapter_snapshot(checkpoint_dir, token, revision, local_files_only)
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return None
    manifest = _read_json(os.path.join(checkpoint_dir, DRAFTER_MANIFEST))
    if not manifest or manifest.get("strategy") not in _STRATEGIES:
        return None
    folder = _DRAFTER_DIRS.get(manifest["strategy"])
    if folder and not os.path.isfile(os.path.join(checkpoint_dir, folder, "config.json")):
        return None
    if manifest["strategy"] == "mtp" and not (
        os.path.isfile(os.path.join(checkpoint_dir, "mtp_head.safetensors"))
        or not os.path.isfile(os.path.join(checkpoint_dir, "adapter_config.json"))
    ):
        return None
    return manifest


def _engines(manifest: dict) -> dict:
    # Manifests from before per-engine support was recorded meant both.
    engines = manifest.get("engines")
    if not isinstance(engines, dict):
        return {"vllm": True, "llama_cpp": True}
    return {"vllm": bool(engines.get("vllm")), "llama_cpp": bool(engines.get("llama_cpp"))}


def clear_stale(directory: str, ggufs: Optional[list[str]] = None) -> None:
    info = _read_json(os.path.join(directory, DRAFTER_MANIFEST))
    if not info or info.get("strategy") not in _STRATEGIES:
        return
    listed = info.get("ggufs") or []
    if ggufs is not None and listed and not set(listed) & {os.path.basename(g) for g in ggufs}:
        return  # describes other GGUFs in this folder
    for name in info.get("files") or []:
        path = os.path.join(directory, os.path.basename(name))
        if os.path.basename(name) in (EAGLE3_DIRNAME, DSPARK_DIRNAME) and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors = True)
        elif name.lower().endswith(".gguf") and os.path.isfile(path):
            os.remove(path)
    os.remove(os.path.join(directory, DRAFTER_MANIFEST))


def _vllm_command(target: str, spec: dict, hub: bool) -> str:
    """vLLM loads a speculative model only from a repo id or local path, so a Hub subfolder is downloaded first."""
    prefix = ""
    if hub and spec["method"] == "eagle3":
        local = target.rstrip("/").split("/")[-1] or "model"
        prefix = f"hf download {shlex.quote(target)} --local-dir {shlex.quote(local)} && "
        target, spec = local, dict(spec, model = f"{local}/{EAGLE3_DIRNAME}")
    return f"{prefix}vllm serve {shlex.quote(target)} --speculative-config " + shlex.quote(
        json.dumps(spec, separators = (",", ":"))
    )


def _steps(manifest: dict) -> int:
    try:
        return max(1, int(manifest.get("draft_steps") or 3))
    except (TypeError, ValueError):
        return 3


def _write(directory: str, info: dict) -> None:
    path = os.path.join(directory, DRAFTER_MANIFEST)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump(info, f, indent = 1)
    os.replace(tmp, path)


def _set_verifier(eagle_dir: str, verifier: str) -> None:
    config_path = os.path.join(eagle_dir, "config.json")
    config = _read_json(config_path)
    if config is None:
        raise RuntimeError(f"{config_path} is not a readable EAGLE-3 config")
    spec = config.setdefault("speculators_config", {})
    spec.setdefault("verifier", {})["name_or_path"] = verifier
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2)


def _copy_drafter_dir(checkpoint_dir: str, final_dir: str, name: str) -> str:
    dest = os.path.join(final_dir, name)
    source = os.path.join(checkpoint_dir, name)
    # An export into the training folder itself must not delete the only copy.
    if not (os.path.isdir(dest) and os.path.samefile(source, dest)):
        shutil.rmtree(dest, ignore_errors = True)
        shutil.copytree(source, dest)
    return dest


def package_merged(
    checkpoint_dir: Optional[str],
    final_dir: str,
    *,
    verifier: Optional[str] = None,
    allow_mtp: bool = True,
    token = None,
    revision = None,
    local_files_only = False,
) -> Optional[dict]:
    """verifier is the Hub repo on push, else base id; allow_mtp is False for compressed-tensors and torchao."""
    manifest = training_manifest(checkpoint_dir, token, revision, local_files_only)
    if manifest is None or (manifest["strategy"] == "mtp" and not allow_mtp):
        clear_stale(final_dir)
        return None
    strategy, steps = manifest["strategy"], _steps(manifest)
    engines = _engines(manifest)
    hub = verifier is not None
    verifier = verifier or manifest.get("base_model") or ""
    target = verifier if hub else os.path.abspath(final_dir)
    spec = None
    if strategy == "mtp":
        spec = {"method": "mtp", "num_speculative_tokens": steps}
        files: list[str] = []
    elif strategy == "dspark":
        # Only llama.cpp can use DSpark: vLLM has no DSpark proposer.
        _copy_drafter_dir(checkpoint_dir, final_dir, DSPARK_DIRNAME)
        files = [DSPARK_DIRNAME]
        engines = {"vllm": False, "llama_cpp": engines["llama_cpp"]}
    else:
        dest = _copy_drafter_dir(checkpoint_dir, final_dir, EAGLE3_DIRNAME)
        _set_verifier(dest, verifier)
        spec = {
            "method": "eagle3",
            "model": os.path.join(target, EAGLE3_DIRNAME),
            "num_speculative_tokens": steps,
        }
        files = [EAGLE3_DIRNAME]
    info = {
        "strategy": strategy,
        "files": files,
        "engines": engines,
        "vllm_command": _vllm_command(target, spec, hub) if engines["vllm"] and spec else None,
        "llama_cpp_args": None,
        "base_model": manifest.get("base_model"),
        "verifier": verifier if strategy == "eagle3" else None,
        "draft_steps": steps,
        "metrics": manifest.get("metrics") or {},
    }
    _write(final_dir, info)
    return info


def eagle3_gguf_name(ggufs: list[str]) -> str:
    stem = os.path.basename(ggufs[0]).split(".")[0] if ggufs else ""
    # The eagle3- prefix makes Studio's model pickers treat it as a drafter, not a model.
    return f"eagle3-{stem or 'model'}-F16.gguf"


def dspark_gguf_name(ggufs: list[str]) -> str:
    """No quant in the name, so detect_dspark_file pairs it with every <model>.<quant>.gguf."""
    stem = os.path.basename(ggufs[0]).split(".")[0] if ggufs else ""
    try:
        from utils.gguf_names import GGUF_QUANT_RE
        stem = re.sub(rf"-(?:{GGUF_QUANT_RE.pattern})$", "", stem, flags = re.IGNORECASE)
    except Exception:
        pass
    return f"dspark-{stem or 'model'}-F16.gguf"


def convert_dspark_to_gguf(
    drafter_dir: str,
    target_dir: str,
    out_path: str,
    outtype = "f16",
) -> str:
    import subprocess
    import sys

    from unsloth_zoo.speculative.eagle3 import _converter_path
    from utils.child_stdio import utf8_child_env

    cmd = [
        sys.executable,
        _converter_path(),
        str(drafter_dir),
        "--target-model-dir",
        str(target_dir),
        "--outtype",
        outtype,
        "--outfile",
        str(out_path),
    ]
    # Without PYTHONIOENCODING the converter dies printing non-ASCII tensor names (ANSI codepage or C locale).
    result = subprocess.run(
        cmd,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = utf8_child_env(),
    )
    if result.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError(
            f"DSpark GGUF conversion failed:\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}"
        )
    return out_path


def package_gguf(
    checkpoint_dir: Optional[str],
    merged_dir: Optional[str],
    gguf_dir: str,
    ggufs: list[str],
    token = None,
    revision = None,
    local_files_only = False,
) -> tuple[Optional[dict], list[str]]:
    manifest = training_manifest(checkpoint_dir, token, revision, local_files_only)
    engines = _engines(manifest) if manifest else {}
    if manifest is None or not engines["llama_cpp"]:
        clear_stale(gguf_dir, ggufs)
        return None, []
    strategy, steps = manifest["strategy"], _steps(manifest)
    extra: list[str] = []
    names = [os.path.basename(g) for g in ggufs]
    if strategy == "mtp":
        args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(steps)]
    elif strategy == "dspark":
        if not merged_dir or not os.path.isfile(os.path.join(merged_dir, "config.json")):
            raise RuntimeError(
                "the merged target checkpoint needed to convert the DSpark drafter is missing"
            )
        out = os.path.join(gguf_dir, dspark_gguf_name(ggufs))
        convert_dspark_to_gguf(
            os.path.join(checkpoint_dir, DSPARK_DIRNAME), merged_dir, out, outtype = "f16"
        )
        if not os.path.isfile(out):
            raise RuntimeError("DSpark drafter conversion wrote no GGUF")
        extra.append(out)
        args = [
            "--model-draft",
            os.path.basename(out),
            "--spec-type",
            "draft-dspark",
            "--spec-draft-n-max",
            str(steps),
        ]
    else:
        if not merged_dir or not os.path.isfile(os.path.join(merged_dir, "config.json")):
            raise RuntimeError(
                "the merged target checkpoint needed to convert the EAGLE-3 drafter is missing"
            )
        from unsloth_zoo.speculative import convert_eagle3_to_gguf

        out = os.path.join(gguf_dir, eagle3_gguf_name(ggufs))
        convert_eagle3_to_gguf(
            os.path.join(checkpoint_dir, EAGLE3_DIRNAME), merged_dir, out, outtype = "f16"
        )
        if not os.path.isfile(out):
            raise RuntimeError("EAGLE-3 drafter conversion wrote no GGUF")
        extra.append(out)
        args = [
            "--model-draft",
            os.path.basename(out),
            "--spec-type",
            "draft-eagle3",
            "--spec-draft-n-max",
            str(steps),
        ]
    info = {
        "strategy": strategy,
        "files": [os.path.basename(f) for f in extra],
        "ggufs": names,
        "engines": engines,
        "mtp_trained": strategy == "mtp",
        "vllm_command": None,
        "llama_cpp_args": args,
        "base_model": manifest.get("base_model"),
        "draft_steps": steps,
        "metrics": manifest.get("metrics") or {},
    }
    _write(gguf_dir, info)
    extra.append(os.path.join(gguf_dir, DRAFTER_MANIFEST))
    return info, extra


def package_lora(
    checkpoint_dir: Optional[str],
    adapter_dir: str,
    head_saved: Optional[bool] = None,
    token = None,
    revision = None,
    local_files_only = False,
) -> Optional[dict]:
    """head_saved overrides the sidecar file check, since a Hub push saves elsewhere."""
    manifest = training_manifest(checkpoint_dir, token, revision, local_files_only)
    if head_saved is None:
        head_saved = os.path.isfile(os.path.join(adapter_dir, "mtp_head.safetensors"))
    if manifest is None or manifest["strategy"] != "mtp" or not head_saved:
        clear_stale(adapter_dir)
        return None
    keep = (
        "version",
        "strategy",
        "base_model",
        "draft_steps",
        "metrics",
        "engines",
        "family",
        "llama_cpp_status",
        "vllm",
        "llama_cpp",
        "created_at",
    )
    info = {k: manifest[k] for k in keep if k in manifest}
    info["files"] = ["mtp_head.safetensors"]
    _write(adapter_dir, info)
    return info


def export_drafter_details(output_path: Optional[str]) -> Optional[dict[str, Any]]:
    """The drafter block of an export response is a frontend contract."""
    if not output_path or not os.path.isdir(output_path):
        return None
    info = _read_json(os.path.join(output_path, DRAFTER_MANIFEST))
    if not info or info.get("strategy") not in _STRATEGIES:
        return None
    return {
        "strategy": info["strategy"],
        "files": list(info.get("files") or []),
        "vllm_command": info.get("vllm_command"),
        "llama_cpp_args": info.get("llama_cpp_args"),
    }


def eagle3_sidecar_path(gguf_path: Optional[str]) -> Optional[str]:
    info = gguf_drafter_sidecar(gguf_path)
    if not info or info.get("strategy") != "eagle3":
        return None
    directory = os.path.dirname(os.path.abspath(gguf_path))
    for name in info.get("files") or []:
        path = os.path.join(directory, os.path.basename(name))
        if name.lower().endswith(".gguf") and os.path.isfile(path):
            return path
    return None


def gguf_drafter_sidecar(gguf_path: Optional[str]) -> Optional[dict]:
    if not gguf_path:
        return None
    directory = os.path.dirname(os.path.abspath(gguf_path))
    info = _read_json(os.path.join(directory, DRAFTER_MANIFEST))
    if not info or info.get("strategy") not in _STRATEGIES:
        return None
    ggufs = info.get("ggufs") or []
    if ggufs and os.path.basename(gguf_path) not in ggufs:
        return None
    return info
