# SPDX-License-Identifier: AGPL-3.0-only
"""Register Studio GGUF exports the Hexagon NPU runs natively in GenieX's model cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

HEXAGON_NATIVE_QUANTS = (
    "Q4_0",
    "Q4_1",
    "Q8_0",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
    "IQ4_NL",
    "MXFP4",
)
_QUANT_TAG_RE = re.compile(
    r"(?:^|[-_.])(BF16|F16|F32|Q8_0|Q6_K|Q5_K_[SML]|Q4_K_[SML]|Q4_1|Q4_0|Q3_K_[SML]|Q2_K_S|Q2_K|IQ4_XS|IQ4_NL|IQ3_XXS|IQ3_XS|IQ3_[SM]|IQ2_XXS|IQ2_XS|IQ2_[SM]|IQ1_XXS|IQ1_XS|IQ1_[SM]|MXFP4)(?:[-_.]|$)",
    re.IGNORECASE,
)


def resolve_studio_exports() -> Path:
    for env_key in ("UNSLOTH_STUDIO_HOME", "STUDIO_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(os.path.expanduser(val)) / "exports"
    unsloth_home = os.environ.get("UNSLOTH_HOME", "").strip()
    if unsloth_home:
        return Path(os.path.expanduser(unsloth_home)) / "studio" / "exports"
    return Path.home() / ".unsloth" / "studio" / "exports"


def detect_quant_from_filename(path: Path) -> Optional[str]:
    m = _QUANT_TAG_RE.search(path.stem)
    return m.group(1).upper() if m else None


def detect_quant_from_gguf(path: Path) -> Optional[str]:
    tag = detect_quant_from_filename(path)
    if tag:
        return tag
    try:
        import gguf  # type: ignore

        reader = gguf.GGUFReader(str(path))
        field = reader.get_field("general.file_type")
        if field is not None:
            ftype = int(field.parts[field.data[0]])
            name = gguf.LlamaFileType(ftype).name
            return name.replace("MOSTLY_", "").upper()
    except Exception:
        pass
    return None


def derive_repo_name(source_path: Path) -> str:
    parent_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", source_path.parent.name).strip("-") or "model"
    stem_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", source_path.stem).strip("-")
    slug = (
        parent_slug
        if parent_slug.lower() not in ("exports", "downloads", "models", ".")
        else stem_slug
    )
    digest = hashlib.sha1(os.path.normcase(str(source_path.parent)).encode("utf-8")).hexdigest()[:6]
    return f"local/{slug[:48]}-{digest}"


def _link(src: Path, dst: Path) -> None:
    """Hardlink src to dst; never copies, so a cache on another volume is skipped."""
    dst.parent.mkdir(parents = True, exist_ok = True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    os.link(src, dst)


def register_in_geniex(gguf_path: Path, repo_name: str, precision: str, geniex_cache: Path) -> Path:
    """Hardlink gguf_path into the GenieX cache and record it in that model's geniex.json."""
    parts = [p for p in repo_name.strip().replace("\\", "/").split("/") if p]
    if len(parts) == 1:
        parts = ["local", parts[0]]
    model_dir = geniex_cache / "models" / Path(*parts)
    model_dir.mkdir(parents = True, exist_ok = True)

    dest_gguf = model_dir / gguf_path.name
    _link(gguf_path, dest_gguf)
    size_bytes = dest_gguf.stat().st_size
    prec_key = precision.strip().upper()
    manifest_path = model_dir / "geniex.json"

    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding = "utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = {}

    before = json.loads(json.dumps(manifest))
    model_file = manifest.get("ModelFile")
    if not isinstance(model_file, dict):
        model_file = {}
    model_file[prec_key] = {
        "Name": dest_gguf.name,
        "Downloaded": True,
        "Size": size_bytes,
    }

    manifest["Name"] = "/".join(parts)
    manifest["ModelName"] = manifest.get("ModelName") or parts[-1].removesuffix("-GGUF")
    manifest["ModelType"] = manifest.get("ModelType") or "llm"
    manifest["PluginId"] = "llama_cpp"
    manifest["ModelFile"] = model_file
    manifest.setdefault("MMProjFile", {"Name": "", "Downloaded": False, "Size": 0})
    manifest.setdefault("TokenizerFile", {"Name": "", "Downloaded": False, "Size": 0})
    extra_files = manifest.get("ExtraFiles")
    if not isinstance(extra_files, list):
        extra_files = []

    manifest["ExtraFiles"] = extra_files
    if manifest == before:
        return manifest_path
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest), encoding = "utf-8")
    os.replace(tmp, manifest_path)
    return manifest_path


def scan_studio_exports(geniex_cache: Path) -> int:
    """Register GGUFs under Studio's exports/ in a Hexagon-native quant; returns how many."""
    exports_dir = resolve_studio_exports()
    if not exports_dir.is_dir():
        return 0
    count = 0
    for root, dirs, files in os.walk(exports_dir):
        if len(Path(root).relative_to(exports_dir).parts) >= 4:
            dirs[:] = []
        for fname in sorted(files):
            low = fname.lower()
            if not low.endswith(".gguf") or low.startswith(".") or "mmproj" in low:
                continue
            src = Path(root) / fname
            quant = detect_quant_from_gguf(src)
            if quant not in HEXAGON_NATIVE_QUANTS:
                continue
            try:
                register_in_geniex(src, derive_repo_name(src), quant, geniex_cache)
                count += 1
            except OSError:
                continue
    return count
