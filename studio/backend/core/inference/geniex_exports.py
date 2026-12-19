# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

# Not "local": "local-" ids are the AMD Q4NX exports in npu_backend.
EXPORT_OWNER = "studio-export"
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
    r"(?:^|[-_.])(BF16|F16|F32|Q8_0|Q6_K|Q5_K_[SML]|Q4_K_XL|Q4_K_[SML]|Q4_1|Q4_0|Q3_K_[SML]|Q2_K_S|Q2_K|IQ4_XS|IQ4_NL|IQ3_XXS|IQ3_XS|IQ3_[SM]|IQ2_XXS|IQ2_XS|IQ2_[SM]|IQ1_XXS|IQ1_XS|IQ1_[SM]|MXFP4)(?=[-_.]|$)",
    re.IGNORECASE,
)


def is_text_gguf(path: Path) -> bool:
    """Reject known companion files, split shards and two-pass exports by name."""
    name = path.name.lower()
    return (
        name.endswith(".gguf")
        and not name.startswith((".", "eagle3-", "mtp-"))
        and "mmproj" not in name
        and not re.search(r"-\d{5}-of-\d{5}\.gguf$", name)
        and not ("moon-beam-" in name and re.search(r"[-_.](mtp|loop)[-_.]", name))
    )


@lru_cache(maxsize = 32)
def _single_pass_index(path: Path, size: int, modified: int) -> bool:
    # A changed size or timestamp invalidates the result. Keep no open memory maps.
    import gguf
    tensors = gguf.GGUFReader(str(path)).tensors
    return bool(tensors) and all(
        not t.name.startswith("loop.")
        and ".loop_" not in t.name
        and t.data_offset + t.n_bytes <= size
        for t in tensors
    )


def valid_text_export(path: Path) -> bool:
    if not is_text_gguf(path):
        return False
    if "moon-beam-" not in path.name.lower():
        return True
    try:
        stat = path.stat()
        return _single_pass_index(path, stat.st_size, stat.st_mtime_ns)
    except Exception:
        # Truncated files and unsupported formats must never become cached models.
        logging.getLogger(__name__).debug("Cannot validate GGUF %s", path, exc_info = True)
        return False


def can_register_quant(path: Path, quant: Optional[str]) -> bool:
    # These mixed MoE files may use host kernels for some tensors. They
    # should not be advertised as native Hexagon quantization formats.
    return quant in HEXAGON_NATIVE_QUANTS or (
        "moon-beam-" in path.name.lower() and quant in ("IQ4_XS", "IQ1_S", "IQ2_M", "Q4_K_XL")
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
    tags = _QUANT_TAG_RE.findall(path.stem)
    return tags[-1].upper() if tags else None


def detect_quant_from_gguf(path: Path) -> Optional[str]:
    tag = detect_quant_from_filename(path)
    if tag:
        return tag
    try:
        import gguf  # type: ignore

        reader = gguf.GGUFReader(str(path))
        field = reader.get_field("general.file_type")
        if field is not None:
            ftype = int(field.parts[field.data[0]][0])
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
    return f"{EXPORT_OWNER}/{slug[:48]}-{digest}"


def _export_repo(cache: Path, src: Path, quant: str) -> str:
    # Keep an existing slot only when its manifest identifies this exact file.
    # New ids are independent of scan order, sibling files and deleted manifests.
    repo = derive_repo_name(src)
    manifest = cache / "models" / repo / "geniex.json"
    try:
        files = json.loads(manifest.read_text(encoding = "utf-8"))["ModelFile"]
        if os.path.normcase(files[quant]["Name"]) == os.path.normcase(src.name):
            return repo
    except (OSError, ValueError, TypeError, KeyError):
        pass
    digest = hashlib.sha256(os.path.normcase(src.name).encode("utf-8")).hexdigest()[:10]
    return f"{repo}-{digest}"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents = True, exist_ok = True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        # A failed cross-volume link must not remove the previously registered model.
        tmp = dst.with_name(f".{uuid.uuid4().hex}.link")
        os.link(src, tmp)
        try:
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok = True)
        return
    os.link(src, dst)


def register_in_geniex(gguf_path: Path, repo_name: str, precision: str, geniex_cache: Path) -> Path:
    parts = [p for p in repo_name.strip().replace("\\", "/").split("/") if p]
    if len(parts) == 1:
        parts = [EXPORT_OWNER, parts[0]]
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


def pull_text_gguf(cache: Path, row: dict[str, Any], progress: Callable[[int], None]) -> None:
    """Pin both revision and file. GenieX's precision filter can match multiple weights."""
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    repo, _, quant = row["checkpoint"].partition(":")
    filename = row["text_gguf"]
    revision = row["revision"]
    if (
        not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", repo)
        or not re.fullmatch(r"[\w-][\w.-]*\.gguf", filename)
        or not re.fullmatch("[a-f0-9]{40}", revision)
        or not is_text_gguf(Path(filename))
        or detect_quant_from_filename(Path(filename)) != quant
    ):
        raise ValueError("Invalid single-file GGUF preset.")

    class DownloadProgress(tqdm):
        def update(self, n = 1):
            result = super().update(n)
            if self.total:
                progress(min(99, int(100 * self.n / self.total)))
            return result

    # local_dir keeps the weights in the target cache, without a second Hub copy.
    destination = cache / "models" / repo
    path = Path(
        hf_hub_download(
            repo_id = repo,
            filename = filename,
            revision = revision,
            local_dir = destination,
            tqdm_class = DownloadProgress,
        )
    )
    if path.name != filename or path.stat().st_size != row["weight_bytes"]:
        raise ValueError(f"Incomplete or unexpected GGUF for {repo}.")
    register_in_geniex(path, repo, quant, cache)


def _removed_path(geniex_cache: Path) -> Path:
    return geniex_cache / "models" / EXPORT_OWNER / "removed.json"


def _removed(geniex_cache: Path) -> dict[str, list[int]]:
    try:
        data = json.loads(_removed_path(geniex_cache).read_text(encoding = "utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def forget_export(geniex_cache: Path, checkpoint: str) -> None:
    repo, _, quant = checkpoint.partition(":")
    if not repo.startswith(EXPORT_OWNER + "/") or not quant:
        return
    model_dir = geniex_cache / "models" / Path(*repo.split("/"))
    try:
        manifest = json.loads((model_dir / "geniex.json").read_text(encoding = "utf-8"))
        stat = (model_dir / manifest["ModelFile"][quant.upper()]["Name"]).stat()
    except (OSError, ValueError, KeyError, TypeError):
        return
    removed = _removed(geniex_cache)
    # A hardlink shares the source's size and mtime, so these identify the export itself.
    removed[f"{repo}:{quant.upper()}"] = [stat.st_size, stat.st_mtime_ns]
    path = _removed_path(geniex_cache)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(removed), encoding = "utf-8")
    os.replace(tmp, path)


def scan_studio_exports(geniex_cache: Path) -> int:
    exports_dir = resolve_studio_exports()
    if not exports_dir.is_dir():
        return 0
    removed = _removed(geniex_cache)
    count = 0
    for root, dirs, files in os.walk(exports_dir):
        if len(Path(root).relative_to(exports_dir).parts) >= 4:
            dirs[:] = []
        for fname in sorted(files):
            src = Path(root) / fname
            if not valid_text_export(src):
                continue
            quant = detect_quant_from_gguf(src)
            if not quant or not can_register_quant(src, quant):
                continue
            repo = _export_repo(geniex_cache, src, quant)
            try:
                stat = src.stat()
                if any(
                    removed.get(f"{key}:{quant}") == [stat.st_size, stat.st_mtime_ns]
                    for key in (repo, derive_repo_name(src))
                ):
                    continue
                register_in_geniex(src, repo, quant, geniex_cache)
                count += 1
            except OSError as exc:
                logging.getLogger(__name__).warning(
                    "Could not hardlink %s into the GenieX cache. Check both paths are on the same volume. %s",
                    src.name,
                    exc,
                )
    return count
