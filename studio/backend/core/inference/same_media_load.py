# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

KEEP_ENV = "UNSLOTH_DIFFUSION_KEEP_SAME_LOAD"
_NOT_COMPARED = {"load_token", "hf_token", "local_files_only"}
# This much more free memory can give a streamed model a faster placement, so it loads again.
_ROOM_MIB = 512


@dataclass(frozen = True)
class LoadKey:
    request: str
    env: dict[str, str]
    files: dict[str, Optional[tuple]]
    ordinal: Optional[int]
    others_mib: Optional[int]
    budget: Optional[float] = None
    cache_only: bool = False
    readable: Optional[frozenset] = None
    hf_token: Optional[str] = field(default = None, repr = False)
    # Copies on other cards, each with the first loader's token.
    replicas: bool = False
    second_card_back: bool = False
    discovered_encoders: Optional[dict] = field(default_factory = dict, repr = False)
    model: str = ""
    shown: str = ""


def _is_hub_id(path: str) -> bool:
    return path.count("/") == 1 and not Path(path).expanduser().exists()


def _same_model_name(request: Any, video: bool) -> str:
    from core.inference.diffusion_families import canonical_base

    path = request.model_path
    if not _is_hub_id(path):
        return path
    from core.inference.media_auto_switch import DIFFUSION, VIDEO, _full_model_name

    return canonical_base(_full_model_name(VIDEO if video else DIFFUSION, path)).lower()


def _asked_settings(request: Any, model: str, video: bool) -> str:
    from core.inference.media_auto_switch import DIFFUSION, VIDEO, _full_model_name

    left_out = {*_NOT_COMPARED, "model_path"}
    shown = request.display_repo_id
    if shown and _is_hub_id(request.model_path):
        from core.inference.diffusion_families import canonical_base
        full = _full_model_name(VIDEO if video else DIFFUSION, shown)
        if canonical_base(full).lower() == model:
            left_out.add("display_repo_id")
    if request.model_kind == "pipeline" and not request.gguf_filename:
        left_out.add("model_kind")
    if getattr(request, "int8_attention", None) == "auto":
        left_out.add("int8_attention")
    return f"{model} {request.model_dump_json(exclude = left_out, exclude_none = True)}"


def _model_files(request: Any, family: Any) -> dict[str, Optional[tuple]]:
    names, hub = [request.model_path], _is_hub_id(request.model_path)
    if hub:
        from core.inference.diffusion_families import canonical_base, mirror_repo
        official = canonical_base(request.model_path)
        names = [official, mirror_repo(official), *names]
    elif family is None:
        root = Path(request.model_path).expanduser()
        folder, picked = (
            (root.parent, root.name) if root.is_file() else (root, request.gguf_filename)
        )
        if picked and folder.is_dir():
            from .diffusion_families import IDEOGRAM4_FAMILY_NAME, detect_family_for_pick
            image = detect_family_for_pick(
                str(folder), picked, getattr(request, "family_override", None)
            )
            if getattr(image, "name", None) == IDEOGRAM4_FAMILY_NAME:
                family = image
    more = () if family is None else (family,)
    found: dict[str, Optional[tuple]] = {}
    for name in filter(None, names):
        key = name.lower() if hub else name
        if found.get(key) is None:
            found[key] = _on_disk(name, request.gguf_filename, *more)
    return found


def encoder_stamps(paths: Iterable[str]) -> Optional[dict]:
    """None when one cannot be read: such a load is never kept. No st_ino: some network drives renumber."""
    try:
        stats = {path: os.stat(path) for path in paths}
    except (OSError, ValueError):
        return None
    return {path: (st.st_size, st.st_mtime_ns) for path, st in stats.items()}


def _others_mib(ordinal: Optional[int]) -> Optional[int]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        card = 0 if ordinal is None else ordinal
        from .diffusion_memory import cuda_mem_get_info

        free, total = cuda_mem_get_info(card)
        return (total - free - torch.cuda.memory_reserved(card)) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        return None


def _video_companions(family: Any, picked: str) -> tuple[str, ...]:
    name = getattr(family, "name", None)
    if name == "minimax-h3":
        from .video_minimax_h3 import H3_AUDIO_VAE, H3_VIDEO_VAE, h3_text_encoder_filename
        return (h3_text_encoder_filename(picked), H3_VIDEO_VAE, H3_AUDIO_VAE)
    if name == "ltx-2.5":
        from .video_ltx25 import LTX25_SINGLE_COMPANIONS
        return LTX25_SINGLE_COMPANIONS
    return ()


def _companion_paths(
    reference: str, filename: Optional[str], family: Any, picked: str
) -> list[Path]:
    if getattr(family, "name", None) == "ideogram-4":
        from .diffusion_families import resolve_local_gguf_child
        from .diffusion_ideogram4 import unconditional_path_for

        root = Path(reference).expanduser()
        folder = root if root.is_dir() else root.parent
        second = unconditional_path_for(resolve_local_gguf_child(folder, picked), root_dir = folder)
        return [Path(second)] if second else []

    from .video_release_files import companion_folder, local_partner

    if getattr(family, "is_moe", False):
        partner = local_partner(reference, filename)
        return [partner] if partner else []
    names = _video_companions(family, picked)
    folders = [(companion_folder(reference, name), name) for name in names]
    return [folder / name for folder, name in folders if folder is not None]


def _on_disk(
    reference: str,
    filename: Optional[str],
    family: Any = None,
) -> Optional[tuple]:
    path = Path(reference).expanduser()
    if path.exists():
        folder, picked = (path, filename) if path.is_dir() else (path.parent, path.name)
        files = [folder / picked] if picked else sorted(path.glob("*")) + sorted(path.glob("*/*"))
        if family is not None:
            files += _companion_paths(reference, filename, family, picked or "")
        return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files if f.is_file())
    if reference.count("/") != 1:
        return None
    from huggingface_hub import try_to_load_from_cache

    for name in (filename, "model_index.json", "modular_model_index.json"):
        found = try_to_load_from_cache(reference, name) if name else None
        if isinstance(found, str):
            return (found,)
    return None


def _component_files(request: Any) -> dict:
    supplied = getattr(request, "supplied_text_encoder_files", None)
    specs = [*((supplied() if supplied else None) or ()), getattr(request, "vae_file", None)]
    if not any(specs):
        return {}
    from core.inference.diffusion_comfy_components import parse_component_file

    found = {}
    for spec in filter(None, specs):
        ref = parse_component_file(
            spec, model_path = request.model_path, trusted_repo = lambda _repo: True
        )
        found[spec] = (ref.local_path, None) if ref.local_path else (ref.repo_id, ref.filename)
    return found


def _built_from(state: Any) -> tuple:
    refs = (getattr(state, "repo_id", None), getattr(state, "base_repo", None))
    return tuple(ref for ref in refs if ref != "")


def _readable(state: Any) -> Optional[frozenset]:
    """The route checked what the request names; this checks the base the load resolved. It may ask the Hub."""
    from hub.services.models import account_access

    if not account_access.managed_account():
        return None
    return frozenset(
        ref
        for ref in _built_from(state)
        if isinstance(ref, str) and account_access.model_visible(ref)
    )


def _sd_cpp_streamed(state: Any) -> bool:
    flags = getattr(state, "offload_flags", None)
    if not flags:
        return False
    from core.inference.sd_cpp_args import without_device_backend_flags

    return bool(without_device_backend_flags(flags))


def _second_card_back(engine: Any) -> bool:
    for name in ("_card_replica_pool", "_replicas"):
        lost = getattr(getattr(engine, name, None), "lost_a_server", None)
        if lost is not None and lost():
            return True
    pipe = getattr(getattr(engine, "_state", None), "pipe", None)
    if pipe is None:
        return False
    from core.inference.diffusion_multigpu import lost_card_is_back

    return lost_card_is_back(pipe)


def load_key(
    request: Any,
    ordinal: Optional[int],
    engine: Any = None,
    video_family: Any = None,
) -> Optional[LoadKey]:
    """None: never the same load. LoRAs reload: their files change by training, their weights by request."""
    if (os.environ.get(KEEP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if request.loras:
        return None
    try:
        from core.inference.diffusion_memory import upcoming_load_budget

        refs = _component_files(request)
        for ref in (request.base_repo, getattr(request, "transformer_prequant_path", None)):
            if ref:
                # Not the bare name: the checkpoint can lie in the same folder.
                refs[f"base {ref}"] = (ref, None)
        model = _same_model_name(request, video_family is not None)
        with upcoming_load_budget() as budget:
            pass
        return LoadKey(
            request = _asked_settings(request, model, video_family is not None),
            env = {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")},
            files = {
                **{asked: _on_disk(*ref) for asked, ref in refs.items()},
                **_model_files(request, video_family),
            },
            ordinal = ordinal,
            others_mib = _others_mib(ordinal),
            budget = budget,
            cache_only = bool(getattr(request, "local_files_only", False)),
            readable = _readable(getattr(engine, "_state", None)),
            discovered_encoders = encoder_stamps(
                getattr(getattr(engine, "_state", None), "discovered_encoders", None) or ()
            ),
            hf_token = (request.hf_token or "").strip() or None,
            replicas = any(
                getattr(engine, name, None) is not None
                for name in ("_card_replica_pool", "_replicas", "_second_resident")
            ),
            second_card_back = _second_card_back(engine),
            model = model,
            shown = request.display_repo_id or request.model_path,
        )
    except Exception:  # noqa: BLE001
        return None


def _difference(then: LoadKey, now: LoadKey, state: Any) -> Optional[str]:
    if then.request != now.request:
        return "another setting"
    if then.ordinal != now.ordinal:
        return "another card"
    changed = [name for name, value in then.env.items() if now.env.get(name) != value]
    if changed:
        return ", ".join(changed)
    if then.budget != now.budget:
        return "the VRAM Budget"
    if then.cache_only and not now.cache_only:
        return "it may download now"
    if now.readable is not None and not now.readable.issuperset(_built_from(state)):
        return "the account"
    if now.replicas and getattr(state, "hf_token", None) != now.hf_token:
        return "the Hugging Face token"
    loaded = getattr(state, "discovered_encoders", {})
    if loaded is None or loaded != now.discovered_encoders:
        return "a text encoder file"
    for ref, sig in then.files.items():
        if sig is not None and sig != now.files.get(ref):
            return f"the files of {ref}"
    server = getattr(state, "server", None)
    if server is not None and not server.is_alive() and not getattr(server, "ended_for_job", False):
        return "sd-server ended"
    if now.second_card_back:
        return "the second card can be used again"
    if _sd_cpp_streamed(state):
        # Its own server counts as another program, so freed memory does not show.
        return "sd.cpp streams it"
    if getattr(state, "offload_policy", "none") == "none" or then.others_mib is None:
        return None
    others = _others_mib(then.ordinal)
    if others is None or others + _ROOM_MIB > then.others_mib:
        return None
    return f"{then.others_mib - others} MiB more free on the card"


def same_load(then: LoadKey, now: LoadKey, state: Any) -> bool:
    difference = _difference(then, now, state)
    if difference:
        logger.info("media.load: loads again, changed since the last load: %s", difference)
        return False
    # What the first load downloaded: from here on a change of it counts.
    then.files.update({ref: sig for ref, sig in now.files.items() if then.files.get(ref) is None})
    if hasattr(state, "hf_token"):
        # Later pictures fetch LoRAs and ControlNets with it. The state is frozen and known by identity.
        object.__setattr__(state, "hf_token", now.hf_token)
    if now.shown and now.shown != then.shown and hasattr(state, "display_repo_id"):
        same = now.shown == getattr(state, "repo_id", None)
        object.__setattr__(state, "display_repo_id", None if same else now.shown)
        object.__setattr__(then, "shown", now.shown)
    return True
