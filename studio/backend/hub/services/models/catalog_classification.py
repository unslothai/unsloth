# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

from core.inference.lfm3_speech import has_lfm3_codec
from hub.services.models.common import (
    _is_diffusers_pipeline_dir,
    _is_mmproj_filename,
    _iter_gguf_paths,
    _local_path_can_chat,
    _read_local_json_object,
)
from utils.scan_memo import memoized
from utils import gguf_archs as _gguf_archs
from utils.gguf_archs import (
    SPEECH_GGUF_ARCHS,
    is_audio_cpp_gguf_architecture,
    is_foreign_asr_gguf_architecture,
    is_speech_gguf_architecture,
)
from utils.paths.path_utils import file_contents_available_locally
from utils.scan_listing import relative_name


_DIFFUSION_GGUF_ARCHS = _gguf_archs.DIFFUSION_IMAGE_GGUF_ARCHS
_FAMILY_NAMING_DIFFUSION_GGUF_ARCHS = _gguf_archs.FAMILY_NAMING_DIFFUSION_GGUF_ARCHS
_UNSUPPORTED_DIFFUSION_GGUF_ARCHS = _gguf_archs.UNSUPPORTED_DIFFUSION_GGUF_ARCHS
_AMBIGUOUS_DIFFUSION_GGUF_ARCHS = _gguf_archs.AMBIGUOUS_DIFFUSION_GGUF_ARCHS
_PLACEHOLDER_DIFFUSION_GGUF_ARCHS = _gguf_archs.PLACEHOLDER_DIFFUSION_GGUF_ARCHS
_VIDEO_GGUF_ARCHS = _gguf_archs.VIDEO_GGUF_ARCHS
_VIDEO_GEN_TASK = "text-to-video"

# Shared definition: chat gate, this classifier and media preflight must agree.
_SPEECH_GGUF_ARCHS = SPEECH_GGUF_ARCHS
_SPEECH_TASK = "text-to-speech"
# An audio.cpp GGUF of a kind Studio has no page for is not chat either.
_AUDIO_CPP_UNSUPPORTED_TASK = "audio-to-audio"
_UNSUPPORTED_ASR_TASK = "speech-recognition-unsupported"
_UNSUPPORTED_DIFFUSION_TASK = "image-diffusion-unsupported"
_LOADABLE_MEDIA_GGUF_TASKS = frozenset({"text-to-image", _VIDEO_GEN_TASK})
_MAX_TASK_CLASSIFY_GGUFS = 64
_TASK_CLASSIFY_WALK_SECONDS = 0.75
_TASK_CLASSIFY_READ_SECONDS = 1.5
# Ollama size tags use ":" (qwen3-asr:0.6b) where filenames use "-".
_QWEN3_ASR_HINT = re.compile(
    r"(?<![a-z0-9])qwen3[-_. ]*asr[-_. :]*(?:0[._]6|1[._]7)b(?![a-z0-9])",
    re.IGNORECASE,
)
_ORPHEUS_GGUF_HINT = re.compile(
    r"(?<![a-z0-9])orpheus[-_. :]*3b(?![a-z0-9])",
    re.IGNORECASE,
)


class _LocalProbeModel:
    def __init__(self, model, path: str):
        self._model = model
        self.path = path

    def __getattr__(self, name):
        return getattr(self._model, name)


def _local_probe_model(model):
    if getattr(model, "source", None) != "hf_cache" or _hf_cache_snapshot_repo_id(model.path):
        return model
    try:
        from hub.utils.inventory_scan import resolve_hf_cache_realpath
        path = resolve_hf_cache_realpath(Path(model.path))
    except Exception:
        path = None
    return _LocalProbeModel(model, path) if path and path != model.path else model


def _is_h3_bundle_gguf_hint(hint: Optional[str]) -> bool:
    if not hint:
        return False
    from utils.gguf_names import is_h3_gguf

    if is_h3_gguf(hint):
        return True
    try:
        from hub.utils.gguf import is_h3_bundle_repo
        return is_h3_bundle_repo(hint)
    except Exception:
        return False


def _gguf_architecture(path: str) -> Optional[str]:
    # Never open a cloud placeholder here: it recalls the whole payload.
    if not file_contents_available_locally(path):
        return None
    from utils.models.gguf_metadata import read_gguf_architecture
    return memoized(("gguf_architecture", str(path)), lambda: read_gguf_architecture(path))


def _family_buildable_for_listing(family, *, model_kind: str) -> bool:
    from core.inference.diffusion_engine_router import family_buildable_here
    from utils.hardware import hardware as hw

    if hw.torch_was_asked():
        return family_buildable_here(family, model_kind = model_kind)
    # Listing must not run hardware detection; the load re-checks the provisional answer.
    return family_buildable_here(family, model_kind = model_kind, provisional = True)


def _gguf_family_buildable(name_hints: tuple[Optional[str], ...]) -> bool:
    try:
        from core.inference.diffusion_families import detect_family_for_pick
        for hint in name_hints:
            if not hint:
                continue
            family = detect_family_for_pick(hint)
            if family is not None:
                return _family_buildable_for_listing(family, model_kind = "gguf")
    except Exception:
        return True
    return True


def _foreign_arch_image_task(name_hints: tuple[Optional[str], ...]) -> Optional[str]:
    """MiniMax-H3-Image GGUFs name another model's arch: hyvid from sd.cpp, wan from other converters."""
    try:
        from core.inference.diffusion_families import detect_family_for_pick
        for hint in name_hints:
            if not hint:
                continue
            family = detect_family_for_pick(hint)
            if family is not None and getattr(family, "native_transformer_files_only", False):
                buildable = _family_buildable_for_listing(family, model_kind = "gguf")
                return "text-to-image" if buildable else _UNSUPPORTED_DIFFUSION_TASK
    except Exception:
        return None
    return None


def _diffusion_gguf_family_hints(
    arch: Optional[str], name_hints: tuple[Optional[str], ...]
) -> tuple[Optional[str], ...]:
    normalized = (arch or "").strip().lower()
    if normalized in _FAMILY_NAMING_DIFFUSION_GGUF_ARCHS:
        return (normalized, *name_hints)
    return tuple(name_hints)


def _video_family_buildable(family) -> bool:
    try:
        from core.inference.diffusion_families import family_pipeline_available
        return family_pipeline_available(family)
    except Exception:
        return True


def _pipeline_only_video_family(family) -> bool:
    """Cosmos3-like families load only as a pipeline, so the name alone lists nothing."""
    from core.inference.video_families import PIPELINE_ONLY_VIDEO_FAMILIES
    return getattr(family, "name", None) in PIPELINE_ONLY_VIDEO_FAMILIES


def _hint_leaf(hint: str) -> str:
    return str(hint).strip().rstrip("/\\").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _video_hints_refusal(
    name_hints: tuple[Optional[str], ...], *, family_name: Optional[str] = None
) -> Optional[str]:
    from core.inference.video_families import unsupported_video_checkpoint_reason
    leaf = next((_hint_leaf(h) for h in reversed(name_hints) if h), None)
    return unsupported_video_checkpoint_reason(
        *name_hints,
        wan21_checkpoint = leaf if str(family_name or "").startswith("wan2.1") else None,
    )


def _name_hint_media_task(
    name_hints: tuple[Optional[str], ...], unmatched: Optional[str]
) -> Optional[str]:
    """Media task guessed from name hints alone."""
    from core.inference.video_families import detect_video_family
    from core.inference.video_moe_pair import moe_pick_pairs

    for hint in name_hints:
        family = detect_video_family(hint) if hint else None
        # A GGUF is never a Cosmos3 generator: Cosmos3-Nano-Q4_K_M.gguf is its reasoner.
        if family is not None and not _pipeline_only_video_family(family):
            if _video_hints_refusal(name_hints, family_name = family.name):
                return _UNSUPPORTED_DIFFUSION_TASK
            if moe_pick_pairs(family, *name_hints) and _video_family_buildable(family):
                return _VIDEO_GEN_TASK
            return _UNSUPPORTED_DIFFUSION_TASK
    from core.inference.diffusion_families import detect_family_for_pick

    if any(detect_family_for_pick(hint) is not None for hint in name_hints if hint):
        return (
            "text-to-image" if _gguf_family_buildable(name_hints) else _UNSUPPORTED_DIFFUSION_TASK
        )
    if _video_hints_refusal(name_hints):
        return _UNSUPPORTED_DIFFUSION_TASK
    return unmatched


def _unhydrated_gguf_task(name_hints: tuple[Optional[str], ...]) -> Optional[str]:
    """Speech is never guessed from a name, since a wrong tag hides the row."""
    if any(_is_h3_bundle_gguf_hint(hint) for hint in name_hints):
        return _VIDEO_GEN_TASK
    from core.inference.video_families import detect_video_family

    # Leaves only: family keywords in parent segments misclassified chat GGUFs.
    leaves = tuple(_hint_leaf(hint) for hint in name_hints if hint)
    # Any other H3 name, not a denoiser prefix, is the conditioner (qwen3vl_32b_minimax_h3-*).
    if any(getattr(detect_video_family(leaf), "name", None) == "minimax-h3" for leaf in leaves):
        return None
    return _name_hint_media_task(leaves, None)


def _audio_cpp_classification(
    path: Optional[str | Path], name_hints: tuple[Optional[str], ...]
) -> tuple[str, Optional[str]]:
    """(task, audio_type) of an audio.cpp GGUF: family from header if a path, else from names."""
    try:
        from core.inference import audio_cpp_models as acm
    except Exception:
        return _SPEECH_TASK, None
    header = acm.read_local_header(path) if path is not None else None
    names = tuple(str(hint) for hint in name_hints if hint)
    family = (header.family if header is not None else None) or acm.family_from_names(names)
    if not family:
        return _AUDIO_CPP_UNSUPPORTED_TASK, None
    policy = acm.family_policy(family, header.spec if header is not None else None, names)
    task = acm.HUB_TASKS.get(policy.task)
    if task is None or policy.unsupported:
        return _AUDIO_CPP_UNSUPPORTED_TASK, None
    audio_type = {
        "tts": acm.AUDIO_CPP_TTS_AUDIO_TYPE,
        "music": acm.AUDIO_CPP_MUSIC_AUDIO_TYPE,
        "sep": acm.AUDIO_CPP_SEP_AUDIO_TYPE,
    }.get(policy.task)
    return task, audio_type


def _audio_cpp_workflows(
    path: Optional[str | Path], name_hints: tuple[Optional[str], ...]
) -> Optional[list[str]]:
    try:
        from core.inference import audio_cpp_models as acm
    except Exception:
        return None
    header = acm.read_local_header(path) if path is not None else None
    names = tuple(str(hint) for hint in name_hints if hint)
    family = (header.family if header is not None else None) or acm.family_from_names(names)
    if not family:
        return None
    policy = acm.family_policy(family, header.spec if header is not None else None, names)
    if policy.unsupported or not policy.task:
        return None
    return list(policy.workflows) or None


def _gguf_path_audio_workflows(
    path: str | Path, id_hints: tuple[Optional[str], ...] = ()
) -> Optional[list[str]]:
    """Union over all GGUFs: the umbrella repo is one row holding every downloaded family."""
    from core.inference.audio_workflows import AUDIO_WORKFLOW_IDS

    model_path = Path(path)
    found: set[str] = set()
    try:
        paths = [model_path] if model_path.is_file() else _iter_gguf_paths(model_path)
        for gguf_path in paths:
            if is_audio_cpp_gguf_architecture(_gguf_architecture(str(gguf_path))):
                found.update(_audio_cpp_workflows(gguf_path, id_hints + (gguf_path.name,)) or ())
    except Exception:
        return None
    return [w for w in AUDIO_WORKFLOW_IDS if w in found] or None


def _gguf_file_task(path: str | Path, name_hints: tuple[Optional[str], ...]) -> Optional[str]:
    arch = _gguf_architecture(str(path))
    if is_audio_cpp_gguf_architecture(arch):
        return _audio_cpp_classification(path, name_hints)[0]
    if arch is None or arch.lower() == "sdxl":
        whole = _whole_pipeline_gguf_task(path)
        if whole is not None:
            return whole
    if arch is None or arch.lower() == "ideogram":
        ideogram = _ideogram_gguf_task(path)
        if ideogram is not None:
            return ideogram
    task = _arch_to_task(arch, name_hints = name_hints)
    if task in (None, _UNSUPPORTED_DIFFUSION_TASK, _VIDEO_GEN_TASK) or (
        arch is not None and arch.lower() in (_VIDEO_GGUF_ARCHS | _UNSUPPORTED_DIFFUSION_GGUF_ARCHS)
    ):
        from core.inference.diffusion_content import ROLE_DIT, inspect_checkpoint
        from core.inference.video_families import unsupported_video_checkpoint_reason

        info = inspect_checkpoint(str(path))
        if (
            task in (_VIDEO_GEN_TASK, None)
            and info.role == ROLE_DIT
            and not info.family
            and info.refusal
        ):
            return _UNSUPPORTED_DIFFUSION_TASK
        if info.family == "minimax-h3-image":
            return _foreign_arch_image_task((info.family,)) or task
        if info.family == "minimax-h3":
            if unsupported_video_checkpoint_reason(*name_hints, str(path)):
                return _UNSUPPORTED_DIFFUSION_TASK
            return _h3_video_task() or task
    return task


def _h3_video_task() -> Optional[str]:
    from core.inference.video_families import detect_video_family
    return (
        _VIDEO_GEN_TASK
        if _video_family_buildable(detect_video_family("", override = "minimax-h3"))
        else None
    )


def _ideogram_gguf_task(path: str | Path) -> Optional[str]:
    from core.inference.diffusion_content import inspect_checkpoint
    from core.inference.diffusion_families import (
        IDEOGRAM4_FAMILY_NAME,
        IDEOGRAM_VERSIONS,
        detect_family,
        family_gguf_loadable,
    )
    from core.inference.diffusion_ideogram4 import is_unconditional_file

    name = inspect_checkpoint(str(path)).family
    if name not in IDEOGRAM_VERSIONS:
        return None
    family = detect_family("", override = name)
    loadable = (
        not (name == IDEOGRAM4_FAMILY_NAME and is_unconditional_file(str(path)))
        and family_gguf_loadable(family)
        and _family_buildable_for_listing(family, model_kind = "gguf")
    )
    return "text-to-image" if loadable else _UNSUPPORTED_DIFFUSION_TASK


def _whole_pipeline_gguf_task(path: str | Path) -> Optional[str]:
    """sd.cpp convert writes no architecture, so the name fallback would say chat."""
    try:
        from core.inference.diffusion_content import whole_pipeline_gguf_family

        family = whole_pipeline_gguf_family(str(path))
        if family is None:
            return None
        from core.inference.diffusion_families import detect_family

        buildable = _family_buildable_for_listing(
            detect_family("", override = family), model_kind = "gguf"
        )
    except Exception:
        return None
    return "text-to-image" if buildable else _UNSUPPORTED_DIFFUSION_TASK


def _arch_to_task(arch: Optional[str], name_hints: tuple[Optional[str], ...] = ()) -> Optional[str]:
    if any(_is_h3_bundle_gguf_hint(hint) for hint in name_hints):
        return _VIDEO_GEN_TASK
    if arch is None:
        # Some GGUFs (unsloth/Qwen-Image-2.1-GGUF) have no KV metadata, leaving only the name.
        return _unhydrated_gguf_task(name_hints)
    normalized = arch.lower()
    if is_audio_cpp_gguf_architecture(normalized):
        return _audio_cpp_classification(None, name_hints)[0]
    if is_foreign_asr_gguf_architecture(normalized):
        return _UNSUPPORTED_ASR_TASK
    if normalized == "qwen3" and any(
        _QWEN3_ASR_HINT.search(str(hint)) for hint in name_hints if hint
    ):
        return "automatic-speech-recognition"
    if normalized == "llama" and any(
        _ORPHEUS_GGUF_HINT.search(str(hint)) for hint in name_hints if hint
    ):
        return _SPEECH_TASK
    if normalized in _PLACEHOLDER_DIFFUSION_GGUF_ARCHS:
        return _name_hint_media_task(name_hints, _UNSUPPORTED_DIFFUSION_TASK)
    if is_speech_gguf_architecture(normalized):
        return _SPEECH_TASK
    if normalized in _DIFFUSION_GGUF_ARCHS:
        return (
            "text-to-image"
            if _gguf_family_buildable(_diffusion_gguf_family_hints(normalized, name_hints))
            else _UNSUPPORTED_DIFFUSION_TASK
        )
    if normalized in _VIDEO_GGUF_ARCHS:
        from core.inference.video_families import detect_video_family
        from core.inference.video_moe_pair import moe_pick_pairs

        image = _foreign_arch_image_task(name_hints)
        if image is not None:
            return image
        family = detect_video_family("", override = normalized)
        if family is None:
            for hint in name_hints:
                if hint:
                    family = detect_video_family(hint)
                    if family is not None:
                        break
        if (
            family is not None
            and not _video_hints_refusal(name_hints, family_name = family.name)
            and moe_pick_pairs(family, *name_hints)
            and _video_family_buildable(family)
        ):
            return _VIDEO_GEN_TASK
        return _UNSUPPORTED_DIFFUSION_TASK
    if normalized in _AMBIGUOUS_DIFFUSION_GGUF_ARCHS:
        from core.inference.diffusion_families import detect_family_for_pick, family_gguf_loadable
        for hint in name_hints:
            if not hint:
                continue
            family = detect_family_for_pick(hint)
            if family is not None:
                loadable = family_gguf_loadable(family) and _family_buildable_for_listing(
                    family, model_kind = "gguf"
                )
                return "text-to-image" if loadable else _UNSUPPORTED_DIFFUSION_TASK
        return _UNSUPPORTED_DIFFUSION_TASK
    if normalized in _UNSUPPORTED_DIFFUSION_GGUF_ARCHS:
        return _foreign_arch_image_task(name_hints) or _UNSUPPORTED_DIFFUSION_TASK
    return "text-generation"


def _arch_to_audio_type(
    arch: Optional[str], name_hints: tuple[Optional[str], ...] = ()
) -> Optional[str]:
    if arch is None:
        return None
    normalized = arch.strip().lower()
    if is_audio_cpp_gguf_architecture(normalized):
        return _audio_cpp_classification(None, name_hints)[1]
    if normalized == "llama" and any(
        _ORPHEUS_GGUF_HINT.search(str(hint)) for hint in name_hints if hint
    ):
        return "snac"
    if is_speech_gguf_architecture(normalized):
        return "csm"
    return None


def _is_trailing_split_shard(name: str) -> bool:
    try:
        from utils.models.model_config import _GGUF_SPLIT_FILE_RE
    except ImportError:
        return False
    match = _GGUF_SPLIT_FILE_RE.match(name)
    return match is not None and match.group("index") != "00001"


def _task_classify_sort_key(root: Path, path: Path) -> tuple[str, str]:
    try:
        relative = relative_name(path, root)
    except ValueError:
        relative = path.name
    return (relative.lower(), relative)


def _decoder_task(task: Optional[str], id_hints: tuple[Optional[str], ...]) -> Optional[str]:
    """audio.cpp ASR packages can keep their decoder's architecture (nemotron_h_moe), which reads as chat."""
    if task != "text-generation":
        return task
    try:
        from core.inference import audio_cpp_models as acm
        for repo_id in id_hints:
            family = acm.spec_vouched_family(repo_id)
            if not family:
                continue
            policy = acm.family_policy(family, acm.runtime_spec(family))
            if policy.task == "asr" and not policy.unsupported:
                return acm.HUB_TASKS["asr"]
    except Exception:
        return task
    return task


def _gguf_folder_task(
    root: Path,
    id_hints: tuple[Optional[str], ...],
    deadline: Optional[float] = None,
) -> Optional[str]:
    if deadline is None:
        deadline = time.monotonic() + _TASK_CLASSIFY_WALK_SECONDS
    fallback: Optional[str] = None
    try:
        scored: list[tuple[tuple[str, str], Path]] = []
        # Recorded as the tail is dropped; trimming hides overflow afterwards.
        overflowed = False
        for path in _iter_gguf_paths(root, deadline):
            name = path.name
            if _is_mmproj_filename(name) or _is_trailing_split_shard(name):
                continue
            scored.append((_task_classify_sort_key(root, path), path))
            if len(scored) > _MAX_TASK_CLASSIFY_GGUFS * 2:
                scored.sort(key = lambda item: item[0])
                del scored[_MAX_TASK_CLASSIFY_GGUFS:]
                overflowed = True
        scored.sort(key = lambda item: item[0])
        paths = [path for _, path in scored[:_MAX_TASK_CLASSIFY_GGUFS]]
        # The walk deadline or the cap can leave a sibling unseen.
        complete = (
            not overflowed
            and len(scored) <= _MAX_TASK_CLASSIFY_GGUFS
            and time.monotonic() < deadline
        )
    except Exception:
        return None
    unsupported: Optional[str] = None
    speech: Optional[str] = None
    read_deadline = time.monotonic() + _TASK_CLASSIFY_READ_SECONDS
    for index, path in enumerate(paths):
        if index and time.monotonic() >= read_deadline:
            complete = False
            break
        hints = id_hints + (path.name,)
        try:
            if file_contents_available_locally(path):
                task = _gguf_file_task(path, hints)
            else:
                # Unread header: a name that says nothing stays unclassified, not text-generation.
                task = _unhydrated_gguf_task(hints)
        except Exception:
            # This unread file might have been the runnable sibling.
            complete = False
            continue
        if task is None:
            complete = False
            continue
        if task in _LOADABLE_MEDIA_GGUF_TASKS:
            return task
        # Speech is last resort: answering speech hides a loadable sibling.
        if task == _SPEECH_TASK:
            if speech is None:
                speech = task
        elif task in (_UNSUPPORTED_DIFFUSION_TASK, _UNSUPPORTED_ASR_TASK):
            unsupported = unsupported or task
        elif task is not None and fallback is None:
            fallback = task
    # Speech only if the whole folder was ranked: it is the one answer that HIDES a row.
    return _decoder_task(unsupported or fallback or (speech if complete else None), id_hints)


def _repo_gguf_task(repo_info, selected: Optional[Path] = None) -> Optional[str]:
    repo_id = getattr(repo_info, "repo_id", None)
    try:
        return _gguf_folder_task(selected or Path(repo_info.repo_path), (repo_id,))
    except Exception:
        return None


def _gguf_path_audio_type(
    path: str | Path, id_hints: tuple[Optional[str], ...] = ()
) -> Optional[str]:
    model_path = Path(path)
    try:
        # No extension check: an Ollama model is a blob named by its digest.
        paths = [model_path] if model_path.is_file() else _iter_gguf_paths(model_path)
        for gguf_path in paths:
            hints = id_hints + (gguf_path.name,)
            arch = _gguf_architecture(str(gguf_path))
            if is_audio_cpp_gguf_architecture(arch):
                audio_type = _audio_cpp_classification(gguf_path, hints)[1]
            else:
                audio_type = _arch_to_audio_type(arch, name_hints = hints)
            if audio_type is not None:
                return audio_type
    except Exception:
        return None
    return None


def _repo_gguf_audio_type(repo_info, selected: Optional[Path] = None) -> Optional[str]:
    repo_id = getattr(repo_info, "repo_id", None)
    try:
        return _gguf_path_audio_type(selected or Path(repo_info.repo_path), (repo_id,))
    except Exception:
        return None


def _gguf_path_task(path: str | Path, id_hints: tuple[Optional[str], ...] = ()) -> Optional[str]:
    model_path = Path(path)
    try:
        if model_path.is_file():
            hints = id_hints + (model_path.name,)
            if not file_contents_available_locally(model_path):
                return _unhydrated_gguf_task(hints)
            return _decoder_task(_gguf_file_task(model_path, hints), id_hints)
        return _gguf_folder_task(model_path, id_hints)
    except Exception:
        return None


def _hf_cache_snapshot_repo_id(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        from core.inference.model_ids import hf_cache_repo_id
        return hf_cache_repo_id(path)
    return None


def _local_name_needles(model) -> list[Optional[str]]:
    needles = [model.model_id, model.display_name, Path(model.id).name]
    try:
        needles.append(
            _hf_cache_snapshot_repo_id(model.path) or _hf_cache_snapshot_repo_id(model.id)
        )
    except Exception:
        pass
    return needles


def _local_family_needles(model) -> tuple[str, ...]:
    needles = _local_name_needles(model)
    try:
        from core.inference.diffusion_local_files import resolve_local_single_file
        single = resolve_local_single_file(model.path)
        if single:
            needles.append(single)
    except Exception:
        pass
    try:
        from core.inference.video_families import local_cosmos3_pipeline_family
        needles.append(local_cosmos3_pipeline_family(model.path))
    except Exception:
        pass
    try:
        # A renamed loose checkpoint: its header still names the family.
        path = Path(model.path)
        if path.suffix.lower() == ".safetensors" and path.is_file():
            from core.inference.diffusion_content import inspect_checkpoint

            needles.append(inspect_checkpoint(str(path)).family)
            from core.inference.diffusion_own_files import own_prequant_file

            own = own_prequant_file(str(path.parent), path.name)
            if own is not None:
                needles.append(own.base)
    except Exception:
        pass
    return tuple(needle for needle in needles if needle)


def _local_model_can_chat(model) -> Optional[bool]:
    model = _local_probe_model(model)
    return _local_path_can_chat(model.path, getattr(model, "base_model", None))


def _local_model_task(model) -> Optional[str]:
    model = _local_probe_model(model)
    path = model.path
    id_hints = (model.model_id, model.display_name, model.id)
    if model.model_format == "gguf" or Path(path).suffix.lower() == ".gguf":
        return _gguf_path_task(path, id_hints)
    try:
        from core.inference.native_audio import native_audio_type_from_local_path
        if native_audio_type_from_local_path(path):
            return "text-to-speech"
    except Exception:
        pass
    if getattr(model, "artifact_kind", None) == "single_file_checkpoint":
        from hub.utils.comfy_models import is_unsupported_checkpoint
        if is_unsupported_checkpoint(Path(path)):
            return _UNSUPPORTED_DIFFUSION_TASK
    elif getattr(model, "artifact_kind", None) == "unknown" and Path(path).is_dir():
        from core.inference.diffusion_local_files import resolve_local_single_file
        from hub.utils.comfy_models import is_unsupported_checkpoint

        single = resolve_local_single_file(path)
        if single and is_unsupported_checkpoint(Path(path) / single):
            return _UNSUPPORTED_DIFFUSION_TASK
    if not _local_is_diffusers(model):
        return None
    video_refusal = None
    try:
        from core.inference.video_families import (
            detect_video_family,
            unsupported_video_checkpoint_reason,
        )

        # Names are judged before the family, as the loader does.
        video_refusal = unsupported_video_checkpoint_reason(*_local_name_needles(model), path)
        if not video_refusal:
            for needle in _local_family_needles(model):
                family = detect_video_family(needle)
                if family is None:
                    continue
                from core.inference.video import _is_trusted_video_repo

                if not _is_trusted_video_repo(path):
                    continue
                if _pipeline_only_video_family(family) and not _is_diffusers_pipeline_dir(
                    Path(path)
                ):
                    continue
                return _VIDEO_GEN_TASK if _video_family_buildable(family) else None
    except Exception:
        pass
    try:
        from core.inference.diffusion_families import (
            detect_family,
            detect_family_by_pipeline_index,
            pipeline_index_contradicts_name,
        )

        if pipeline_index_contradicts_name(path):
            return _UNSUPPORTED_DIFFUSION_TASK if video_refusal else None
        families = (
            detect_family_by_pipeline_index(path),
            *(detect_family(needle) for needle in _local_family_needles(model)),
        )
        for family in families:
            if family is not None:
                return (
                    "text-to-image"
                    if _family_buildable_for_listing(family, model_kind = "pipeline")
                    else None
                )
        return _UNSUPPORTED_DIFFUSION_TASK if video_refusal else None
    except Exception:
        return "text-to-image"


def _local_model_audio_type(model) -> Optional[str]:
    model = _local_probe_model(model)
    path = model.path
    if model.model_format == "gguf" or Path(path).suffix.lower() == ".gguf":
        return _gguf_path_audio_type(path, (model.model_id, model.display_name, model.id))
    try:
        from core.inference.native_audio import native_audio_type_from_local_path
        native_audio_type = native_audio_type_from_local_path(path)
        if native_audio_type is not None:
            return native_audio_type
    except Exception:
        pass
    try:
        from utils.audio_tokens import detect_local_tts_audio_type

        root = Path(path)
        if any((root / name).is_dir() for name in ("audio_tokenizer", "audio_detokenizer")):
            config = _read_local_json_object(root / "config.json")
            if has_lfm3_codec(root, config.get("model_type")):
                return "audio_vlm"
        return detect_local_tts_audio_type(path)
    except Exception:
        return None


def _local_model_classification_for_task(
    model, task: Optional[str]
) -> tuple[Optional[str], Optional[str]]:
    probe = task is None or task in (_SPEECH_TASK, "audio-to-audio")
    audio_type = _local_model_audio_type(model) if probe else None
    # Only a separation GGUF is an audio-to-audio row Studio has a page for.
    if task == "audio-to-audio" and audio_type != "audiocpp_sep":
        audio_type = None
    if task is None and audio_type is not None:
        from utils.audio_tokens import is_output_audio_type
        if is_output_audio_type(audio_type):
            task = _SPEECH_TASK
    return task, audio_type


def local_audio_workflows(model, audio_type: Optional[str]) -> Optional[list[str]]:
    if audio_type == "audio_vlm":
        return ["speak"]
    if audio_type != "audiocpp_tts":
        return None
    model = _local_probe_model(model)
    return _gguf_path_audio_workflows(model.path, (model.model_id, model.display_name, model.id))


def local_audio_tools(model, task: Optional[str]) -> Optional[list[str]]:
    from core.inference import audio_cpp_models as acm

    if task not in acm.HUB_TASKS.values():
        return None
    found: set[str] = set()
    try:
        path = Path(_local_probe_model(model).path)
        for gguf in [path] if path.is_file() else _iter_gguf_paths(path):
            if is_audio_cpp_gguf_architecture(_gguf_architecture(str(gguf))):
                resolved = acm.resolve(str(gguf), network = False)
                found.update(resolved.tools if resolved is not None else ())
    except Exception:  # noqa: BLE001 - an unreadable file names no tool
        return None
    return [tool for tool in acm.AUDIO_TOOL_IDS if tool in found] or None


def _local_model_classification(model) -> tuple[Optional[str], Optional[str]]:
    return _local_model_classification_for_task(model, _local_model_task(model))


def _unsupported_media_reason(
    file: Optional[Path],
    family: Optional[str],
    name_hints: tuple[Optional[str], ...] = (),
) -> str:
    from core.inference.diffusion_families import excluded_model_reason

    excluded = excluded_model_reason(str(file)) if file is not None else None
    if excluded:
        return excluded
    if file is not None:
        from core.inference import diffusion_content
        from core.inference.diffusion_families import detect_family_for_pick
        from core.inference.video_families import detect_video_family

        info = diffusion_content.inspect_checkpoint(str(file))
        if diffusion_content.is_unnamed_online_only(str(file), info):
            return (
                "This file is only online, so Unsloth cannot tell which model it is. Download it in your "
                "cloud drive's folder first."
            )
        if info.role == diffusion_content.ROLE_DIT and not info.family:
            if info.refusal:
                return info.refusal
            what = info.what.replace(" (not supported)", "")
            return f"The file is {what}, which Unsloth cannot run. {info.hint}".rstrip()
        is_image_family = (
            family is not None
            and diffusion_content.family_page(family) == diffusion_content.PAGE_IMAGE
        ) or (family is None and detect_family_for_pick(file.name) is not None)
        if not is_image_family:
            resolved = family or (
                info.family
                if info.role == diffusion_content.ROLE_DIT
                and info.page == diffusion_content.PAGE_VIDEO
                else None
            )
            if resolved and info.role == diffusion_content.ROLE_DIT:
                named = detect_video_family(file.name)
                if named is not None and named.name in diffusion_content.SAME_ARCH_VARIANTS.get(
                    resolved, frozenset()
                ):
                    resolved = named.name
            reason = _video_hints_refusal((*name_hints, file.name), family_name = resolved)
            if reason:
                return reason
    elif name_hints and not family:
        from core.inference.diffusion_families import detect_family_for_pick
        if not any(detect_family_for_pick(hint) is not None for hint in name_hints if hint):
            reason = _video_hints_refusal(name_hints)
            if reason:
                return reason
    if family:
        return "Unsloth knows this model, but cannot run this kind of file of it here."
    return "Unsloth does not know this kind of picture or video model, so it cannot run it."


def local_pick_family(folder: Path, name: Optional[str], *, video: bool):
    from core.inference.diffusion_families import detect_family_for_pick
    from core.inference.video import _resolve_load_family

    family = None if video else detect_family_for_pick(str(folder), name)
    if family is not None:
        return "image", family
    family = _resolve_load_family(str(folder), name, None)
    return None if family is None else ("video", family)


def local_media_facts(model, task: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if model.source == "hf_cache":
        return None, None
    if task is None and _is_diffusers_pipeline_dir(Path(model.path)):
        if not str(model.artifact_kind).startswith("diffusers_"):
            return None, "Some files of this model are missing. Download or copy its folder again."
        return None, (
            "Unsloth cannot tell which model family this folder holds. Choose it under Family on the Images or "
            "Video page, then pick the folder there."
        )
    if task not in (
        *_LOADABLE_MEDIA_GGUF_TASKS,
        _UNSUPPORTED_DIFFUSION_TASK,
    ):
        return None, None
    from core.inference.damaged_files import damaged_denoiser_reason
    from core.inference.diffusion_local_files import resolve_local_single_file

    path = Path(model.path)
    folder, name = (path.parent, path.name) if path.is_file() else (path, None)
    single = None
    if name is None:
        if model.model_format == "gguf":
            name = next((relative_name(file, folder) for file in _iter_gguf_paths(folder)), None)
        else:
            single = resolve_local_single_file(str(folder))
            damaged = damaged_denoiser_reason(str(folder / single)) if single else None
            if damaged:
                return None, damaged
    file = (
        folder / name
        if name
        else (folder / single if single and task == _UNSUPPORTED_DIFFUSION_TASK else None)
    )
    name_hints = tuple(_local_name_needles(model))
    if name and model.model_format != "gguf" and task == _UNSUPPORTED_DIFFUSION_TASK:
        return None, damaged_denoiser_reason(str(file)) or _unsupported_media_reason(
            file, None, name_hints
        )
    from core.inference.diffusion_families import excluded_model_reason

    excluded = excluded_model_reason(str(file)) if file is not None else None
    family = None if excluded else local_pick_family(folder, name, video = task == _VIDEO_GEN_TASK)
    family = getattr(family[1], "name", None) if family else None
    if path.is_file():
        damaged = damaged_denoiser_reason(str(path))
        if damaged:
            return family, damaged
    if task == _UNSUPPORTED_DIFFUSION_TASK:
        hints = name_hints if file is not None else (*name_hints, model.path)
        return family, excluded or _unsupported_media_reason(file, family, hints)
    if (
        family in ("minimax-h3", "minimax-h3-image")
        and file is not None
        and model.model_format == "gguf"
    ):
        from core.inference.gguf_header_facts import header_facts, reshaped_refusal
        return family, reshaped_refusal(
            name, header_facts(file), "Pick another file of this model."
        )
    return family, None


def _local_is_diffusers(model) -> bool:
    model = _local_probe_model(model)
    try:
        path = Path(model.path)
        if path.is_dir() and _is_diffusers_pipeline_dir(path):
            return True
    except Exception:
        pass
    needles: Optional[tuple[str, ...]] = None
    try:
        from core.inference.diffusion_families import detect_family
        needles = _local_family_needles(model)
        if any(detect_family(needle) is not None for needle in needles):
            return True
    except Exception:
        pass
    try:
        from core.inference.video_families import detect_video_family

        if needles is None:
            needles = _local_family_needles(model)
        families = (detect_video_family(needle) for needle in needles)
        return any(
            family is not None and not _pipeline_only_video_family(family) for family in families
        )
    except Exception:
        return False


def _repo_has_pipeline_index(repo_info, selected: Optional[Path] = None) -> bool:
    if selected is not None:
        return _is_diffusers_pipeline_dir(selected)
    from hub.utils import inventory_scan
    return inventory_scan.repo_has_pipeline_index(repo_info)


def _repo_is_diffusers(repo_info, selected: Optional[Path] = None) -> bool:
    if _repo_has_pipeline_index(repo_info, selected):
        return True
    repo_id = getattr(repo_info, "repo_id", "") or ""
    try:
        from core.inference.diffusion_families import detect_family
        if detect_family(repo_id) is not None:
            return True
    except Exception:
        pass
    # Unbuildable video repos get no task, so this keeps them from the text loader.
    try:
        from core.inference.video_families import detect_video_family
        family = detect_video_family(repo_id)
        return family is not None and not _pipeline_only_video_family(family)
    except Exception:
        return False


def _is_sd_cpp_companion_repo(repo_id: str) -> bool:
    try:
        from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids
        return (repo_id or "").strip().lower() in sd_cpp_companion_only_repo_ids()
    except Exception:
        return False


def _untrusted_repo_single_files_loadable(repo_info, selected: Optional[Path] = None) -> bool:
    """Mirrors single_file_load_allowed."""
    try:
        if _repo_has_pipeline_index(repo_info, selected):
            return False
        from core.inference.diffusion_single_file_trust import SAFETENSORS_SUFFIX
        for revision in getattr(repo_info, "revisions", None) or ():
            for cached in getattr(revision, "files", None) or ():
                if str(getattr(cached, "file_name", "")).endswith(SAFETENSORS_SUFFIX):
                    return True
    except Exception:  # noqa: BLE001 -- a classification failure keeps the row untrusted
        return False
    return False


def _cached_repo_task(repo_info, selected: Optional[Path] = None) -> Optional[str]:
    repo_id = getattr(repo_info, "repo_id", "") or ""
    try:
        from core.inference.video_families import detect_video_family
        family = detect_video_family(repo_id)
        if family is not None:
            from core.inference.video import _is_trusted_video_repo

            if _pipeline_only_video_family(family):
                # Generator-first: nvidia/Cosmos3-Edge also has a reasoner root config.json but lists as video.
                trusted = _is_trusted_video_repo(repo_id) and _repo_has_pipeline_index(
                    repo_info, selected
                )
            else:
                trusted = _is_trusted_video_repo(repo_id) or _untrusted_repo_single_files_loadable(
                    repo_info, selected
                )
            if not trusted or not _video_family_buildable(family):
                return None
            return _VIDEO_GEN_TASK
    except Exception:
        pass
    if not _repo_is_diffusers(repo_info, selected):
        return None
    try:
        from core.inference.diffusion import _is_trusted_diffusion_repo
        from core.inference.diffusion_families import detect_family, family_pipeline_available

        if _is_sd_cpp_companion_repo(repo_id):
            return None
        family = detect_family(repo_id)
        trusted = _is_trusted_diffusion_repo(repo_id) or _untrusted_repo_single_files_loadable(
            repo_info, selected
        )
        if not trusted or family is None:
            return None
        if not family_pipeline_available(family):
            return None
        return "text-to-image"
    except Exception:
        return "text-to-image"
