# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from core.inference.audio_errors import sanitize_runtime_tail

# Ordered: the first matching code wins; text is lowercased.
_PATTERNS = tuple(
    (code, re.compile(pattern))
    for code, pattern in (
        # Missing library/data only: a refused request can mention eSpeak too.
        (
            "espeak_missing",
            r"could not load espeak|espeak-ng failed to initialize|espeak data package missing"
            r"|cannot (?:read|open) espeak data|needs an audio runtime built with espeak",
        ),
        ("runtime_missing", r"the audio runtime is not installed"),
        # Unsloth's audio.cpp builds drop cuFFT, so some codecs refuse CUDA.
        ("cufft_unsupported", r"cufft is not supported"),
        (
            "family_unknown_to_runtime",
            r"unsupported model family hint:|no registered model loader can load"
            r"|needs a newer audio runtime|update the audio runtime",
        ),
        (
            "gpu_unavailable",
            r"backend requested but|failed to initialize \w+ backend on device"
            r"|failed to initialize (?:cuda|rocm|musa)\b|ggml_vulkan: no devices found|has no device",
        ),
        (
            "out_of_memory",
            r"backend weight buffer|failed to allocate \S+ buffer of size|cudamalloc failed"
            r"|cuda error: out of memory|memory allocation of size \d+ failed"
            r"|does not fit in device memory|insufficient_memory|headroom exceeds available"
            r"|no single gpu has enough free memory"
            r"|failed to allocate (?!gguf )[^\n]*\b(?:graphs?|caches?|tensors|buffer|inputs|state|weights)\b",
        ),
        (
            "file_incomplete",
            r"failed to read (?:magic|header|tensor info|tensor data)|invalid magic characters"
            r"|failed to read gguf (?:metadata|tensor source)|tensor data range is out of bounds"
            r"|model path does not exist",
        ),
    )
)
_CODES = frozenset(code for code, _ in _PATTERNS) | {"runtime_stopped"}
_STATUS = {"file_incomplete": 422, "cufft_unsupported": 400}  # else 503

# Already Unsloth Studio messages, so no runtime line is appended.
_STUDIO_CODES = frozenset(
    {"runtime_missing", "family_unknown_to_runtime", "espeak_missing", "cufft_unsupported"}
)

_UPDATE = "Update it from the update banner in Unsloth Studio, or run `unsloth studio update`."
_MESSAGES = {
    "runtime_missing": "The audio runtime isn't installed. Install it from the update banner in "
    "Unsloth Studio, or run `unsloth studio update`.",
    "family_unknown_to_runtime": "{name} needs a newer audio runtime than the one installed. "
    + _UPDATE,
    "espeak_missing": "{name} needs an audio runtime built with eSpeak-ng. " + _UPDATE,
    "cufft_unsupported": "{name} can't run on an NVIDIA GPU in Unsloth's audio runtime: its audio "
    "codec needs cuFFT, which isn't included. Set the audio device to CPU in Unsloth Studio, or set "
    "UNSLOTH_AUDIO_CPP_BACKEND=cpu.",
    "gpu_unavailable": "The audio runtime could not use the GPU. Set the audio device to CPU in "
    "Unsloth Studio, or set UNSLOTH_AUDIO_CPP_BACKEND=cpu.",
    "out_of_memory": "{name} ran out of memory. Free GPU memory, choose a smaller variant, or set "
    "the audio device to CPU.",
    "out_of_memory_cpu": "{name} ran out of memory. Close other apps to free RAM, or choose a "
    "smaller variant.",
    "file_incomplete": "The model file is incomplete or damaged. Delete it and download it again, "
    "or choose another variant.",
    "capacity": "This input does not fit in device memory. Try a shorter input, or set the audio "
    "device to CPU.",
    "capacity_cpu": "This input does not fit in memory. Try a shorter input.",
    "long_script": "{name} ran out of memory. It uses more memory for longer scripts and voice "
    "clips, so try shorter ones, free GPU memory, or set the audio device to CPU.",
    "long_script_cpu": "{name} ran out of memory. It uses more memory for longer scripts and voice "
    "clips, so try shorter ones, or close other apps to free RAM.",
    "placement": "No single GPU has enough free memory for {name}.{need} Free GPU memory, choose a "
    "smaller variant, or set the audio device to CPU.",
    "placement_moe": "No single GPU has enough free memory for {name}, even with all of its expert "
    "layers in CPU RAM.{need} Free GPU memory, choose a smaller variant, or set the audio device "
    "to CPU.",
}


@dataclass(frozen = True)
class AudioCppFailure:
    code: str
    message: str
    status: int
    # Only smaller_variants, offload_options and device go here; never a path or raw runtime text.
    extras: dict = field(default_factory = dict)

    def detail(self) -> dict:
        return {"code": self.code, "message": self.message, **self.extras}

    def payload(self) -> dict:
        return asdict(self)

    @classmethod
    def from_payload(cls, data: Any) -> Optional["AudioCppFailure"]:
        if not isinstance(data, dict) or data.get("code") not in _CODES:
            return None
        code = str(data["code"])
        extras = data.get("extras") or {}
        extras = {
            k: v
            for k, v in extras.items()
            if k in ("smaller_variants", "offload_options", "device")
        }
        return cls(
            code,
            str(data.get("message") or ""),
            int(data.get("status") or _STATUS.get(code, 503)),
            extras,
        )


class AudioCppFailureError(RuntimeError):
    def __init__(self, message: str, failure: AudioCppFailure) -> None:
        super().__init__(message)
        self.audio_cpp_failure = failure


def failure_of(exc: Any) -> Optional[AudioCppFailure]:
    failure = getattr(exc, "audio_cpp_failure", None)
    return failure if isinstance(failure, AudioCppFailure) else None


def attach_failure(exc: BaseException, failure: Optional[AudioCppFailure]) -> BaseException:
    if failure is not None and failure_of(exc) is None:
        try:
            exc.audio_cpp_failure = failure
        except AttributeError:
            pass
    return exc


# A lower generic CUDA line would OOM a held-out measured family.
_GENERIC_PROFILE = (2.5, 1.5)
_VULKAN_GENERIC_PROFILE = (1.85, 4.5)
# Peak grows with input: past measured sizes, use the CUDA fallback everywhere.
_UNBOUNDED_FAMILIES = frozenset({"vibevoice"})
# (per_weight, fixed, max package GiB) or ascending lines; each covers CUDA peak + 0.9 GiB at default options.
_MEASURED_PROFILES = {
    "ace_step": (0.98, 6.46, 9.4),
    "breeze_tts": (0.55, 5.18, 6.9),
    # Covers convert sources up to 30 s; longer ones need more.
    "chatterbox": (0.05, 5.98, 3.5),
    "cosyvoice3": (0.6, 2.82, 6.6),
    "fish_audio": (0.7, 6.19, 9.6),
    "heartmula": (2.5, 1.48, 7.2),
    # Assumes the default 2048-token cap; a higher max_tokens grows the cache.
    "higgs_audio_tts": (1.0, 2.4, 8.0),
    "kokoro_tts": (0.0, 3.65, 0.9),
    "midashenglm_gen": (1.0, 1.69, 3.2),
    "minimax_music3": (0.7, 8.49, 12.7),
    "moss_tts_v15": (0.95, 0.74, 19.2),
    "omnivoice": (0.05, 5.29, 1.6),
    # 0.6B has its own line: one shared with 1.7B overestimates it for 8 GB cards.
    "qwen3_tts": ((0.98, 5.16, 2.35), (1.5, 4.44, 4.3)),
    "stable_audio": (1.5, 1.17, 5.5),
    "vibevoice": ((1.01, 3.6, 5.1), (1.67, 0.21, 9.86)),
    # Also covers Vulkan, so voxcpm2 has no entry there.
    "voxcpm2": (2.2, 4.7, 8.9),
    "voxtral_tts": (1.0, 2.0, 7.5),
    "yue2": (1.03, 4.88, 7.1),
}
# audio.cpp Vulkan build (AMD); families absent here use their CUDA line.
_VULKAN_PROFILES = {
    "ace_step": (1.15, 5.55, 9.4),
    "breeze_tts": (0.0, 12.1, 6.9),
    "chatterbox": (0.25, 5.25, 3.5),
    "cosyvoice3": (0.6, 4.38, 6.6),
    "fish_audio": (1.85, 4.5, 9.6),
    "heartmula": (2.5, 2.7, 7.2),
    "higgs_audio_tts": (0.95, 2.94, 8.0),
    "kokoro_tts": (0.1, 3.89, 0.9),
    "midashenglm_gen": (1.0, 2.25, 3.2),
    "minimax_music3": (0.7, 9.41, 12.7),
    "moss_tts_v15": (1.0, 2.63, 19.2),
    "omnivoice": (0.05, 7.67, 1.6),
    "qwen3_tts": (1.1, 8.87, 4.3),
    "stable_audio": (1.8, 0.65, 5.5),
    "voxtral_tts": (1.7, -0.64, 7.5),
    "yue2": (1.2, 4.45, 7.1),
}
_LONG_SCRIPT_PROFILES = {"vibevoice": ((0.97, 5.8, 5.1), (1.84, 3.2, 9.86))}
# Extra memory for cloning from a 30 s clip, the longest the runtime reads.
_VOICE_CLIP_PROFILES = {"vibevoice": ((0.0, 1.9, 5.1), (0.0, 3.6, 9.86))}
# Far higher peaks on pre-Ampere NVIDIA cards, so these use the generic formula there.
_NOT_BEFORE_AMPERE = frozenset({"yue2"})


def _runtime_backend() -> Optional[str]:
    from core.inference.audio_cpp_server import find_audio_cpp_server_binary, select_backend
    binary = find_audio_cpp_server_binary()
    return select_backend(binary, False) if binary else None


def _may_have_pre_ampere_nvidia_card() -> bool:
    """Unreadable NVIDIA capabilities count as pre-Ampere."""
    from utils.hardware import nvidia

    capabilities = nvidia.get_compute_capabilities()
    if not capabilities:
        return nvidia.has_nvidia_driver()
    return any(capability < (8, 0) for capability in capabilities.values())


def gpu_estimate_applies(audio_type: Optional[str]) -> bool:
    import utils.hardware as hardware
    from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES
    from core.inference.audio_device import audio_load_runs_on_cpu

    return (
        audio_type in AUDIO_CPP_AUDIO_TYPES
        and hardware.get_device() in (hardware.DeviceType.CUDA, hardware.DeviceType.XPU)
        and not audio_load_runs_on_cpu(audio_type, "auto")
    )


def estimate_resident_gb(
    size_bytes: int,
    family: Optional[str] = None,
    *,
    gguf_path: Optional[str] = None,
    cpu_expert_layers: Optional[int] = None,
) -> float:
    """cpu_expert_layers: routed expert layers a MoE family keeps in CPU RAM; None is the runtime default."""
    from core.inference import audio_cpp_moe

    split = audio_cpp_moe.expert_split(family, size_bytes, gguf_path)
    if split is not None:
        if cpu_expert_layers is None:
            cpu_expert_layers = audio_cpp_moe.default_cpu_layers(family)
        return audio_cpp_moe.resident_gb(split, family, cpu_expert_layers)
    weights_gb = size_bytes / (1024**3)
    backend = _runtime_backend()

    def pick(cuda, vulkan):
        # Not installed, or HIP/CPU: take both CUDA and Vulkan; the larger wins.
        return {"cuda": [cuda], "vulkan": [vulkan]}.get(backend, [cuda, vulkan])

    generics = (
        [_GENERIC_PROFILE]
        if family in _UNBOUNDED_FAMILIES
        else pick(_GENERIC_PROFILE, _VULKAN_GENERIC_PROFILE)
    )
    generic = max(weights_gb * per_weight + fixed for per_weight, fixed in generics)
    profile = _MEASURED_PROFILES.get(family or "")
    if profile is None or (family in _NOT_BEFORE_AMPERE and _may_have_pre_ampere_nvidia_card()):
        return round(generic, 2)
    profiles = pick(profile, _VULKAN_PROFILES[family]) if family in _VULKAN_PROFILES else [profile]
    lines = [_profile_line(profile, weights_gb) for profile in profiles]
    measured = max(weights_gb * per_weight + fixed for per_weight, fixed, _largest in lines)
    measured_up_to_gb = min(_profile_lines(profile)[-1][2] for profile in profiles)
    return round(measured if weights_gb <= measured_up_to_gb else max(measured, generic), 2)


def grows_with_script(model) -> bool:
    return getattr(model, "family", None) in _LONG_SCRIPT_PROFILES


def long_script_warning(model, free_gb: Optional[float]) -> Optional[str]:
    """free_gb is read with the model loaded, so its weights are already taken."""
    if free_gb is None or not grows_with_script(model):
        return None
    weights_gb = model.size_bytes / (1024**3)

    def need_gb(profiles):
        per_weight, fixed, _largest = _profile_line(profiles[model.family], weights_gb)
        return weights_gb * per_weight + fixed

    words_300_gb = need_gb(_MEASURED_PROFILES) - weights_gb
    words_600_gb = need_gb(_LONG_SCRIPT_PROFILES) - weights_gb
    clip_gb = need_gb(_VOICE_CLIP_PROFILES)
    if free_gb >= words_600_gb + clip_gb:
        return None

    def words(available_gb):
        fit = 300 + 300 * (available_gb - words_300_gb) / (words_600_gb - words_300_gb)
        return int(fit // 50) * 50

    speak, clone = words(free_gb), words(free_gb - clip_gb)
    start = f"{model.display_name} uses more GPU memory for longer scripts. "
    if speak <= 0:
        return start + f"Only {free_gb:.1f} GB is free, which may not be enough for a short one."
    if free_gb >= words_600_gb:
        return (
            f"{model.display_name} uses more GPU memory for voice cloning. The {free_gb:.1f} GB still "
            f"free is enough for about {clone} words when cloning from a 30-second clip. Split longer "
            "scripts."
        )
    cloning = (
        f"or about {clone} when cloning from a 30-second clip"
        if clone > 0
        else "but may not be enough to clone from a 30-second clip"
    )
    return (
        start + f"The {free_gb:.1f} GB still free is enough for about {speak} words, {cloning}. "
        "Split longer scripts."
    )


def _profile_lines(profile: tuple) -> tuple:
    return profile if isinstance(profile[0], tuple) else (profile,)


def _profile_line(profile: tuple, weights_gb: float) -> tuple:
    lines = _profile_lines(profile)
    return next((line for line in lines if weights_gb <= line[2]), lines[-1])


def smaller_variants(
    model,
    *,
    free_gb: Optional[float] = None,
    limit: int = 3,
    cpu_expert_layers: Optional[int] = None,
) -> list[dict]:
    """Lower-estimate variants fitting free_gb, largest estimate first; byte size misorders (ACE-Step)."""
    if model is None:
        return []
    from core.inference.audio_cpp_models import quant_label, resolve

    extra = 0
    for companion in getattr(model, "companions", ()) or ():
        try:
            found = resolve(companion.id, companion.variant, network = False)
        except Exception:  # noqa: BLE001 - an unknown companion counts as nothing
            found = None
        extra += found.size_bytes if found is not None else 0
    family = getattr(model, "family", None)
    current = estimate_resident_gb(
        model.size_bytes + extra, family, cpu_expert_layers = cpu_expert_layers
    )
    rows = []
    for variant in sorted(model.variants, key = lambda v: v.size_bytes, reverse = True):
        estimate = estimate_resident_gb(
            variant.size_bytes + extra, family, cpu_expert_layers = cpu_expert_layers
        )
        if (
            not 0 < variant.size_bytes < model.size_bytes
            or estimate >= current
            or (free_gb is not None and estimate > free_gb)
        ):
            continue
        label = variant.label or quant_label(variant.main_file)
        rows.append(
            {
                "variant": variant.key,
                "label": label,
                "size_bytes": variant.size_bytes,
                "estimate_gb": estimate,
            }
        )
    return rows[:limit]


def offload_options(model) -> list[str]:
    if model is None:
        return []
    from core.inference.audio_cpp_models import runtime_spec

    spec = runtime_spec(model.family) or {}
    session = (spec.get("options") or {}).get("session") if isinstance(spec, dict) else None
    return [
        str(option["name"])
        for option in session or ()
        if isinstance(option, dict) and "expert" in str(option.get("name") or "")
    ]


def classify_audio_cpp_failure(
    text: str,
    *,
    backend: Optional[str] = None,
    model = None,
    runtime_status: Optional[int] = None,
    free_gb: Optional[float] = None,
    required_gb: Optional[float] = None,
    serving: bool = False,
    cpu_expert_layers: Optional[int] = None,
) -> Optional[AudioCppFailure]:
    """cpu_expert_layers: the expert layers a refused MoE placement already sized in CPU RAM."""
    raw = str(text or "")
    lowered = raw.lower()
    for code, pattern in _PATTERNS:
        # A CUDA build prints its CUDA init failure on CPU launches too.
        if code == "gpu_unavailable" and backend in (None, "cpu"):
            continue
        match = pattern.search(lowered)
        if match is None:
            continue
        capacity = (
            code == "out_of_memory" and runtime_status is not None and 400 <= runtime_status < 500
        )
        placement = "no single gpu" in lowered
        on_cpu = code == "out_of_memory" and backend == "cpu"
        from core.inference.audio_cpp_moe import MOE_FAMILIES

        # Placement already sized every expert layer in CPU RAM, so offload cannot help.
        policy = MOE_FAMILIES.get(getattr(model, "family", None) or "")
        moe = policy is not None and cpu_expert_layers is not None
        moe = moe and cpu_expert_layers >= policy.layers
        key = (
            ("placement_moe" if moe else "placement")
            if placement
            else "capacity" if capacity else code
        )
        if key in ("capacity", "out_of_memory"):
            if (serving or runtime_status is not None) and grows_with_script(model):
                key = "long_script"
            if on_cpu:
                key += "_cpu"
        need = ""
        if placement and required_gb is not None:
            digits = 2 if free_gb is not None and f"{required_gb:.1f}" == f"{free_gb:.1f}" else 1
            need = f" It needs about {required_gb:.{digits}f} GB of GPU memory while running"
            need += (
                f", and the most free on one GPU is {free_gb:.{digits}f} GB."
                if free_gb is not None
                else "."
            )
        message = _MESSAGES[key].format(
            name = getattr(model, "display_name", None) or "This model", need = need
        )
        # "device": already on CPU, so suggesting the CPU can't help.
        extras: dict = {"device": "cpu"} if on_cpu else {}
        if code == "out_of_memory" and not capacity:
            # A refused MoE placement already counted every expert layer on the CPU.
            all_cpu = policy.layers if placement and moe else None
            if variants := smaller_variants(
                model, free_gb = free_gb, cpu_expert_layers = all_cpu
            ):
                extras["smaller_variants"] = variants
                listed = ", ".join(
                    f"{row['label']} (~{row['estimate_gb']:.1f} GB)" for row in variants
                )
                message += f" Smaller variants: {listed}."
            if not (placement and moe) and (offload := offload_options(model)):
                extras["offload_options"] = offload
                message += f" This model can offload experts: set {' or '.join(offload[:2])}."
        if code not in _STUDIO_CODES and not placement:
            start = raw.rfind("\n", 0, match.start()) + 1
            end = raw.find("\n", match.end())
            line = sanitize_runtime_tail(raw[start : end if end >= 0 else len(raw)], 200)
            if line:
                message += f" Details: {line}"
        return AudioCppFailure(code, message, 400 if capacity else _STATUS.get(code, 503), extras)
    return None


def problem_http_exception(problem: str, model = None):
    from fastapi import HTTPException

    failure = classify_audio_cpp_failure(problem, model = model)
    if failure is None:
        return HTTPException(status_code = 501, detail = problem)
    return HTTPException(status_code = failure.status, detail = failure.detail())
