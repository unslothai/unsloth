# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""audiocpp GGUF models; only resolve() parses ids. The server can't detect the family, so Studio reads it."""

from __future__ import annotations

import contextvars
import hashlib
import io
import json
import math
import os
import re
import struct
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Optional, Sequence

from core.inference import audio_cpp_spec_packages as spec_packages
from core.inference.audio_cpp_option_table import (
    ACE_STEP_BASE_NAME,
    ENUM_PRESETS,
    OPTION_RENAMES,
    STUDIO_OPTION_LISTS,
    OptionRule,
    rules_for,
)
from core.inference.audio_cpp_voices import (
    SPEAKER_FILE_OPTION,
    SPEAKER_OPTIONS,
    VOICES_BESIDE,
    Listed,
    beside,
    speaker_files,
    voice_option,
    voices_for,
)
from loggers import get_logger
from utils.gguf_archs import llama_cpp_architectures
from utils.paths.path_utils import left_unread_in_a_list
from utils.scan_memo import in_scan_memo, memoized, scan_memo_active
from utils.utils import hf_env_offline

logger = get_logger(__name__)

AUDIO_CPP_REPO = "audio-cpp/audio.cpp-gguf"
AUDIO_CPP_ARCHITECTURE = "audiocpp"
_UMBRELLA_PREFIX = AUDIO_CPP_REPO.lower() + "/"

AUDIO_CPP_TTS_AUDIO_TYPE = "audiocpp_tts"
AUDIO_CPP_MUSIC_AUDIO_TYPE = "audiocpp_music"
AUDIO_CPP_SEP_AUDIO_TYPE = "audiocpp_sep"
AUDIO_CPP_AUDIO_TYPES = frozenset(
    (AUDIO_CPP_TTS_AUDIO_TYPE, AUDIO_CPP_MUSIC_AUDIO_TYPE, AUDIO_CPP_SEP_AUDIO_TYPE)
)
_AUDIO_TYPE_BY_TASK = {
    "tts": AUDIO_CPP_TTS_AUDIO_TYPE,
    "music": AUDIO_CPP_MUSIC_AUDIO_TYPE,
    "sep": AUDIO_CPP_SEP_AUDIO_TYPE,
}


def audio_type_for_task(task: Optional[str]) -> Optional[str]:
    return _AUDIO_TYPE_BY_TASK.get(task or "")


AUDIO_TOOL_IDS = (
    *("speak", "clone", "design", "edit", "convert"),
    *("music", "sounds", "separate", "clean", "transcribe"),
)

HUB_TASKS = {
    "tts": "text-to-speech",
    "music": "text-to-audio",
    "asr": "automatic-speech-recognition",
    "sep": "audio-to-audio",
}

DEFAULT_AUDIO_CPP_STT_MODEL = f"{AUDIO_CPP_REPO}/Qwen3-ASR-0.6B-GGUF"


@dataclass(frozen = True)
class AudioCppPackageVariant:
    key: str
    files: tuple[str, ...]
    session_options: dict = field(default_factory = dict, hash = False, compare = False)
    primary: str = ""
    label: Optional[str] = None


@dataclass(frozen = True)
class WorkflowBinding:
    server_task: str
    endpoint: str
    route: Optional[str] = None
    inputs: tuple[str, ...] = ()


@dataclass(frozen = True)
class CloneSpec:
    """Transcript of the clip: required, optional or unused"""

    reference_text: str = "optional"
    # Options the runtime spec omits but the family reads; validated like spec options.
    tool_options: tuple[dict, ...] = field(default = (), hash = False)
    # Transcript not needed under (option, values) waivers; under dropped (a subset) it is not sent
    reference_text_waived: tuple[tuple[str, tuple[str, ...]], ...] = ()
    reference_text_dropped: tuple[tuple[str, tuple[str, ...]], ...] = ()
    emotion_audio: bool = False
    language_names: bool = False
    speed: bool = False
    instructions: bool = False
    description: bool = False
    # Option carrying the reference path instead of voice_ref; audio.cpp refuses both at once.
    reference_option: Optional[str] = None


@dataclass(frozen = True)
class EditSpec:
    server_task: str
    # markup (DotTTS tags), sentence (Vevo2) or instructions (FireRedAudio)
    style: str
    source_field: str = "source_audio"
    route: Optional[str] = None
    template: Optional[str] = None
    delivery_template: Optional[str] = None
    max_changes: Optional[int] = None
    # Options Studio fills itself, so Advanced never sends them.
    claims: tuple[str, ...] = ("template_name", "source_text", "target_text", "instruction")


@dataclass(frozen = True)
class ConvertSpec:
    modes: tuple[tuple[str, str], ...] = (("speech", "vc"),)
    builtin_voices: tuple[tuple[str, str], ...] = ()
    pitch: tuple[tuple[str, bool], ...] = ()
    style: bool = False
    # "audio" (audio + voice_ref) or "source_target" (source_audio + target_voice).
    fields: str = "audio"
    # RVC refuses seed as an unknown option.
    seed: bool = True
    source_rate: int = 16000
    target_rate: Optional[int] = 16000
    pitch_options: str = "semitone"
    # Seed-VC speech routes, default first: a session keeps the route it first ran.
    routes: tuple[str, ...] = ()
    tool_options: tuple[dict, ...] = field(default = (), hash = False)
    hidden_options: tuple[str, ...] = ()

    @property
    def target(self) -> str:
        return "builtin" if self.builtin_voices else "audio"

    @property
    def server_tasks(self) -> dict[str, str]:
        return dict(self.modes)


@dataclass(frozen = True)
class SeparationSpec:
    """Changing overlap_option restarts the server"""

    overlap_option: Optional[str] = None
    goal: str = "stems"
    # An s2s answer carries one top-level audio and no named outputs; its file gets this id.
    output: Optional[str] = None
    # Apollo refuses any rate but 44.1 kHz.
    rate: int = 44100
    # Accepted input_sample_rate values; if unset, send the source's, or UniverSR reads the prepared file's rate.
    input_rates: tuple[int, ...] = ()


@dataclass(frozen = True)
class CompanionModel:
    id: str
    variant: str
    session_option: str


MUSIC_MAX_VARIATIONS = 4


@dataclass(frozen = True)
class MusicMode:
    id: str  # song | sfx | edit
    lyrics: str = "unused"  # required | optional | unused
    description: str = "required"  # required | optional
    instrumental: str = "always"  # toggle | always | never
    section_case: Optional[str] = None  # lower ([verse]) | title ([Verse])
    # (min, max, default) seconds
    duration: tuple[float, float, float] = (5.0, 240.0, 30.0)
    approximate: bool = False
    # "batch" (one call) | "sequential" (one call each) | None (one take).
    variations: Optional[str] = None
    actions: tuple[str, ...] = ()
    max_ranges: int = 0
    max_source_s: float = 240.0


@dataclass(frozen = True)
class MusicSpec:
    modes: tuple[MusicMode, ...]
    description_option: Optional[str] = None
    instrumental_lyrics: Optional[str] = None
    edit_rate: Optional[int] = None
    rtf: float = 4.0
    # A model that ends the song itself gets no length budget; the runtime caps it at this many s.
    self_ending_s: Optional[float] = None

    def mode(self, mode_id: Optional[str]) -> Optional[MusicMode]:
        return next((m for m in self.modes if m.id == mode_id), None)


_STABLE_AUDIO_SONG = MusicMode("song", duration = (1.0, 120.0, 30.0), variations = "batch")
_STABLE_AUDIO_SFX = MusicMode("sfx", duration = (1.0, 120.0, 8.0), variations = "batch")
# Small's runtime window is 120 s (sample_size / sample_rate): a longer edit comes back cut.
_STABLE_AUDIO_EDIT = MusicMode(
    "edit", actions = ("inpaint", "restyle"), max_ranges = 8, max_source_s = 120.0
)
MUSIC_SPECS: dict[str, MusicSpec] = {
    "ace_step": MusicSpec(
        (
            MusicMode(
                "song",
                lyrics = "optional",
                instrumental = "toggle",
                section_case = "lower",
                duration = (5.0, 600.0, 30.0),
            ),
            # "continue" (the runtime's "complete") is base-only upstream; with_variant adds it.
            MusicMode(
                "edit",
                actions = ("repaint", "extend", "cover"),
                max_ranges = 1,
                max_source_s = 600.0,
            ),
        ),
        instrumental_lyrics = "[Instrumental]",
        edit_rate = 48000,
        rtf = 2.0,
    ),
    "stable_audio": MusicSpec(
        (_STABLE_AUDIO_SONG, _STABLE_AUDIO_EDIT),
        edit_rate = 44100,
        rtf = 1.0,
    ),
    "heartmula": MusicSpec(
        (MusicMode("song", lyrics = "required", instrumental = "never"),),
        description_option = "tags",
    ),
    "midashenglm_gen": MusicSpec(
        # The spec allows 163.84 s, but the runtime drops the connection past ~81 s (2048 frames).
        (
            MusicMode("song", duration = (1.0, 80.0, 30.0), variations = "sequential"),
            MusicMode("sfx", duration = (1.0, 80.0, 10.0), variations = "sequential"),
        ),
        rtf = 2.0,
    ),
    "controlfoley": MusicSpec(
        (MusicMode("sfx", duration = (1.0, 60.0, 8.0), variations = "sequential"),),
        rtf = 2.0,
    ),
    "minimax_music3": MusicSpec(
        (
            MusicMode(
                "song",
                lyrics = "required",
                instrumental = "never",
                section_case = "lower",
                duration = (5.0, 360.0, 30.0),
                approximate = True,
            ),
        ),
    ),
    "yue2": MusicSpec(
        (
            MusicMode(
                "song",
                lyrics = "optional",
                instrumental = "toggle",
                section_case = "title",
                approximate = True,
            ),
        ),
        description_option = "style",
        # Empty lyrics still sing; only this tag stays wordless.
        instrumental_lyrics = "[Instrumental]",
        rtf = 6.0,
        # Any length budget cut songs mid-verse (#13337); upstream's cap is 9000 frames = 360 s.
        self_ending_s = 360.0,
    ),
}


def _stable_audio_music(names: Iterable[str]) -> MusicSpec:
    spec = MUSIC_SPECS["stable_audio"]
    text = " ".join(names).lower()
    if re.search(r"(^|[-_ /.])sfx([-_ /.]|$)", text):
        return replace(spec, modes = (_STABLE_AUDIO_SFX,), edit_rate = None)
    if "medium" in text:
        # arXiv 2605.17991, table 1.
        return replace(
            spec,
            modes = (
                replace(_STABLE_AUDIO_SONG, duration = (1.0, 380.0, 30.0)),
                replace(_STABLE_AUDIO_SFX, duration = (1.0, 380.0, 8.0)),
                replace(_STABLE_AUDIO_EDIT, max_source_s = 380.0),
            ),
        )
    return spec


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def music_with_spec_bounds(
    music: Optional[MusicSpec], raw_options: Sequence[Any]
) -> Optional[MusicSpec]:
    if music is None:
        return None
    low = high = None
    for item in raw_options:
        if isinstance(item, dict) and item.get("name") == "duration_sec":
            low, high = item.get("min"), item.get("max")
            break
    if not _is_number(low) and not _is_number(high):
        return music
    modes = []
    for mode in music.modes:
        if mode.id == "edit":
            modes.append(mode)
            continue
        lo, hi, default = mode.duration
        if _is_number(low):
            lo = max(lo, float(low))
        if _is_number(high):
            hi = min(hi, float(high))
        if hi < lo:
            hi = lo
        modes.append(replace(mode, duration = (lo, hi, min(hi, max(lo, default)))))
    return replace(music, modes = tuple(modes))


_CLONE_INPUTS = ("text", "reference", "reference_text", "language")


def option_matches(pairs: Iterable[tuple[str, Iterable[str]]], options: Optional[dict]) -> bool:
    options = options or {}
    for name, values in pairs:
        if name in options:
            value = options[name]
            text = ("true" if value else "false") if isinstance(value, bool) else str(value)
            if text.strip().lower() in values:
                return True
    return False


_TRANSCRIBE = WorkflowBinding("asr", "transcriptions", None, ("audio",))


def _bindings_for(
    task: str,
    server_task: Optional[str],
    family: Any = None,
) -> dict[str, WorkflowBinding]:
    if task == "tts":
        bindings: dict[str, WorkflowBinding] = {}
        if getattr(family, "speaks", True):
            bindings["speak"] = WorkflowBinding(
                server_task or "tts", "speech", None, ("text", "instruct", "language", "voice")
            )
        clone = getattr(family, "clone", None)
        if clone is not None:
            bindings["clone"] = WorkflowBinding(server_task or "tts", "speech", None, _CLONE_INPUTS)
        edit = getattr(family, "edit", None)
        if edit is not None:
            bindings["edit"] = WorkflowBinding(
                edit.server_task, "tasks", edit.route, ("source", "text", "reference_text")
            )
        convert = getattr(family, "convert", None)
        if convert is not None:
            bindings["convert"] = WorkflowBinding(
                convert.modes[0][1], "tasks", None, ("source", "target", "source_text")
            )
        if getattr(family, "also_transcribes", False):
            bindings["transcribe"] = _TRANSCRIBE
        return bindings
    if task == "music":
        return {
            "music": WorkflowBinding("gen", "tasks", None, ("text", "lyrics", "duration_seconds"))
        }
    if task == "asr":
        return {"transcribe": _TRANSCRIBE}
    if task == "sep":
        return {"separate": WorkflowBinding(server_task or "sep", "tasks", None, ("audio",))}
    return {}


def tools_of(model: Any) -> tuple[str, ...]:
    found = set(model.workflows)
    if "speak" in found and model.design:
        found.add("design")
        if model.design == "required":
            found.discard("speak")
    if "music" in found and model.music is not None:
        modes = {mode.id for mode in model.music.modes}
        if "sfx" in modes:
            found.add("sounds")
            if "song" not in modes:
                found.discard("music")
    if "separate" in found and getattr(model.separation, "goal", None) in ("voice", "restore"):
        found.discard("separate")
        found.add("clean")
    return tuple(tool for tool in AUDIO_TOOL_IDS if tool in found)


@dataclass(frozen = True)
class AudioCppFamily:
    family: str
    task: str
    # audiocpp_server task, if not the Studio task's default (e.g. vdes for a voice-design package).
    server_task: Optional[str] = None
    # Phonemizes with eSpeak-ng, so it needs a bundle built with AUDIOCPP_STATIC_ESPEAK.
    needs_espeak: bool = False
    # An options dict here merges under the request's own options.
    request_defaults: dict = field(default_factory = dict, hash = False, compare = False)
    model_options: dict = field(default_factory = dict, hash = False, compare = False)
    package: tuple[AudioCppPackageVariant, ...] = ()
    package_quants: Optional[tuple[str, Callable[[str, str], AudioCppPackageVariant]]] = None
    options: tuple[dict, ...] = ()
    voices: tuple[str, ...] = ()
    unsupported: Optional[str] = None
    speaks: bool = True
    clone: Optional[CloneSpec] = None
    companions: tuple[CompanionModel, ...] = ()
    edit: Optional[EditSpec] = None
    convert: Optional[ConvertSpec] = None
    separation: Optional[SeparationSpec] = None
    music: Optional[MusicSpec] = field(default = None, hash = False, compare = False)
    design: Optional[str] = None
    also_transcribes: bool = False

    @property
    def tools(self) -> tuple[str, ...]:
        return tools_of(self)

    @property
    def default_server_task(self) -> str:
        if self.server_task:
            return self.server_task
        return "gen" if self.task == "music" else self.task

    @property
    def workflows(self) -> dict[str, WorkflowBinding]:
        return _bindings_for(self.task, self.default_server_task, self)


def _minimax_package(key: str, lm: str, rvq: str, flow: str) -> AudioCppPackageVariant:
    files = (
        "config.json",
        "config/language_model.json",
        "config/rvq_depth_decoder.json",
        "config/condition_encoder.json",
        "config/transformer.json",
        "config/vocoder.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        f"language_model_{lm}.gguf",
        f"rvq_depth_decoder_{rvq}.gguf",
        "condition_encoder.gguf",
        f"transformer_{flow}.gguf",
        "vocoder.gguf",
    )
    return AudioCppPackageVariant(
        key,
        files,
        {
            "minimax_music3.language_model_gguf": f"language_model_{lm}.gguf",
            "minimax_music3.rvq_depth_decoder_gguf": f"rvq_depth_decoder_{rvq}.gguf",
            "minimax_music3.flow_transformer_gguf": f"transformer_{flow}.gguf",
        },
    )


def _yue2_package(key: str, quant: str) -> AudioCppPackageVariant:
    main = f"yue2-3b-{quant}.gguf"
    return AudioCppPackageVariant(
        key,
        (
            "sidecars/yue2-model-config.json",
            "sidecars/yue2-generation-config.json",
            "sidecars/yue2-qwen.tiktoken",
            "sidecars/yue2-vae-config.json",
            main,
            "yue2-vae-f16.gguf",
        ),
        {"yue2.model_gguf": main, "yue2.vae_gguf": "yue2-vae-f16.gguf"},
    )


def _yue2_rs_package(version: str, quant: str) -> AudioCppPackageVariant:
    file = f"{version}/yue2-{version}-{quant}.gguf"
    if version == "rs-ftw-4.6b-v2" and quant == "q8_0":
        label = "Q8_0 · RS-FTW v2 · CC BY-NC-SA 4.0"
    elif version == "rs-ftw-4.6b-v2" and quant == "bf16":
        label = "BF16 · RS-FTW v2 · CC BY-NC-SA 4.0"
    elif version == "rs-ftw-4.6b" and quant == "q8_0":
        label = "Q8_0 · RS-FTW v1 · CC BY-NC-SA 4.0"
    elif version == "rs-ftw-4.6b" and quant == "bf16":
        label = "BF16 · RS-FTW v1 · CC BY-NC-SA 4.0"
    else:
        label = None
    return AudioCppPackageVariant(f"{version}/{quant.upper()}", (file,), primary = file, label = label)


def _opt(name: str, type_: str, description: str, **kw) -> dict:
    return {"name": name, "type": type_, "description": description, **kw}


def _tool(name: str, type_: str, description: str, **kw) -> dict:
    return {
        "name": name,
        "type": type_,
        "description": description,
        "required": False,
        "default": kw.get("default"),
        "min": kw.get("min"),
        "max": kw.get("max"),
        "values": kw.get("values"),
    }


MIOCODEC_FOLDER = "MioCodec-25Hz-44.1kHz-v2-GGUF"

_QWEN3_BASE = AudioCppFamily(
    "qwen3_tts",
    "tts",
    speaks = False,
    clone = CloneSpec(
        "required",
        tool_options = (
            _tool(
                "x_vector_only_mode",
                "bool",
                "Clone the timbre only; the clip's transcript is not needed.",
                default = False,
            ),
        ),
        reference_text_waived = (("x_vector_only_mode", ("true",)),),
        reference_text_dropped = (("x_vector_only_mode", ("true",)),),
        language_names = True,
    ),
)
_CLONE_FAMILIES: tuple[AudioCppFamily, ...] = (
    AudioCppFamily(
        "chatterbox",
        "tts",
        server_task = "clon",
        speaks = False,
        clone = CloneSpec(
            "unused",
            tool_options = (
                _tool(
                    "exaggeration", "float", "Emotion exaggeration.", min = 0.0, max = 2.0, default = 0.5
                ),
                _tool(
                    "guidance_scale",
                    "float",
                    "Classifier-free guidance.",
                    min = 0.0,
                    max = 5.0,
                    default = 0.5,
                ),
            ),
        ),
        # A clon session refuses a conversion ("prepare requires text input"), so Convert loads vc.
        convert = ConvertSpec(
            source_rate = 16000,
            target_rate = 24000,
            tool_options = (
                _tool(
                    "s3gen_cfg_rate",
                    "float",
                    "Classifier-free guidance of the voice decoder.",
                    min = 0.0,
                    max = 3.0,
                    default = 0.7,
                ),
                _tool("num_inference_steps", "int", "Decoder steps.", min = 1, max = 100, default = 10),
            ),
        ),
    ),
    AudioCppFamily("f5_tts", "tts", speaks = False, clone = CloneSpec("required", speed = True)),
    AudioCppFamily(
        "index_tts2",
        "tts",
        speaks = False,
        clone = CloneSpec(
            "unused",
            tool_options = (
                _tool(
                    "emotion_vector",
                    "string",
                    "Eight comma-separated weights: happy, angry, sad, afraid, disgusted, "
                    "melancholic, surprised, calm.",
                ),
                _tool("emotion_alpha", "float", "Emotion strength.", min = 0.0, max = 1.0, default = 1.0),
                _tool(
                    "use_emotion_text", "bool", "Take the emotion from emotion_text.", default = False
                ),
                _tool("emotion_text", "string", "A description of the emotion."),
            ),
            emotion_audio = True,
        ),
    ),
    AudioCppFamily(
        "cosyvoice3",
        "tts",
        speaks = False,
        clone = CloneSpec(
            "required",
            # Required for the default zero_shot template only.
            reference_text_waived = (("template_name", ("cross_lingual", "instruct")),),
            reference_text_dropped = (("template_name", ("cross_lingual",)),),
            instructions = True,
        ),
        convert = ConvertSpec(source_rate = 24000, target_rate = 24000),
    ),
    AudioCppFamily(
        "voxcpm2", "tts", clone = CloneSpec("optional", description = True), design = "optional"
    ),
    AudioCppFamily("fish_audio", "tts", clone = CloneSpec("required")),
    AudioCppFamily(
        "breeze_tts", "tts", clone = CloneSpec("required", description = True), design = "optional"
    ),
    # Its clone instruction takes only fixed attribute words; free text fails the run.
    AudioCppFamily("omnivoice", "tts", clone = CloneSpec("required")),
    AudioCppFamily("voxcpm1", "tts", clone = CloneSpec("required")),
    AudioCppFamily("dots_tts", "tts", clone = CloneSpec("optional")),
    AudioCppFamily("higgs_audio_tts", "tts", clone = CloneSpec("optional")),
    # MOSS ignores a transcript; Irodori refuses one ("unknown Irodori-TTS request option").
    AudioCppFamily("moss_tts_local", "tts", clone = CloneSpec("unused")),
    AudioCppFamily("moss_tts_nano", "tts", clone = CloneSpec("unused")),
    AudioCppFamily("irodori_tts", "tts", clone = CloneSpec("unused"), design = "optional"),
    AudioCppFamily("audio8_tts", "tts", clone = CloneSpec("required")),
    AudioCppFamily("moss_tts_v15", "tts", clone = CloneSpec("unused")),
    AudioCppFamily("moss_ttsd", "tts", clone = CloneSpec("optional")),
    *(
        AudioCppFamily(name, "tts", speaks = False, clone = CloneSpec("required"))
        for name in ("zipvoice", "glm_tts")
    ),
    AudioCppFamily("echo_tts", "tts", server_task = "clon", speaks = False, clone = CloneSpec("unused")),
    AudioCppFamily(
        "confucius4_tts", "tts", server_task = "clon", speaks = False, clone = CloneSpec("unused")
    ),
    # Instruct under tts defaults to instruct_tts, which needs reference audio.
    AudioCppFamily("fireredtts3", "tts", speaks = False, clone = CloneSpec("optional")),
    # FireRedAudio under tts defaults to tts_clone, which needs reference audio.
    AudioCppFamily(
        "firered_audio",
        "tts",
        speaks = False,
        also_transcribes = True,
        clone = CloneSpec("optional"),
        edit = EditSpec(
            "tts",
            "instructions",
            source_field = "audio",
            template = "semantic_edit",
            delivery_template = "acoustic_edit",
            max_changes = 5,
            claims = ("template_name", "instruction"),
        ),
    ),
    # Vevo2 reads a sent transcript as text to speak, so it never gets one.
    AudioCppFamily(
        "vevo2",
        "tts",
        speaks = False,
        clone = CloneSpec("unused"),
        edit = EditSpec("s2s", "sentence", route = "editing"),
        convert = ConvertSpec(
            modes = (("speech", "vc"), ("singing", "svc")),
            pitch = (("speech", True), ("singing", True)),
            style = True,
            fields = "source_target",
            pitch_options = "shift_steps",
            source_rate = 24000,
            target_rate = 24000,
            tool_options = (
                _tool(
                    "num_inference_steps",
                    "int",
                    "Flow matching steps.",
                    min = 1,
                    max = 100,
                    default = 32,
                ),
            ),
        ),
    ),
    # MioCodec's sibling-folder default never matches the umbrella layout.
    AudioCppFamily(
        "miotts",
        "tts",
        speaks = False,
        clone = CloneSpec("unused"),
        companions = (
            CompanionModel(
                f"{AUDIO_CPP_REPO}/{MIOCODEC_FOLDER}", "Q8_0", "miotts.codec_model_path"
            ),
        ),
    ),
    # Both need a reference clip on every run (mira_tts/session.cpp, sopro_tts/session.cpp).
    AudioCppFamily("mira_tts", "tts", speaks = False, clone = CloneSpec("unused")),
    AudioCppFamily("sopro_tts", "tts", speaks = False, clone = CloneSpec("unused")),
    # The spec lists only tts, yet each run needs a reference clip.
    AudioCppFamily("xtts_v2", "tts", speaks = False, clone = CloneSpec("unused")),
    # No built-in voice: without a reference clip many seeds decode to silence.
    AudioCppFamily("zonos3", "tts", speaks = False, clone = CloneSpec("unused")),
)


_CONVERT_FAMILIES: tuple[AudioCppFamily, ...] = (
    AudioCppFamily(
        "rvc",
        "tts",
        server_task = "vc",
        speaks = False,
        convert = ConvertSpec(
            builtin_voices = (
                ("default", "Default"),
                ("manthos", "Manthos"),
                ("chocola", "Chocola"),
                ("fraise", "Fraise"),
            ),
            pitch = (("speech", False),),
            seed = False,
            source_rate = 16000,
            target_rate = None,
            # audio_pad_duration_sec reads as a file option to the run route.
            hidden_options = ("audio_pad_duration_sec", "speaker_id", "pitch_extractor"),
        ),
    ),
    # Speech routes ignore semitone_shift; the V1 speech F0 path fails ("RMVPE is not initialized").
    AudioCppFamily(
        "seed_vc",
        "tts",
        server_task = "vc",
        speaks = False,
        convert = ConvertSpec(
            modes = (("speech", "vc"), ("singing", "svc")),
            pitch = (("singing", True),),
            source_rate = 44100,
            target_rate = 44100,
            routes = ("v2_vc", "v1_whisper_bigvgan_vc", "v1_xlsr_hift_vc"),
            hidden_options = ("f0_condition",),
        ),
    ),
    AudioCppFamily(
        "meanvc2",
        "tts",
        server_task = "vc",
        speaks = False,
        convert = ConvertSpec(source_rate = 16000, target_rate = 16000),
    ),
    AudioCppFamily(
        "tone_color_vc",
        "tts",
        server_task = "vc",
        speaks = False,
        convert = ConvertSpec(source_rate = 22050, target_rate = 22050),
    ),
)


_SPEAKERS = SeparationSpec(goal = "speakers")
_ISOLATE_VOICE = SeparationSpec(goal = "voice", output = "voice", rate = 48000)
_RESTORE = SeparationSpec(goal = "restore", output = "restored")
_RESTORE_48K = SeparationSpec(goal = "restore", output = "restored", rate = 48000)

_SEPARATION_FAMILIES: tuple[AudioCppFamily, ...] = (
    AudioCppFamily("htdemucs", "sep", separation = SeparationSpec()),
    AudioCppFamily("htdemucs_6stems", "sep", separation = SeparationSpec()),
    AudioCppFamily("bs_roformer", "sep", separation = SeparationSpec("num_overlap")),
    AudioCppFamily("mel_band_roformer", "sep", separation = SeparationSpec("num_overlap")),
    AudioCppFamily("tf_gridnet", "sep", separation = _SPEAKERS),
    AudioCppFamily("dialogue_sidon2", "sep", separation = _SPEAKERS),
    # SS splits two speakers; the SE and SR files are s2s (with_variant picks by file name).
    AudioCppFamily("mossformer2", "sep", separation = _SPEAKERS),
    AudioCppFamily("voice_isolator", "sep", server_task = "s2s", separation = _ISOLATE_VOICE),
    AudioCppFamily("apollo", "sep", server_task = "s2s", separation = _RESTORE),
    *(
        AudioCppFamily(name, "sep", server_task = "s2s", separation = _RESTORE_48K)
        for name in ("sidon", "audiosr")
    ),
    AudioCppFamily(
        "universr",
        "sep",
        server_task = "s2s",
        separation = replace(_RESTORE_48K, input_rates = (8000, 12000, 16000, 24000)),
    ),
)


# Table families can be newer than some runtimes, so the runtime check still applies to them.
_RUNTIME_GATED_FAMILIES = frozenset(
    (
        "mira_tts",
        "sopro_tts",
        "xtts_v2",
        "zonos3",
        "ming3_tts",
        "cohere_asr2",
        "voice_isolator",
        "sidon",
        "apollo",
        "audiosr",
        "universr",
        "mossformer2",
        "tf_gridnet",
        "dialogue_sidon2",
    )
)

_MULTI_FILE_PACKAGE = "This model ships as a multi-file package Unsloth Studio cannot load yet."
PACKAGE_INCOMPLETE = "This repository does not publish every file this model package needs."
LOCAL_PACKAGE_INCOMPLETE = "This model needs the other files of its package in the same folder."
_MAKES_VIDEO = "This model makes video, which the Audio page cannot play."

_FAMILY_LIST: tuple[AudioCppFamily, ...] = (
    # eSpeak-ng is linked statically (GPL-3.0-or-later) in the Unsloth bundles.
    AudioCppFamily("kokoro_tts", "tts", needs_espeak = True),
    AudioCppFamily("kitten_tts", "tts", needs_espeak = True),
    AudioCppFamily("piper_tts", "tts", needs_espeak = True),
    AudioCppFamily("inflect_v2", "tts", needs_espeak = True),
    AudioCppFamily(
        "pocket_tts", "tts", request_defaults = {"voice": "alba"}, clone = CloneSpec("unused")
    ),
    # Presets from include/engine/models/supertonic/session.h, which defaults to M1.
    AudioCppFamily(
        "supertonic",
        "tts",
        request_defaults = {"voice": "M1"},
        voices = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"),
    ),
    AudioCppFamily("qwen3_tts", "tts"),
    AudioCppFamily(
        "ming3_tts",
        "tts",
        request_defaults = {"voice": "US_Emma"},
        voices = ("US_Emma", "US_James", "UK_Charlotte", "UK_George"),
        clone = CloneSpec("optional"),
        design = "optional",
    ),
    *_CLONE_FAMILIES,
    *_CONVERT_FAMILIES,
    *(
        AudioCppFamily(name, "tts")
        for name in (
            "chatterbox_turbo",
            "neutts",
            "magpie_tts",
            # Its spec lists clone, but from a short reference clip it may not keep the voice.
            "dramabox",
            "outetts",
            "sanotts",
            "soprano_tts",
        )
    ),
    # voice_samples, unlike voice_ref, caps the clip at the runtime's prompt limit and caches its encoding.
    AudioCppFamily(
        "vibevoice",
        "tts",
        clone = CloneSpec("unused", reference_option = "voice_samples"),
    ),
    AudioCppFamily(
        "moss_voicegen",
        "tts",
        server_task = "vdes",
        request_defaults = {
            "options": {
                "instruct": "A warm, clear, natural adult voice speaking at a relaxed pace."
            }
        },
        design = "required",
    ),
    AudioCppFamily(
        "ace_step",
        "music",
        music = MUSIC_SPECS["ace_step"],
        # The spec declares no request options; these are the ones loader.cpp reads.
        options = (
            _opt("bpm", "int", "Tempo in beats per minute.", min = 30, max = 300),
            _opt("keyscale", "string", "Key and scale, e.g. A minor."),
            _opt(
                "timesignature",
                "enum",
                "Beats per bar.",
                values = ["2", "3", "4", "6"],
            ),
            _opt("negative_prompt", "string", "What to avoid."),
            _opt("sampler_mode", "enum", "Diffusion sampler.", values = ["euler", "heun"]),
            _opt(
                "num_inference_steps",
                "int",
                "Diffusion denoising steps.",
                min = 1,
                max = 20,
                default = 8,
            ),
            _opt("guidance_scale", "float", "Diffusion guidance scale.", min = 0.0),
            _opt("shift", "float", "Timestep shift.", min = 1.0, max = 5.0),
        ),
    ),
    AudioCppFamily(
        "stable_audio",
        "music",
        music = MUSIC_SPECS["stable_audio"],
        options = (
            _opt(
                "sampler",
                "enum",
                "Diffusion sampler.",
                values = ["pingpong", "euler"],
            ),
            _opt(
                "num_inference_steps",
                "int",
                "Diffusion denoising steps.",
                min = 1,
                max = 100,
                default = 8,
            ),
            _opt(
                "guidance_scale", "float", "Classifier-free guidance scale.", min = 0.0, default = 1.0
            ),
            _opt("apg_scale", "float", "Adaptive projected guidance scale.", min = 0.0, default = 1.0),
            _opt("negative_prompt", "string", "What to avoid."),
        ),
    ),
    *(
        AudioCppFamily(name, "music", music = MUSIC_SPECS[name])
        for name in ("heartmula", "midashenglm_gen", "controlfoley")
    ),
    AudioCppFamily(
        "minimax_music3",
        "music",
        music = MUSIC_SPECS["minimax_music3"],
        package = (
            _minimax_package("Q4_0", "q4_0", "q8_0", "q4_0"),
            _minimax_package("Q8_0", "q8_0", "q8_0", "q8_0"),
            _minimax_package("BF16", "bf16", "bf16", "bf16"),
        ),
        # The runtime's current spec; the one embedded in the published GGUFs predates it.
        options = (
            _opt(
                "num_inference_steps",
                "int",
                "Flow matching Euler steps per chunk.",
                min = 1,
                default = 30,
            ),
            _opt(
                "guidance_scale",
                "float",
                "Flow transformer classifier-free guidance scale.",
                min = 0.0,
                default = 1.7,
            ),
            _opt(
                "ar_guidance_scale",
                "float",
                "Autoregressive semantic and depth CFG scale.",
                min = 0.0,
                default = 1.5,
            ),
            _opt(
                "top_k",
                "int",
                "Top-k sampling for semantic and residual code sampling.",
                min = 1,
                default = 50,
            ),
        ),
    ),
    AudioCppFamily(
        "yue2",
        "music",
        music = MUSIC_SPECS["yue2"],
        package = (
            _yue2_package("Q8_0", "q8_0"),
            _yue2_package("BF16", "bf16"),
            _yue2_package("Q4_0", "q4_0"),
            *(
                _yue2_rs_package(version, quant)
                for version in ("rs-ftw-4.6b-v2", "rs-ftw-4.6b")
                for quant in ("q8_0", "bf16")
            ),
        ),
        package_quants = (r"(?:^|/)yue2-3b-((?:q\d\w*|bf16|f16|f32))\.gguf$", _yue2_package),
        options = (
            _opt(
                "cot",
                "enum",
                "Symbolic planning route. off skips ABC generation; melody/full generate ABC before music tokens.",
                values = ["off", "melody", "full"],
                default = "full",
            ),
            _opt("num_inference_steps", "int", "NAR midpoint ODE steps.", min = 1, default = 8),
            _opt(
                "guidance_scale",
                "float",
                "Semantic classifier-free guidance scale.",
                min = 0.0,
                max = 20.0,
            ),
            _opt(
                "semantic_temperature",
                "float",
                "Semantic codec sampling temperature.",
                min = 0.0,
                max = 5.0,
            ),
            _opt(
                "semantic_top_p",
                "float",
                "Semantic codec nucleus sampling probability.",
                min = 0.0,
                max = 1.0,
            ),
            _opt("semantic_top_k", "int", "Semantic codec top-k sampling limit.", min = 1),
        ),
    ),
    # The default chunking loads a Silero VAD the Unsloth bundles do not ship; fixed windows need none.
    AudioCppFamily(
        "sense_asr",
        "asr",
        model_options = {"default_request_options": {"audio_chunk_mode": "fixed"}},
    ),
    # Full context fails past ~400 s encoder ceiling; windows drop about a third of words.
    AudioCppFamily(
        "parakeet_tdt",
        "asr",
        model_options = {
            "session_options": {
                "parakeet_tdt.offline_mode": "auto",
                "parakeet_tdt.audio_chunk_threshold_sec": "390",
            }
        },
    ),
    *(
        AudioCppFamily(name, "asr")
        for name in (
            "qwen3_asr",
            "canary_asr",
            "citrinet_asr",
            "cohere_asr",
            "cohere_asr2",
            "higgs_audio_stt",
            "granite5asr",
            "kroko_asr",
            "moonshine_asr",
            "moss_transcribe_diarize",
            "nemotron_asr",
            "niagara_asr",
            "voxtral_realtime",
            "vibevoice_asr",
            "vibevoice_asr_streaming",
            "hviske_asr",
            "fun_asr_nano",
            "confucius4_r2t2",
            "audio8_asr",
        )
    ),
    *_SEPARATION_FAMILIES,
    *(
        AudioCppFamily(
            name,
            "",
            unsupported = reason,
        )
        for name, reason in (
            ("auk", _MULTI_FILE_PACKAGE),
            *(
                (name, _MAKES_VIDEO)
                for name in (
                    *("ditto", "talkinghead", "latentsync", "soulx_flashhead"),
                    *("liveavatar", "minimax_h3"),
                )
            ),
            (
                "vibeasr",
                "These files need a conversion step before audio.cpp can load them, which Unsloth "
                "Studio does not run.",
            ),
            (
                "vieneu_v3_turbo",
                "VieNeu reads SEA-G2P phonemes, not plain text, and Unsloth Studio cannot write "
                "those yet.",
            ),
            (
                "yingmusic_singer_plus",
                "YingMusic Singer needs a melody recording and a reference voice, which the Music "
                "page cannot take yet.",
            ),
            (
                "mulacover",
                "MuLaCover needs a song to cover, which the Music page cannot send it yet.",
            ),
            (
                "soulx_singer",
                "SoulX Singer needs a reference voice and a sung or written melody, which the Music "
                "page cannot take yet.",
            ),
            (
                "index_echo",
                "Index-Echo writes translated subtitles, not a transcript, so Unsloth Studio does "
                "not offer it for transcription.",
            ),
            (
                "fish_realtime",
                "This model answers spoken questions rather than writing down what was said.",
            ),
        )
    ),
    AudioCppFamily(
        "miocodec",
        "",
        unsupported = "MioCodec is the codec MioTTS loads with; pick MioTTS to use it.",
    ),
    *(
        AudioCppFamily(
            name, "", unsupported = f"{what} models are not supported in Unsloth Studio yet."
        )
        for names, what in (
            (("qwen3_forced_aligner", "mms_forced_aligner"), "Forced-alignment"),
            (("sortformer_diar", "sortformer_diar_v2", "nemotron_3_diar"), "Speaker diarization"),
            (("pulsevad", "silero_vad", "marblenet_vad"), "Voice activity detection"),
            (("muscriptor", "sheetsage2"), "Music transcription"),
        )
        for name in names
    ),
    AudioCppFamily(
        "personaplex",
        "",
        unsupported = "PersonaPlex is a voice conversation model, which Unsloth Studio does not "
        "support yet.",
    ),
    AudioCppFamily(
        "sam_audio",
        "",
        unsupported = "SAM Audio needs a prompt marking the sound to keep, which Unsloth Studio "
        "cannot give it yet.",
    ),
    AudioCppFamily(
        "samsone",
        "",
        unsupported = "SAMSONE describes audio rather than transcribing speech, so Unsloth Studio "
        "does not offer it for transcription.",
    ),
)

FAMILIES: dict[str, AudioCppFamily] = {f.family: f for f in _FAMILY_LIST}

_DOTS_EDIT = EditSpec("tts", "markup", template = "edit")

# Sessions refuse any backend but CPU ("Niagara ASR CPU variants require --backend cpu").
CPU_ONLY_FAMILIES: frozenset[str] = frozenset({"niagara_asr"})

_SPEC_TO_SERVER_TASK = {
    "music": "gen",
    "sfx": "gen",
    "edit": "gen",
    "clone": "clon",
    "design": "vdes",
    "speaker": "spk",
}
_TASK_NAMES = {
    "align": "Forced-alignment",
    "diar": "Speaker diarization",
    "sep": "Source separation",
    "vad": "Voice activity detection",
    "midi": "Music transcription",
    "s2s": "Speech-to-speech",
    "spk": "Speaker embedding",
    "turn": "Turn detection",
    "clon": "Voice cloning",
    "vdes": "Voice design",
}


def recommended_gguf_files(spec: Optional[dict]) -> tuple[str, ...]:
    packages = spec_packages.spec_packages(spec)
    package = next((p for p in packages if p.recommended), None) or next(
        (p for p in packages if p.default), None
    )
    return tuple(f.rsplit("/", 1)[-1] for f in package.gguf_files) if package else ()


def _spec_music(tasks: Sequence[str], request: Optional[list]) -> MusicSpec:
    names = {str(o.get("name")) for o in request or [] if isinstance(o, dict)}
    sings = "lyrics" in names
    modes = []
    if "music" in tasks or "sfx" not in tasks:
        modes.append(
            MusicMode(
                "song",
                lyrics = "optional" if sings else "unused",
                instrumental = "toggle" if sings else "always",
            )
        )
    if "sfx" in tasks:
        modes.append(MusicMode("sfx", duration = (1.0, 60.0, 8.0)))
    return MusicSpec(tuple(modes))


def _enhances(spec: Optional[dict]) -> bool:
    """Only s2s specs with audio_enhancement run on Separate, not voice chat or prompted separation."""
    capabilities = (spec or {}).get("capabilities")
    s2s = capabilities.get("s2s") if isinstance(capabilities, dict) else None
    return isinstance(s2s, list) and "audio_enhancement" in s2s


def _described_voice(request: Optional[list]) -> Optional[str]:
    for option in request or []:
        if (
            isinstance(option, dict)
            and option.get("name") in ("instruct", "instruction", "voice_description")
            and str(option.get("type") or "string").lower() == "string"
        ):
            return "required" if option.get("required") else "optional"
    return None


_TRANSCRIPT_IS_A_HINT = frozenset({"ming3_audio", "plapre"})


def _family_from_spec_tasks(
    family: str,
    spec: Optional[dict],
    label: Optional[str] = None,
) -> AudioCppFamily:
    """The spec may be newer than the installed runtime, so families it does not load are refused here."""
    tasks = [str(t).lower() for t in (spec or {}).get("tasks") or [] if isinstance(t, str)]
    # ``edit`` is a music edit for some families and a speech edit for others, so it names no page.
    tokens = [_SPEC_TO_SERVER_TASK.get(t, t) for t in tasks if t != "edit"] or tasks
    request = ((spec or {}).get("options") or {}).get("request") or None
    request = request if isinstance(request, list) else None
    # Order matters: speech first, then music, then transcription; a clone-only family offers Clone alone.
    for token in ("tts", "vdes", "gen", "asr", "clon", "sep", "s2s"):
        if token not in tokens or (token == "s2s" and not _enhances(spec)):
            continue
        if runtime_knows_family(family) is False:
            return AudioCppFamily(
                family,
                "",
                unsupported = f"{label or family} needs a newer audio runtime than the one installed.",
            )
        if token in ("tts", "vdes", "clon"):
            clone = None
            if "clon" in tokens:
                # Clone always sends a reference, and a family that declares reference_text then needs it.
                names = {str(o.get("name")) for o in request or [] if isinstance(o, dict)}
                text = "optional" if request is None else "unused"
                if family in _TRANSCRIPT_IS_A_HINT:
                    text = "optional"
                elif "reference_text" in names:
                    text = "required"
                clone = CloneSpec(text)
            if token == "clon":
                return AudioCppFamily(family, "tts", server_task = "clon", speaks = False, clone = clone)
            design = _described_voice(request) if "vdes" in tokens else None
            if design and token == "vdes":
                design = "required"
            return AudioCppFamily(
                family,
                "tts",
                server_task = token,
                clone = clone,
                design = design,
                also_transcribes = "asr" in tokens,
            )
        if token == "gen":
            music = _spec_music(tasks, request)
            return AudioCppFamily(family, "music", server_task = "gen", music = music)
        if token == "sep":
            return AudioCppFamily(family, "sep", separation = SeparationSpec())
        if token == "s2s":
            return AudioCppFamily(family, "sep", server_task = "s2s", separation = _RESTORE)
        return AudioCppFamily(family, "asr", server_task = "asr")
    if tokens:
        what = _TASK_NAMES.get(tokens[0])
        if tokens[0] in ("vc", "svc"):
            message = "Unsloth Studio doesn't support voice conversion models yet."
        elif what:
            message = f"{what} models are not supported in Unsloth Studio yet."
        else:
            message = f"Unsloth Studio does not support the '{tokens[0]}' task yet."
        return AudioCppFamily(family, "", unsupported = message)
    return AudioCppFamily(
        family,
        "",
        unsupported = f"Unsloth Studio does not know what the model family '{family}' does.",
    )


def family_policy(
    family: str,
    spec: Optional[dict] = None,
    names: Iterable[str] = (),
    label: Optional[str] = None,
) -> AudioCppFamily:
    """Names pick the Qwen3-TTS kind: CustomVoice needs a speaker, VoiceDesign designs one, Base only clones."""
    if family in _RUNTIME_GATED_FAMILIES and runtime_knows_family(family) is False:
        return AudioCppFamily(
            family,
            "",
            unsupported = f"{label or family} needs a newer audio runtime than the one installed.",
        )
    policy = FAMILIES.get(family) or _family_from_spec_tasks(family, spec, label)
    names = [name.lower() for name in names]
    if family == "qwen3_tts":
        kinds = ("voicedesign", "voice-design", "customvoice", "custom-voice", "base")
        text = next((name for name in names if any(kind in name for kind in kinds)), "")
        if "voicedesign" in text or "voice-design" in text:
            return AudioCppFamily(
                family,
                "tts",
                server_task = "vdes",
                request_defaults = {
                    "options": {
                        "instruct": "A warm, clear, natural adult voice speaking at a relaxed pace."
                    }
                },
                design = "required",
            )
        if "customvoice" in text or "custom-voice" in text:
            # A speaker is mandatory: the package's spk_id table.
            return AudioCppFamily(
                family,
                "tts",
                request_defaults = {"voice": "vivian"},
                voices = (
                    "vivian",
                    "serena",
                    "ryan",
                    "aiden",
                    "ono_anna",
                    "sohee",
                    "uncle_fu",
                    "eric",
                    "dylan",
                ),
            )
        if "base" in text:
            return _QWEN3_BASE
    if family == "stable_audio" and policy.music is not None:
        return replace(policy, music = _stable_audio_music(names))
    text = " ".join(names)
    if family == "fireredtts3" and re.search(r"(^|[-_ /])base([-_ ./]|$)", text):
        return replace(policy, server_task = "clon")
    if family == "irodori_tts" and re.search("500m", text):
        return replace(policy, design = None)
    if family == "cosyvoice3" and "vc" not in ((spec or {}).get("tasks") or ()):
        return replace(policy, convert = None)
    if family == "m5_tts":
        if re.search(r"voice[-_]?clone", names[0] if names else ""):
            return replace(policy, server_task = "clon", speaks = False)
        if re.search(r"custom[-_]?voice", names[0] if names else ""):
            return replace(policy, clone = None)
    if family == "dots_tts" and re.search(r"(^|[-_ /])edit([-_ ./]|$)", text):
        # DotTTS-MF and SOAR support speech only.
        return replace(policy, edit = _DOTS_EDIT)
    return policy


# Maps saved Settings keys and earlier subfolder ids to current rows and variants.
_LEGACY_KEYS: dict[str, tuple[str, Optional[str]]] = {
    "audiocpp-kokoro-82m": ("Kokoro-82M-GGUF", None),
    "audiocpp-kitten-tts-mini": ("KittenTTS-GGUF", None),
    "audiocpp-piper-en-us-lessac": ("Piper-TTS-GGUF", None),
    "audiocpp-inflect-micro-v2": ("Inflect-Micro-v2-GGUF", None),
    "audiocpp-pocket-tts-en": ("PocketTTS-GGUF", "english/Q8_0"),
    "audiocpp-moss-tts-nano": ("MOSS-TTS-Nano-100M-GGUF", None),
    "audiocpp-supertonic-3": ("Supertonic-3-GGUF", None),
    "audiocpp-chatterbox-turbo": ("Chatterbox-Turbo-GGUF", None),
    "audiocpp-voxcpm2": ("VoxCPM2-GGUF", None),
    "audiocpp-qwen3-tts-1.7b-customvoice": ("Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF", None),
    "audiocpp-qwen3-tts-1.7b-voicedesign": ("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF", None),
    "audiocpp-ace-step-1.5-turbo": ("ACE-Step1.5-GGUF", "turbo/Q8_0"),
    "audiocpp-ace-step-1.5-base": ("ACE-Step1.5-GGUF", "base/Q8_0"),
    "audiocpp-stable-audio-3-small-music": ("Stable-Audio-3-Small-Music-GGUF", None),
    "audiocpp-qwen3-asr-0.6b": ("Qwen3-ASR-0.6B-GGUF", None),
    "audiocpp-qwen3-asr-1.7b": ("Qwen3-ASR-1.7B-GGUF", None),
    "audiocpp-parakeet-tdt-0.6b-v3": ("Parakeet-TDT-0.6B-v3-GGUF", None),
    "audiocpp-canary-180m-flash": ("Canary-180M-Flash-GGUF", None),
    "audiocpp-moonshine-tiny": ("Moonshine-Streaming-GGUF", "tiny/Q8_0"),
    "audiocpp-moonshine-small": ("Moonshine-Streaming-GGUF", "small/Q8_0"),
    "audiocpp-moonshine-medium": ("Moonshine-Streaming-GGUF", "medium/Q8_0"),
    "audiocpp-nemotron-3.5-asr-0.6b": ("Nemotron-3.5-ASR-Streaming-0.6B-GGUF", None),
}
_LEGACY_SUBFOLDER_VARIANTS = {
    "moonshine-streaming-gguf/tiny": "tiny/Q8_0",
    "moonshine-streaming-gguf/small": "small/Q8_0",
}


@dataclass(frozen = True)
class AudioCppRef:
    id: str
    repo_id: Optional[str]
    folder: str = ""
    variant_hint: Optional[str] = None
    local_path: Optional[str] = None

    @property
    def display_name(self) -> str:
        if self.local_path:
            return Path(self.local_path).stem
        if self.folder:
            return self.folder
        return str(self.repo_id).split("/")[-1]


_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")


def is_legacy_key(identifier: Optional[str]) -> bool:
    return bool(identifier) and str(identifier).strip() in _LEGACY_KEYS


def legacy_keys() -> tuple[str, ...]:
    return tuple(_LEGACY_KEYS)


def is_umbrella_id(identifier: Optional[str]) -> bool:
    if not identifier:
        return False
    text = str(identifier).strip()
    return text in _LEGACY_KEYS or text.lower().startswith(_UMBRELLA_PREFIX)


def parse_identifier(identifier: Optional[str]) -> Optional[AudioCppRef]:
    if not identifier:
        return None
    text = str(identifier).strip().rstrip("/")
    if not text:
        return None
    legacy = _LEGACY_KEYS.get(text)
    if legacy is not None:
        folder, hint = legacy
        return AudioCppRef(f"{AUDIO_CPP_REPO}/{folder}", AUDIO_CPP_REPO, folder, hint)
    if text.lower().startswith(_UMBRELLA_PREFIX):
        rest = text[len(_UMBRELLA_PREFIX) :].replace("\\", "/").strip("/")
        parts = [p for p in rest.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            return None
        folder = parts[0]
        sub = "/".join(parts[1:])
        hint = None
        if sub:
            hint = _LEGACY_SUBFOLDER_VARIANTS.get(f"{folder}/{sub}".lower(), sub)
        return AudioCppRef(f"{AUDIO_CPP_REPO}/{folder}", AUDIO_CPP_REPO, folder, hint)
    if text.lower().endswith(".gguf"):
        from utils.paths.storage_roots import share_outside_account

        if share_outside_account(text):
            return None
        path = Path(text).expanduser()
        try:
            if path.is_file():
                return AudioCppRef(str(path), None, local_path = str(path))
        except OSError:
            return None
        return None
    if _REPO_ID_RE.match(text):
        return AudioCppRef(text, text)
    return None


def split_variant_ref(identifier: str) -> tuple[str, Optional[str]]:
    text = str(identifier or "").strip()
    if ":" in text and not re.match(r"^[A-Za-z]:[\\/]", text):
        base, _, variant = text.rpartition(":")
        if base and variant and not variant.startswith(("/", "\\")):
            return base, variant
    return text, None


_WANTED_KEYS = (
    "general.architecture",
    "audiocpp.model_spec.family",
    "audiocpp.model_spec.json",
)
_EMBEDDED_KEYS = tuple(f"audiocpp.embedded_files.{part}" for part in ("names", "offsets", "data"))
_MAX_EMBEDDED_FILES = 1 << 14
_MAX_EMBEDDED_CONFIG = 1 << 18
_FAMILY_NAME_RE = re.compile(r"[a-z0-9_]+")
_CONFIG_DECIDES = frozenset(("qwen3_tts", "kitten_tts", "gigaam_asr"))


@dataclass(frozen = True)
class AudioCppHeader:
    architecture: Optional[str]
    family: Optional[str]
    spec: Optional[dict] = field(default = None, hash = False, compare = False)
    # False when the read stopped before the header's end: absent keys may lie beyond it.
    complete: bool = True
    source: Optional[str] = field(default = None, compare = False)
    embedded_files: tuple[str, ...] = field(default = (), compare = False)
    config: Optional[dict] = field(default = None, hash = False, compare = False)

    @property
    def lacks_config(self) -> bool:
        return not self.complete and self.family in _CONFIG_DECIDES

    @property
    def is_audio_cpp(self) -> bool:
        architecture = (self.architecture or "").strip().lower()
        if architecture == AUDIO_CPP_ARCHITECTURE:
            return True
        family = (self.family or "").strip().lower()
        if not architecture or not family:
            return False
        return architecture == family or (
            architecture not in llama_cpp_architectures()
            and (family in FAMILIES or runtime_knows_family(family) is True)
        )

    @property
    def known_family(self) -> Optional[str]:
        family = self.family if self.is_audio_cpp else None
        if family == "gigaam_asr" and "vad" in (self.config or {}):
            return "gigaam_vad"
        return family if family and _FAMILY_NAME_RE.fullmatch(family) else None


def parse_header(stream: BinaryIO) -> Optional[AudioCppHeader]:
    """A prefix that ends early returns what was read, with complete=False."""
    from utils.models.gguf_metadata import iter_gguf_kv, read_gguf_counts, read_gguf_string

    try:
        _, kv_count = read_gguf_counts(stream)
    except ValueError:
        return None
    found: dict[str, str] = {}
    embedded: dict[str, Any] = {}
    finished = True
    try:
        for key, vtype in iter_gguf_kv(stream, kv_count):
            if key in _WANTED_KEYS and vtype == 8:
                found[key] = read_gguf_string(stream, 1 << 26).decode("utf-8", "replace")
            elif key in _EMBEDDED_KEYS and vtype == 9:
                _read_embedded(stream, key.rpartition(".")[2], embedded)
            elif key.startswith("tokenizer."):
                architecture = found.get("general.architecture", "").strip().lower()
                if architecture not in FAMILIES and architecture in llama_cpp_architectures():
                    break
            if len(found) == len(_WANTED_KEYS) and len(embedded) == len(_EMBEDDED_KEYS):
                break
        if "data" in embedded:
            embedded["config"] = _embedded_config(stream, *embedded["data"], embedded)
    except ValueError:
        finished = False
    return _header(found, embedded, complete = finished)


def _read_embedded(stream: BinaryIO, part: str, out: dict[str, Any]) -> None:
    from utils.models.gguf_metadata import read_gguf_string

    head = stream.read(12)
    if len(head) < 12:
        raise ValueError("GGUF header is cut off")
    kind, count = struct.unpack("<IQ", head)
    if part == "data":
        if kind not in (0, 1):
            raise ValueError("embedded files are not bytes")
        start = stream.tell()
        out["data"] = (start, count)
        stream.seek(start + count)
        return
    if count > _MAX_EMBEDDED_FILES or kind != (8 if part == "names" else 10):
        raise ValueError("unexpected embedded file list")
    if part == "names":
        out["names"] = tuple(
            read_gguf_string(stream, 1 << 12).decode("utf-8", "replace") for _ in range(count)
        )
        return
    raw = stream.read(8 * count)
    if len(raw) < 8 * count:
        raise ValueError("GGUF header is cut off")
    out["offsets"] = struct.unpack(f"<{count}Q", raw)


def _embedded_config(stream: BinaryIO, start: int, total: int, found: dict) -> Optional[dict]:
    names, offsets = found.get("names") or (), found.get("offsets") or ()
    index = next((i for i, name in enumerate(names) if name.lower() == "config.json"), None)
    if index is None or index >= len(offsets):
        return None
    end = offsets[index + 1] if index + 1 < len(offsets) else total
    size = end - offsets[index]
    if end > total or not 0 < size <= _MAX_EMBEDDED_CONFIG:
        return None
    stream.seek(start + offsets[index])
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("GGUF header is cut off")
    try:
        config = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return config if isinstance(config, dict) else None


_SPEC_SECTIONS = {
    "options": dict,
    "ui": dict,
    "capabilities": dict,
    "tasks": list,
    "packages": list,
}


def _header(found: dict[str, str], embedded: dict[str, Any], *, complete: bool) -> AudioCppHeader:
    spec = None
    raw = found.get("audiocpp.model_spec.json")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                spec = {
                    key: value
                    for key, value in parsed.items()
                    if isinstance(value, _SPEC_SECTIONS.get(key, object))
                }
                if not isinstance((spec.get("options") or {}).get("request", []), list):
                    del spec["options"]
        except (ValueError, RecursionError):
            spec = None
    family = found.get("audiocpp.model_spec.family") or (spec or {}).get("family")
    architecture = found.get("general.architecture")
    if not family and embedded.get("names") and (architecture or "").lower() in FAMILIES:
        family = architecture
    return AudioCppHeader(
        architecture = architecture,
        family = str(family).strip() if family else None,
        spec = spec,
        complete = complete,
        embedded_files = embedded.get("names") or (),
        config = embedded.get("config"),
    )


_header_cache: dict[tuple, Optional[AudioCppHeader]] = {}
_header_lock = threading.Lock()
_HEADER_CACHE_MAX = 2048


def _cached_header(key: tuple, compute) -> Optional[AudioCppHeader]:
    with _header_lock:
        if key in _header_cache:
            return _header_cache[key]
    value = compute()
    if value is None or value.lacks_config:
        return value
    with _header_lock:
        while len(_header_cache) >= _HEADER_CACHE_MAX:
            _header_cache.pop(next(iter(_header_cache)))
        _header_cache[key] = value
    return value


def read_local_header(path: str | Path) -> Optional[AudioCppHeader]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = ("local", os.path.realpath(path), stat.st_size, int(stat.st_mtime))

    def compute():
        if left_unread_in_a_list(path):
            return None
        try:
            with open(path, "rb") as f:
                return parse_header(f)
        except OSError:
            return None

    return _cached_header(key, compute)


def _token_id(token) -> str:
    if token is False:
        return "anon"
    return hashlib.sha256(token.encode()).hexdigest()[:16] if token else ""


def read_remote_header(
    repo_id: str,
    filename: str,
    hf_token: Optional[str] = None,
    *,
    size: Optional[int] = None,
    sha256: str = "",
    revision: Optional[str] = None,
) -> Optional[AudioCppHeader]:
    """Read past embedded sidecars when the first prefix is incomplete."""
    read_in_full = False

    def compute():
        nonlocal read_in_full
        from core.inference.diffusion_compat import _read_gguf_header

        at = {"revision": revision} if revision else {}
        header = None
        for max_bytes in (1 << 16, 1 << 22):
            read_whole = size is not None and 0 < size <= max_bytes // 2
            if header is not None and read_whole and not header.lacks_config:
                break
            data = _read_gguf_header(
                repo_id, filename, hf_token, max_bytes = max_bytes, timeout_seconds = 10, **at
            )
            if not data:
                return header
            header = parse_header(io.BytesIO(data))
            if header is None or not header.is_audio_cpp or header.complete:
                return header
            read_in_full = len(data) in (size, 1 << 22)
        return header

    # Keyed per credential: a gated file an anonymous probe could not read is not missing.
    token_id = _token_id(hf_token)

    def saved():
        header = _saved_header(sha256, token_id)
        if header is None and (header := compute()) is not None:
            if header.complete or (read_in_full and not header.lacks_config):
                _save_header(sha256, token_id, header)
        return header

    return _cached_header(("remote", repo_id.lower(), filename, size, token_id, sha256), saved)


_SAVED_HEADERS_DIR = "audio_cpp_headers"
_MAX_SAVED_HEADERS = 2048
_MAX_SAVED_HEADER_BYTES = 1 << 20


def _saved_header_path(
    sha256: str,
    token_id: str,
    create: bool = False,
) -> Optional[Path]:
    from hub.utils.state_dir import state_root

    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        return None
    root = state_root(create = create)
    if root is None:
        return None
    folder = root / _SAVED_HEADERS_DIR
    if create:
        folder.mkdir(exist_ok = True)
    return folder / f"{sha256}{f'-{token_id}' if token_id else ''}.json"


def _saved_header(sha256: str, token_id: str) -> Optional[AudioCppHeader]:
    try:
        path = _saved_header_path(sha256, token_id)
        if path is None or path.stat().st_size > _MAX_SAVED_HEADER_BYTES:
            return None
        data = json.loads(path.read_text(encoding = "utf-8"))
        return AudioCppHeader(
            architecture = data["architecture"],
            family = data["family"],
            spec = data["spec"] if isinstance(data["spec"], dict) else None,
            complete = data.get("complete") is not False,
            embedded_files = tuple(str(name) for name in data["embedded_files"]),
            config = data["config"] if isinstance(data["config"], dict) else None,
        )
    except Exception:  # noqa: BLE001 - missing or damaged: read the file itself
        return None


def _save_header(sha256: str, token_id: str, header: AudioCppHeader) -> None:
    data = {
        "architecture": header.architecture,
        "family": header.family,
        "spec": header.spec if header.is_audio_cpp else None,
        "embedded_files": header.embedded_files,
        "config": header.config,
        **({} if header.complete else {"complete": False}),
    }
    _save_json(lambda: _saved_header_path(sha256, token_id, create = True), data)


def _save_json(path_of: Callable[[], Optional[Path]], data: dict) -> None:
    try:
        path = path_of()
        if path is None:
            return
        text = json.dumps(data, separators = (",", ":"))
        if len(text) > _MAX_SAVED_HEADER_BYTES:
            return
        saved = sorted(path.parent.glob("*.json"), key = lambda p: p.stat().st_mtime)
        for old in saved[: max(0, len(saved) + 1 - _MAX_SAVED_HEADERS)]:
            old.unlink(missing_ok = True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(text, encoding = "utf-8")
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 - only a cache
        logger.debug("audio.cpp: could not save what the Hub answered: %s", exc)


@dataclass(frozen = True)
class RepoFile:
    path: str
    size: int = 0
    sha256: str = field(default = "", compare = False)


def _hub_cache() -> Path:
    from utils.hf_cache_settings import active_hf_hub_cache
    return Path(active_hf_hub_cache())


def snapshot_dirs(repo_id: str, hub_cache: Optional[Path] = None) -> list[Path]:
    """refs/main first, then newest."""
    root = hub_cache if hub_cache is not None else _hub_cache()
    repo_dir = root / ("models--" + repo_id.replace("/", "--"))
    try:
        candidates = [p for p in (repo_dir / "snapshots").iterdir() if p.is_dir()]
    except OSError:
        if hub_cache is not None:
            return []
        folders = memoized(("hub_cache_folders", str(root)), lambda: _folders_by_lower_name(root))
        match = folders.get(repo_dir.name.lower())
        if match is None:
            return []
        return snapshot_dirs(match[len("models--") :].replace("--", "/"), root)
    try:
        main_sha = (repo_dir / "refs" / "main").read_text(encoding = "utf-8").strip()
    except (OSError, UnicodeDecodeError):
        main_sha = ""

    def order(p: Path) -> tuple[int, float]:
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (0 if p.name == main_sha else 1, -mtime)

    return sorted(candidates, key = order)


def _folders_by_lower_name(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for path in root.iterdir():
            out.setdefault(path.name.lower(), path.name)
    except OSError:
        pass
    return out


def _cached_listing(repo_id: str, folder: str) -> list[RepoFile]:
    seen: dict[str, RepoFile] = {}
    for snapshot in snapshot_dirs(repo_id):
        base = snapshot / folder if folder else snapshot
        if not base.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(base):
            for name in files:
                full = Path(dirpath) / name
                rel = full.relative_to(snapshot).as_posix()
                if rel in seen:
                    continue
                try:
                    size = full.stat().st_size
                except OSError:
                    continue
                seen[rel] = RepoFile(rel, size)
    return sorted(seen.values(), key = lambda f: f.path)


def _repo_files(siblings: Iterable[Any]) -> list[RepoFile]:
    files = (
        RepoFile(f.rfilename, f.size, str(getattr(f.lfs, "sha256", "") or "").lower())
        for f in siblings
    )
    return sorted(files, key = lambda f: f.path)


def _hub_listing(repo_id: str, folder: str, hf_token: Optional[str]) -> list[RepoFile]:
    from huggingface_hub import HfApi
    from utils.models.model_config import scoped_repo_files

    prefix = f"{folder.strip('/')}/" if folder else ""
    known = [
        f for f in scoped_repo_files(repo_id, hf_token) or () if f.rfilename.startswith(prefix)
    ]
    if known and all(isinstance(f.size, int) for f in known):
        return _repo_files(known)

    api = HfApi(token = hf_token)
    entries = api.list_repo_tree(
        repo_id, path_in_repo = folder or None, recursive = True, repo_type = "model"
    )
    out = []
    for entry in entries:
        size = getattr(entry, "size", None)
        if size is None:  # a folder
            continue
        sha256 = getattr(getattr(entry, "lfs", None), "sha256", "") or ""
        out.append(RepoFile(str(entry.path), int(size or 0), str(sha256).lower()))
    return sorted(out, key = lambda f: f.path)


_listing_cache: dict[tuple, tuple[float, list[RepoFile], bool, str]] = {}
_listing_lock = threading.Lock()
_LISTING_TTL_SECONDS = 300.0
_LISTING_CACHE_MAX = 512


def list_public_files(repo_id: str, commit: str = "") -> tuple[list[RepoFile], bool, str]:
    """(files, whether the Hub named them, commit); only the Hub's ``commit`` proves a saved repo public."""
    if hf_env_offline():
        return *list_files(repo_id, "", False), ""
    key = (repo_id.lower(), "", _token_id(False), commit)
    with _listing_lock:
        hit = _listing_cache.get(key)
    if hit is not None and time.monotonic() - hit[0] < _LISTING_TTL_SECONDS:
        return list(hit[1]), True, hit[3]
    saved = _saved_listing(repo_id) if commit else None
    if saved is not None and saved["commit"] == commit:
        files, sha = saved["files"], commit
    else:
        try:
            files, sha = _public_files(repo_id, commit)
        except Exception as exc:  # noqa: BLE001
            logger.debug("audio.cpp: Hub listing of %s failed: %s", repo_id, exc)
            return _cached_listing(repo_id, ""), False, ""
        if sha:
            listed = [[f.path, f.size, f.sha256] for f in files]
            data = {"repo": key[0], "commit": sha, "files": listed}
            _save_json(lambda: _saved_listing_path(repo_id, create = True), data)
    _keep_listing(key, files, sha)
    return list(files), True, sha


def _public_files(repo_id: str, commit: str = "") -> tuple[list[RepoFile], str]:
    from huggingface_hub import HfApi
    from utils.models.model_config import _HUB_MODEL_INFO_TIMEOUT, _MAX_COMPLETE_LISTING

    # One request names the commit, which a paged tree listing does not.
    info = HfApi(token = False).model_info(
        repo_id, revision = commit or None, files_metadata = True, timeout = _HUB_MODEL_INFO_TIMEOUT
    )
    files = info.siblings or []
    if len(files) > _MAX_COMPLETE_LISTING or not all(isinstance(f.size, int) for f in files):
        return _hub_listing(repo_id, "", False), ""
    return _repo_files(files), str(info.sha or "")


def _saved_listing_path(repo_id: str, create: bool = False) -> Optional[Path]:
    from hub.utils.state_dir import state_root

    root = state_root(create = create)
    if root is None:
        return None
    folder = root / "audio_cpp_listings"
    if create:
        folder.mkdir(exist_ok = True)
    name = f"{os.environ.get('HF_ENDPOINT', '')} {repo_id.lower()}"
    return folder / f"{hashlib.sha256(name.encode()).hexdigest()[:32]}.json"


def _saved_listing(repo_id: str) -> Optional[dict]:
    try:
        path = _saved_listing_path(repo_id)
        if path is None or path.stat().st_size > _MAX_SAVED_HEADER_BYTES:
            return None
        data = json.loads(path.read_text(encoding = "utf-8"))
        if data["repo"] != repo_id.lower():
            return None
        files = [RepoFile(str(name), int(size), str(sha)) for name, size, sha in data["files"]]
        return {"commit": str(data["commit"]), "files": files}
    except Exception:  # noqa: BLE001
        return None


def _keep_listing(
    key: tuple,
    files: list[RepoFile],
    commit: str = "",
) -> None:
    with _listing_lock:
        while len(_listing_cache) >= _LISTING_CACHE_MAX:
            _listing_cache.pop(next(iter(_listing_cache)))
        _listing_cache[key] = (time.monotonic(), files, True, commit)


def list_files(
    repo_id: str,
    folder: str = "",
    hf_token: Optional[str] = None,
    *,
    network: bool = True,
) -> tuple[list[RepoFile], bool]:
    from hub.utils.hf_tokens import normalize_token

    token = normalize_token(hf_token)
    use_hub = network and not hf_env_offline()
    key = (repo_id.lower(), folder.lower(), _token_id(token))
    if use_hub:
        with _listing_lock:
            hit = _listing_cache.get(key)
        if hit is not None and time.monotonic() - hit[0] < _LISTING_TTL_SECONDS:
            return list(hit[1]), hit[2]
        try:
            files = _hub_listing(repo_id, folder, token)
            _keep_listing(key, files)
            return list(files), True
        except Exception as exc:  # noqa: BLE001 - offline, refused or gone: the cache may still hold it
            logger.debug("audio.cpp: Hub listing of %s/%s failed: %s", repo_id, folder, exc)
    return _cached_listing(repo_id, folder), False


def _listed_beside(ref: "AudioCppRef", files: Sequence[RepoFile]) -> list[RepoFile]:
    here, want = {f.path for f in files}, (str(ref.repo_id).lower(), ref.folder.lower())
    with _listing_lock:
        hits = [hit for key, hit in _listing_cache.items() if key[:2] in (want, (want[0], ""))]
    listed = max(hits, key = lambda hit: hit[0])[1] if hits else []
    if not hits and is_umbrella_id(ref.id):
        from core.inference.audio_cpp_catalog import saved_files
        listed = saved_files(ref.folder)
    elif not hits and _could_be_copied(f.path for f in files):
        listed = _planned_files(str(ref.repo_id))
    prefix = f"{want[1]}/" if want[1] else ""
    return [
        f
        for f in listed
        if f.path not in here
        and f.path.lower().startswith(prefix)
        and f.path.lower().endswith(".gguf")
        and "embeddings/" not in f.path.lower()
    ]


_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:[it]?q\d(?:_[a-z0-9]+)*)|bf16|f16|f32|fp16|fp32|orig)(?=$|[-_.])",
    re.IGNORECASE,
)
# Ternary TQ2_1 (GGUF type 44) has only a CPU kernel; CUDA aborts on it (kitten_tts2 docs).
CPU_ONLY_QUANTS = frozenset(("TQ2_1",))
# K and IQ quants come after F32 to keep the established order.
_QUANT_PREFERENCE = (
    *("Q8_0", "F16", "BF16", "ORIG", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "F32"),
    *("Q5_K", "Q5_K_S", "Q4_K", "Q4_K_S", "IQ4_NL", "IQ4_XS", "Q3_K_L", "Q3_K_M", "Q3_K"),
    *("Q3_K_S", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "Q2_K", "IQ2_M", "IQ2_XS", "IQ2_XXS"),
)
_PREFERRED_SCOPES = ("turbo", "english", "tiny")
_SKIP_FILE_RE = re.compile(
    r"(^|/)(readme[^/]*|license[^/]*|\.gitattributes|[^/]*\.(md|mp4|mp3|wav|png|jpe?g|gif))$", re.I
)
# q4-ios stores a rank-3 ConvTranspose weight as 2-D Q4_K: "quantized tensor byte size mismatch".
_UNLOADABLE_FILES = {
    "vibevoice-1.5b-q4-ios.gguf": "This VibeVoice Q4 build cannot be loaded by audio.cpp. "
    "Use the Q8_0 or BF16 variant.",
}


def _unloadable_reason(path: str) -> Optional[str]:
    return _UNLOADABLE_FILES.get(Path(path).name.lower())


def _is_quant(word: str) -> bool:
    return bool(_QUANT_RE.fullmatch(f"-{word}"))


def quant_label(filename: str) -> str:
    stem = Path(filename).name
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    matches = list(_QUANT_RE.finditer(stem))
    if matches:
        token = matches[-1].group(1)
        return token.lower() if token.lower() == "orig" else token.upper()
    return re.split(r"[-_.]", stem)[-1].upper() or stem.upper()


@dataclass(frozen = True)
class AudioCppVariant:
    key: str
    files: tuple[RepoFile, ...]
    # Repo path the server opens; empty for a package, which loads as a directory.
    primary: str
    session_options: dict = field(default_factory = dict, hash = False, compare = False)
    label: Optional[str] = None
    alias: str = ""
    # A spec package's strip_prefix: the repo directory the runtime sees as the model root.
    root: str = ""
    facts: dict = field(default_factory = dict, hash = False, compare = False, repr = False)

    @property
    def size_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def main_file(self) -> str:
        if self.primary:
            return self.primary
        ggufs = [f for f in self.files if f.path.lower().endswith(".gguf")]
        return max(ggufs, key = lambda f: f.size).path if ggufs else self.files[0].path


def _single_file_variants(
    files: Sequence[RepoFile],
    folder: str,
    *,
    unloadable: bool = False,
) -> list[AudioCppVariant]:
    prefix = f"{folder}/" if folder else ""
    ggufs = [
        f
        for f in files
        if f.path.lower().endswith(".gguf")
        and "mmproj" not in f.path.lower()
        and "imatrix" not in f.path.lower()
        and (unloadable or _unloadable_reason(f.path) is None)
    ]
    rows = []
    for gguf in ggufs:
        rel = gguf.path[len(prefix) :] if gguf.path.startswith(prefix) else gguf.path
        sub = rel.rpartition("/")[0]
        rows.append((gguf, sub, quant_label(rel)))
    # Several models may share a quant in one folder (Moonshine), so key each by its distinct words.
    seen: set[tuple[str, str]] = set()
    crowded: set[str] = set()
    for _gguf, sub, quant in rows:
        if (sub, quant.lower()) in seen:
            crowded.add(sub)
        seen.add((sub, quant.lower()))
    models = {sub: {_model_stem(g.path) for g, s, _q in rows if s == sub} for sub in crowded}
    variants = []
    for gguf, sub, quant in rows:
        key = f"{sub}/{quant}" if sub else quant
        label = None
        if sub in crowded:
            scope = _distinct_part(_model_stem(gguf.path), models[sub])
            key = f"{sub}/{scope}/{quant}" if sub else f"{scope}/{quant}"
            label = f"{quant} · {scope}"
        elif sub:
            label = f"{quant} · {sub}"
        gguf_dir = gguf.path.rpartition("/")[0]
        extras = tuple(
            f
            for f in files
            if f.path.startswith(f"{gguf_dir}/embeddings/" if gguf_dir else "embeddings/")
        )
        variants.append(AudioCppVariant(key, (gguf, *extras), gguf.path, label = label))
    keys = Counter(v.key.lower() for v in variants)
    return [
        v if keys[v.key.lower()] == 1 else replace(v, key = v.primary[len(prefix) : -len(".gguf")])
        for v in variants
    ]


def _hub_keyed(
    variants: Sequence[AudioCppVariant], files: Sequence[RepoFile]
) -> list[AudioCppVariant]:
    from hub.utils.gguf import gguf_variant_family, gguf_variant_key

    sharing: dict[str, set[str]] = {}
    for f in files:
        if f.path.lower().endswith(".gguf"):
            key = gguf_variant_key(f.path).lower()
            sharing.setdefault(key, set()).add(gguf_variant_family(f.path).lower())
    out = []
    for variant in variants:
        key = gguf_variant_key(variant.primary)
        if len(sharing[key.lower()]) > 1:
            key = gguf_variant_family(variant.primary)
        quant = quant_label(variant.primary)
        key = quant if key.lower() == quant.lower() else key
        label = variant.label or (None if key == quant else quant)
        out.append(replace(variant, key = key, alias = variant.key, label = label))
    return out


def _model_stem(path: str) -> str:
    stem = Path(path).name[: -len(".gguf")]
    matches = list(_QUANT_RE.finditer(stem))
    if not matches:
        return stem
    last = matches[-1]
    return (stem[: last.start()] + stem[last.end() :]).strip("-_.") or stem


def _distinct_part(stem: str, stems: Sequence[str]) -> str:
    split = [re.split(r"[-_]", s) for s in stems]
    words = re.split(r"[-_]", stem)
    head = 0
    while all(len(w) > head for w in split) and len({w[head].lower() for w in split}) == 1:
        head += 1
    tail = 0
    while (
        all(len(w) > head + tail for w in split) and len({w[-1 - tail].lower() for w in split}) == 1
    ):
        tail += 1
    middle = words[head : len(words) - tail]
    return "-".join(middle) or stem


def _located_packages(
    policy: AudioCppFamily,
    names: Iterable[str],
    folder: str = "",
) -> list[tuple[str, str, AudioCppPackageVariant]]:
    present = set(names)
    packages = list(policy.package)
    if policy.package_quants is not None:
        pattern, make = policy.package_quants
        known = {package.key.lower() for package in packages}
        quants = {m[1].lower() for name in sorted(present) if (m := re.search(pattern, name, re.I))}
        ranks = {quant: rank for rank, quant in enumerate(_QUANT_PREFERENCE)}
        ordered = sorted(quants - known, key = lambda q: (ranks.get(q.upper(), len(ranks)), q))
        packages += [make(q.upper(), q) for q in ordered]
    packages += [
        replace(p, files = (name,), primary = name)
        for p in packages
        if len(p.files) == 1
        and (name := p.files[0].rpartition("/")[2]) != p.files[0]
        and not any(f == p.files[0] or f.endswith(f"/{p.files[0]}") for f in present)
    ]
    found = []
    for package in packages:
        main = next(f for f in package.files if f.lower().endswith(".gguf"))
        for name in sorted(present):
            if name != main and not name.endswith(f"/{main}"):
                continue
            root = name[: -len(main)].strip("/")
            if folder and root != folder and not root.startswith(f"{folder}/"):
                continue
            prefix = f"{root}/" if root else ""
            if all(prefix + rel in present for rel in package.files):
                found.append((root, package))
    home = (
        folder
        if any(root == folder for root, _p in found)
        else min((r for r, _p in found), default = "")
    )
    return [(p.key if root == home else f"{root}/{p.key}", root, p) for root, p in found]


def _package_variants(
    policy: AudioCppFamily, files: Sequence[RepoFile], folder: str
) -> list[AudioCppVariant]:
    by_path = {f.path: f for f in files}
    variants = []
    for key, root, package in _located_packages(policy, by_path, folder):
        prefix = f"{root}/" if root else ""
        variants.append(
            AudioCppVariant(
                key,
                tuple(by_path[prefix + rel] for rel in package.files),
                prefix + package.primary if package.primary else "",
                session_options = dict(package.session_options),
                root = "" if root == folder else root,
                label = package.label,
            )
        )
    return variants


def _local_package_complete(spec: Optional[dict], local_path: str) -> bool:
    """False for a non-primary member of a split package, or when a package file is missing."""
    path = Path(local_path)
    split = [
        p
        for p in spec_packages.spec_packages(spec)
        if len(p.gguf_files) > 1
        and path.name.lower() in {Path(f).name.lower() for f in p.gguf_files}
    ]
    for package in split:
        own = spec_packages._local(package.strip_prefix, package.primary)
        if Path(own).name.lower() != path.name.lower():
            continue  # the runtime is handed the primary; another member is no model on its own
        depth = len(Path(own).parts)
        root = path.parents[depth - 1] if depth <= len(path.parents) else path.parent
        if all(
            (root / spec_packages._local(package.strip_prefix, f)).is_file() for f in package.files
        ):
            return True
    return not split


def spec_package_variants(
    spec: Optional[dict], repo_id: Optional[str], folder: str, files: Sequence[RepoFile]
) -> Optional[list[AudioCppVariant]]:
    """None means no multi-file spec package (GGUFs load singly); empty means every package lacks a file."""
    every = spec_packages.spec_packages(spec)
    packages = spec_packages.packages_for_repo(every, repo_id or "", AUDIO_CPP_REPO, folder)
    if not packages and len(recommended_gguf_files(spec)) > 1:
        # A mirror of a family split over several GGUFs loads only in the spec's layout.
        packages = every
    if not any(len(p.files) > 1 for p in packages):
        return None
    by_path = {f.path: f for f in files}
    packages = spec_packages.with_new_folders(packages, by_path)
    keys = spec_packages.variant_keys(packages)
    reads_voices = (spec or {}).get("family") in VOICES_BESIDE and any(
        isinstance(o, dict) and o.get("name") == SPEAKER_FILE_OPTION
        for o in _raw_request_options(spec, None)
    )

    def paths(package: spec_packages.SpecPackage) -> tuple[str, ...]:
        folder = package.primary.rpartition("/")[0]
        found = speaker_files(by_path, package.primary) if reads_voices else {}
        voices = (f"{folder}/{path}".lstrip("/") for path in found.values())
        return tuple(dict.fromkeys((*package.files, *voices)))

    return [
        AudioCppVariant(
            keys[p.id],
            tuple(by_path[path] for path in paths(p)),
            p.primary,
            label = p.display_name,
            root = p.strip_prefix,
        )
        for p in spec_packages.available(packages, by_path)
        if p.primary and _unloadable_reason(p.primary) is None
    ]


def _variant_rank(variant: AudioCppVariant) -> tuple:
    sub = (variant.alias or variant.key).rpartition("/")[0].lower()
    scope_rank = (
        0 if not sub else (1 + _PREFERRED_SCOPES.index(sub) if sub in _PREFERRED_SCOPES else 10)
    )
    # Q8_0_V2 is a Q8_0 re-export and FP32 is F32 under another name.
    quant = re.sub(r"_V\d+$", "", quant_label(variant.main_file))
    quant = {"FP32": "F32", "FP16": "F16"}.get(quant, quant)
    quant_rank = (
        _QUANT_PREFERENCE.index(quant) if quant in _QUANT_PREFERENCE else len(_QUANT_PREFERENCE)
    )
    stem = Path(variant.main_file).name.lower()
    stem_rank = min(
        (i for i, word in enumerate(_PREFERRED_SCOPES) if word in stem),
        default = len(_PREFERRED_SCOPES),
    )
    return (scope_rank, stem_rank, quant_rank, variant.key.lower())


def match_variant(
    variants: Sequence[AudioCppVariant],
    wanted: Optional[str],
    folder: str = "",
    held: Callable[[str], bool] = lambda _path: False,
) -> Optional[AudioCppVariant]:
    """Row folders are not scopes."""

    def rank(variant: AudioCppVariant) -> tuple:
        return (not held(variant.main_file), *_variant_rank(variant))

    text = (wanted or "").strip().replace("\\", "/")
    if not text:
        return None
    low = text.lower()
    for variant in variants:
        if low in (variant.key.lower(), variant.alias.lower()):
            return variant
    mains = [(variant, variant.main_file.replace("\\", "/").lower()) for variant in variants]
    for variant, main in mains:
        if main == low:
            return variant
    for variant, main in mains:
        if main.endswith(f"/{low}") or main.rsplit("/", 1)[-1] in (low, f"{low}.gguf"):
            return variant
    quant = low.rsplit("/", 1)[-1]
    matches = [
        v
        for v in variants
        if quant_label(v.main_file).lower() == quant
        and ("/" not in low or (v.alias or v.key).lower().endswith(low))
    ]
    if matches:
        return min(matches, key = rank)
    # Legacy requests may name only a subfolder, such as PocketTTS-GGUF/english.
    scoped = [v for v in variants if (v.alias or v.key).lower().startswith(low + "/")]
    if scoped:
        return min(scoped, key = rank)
    return min(_match_by_words(variants, low, folder), key = rank, default = None)


def _match_by_words(
    variants: Sequence[AudioCppVariant],
    low: str,
    folder: str = "",
) -> list[AudioCppVariant]:
    parts = [part for part in low.split("/") if part]
    if not parts:
        return []
    quant = parts[-1] if _is_quant(parts[-1]) else None
    scopes = parts[:-1] if quant else parts
    if not scopes:
        return []

    prefix = f"{folder}/".lower() if folder else ""

    def named(path: str, scope: str) -> bool:
        # Scope words must be adjacent below the row's folder, whose own name must not count.
        path = path.lower()
        path = path[len(prefix) :] if prefix and path.startswith(prefix) else path
        words = "-".join(re.split(r"[-_./]", path))
        return f"-{'-'.join(re.split(r'[-_.]', scope))}-" in f"-{words}-"

    return [
        v
        for v in variants
        if all(named(v.main_file, scope) for scope in scopes)
        and (quant is None or quant_label(v.main_file).lower() == quant)
    ]


_STUDIO_DRIVEN_OPTIONS = frozenset(
    {
        "input",
        "text",
        "language",
        "seed",
        "instruct",
        "instruction",
        "instructions",
        "reference_text",
        "voice_ref",
        "phonemes",
        "return_timestamps",
        "stop_after",
        "export_semantic",
        "abc",
        # A JSON array of codec indices: a debugging hook, not a setting.
        "semantic_prefix",
        "encode_reference_only",
    }
)
_MUSIC_DRIVEN_OPTIONS = frozenset(
    {
        "lyrics",
        "style",
        "caption",
        "prompt",
        "tags",
        "duration",
        "duration_sec",
        "duration_seconds",
        "route",
        "task_route",
        "repainting_start",
        "repainting_end",
        "repaint_mode",
        "repaint_strength",
        "audio_cover_strength",
        "cover_noise_strength",
        "init_noise_level",
        "inpaint_mask_start_seconds",
        "inpaint_mask_end_seconds",
        "inpaint_start",
        "inpaint_end",
        "audio_input_kind",
        "batch_size",
        "semantic_max_tokens",
        "semantic_min_tokens",
    }
)
CONVERT_DRIVEN_OPTIONS = frozenset(
    {
        "voice_id",
        "semitone_shift",
        "auto_f0_adjust",
        "use_pitch_shift",
        "source_shift_steps",
        "prosody_shift_steps",
        "target_text",
        "style_ref_text",
    }
)
# The runtime opens host files from these though not named *_file/_path/_dir; listing keeps them out of a run.
FILE_OPTIONS = frozenset(
    {
        "target_voice",
        "voice_samples",
        "multi_reference_cond",
        "references",
        "previous_takes",
        "pronunciations",
    }
)
_RENDERABLE_TYPES = frozenset({"bool", "int", "float", "string", "enum"})
_MAX_STRING_OPTION = 4000


def runtime_spec(family: str) -> Optional[dict]:
    """The spec the installed binary was built with."""
    return runtime_specs().get(family) if family else None


_runtime_specs_cache: dict[tuple[str, float], dict[str, dict]] = {}


def runtime_specs() -> dict[str, dict]:
    return memoized(("audio_cpp_runtime_specs",), _runtime_specs)


def _runtime_specs() -> dict[str, dict]:
    try:
        from core.inference.audio_cpp_server import find_audio_cpp_server_binary

        binary = find_audio_cpp_server_binary()
        parents = list(Path(binary).resolve().parents)[:3] if binary else []
        folder = next((p / "model_specs" for p in parents if (p / "model_specs").is_dir()), None)
        if folder is None:
            return {}
        key = (str(folder), folder.stat().st_mtime)
    except Exception:  # noqa: BLE001 - no runtime, no specs
        return {}
    hit = _runtime_specs_cache.get(key)
    if hit is not None:
        return hit
    out: dict[str, dict] = {}
    try:
        paths = sorted(folder.glob("*.json"))[:512]
    except OSError:
        paths = []
    for path in paths:
        try:
            if path.stat().st_size > 1 << 20:
                continue
            data = json.loads(path.read_text(encoding = "utf-8"))
        except (OSError, ValueError):
            continue
        family = data.get("family", path.stem) if isinstance(data, dict) else None
        if isinstance(family, str) and re.fullmatch(r"[a-z0-9_]+", family):
            out.setdefault(family, data)
    _runtime_specs_cache.clear()
    _runtime_specs_cache[key] = out
    return out


def spec_vouched_family(repo_id: Optional[str]) -> Optional[str]:
    """Family whose spec downloads repo_id's GGUFs (they load whatever headers say); None if families share the repo."""
    repo = (repo_id or "").strip().lower()
    if not repo or repo == AUDIO_CPP_REPO.lower():
        return None
    return vouched_repos().get(repo)


_vouched_cache: list[tuple[dict, dict[str, str]]] = []
_named_files_cache: list[tuple[dict, dict[str, dict[str, str]]]] = []


def vouched_repos() -> dict[str, str]:
    specs = runtime_specs()
    # Held by identity: the entry keeps its specs alive, so a later dict cannot pass for it.
    if _vouched_cache and _vouched_cache[0][0] is specs:
        return _vouched_cache[0][1]
    named: dict[str, set[str]] = {}
    for family, spec in specs.items():
        for package in spec_packages.spec_packages(spec):
            if package.repo and package.repo.lower() != AUDIO_CPP_REPO.lower():
                named.setdefault(package.repo.lower(), set()).add(family)
    out = {repo: next(iter(families)) for repo, families in named.items() if len(families) == 1}
    _vouched_cache[:] = [(specs, out)]
    return out


def spec_named_files(repo_id: Optional[str]) -> dict[str, str]:
    specs = runtime_specs()
    if not _named_files_cache or _named_files_cache[0][0] is not specs:
        repos: dict[str, dict[str, str]] = {}
        for family, spec in specs.items():
            for package in spec_packages.spec_packages(spec):
                if package.repo and package.repo.lower() != AUDIO_CPP_REPO.lower():
                    files = repos.setdefault(package.repo.lower(), {})
                    for path in package.gguf_files:
                        files.setdefault(path.lower(), family)
        _named_files_cache[:] = [(specs, repos)]
    return _named_files_cache[0][1].get((repo_id or "").strip().lower(), {})


_copyable_cache: list[tuple[dict, dict[str, tuple]]] = []


def _copyable_packages() -> dict[str, tuple]:
    specs = runtime_specs()
    if not _copyable_cache or _copyable_cache[0][0] is not specs:
        out = {}
        for family, spec in specs.items():
            packages = tuple(
                p
                for p in spec_packages.spec_packages(spec)
                if len(p.gguf_files) > 1 and not any("mmproj" in f.lower() for f in p.files)
            )
            if packages and not family_policy(family, spec).unsupported:
                files = {f for p in packages for f in p.gguf_files}
                stems = {_model_stem(f.lower()) for f in files}
                roots = tuple(f"{p.strip_prefix}/" for p in packages if p.strip_prefix)
                out[family] = (packages, files, stems, roots)
        _copyable_cache[:] = [(specs, out)]
    return _copyable_cache[0][1]


def _part_of(files: set[str], stems: set[str], roots: tuple[str, ...], path: str) -> bool:
    low = path.lower()
    if path in files or "mmproj" in low:
        return path in files
    return _model_stem(low) in stems or (
        _QUANT_RE.search(Path(path).stem) is None and path.startswith(roots)
    )


def copied_package_files(
    paths: Iterable[str], has: Optional[Callable[[str], bool]] = None
) -> dict[str, str]:
    paths = set(paths)
    has = has or paths.__contains__
    ggufs = [path for path in paths if path.lower().endswith(".gguf")]
    for family, (packages, *parts_of) in _copyable_packages().items():
        whole = [p for p in packages if all(has(f) for f in p.files)]
        parts = {Path(path).name.lower() for path in ggufs if _part_of(*parts_of, path)}
        if whole and all(Path(path).name.lower() in parts for path in ggufs):
            return {f.lower(): family for p in whole for f in p.gguf_files}
    return {}


def _could_be_copied(paths: Iterable[str]) -> bool:
    known = [parts for _packages, *parts in _copyable_packages().values()]
    return any(_part_of(*parts, path) for path in paths for parts in known)


def _planned_files(repo_id: str) -> list[RepoFile]:
    from hub.utils.download_manifest import iter_variant_manifests, read_manifest
    try:
        plans = [
            read_manifest("model", repo_id, v)
            for v, _path in iter_variant_manifests("model", repo_id)
        ]
        found = {
            f.path: RepoFile(f.path, f.size)
            for p in plans
            if p is not None
            for f in p.expected_files
        }
    except Exception as exc:  # noqa: BLE001 - unreadable state: the files on disk still answer
        logger.debug("audio.cpp: no download state for %s: %s", repo_id, exc)
        return []
    return list(found.values())


def runtime_knows_family(family: str) -> Optional[bool]:
    """None means unknown (no model_specs/ folder beside the server); the spec's tasks then decide."""
    if not family or not re.fullmatch(r"[a-z0-9_]+", family):
        return None
    try:
        from core.inference.audio_cpp_server import find_audio_cpp_server_binary
        binary = find_audio_cpp_server_binary()
    except Exception:  # noqa: BLE001 - no runtime, no answer
        return None
    if not binary:
        return None
    if runtime_spec(family) is not None:
        return True
    try:
        parents = list(Path(binary).resolve().parents)[:3]
        if any((parent / "model_specs").is_dir() for parent in parents):
            return False
    except (OSError, ValueError):
        return None
    return None


def _clean_option(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    kind = str(raw.get("type") or "").strip().lower()
    if not name or "." in name or kind not in _RENDERABLE_TYPES:
        return None
    if name in _STUDIO_DRIVEN_OPTIONS or name.endswith(("_file", "_path", "_dir")):
        return None
    if name in FILE_OPTIONS:
        return None
    option: dict[str, Any] = {
        "name": name,
        "type": kind,
        "description": str(raw.get("description") or ""),
        "required": bool(raw.get("required", False)),
        "default": raw.get("default"),
        "min": raw.get("min"),
        "max": raw.get("max"),
        "values": None,
    }
    if kind == "enum":
        values = raw.get("values")
        if not isinstance(values, list) or not values:
            # A shared domain the spec names instead of listing (text_chunk_mode_full).
            values = list(ENUM_PRESETS.get(str(raw.get("preset") or ""), ()))
        if len(values) < 2:
            return None
        option["values"] = [str(v) for v in values]
    for bound in ("min", "max", *(["default"] if kind in ("int", "float") else [])):
        if not _is_number(option[bound]):
            option[bound] = None
    if kind == "bool" and not isinstance(option["default"], bool):
        option["default"] = None
    if kind in ("string", "enum") and option["default"] is not None:
        option["default"] = str(option["default"])
    return option


class SeparationOptionsError(ValueError):
    """A Separate run asked for an option the loaded model does not take."""


def separation_options(
    options: Optional[dict],
    *,
    server_task: Optional[str],
    family: Optional[str],
    offered: Sequence[dict],
    label: str,
) -> Optional[dict]:
    """An s2s filter takes only the offered spec options; a separation family takes only its overlap."""
    if not options:
        return None
    if server_task == "s2s":
        names = {o.get("name") for o in offered if isinstance(o, dict)}
        for name in options:
            if name not in names:
                raise SeparationOptionsError(f"Unknown option '{name}'.")
        return validate_options([o for o in offered if isinstance(o, dict)], options) or None
    policy = FAMILIES.get(family or "")
    if policy is None or policy.separation is None or not policy.separation.overlap_option:
        raise SeparationOptionsError(f"{label} has no separation options.")
    for name in options:
        if name != "num_overlap":
            raise SeparationOptionsError(f"Unknown option '{name}'.")
    value = options["num_overlap"]
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8:
        raise SeparationOptionsError("num_overlap must be a whole number from 1 to 8.")
    return {"num_overlap": value}


def _listed_voices(spec: Optional[dict]) -> Listed:
    ui = (spec or {}).get("ui")
    ui = ui if isinstance(ui, dict) else {}
    ids, default = ui.get("builtin_voices"), ui.get("default_voice")
    ids = ids if isinstance(ids, list) else []
    for option in ((spec or {}).get("options") or {}).get("request") or ():
        cleaned = _clean_option(option)
        if cleaned and cleaned["name"] in SPEAKER_OPTIONS and cleaned["type"] == "enum":
            ids = max(ids, list(cleaned["values"] or ()), key = len)
            default = default or cleaned["default"]
    return Listed(tuple(i for i in ids if isinstance(i, str)), default)


def option_schema(
    policy: AudioCppFamily,
    spec: Optional[dict],
    embedded: Optional[dict],
    *,
    known_as: Sequence[str] = (),
    header: Optional["AudioCppHeader"] = None,
) -> tuple[dict, ...]:
    """MiniMax Music 3 and YuE2 use a Studio list: specs are huge and GGUFs embed a stale copy."""
    if (
        policy.task == "sep"
        and policy.default_server_task != "s2s"
        and policy.family not in VARIANT_TASKS
    ):
        return ()
    if policy.options:
        source = {"options": {"request": list(policy.options)}}
    else:
        source = spec
        if source is None or not ((source.get("options") or {}).get("request")):
            source = embedded
        if not ((source or {}).get("options") or {}).get("request"):
            # A legacy spec declares none, though the loader reads some.
            listed = STUDIO_OPTION_LISTS.get(policy.family)
            if listed:
                source = {"options": {"request": list(listed)}, "ui": (source or {}).get("ui")}
    raw = ((source or {}).get("options") or {}).get("request") or []
    driven = _MUSIC_DRIVEN_OPTIONS if policy.task == "music" else frozenset()
    if policy.convert is not None:
        driven = driven | frozenset(policy.convert.hidden_options)
    # A renamed option shows once, under the legacy name every runtime reads.
    legacy = {canonical: old for old, canonical in OPTION_RENAMES.get(policy.family, ())}
    out = []
    names = set()
    for item in raw:
        option = _clean_option(item)
        if option is not None and option["name"] in legacy:
            option["name"] = legacy[option["name"]]
        if option is None or option["name"] in driven or option["name"] in names:
            continue
        if option["name"] == "voice":
            continue
        if policy.task == "tts" and _is_alias_or_json_row(option):
            continue
        names.add(option["name"])
        out.append(option)
    speakerless = policy.family == "qwen3_tts" and not policy.voices
    if policy.task != "tts" or not (policy.speaks or speakerless):
        return tuple(out)
    voices, default = [], None
    if policy.default_server_task != "vdes" and not speakerless:
        own = Listed(tuple(policy.voices), policy.request_defaults.get("voice"))
        voices, default = voices_for(
            policy.family,
            names = known_as,
            config = header.config if header is not None else None,
            embedded_files = header.embedded_files if header is not None else (),
            listed = (_listed_voices(embedded), _listed_voices(spec), own),
        )
    if voices or speakerless:
        out = [o for o in out if o["name"] not in SPEAKER_OPTIONS]
    if voices:
        out.insert(0, voice_option(voices, default))
    return tuple(out)


def _voices_beside(model: "AudioCppModel", variant: AudioCppVariant) -> dict[str, Any]:
    defaults = dict(model.request_defaults)
    names, primary = [f.path for f in variant.files], variant.primary
    if model.local_path:
        folder, primary = Path(model.local_path).parent, ""
        names = [p.relative_to(folder).as_posix() for p in folder.glob(VOICES_BESIDE[model.family])]
    files: dict[str, str] = {}
    if SPEAKER_FILE_OPTION in (model.request_keys or ()):
        files = speaker_files(names, primary)
    here = list(files) if model.family != "pocket_tts" else beside(names)
    voices, default = voices_for(model.family, listed = (Listed(tuple(here), defaults.get("voice")),))
    rest = tuple(o for o in model.spec_options if o["name"] != "voice")
    speaks = default is not None
    if speaks:
        defaults["voice"] = default
    else:
        defaults.pop("voice", None)
    if speaks and len(voices) > 1:
        rest = (voice_option(voices, default), *rest)
    return {
        "spec_options": rest,
        "request_defaults": defaults,
        "speaks": speaks,
        "voice_files": files if speaks else {},
    }


def _is_alias_or_json_row(option: dict) -> bool:
    description = option.get("description") or ""
    return description.startswith("Alias of") or (
        option["type"] == "string" and re.search(r"\bJSON\b", description) is not None
    )


def validate_options(schema: Sequence[dict], values: Optional[dict]) -> dict:
    if not isinstance(values, dict):
        return {}
    by_name = {o["name"]: o for o in schema}
    out: dict[str, Any] = {}
    for name, value in values.items():
        option = by_name.get(str(name))
        if option is None or value is None:
            continue
        kind = option["type"]
        try:
            if kind == "bool":
                if isinstance(value, str):
                    if value.strip().lower() not in ("true", "false", "1", "0"):
                        continue
                    value = value.strip().lower() in ("true", "1")
                elif not isinstance(value, (bool, int)):
                    continue
                out[name] = bool(value)
            elif kind in ("int", "float"):
                if isinstance(value, bool):
                    continue
                number = float(value)
                if number != number or number in (float("inf"), float("-inf")):
                    continue
                if option.get("min") is not None:
                    number = max(float(option["min"]), number)
                if option.get("max") is not None:
                    number = min(float(option["max"]), number)
                out[name] = int(round(number)) if kind == "int" else number
            elif kind == "enum":
                if str(value) in (option.get("values") or []):
                    out[name] = str(value)
            elif kind == "string":
                text = str(value)
                if text.strip():
                    out[name] = text[:_MAX_STRING_OPTION]
        except (TypeError, ValueError, OverflowError):
            continue
    return out


@dataclass(frozen = True)
class AudioCppModel:
    id: str
    repo_id: Optional[str]
    folder: str
    display_name: str
    family: str
    task: str
    server_task: str
    variant: AudioCppVariant
    variants: tuple[AudioCppVariant, ...]
    default_variant: str
    needs_espeak: bool = False
    request_defaults: dict = field(default_factory = dict, hash = False, compare = False)
    model_options: dict = field(default_factory = dict, hash = False, compare = False)
    options: tuple[dict, ...] = field(default = (), hash = False, compare = False)
    # Options before OPTION_RULES, so a variant change re-applies the rules from scratch.
    spec_options: tuple[dict, ...] = field(default = (), hash = False, compare = False)
    # Option names each workflow ("*" = all) hides.
    option_hidden: dict = field(default_factory = dict, hash = False, compare = False)
    unsupported: Optional[str] = None
    local_path: Optional[str] = None
    tags: tuple[str, ...] = ()
    speaks: bool = True
    clone: Optional[CloneSpec] = None
    companions: tuple[CompanionModel, ...] = ()
    required_inputs: tuple[str, ...] = ()
    edit: Optional[EditSpec] = None
    convert: Optional[ConvertSpec] = None
    separation: Optional[SeparationSpec] = None
    music: Optional[MusicSpec] = field(default = None, hash = False, compare = False)
    # A strict spec (schema_version) makes the runtime refuse any undeclared option.
    request_keys: Optional[frozenset[str]] = field(default = None, hash = False, compare = False)
    from_hub: bool = field(default = False, hash = False, compare = False)
    # Files audio.cpp cannot load: never in variants, but the cache may still delete them.
    unloadable: tuple[AudioCppVariant, ...] = ()
    others: tuple[RepoFile, ...] = field(default = (), hash = False, compare = False)
    # False when one option list serves several tasks: the runtime refuses another task's option.
    fills_option_defaults: bool = True
    spec_packaged: bool = field(default = False, hash = False, compare = False)
    design: Optional[str] = None
    also_transcribes: bool = False
    voice_files: dict = field(default_factory = dict, hash = False, compare = False)

    def __post_init__(self) -> None:
        if not self.spec_options and self.options:
            object.__setattr__(self, "spec_options", tuple(self.options))

    @property
    def cache_variants(self) -> tuple[AudioCppVariant, ...]:
        return self.variants + self.unloadable

    @property
    def is_package(self) -> bool:
        return not self.variant.primary

    @property
    def exact_file(self) -> Optional[str]:
        """None for a package: its variants can share a primary file, so only the key tells them apart."""
        if self.spec_packaged or not self.repo_id:
            return None
        return self.variant.primary or None

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(f.path for f in self.variant.files)

    @property
    def gguf_file(self) -> str:
        return self.variant.main_file

    @property
    def size_bytes(self) -> int:
        return self.variant.size_bytes

    @property
    def cpu_only(self) -> bool:
        return quant_label(self.gguf_file) in CPU_ONLY_QUANTS

    @property
    def audio_type(self) -> Optional[str]:
        return audio_type_for_task(self.task)

    @property
    def hub_task(self) -> Optional[str]:
        return HUB_TASKS.get(self.task)

    @property
    def workflows(self) -> dict[str, WorkflowBinding]:
        return _bindings_for(self.task, self.server_task, self)

    @property
    def transcribes(self) -> bool:
        return "transcribe" in self.workflows

    @property
    def tools(self) -> tuple[str, ...]:
        return () if self.unsupported else tools_of(self)

    @property
    def tool_variants(self) -> dict[str, str]:
        return self.tools_among(lambda model: model.tools)

    def tools_among(self, offered: Callable[["AudioCppModel"], Iterable[str]]) -> dict[str, str]:
        found: dict[str, str] = {}
        denoises = False
        for variant in self.variants:
            model = self.with_variant(variant)
            for tool in offered(model):
                better = tool == "clean" and not denoises and model.separation.goal == "voice"
                denoises = denoises or better
                if better or tool not in found:
                    found[tool] = variant.key
        return {tool: found[tool] for tool in AUDIO_TOOL_IDS if tool in found}

    @property
    def clone_options(self) -> tuple[dict, ...]:
        if self.clone is None or not self.clone.tool_options:
            return self.options
        names = {o["name"] for o in self.options}
        return (*self.options, *(o for o in self.clone.tool_options if o["name"] not in names))

    @property
    def convert_options(self) -> tuple[dict, ...]:
        if self.convert is None:
            return ()
        own = tuple(o for o in self.options if o["name"] not in CONVERT_DRIVEN_OPTIONS)
        names = {o["name"] for o in own}
        return (*own, *(o for o in self.convert.tool_options if o["name"] not in names))

    @property
    def key(self) -> str:
        stem = re.sub(r"[^a-z0-9]+", "-", self.display_name.lower()).strip("-")[:24] or "model"
        digest = hashlib.sha1(f"{self.id.lower()}@{self.variant.key.lower()}".encode()).hexdigest()
        return f"{stem}-{digest[:8]}"

    @property
    def canonical_id(self) -> str:
        """Dictation records this so a reload picks the same files."""
        return f"{self.id}:{self.variant.key}"

    def with_variant(self, variant: AudioCppVariant) -> "AudioCppModel":
        base = replace(self, **variant.facts) if variant.facts else self
        model_options = dict(base.model_options)
        if variant.session_options:
            model_options["session_options"] = {
                **dict(model_options.get("session_options") or {}),
                **variant.session_options,
            }
        changes = _ace_step_variant(base, variant) if base.family == "ace_step" else {}
        if base.family in VOICES_BESIDE:
            changes = _voices_beside(base, variant)
        if base.family in VARIANT_TASKS:
            changes = VARIANT_TASKS[base.family](variant)
        model = replace(base, variant = variant, model_options = model_options, **changes)
        if model.task == "sep" and model.server_task != "s2s":
            return replace(model, options = (), option_hidden = {})
        options, hidden = apply_option_rules(
            model.family, _rule_text(model), model.spec_options, Path(variant.primary).name
        )
        return replace(model, options = options, option_hidden = hidden)


def _mossformer2_variant(variant: AudioCppVariant) -> dict[str, Any]:
    """SE enhances and SR upscales speech, which only the s2s task runs."""
    name = Path(variant.primary).name.lower()
    for token, separation in (("se", _ISOLATE_VOICE), ("sr", _RESTORE_48K)):
        if re.search(rf"(^|[-_]){token}([-_.]|$)", name):
            return {"server_task": "s2s", "separation": separation}
    return {"server_task": "sep", "separation": _SPEAKERS}


VARIANT_TASKS: dict[str, Callable[[AudioCppVariant], dict[str, Any]]] = {
    "mossformer2": _mossformer2_variant,
}


def _rule_text(model: "AudioCppModel") -> str:
    return " ".join((model.id, model.folder, model.variant.key, *model.files)).lower()


def apply_option_rules(
    family: str,
    text: str,
    options: Sequence[dict],
    served: str = "",
) -> tuple[tuple[dict, ...], dict[str, frozenset[str]]]:
    rules = rules_for(family, text, served)
    out = [dict(o) for o in options]
    hidden: dict[str, frozenset[str]] = {}
    for rule in rules:
        names = {o["name"] for o in out}
        for raw in rule.extra:
            option = _clean_option(raw)
            if option is not None and option["name"] not in names:
                names.add(option["name"])
                out.append(option)
        for option in out:
            _apply_rule(rule, option)
        for workflow, names_hidden in rule.hidden.items():
            hidden[workflow] = hidden.get(workflow, frozenset()) | frozenset(names_hidden)
    for option in out:
        # A default outside the (possibly narrowed) domain is dropped.
        if option.get("default") is not None and not validate_options(
            (option,), {option["name"]: option["default"]}
        ):
            option["default"] = None
    return tuple(out), hidden


def _apply_rule(rule: OptionRule, option: dict) -> None:
    name = option["name"]
    if name in rule.bounds:
        low, high = rule.bounds[name]
        if low is not None:
            option["min"] = low
        if high is not None:
            option["max"] = high
    if name in rule.values and option["type"] == "enum":
        option["values"] = [v for v in rule.values[name] if v in (option.get("values") or [])]
    if name in rule.defaults:
        option["default"] = rule.defaults[name]
    if option["type"] in ("int", "float") and option.get("default") is not None:
        number = float(option["default"])
        if option.get("min") is not None:
            number = max(float(option["min"]), number)
        if option.get("max") is not None:
            number = min(float(option["max"]), number)
        option["default"] = int(round(number)) if option["type"] == "int" else number


def filled_options(model: "AudioCppModel", workflow: str, values: Optional[dict]) -> dict:
    pairs = OPTION_RENAMES.get(model.family, ())
    keys = model.request_keys
    if pairs and keys is not None:
        # The schema names a renamed option by its legacy name, so strict keys must too.
        keys = keys | {old for old, canonical in pairs if canonical in keys}
    out = request_options(
        workflow_options(model, workflow),
        _legacy_option_names(values, pairs),
        keys,
        fill = (o["name"] for o in model.options) if model.fills_option_defaults else (),
    )
    for name in _unmet_requirements(model, out):
        del out[name]
    return _wire_option_names(out, pairs, model.request_keys)


def with_current_voice_name(
    model: "AudioCppModel", workflow: str, values: dict[str, Any]
) -> dict[str, Any]:
    """Saved clips and API clients can still name the built-in speaker the way the GGUF does."""
    offered = {o["name"]: o for o in workflow_options(model, workflow)}
    if "voice" not in offered or values.get("voice") is not None:
        return values
    speakers = offered["voice"].get("values") or ()
    for older in SPEAKER_OPTIONS[1:]:
        if older not in offered and values.get(older) in speakers:
            kept = {name: value for name, value in values.items() if name != older}
            return {**kept, "voice": values[older]}
    return values


def _unmet_requirements(model: "AudioCppModel", options: dict) -> set[str]:
    rules = rules_for(model.family, _rule_text(model), Path(model.variant.primary).name)
    return {
        name
        for rule in rules
        for name, needs in rule.requires.items()
        if name in options and not option_matches(needs, options)
    }


def _legacy_option_names(
    values: Optional[dict], pairs: tuple[tuple[str, str], ...]
) -> Optional[dict]:
    if not pairs or not isinstance(values, dict):
        return values
    out = dict(values)
    for old, canonical in pairs:
        if canonical in out:
            value = out.pop(canonical)
            if out.get(old) is None:
                out[old] = value
    return out


def _wire_option_names(
    options: dict, pairs: tuple[tuple[str, str], ...], keys: Optional[frozenset[str]]
) -> dict:
    """Use the canonical name only when the strict contract lists it."""
    renamed = {old: canonical for old, canonical in pairs if keys is not None and canonical in keys}
    if not renamed:
        return options
    return {renamed.get(name, name): value for name, value in options.items()}


def takes_seed(model: "AudioCppModel", workflow: str) -> bool:
    return workflow in ("speak", "clone", "music") and (
        model.request_keys is None or "seed" in model.request_keys
    )


def ignored_options(model: "AudioCppModel", workflow: str, values: Optional[dict]) -> list[str]:
    """voice travels top level and seed is the caller's to check."""
    if not isinstance(values, dict):
        return []
    offered = {o["name"] for o in workflow_options(model, workflow)}
    pairs = OPTION_RENAMES.get(model.family, ())
    legacy = {canonical: old for old, canonical in pairs}
    keys = model.request_keys
    if pairs and keys is not None:
        keys = keys | {old for old, canonical in pairs if canonical in keys}

    unmet = _unmet_requirements(model, request_options(workflow_options(model, workflow), values))

    def dropped(name: str) -> bool:
        name = legacy.get(name, name)
        return name not in offered or (keys is not None and name not in keys) or name in unmet

    return sorted(
        name for name in map(str, values) if name not in ("seed", "voice") and dropped(name)
    )


_SEED_OPTION = dict(
    name = "seed",
    type = "int",
    required = False,
    default = None,
    min = 0,
    max = 2147483647,
    values = None,
    description = "The model default gives each take a new random seed. Reuse one from a clip's menu.",
)


def workflow_options(model: "AudioCppModel", workflow: str) -> tuple[dict, ...]:
    if workflow == "convert":
        options = model.convert_options
    elif workflow == "clone":
        options = model.clone_options
    elif workflow == "edit":
        claims = set(model.edit.claims) if model.edit is not None else set()
        options = tuple(o for o in model.options if o["name"] not in claims)
    else:
        options = model.options
    hidden = set(model.option_hidden.get("*", ())) | set(model.option_hidden.get(workflow, ()))
    if workflow in ("clone", "edit", "convert"):
        hidden.add("voice")
    shown = tuple(o for o in options if o["name"] not in hidden)
    return (*shown, dict(_SEED_OPTION)) if takes_seed(model, workflow) else shown


def request_options(
    schema: Sequence[dict],
    values: Optional[dict],
    request_keys: Optional[frozenset[str]] = None,
    fill: Optional[Iterable[str]] = None,
) -> dict:
    """Defaults never fill voice; request_keys is None unless the spec is strict."""
    fill = None if fill is None else frozenset(fill)
    defaults = {
        o["name"]: o["default"]
        for o in schema
        if o.get("default") is not None
        and o["name"] != "voice"
        and (fill is None or o["name"] in fill)
        and (request_keys is None or o["name"] in request_keys)
    }
    return {**validate_options(schema, defaults), **validate_options(schema, values)}


def _ace_step_variant(model: "AudioCppModel", variant: AudioCppVariant) -> dict[str, Any]:
    """Base takes the "complete" task, turbo does not (ACE-Step-1.5 acestep/constants.py)."""
    base = bool(re.search(ACE_STEP_BASE_NAME, Path(variant.primary).name, re.IGNORECASE))
    music = model.music
    if music is not None:
        modes = []
        for m in music.modes:
            if m.id == "edit":
                actions = tuple(a for a in m.actions if a != "continue")
                m = replace(m, actions = (*actions, "continue") if base else actions)
            modes.append(m)
        music = replace(music, modes = tuple(modes))
    return {"music": music}


class AudioCppModelError(ValueError):
    """The id names an audio.cpp model Studio cannot run (task, package or variant)."""


def family_from_names(names: Iterable[str]) -> Optional[str]:
    text = " ".join(names).lower().replace(".", "")
    for family in sorted(FAMILIES, key = len, reverse = True):
        # "_" matches loosely; a digit after a letter-ending name is another family, after a digit a version.
        pattern = re.escape(family).replace("_", "[-_]?")
        if not family[-1].isdigit():
            pattern += r"(?![0-9])"
        if re.search(pattern, text):
            return family
    hints = (
        (r"minimax[-_]?music[-_]?3", "minimax_music3"),
        (r"yue[-_]?2", "yue2"),
        (r"moonshine", "moonshine_asr"),
        (r"qwen3[-_]?asr", "qwen3_asr"),
        (r"qwen3[-_]?tts", "qwen3_tts"),
        (r"parakeet", "parakeet_tdt"),
        (r"canary", "canary_asr"),
        (r"nemotron.*asr", "nemotron_asr"),
        (r"cohere[-_]?transcribe[-_]?2", "cohere_asr2"),
        (r"ming[-_]?30[-_]?tts", "ming3_tts"),
        (r"pocket[-_]?tts", "pocket_tts"),
        (r"kokoro", "kokoro_tts"),
        (r"kitten(?![-_]?tts[-_]?2)", "kitten_tts"),
        (r"piper", "piper_tts"),
        (r"inflect", "inflect_v2"),
        (r"ace[-_]?step", "ace_step"),
        (r"stable[-_]?audio", "stable_audio"),
        # Voxtral TTS speaks; only the realtime ASR model is voxtral_realtime.
        (r"voxtral(?![^ ]*tts)", "voxtral_realtime"),
    )
    for pattern, family in hints:
        if re.search(pattern, text):
            return family
    for family in sorted(runtime_specs(), key = len, reverse = True):
        pattern = re.escape(family).replace("_", "[-_]?")
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text):
            return family
    return None


def _probe_header(
    ref: AudioCppRef, candidates: Sequence[RepoFile], hf_token: Optional[str], network: bool
) -> Optional[AudioCppHeader]:
    first = None
    local_first: list[tuple[RepoFile, Optional[Path]]] = []
    for f in candidates:
        local = None
        if ref.local_path:
            local = Path(ref.local_path)
        elif ref.repo_id:
            for snapshot in snapshot_dirs(ref.repo_id):
                path = snapshot / f.path
                if path.is_file():
                    local = path
                    break
        local_first.append((f, local))
    local_first.sort(key = lambda item: item[1] is None)
    for f, local in local_first[:4]:
        header = None
        if local is not None:
            header = read_local_header(local)
        elif network and not hf_env_offline() and ref.repo_id:
            header = read_remote_header(
                ref.repo_id, f.path, hf_token, size = f.size or None, sha256 = f.sha256
            )
        if header is None:
            continue
        header = replace(header, source = f.path)
        if not header.is_audio_cpp:
            return header
        if header.family:
            return header
        first = first or header
    return first


_resolve_cache: dict[tuple, tuple[float, Optional["AudioCppModel"], bool]] = {}
_resolve_lock = threading.Lock()
_RESOLVE_TTL_SECONDS = 300.0
_known_audio_cpp_ids: set[str] = set()


def looks_like_audio_cpp(identifier: Optional[str]) -> bool:
    """Must do no I/O."""
    if is_umbrella_id(identifier):
        return True
    base, _variant = split_variant_ref(str(identifier or ""))
    return base.lower() in _known_audio_cpp_ids


def is_audio_cpp_repo(identifier: Optional[str]) -> bool:
    if looks_like_audio_cpp(identifier) or is_spec_vouched_id(identifier):
        return True
    base, _variant = split_variant_ref(str(identifier or ""))
    ref = parse_identifier(base)
    if ref is None or ref.local_path or not ref.repo_id:
        return False
    low = ref.repo_id.lower()
    if low.startswith("audio-cpp/") or any(tag in low for tag in REPO_TAGS):
        return True
    return _holds_audio_cpp(ref.repo_id, snapshot_dirs(ref.repo_id), False)


def is_chat_by_name(model: "AudioCppModel", identifier: str) -> bool:
    return bool(model.others) and not model.folder and split_variant_ref(identifier)[1] is None


def is_spec_vouched_id(identifier: Optional[str]) -> bool:
    """Reads the runtime's spec folder: for load paths, not for looks_like_audio_cpp."""
    try:
        base, _variant = split_variant_ref(str(identifier or ""))
        ref = parse_identifier(base)
    except Exception:  # noqa: BLE001 - not an id audio.cpp could own
        return False
    return ref is not None and not ref.local_path and bool(spec_vouched_family(ref.repo_id))


def resolve(
    identifier: Optional[str],
    variant: Optional[str] = None,
    hf_token: Optional[str] = None,
    *,
    network: bool = True,
    tags: Sequence[str] = (),
    gguf_hint: Optional[str] = None,
) -> Optional[AudioCppModel]:
    """None if not audio.cpp; unrunnable models resolve as unsupported; network=False reads only HF cache."""
    if identifier is None:
        return None
    base, ref_variant = split_variant_ref(str(identifier))
    ref = parse_identifier(base)
    if ref is None:
        return None
    wanted = variant or ref_variant or ref.variant_hint
    key = (
        ref.id.lower(),
        (wanted or "").lower(),
        bool(network),
        _token_id(hf_token),
        tuple(tags),
        gguf_hint or "",
        # A list leaves online-only files unread, so a load must not take its answer.
        scan_memo_active(),
    )
    with _resolve_lock:
        hit = _resolve_cache.get(key)
        generation = _forget_generation
    if hit is not None:
        unsure = not network or not hit[2] or (hit[1] is None and is_umbrella_id(ref.id))
        if time.monotonic() - hit[0] < (20.0 if unsure else _RESOLVE_TTL_SECONDS):
            return hit[1]
    if gguf_hint and ref.repo_id and not is_umbrella_id(ref.id):
        header = _probe_header(ref, [RepoFile(gguf_hint)], hf_token, network)
        if header is not None and not header.is_audio_cpp and not spec_vouched_family(ref.repo_id):
            listing = bool(wanted) or _could_be_copied((gguf_hint,))
            files = list_files(ref.repo_id, "", hf_token, network = network)[0] if listing else []
            named = _file_named(files, wanted) if wanted else None
            if named is not None and named.path != gguf_hint:
                header = _probe_header(ref, [named], hf_token, network)
            ours = header is not None and header.is_audio_cpp
            if not ours and not copied_package_files(f.path for f in files):
                with _resolve_lock:
                    if generation == _forget_generation:
                        _resolve_cache[key] = (time.monotonic(), None, header is not None)
                return None
    model, sure = _resolve_uncached(ref, wanted, hf_token, network, tuple(tags))
    with _resolve_lock:
        if len(_resolve_cache) > 256:
            _resolve_cache.clear()
        if generation == _forget_generation:
            _resolve_cache[key] = (time.monotonic(), model, sure)
        if model is not None:
            _known_audio_cpp_ids.add(model.id.lower())
    return model


def resolve_for_stt(
    model: str,
    variant: Optional[str] = None,
    hf_token: Optional[str] = None,
    *,
    network: bool = False,
) -> Optional[AudioCppModel]:
    from core.inference.audio_cpp_files import is_downloaded

    base, selected = split_variant_ref(model)
    wanted = variant or selected
    found = resolve(base, wanted, hf_token, network = network)
    if found is None or wanted or (found.transcribes and not found.unsupported):
        return found
    first = None
    for candidate in found.variants:
        row = found.with_variant(candidate)
        if row.transcribes and not row.unsupported:
            if is_downloaded(row):
                return row
            first = first or row
    return first or found


def _file_named(files: Sequence[RepoFile], wanted: str) -> Optional[RepoFile]:
    from hub.utils.gguf_plan import is_main_gguf_variant_path

    ggufs = [f for f in files if f.path.lower().endswith(".gguf")]
    exact = [f for f in ggufs if is_main_gguf_variant_path(f.path, wanted)]
    if exact:
        return min(exact, key = lambda f: f.path)
    loose = match_variant(_single_file_variants(ggufs, ""), wanted)
    return loose.files[0] if loose is not None else None


def forget(identifier: Optional[str] = None) -> None:
    global _forget_generation
    with _resolve_lock:
        # A lookup already reading the old cache must not store its answer after this.
        _forget_generation += 1
        # Downloads changed too, so the next status poll must not reuse the old listing.
        _downloaded_cache.clear()
        if identifier is None:
            _resolve_cache.clear()
            return
        low = split_variant_ref(str(identifier))[0].lower()
        for key in [k for k in _resolve_cache if k[0] == low]:
            _resolve_cache.pop(key, None)


def _resolve_uncached(
    ref: AudioCppRef,
    wanted: Optional[str],
    hf_token: Optional[str],
    network: bool,
    tags: tuple[str, ...],
) -> tuple[Optional[AudioCppModel], bool]:
    from_hub = False
    if ref.local_path:
        files = [RepoFile(Path(ref.local_path).name, _size(ref.local_path))]
    else:
        files, from_hub = list_files(ref.repo_id, ref.folder, hf_token, network = network)
    unread: list[str] = []

    def read(candidates: Sequence[RepoFile]) -> Optional[AudioCppHeader]:
        header = _probe_header(ref, candidates, hf_token, network)
        if header is None:
            unread.append(candidates[0].path)
        return header

    def held(path: str) -> bool:
        return (
            any((s / path).is_file() for s in snapshot_dirs(ref.repo_id)) if ref.repo_id else False
        )

    model = build_model(
        ref,
        files,
        read,
        from_hub = from_hub,
        beside = _listed_beside(ref, files) if files and ref.repo_id and not from_hub else (),
        wanted = wanted,
        tags = tags,
        held = held,
    )
    asked = network and not hf_env_offline() and not ref.local_path
    return model, not asked or (from_hub and not unread)


HeaderReader = Callable[[Sequence[RepoFile]], Optional[AudioCppHeader]]
_MAX_GROUP_READS = 96
_GROUP_READERS = 8
_UNKNOWN_FAMILY = "Unsloth Studio could not tell which model family this audio GGUF is."
_VOICES_IN_FILE = frozenset(("kokoro_tts", "kitten_tts", "kitten_tts2"))
REPO_TAGS = frozenset(("audio.cpp", "audiocpp", "audio-cpp"))
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


def model_groups(files: Iterable[RepoFile]) -> list[list[RepoFile]]:
    groups: dict[tuple[str, str], list[RepoFile]] = {}
    for f in files:
        whole = _SHARD_RE.sub(".gguf", f.path)
        key = (f.path.rpartition("/")[0].lower(), _model_stem(whole).lower())
        groups.setdefault(key, []).append(f)
    return list(groups.values())


def _read_groups(
    groups: Sequence[Sequence[RepoFile]], read: HeaderReader
) -> list[Optional[AudioCppHeader]]:
    asked = groups[:_MAX_GROUP_READS]
    if len(asked) < 2:
        headers = [read(group) for group in asked]
    else:
        # Pool threads start outside the list's scan scope, and would open online-only files.
        with ThreadPoolExecutor(_GROUP_READERS, thread_name_prefix = "audio-headers") as pool:
            jobs = [pool.submit(contextvars.copy_context().run, read, group) for group in asked]
            headers = [job.result() for job in jobs]
    return [*headers, *(None for _ in groups[_MAX_GROUP_READS:])]


def _identify(
    ref: AudioCppRef,
    listed: Sequence[RepoFile],
    ggufs: Sequence[RepoFile],
    read: HeaderReader,
    tags: Sequence[str],
) -> dict[str, tuple[str, Optional[AudioCppHeader]]]:
    umbrella = ref.repo_id is not None and ref.repo_id.lower() == AUDIO_CPP_REPO.lower()
    groups = [list(ggufs)] if umbrella else model_groups(ggufs)
    headers = _read_groups(groups, read)
    if umbrella and headers[0] is not None and headers[0].known_family in _VOICES_IN_FILE:
        groups = model_groups(ggufs)
        headers = (
            [h or headers[0] for h in _read_groups(groups, read)] if len(groups) > 1 else headers
        )
    named = {} if ref.local_path else spec_named_files(ref.repo_id)
    vouched = None if ref.local_path else spec_vouched_family(ref.repo_id)
    if not (named or vouched or umbrella or ref.local_path):
        named = copied_package_files(f.path for f in listed)
    known = next((h.known_family for h in headers if h is not None and h.known_family), None)
    owner = str(ref.repo_id or "").split("/")[0].lower()
    text = " ".join((ref.id, *(f.path for f in ggufs))).lower()
    says_so = (
        *(umbrella, owner == "audio-cpp", known is not None),
        *(any(t.lower() in REPO_TAGS for t in tags), "audiocpp" in text, "audio.cpp" in text),
    )
    tagged = set(tags) & (FAMILIES.keys() | runtime_specs().keys())
    own_folders = {
        f.path.rpartition("/")[0]
        for group, header in zip(groups, headers)
        for f in group
        if f.path.lower() in named or (header is not None and header.is_audio_cpp)
    }

    def guess(path: str) -> str:
        if len(tagged) == 1:
            return next(iter(tagged))
        return (
            family_from_names((path,))
            or family_from_names((ref.id, ref.folder, text))
            or known
            or ""
        )

    found: dict[str, tuple[str, Optional[AudioCppHeader]]] = {}
    for group, header in zip(groups, headers):
        ours = header is not None and header.is_audio_cpp
        for f in group:
            vouch = named.get(f.path.lower()) or vouched
            family = (header.known_family if ours else None) or vouch
            if header is not None and not ours and f.path.lower() not in named and own_folders:
                if f.path.rpartition("/")[0] not in own_folders:
                    continue
            if not family and not ours and (header is not None or not any(says_so)):
                continue
            if vouch and not ours and family_policy(family, runtime_spec(family)).unsupported:
                # Only the spec claims it (d1-Omni is a llama.cpp chat GGUF): leave it to llama.cpp.
                continue
            found[f.path] = (family or guess(f.path), header if ours else None)
    return found


def _family_facts(
    ref: AudioCppRef,
    family: str,
    embedded: Optional[dict],
    path: str,
    header: Optional[AudioCppHeader] = None,
) -> dict[str, Any]:
    if not family:
        return dict(family = "", task = "", server_task = "", unsupported = _UNKNOWN_FAMILY)
    from core.inference.audio_cpp_server import SPEC_FIRST_RUNTIME, runtime_release_key

    spec = runtime_spec(family)
    # Follow the spec the runtime checks: v0.9.2 reads model_specs/ first, older only the GGUF's.
    release = runtime_release_key()
    runtime_first = release is not None and release >= SPEC_FIRST_RUNTIME
    contract = None if release is not None and not runtime_first else spec
    names = (path, ref.folder, ref.id)
    kind = ((header.config if header is not None else None) or {}).get("tts_model_type")
    if family == "qwen3_tts" and isinstance(kind, str):
        names = (kind.replace("_", ""), *names)
    label = (embedded or {}).get("display_name")
    label = label if isinstance(label, str) and label.strip() else ref.display_name
    policy = family_policy(family, contract or embedded, names, label)
    options = option_schema(policy, contract, embedded, known_as = names, header = header)
    defaults = dict(policy.request_defaults)
    voice = next((o["default"] for o in options if o["name"] == "voice"), None)
    options = tuple(o for o in options if o["name"] != "voice" or len(o["values"]) > 1)
    if voice and ("voice" in defaults or voice != _listed_voices(contract or embedded).default):
        defaults["voice"] = voice
    return dict(
        family = family,
        task = policy.task,
        server_task = policy.default_server_task,
        needs_espeak = policy.needs_espeak,
        request_defaults = defaults,
        model_options = dict(policy.model_options),
        spec_options = options,
        unsupported = policy.unsupported,
        speaks = policy.speaks,
        clone = policy.clone,
        companions = policy.companions,
        required_inputs = _required_inputs(contract, embedded, policy),
        edit = policy.edit,
        convert = policy.convert,
        separation = policy.separation,
        music = music_with_spec_bounds(policy.music, _raw_request_options(contract, embedded)),
        request_keys = _request_keys(contract, embedded, runtime_first = runtime_first),
        fills_option_defaults = family in FAMILIES or not _spans_tasks(contract or embedded),
        design = policy.design,
        also_transcribes = policy.also_transcribes,
    )


def _variants_of(
    ref: AudioCppRef,
    listed: Sequence[RepoFile],
    ggufs: Sequence[RepoFile],
    found: dict[str, tuple[str, Optional[AudioCppHeader]]],
    beside: Sequence[RepoFile] = (),
) -> list[AudioCppVariant]:
    umbrella = ref.repo_id is not None and ref.repo_id.lower() == AUDIO_CPP_REPO.lower()
    families = [name for name, _n in Counter(f for f, _header in found.values()).most_common()]
    packages: dict[str, tuple[bool, list[AudioCppVariant]]] = {}
    embedded: dict[str, Optional[dict]] = {}
    for family, header in found.values():
        if header is not None and header.spec:
            embedded.setdefault(family, header.spec)
    for family in families:
        spec = runtime_spec(family) or embedded.get(family)
        table = FAMILIES.get(family)
        if table is not None and table.package:
            packages[family] = (False, _package_variants(table, listed, ref.folder))
        elif not ref.local_path and (not umbrella or table is None):
            rows = spec_package_variants(spec, ref.repo_id, ref.folder, listed)
            if rows is not None:
                packages[family] = (True, rows)
    claimed = {f.path for _packed, rows in packages.values() for v in rows for f in v.files}
    # A spec package may name a file that _SKIP_FILE_RE drops (a preset voice clip).
    files = [f for f in listed if not _SKIP_FILE_RE.search(f.path) and f.path not in claimed]
    singles: dict[str, list[AudioCppVariant]] = {}
    beside = [f for f in beside if not _SKIP_FILE_RE.search(f.path)]
    rows = _single_file_variants([*files, *beside], ref.folder, unloadable = True)
    if ref.repo_id and not ref.folder and not ref.local_path:
        rows = _hub_keyed(rows, [*listed, *beside])
    for variant in rows:
        if variant.primary in found:
            singles.setdefault(found[variant.primary][0], []).append(variant)
    out: list[AudioCppVariant] = []
    for family in families:
        packed, rows = packages.get(family, (False, None))
        if rows is None:
            rows = sorted(singles.get(family, ()), key = _variant_rank)
            spec = runtime_spec(family) or embedded.get(family)
            recommended = {f.lower() for f in recommended_gguf_files(spec)}
            if len(recommended) == 1:
                rows.sort(key = lambda v: Path(v.main_file).name.lower() not in recommended)
        elif not rows:
            own = next(f for f in ggufs if found.get(f.path, (None,))[0] == family)
            rows = [AudioCppVariant(quant_label(own.path), (own,), own.path)]
            rows[0].facts["unsupported"] = PACKAGE_INCOMPLETE
        for variant in rows:
            _family, header = found.get(variant.main_file, (family, None))
            spec = header.spec if header is not None and header.spec else embedded.get(family)
            facts = _family_facts(ref, family, spec, variant.main_file, header)
            facts["spec_packaged"] = packed
            facts["unsupported"] = (
                facts["unsupported"]
                or variant.facts.get("unsupported")
                or _unloadable_reason(variant.primary)
            )
            out.append(replace(variant, facts = facts))
    return out


def build_model(
    ref: AudioCppRef,
    listed: Sequence[RepoFile],
    read: HeaderReader,
    *,
    from_hub: bool = True,
    beside: Sequence[RepoFile] = (),
    wanted: Optional[str] = None,
    tags: Sequence[str] = (),
    held: Callable[[str], bool] = lambda _path: False,
) -> Optional[AudioCppModel]:
    ggufs = [
        f for f in listed if f.path.lower().endswith(".gguf") and not _SKIP_FILE_RE.search(f.path)
    ]
    if not ggufs:
        return None
    found = _identify(ref, [*listed, *beside], ggufs, read, tags)
    if not found:
        return None
    every = _variants_of(ref, listed, ggufs, found, beside)
    if ref.local_path:
        every = [_local_variant(ref, v, found) for v in every]
    if not every:
        return None
    usable = [v for v in every if not v.facts["unsupported"]]
    unloadable = [v for v in every if _unloadable_reason(v.primary)]
    variants = usable or [v for v in every if v not in unloadable]
    aside = tuple(v for v in every if v not in variants)
    default = (variants or every)[0]
    chosen = default
    reason = None
    if wanted:
        low = wanted.strip().replace("\\", "/").lower()
        if ref.repo_id and not ref.folder and not any(low == v.key.lower() for v in every):
            named = _file_named(listed, low)
            if named is not None and named in _other_engines(ggufs, found, every):
                return None
        chosen = next((v for v in aside if low in (v.key.lower(), v.main_file.lower())), None)
        chosen = chosen or match_variant(variants or every, wanted, ref.folder, held)
        if chosen is None:
            others = [f for f in ggufs if f.path not in found]
            if match_variant(_single_file_variants(others, ref.folder), wanted, ref.folder):
                return None
            reason = f"Variant '{wanted}' not found. Available variants: " + ", ".join(
                v.key for v in variants or every
            )
            chosen = default
        elif chosen.alias:
            if chosen.primary[: -len(".gguf")].lower() == low:
                chosen = replace(chosen, key = chosen.primary[: -len(".gguf")])
        elif (not from_hub or "/" not in chosen.key) and chosen.key.lower() != low:
            chosen = _rescoped(chosen, wanted)
    if chosen.primary and not ref.local_path:
        family, header = found.get(chosen.primary, (chosen.facts["family"], None))
        if header is not None and header.source not in (None, chosen.primary):
            # Quants can embed different specs.
            own = read([next(f for f in chosen.files if f.path == chosen.primary)])
            if own is not None and own.known_family and own.spec:
                facts = _family_facts(ref, own.known_family, own.spec, chosen.primary, own)
                facts["unsupported"] = facts["unsupported"] or chosen.facts["unsupported"]
                facts["spec_packaged"] = chosen.facts["spec_packaged"]
                chosen = replace(chosen, facts = facts)
    model = AudioCppModel(
        id = ref.id,
        repo_id = ref.repo_id,
        folder = ref.folder,
        display_name = ref.display_name,
        variant = default,
        variants = tuple(variants),
        default_variant = default.key,
        local_path = ref.local_path,
        tags = tuple(tags),
        from_hub = from_hub,
        unloadable = aside,
        others = _other_engines(ggufs, found, every),
        **default.facts,
    ).with_variant(chosen)
    return replace(model, unsupported = model.unsupported or reason) if reason else model


def _other_engines(
    ggufs: Sequence[RepoFile], found: Iterable[str], variants: Sequence[AudioCppVariant]
) -> tuple[RepoFile, ...]:
    if any(not v.primary or v.facts.get("spec_packaged") for v in variants):
        return ()
    ours = {*found, *(f.path for v in variants for f in v.files)}
    from hub.utils.gguf_plan import is_companion_gguf_path

    others = tuple(
        f
        for f in ggufs
        if "imatrix" not in f.path.lower()
        and (f.path not in ours or is_companion_gguf_path(f.path))
    )
    return others if any(not is_companion_gguf_path(f.path) for f in others) else ()


def _local_variant(
    ref: AudioCppRef,
    variant: AudioCppVariant,
    found: dict[str, tuple[str, Optional[AudioCppHeader]]],
) -> AudioCppVariant:
    family, header = found.get(variant.main_file, ("", None))
    facts = dict(variant.facts)
    table = FAMILIES.get(family)
    spec = runtime_spec(family) or (header.spec if header is not None else None)
    if not (table and table.package) and not _local_package_complete(spec, str(ref.local_path)):
        facts["unsupported"] = facts["unsupported"] or LOCAL_PACKAGE_INCOMPLETE
    return replace(variant, primary = str(ref.local_path), facts = facts)


def _rescoped(chosen: AudioCppVariant, wanted: str) -> AudioCppVariant:
    """A cache-only listing keys rows more loosely: keep the full listing's key."""
    text = wanted.strip().strip("/")
    head, _, tail = text.rpartition("/")
    quant = chosen.key.rpartition("/")[2]
    scope = head if tail.lower() == quant.lower() else ""
    if (
        not scope
        and "/" not in chosen.key
        and re.fullmatch(r"[A-Za-z0-9]+", text)
        and not _is_quant(text)
    ):
        scope = text
    if not scope:
        return chosen
    label = f"{quant} · {scope.rsplit('/', 1)[-1]}"
    return replace(chosen, key = f"{scope}/{quant}", label = label)


def _spans_tasks(spec: Optional[dict]) -> bool:
    kinds = set()
    for task in (spec or {}).get("tasks") or []:
        name = str(task).lower()
        # "edit" is a music edit for some families and a speech edit for others.
        token = None if name == "edit" else _SPEC_TO_SERVER_TASK.get(name, name)
        if token in ("tts", "clon", "vdes"):
            kinds.add("speech")
        elif token in ("gen", "asr", "sep", "s2s"):
            kinds.add(token)
    return len(kinds) > 1


def _request_source(spec: Optional[dict], embedded: Optional[dict]) -> dict:
    if spec is None or not ((spec.get("options") or {}).get("request")):
        spec = embedded
    return spec if isinstance(spec, dict) else {}


def _raw_request_options(spec: Optional[dict], embedded: Optional[dict]) -> list:
    raw = (_request_source(spec, embedded).get("options") or {}).get("request") or []
    return raw if isinstance(raw, list) else []


def _request_keys(
    spec: Optional[dict],
    embedded: Optional[dict],
    runtime_first: bool = False,
) -> Optional[frozenset[str]]:
    # v0.9.1 checks the GGUF's embedded v1 contract first; v0.9.2 checks model_specs/ first.
    if (
        not runtime_first
        and isinstance(embedded, dict)
        and embedded.get("schema_version") is not None
    ):
        if (embedded.get("options") or {}).get("request"):
            spec = None
    if _request_source(spec, embedded).get("schema_version") is None:
        return None
    names = frozenset(
        str(item.get("name")).strip()
        for item in _raw_request_options(spec, embedded)
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    )
    return names or None


# Studio fills these from request fields, so a required one is a field the user must give.
_REQUIRED_INPUT_NAMES = ("instruct", "reference_text")


def _required_inputs(
    spec: Optional[dict],
    embedded: Optional[dict],
    policy: Optional[AudioCppFamily] = None,
) -> tuple[str, ...]:
    defaulted = set(((policy.request_defaults if policy else {}) or {}).get("options") or {})
    source = spec
    if source is None or not ((source.get("options") or {}).get("request")):
        source = embedded
    raw = ((source or {}).get("options") or {}).get("request") or []
    found = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("required"):
            continue
        name = str(item.get("name") or "").strip()
        if name in _REQUIRED_INPUT_NAMES and name not in found and name not in defaulted:
            found.append(name)
    return tuple(found)


def _size(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def package_variant_files(names: Iterable[str]) -> Optional[dict[str, tuple[str, ...]]]:
    """Must stay a pure function of the names: the GGUF download planner uses it."""
    present = set(names)
    for policy in _FAMILY_LIST:
        if not policy.package:
            continue
        found = {
            key: tuple(f"{root}/{rel}" if root else rel for rel in package.files)
            for key, root, package in _located_packages(policy, present)
        }
        if found:
            return found
    return spec_package_files(present)


_spec_primaries_cache: list[tuple[dict, frozenset[str]]] = []


def spec_package_files(present: set) -> Optional[dict[str, tuple[str, ...]]]:
    specs = runtime_specs()
    if not _spec_primaries_cache or _spec_primaries_cache[0][0] is not specs:
        primaries = frozenset(
            p.primary
            for spec in specs.values()
            for p in spec_packages.spec_packages(spec)
            if p.primary and len(p.files) > 1
        )
        _spec_primaries_cache[:] = [(specs, primaries)]
    if present.isdisjoint(_spec_primaries_cache[0][1]):
        return None
    listing = [RepoFile(name, 0) for name in present]
    for spec in specs.values():
        umbrella = AUDIO_CPP_REPO.lower()
        repos = {p.repo for p in spec_packages.spec_packages(spec) if p.repo.lower() != umbrella}
        for repo in sorted(repos - {""}):
            variants = spec_package_variants(spec, repo, "", listing)
            if variants:
                return {v.key: tuple(f.path for f in v.files) for v in variants}
    return None


def companion_files(path: str, names: Iterable[str]) -> tuple[str, ...]:
    """Must stay a pure function of the names: the GGUF download planner uses it."""
    folder, sep, _ = path.partition("/")
    policy = FAMILIES.get(family_from_names((folder,)) or "") if sep else None
    if policy is None or not policy.companions:
        return ()
    names = list(names)
    found = []
    for companion in policy.companions:
        sub = companion.id[len(_UMBRELLA_PREFIX) :]
        files = [RepoFile(name, 0) for name in names if name.startswith(f"{sub}/")]
        variant = match_variant(_single_file_variants(files, sub), companion.variant, sub)
        if variant is not None:
            found.append(variant.primary)
    return tuple(found)


def _download_job_offline() -> bool:
    """Mirrors huggingface_hub's env rule for the download job: no strip, HF_HUB_OFFLINE first."""
    try:
        from huggingface_hub.constants import ENV_VARS_TRUE_VALUES
        from utils.hf_cache_settings import get_hf_cache_paths

        env = get_hf_cache_paths().child_env()
        value = env.get("HF_HUB_OFFLINE") or env.get("TRANSFORMERS_OFFLINE")
        return bool(value) and value.upper() in ENV_VARS_TRUE_VALUES
    except Exception:  # noqa: BLE001
        return hf_env_offline()


def _fetches_gguf(
    repo_id: str,
    path: str,
    hf_token: Optional[str],
    hub_cache: Optional[Path] = None,
) -> bool:
    """Whether a job fetches GGUF path: False for non-GGUFs or if Hub's current file is cached (offline: any copy)."""
    if not path.lower().endswith(".gguf"):
        return False
    try:
        snapshots = snapshot_dirs(repo_id, hub_cache)
    except Exception:  # noqa: BLE001 - an unreadable cache is one to fetch into
        snapshots = []
    on_disk = any((snapshot / path).is_file() for snapshot in snapshots)
    if _download_job_offline():
        return not on_disk
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        meta = get_hf_file_metadata(hf_hub_url(repo_id, path), token = hf_token or None, timeout = 10)
    except Exception:  # noqa: BLE001 - unreachable Hub: judge by the cache alone
        return not on_disk
    etag, commit = getattr(meta, "etag", None), getattr(meta, "commit_hash", None)
    if not etag or not snapshots:
        return not on_disk
    repo_dir = snapshots[0].parent.parent
    if (repo_dir / "blobs" / etag).is_file():
        return False
    return not (commit and (repo_dir / "snapshots" / commit / path).is_file())


def _refuse_stale_download(
    model: AudioCppModel,
    hf_token: Optional[str],
    fetched: Sequence[str] = (),
    hub_cache: Optional[Path] = None,
) -> None:
    from core.inference.audio_cpp_server import (
        SPEC_FIRST_RUNTIME,
        AudioCppRuntimeTooOldError,
        runtime_release_key,
        stale_runtime_download_problem,
    )

    release = runtime_release_key()
    if release is None or release >= SPEC_FIRST_RUNTIME:
        return
    # The planner adds the companions' files (MioTTS's MioCodec) to the same job.
    checked = [model]
    for companion in model.companions:
        try:
            found = resolve(companion.id, companion.variant, hf_token, network = not hf_env_offline())
        except Exception:  # noqa: BLE001 - the planner reports a companion it cannot find
            found = None
        if found is not None:
            checked.append(found)
    for item in checked:
        if item.local_path or not item.repo_id:
            continue
        if any(
            f.path in fetched or _fetches_gguf(item.repo_id, f.path, hf_token, hub_cache)
            for f in item.variant.files
        ):
            raise AudioCppRuntimeTooOldError(
                stale_runtime_download_problem(item, assume_fetched = True)
            )


def refuse_stale_download(
    identifier: Optional[str],
    variant: Optional[str],
    hf_token: Optional[str] = None,
    *,
    files: Sequence[str] = (),
    hub_cache: Optional[Path] = None,
) -> None:
    """Gates non-umbrella repos and scoped files; download_target gates umbrella folder rows."""
    from core.inference.audio_cpp_server import SPEC_FIRST_RUNTIME, runtime_release_key

    release = runtime_release_key()
    if release is None or release >= SPEC_FIRST_RUNTIME or not identifier:
        return
    # None means the row's own variant.
    rows: dict[str, Optional[list[str]]] = {identifier: None}
    if files:
        # A scoped job fetches exactly these files: only GGUFs it would download count.
        wanted = [f for f in files if _fetches_gguf(identifier, f, hf_token, hub_cache)]
        umbrella = identifier.lower() + "/" == _UMBRELLA_PREFIX
        rows = {}
        for name in wanted:
            if umbrella and "/" not in name:
                continue
            row = f"{AUDIO_CPP_REPO}/{name.split('/')[0]}" if umbrella else identifier
            rows.setdefault(row, []).append(name)
    elif is_umbrella_id(identifier):
        return
    network = not hf_env_offline()
    for row, names in sorted(rows.items()):
        try:
            model = resolve(row, None if names else variant, hf_token, network = network)
            checked = [model] if model is not None else []
            if model is not None and names:
                keys = {v.key for v in model.variants if any(f.path in names for f in v.files)}
                checked = [
                    model
                    if key == model.variant.key
                    else resolve(row, key, hf_token, network = network)
                    for key in sorted(keys)
                ] or checked
        except Exception:  # noqa: BLE001 - a repo that cannot be resolved is the downloader's to report
            continue
        for found in checked:
            if found is not None:
                _refuse_stale_download(found, hf_token, names or (), hub_cache)


def download_target(
    identifier: Optional[str],
    variant: Optional[str],
    hf_token: Optional[str] = None,
    persist: bool = True,
    hub_cache: Optional[Path] = None,
) -> Optional[tuple[str, str]]:
    if not is_umbrella_id(identifier):
        return None
    model = resolve(identifier, variant, hf_token, network = not hf_env_offline())
    if model is None or not model.repo_id or not model.variant.primary:
        return None
    if persist:
        _refuse_stale_download(model, hf_token, hub_cache = hub_cache)
    from hub.utils.gguf import gguf_variant_key

    key = gguf_variant_key(model.variant.primary)
    # A cache-only listing may key by bare quant: record Hub listings only.
    if model.from_hub:
        row = (model.id, model.variant.key)
        with _job_rows_lock:
            _job_rows[(model.repo_id.lower(), key.lower())] = row
        # Save only at job start: a status poll after completion would recreate the dropped file.
        if persist and _saved_job_row(key) != row:
            _save_job_row(key, row)
    return model.repo_id, key


# (umbrella repo, planner key) -> (row id, quant): a file in flight has no cache entry yet.
_job_rows: dict[tuple[str, str], tuple[str, str]] = {}
_job_rows_lock = threading.Lock()
# One file per key, so concurrent backends never merge a map.
_JOB_ROWS_DIR = "audio_cpp_job_rows"


def _job_row_path(key: str, create: bool = False) -> Optional[Path]:
    from hub.utils.state_dir import state_root

    root = state_root(create = create)
    if root is None:
        return None
    folder = root / _JOB_ROWS_DIR
    if create:
        try:
            folder.mkdir(exist_ok = True)
        except OSError:
            return None
    return folder / f"{hashlib.sha256(key.lower().encode()).hexdigest()[:32]}.json"


def _saved_job_row(key: str) -> Optional[tuple[str, str]]:
    try:
        path = _job_row_path(key)
        data = json.loads(path.read_text(encoding = "utf-8")) if path is not None else None
    except Exception:  # noqa: BLE001 - unreadable, malformed or absurdly nested: no saved row
        return None
    if not (isinstance(data, list) and len(data) == 3 and all(isinstance(v, str) for v in data)):
        return None
    saved_key, row_id, quant = data
    # A damaged file must not rename another model.
    folder = key.split("/", 1)[0]
    if saved_key.lower() != key.lower() or not quant:
        return None
    if row_id.lower() != f"{AUDIO_CPP_REPO}/{folder}".lower():
        return None
    return row_id, quant


def _save_job_row(key: str, row: Optional[tuple[str, str]]) -> None:
    path = _job_row_path(key, create = row is not None)
    if path is None:
        return
    if row is None:
        try:
            path.unlink(missing_ok = True)
        except OSError as exc:
            logger.debug("audio.cpp: could not drop the row of %s: %s", key, exc)
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps([key, *row]), encoding = "utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug("audio.cpp: could not save the row of %s: %s", key, exc)
        try:
            tmp.unlink(missing_ok = True)
        except OSError:
            pass


def forget_job_row(repo_id: Optional[str], variant: Optional[str]) -> None:
    """Drops the umbrella job's saved row after the job ends; this process keeps its own in-memory copy."""
    if str(repo_id or "").lower() != AUDIO_CPP_REPO.lower() or not variant:
        return
    _save_job_row(variant.replace("\\", "/"), None)


def folder_row_for_download(repo_id: str, variant: Optional[str]) -> Optional[tuple[str, str]]:
    if str(repo_id or "").lower() != AUDIO_CPP_REPO.lower() or not variant or "/" not in variant:
        return None
    with _job_rows_lock:
        started = _job_rows.get((repo_id.lower(), variant.replace("\\", "/").lower()))
    if started is None:
        started = _saved_job_row(variant.replace("\\", "/"))
    if started is not None:
        return started
    parts = variant.replace("\\", "/").split("/")
    row_id = f"{AUDIO_CPP_REPO}/{parts[0]}"
    try:
        model = resolve(row_id, network = False)
    except Exception:  # noqa: BLE001 - the path-derived key below still names it
        model = None
    if model is not None:
        from hub.utils.gguf import gguf_variant_key
        for candidate in model.cache_variants:
            if candidate.primary and gguf_variant_key(candidate.primary).lower() == variant.lower():
                return row_id, candidate.key
    return row_id, "/".join([*parts[1:-1], quant_label(f"{parts[-1]}.gguf")])


def cached_folder_target(
    identifier: Optional[str], variant: Optional[str] = None
) -> Optional[tuple[str, list[str]]]:
    """From cache only; never widens to the whole repo: an empty list means nothing of this folder is cached."""
    if not is_umbrella_id(identifier):
        return None
    base, inline = split_variant_ref(str(identifier))
    ref = parse_identifier(base)
    if ref is None or not ref.folder:
        return None
    # No Hub folder has a colon; on Windows snapshot / "C:" would name the snapshot root.
    if ":" in ref.folder:
        return AUDIO_CPP_REPO, []
    wanted = (variant or "").strip() or inline or ref.variant_hint
    model = resolve(ref.id, wanted, network = False)
    chosen: list[AudioCppVariant] = []
    if model is not None and model.repo_id:
        if wanted:
            chosen = _cached_variants_named(model.cache_variants, wanted, ref.folder)
        else:
            snapshots = snapshot_dirs(model.repo_id)
            chosen = [
                v
                for v in model.cache_variants
                if v.primary
                and any((s / v.primary).exists() or (s / v.primary).is_symlink() for s in snapshots)
            ]
    from hub.utils.gguf import gguf_variant_key

    keys = [gguf_variant_key(v.primary) for v in chosen if v.primary]
    if wanted and keys:
        return AUDIO_CPP_REPO, keys
    if (
        wanted
        and model is not None
        and _on_disk_quant_named(model.cache_variants, wanted, ref.folder)
    ):
        return AUDIO_CPP_REPO, []
    # A quant cancelled before any file finished has only download state.
    partial = _folder_state_keys(ref.folder)
    if wanted:
        partial = [k for k in partial if _state_key_named(k, wanted, ref.folder)]
        return AUDIO_CPP_REPO, partial if len(partial) == 1 else []
    seen = {k.lower() for k in keys}
    return AUDIO_CPP_REPO, keys + [k for k in partial if k.lower() not in seen]


def _on_disk_quant_named(variants: Sequence[AudioCppVariant], wanted: str, folder: str) -> bool:
    found, quant_given = _variants_matching(variants, wanted, folder)
    return quant_given and len(found) > 1


def _folder_state_keys(folder: str) -> list[str]:
    try:
        from hub.utils import download_manifest
        found = {
            key
            for listing in (
                download_manifest.iter_variant_manifests(
                    "model", AUDIO_CPP_REPO, hub_cache = _hub_cache()
                ),
                download_manifest.iter_variant_markers(
                    "model", AUDIO_CPP_REPO, hub_cache = _hub_cache()
                ),
            )
            for key, _path in listing
        }
    except Exception:  # noqa: BLE001 - unreadable state names nothing more
        return []
    prefix = f"{folder.lower()}/"
    return sorted(k for k in found if k.lower().startswith(prefix) and len(k) > len(prefix))


def _state_key_named(key: str, wanted: str, folder: str) -> bool:
    low = wanted.strip().replace("\\", "/").strip("/").lower()
    path = key.lower()
    stem = path.rsplit("/", 1)[-1]
    if not low or low in (path, stem, f"{stem}.gguf") or f"{folder.lower()}/{low}" == path:
        return bool(low)
    parts = [p for p in low.split("/") if p]
    if quant_label(f"{stem}.gguf").lower() != parts[-1]:
        return False
    dirs = set(path.split("/")[1:-1])
    folder_words = set(re.split(r"[-_.]+", folder.lower()))
    words = dirs | (set(re.split(r"[-_.]+", stem)) - folder_words)
    return all(_scope_word_matches(w, words, stem) for w in parts[:-1])


def _scope_word_matches(word: str, scope: set[str], stem: str) -> bool:
    """A compound's parts may all be folder words, which scope omits, so match them in the stem."""
    if word in scope:
        return True
    parts = [p for p in re.split(r"[-_.]+", word) if p]
    if len(parts) < 2:
        return False
    # Adjacent and in order: multilingual-ctc must not name multilingual-large-ctc.
    words = [w for w in re.split(r"[-_.]+", stem) if w]
    return any(words[i : i + len(parts)] == parts for i in range(len(words) - len(parts) + 1))


def _cached_variants_named(
    variants: Sequence[AudioCppVariant], wanted: str, folder: str
) -> list[AudioCppVariant]:
    """A quant must pick exactly one, never a ranked default as match_variant would."""
    found, quant_given = _variants_matching(variants, wanted, folder)
    return found if not quant_given or len(found) == 1 else []


def _variants_matching(
    variants: Sequence[AudioCppVariant], wanted: str, folder: str
) -> tuple[list[AudioCppVariant], bool]:
    low = wanted.strip().replace("\\", "/").strip("/").lower()
    for exact in (
        [v for v in variants if v.key.lower() == low],
        [v for v in variants if v.main_file.lower() in (low, f"{folder}/{low}".lower())],
        [v for v in variants if v.main_file.rsplit("/", 1)[-1].lower() in (low, f"{low}.gguf")],
    ):
        if len(exact) == 1:
            return exact, False
        if exact:
            return [], False
    parts = [p for p in low.split("/") if p]
    if not parts:
        return [], False
    quants = {quant_label(v.main_file).lower() for v in variants}
    quant = parts[-1] if parts[-1] in quants else None
    words = parts[:-1] if quant else parts
    folder_words = set(re.split(r"[-_.]+", folder.lower()))

    def stem_of(v: AudioCppVariant) -> str:
        return v.main_file.rsplit("/", 1)[-1].lower().removesuffix(".gguf")

    def scope(v: AudioCppVariant) -> set[str]:
        return set(v.key.lower().split("/")[:-1]) | (
            set(re.split(r"[-_.]+", stem_of(v))) - folder_words
        )

    found = [
        v
        for v in variants
        if (quant is None or quant_label(v.main_file).lower() == quant)
        and all(_scope_word_matches(w, scope(v), stem_of(v)) for w in words)
    ]
    return found, quant is not None


def _repo_id_cased_in(repo_id: str, hub_cache: Path) -> str:
    name = "models--" + repo_id.replace("/", "--")
    if (hub_cache / name).is_dir():
        return repo_id
    try:
        match = next((p for p in hub_cache.iterdir() if p.name.lower() == name.lower()), None)
    except OSError:
        return repo_id
    return match.name[len("models--") :].replace("--", "/") if match else repo_id


def folder_snapshot_dir(
    identifier: Optional[str], hub_cache: Optional[Path] = None
) -> Optional[Path]:
    ref = parse_identifier(split_variant_ref(str(identifier or ""))[0])
    if ref is None or not ref.folder or not ref.repo_id or ":" in ref.folder:
        return None
    repo_id = ref.repo_id if hub_cache is None else _repo_id_cased_in(ref.repo_id, hub_cache)
    snapshots = [s for s in snapshot_dirs(repo_id, hub_cache) if (s / ref.folder).is_dir()]
    # The snapshot holding a variant's weights, not a newer metadata-only or partial one.
    from core.inference.audio_cpp_files import _file_complete

    model = resolve(ref.id, network = False)
    variants = [v for v in (model.cache_variants if model is not None else ()) if v.files]
    for snapshot in snapshots:
        if any(all(_file_complete(snapshot / f.path, f.size) for f in v.files) for v in variants):
            return snapshot / ref.folder
    for snapshot in snapshots:
        if any(p.suffix.lower() == ".gguf" for p in (snapshot / ref.folder).rglob("*")):
            return snapshot / ref.folder
    return snapshots[0] / ref.folder if snapshots else None


def require_runnable(model: AudioCppModel, task: Optional[str] = None) -> None:
    if model.unsupported:
        raise AudioCppModelError(model.unsupported)
    if task == "asr" and not model.transcribes:
        raise AudioCppModelError(f"{model.display_name} is not a speech-to-text model.")
    # Speech, music and separation models share the main audio slot.
    if task in ("tts", "music") and model.task not in ("tts", "music", "sep"):
        if model.task == "asr":
            raise AudioCppModelError(
                f"{model.display_name} is a speech-to-text model. Use it on the Transcribe page, "
                "through /v1/audio/transcriptions, or pick it for dictation in Settings > Voice."
            )
        raise AudioCppModelError(f"{model.display_name} is not a speech or music model.")


def asr_refusal(identifier: Optional[str]) -> Optional[str]:
    try:
        model = resolve(identifier, network = False)
    except Exception:  # noqa: BLE001 - not resolvable from the cache: not an audio.cpp model
        return None
    if model is None or model.task != "asr":
        return None
    try:
        require_runnable(model, "tts")
    except AudioCppModelError as exc:
        return str(exc)
    return None


def repo_of(identifier: Optional[str]) -> Optional[str]:
    """Must do no I/O."""
    base, _variant = split_variant_ref(str(identifier or ""))
    ref = parse_identifier(base) if not base.lower().endswith(".gguf") else None
    return ref.repo_id if ref is not None else None


RECOMMENDED_STT_MODELS: tuple[str, ...] = tuple(
    f"{AUDIO_CPP_REPO}/{folder}"
    for folder in (
        "Qwen3-ASR-0.6B-GGUF",
        "Qwen3-ASR-1.7B-GGUF",
        "Parakeet-TDT-0.6B-v3-GGUF",
        "Canary-180M-Flash-GGUF",
        "Moonshine-Streaming-GGUF",
        "Nemotron-3.5-ASR-Streaming-0.6B-GGUF",
    )
)


_downloaded_cache: dict[Optional[str], tuple[float, list[AudioCppModel]]] = {}
_forget_generation = 0
_DOWNLOADED_TTL_SECONDS = 10.0


def downloaded_models(task: Optional[str] = None) -> list[AudioCppModel]:
    """Status polls hit this: reads only GGUF headers and caches briefly."""
    with _resolve_lock:
        hit = _downloaded_cache.get(task)
        generation = _forget_generation
    if hit is not None and time.monotonic() - hit[0] < _DOWNLOADED_TTL_SECONDS:
        return list(hit[1])
    out = _scan_downloaded(task)
    with _resolve_lock:
        if generation == _forget_generation:
            _downloaded_cache[task] = (time.monotonic(), out)
    return list(out)


@in_scan_memo
def _scan_downloaded(task: Optional[str]) -> list[AudioCppModel]:
    from core.inference import audio_cpp_files

    out: list[AudioCppModel] = []
    root = _hub_cache()
    try:
        repo_dirs = [p for p in root.iterdir() if p.name.startswith("models--") and p.is_dir()]
    except OSError:
        return out
    vouched = vouched_repos()
    for repo_dir in repo_dirs:
        repo_id = repo_dir.name[len("models--") :].replace("--", "/")
        snapshots = snapshot_dirs(repo_id, root)
        if not snapshots:
            continue
        ids: list[str] = []
        if repo_id.lower() == AUDIO_CPP_REPO.lower():
            folders = set()
            for snapshot in snapshots:
                try:
                    folders.update(p.name for p in snapshot.iterdir() if p.is_dir())
                except OSError:
                    continue
            ids = [f"{AUDIO_CPP_REPO}/{name}" for name in sorted(folders)]
        else:
            if not _holds_audio_cpp(repo_id, snapshots, repo_id.lower() in vouched):
                continue
            ids = [repo_id]
        for model_id in ids:
            try:
                model = resolve(model_id, network = False)
            except Exception:  # noqa: BLE001 - one unreadable repo never hides the rest
                model = None
            if model is None or (model.unsupported and not model.family):
                continue
            if model.unsupported == PACKAGE_INCOMPLETE and (
                repo_id.lower() in vouched or model.spec_packaged
            ):
                # Vouched for without a header read: a partial package is no cached model.
                continue
            rows = (model.with_variant(v) for v in model.cache_variants)
            try:
                row = next(
                    (
                        row
                        for row in rows
                        if (
                            task is None or (row.transcribes if task == "asr" else row.task == task)
                        )
                        and audio_cpp_files.cached_files(row)
                    ),
                    None,
                )
            except Exception:  # noqa: BLE001
                row = None
            if row is not None:
                out.append(row)
    return out


_SCAN_PATTERNS = ("*.gguf", "*/*.gguf", "*/*/*.gguf")
_MAX_SCANNED_MODELS = 24


def _holds_audio_cpp(repo_id: str, snapshots: Sequence[Path], vouched: bool) -> bool:
    key = ("holds_audio_cpp", tuple(map(str, snapshots)), vouched)
    return memoized(key, lambda: _reads_as_audio_cpp(repo_id, snapshots, vouched))


def _reads_as_audio_cpp(repo_id: str, snapshots: Sequence[Path], vouched: bool) -> bool:
    here = [(s, sorted(p for g in _SCAN_PATTERNS for p in s.glob(g))) for s in snapshots]
    snapshot, ggufs = next((found for found in here if found[1]), (None, ()))
    if vouched or not ggufs:
        return bool(ggufs)
    groups = model_groups(RepoFile(p.relative_to(snapshot).as_posix()) for p in ggufs)
    headers = (read_local_header(snapshot / g[0].path) for g in groups[:_MAX_SCANNED_MODELS])
    if any(header is not None and header.is_audio_cpp for header in headers):
        return True
    names = {p.relative_to(s).as_posix() for s, paths in here for p in paths}
    if not _could_be_copied(names):
        return False
    planned = {f.path for f in _planned_files(repo_id)}
    return bool(
        copied_package_files(
            names | planned, lambda p: p in planned or any((s / p).is_file() for s in snapshots)
        )
    )
