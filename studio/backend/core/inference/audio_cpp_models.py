# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""audiocpp GGUF models; only resolve() parses ids. The server can't detect the family, so Studio reads it."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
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
from loggers import get_logger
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
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
        return bindings
    if task == "music":
        return {
            "music": WorkflowBinding("gen", "tasks", None, ("text", "lyrics", "duration_seconds"))
        }
    if task == "asr":
        return {"transcribe": WorkflowBinding("asr", "transcriptions", None, ("audio",))}
    if task == "sep":
        return {"separate": WorkflowBinding(server_task or "sep", "tasks", None, ("audio",))}
    if task == "vad":
        return {"detect": WorkflowBinding("vad", "tasks", None, ("audio",))}
    return {}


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
    ),
    AudioCppFamily("voxcpm2", "tts", clone = CloneSpec("optional", description = True)),
    AudioCppFamily("fish_audio", "tts", clone = CloneSpec("required")),
    AudioCppFamily("breeze_tts", "tts", clone = CloneSpec("required", description = True)),
    # Its clone instruction takes only fixed attribute words; free text fails the run.
    AudioCppFamily("omnivoice", "tts", clone = CloneSpec("required")),
    AudioCppFamily("voxcpm1", "tts", clone = CloneSpec("required")),
    AudioCppFamily("dots_tts", "tts", clone = CloneSpec("optional")),
    AudioCppFamily("higgs_audio_tts", "tts", clone = CloneSpec("optional")),
    # MOSS ignores a transcript; Irodori refuses one ("unknown Irodori-TTS request option").
    AudioCppFamily("moss_tts_local", "tts", clone = CloneSpec("unused")),
    AudioCppFamily("moss_tts_nano", "tts", clone = CloneSpec("unused")),
    # No description: the 500M v3 checkpoint refuses one (no caption conditioning weights).
    AudioCppFamily("irodori_tts", "tts", clone = CloneSpec("unused")),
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
    # Plain tts requires a voice, and the runtime does not pick up the package's reference codes by name.
    AudioCppFamily("vieneu_v3_turbo", "tts", speaks = False, clone = CloneSpec("unused")),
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
        "firered_vad",
        "smart_turn",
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
    )
)

_MULTI_FILE_PACKAGE = "This model ships as a multi-file package Unsloth Studio cannot load yet."
PACKAGE_INCOMPLETE = "This repository does not publish every file this model package needs."
LOCAL_PACKAGE_INCOMPLETE = "This model needs the other files of its package in the same folder."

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
    ),
    *_CLONE_FAMILIES,
    *_CONVERT_FAMILIES,
    *(
        AudioCppFamily(name, "tts")
        for name in (
            "moss_tts_v15",
            "moss_ttsd",
            "chatterbox_turbo",
            "neutts",
            "magpie_tts",
            # Its spec lists clone, but from a short reference clip it may not keep the voice.
            "dramabox",
            "glm_tts",
            "outetts",
            "sanotts",
            "soprano_tts",
            "zipvoice",
            "audio8_tts",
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
        ),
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
            unsupported = _MULTI_FILE_PACKAGE,
        )
        for name in ("minimax_h3", "auk", "liveavatar", "vibeasr")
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
            (("muscriptor", "sheetsage2"), "Music transcription"),
        )
        for name in names
    ),
    AudioCppFamily("pulsevad", "vad"),
    AudioCppFamily("firered_vad", "vad"),
    AudioCppFamily("smart_turn", "turn"),
    *(
        AudioCppFamily(
            name,
            "",
            unsupported = f"Voice activity detection with {what} needs the audio runtime's asset "
            "bundle, which this install does not include.",
        )
        for name, what in (("silero_vad", "Silero VAD"), ("marblenet_vad", "MarbleNet VAD"))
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
    for token in ("tts", "vdes", "gen", "asr", "clon", "sep", "vad", "s2s"):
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
                clone = CloneSpec("required" if "reference_text" in names else text)
            if token == "clon":
                return AudioCppFamily(family, "tts", server_task = "clon", speaks = False, clone = clone)
            return AudioCppFamily(family, "tts", server_task = token, clone = clone)
        if token == "gen":
            music = _spec_music(tasks, request)
            return AudioCppFamily(family, "music", server_task = "gen", music = music)
        if token == "sep":
            return AudioCppFamily(family, "sep", separation = SeparationSpec())
        if token == "vad":
            return AudioCppFamily(family, "vad", server_task = "vad")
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
    if family == "qwen3_tts":
        text = " ".join(names).lower()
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
    if family == "fireredtts3" and re.search(r"(^|[-_ /])base([-_ ./]|$)", " ".join(names).lower()):
        return replace(policy, server_task = "clon")
    if family == "dots_tts" and re.search(r"(^|[-_ /])edit([-_ ./]|$)", " ".join(names).lower()):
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


@dataclass(frozen = True)
class AudioCppHeader:
    architecture: Optional[str]
    family: Optional[str]
    spec: Optional[dict] = field(default = None, hash = False, compare = False)
    # False when the read stopped before the header's end: absent keys may lie beyond it.
    complete: bool = True
    source: Optional[str] = field(default = None, compare = False)

    @property
    def is_audio_cpp(self) -> bool:
        architecture = (self.architecture or "").strip().lower()
        if architecture == AUDIO_CPP_ARCHITECTURE:
            return True
        # Kokoro's multilingual Q8_0 writes its audiocpp.model_spec family as the architecture.
        return bool(architecture) and architecture == (self.family or "").strip().lower()


def parse_header(stream: BinaryIO) -> Optional[AudioCppHeader]:
    """A prefix that ends early returns what was read, with complete=False."""
    from utils.models.gguf_metadata import iter_gguf_kv, read_gguf_counts, read_gguf_string

    try:
        _, kv_count = read_gguf_counts(stream)
    except ValueError:
        return None
    found: dict[str, str] = {}
    try:
        for key, vtype in iter_gguf_kv(stream, kv_count):
            if key in _WANTED_KEYS and vtype == 8:
                found[key] = read_gguf_string(stream, 1 << 26).decode("utf-8", "replace")
                if len(found) == len(_WANTED_KEYS):
                    break
    except ValueError:
        return _header(found, complete = False)
    return _header(found, complete = True)


def _header(found: dict[str, str], *, complete: bool) -> AudioCppHeader:
    spec = None
    raw = found.get("audiocpp.model_spec.json")
    if raw:
        try:
            parsed = json.loads(raw)
            spec = parsed if isinstance(parsed, dict) else None
        except ValueError:
            spec = None
    family = found.get("audiocpp.model_spec.family") or (spec or {}).get("family")
    return AudioCppHeader(
        architecture = found.get("general.architecture"),
        family = str(family).strip() if family else None,
        spec = spec,
        complete = complete,
    )


_header_cache: dict[tuple, Optional[AudioCppHeader]] = {}
_header_lock = threading.Lock()
_HEADER_CACHE_MAX = 512


def _cached_header(key: tuple, compute) -> Optional[AudioCppHeader]:
    with _header_lock:
        if key in _header_cache:
            return _header_cache[key]
    value = compute()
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
        try:
            with open(path, "rb") as f:
                return parse_header(f)
        except OSError:
            return None

    return _cached_header(key, compute)


def read_remote_header(
    repo_id: str,
    filename: str,
    hf_token: Optional[str] = None,
    *,
    size: Optional[int] = None,
) -> Optional[AudioCppHeader]:
    """A first prefix with no family is read further, past embedded sidecars."""

    def compute():
        from core.inference.diffusion_compat import _read_gguf_header

        header = None
        for max_bytes in (1 << 16, 1 << 22):
            if size is not None and 0 < size <= max_bytes // 2 and header is not None:
                break
            data = _read_gguf_header(
                repo_id, filename, hf_token, max_bytes = max_bytes, timeout_seconds = 10
            )
            if not data:
                return header
            header = parse_header(io.BytesIO(data))
            if header is None or not header.is_audio_cpp or header.family or header.complete:
                return header
        return header

    # Keyed per credential: a gated file an anonymous probe could not read is not missing.
    token_id = hashlib.sha256(hf_token.encode()).hexdigest()[:16] if hf_token else ""
    return _cached_header(("remote", repo_id.lower(), filename, size, token_id), compute)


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
        try:
            wanted = repo_dir.name.lower()
            match = next((p for p in root.iterdir() if p.name.lower() == wanted), None)
        except OSError:
            match = None
        if match is None:
            return []
        return snapshot_dirs(match.name[len("models--") :].replace("--", "/"), root)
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


def _hub_listing(repo_id: str, folder: str, hf_token: Optional[str]) -> list[RepoFile]:
    from huggingface_hub import HfApi

    api = HfApi(token = hf_token or None)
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


_listing_cache: dict[tuple, tuple[float, list[RepoFile], bool]] = {}
_listing_lock = threading.Lock()
_LISTING_TTL_SECONDS = 300.0


def list_files(
    repo_id: str,
    folder: str = "",
    hf_token: Optional[str] = None,
    *,
    network: bool = True,
) -> tuple[list[RepoFile], bool]:
    from hub.utils.hf_tokens import normalize_token

    token = normalize_token(hf_token) if hf_token is not False else None
    use_hub = network and not hf_env_offline()
    key = (repo_id.lower(), folder.lower(), hashlib.sha1(str(token).encode()).hexdigest()[:8])
    if use_hub:
        with _listing_lock:
            hit = _listing_cache.get(key)
        if hit is not None and time.monotonic() - hit[0] < _LISTING_TTL_SECONDS:
            return list(hit[1]), hit[2]
        try:
            files = _hub_listing(repo_id, folder, token)
            with _listing_lock:
                _listing_cache[key] = (time.monotonic(), files, True)
            return list(files), True
        except Exception as exc:  # noqa: BLE001 - offline, refused or gone: the cache may still hold it
            logger.debug("audio.cpp: Hub listing of %s/%s failed: %s", repo_id, folder, exc)
    return _cached_listing(repo_id, folder), False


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
    # A spec package's strip_prefix: the repo directory the runtime sees as the model root.
    root: str = ""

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
    return variants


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


def _package_variants(
    policy: AudioCppFamily, files: Sequence[RepoFile], folder: str
) -> list[AudioCppVariant]:
    prefix = f"{folder}/" if folder else ""
    by_path = {f.path: f for f in files}
    variants = []
    for package in policy.package:
        found = [by_path.get(prefix + rel) for rel in package.files]
        if any(f is None for f in found):
            continue
        variants.append(
            AudioCppVariant(
                package.key, tuple(found), "", session_options = dict(package.session_options)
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
    keys = spec_packages.variant_keys(packages)
    return [
        AudioCppVariant(
            keys[p.id],
            tuple(by_path[path] for path in p.files),
            p.primary,
            label = p.display_name,
            root = p.strip_prefix,
        )
        for p in spec_packages.available(packages, by_path)
        if p.primary and _unloadable_reason(p.primary) is None
    ]


def _variant_rank(variant: AudioCppVariant) -> tuple:
    sub = variant.key.rpartition("/")[0].lower()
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
) -> Optional[AudioCppVariant]:
    """Row folders are not scopes."""
    text = (wanted or "").strip().replace("\\", "/")
    if not text:
        return None
    low = text.lower()
    for variant in variants:
        if variant.key.lower() == low:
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
        and ("/" not in low or v.key.lower().endswith(low))
    ]
    if matches:
        return sorted(matches, key = _variant_rank)[0]
    # Legacy requests may name only a subfolder, such as PocketTTS-GGUF/english.
    scoped = [v for v in variants if v.key.lower().startswith(low + "/")]
    if scoped:
        return sorted(scoped, key = _variant_rank)[0]
    return _match_by_words(variants, low, folder)


def _match_by_words(
    variants: Sequence[AudioCppVariant],
    low: str,
    folder: str = "",
) -> Optional[AudioCppVariant]:
    parts = [part for part in low.split("/") if part]
    if not parts:
        return None
    quant = parts[-1] if _is_quant(parts[-1]) else None
    scopes = parts[:-1] if quant else parts
    if not scopes:
        return None

    prefix = f"{folder}/".lower() if folder else ""

    def named(path: str, scope: str) -> bool:
        # Scope words must be adjacent below the row's folder, whose own name must not count.
        path = path.lower()
        path = path[len(prefix) :] if prefix and path.startswith(prefix) else path
        words = "-".join(re.split(r"[-_./]", path))
        return f"-{'-'.join(re.split(r'[-_.]', scope))}-" in f"-{words}-"

    matches = [
        v
        for v in variants
        if all(named(v.main_file, scope) for scope in scopes)
        and (quant is None or quant_label(v.main_file).lower() == quant)
    ]
    return sorted(matches, key = _variant_rank)[0] if matches else None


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
    if not family or not re.fullmatch(r"[a-z0-9_]+", family):
        return None
    try:
        from core.inference.audio_cpp_server import find_audio_cpp_server_binary
        binary = find_audio_cpp_server_binary()
    except Exception:  # noqa: BLE001 - no runtime, no runtime spec
        return None
    if not binary:
        return None
    for parent in list(Path(binary).resolve().parents)[:3]:
        path = parent / "model_specs" / f"{family}.json"
        try:
            with open(path, "r", encoding = "utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            continue
    return None


_runtime_specs_cache: dict[tuple[str, float], dict[str, dict]] = {}


def runtime_specs() -> dict[str, dict]:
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
    for bound in ("min", "max"):
        if not isinstance(option[bound], (int, float)) or isinstance(option[bound], bool):
            option[bound] = None
    if kind in ("int", "float") and (
        isinstance(option["default"], bool) or not isinstance(option["default"], (int, float))
    ):
        option["default"] = None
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


def option_schema(
    policy: AudioCppFamily, spec: Optional[dict], embedded: Optional[dict]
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
    if policy.task == "tts" and policy.default_server_task != "vdes":
        ui = (source or {}).get("ui") or (spec or {}).get("ui") or (embedded or {}).get("ui") or {}
        voices = (ui.get("builtin_voices") if isinstance(ui, dict) else None) or list(policy.voices)
        # One voice is no choice: the request's own default speaks it.
        if isinstance(voices, list) and len(voices) > 1 and all(isinstance(v, str) for v in voices):
            default = policy.request_defaults.get("voice") or ui.get("default_voice")
            out.insert(0, _voice_option(voices, default))
            # The built-in voice row is the one voice control; the server reads it for these too.
            out = [o for o in out if o["name"] not in ("voice_id", "speaker")]
    return tuple(out)


def _voice_option(voices: Sequence[str], default: Optional[str]) -> dict[str, Any]:
    return {
        "name": "voice",
        "type": "enum",
        "description": "Built-in speaker.",
        "required": False,
        "default": str(default) if default in voices else None,
        "min": None,
        "max": None,
        "values": list(voices),
    }


_VOICE_FILE_RE = re.compile(r"(?:^|/)embeddings/([A-Za-z0-9][A-Za-z0-9_-]*)\.safetensors$")


def _voices_beside(model: "AudioCppModel", variant: AudioCppVariant) -> dict[str, Any]:
    """PocketTTS lists no voices in its spec."""
    voices = sorted(m[1] for f in variant.files if (m := _VOICE_FILE_RE.search(f.path)))
    rest = tuple(o for o in model.spec_options if o["name"] != "voice")
    if len(voices) < 2:
        return {"spec_options": rest}
    return {"spec_options": (_voice_option(voices, model.request_defaults.get("voice")), *rest)}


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
        except (TypeError, ValueError):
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
    # False when one option list serves several tasks: the runtime refuses another task's option.
    fills_option_defaults: bool = True
    spec_packaged: bool = field(default = False, hash = False, compare = False)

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
        model_options = dict(self.model_options)
        if variant.session_options:
            model_options["session_options"] = {
                **dict(model_options.get("session_options") or {}),
                **variant.session_options,
            }
        changes = _ace_step_variant(self, variant) if self.family == "ace_step" else {}
        if self.family == "pocket_tts":
            changes = _voices_beside(self, variant)
        if self.family in VARIANT_TASKS:
            changes = VARIANT_TASKS[self.family](variant)
        model = replace(self, variant = variant, model_options = model_options, **changes)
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


def _names_for(ref: AudioCppRef, files: Sequence[RepoFile]) -> tuple[str, ...]:
    return (
        ref.id,
        ref.folder,
        *(Path(f.path).name for f in files if f.path.lower().endswith(".gguf")),
    )


_TAG_FAMILY_RE = re.compile(r"^[a-z0-9_]+$")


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
            header = read_remote_header(ref.repo_id, f.path, hf_token, size = f.size or None)
        if header is None:
            continue
        header = replace(header, source = f.path)
        if not header.is_audio_cpp:
            return header
        if header.family:
            return header
        first = first or header
    return first


_resolve_cache: dict[tuple, tuple[float, Optional["AudioCppModel"]]] = {}
_resolve_lock = threading.Lock()
_RESOLVE_TTL_SECONDS = 300.0
_known_audio_cpp_ids: set[str] = set()


def looks_like_audio_cpp(identifier: Optional[str]) -> bool:
    """Must do no I/O."""
    if is_umbrella_id(identifier):
        return True
    base, _variant = split_variant_ref(str(identifier or ""))
    return base.lower() in _known_audio_cpp_ids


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
    # Per credential: a gated repo one caller cannot list must not read as missing for another.
    token_id = hashlib.sha256(hf_token.encode()).hexdigest()[:16] if hf_token else ""
    key = (
        ref.id.lower(),
        (wanted or "").lower(),
        bool(network),
        token_id,
        tuple(tags),
        gguf_hint or "",
    )
    with _resolve_lock:
        hit = _resolve_cache.get(key)
        generation = _forget_generation
    if hit is not None:
        unsure = not network or (hit[1] is None and is_umbrella_id(ref.id))
        if time.monotonic() - hit[0] < (20.0 if unsure else _RESOLVE_TTL_SECONDS):
            return hit[1]
    if gguf_hint and ref.repo_id and not is_umbrella_id(ref.id):
        header = _probe_header(ref, [RepoFile(gguf_hint)], hf_token, network)
        if header is not None and not header.is_audio_cpp and not spec_vouched_family(ref.repo_id):
            with _resolve_lock:
                _resolve_cache[key] = (time.monotonic(), None)
            return None
    model = _resolve_uncached(ref, wanted, hf_token, network, tuple(tags))
    with _resolve_lock:
        if len(_resolve_cache) > 256:
            _resolve_cache.clear()
        if generation == _forget_generation:
            _resolve_cache[key] = (time.monotonic(), model)
        if model is not None:
            _known_audio_cpp_ids.add(model.id.lower())
    return model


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
) -> Optional[AudioCppModel]:
    from_hub = False
    if ref.local_path:
        files = [RepoFile(Path(ref.local_path).name, _size(ref.local_path))]
    else:
        files, from_hub = list_files(ref.repo_id, ref.folder, hf_token, network = network)
    # A spec package may name a file that _SKIP_FILE_RE drops (a preset voice clip).
    listed = list(files)
    files = [f for f in files if not _SKIP_FILE_RE.search(f.path)]
    ggufs = [f for f in files if f.path.lower().endswith(".gguf")]
    if not ggufs:
        return None
    header = _probe_header(ref, ggufs, hf_token, network)
    names = _names_for(ref, files)
    umbrella = ref.repo_id is not None and ref.repo_id.lower() == AUDIO_CPP_REPO.lower()
    vouched = None if ref.local_path else spec_vouched_family(ref.repo_id)
    if header is not None and not header.is_audio_cpp and not vouched:
        return None
    family = (header.family if header is not None and header.is_audio_cpp else None) or vouched
    if header is None and not vouched:
        # Unread (offline, not cached): only a repo that says it is audio.cpp counts.
        owner = str(ref.repo_id or "").split("/")[0].lower()
        text = " ".join(names).lower()
        tagged = any(t.lower() in ("audio.cpp", "audiocpp") for t in tags)
        if not (
            umbrella or owner == "audio-cpp" or tagged or "audiocpp" in text or "audio.cpp" in text
        ):
            return None
    if not family:
        family = next(
            (t for t in tags if _TAG_FAMILY_RE.match(t) and t in FAMILIES), None
        ) or family_from_names(names)
    if not family:
        reason = "Unsloth Studio could not tell which model family this audio GGUF is."
        variant = AudioCppVariant(quant_label(ggufs[0].path), (ggufs[0],), ggufs[0].path)
        return AudioCppModel(
            id = ref.id,
            repo_id = ref.repo_id,
            folder = ref.folder,
            display_name = ref.display_name,
            family = "",
            task = "",
            server_task = "",
            variant = variant,
            variants = (variant,),
            default_variant = variant.key,
            unsupported = reason,
            local_path = ref.local_path,
            from_hub = from_hub,
        )
    spec = runtime_spec(family)
    embedded = header.spec if header is not None else None
    from core.inference.audio_cpp_server import SPEC_FIRST_RUNTIME, runtime_release_key

    # Follow the spec the runtime checks: v0.9.2 reads model_specs/ first, older only the GGUF's.
    release = runtime_release_key()
    runtime_first = release is not None and release >= SPEC_FIRST_RUNTIME
    contract = None if release is not None and not runtime_first else spec
    policy = family_policy(family, contract or embedded, names, ref.display_name)
    unloadable: list[AudioCppVariant] = []
    # Umbrella folders of table families keep loading one GGUF: the table owns their layout.
    packaged = None
    if not policy.package and not ref.local_path and (not umbrella or family not in FAMILIES):
        packaged = spec_package_variants(spec or embedded, ref.repo_id, ref.folder, listed)
    if policy.package:
        # Keep package order: its first mix is the runtime's default.
        variants = _package_variants(policy, files, ref.folder)
    elif packaged is not None:
        variants = packaged
    else:
        variants = _single_file_variants(files, ref.folder, unloadable = True)
        if ref.local_path:
            variants = [
                AudioCppVariant(v.key, v.files, ref.local_path, label = v.label) for v in variants
            ]
        variants.sort(key = _variant_rank)
        # The spec's recommended package leads, so two files at one quant pick the right one.
        recommended = {f.lower() for f in recommended_gguf_files(spec or embedded)}
        if len(recommended) == 1:
            variants.sort(key = lambda v: Path(v.main_file).name.lower() not in recommended)
        unloadable = [v for v in variants if _unloadable_reason(v.primary)]
        variants = [v for v in variants if not _unloadable_reason(v.primary)]
    unsupported = policy.unsupported
    if (
        ref.local_path
        and not policy.package
        and not _local_package_complete(spec or embedded, ref.local_path)
    ):
        unsupported = unsupported or LOCAL_PACKAGE_INCOMPLETE
    if not variants and unloadable:
        unsupported = unsupported or _unloadable_reason(unloadable[0].primary)
        default = unloadable[0]
    else:
        if not variants:
            unsupported = unsupported or PACKAGE_INCOMPLETE
            variants = [AudioCppVariant(quant_label(ggufs[0].path), (ggufs[0],), ggufs[0].path)]
        default = variants[0]
    if unsupported and vouched and not (header is not None and header.is_audio_cpp):
        # Only the spec claims it (d1-Omni is a llama.cpp chat GGUF): leave it to llama.cpp.
        return None
    chosen = match_variant(variants, wanted, ref.folder) if wanted else default
    if (
        chosen is not None
        and wanted
        and (not from_hub or "/" not in chosen.key)
        and chosen.key.lower() != wanted.lower()
    ):
        # A cache-only listing keys rows more loosely: keep the full listing's key.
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
        if scope:
            chosen = AudioCppVariant(
                f"{scope}/{quant}",
                chosen.files,
                chosen.primary,
                dict(chosen.session_options),
                f"{quant} · {scope.rsplit('/', 1)[-1]}",
                chosen.root,
            )
    if chosen is None:
        unsupported = unsupported or (
            f"Variant '{wanted}' not found. Available variants: "
            + ", ".join(v.key for v in variants)
        )
        chosen = default
    if header is not None and header.source and chosen.primary and chosen.primary != header.source:
        # Quants of one model can embed different specs, so options must come from the file served.
        own = _probe_header(ref, [RepoFile(chosen.primary)], hf_token, network)
        if own is not None and own.is_audio_cpp and own.family == family and own.spec:
            embedded = own.spec
    model = AudioCppModel(
        id = ref.id,
        repo_id = ref.repo_id,
        folder = ref.folder,
        display_name = ref.display_name,
        family = family,
        task = policy.task,
        server_task = policy.default_server_task,
        variant = default,
        variants = tuple(variants),
        default_variant = default.key,
        needs_espeak = policy.needs_espeak,
        request_defaults = dict(policy.request_defaults),
        model_options = dict(policy.model_options),
        spec_options = option_schema(policy, contract, embedded),
        unsupported = unsupported,
        local_path = ref.local_path,
        tags = tuple(tags),
        speaks = policy.speaks,
        clone = policy.clone,
        companions = policy.companions,
        required_inputs = _required_inputs(contract, embedded, policy),
        edit = policy.edit,
        convert = policy.convert,
        separation = policy.separation,
        music = music_with_spec_bounds(policy.music, _raw_request_options(contract, embedded)),
        request_keys = _request_keys(contract, embedded, runtime_first = runtime_first),
        from_hub = from_hub,
        unloadable = tuple(unloadable),
        fills_option_defaults = family in FAMILIES or not _spans_tasks(contract or embedded),
        spec_packaged = packaged is not None and not policy.package,
    )
    return model.with_variant(chosen)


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
            variant.key: variant.files
            for variant in policy.package
            if all(path in present for path in variant.files)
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
    if task == "asr" and model.task != "asr":
        raise AudioCppModelError(f"{model.display_name} is not a speech-to-text model.")
    if task == "vad" and model.task != "vad":
        raise AudioCppModelError(f"{model.display_name} is not a voice activity detection model.")
    if task == "turn" and model.task != "turn":
        raise AudioCppModelError(f"{model.display_name} is not a turn detection model.")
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
            first_gguf = None
            for snapshot in snapshots:
                # Only root and one folder down: a full cache walk per status poll is too costly.
                first_gguf = next(
                    iter(sorted([*snapshot.glob("*.gguf"), *snapshot.glob("*/*.gguf")])), None
                )
                if first_gguf is not None:
                    break
            if first_gguf is None:
                continue
            if repo_id.lower() not in vouched:
                header = read_local_header(first_gguf)
                if header is None or not header.is_audio_cpp:
                    continue
            ids = [repo_id]
        for model_id in ids:
            try:
                model = resolve(model_id, network = False)
            except Exception:  # noqa: BLE001 - one unreadable repo never hides the rest
                model = None
            if model is None or (model.unsupported and not model.family):
                continue
            if model.unsupported == PACKAGE_INCOMPLETE and repo_id.lower() in vouched:
                # Vouched for without a header read: a partial package is no cached model.
                continue
            if task is not None and model.task != task:
                continue
            cached = next(
                (
                    v
                    for v in model.cache_variants
                    if audio_cpp_files.cached_files(model.with_variant(v))
                ),
                None,
            )
            if cached is None:
                continue
            row = model.with_variant(cached)
            if cached in model.unloadable:
                reason = model.unsupported or _unloadable_reason(cached.primary)
                row = replace(row, unsupported = reason)
            out.append(row)
    return out
