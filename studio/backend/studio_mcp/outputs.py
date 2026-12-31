# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Typed tool outputs. Several Unsloth Studio routes still return host paths to API-key callers, so a tool never passes route JSON through: it copies named fields into a ToolOutput, which refuses anything undeclared. Free text that came from a route (a status message, an error) is declared ``RouteText`` and scrubbed of paths as a backstop; model-written text and Unsloth Studio URLs are plain ``str`` and left alone."""

from __future__ import annotations

from typing import Annotated, Any, Optional, TypeVar, Union, get_args, get_origin

from pydantic import AfterValidator, ConfigDict, StrictBool, StrictFloat, StrictInt

from hub.utils.host_paths import redact_paths_in_text
from utils.lazy_model import BaseModel

RouteText = Annotated[str, AfterValidator(redact_paths_in_text)]


class ToolOutput(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    @classmethod
    def from_route(cls: type[_Out], payload: Any, **overrides: Any) -> _Out:
        """Copy each declared field from route JSON, coerced by its type: text must be non-empty, numbers must not be bools, a bool must be ``true``, a list of text keeps its strings. A field the route left out or sent malformed keeps its default; nested models, dicts and anything needing more care come in through ``overrides``."""
        row = payload if isinstance(payload, dict) else {}
        fields = {}
        for name, info in cls.model_fields.items():
            value = None if name in overrides else _route_value(info.annotation, row.get(name))
            if value is not None:
                fields[name] = value
        return cls(**fields, **overrides)


_Out = TypeVar("_Out", bound = ToolOutput)


def _unwrap(annotation: Any) -> Any:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) is Union:
        kinds = [kind for kind in get_args(annotation) if kind is not type(None)]
        return _unwrap(kinds[0]) if len(kinds) == 1 else None
    return annotation


def _route_value(annotation: Any, value: Any) -> Any:
    from studio_mcp.tools import integer, number, opt_text

    kind = _unwrap(annotation)
    if get_origin(kind) is list:
        if _unwrap(get_args(kind)[0]) is not str or not isinstance(value, list):
            return None
        return [item for item in value if isinstance(item, str)]
    if kind is bool:
        return value is True
    rule = {str: opt_text, int: integer, float: number}.get(kind)
    return rule(value) if rule else None


class AudioOption(ToolOutput):
    name: RouteText
    type: Optional[RouteText] = None
    description: Optional[RouteText] = None
    default: Optional[Union[StrictBool, StrictInt, StrictFloat, RouteText]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    values: list[RouteText] = []


def audio_options(rows: Any) -> Optional[list[AudioOption]]:
    """The options an audio model reports, or None when it reports none."""
    options = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"]:
            default = row.get("default")
            scalar = isinstance(default, (bool, int, float, str))
            options.append(AudioOption.from_route(row, default = default if scalar else None))
    return options or None


class Placement(ToolOutput):
    """Where a model ended up, as Unsloth Studio reports it after the load."""

    device: Optional[RouteText] = None
    memory_mode: Optional[RouteText] = None
    offload_policy: Optional[RouteText] = None
    transformer_quant: Optional[RouteText] = None
    text_encoder_quant: Optional[RouteText] = None


class MusicModeBounds(ToolOutput):
    id: RouteText
    min_s: Optional[float] = None
    max_s: Optional[float] = None
    default_s: Optional[float] = None


class ChatModel(ToolOutput):
    id: RouteText
    display_name: Optional[RouteText] = None
    is_gguf: Optional[bool] = None
    audio_options: Optional[list[AudioOption]] = None
    # The active music model's duration_s bounds per mode; a longer duration is clamped.
    audio_music: Optional[list[MusicModeBounds]] = None

    @staticmethod
    def music_modes(raw: Any) -> Optional[list[MusicModeBounds]]:
        """The bounds of each mode in a status ``audio_music``, or None when it lists none."""
        from studio_mcp.tools import number

        modes = raw.get("modes") if isinstance(raw, dict) else None
        bounds = []
        for mode in modes if isinstance(modes, list) else []:
            duration = mode.get("duration") if isinstance(mode, dict) else None
            if not isinstance(duration, dict) or not isinstance(mode.get("id"), str):
                continue
            bounds.append(
                MusicModeBounds(
                    id = mode["id"],
                    min_s = number(duration.get("min")),
                    max_s = number(duration.get("max")),
                    default_s = number(duration.get("default")),
                )
            )
        return bounds or None


class ChatSlot(ToolOutput):
    loaded: list[ChatModel] = []
    loading: list[RouteText] = []
    # off, fit or always; None from older servers.
    multi_model_mode: Optional[RouteText] = None


class ImageLora(ToolOutput):
    id: str
    weight: Optional[float] = None
    trigger: Optional[RouteText] = None


class ImageSlot(ToolOutput):
    loaded: bool = False
    model: Optional[RouteText] = None
    family: Optional[RouteText] = None
    workflows: list[RouteText] = []
    generation_defaults: Optional[dict[str, Union[StrictInt, StrictFloat]]] = None
    dimension_multiple: Optional[int] = None
    # Caps init_image and reference_images combined.
    max_condition_images: Optional[int] = None
    reference_resolutions: list[StrictInt] = []
    loras: list[ImageLora] = []
    prompt_hint: Optional[RouteText] = None
    generating: bool = False
    placement: Optional[Placement] = None


class VideoSlot(ToolOutput):
    loaded: bool = False
    model: Optional[RouteText] = None
    prompt_hint: Optional[RouteText] = None
    supports_last_frame: bool = False
    references: bool = False
    size_presets: list[RouteText] = []
    generating: bool = False
    placement: Optional[Placement] = None


class SttDownload(ToolOutput):
    model: RouteText
    fraction: Optional[float] = None


class SttSlot(ToolOutput):
    engine: Optional[RouteText] = None
    model: Optional[RouteText] = None
    loading: bool = False
    downloading: list[SttDownload] = []


class EmbedderSlot(ToolOutput):
    # False when this key may not read the embedder setting.
    available: bool = False
    loaded: bool = False
    # A Hub repo id, or "custom" for a local model.
    model: Optional[RouteText] = None


class TrainingSlot(ToolOutput):
    job_id: Optional[RouteText] = None
    phase: RouteText = "idle"
    is_training_running: bool = False
    message: RouteText = ""
    error: Optional[RouteText] = None
    step: Optional[int] = None
    total_steps: Optional[int] = None
    loss: Optional[float] = None
    progress_percent: Optional[float] = None
    eta_seconds: Optional[float] = None
    elapsed_seconds: Optional[float] = None


class TrainingJob(TrainingSlot):
    run_folder: Optional[RouteText] = None
    checkpoints: list[RouteText] = []
    loss_history: Optional[str] = None


class ExportSlot(ToolOutput):
    active: bool = False
    op_kind: Optional[RouteText] = None
    last_op_status: Optional[RouteText] = None
    last_output: Optional[RouteText] = None


class GpuDevice(ToolOutput):
    index: Optional[int] = None
    gpu_utilization_pct: Optional[float] = None
    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    vram_free_gb: Optional[float] = None
    temperature_c: Optional[float] = None

    def free_gib(self) -> Optional[float]:
        """An RTX Spark reports its own free figure: total minus used is more than a load can take there."""
        if self.vram_free_gb is not None:
            return self.vram_free_gb
        if self.vram_total_gb is None or self.vram_used_gb is None:
            return None
        return self.vram_total_gb - self.vram_used_gb


class HardwareSlot(ToolOutput):
    available: bool = False
    backend: Optional[RouteText] = None
    devices: list[GpuDevice] = []


class StudioStatus(ToolOutput):
    chat: ChatSlot = ChatSlot()
    image: ImageSlot = ImageSlot()
    video: VideoSlot = VideoSlot()
    stt: SttSlot = SttSlot()
    embedder: EmbedderSlot = EmbedderSlot()
    training: TrainingSlot = TrainingSlot()
    diffusion_training: TrainingSlot = TrainingSlot()
    export: ExportSlot = ExportSlot()
    hardware: HardwareSlot = HardwareSlot()
    unavailable: dict[str, RouteText] = {}


class VideoLimits(ToolOutput):
    size_presets: list[RouteText] = []
    frame_counts: Optional[RouteText] = None
    fps: Optional[RouteText] = None


class ModelEntry(ToolOutput):
    id: RouteText
    kind: RouteText
    loaded: bool = False
    display_name: Optional[RouteText] = None
    quant: Optional[RouteText] = None
    context_length: Optional[int] = None
    # Catalog rows only: decimal bytes, reduced-memory artifact, whether it fits one GPU's free memory now.
    size_bytes: Optional[int] = None
    low_vram: Optional[bool] = None
    fits_now: Optional[bool] = None
    source: Optional[RouteText] = None
    video_limits: Optional[VideoLimits] = None
    audio_workflows: Optional[list[RouteText]] = None


class ModelList(ToolOutput):
    models: list[ModelEntry] = []
    training_defaults: Optional[dict[str, Union[StrictBool, StrictInt, StrictFloat, RouteText]]] = (
        None
    )


class LoadResult(ToolOutput):
    kind: RouteText
    model: RouteText
    loaded: bool = True
    # "loading" means wait_s ran out and the load goes on.
    status: RouteText = "loaded"
    fraction: Optional[float] = None
    job_id: Optional[RouteText] = None
    poll_after_s: Optional[float] = None
    display_name: Optional[RouteText] = None
    placement: Optional[Placement] = None
    alongside_applied: Optional[bool] = None
    evicted: list[RouteText] = []
    evicted_slots: list[EvictedSlot] = []


class EvictedSlot(ToolOutput):
    kind: RouteText
    model: RouteText


class UnloadResult(ToolOutput):
    kind: RouteText
    model: Optional[RouteText] = None
    unloaded: bool


class SlotModel(ToolOutput):
    # llm also covers TTS and audio models.
    kind: RouteText
    model: RouteText


class UnloadAllResult(ToolOutput):
    kind: RouteText = "all"
    unloaded: list[SlotModel] = []


class PlanVariant(ToolOutput):
    variant: RouteText
    size_bytes: Optional[int] = None
    downloaded: bool = False
    partial: bool = False


class PlanLoadResult(ToolOutput):
    model: RouteText
    kind: RouteText
    variants: list[PlanVariant] = []
    download_bytes: Optional[int] = None
    est_gpu_bytes: Optional[int] = None
    residents: list[SlotModel] = []
    multi_model_mode: Optional[RouteText] = None
    would_evict: list[SlotModel] = []
    # False when would_evict is an upper bound.
    would_evict_exact: bool = True
    would_refuse: bool = False


class Usage(ToolOutput):
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ChatResult(ToolOutput):
    # Model-written, so never rewritten.
    text: str
    model: Optional[RouteText] = None
    finish_reason: Optional[RouteText] = None
    usage: Optional[Usage] = None
    note: Optional[RouteText] = None
    cancel_id: Optional[str] = None


class EmbedMatch(ToolOutput):
    index: int
    score: float
    text: str


class EmbedResult(ToolOutput):
    model: Optional[RouteText] = None
    dimensions: int
    embeddings: Optional[list[list[float]]] = None
    matches: Optional[list[EmbedMatch]] = None


class DecisionAnswer(ToolOutput):
    type: RouteText
    # noul: probability of yes; score: the level, 1 being lowest.
    noul: Optional[float] = None
    choice: Optional[RouteText] = None
    score: Optional[float] = None
    confidence: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None
    legend: Optional[dict[str, RouteText]] = None


class SystemOneResult(ToolOutput):
    model: Optional[RouteText] = None
    answers: dict[str, DecisionAnswer]
    request_id: Optional[RouteText] = None


class ImageItem(ToolOutput):
    id: RouteText
    url: str
    # Works without the API key for about an hour.
    download_url: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None
    batch_seed: Optional[int] = None
    batch_index: Optional[int] = None


class ImageResult(ToolOutput):
    images: list[ImageItem]


class ImageRow(ToolOutput):
    id: RouteText
    url: str
    download_url: Optional[str] = None
    prompt: Optional[RouteText] = None
    model: Optional[RouteText] = None
    workflow: Optional[RouteText] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None
    created_at: Optional[float] = None


class AudioClip(ToolOutput):
    id: RouteText
    role: RouteText = "output"
    workflow: Optional[RouteText] = None
    voice_id: Optional[RouteText] = None
    source_clip_id: Optional[RouteText] = None
    seed: Optional[int] = None
    url: str
    download_url: Optional[str] = None
    duration_s: Optional[float] = None
    sample_rate: Optional[int] = None


class AudioResult(ToolOutput):
    model: Optional[RouteText] = None
    group_id: Optional[RouteText] = None
    clips: list[AudioClip] = []
    ignored_options: list[RouteText] = []
    applied: dict[str, float] = {}
    warnings: list[RouteText] = []
    cancel_id: Optional[str] = None
    # False: saving to Audio history failed, so audio is inline only.
    saved: bool = True

    @classmethod
    def from_route(cls, payload: Any, **overrides: Any) -> "AudioResult":
        applied = payload.get("applied") if isinstance(payload, dict) else None
        overrides.setdefault(
            "applied",
            {
                name: float(value)
                for name, value in (applied.items() if isinstance(applied, dict) else ())
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
        )
        return super().from_route(payload, **overrides)


class AudioRow(ToolOutput):
    id: RouteText
    url: str
    download_url: Optional[str] = None
    prompt: Optional[RouteText] = None
    model: Optional[RouteText] = None
    workflow: Optional[RouteText] = None
    role: Optional[RouteText] = None
    group_id: Optional[RouteText] = None
    voice_id: Optional[RouteText] = None
    source_clip_id: Optional[RouteText] = None
    duration_s: Optional[float] = None
    sample_rate: Optional[int] = None
    created_at: Optional[RouteText] = None


class VoiceRow(ToolOutput):
    id: RouteText
    name: RouteText
    url: str
    transcript: Optional[RouteText] = None
    language: Optional[RouteText] = None
    duration_s: Optional[float] = None
    sample_rate: Optional[int] = None
    created_at: Optional[RouteText] = None


class VoicesResult(ToolOutput):
    action: RouteText
    voices: Optional[list[VoiceRow]] = None
    voice: Optional[VoiceRow] = None
    removed: Optional[bool] = None


class TranscriptSegment(ToolOutput):
    start: Optional[float] = None
    end: Optional[float] = None
    text: str = ""
    speaker: Optional[RouteText] = None


class TranscriptResult(ToolOutput):
    text: str
    transcript_id: Optional[RouteText] = None
    language: Optional[RouteText] = None
    model: Optional[RouteText] = None
    segments: Optional[list[TranscriptSegment]] = None
    # 1 minus word error rate vs expected_text; None if no expected text or too long.
    match_score: Optional[float] = None
    saved_to_history: bool = False


class TranscriptRow(ToolOutput):
    id: RouteText
    title: Optional[RouteText] = None
    text: str = ""
    model: Optional[RouteText] = None
    language: Optional[RouteText] = None
    duration: Optional[float] = None
    segment_count: Optional[int] = None
    created_at: Optional[RouteText] = None


class AnalysisResult(ToolOutput):
    duration_s: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    integrated_lufs: Optional[float] = None
    true_peak_dbtp: Optional[float] = None
    clipped_samples: Optional[int] = None
    clipping_ratio: Optional[float] = None
    speech_start_s: Optional[float] = None
    speech_end_s: Optional[float] = None
    transcript: Optional[str] = None
    match_score: Optional[float] = None
    stt_model: Optional[RouteText] = None


class VideoJobRef(ToolOutput):
    id: RouteText
    status: RouteText
    queue_position: Optional[int] = None
    eta_s: Optional[float] = None
    progress: Optional[int] = None
    progress_percent: Optional[float] = None

    def model_post_init(self, context: Any) -> None:
        if self.progress_percent is None and self.progress is not None:
            self.progress_percent = float(self.progress)

    model: Optional[RouteText] = None
    seconds: Optional[RouteText] = None
    size: Optional[RouteText] = None
    seed: Optional[int] = None


class VideoInfo(ToolOutput):
    url: str
    download_url: Optional[str] = None
    thumbnail_inline: bool = False


class VideoRow(ToolOutput):
    id: RouteText
    url: str
    download_url: Optional[str] = None
    prompt: Optional[RouteText] = None
    model: Optional[RouteText] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    duration_s: Optional[float] = None
    seed: Optional[int] = None
    has_audio: bool = False
    created_at: Optional[RouteText] = None


class MediaPage(ToolOutput):
    kind: RouteText
    images: Optional[list[ImageRow]] = None
    audio: Optional[list[AudioRow]] = None
    videos: Optional[list[VideoRow]] = None
    transcripts: Optional[list[TranscriptRow]] = None
    voices: Optional[list[VoiceRow]] = None
    next_cursor: Optional[str] = None


class JobSummary(ToolOutput):
    id: RouteText
    status: RouteText
    progress_percent: Optional[float] = None


class ExportJobSummary(JobSummary):
    format: RouteText
    phase: RouteText
    output: Optional[RouteText] = None
    error: Optional[RouteText] = None


class RecipeError(ToolOutput):
    message: RouteText
    path: Optional[RouteText] = None


class RecipeResult(ToolOutput):
    mode: RouteText
    valid: Optional[bool] = None
    errors: Optional[list[RecipeError]] = None
    job_id: Optional[RouteText] = None


class RecipeInfo(ToolOutput):
    stage: Optional[RouteText] = None
    rows: Optional[int] = None
    dataset: Optional[RouteText] = None
    total_rows: Optional[int] = None
    data_rows: Optional[list[dict[str, Any]]] = None


class DownloadRef(ToolOutput):
    id: Optional[RouteText] = None
    model: Optional[RouteText] = None
    kind: Optional[RouteText] = None
    variant: Optional[RouteText] = None
    status: RouteText
    attached: bool = False
    error: Optional[RouteText] = None


class ExportInfo(ToolOutput):
    format: RouteText
    output: Optional[RouteText] = None
    phase: RouteText


class JobStatus(ToolOutput):
    kind: RouteText
    id: Optional[RouteText] = None
    seed: Optional[int] = None
    status: Optional[RouteText] = None
    progress_percent: Optional[float] = None
    poll_after_s: Optional[float] = None
    training: Optional[TrainingJob] = None
    load: Optional[LoadResult] = None
    queue_position: Optional[int] = None
    eta_s: Optional[float] = None
    error: Optional[RouteText] = None
    error_code: Optional[RouteText] = None
    video: Optional[VideoInfo] = None
    recipe: Optional[RecipeInfo] = None
    download: Optional[DownloadRef] = None
    export: Optional[ExportInfo] = None
    jobs: Optional[list[Union[ExportJobSummary, JobSummary]]] = None


class LocalDataset(ToolOutput):
    id: RouteText
    label: RouteText
    source: RouteText = "local"
    rows: Optional[int] = None
    # config.local_datasets takes ref for any account; id is owner-only.
    ref: Optional[RouteText] = None


class CachedDataset(ToolOutput):
    repo_id: RouteText
    size_bytes: Optional[int] = None


class DatasetFormat(ToolOutput):
    detected_format: Optional[RouteText] = None
    requires_manual_mapping: Optional[bool] = None
    columns: list[RouteText] = []
    suggested_mapping: Optional[dict[str, RouteText]] = None
    is_image: Optional[bool] = None
    is_audio: Optional[bool] = None
    total_rows: Optional[int] = None
    warning: Optional[RouteText] = None


class DatasetDownload(ToolOutput):
    repo_id: RouteText
    state: RouteText
    error: Optional[RouteText] = None


class DatasetUpload(ToolOutput):
    id: RouteText
    filename: RouteText
    ref: RouteText


class ImageDatasetUpload(ToolOutput):
    name: RouteText
    image_count: Optional[int] = None
    caption_count: Optional[int] = None
    uploaded: Optional[int] = None


class DatasetsResult(ToolOutput):
    local: Optional[list[LocalDataset]] = None
    cached: Optional[list[CachedDataset]] = None
    format: Optional[DatasetFormat] = None
    download: Optional[DatasetDownload] = None
    uploaded: Optional[DatasetUpload] = None
    image_dataset: Optional[ImageDatasetUpload] = None


ConfigScalar = Union[StrictBool, StrictInt, StrictFloat, RouteText]
ConfigValue = Union[ConfigScalar, list[ConfigScalar], dict[str, ConfigScalar]]


class TrainingStarted(ToolOutput):
    job_id: Optional[RouteText] = None
    status: RouteText
    message: Optional[RouteText] = None
    config: Optional[dict[str, ConfigValue]] = None
    start_request_id: Optional[RouteText] = None


TrainingScalar = Union[StrictBool, StrictInt, StrictFloat, RouteText]


class TrainingRun(ToolOutput):
    id: RouteText
    status: RouteText
    model_name: Optional[RouteText] = None
    dataset_name: Optional[RouteText] = None
    display_name: Optional[RouteText] = None
    started_at: Optional[RouteText] = None
    ended_at: Optional[RouteText] = None
    final_step: Optional[int] = None
    final_loss: Optional[float] = None
    can_resume: bool = False
    error_message: Optional[RouteText] = None
    run_folder: Optional[RouteText] = None


class TrainingRunDetail(TrainingRun):
    config: dict[str, TrainingScalar] = {}
    step_history: Optional[list[int]] = None
    loss_history: Optional[list[float]] = None


class CheckpointName(ToolOutput):
    run: RouteText
    # "<run>" is the final weights, "<run>/<checkpoint>" an intermediate one.
    name: RouteText
    loss: Optional[float] = None
    base_model: Optional[RouteText] = None
    peft_type: Optional[RouteText] = None
    lora_rank: Optional[int] = None
    is_quantized: bool = False


class TrainingRuns(ToolOutput):
    runs: list[TrainingRun] = []
    total: Optional[int] = None
    run: Optional[TrainingRunDetail] = None
    checkpoints: Optional[list[CheckpointName]] = None


class ExportJobRef(ToolOutput):
    job_id: RouteText
    status: RouteText = "running"


class CancelResult(ToolOutput):
    kind: RouteText
    id: Optional[RouteText] = None
    cancelled: bool
    message: Optional[RouteText] = None


class SharedApp(ToolOutput):
    app_id: str
    app: str
    tools: list[str] = []
    problem: Optional[RouteText] = None


class AppTool(ToolOutput):
    app_id: str
    app: str
    tool: str
    description: str
    input_schema: dict[str, Any]
    needs_permission: bool


class AppTools(ToolOutput):
    apps: list[SharedApp]
    tools: list[AppTool] = []


class AppToolResult(ToolOutput):
    text: str
