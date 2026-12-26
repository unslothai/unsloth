# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How and where ``load_model`` puts a model: the media memory knobs, the chat and audio device fields, the placement Unsloth Studio reports back, and ``plan_load``'s read-only preview of what a load would download and unload."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any, Optional

from fastmcp.exceptions import ToolError

from core.inference import model_identity
from models.inference import ChatFitPreviewResponse, ChatFitProfile
from studio_mcp.caller import Caller
from studio_mcp.errors import raise_for_route, tool_error
from studio_mcp.forward import forward
from studio_mcp.outputs import Placement, PlanLoadResult, PlanVariant, SlotModel
from studio_mcp.tools import as_dict, integer, opt_text, strings, try_json

CHAT_KINDS = ("llm", "tts", "audio")
MEDIA_KNOBS = {
    "memory_mode": ("image", "video"),
    "speed_mode": ("image", "video"),
    "transformer_quant": ("image",),
    "text_encoder_quant": ("image",),
    "h3_task": ("video",),
}
MULTI_MODEL_MODES = ("off", "fit", "always")
STATUS = "/api/inference/status"
MEDIA_STATUS = {"image": "/api/inference/images/status", "video": "/api/inference/video/status"}
MEDIA_PLAN = {
    "image": "/api/inference/images/download-plan",
    "video": "/api/inference/video/download-plan",
}
MEDIA_PROGRESS = {
    "image": "/api/inference/images/load-progress",
    "video": "/api/inference/video/load-progress",
}
STT_STATUS = "/api/inference/audio/stt/status"
IN_FLIGHT = ("running", "cancelling")
READ_S = 15.0
PARTIAL_MESSAGE = "this variant is still downloading or incomplete; wait for it or redownload it"


def media_knobs(kind: str, **knobs: Optional[str]) -> dict[str, str]:
    chosen = {name: value for name, value in knobs.items() if value is not None}
    for name in chosen:
        if kind not in MEDIA_KNOBS[name]:
            only = " and ".join(MEDIA_KNOBS[name])
            raise ToolError(f"{name} is only for {only} loads, not kind={kind!r}.")
    return chosen


def is_local(model: str) -> bool:
    # A host path, or the ref:<digest> handle of a local model (API-key callers, checkpoint and export loads): whole, never repo:variant.
    return model_identity.is_local(model)


def is_gguf(model: str, variant: Optional[str]) -> bool:
    return bool(variant) or "gguf" in model.lower()


def check_placement(
    kind: str,
    *,
    device: Optional[str],
    alongside: Optional[bool],
    kv_cache_type: Optional[str],
    gpu_layers: Optional[int],
) -> None:
    """Refuse a placement field the load of this kind would ignore, before anything is sent."""
    if kind not in CHAT_KINDS:
        given = {
            "device": device,
            "alongside": alongside,
            "kv_cache_type": kv_cache_type,
            "gpu_layers": gpu_layers,
        }
        for name, value in given.items():
            if value is not None:
                raise ToolError(f"{name} is only for llm, tts and audio loads, not kind={kind!r}.")
        return
    if gpu_layers is not None and (
        (device == "cpu" and gpu_layers > 0) or (device == "gpu" and gpu_layers == 0)
    ):
        raise ToolError(f"gpu_layers={gpu_layers} contradicts device={device!r}.")


CPU_NEEDS_GGUF = (
    "device='cpu' needs a GGUF model for kind='llm': Unsloth Studio places only GGUF "
    "chat models on the CPU. Pick a GGUF repo or a variant."
)


async def listed_gguf(caller: Caller, model: str, variant: Optional[str]) -> Optional[bool]:
    """Whether the load runs on llama-server: Unsloth Studio lists GGUF files for the model (a name with "gguf" in it proves nothing). audio.cpp models never do. None when the listing could not be read."""
    repo, variant = _split(model, variant)
    if model_identity.is_audio_cpp(repo):
        return False
    if repo.startswith("ref:") and variant:
        # A trained GGUF export's handle carries its quantization; any other ref: the listing decides.
        return True
    if repo.lower().endswith(".gguf"):
        return True
    listing = await _variants(caller, repo)
    if listing is None:
        # Unsloth Studio could not list it (offline, say): the name is all there is to go on.
        return None
    listing = as_dict(listing)
    # MLX precision folders come back from the same listing; they never run on llama-server.
    if listing.get("variant_format") == "mlx":
        return False
    return any(isinstance(row, dict) for row in listing.get("variants") or [])


async def require_cpu_gguf(
    caller: Caller,
    kind: str,
    model: str,
    variant: Optional[str],
    device: Optional[str],
    gpu_layers: Optional[int] = None,
) -> Optional[bool]:
    """For device='cpu' or gpu_layers, whether the model is a llama-server GGUF (None otherwise). A placement only llama-server honours is refused for any other model."""
    if kind not in CHAT_KINDS or (device != "cpu" and gpu_layers is None):
        return None
    gguf = await listed_gguf(caller, model, variant)
    if gguf is None and kind != "llm":
        # A TTS still goes to the CPU; only llama-server needs its layers kept off the GPU too.
        gguf = is_gguf(model, variant)
    if not gguf and kind == "llm" and device == "cpu":
        raise ToolError(CPU_NEEDS_GGUF)
    if not gguf and gpu_layers is not None:
        raise ToolError("gpu_layers is only for GGUF models that run on llama-server.")
    repo, variant = _split(model, variant)
    if gguf and variant and not is_local(repo):
        listing = await _variants(caller, repo)
        # Only a listing that was read can say the variant is missing.
        if isinstance(listing, dict) and pick_variant(listing, variant) is None:
            raise ToolError(f"{repo} has no GGUF variant {variant}")
    return gguf


def llm_fields(
    kind: str,
    *,
    gguf: Optional[bool],
    device: Optional[str],
    alongside: Optional[bool],
    kv_cache_type: Optional[str],
    gpu_layers: Optional[int],
) -> dict[str, Any]:
    """The /api/inference/load fields for the placement asked for; ``gguf`` says the load runs on llama-server."""
    fields: dict[str, Any] = {}
    # audio_device is read by native and audio.cpp audio only; a chat GGUF sent it is refused.
    if kind != "llm" and device is not None:
        fields["audio_device"] = device
    if (device == "cpu" or (device in (None, "auto") and gpu_layers == 0)) and gguf:
        # No layers, and no speculative drafter, which would put the GPU back to use.
        fields.update(gpu_memory_mode = "manual", gpu_layers = 0, speculative_type = "off")
    elif gpu_layers is not None:
        fields.update(gpu_memory_mode = "manual", gpu_layers = gpu_layers)
    elif device == "gpu":
        # Sent, so a saved CPU placement does not replace the GPU asked for.
        fields["gpu_memory_mode"] = "auto"
    if alongside is not None:
        fields["alongside"] = alongside
    if kv_cache_type is not None:
        fields["cache_type_kv"] = kv_cache_type
    return fields


def multi_model_mode(status: Any) -> Optional[str]:
    mode = as_dict(status).get("multi_model_mode")
    return mode if mode in MULTI_MODEL_MODES else None


async def auto_alongside(
    caller: Caller,
    device: Optional[str],
    alongside: Optional[bool],
    gpu_layers: Optional[int] = None,
) -> Optional[bool]:
    """Under Always, a CPU load (device='cpu', or no GPU layers) joins the serving chat model rather than being refused for replacing it."""
    cpu = device == "cpu" or (device in (None, "auto") and gpu_layers == 0)
    if not cpu or alongside is not None:
        return alongside
    try:
        # Bounded: a stalled read decides nothing rather than holding the load.
        status = await asyncio.wait_for(try_json(caller, STATUS), READ_S)
    except asyncio.TimeoutError:
        return None
    if multi_model_mode(status) == "always" and strings(as_dict(status).get("serving")):
        return True
    return None


def llm_placement(answer: Any, device: Optional[str]) -> Optional[Placement]:
    """The device a chat or audio load ended on, from the load answer."""
    answer = as_dict(answer)
    offloaded = integer(answer.get("offloaded_layers"))
    # What the load reports beats what was asked for.
    if answer.get("audio_device_fallback") == "cpu":
        placed = "cpu"
    elif offloaded is not None:
        placed = "gpu" if offloaded > 0 else "cpu"
    else:
        # An asked-for GPU is not proof: native audio runs on the CPU when there is no GPU.
        placed = "cpu" if device == "cpu" else None
    return Placement(device = placed) if placed else None


def media_placement(status: Any) -> Optional[Placement]:
    """The placement an image or video status reports, with the device as cpu or gpu."""
    status = as_dict(status)
    if status.get("loaded") is not True:
        return None
    device = opt_text(status.get("device"))
    if device is not None:
        device = "cpu" if device.lower() == "cpu" else "gpu"
    placed = Placement.from_route(status, device = device)
    return placed if any(placed.model_dump().values()) else None


def alongside_applied(before: list[str], after: Optional[list[str]], loaded: str) -> Optional[bool]:
    """Whether the chat model that served before the load still serves; None when none did, or when status could not say."""
    previous = before[0] if before else None
    if previous is None or after is None or previous.lower() == loaded.lower():
        return None
    return previous in after


async def post_plan(caller: Caller, path: str, body: dict, knobs: dict) -> Any:
    """The download plan, priced with the knobs; an Unsloth Studio whose plan refuses them is asked without."""
    response = await forward(caller, "POST", path, json_body = {**body, **knobs})
    if knobs and response.status_code == 422:
        response = await forward(caller, "POST", path, json_body = body)
    return raise_for_route(response)


def pick_variant(listing: Any, variant: Optional[str]) -> Optional[dict]:
    listing = as_dict(listing)
    rows = [row for row in listing.get("variants") or [] if isinstance(row, dict)]
    wanted = (variant or opt_text(listing.get("default_variant")) or "").lower()
    for row in rows:
        if str(row.get("quant", "")).lower() == wanted:
            return row if variant else _on_disk_instead(listing, rows, row)
    return None if variant else (rows[0] if rows else None)


def _on_disk_instead(listing: dict, rows: list[dict], default: dict) -> dict:
    """The row a load of the bare repo name takes: a finished file on disk before a default that is not."""
    from core.inference.video_gguf_default import keep_files_on_disk

    if default.get("downloaded") is True:
        return default
    held = {
        name: row
        for row in rows
        if row.get("downloaded") is True and (name := opt_text(row.get("filename")))
    }
    repo_id = opt_text(listing.get("repo_id")) or ""
    return held.get(keep_files_on_disk(repo_id, None, held), default)


def _split(model: str, variant: Optional[str]) -> tuple[str, Optional[str]]:
    if variant is None and ":" in model and not is_local(model):
        model, _, variant = model.partition(":")
    return model, variant


async def _variants(caller: Caller, model: str) -> Any:
    return await try_json(
        caller, "/api/hub/gguf-variants", params = {"repo_id": model}, hub_header = True
    )


async def refuse_partial_variant(
    caller: Caller, model: str, kind: str, variant: Optional[str]
) -> None:
    """Refuse a GGUF variant with only part of its files on disk that Unsloth Studio is not downloading itself; loading it fails with a misleading memory error."""
    if kind == "stt" or is_local(model) or model_identity.is_audio_cpp(model):
        return
    repo, variant = _split(model, variant)
    # A chat model is a GGUF when the listing has rows, whatever it is called; an image or video
    # load uses a GGUF file only for a named variant or a GGUF repo, as load_media does.
    if kind in MEDIA_PROGRESS and not is_gguf(repo, variant):
        return
    row = pick_variant(await _variants(caller, repo), variant)
    if row is None or row.get("partial") is not True or row.get("downloaded") is True:
        return
    quant = opt_text(row.get("quant"))
    if kind in MEDIA_PROGRESS:
        # An image or video load already downloading it (from the Images or Video page) is not refused.
        progress = await try_json(caller, MEDIA_PROGRESS[kind])
        if as_dict(progress).get("phase") not in (None, "ready", "error"):
            return
    # A download Unsloth Studio manages is waited on before this, never refused.
    state = await try_json(
        caller, "/api/hub/download-status", params = {"repo_id": repo, "gguf_variant": quant}
    )
    if as_dict(state).get("state") in IN_FLIGHT:
        return
    raise ToolError(
        f"{repo} {quant}: {PARTIAL_MESSAGE}." if quant else f"{repo}: {PARTIAL_MESSAGE}."
    )


def _named(status: Any) -> Optional[str]:
    status = as_dict(status)
    if status.get("loaded") is not True:
        return None
    return opt_text(status.get("display_repo_id")) or opt_text(status.get("repo_id"))


def residents(status: Any, image: Any, video: Any, stt: Any) -> list[SlotModel]:
    status = as_dict(status)
    # Serving first (the primary leads), then models held in memory behind it.
    chat = dict.fromkeys([*strings(status.get("serving")), *strings(status.get("loaded"))])
    slots = [SlotModel(kind = "llm", model = name) for name in chat]
    for kind, payload in (("image", image), ("video", video)):
        if _named(payload):
            slots.append(SlotModel(kind = kind, model = _named(payload)))
    for state in as_dict(stt).values():
        if isinstance(state, dict) and opt_text(state.get("loaded_model")):
            slots.append(SlotModel(kind = "stt", model = state["loaded_model"]))
    # Status repeats the active STT model at its top level for older clients: list each once.
    return list({(slot.kind, slot.model): slot for slot in slots}.values())


def _cpu_primary(status: Any) -> bool:
    # A primary that holds no VRAM gives up the GPU claim, so a media load leaves it alone.
    status = as_dict(status)
    manual = status.get("gpu_memory_mode") == "manual" and status.get("gpu_layers") == 0
    return manual or status.get("audio_device_fallback") == "cpu"


def predict(
    *,
    kind: str,
    model: str,
    device: Optional[str],
    alongside: Optional[bool],
    mode: Optional[str],
    status: Any,
    slots: list[SlotModel],
    has_vision: bool = False,
) -> tuple[list[SlotModel], bool, bool]:
    """(would_evict, would_evict_exact, would_refuse) for one load. Exact under Off; under When they fit and Always, or when the mode is unknown, an upper bound."""
    slot_kind = "llm" if kind in CHAT_KINDS else kind
    if kind == "stt":
        # A speech-to-text load releases the other engines' models, unless one is transcribing.
        others = [
            s
            for s in slots
            if s.kind == "stt" and not model_identity.same_model(s.model, model, probe = True)
        ]
        return others, not others, False
    # Local paths keep their case, as the loaders do (an existing relative one too); Hub ids do not.
    same_repo = [
        s
        for s in slots
        if s.kind == slot_kind and model_identity.same_repo(s.model, model, probe = True)
    ]
    # Resident repo reloads (variant, context, device or build) predicted as new: upper bound.
    exact = not same_repo
    chat = [s for s in slots if s.kind == "llm"]
    media = [s for s in slots if s.kind in ("image", "video")]
    if kind in CHAT_KINDS:
        gpu = device != "cpu" or has_vision
        joins = (
            alongside
            if alongside is not None
            else (mode == "always" and device == "cpu" and bool(chat))
        )
        # Off replaces the primary and unloads the idle kept models whatever alongside says. A model
        # only held in memory (not serving) may stay, so with one the prediction is an upper bound.
        if set(strings(as_dict(status).get("loaded"))) - set(
            strings(as_dict(status).get("serving"))
        ):
            exact = False
        off_set = chat + (media if gpu else [])
        upper = [] if joins and not gpu else off_set
        # Always lets a load replace its own repo, as another file or setting of it.
        same, holders = same_repo, upper
        if joins:
            # Joining keeps the chat models: only another owner (image, video) can refuse it.
            holders = [s for s in upper if s.kind != "llm"]
    else:
        # Only another build of the same repo may replace the resident under Always; another model is refused.
        same = same_repo
        held = chat
        if chat and _cpu_primary(status):
            held, exact = chat[1:], False
        elif chat and as_dict(status).get("is_audio") is True:
            # A native TTS primary on the CPU holds no VRAM, but status does not say where it runs.
            exact = False
        off_set = held + media
        upper = chat + media
        # A chat model holding no VRAM gave up its GPU claim, so Always does not protect it.
        holders = off_set
    if mode == "off":
        return off_set, exact, False
    if mode == "fit":
        return upper, False, False
    if mode == "always":
        return [], False, any(s not in same for s in holders)
    # Unknown mode (an Unsloth Studio that does not report it): whatever either rule could unload.
    return upper + [s for s in off_set if s not in upper], False, False


async def _bounded(caller: Caller, path: str) -> Any:
    # A stalled read is an unreadable one: the plan then says it is an upper bound.
    try:
        return await asyncio.wait_for(try_json(caller, path), READ_S)
    except asyncio.TimeoutError:
        return None


async def _post_json(caller: Caller, path: str, body: dict) -> Any:
    try:
        response = await forward(caller, "POST", path, json_body = body, hub_header = True)
        return response.json() if response.status_code == 200 else None
    except Exception:
        return None


async def plan_load(
    caller: Caller,
    *,
    model: str,
    kind: str,
    variant: Optional[str],
    device: Optional[str],
    alongside: Optional[bool],
    knobs: Optional[dict[str, str]] = None,
    hf_token: Optional[str] = None,
    gpu_layers: Optional[int] = None,
    kv_cache_type: Optional[str] = None,
    fit_profiles: Optional[list[ChatFitProfile]] = None,
) -> PlanLoadResult:
    if hf_token:
        # As in load_model: the listing reads it from the header, the plan routes from the body.
        caller = dataclasses.replace(caller, hf_token = hf_token)
    # The same refusals load_model makes, so a plan is never shown for a load that cannot run.
    where = {
        "device": device,
        "alongside": alongside,
        "kv_cache_type": kv_cache_type,
        "gpu_layers": gpu_layers,
    }
    check_placement(kind, **where)
    await require_cpu_gguf(caller, kind, model, variant, device, gpu_layers)
    await refuse_partial_variant(caller, model, kind, variant)
    status, image, video, stt = await asyncio.gather(
        *(_bounded(caller, path) for path in (STATUS, *MEDIA_STATUS.values(), STT_STATUS))
    )
    repo, variant = _split(model, variant)
    rows: list[dict] = []
    row = listing = None
    # Whether it is a GGUF repo is the listing's answer, not the repo's spelling.
    if kind != "stt" and not (is_local(repo) and repo.lower().endswith(".gguf")):
        # A failed lookup stays None (unknown), not an empty listing.
        listing = await _variants(caller, repo)
        rows = [r for r in as_dict(listing).get("variants") or [] if isinstance(r, dict)]
        row = pick_variant(listing, variant)
        if variant and row is None and isinstance(listing, dict):
            raise ToolError(f"{repo} has no GGUF variant {variant}")
    if device in (None, "auto") and gpu_layers is not None and kind in CHAT_KINDS:
        # llama-server honours gpu_layers, so a GGUF load is placed by it: 0 keeps it off the GPU.
        if rows or repo.lower().endswith(".gguf"):
            device = "cpu" if gpu_layers == 0 else "gpu"
    download = est = None
    if row is not None:
        download = (
            0
            if row.get("downloaded") is True
            else next(
                (
                    integer(row.get(key))
                    for key in ("download_remaining_bytes", "download_size_bytes", "size_bytes")
                    if integer(row.get(key)) is not None
                ),
                None,
            )
        )
    if kind in MEDIA_PLAN:
        body: dict[str, Any] = {"model_path": repo}
        if (
            (variant or "gguf" in repo.lower())
            and row is not None
            and opt_text(row.get("filename"))
        ):
            body.update(gguf_filename = row["filename"], model_kind = "gguf")
        # The plan routes read the Hub token from the body, as the load routes do.
        if caller.hf_token:
            body["hf_token"] = caller.hf_token
        # The plan load_model would read first, with the same knobs; its refusal is the load's.
        plan = as_dict(await post_plan(caller, MEDIA_PLAN[kind], body, knobs or {}))
        if opt_text(plan.get("incompatible_reason")):
            raise tool_error(plan["incompatible_reason"])
        download = integer(plan.get("total_bytes"))
    # The estimate prices the default GPU placement, so a CPU load leaves it unknown.
    elif row is not None and row.get("downloaded") is True and device != "cpu":
        estimate = as_dict(
            await _post_json(
                caller,
                "/api/inference/estimate-memory",
                {
                    "model_path": repo,
                    "gguf_variant": opt_text(row.get("quant")),
                    # Read from the body, like the plan routes.
                    **({"hf_token": caller.hf_token} if caller.hf_token else {}),
                    **({"cache_type_kv": kv_cache_type} if kv_cache_type else {}),
                    **(
                        {"gpu_memory_mode": "manual", "gpu_layers": gpu_layers}
                        if gpu_layers is not None
                        else {}
                    ),
                },
            )
        )
        est = integer(estimate.get("gpu_bytes")) if estimate.get("available") is True else None
    slots = residents(status, image, video, stt)
    mode = multi_model_mode(status)
    would_evict, exact, refuse = predict(
        kind = kind,
        model = repo,
        device = device,
        alongside = alongside,
        mode = mode,
        status = status,
        slots = slots,
        # A local GGUF file is not listed, so whether a projector keeps it on the GPU is unknown.
        has_vision = listing is None or as_dict(listing).get("has_vision") is True,
    )
    # Unloading another kind's model depends on the load reaching the GPU, which no setting
    # guarantees: Unsloth Studio may run a load on the CPU (always, without a GPU) and leave the
    # other slots alone, so such a prediction is an upper bound.
    slot_kind = "llm" if kind in CHAT_KINDS else kind
    unpinned = any(s.kind != slot_kind for s in would_evict)
    unlisted = kind in CHAT_KINDS and listing is None
    reads = (image, video, stt) if kind == "stt" else (status, image, video)
    # A chat model still loading is not a resident yet, but may be one by the time this load runs.
    loading = bool(strings(as_dict(status).get("loading")))
    if unlisted or unpinned or loading or not all(isinstance(read, dict) for read in reads):
        # A slot whose status could not be read may hold a model the load would unload.
        exact = False
    fit_preview = None
    if fit_profiles:
        if kind != "llm" or device == "cpu" or gpu_layers is not None or alongside is False:
            raise ToolError("fit_profiles requires a full GPU GGUF chat load alongside residents.")
        quant = opt_text(row.get("quant")) if row else variant
        if not quant:
            raise ToolError("fit_profiles requires a GGUF variant.")
        result = await _post_json(
            caller,
            "/api/inference/fit-preview",
            {
                "model_path": repo,
                "gguf_variant": quant,
                "profiles": [profile.model_dump() for profile in fit_profiles],
                "hf_token": caller.hf_token,
            },
        )
        if result is not None:
            fit_preview = ChatFitPreviewResponse.model_validate(result)
    return PlanLoadResult(
        model = repo,
        kind = kind,
        variants = [
            PlanVariant.from_route(r, variant = r["quant"]) for r in rows if opt_text(r.get("quant"))
        ],
        download_bytes = download,
        est_gpu_bytes = est,
        fit_preview = fit_preview,
        residents = slots,
        multi_model_mode = mode,
        would_evict = would_evict,
        would_evict_exact = exact,
        would_refuse = refuse,
    )
