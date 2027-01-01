# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""No-op without a loaded vision model; the GGUF endpoint needs --ubatch-size >= one image's tokens."""

from __future__ import annotations

import base64
import contextlib
import logging
from collections.abc import Callable

from core.inference.usage_cap import LOCAL, ModelCall, refusal

from . import config

logger = logging.getLogger(__name__)

_CAPTION_PROMPT = (
    "Read this figure or image from a document for search indexing.\n"
    "First, on a line 'TEXT:', transcribe every piece of visible text exactly as "
    "written, in reading order: the title, axis labels and units, legend and series "
    "names, EVERY box / node / arrow label, table headers and cells, equations, and "
    "footnotes. List each distinct label even if it is small.\n"
    "Then, on a line 'SUMMARY:', add one or two sentences on what it shows (chart "
    "type and trend, diagram subject, table topic, or photo content).\n"
    "Report only what is visible. Transcribe exactly; do not invent or guess any "
    "text, label, or number."
)

_OCR_PROMPT = (
    "Transcribe all text on this document page exactly as it appears, in reading "
    "order, including any text inside figures, diagrams, charts, and tables (keep "
    "table rows readable). Output only the transcribed text, with no commentary or "
    "code fences. Preserve headings, lists, and line breaks. If the page has no "
    "readable text, output nothing."
)


def _collapse_runaway(
    text: str,
    max_repeat: int = 3,
    max_total: int = 8,
) -> str:
    out: list[str] = []
    seen: dict[str, int] = {}
    prev: str | None = None
    run = 0
    for line in text.splitlines():
        key = line.strip()
        if not key:
            if prev == "":
                continue
            prev = ""
            out.append("")
            continue
        run = run + 1 if key == prev else 1
        prev = key
        seen[key] = seen.get(key, 0) + 1
        if run > max_repeat or seen[key] > max_total:
            continue
        out.append(line)
    return "\n".join(out)


_IN_PROCESS = "in-process"


def vision_endpoint() -> tuple[str, str] | None:
    endpoint = _loaded_vision_model()
    return None if endpoint is None or refusal(LOCAL) else endpoint


def out_of_tokens() -> str | None:
    return refusal(LOCAL) if _loaded_vision_model() is not None else None


def _loaded_vision_model() -> tuple[str, str] | None:
    try:
        from routes.inference import _peek_inference_backend, get_llama_cpp_backend

        backend = get_llama_cpp_backend()
        if getattr(backend, "is_loaded", False) and getattr(backend, "is_vision", False):
            return backend.base_url, "local"
        orchestrator = _peek_inference_backend()
        if orchestrator is not None and orchestrator._serves_mlx():
            name = orchestrator.active_model_name
            if (orchestrator.models.get(name) or {}).get("is_vision"):
                return _IN_PROCESS, name
    except Exception:  # noqa: BLE001 - never let discovery break ingestion
        return None
    return None


def vision_slots() -> int:
    """Images read at once: one in process, where a lock serializes replies."""
    endpoint = vision_endpoint()
    if endpoint is None or endpoint[0] == _IN_PROCESS:
        return 1
    try:
        from routes.inference import get_llama_cpp_backend
        return max(1, int(get_llama_cpp_backend().effective_parallel_slots))
    except Exception:  # noqa: BLE001
        return 1


def _vision_auth_headers() -> dict | None:
    """Vision calls need the llama.cpp API key under direct-stream (--api-key) mode."""
    try:
        from routes.inference import get_llama_cpp_backend
        return get_llama_cpp_backend()._auth_headers or None
    except Exception:  # noqa: BLE001 - auth discovery must never break ingestion
        return None


def _thinking_off_kwargs() -> dict:
    kwargs = {"enable_thinking": False}
    try:
        from routes.inference import get_llama_cpp_backend
        kwargs.update(get_llama_cpp_backend()._request_reasoning_kwargs(False) or {})
    except Exception:  # noqa: BLE001 - template discovery must never break ingestion
        pass
    return kwargs


def _mlx_thinking_off_effort(template) -> str | None:
    from core.inference.chat_template_helpers import _selected_template_strings_from_value
    from core.inference.llama_cpp import _fit_reasoning_effort_to_template, _thinking_off_effort

    template = "".join(_selected_template_strings_from_value(template))
    effort = _thinking_off_effort(template)
    # The MLX renderer already turns enable_thinking=False into "none".
    if effort == "none":
        return None
    return _fit_reasoning_effort_to_template(template, effort, thinking_off = True)


def _direct_llama_slot():
    try:
        from routes.inference import _direct_llama_request
        return _direct_llama_request()
    except Exception:  # noqa: BLE001 - accounting must never break ingestion
        return contextlib.nullcontext()


def hold_vision_model():
    """Until closed, idle unload leaves the model alone: it cannot see calls that bypass the API."""
    held = contextlib.ExitStack()
    if _loaded_vision_model() is not None:
        from core.inference.llama_keepwarm import background_model_use
        held.enter_context(background_model_use())
    return held


def _vision_complete(
    base_url: str,
    model: str,
    image_bytes: bytes,
    *,
    prompt: str,
    timeout: float,
    max_tokens: int,
    temperature: float = 0.0,
) -> str | None:
    if base_url == _IN_PROCESS:
        return _mlx_vision_complete(
            model,
            image_bytes,
            prompt = prompt,
            timeout = timeout,
            max_tokens = max_tokens,
            temperature = temperature,
        )
    import httpx

    data_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        # Deterministic by default: transcription must not randomly drop labels.
        "temperature": temperature,
        "stream": False,
        # Off or lowest effort, else thinking models may spend the budget reasoning and return "".
        "chat_template_kwargs": _thinking_off_kwargs(),
    }
    try:
        from core.inference.llama_cpp import with_current_reasoning_budget
        from routes.inference import get_llama_cpp_backend

        from storage.api_usage_db import note_app_usage

        backend = get_llama_cpp_backend()
        model_id = getattr(backend, "model_identifier", None) or model
        payload = with_current_reasoning_budget(backend, payload)
        with _direct_llama_slot(), ModelCall(LOCAL, payload) as metered:
            r = httpx.post(
                f"{base_url}/v1/chat/completions",
                json = payload,
                timeout = timeout,
                headers = _vision_auth_headers(),
                # trust_env=False: base_url is the loopback backend; skip any HTTP(S)_PROXY.
                trust_env = False,
            )
            metered.read_response(r)
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            note_app_usage("/v1/chat/completions", model_id, data.get("usage"))
        return text.strip() or None
    except Exception:  # noqa: BLE001 - a failed vision call is non-fatal
        logger.debug("vision request failed", exc_info = True)
        return None


def _mlx_vision_complete(
    model: str,
    image_bytes: bytes,
    *,
    prompt: str,
    timeout: float,
    max_tokens: int,
    temperature: float,
) -> str | None:
    import contextvars
    import io
    import threading

    from PIL import Image

    try:
        from core.inference.llama_cpp import _text_outside_think
        from core.inference.orchestrator import GenStreamError
        from routes.inference import _peek_inference_backend, _sf_rendered_features

        backend = _peek_inference_backend()
        if backend is None or backend.active_model_name != model or not backend._serves_mlx():
            return None
        features, template = _sf_rendered_features(backend, backend.models[model])
        can_disable = features.get("supports_reasoning") and not features.get("reasoning_always_on")
        effort = None
        if can_disable and features.get("reasoning_style") == "reasoning_effort":
            effort = _mlx_thinking_off_effort(template)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:  # noqa: BLE001
        logger.debug("MLX vision request failed", exc_info = True)
        return None
    cancel = threading.Event()
    reply: list[str] = []

    def generate() -> None:
        text = ""
        try:
            with _direct_llama_slot():
                for chunk in backend.generate_chat_response(
                    messages = [{"role": "user", "content": prompt}],
                    image = image,
                    temperature = temperature,
                    max_new_tokens = max_tokens,
                    enable_thinking = False if can_disable else None,
                    reasoning_effort = effort,
                    cancel_event = cancel,
                ):
                    if isinstance(chunk, GenStreamError):
                        return
                    if isinstance(chunk, str):
                        text = chunk
            # The slot can free after a switch: another model's reply is not this one's caption.
            if backend.active_model_name == model:
                reply.append(
                    _text_outside_think(text) if features.get("supports_reasoning") else text
                )
        except Exception:  # noqa: BLE001
            logger.debug("MLX vision request failed", exc_info = True)

    # The worker's generation lock can be held by a long chat: bound the wait, not just the decode.
    run = contextvars.copy_context().run
    worker = threading.Thread(target = run, args = (generate,), name = "rag-mlx-vision", daemon = True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        cancel.set()
        return None
    return (reply[0].strip() or None) if reply else None


def _caption_one(base_url: str, model: str, image_bytes: bytes, timeout: float) -> str | None:
    return _vision_complete(
        base_url,
        model,
        image_bytes,
        prompt = _CAPTION_PROMPT,
        timeout = timeout,
        max_tokens = config.CAPTION_MAX_TOKENS,
    )


_DESCRIBE_PROMPT = (
    "Describe this image in one sentence for search: the main subjects, the setting, "
    "and any clearly visible text. Output only the sentence."
)


def describe_image(image_bytes: bytes, endpoint: tuple[str, str]) -> str | None:
    base_url, model = endpoint
    text = _vision_complete(
        base_url,
        model,
        image_bytes,
        prompt = _DESCRIBE_PROMPT,
        timeout = config.CAPTION_TIMEOUT_S,
        max_tokens = config.CAPTION_MAX_TOKENS,
    )
    return " ".join(text.split()) if text else None


def _ocr_one(base_url: str, model: str, image_bytes: bytes, timeout: float) -> str | None:
    return _vision_complete(
        base_url,
        model,
        image_bytes,
        prompt = _OCR_PROMPT,
        timeout = timeout,
        max_tokens = config.OCR_MAX_TOKENS,
    )


def caption_images(
    images: list,
    *,
    endpoint: tuple[str, str] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_caption: Callable[[object], None] | None = None,
) -> dict[int, list[str]]:
    """Returns {} without images or a vision model; the caller owns the on/off policy."""
    if not images:
        return {}
    ep = endpoint or vision_endpoint()
    if ep is None:
        return {}
    base_url, model = ep

    out: dict[int, list[str]] = {}
    selected = [
        img for img in images[: config.CAPTION_MAX_IMAGES] if getattr(img, "image_bytes", None)
    ]
    for index, img in enumerate(selected, 1):
        caption = _caption_one(base_url, model, img.image_bytes, config.CAPTION_TIMEOUT_S)
        if caption:
            page = getattr(img, "page_number", None) or 0
            out.setdefault(int(page), []).append(_collapse_runaway(caption))
            if on_caption is not None:
                on_caption(img)
        if on_progress is not None:
            on_progress(index, len(selected))
    return out


def ocr_pages(
    page_pngs: dict[int, bytes],
    *,
    endpoint: tuple[str, str] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[int, str]:
    """Returns {} without page images or a vision model; the caller gates OCR."""
    if not page_pngs:
        return {}
    ep = endpoint or vision_endpoint()
    if ep is None:
        return {}
    base_url, model = ep

    out: dict[int, str] = {}
    selected = sorted(page_pngs)[: config.OCR_MAX_PAGES]
    for index, page_num in enumerate(selected, 1):
        text = _ocr_one(base_url, model, page_pngs[page_num], config.OCR_TIMEOUT_S)
        if text:
            out[int(page_num)] = _collapse_runaway(text)
        if on_progress is not None:
            on_progress(index, len(selected))
    return out


def merge_page_captions(captions: dict[int, list[str]]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for page, caps in captions.items():
        seen: set[str] = set()
        lines: list[str] = []
        for cap in caps:
            for line in (cap or "").splitlines():
                stripped = line.strip()
                key = stripped.lower()
                if not stripped or key in seen:
                    continue
                seen.add(key)
                lines.append(stripped)
        merged = _collapse_runaway("\n".join(lines))
        if merged.strip():
            out[page] = [merged]
    return out


def splice_captions(pages: list, captions: dict[int, list[str]]) -> list:
    if not captions:
        return pages
    from .parsers import Page

    out: list = []
    for page in pages:
        caps = captions.get(page.page_number or 0)
        if not caps:
            out.append(page)
            continue
        extra = "".join(f"\n\n[Figure on page {page.page_number}: {c}]" for c in caps)
        text = page.text + extra
        out.append(Page(text = text, page_number = page.page_number, char_count = len(text)))
    return out
