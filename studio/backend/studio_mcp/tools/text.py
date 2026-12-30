# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import math
import uuid
from typing import Annotated, Any, Literal, Optional, Union

from fastmcp import Context
from fastmcp.exceptions import ToolError
from pydantic import ConfigDict, Field

from state.tool_policy import tools_force_disabled
from studio_mcp import profile
from studio_mcp.caller import current_caller
from studio_mcp.errors import raise_for_route
from studio_mcp.forward import forward
from studio_mcp.inputs import SKIP_BLANK, SKIP_BLANK_IMAGES, ImageInput, resolve_images
from studio_mcp.outputs import (
    ChatResult,
    DecisionAnswer,
    EmbedMatch,
    EmbedResult,
    SystemOneResult,
    Usage,
)
from studio_mcp.progress import with_heartbeat
from studio_mcp.tools import READ_ONLY, WRITES, integer, number, opt_text, present, route_json
from utils.lazy_model import BaseModel

MAX_EMBED_INPUTS = 2048
DEFAULT_TOP_K = 10
MAX_CHAT_IMAGE_BYTES = 128 * 1024 * 1024 * 3 // 4
EMBED_DOWNLOAD_HINT = (
    "Download the embedding model in Unsloth Studio first (Settings), or load an embedding GGUF with "
    "load_model(kind='llm') and call embed again."
)


class ChatTurn(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    role: Literal["system", "user", "assistant"]
    content: str


def _same_model(requested: str, answered: str) -> bool:
    return answered.lower() == requested.lower() or answered.lower().startswith(
        requested.lower() + ":"
    )


async def _attach_images(turns: list[dict], images: list[ImageInput]) -> None:
    last_user = next((turn for turn in reversed(turns) if turn["role"] == "user"), None)
    if last_user is None:
        raise ToolError("images need a user turn to go with.")
    urls = await resolve_images(
        current_caller(),
        images,
        total_cap = MAX_CHAT_IMAGE_BYTES,
        too_large = "The images together are larger than the 96 MiB a chat request takes",
    )
    parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    last_user["content"] = [{"type": "text", "text": last_user["content"]}, *parts]


@with_heartbeat("Waiting for the reply")
async def chat(
    messages: Optional[list[ChatTurn]] = None,
    prompt: Optional[str] = None,
    system: Optional[str] = None,
    images: Annotated[Optional[list[ImageInput]], SKIP_BLANK_IMAGES] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    enable_thinking: Annotated[
        Optional[bool],
        Field(
            description = "Turn a thinking model's reasoning on or off; unset keeps the model's default."
        ),
    ] = None,
    reasoning_effort: Annotated[
        Optional[Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]],
        Field(
            description = "Reasoning depth on models with effort levels; unset keeps the model's default."
        ),
        SKIP_BLANK,
    ] = None,
    response_format: Annotated[
        Optional[dict[str, Any]],
        Field(
            description = 'Constrain the reply, e.g. {"type": "json_object"} or {"type": "json_schema", "json_schema": {...}}; a backend that cannot constrain it refuses the request.'
        ),
    ] = None,
    model: Optional[str] = None,
    cancel_id: Annotated[
        Optional[str],
        Field(min_length = 8, max_length = 64, pattern = r"^[A-Za-z0-9_-]+$"),
        SKIP_BLANK,
    ] = None,
    ctx: Optional[Context] = None,
) -> ChatResult:
    """Chat with the loaded model: ``prompt`` (one turn) or ``messages``, plus ``system``. ``images`` need a vision model; ``model`` picks one of several loaded ones.
    A thinking model needs ``max_tokens`` unset or at least a few hundred; ``enable_thinking`` and ``reasoning_effort`` control its reasoning.
    ``response_format``: {"type": "json_object"} or a JSON schema. No server-side tools.
    To stop the reply from another call, pass your own ``cancel_id`` (8-64 letters, digits, - or _), then cancel(kind="chat", id=cancel_id)."""
    if (messages is None) == (prompt is None):
        raise ToolError("Send either prompt or messages, not both and not neither.")
    turns = (
        [{"role": "user", "content": prompt}]
        if prompt is not None
        else [t.model_dump() for t in messages]
    )
    if not turns:
        raise ToolError("messages is empty.")
    if images:
        await _attach_images(turns, images)
    cancel_id = cancel_id or f"mcp-{uuid.uuid4().hex}"
    if system:
        turns.insert(0, {"role": "system", "content": system})
    body = {
        "model": model or "default",
        "messages": turns,
        "stream": False,
        "enable_tools": False,
        "cancel_id": cancel_id,
        **present(
            max_tokens = max_tokens,
            temperature = temperature,
            enable_thinking = enable_thinking,
            reasoning_effort = reasoning_effort,
            response_format = response_format,
        ),
    }
    with tools_force_disabled():
        payload = await route_json("POST", "/v1/chat/completions", json_body = body)
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ToolError("Unsloth Studio returned no reply")
    message = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
    answered = opt_text(payload.get("model"))
    text = message.get("content") if isinstance(message.get("content"), str) else ""
    finish_reason = opt_text(choices[0].get("finish_reason"))
    notes = []
    if model and answered and not _same_model(model, answered):
        notes.append(f"{answered} answered; {model} is not the model that served this request.")
    if finish_reason == "length":
        notes.append(
            "The reply ran out of tokens before any text, likely spent on the model's reasoning; raise max_tokens."
            if not text.strip()
            else "The reply was cut off at max_tokens; raise max_tokens for the rest."
        )
    return ChatResult(
        text = text,
        model = answered,
        finish_reason = finish_reason,
        usage = Usage.from_route(usage) if usage else None,
        note = " ".join(notes) or None,
        cancel_id = cancel_id,
    )


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


async def embed(
    texts: Annotated[list[str], Field(min_length = 1, max_length = MAX_EMBED_INPUTS)],
    model: Optional[str] = None,
    query: Annotated[
        Optional[str],
        Field(
            description = "Rank texts by cosine similarity to this text and return the best matches instead of vectors."
        ),
    ] = None,
    top_k: Annotated[
        Optional[int],
        Field(
            ge = 1,
            le = MAX_EMBED_INPUTS,
            description = "How many matches to return with query (default 10)",
        ),
    ] = None,
) -> EmbedResult:
    """One vector per text (up to 2048), from the loaded embedding GGUF, else the configured model, or ``model``. With ``query``: the ``top_k`` texts closest to it (cosine) as ``matches``, without vectors."""
    if top_k is not None and query is None:
        raise ToolError("top_k needs query.")
    if query is not None and len(texts) > MAX_EMBED_INPUTS - 1:
        raise ToolError(f"With query, texts may hold at most {MAX_EMBED_INPUTS - 1}.")
    inputs = texts if query is None else [query, *texts]
    body: dict[str, Any] = {"input": inputs}
    if model:
        body["model"] = model
    payload = await route_json(
        "POST", "/v1/embeddings", json_body = body, hints = {409: EMBED_DOWNLOAD_HINT}
    )
    rows = payload.get("data") if isinstance(payload, dict) else None
    rows = sorted(
        (
            row
            for row in rows or []
            if isinstance(row, dict) and isinstance(row.get("embedding"), list)
        ),
        key = lambda row: integer(row.get("index")) or 0,
    )
    if len(rows) != len(inputs):
        raise ToolError(f"Unsloth Studio returned {len(rows)} embeddings for {len(inputs)} texts")
    embeddings = [[float(value) for value in row["embedding"]] for row in rows]
    model_name = opt_text(payload.get("model"))
    if query is None:
        return EmbedResult(model = model_name, dimensions = len(embeddings[0]), embeddings = embeddings)
    scored = sorted(
        ((_cosine(embeddings[0], vector), index) for index, vector in enumerate(embeddings[1:])),
        key = lambda pair: (-pair[0], pair[1]),
    )
    return EmbedResult(
        model = model_name,
        dimensions = len(embeddings[0]),
        matches = [
            EmbedMatch(index = index, score = score, text = texts[index])
            for score, index in scored[: top_k or DEFAULT_TOP_K]
        ],
    )


MAX_DECISION_QUESTIONS = 64
MAX_DECISION_IMAGES = 4
MAX_DECISION_IMAGE_BYTES = 4 * 1024 * 1024
MAX_DECISION_IMAGES_BYTES = 8 * 1024 * 1024
DECISION_API_OFF_HINT = "Turn on the Decision API in Settings > API."


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    type: Literal["noul", "choice", "score"]
    instructions: Optional[Union[str, dict[str, Any], list[Any]]] = None
    criteria: Optional[Union[str, dict[str, Any], list[Any]]] = None


def _floats(values: Any) -> Optional[dict[str, float]]:
    if not isinstance(values, dict):
        return None
    return {str(k): float(v) for k, v in values.items() if number(v) is not None}


def _answer(answer: dict) -> DecisionAnswer:
    legend = answer.get("legend")
    return DecisionAnswer.from_route(
        answer,
        type = str(answer.get("type")),
        probabilities = _floats(answer.get("probabilities")),
        legend = {
            str(k): v if isinstance(v, str) else json.dumps(v, ensure_ascii = False)
            for k, v in legend.items()
        }
        if isinstance(legend, dict)
        else None,
    )


async def system_one(
    state: Union[str, dict[str, Any], list[Any]],
    questions: Annotated[
        dict[str, DecisionQuestion], Field(min_length = 1, max_length = MAX_DECISION_QUESTIONS)
    ],
    images: Annotated[
        Optional[list[ImageInput]], Field(max_length = MAX_DECISION_IMAGES), SKIP_BLANK_IMAGES
    ] = None,
    model: str = "default",
) -> SystemOneResult:
    """Ask the decision model typed questions about a state. ``questions``: {name: {"type", "instructions", "criteria"}}. "noul": the probability of yes; "choice": criteria maps each option to a description; "score": criteria lists 1 to 10 levels, lowest first. ``images`` (up to 4) need a Clef model. The Decision API must be on (Settings > API)."""
    body: dict[str, Any] = {
        "state": state,
        "model": model,
        "questions": {name: q.model_dump(exclude_none = True) for name, q in questions.items()},
    }
    if images:
        body["images"] = await resolve_images(
            current_caller(),
            images,
            total_cap = MAX_DECISION_IMAGES_BYTES,
            too_large = "The images together are larger than 8 MiB",
            max_bytes = MAX_DECISION_IMAGE_BYTES,
            mimes = ("image/png", "image/jpeg"),
        )
    response = await forward(current_caller(), "POST", "/v1/systemone", json_body = body)
    payload = raise_for_route(response, hints = {404: DECISION_API_OFF_HINT})
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict):
        raise ToolError("Unsloth Studio returned no answers")
    return SystemOneResult(
        model = opt_text(payload.get("model")),
        answers = {str(k): _answer(v) for k, v in answers.items() if isinstance(v, dict)},
        request_id = opt_text(response.headers.get("x-typesafe-request-id")),
    )


FACTS = {"chat": {profile.REENTERS_CHAT}}

TOOLS = ((chat, WRITES), (embed, READ_ONLY), (system_one, READ_ONLY))
