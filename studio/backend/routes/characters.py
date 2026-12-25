# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Characters, personas and character chats, one router each (main.py mounts them in order)."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject
from core.characters import assistants, cards, chats, starters
from models.validators import NotBlank
from storage import characters_db as db
from storage import studio_db
from utils.content_disposition import attachment_disposition
from utils.image_files import read_limited_body, sniff_image_type

router = APIRouter(dependencies = [Depends(get_current_subject)])
personas_router = APIRouter(dependencies = [Depends(get_current_subject)])
chats_router = APIRouter(dependencies = [Depends(get_current_subject)])

_NOT_FOUND = "Character not found"
_PERSONA_NOT_FOUND = "Persona not found"
_TOO_LARGE = "The file is too large."
# In the library's ETag: an update restarts Studio and may list characters differently.
_PROCESS_ID = uuid.uuid4().hex


Name = Annotated[str, Field(max_length = cards.MAX_SHORT_CHARS), NotBlank]
LongText = Annotated[str, Field(max_length = cards.MAX_FIELD_CHARS)]
ShortText = Annotated[str, Field(max_length = cards.MAX_SHORT_CHARS)]
Tag = Annotated[str, Field(max_length = cards.MAX_TAG_CHARS), NotBlank]
Id = Annotated[str, Field(max_length = db.MAX_ID_CHARS)]


class DepthPrompt(BaseModel):
    model_config = ConfigDict(extra = "ignore")

    prompt: LongText = ""
    depth: int = Field(default = 4, ge = 0, le = 100)
    role: Literal["system", "user", "assistant"] = "system"


class CharacterVoice(BaseModel):
    """Read-aloud voice per engine: a saved Audio voice, a device voice or a connection voice."""

    model_config = ConfigDict(extra = "forbid")

    engine: Optional[Literal["system", "studio", "custom"]] = None
    studioModel: Optional[Annotated[str, Field(max_length = 1000)]] = None
    studioModelVariant: Optional[ShortText] = None
    studioVoiceId: Optional[ShortText] = None
    systemVoiceURI: Optional[Annotated[str, Field(max_length = 1000)]] = None
    providerVoice: Optional[ShortText] = None
    providerId: Optional[Id] = None
    providerModel: Optional[Annotated[str, Field(max_length = 1000)]] = None
    providerInstructions: Optional[Annotated[str, Field(max_length = 2000)]] = None
    rate: Optional[float] = Field(default = None, ge = 0.5, le = 2)
    pitch: Optional[float] = Field(default = None, ge = 0, le = 2)


class AssistantConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    emoji: Annotated[str, Field(max_length = cards.MAX_EMOJI_CHARS)] = ""
    starters: list[Annotated[str, Field(max_length = cards.MAX_STARTER_CHARS), NotBlank]] = Field(
        default_factory = list, max_length = cards.MAX_ASSISTANT_STARTERS
    )
    temperature: Optional[float] = Field(default = None, ge = 0, le = 2, allow_inf_nan = False)
    topP: Optional[float] = Field(default = None, ge = 0, le = 1, allow_inf_nan = False)
    topK: Optional[int] = Field(default = None, ge = -1, le = 100)
    minP: Optional[float] = Field(default = None, ge = 0, le = 1, allow_inf_nan = False)
    repetitionPenalty: Optional[float] = Field(default = None, ge = 1, le = 2, allow_inf_nan = False)
    presencePenalty: Optional[float] = Field(default = None, ge = 0, le = 2, allow_inf_nan = False)
    webSearch: Optional[bool] = None
    webFetch: Optional[bool] = None
    deepResearch: Optional[bool] = None
    codeTools: Optional[bool] = None
    knowledgeBaseId: Optional[Annotated[str, Field(max_length = 256)]] = None
    contextMessages: Optional[int] = Field(default = None, ge = 1, le = cards.MAX_CONTEXT_MESSAGES)
    replyLanguage: Optional[ShortText] = None
    mcpTools: Optional[bool] = None
    mcpServers: Optional[list[Annotated[str, Field(max_length = 256), NotBlank]]] = Field(
        default = None, max_length = 64
    )
    thinking: Optional[bool] = None
    thinkingEffort: Optional[Literal["minimal", "low", "medium", "high", "xhigh", "max"]] = None
    preferredModel: Optional[Annotated[str, Field(max_length = 1000)]] = None


class CharacterModel(BaseModel):
    """The model a character speaks with: a local model id or a connection model id, plus its quant."""

    model_config = ConfigDict(extra = "forbid")

    id: Annotated[str, Field(max_length = 1000), NotBlank]
    variant: Optional[ShortText] = None


class CharacterFields(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    description: Optional[LongText] = None
    personality: Optional[LongText] = None
    scenario: Optional[LongText] = None
    firstMes: Optional[LongText] = None
    alternateGreetings: Optional[list[LongText]] = Field(
        default = None, max_length = cards.MAX_GREETINGS
    )
    mesExample: Optional[LongText] = None
    systemPrompt: Optional[LongText] = None
    postHistoryInstructions: Optional[LongText] = None
    creatorNotes: Optional[LongText] = None
    creator: Optional[ShortText] = None
    characterVersion: Optional[ShortText] = None
    tags: Optional[list[Tag]] = Field(default = None, max_length = cards.MAX_TAGS)
    talkativeness: Optional[float] = Field(default = None, ge = 0, le = 1)
    favorite: Optional[bool] = None
    depthPrompt: Optional[DepthPrompt] = None
    characterBook: Optional[dict[str, Any]] = None
    voice: Optional[CharacterVoice] = None
    assistant: Optional[AssistantConfig] = None
    model: Optional[CharacterModel] = None


class CharacterCreate(CharacterFields):
    name: Name


class CharacterUpdate(CharacterFields):
    name: Optional[Name] = None
    # Fields set to null here are cleared; elsewhere null means unchanged.
    clear: list[Literal["depthPrompt", "characterBook", "voice", "assistant", "model"]] = Field(
        default_factory = list
    )


class PersonaCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: Name
    description: LongText = ""
    isDefault: bool = False


class PersonaUpdate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: Optional[Name] = None
    description: Optional[LongText] = None
    isDefault: Optional[bool] = None


class AuthorsNote(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    text: LongText = ""
    depth: int = Field(default = 4, ge = 0, le = 100)


class SceneSettings(BaseModel):
    """Per-chat settings; every field is optional so older chats read as defaults."""

    model_config = ConfigDict(extra = "forbid")

    scenario: Optional[LongText] = None
    authorsNote: Optional[AuthorsNote] = None
    replyOrder: Optional[Literal["natural", "list", "manual"]] = None
    allowSelfReplies: Optional[bool] = None
    view: Optional[Literal["chat", "stage", "novel"]] = None


class CharacterChatCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    characterIds: list[Id] = Field(min_length = 1, max_length = db.MAX_CAST)
    personaId: Optional[Id] = None
    # The name {{user}} becomes in greetings when no persona is picked.
    userName: ShortText = ""
    projectId: Optional[str] = Field(default = None, max_length = 128)
    settings: Optional[SceneSettings] = None
    reasoningLevels: Optional[list[Annotated[str, Field(max_length = 16)]]] = Field(
        default = None, max_length = 16
    )
    # The answering model has no page reader of its own.
    searchOpensLinks: bool = False
    # [firstMes, *alternateGreetings, *groupOnlyGreetings in a group] per character, resolved by
    # the client (its clock and locale).
    greetings: Optional[
        dict[Id, Annotated[list[LongText], Field(max_length = 2 * cards.MAX_GREETINGS + 1)]]
    ] = Field(default = None, max_length = db.MAX_CAST)
    # Stores nothing: the reply carries the opening messages, scene and chat settings instead.
    temporary: bool = False


class SceneUpdate(BaseModel):
    """One edit, applied on top of the stored scene: settings merge (null clears), cast changes are by id."""

    model_config = ConfigDict(extra = "forbid")

    add: list[Id] = Field(default_factory = list, max_length = db.MAX_CAST)
    remove: list[Id] = Field(default_factory = list, max_length = db.MAX_CAST)
    mute: dict[Id, bool] = Field(default_factory = dict, max_length = db.MAX_CAST)
    personaId: Optional[Id] = None
    settings: Optional[SceneSettings] = None


def _character_or_404(character_id: str) -> dict:
    character = db.get_character(character_id)
    if character is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return character


def _without_card(character: dict) -> dict:
    """The stored card stays server-side; the client edits fields, not the raw card."""
    out = {key: value for key, value in character.items() if key != "card"}
    out["cardSpec"] = (
        cards.card_data(character["card"])[1] if isinstance(character.get("card"), dict) else None
    )
    extensions = character.get("extensions") or {}
    out["voice"] = extensions.get(cards.VOICE_EXTENSION)
    out["model"] = extensions.get(cards.MODEL_EXTENSION)
    out["assistant"] = cards.assistant_config(character.get("extensions"))
    if "card" in character:
        # Only on a single read: a group start resolves their macros on the client.
        out["groupOnlyGreetings"] = chats.group_only_greetings(character)
    return out


def _with_normalized_book(fields: dict) -> dict:
    # Same shape as an imported book, so the prompt builder and export never see a raw one.
    if fields.get("characterBook"):
        # normalize_book reads extensions.position/depth before the top-level ones the editor sets;
        # the round trip also turns NaN and Infinity, which cannot be served, into null.
        book = fields["characterBook"]
        if isinstance(book.get("entries"), list):
            book = cards.export_book(book)
        try:
            book = cards.json_loads(json.dumps(book))
        except cards.CardError as exc:
            raise HTTPException(status_code = 422, detail = str(exc)) from None
        return {**fields, "characterBook": cards.normalize_book(book)}
    return fields


_EXTENSION_FIELDS = {
    "voice": cards.VOICE_EXTENSION,
    "model": cards.MODEL_EXTENSION,
    "assistant": cards.ASSISTANT_EXTENSION,
}


def _with_extensions(fields: dict, extensions: dict) -> dict:
    if not any(key in fields for key in _EXTENSION_FIELDS):
        return fields
    fields = dict(fields)
    merged = dict(extensions)
    for key, extension in _EXTENSION_FIELDS.items():
        if key not in fields:
            continue
        value = fields.pop(key)
        merged.pop(extension, None)
        if value is not None:
            kept = {k: v for k, v in value.items() if v not in (None, "")}
            if kept or key == "assistant":
                merged[extension] = kept
    fields["extensions"] = merged
    return fields


def _avatar_response(data: bytes, media_type: Optional[str]) -> Response:
    return Response(
        content = data,
        # The bytes decide: the stored type only says a picture exists.
        media_type = sniff_image_type(data) or media_type or "application/octet-stream",
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _checked_avatar(data: bytes) -> tuple[bytes, str]:
    checked = cards.checked_avatar(data)
    if checked is None:
        raise HTTPException(
            status_code = 400, detail = "The picture must be a PNG, JPEG, WebP or GIF image."
        )
    return checked


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii = False, allow_nan = False, separators = (",", ":"))


def _character_json(character: dict) -> bytes:
    text = _dumps(character)
    if '"_sa' in text:
        # FastAPI's encoder, which the other routes use, leaves out keys that start with _sa.
        text = _dumps(jsonable_encoder(character))
    return text.encode("utf-8")


@router.get("")
def list_characters(request: Request):
    starters.seed_starters()
    # Read before the characters, so an edit in between only means the next check sends them again.
    etag = f'"{_PROCESS_ID}-{db.library_version()}"'
    # no-store keeps the characters out of the browser's disk cache; the store sends the tag itself.
    headers = {"Cache-Control": "no-store", "ETag": etag}
    asked = request.headers.get("if-none-match", "")
    if etag in (tag.strip().removeprefix("W/") for tag in asked.split(",")):
        return Response(status_code = 304, headers = headers)
    # FastAPI would encode the whole library on the event loop, which stalled every stream.
    body = b",".join([_character_json(_without_card(c)) for c in db.list_characters()])
    return Response(
        content = b'{"characters":[' + body + b"]}",
        media_type = "application/json",
        headers = headers,
    )


@router.post("", status_code = 201)
def create_character(payload: CharacterCreate):
    fields = _with_extensions(_with_normalized_book(payload.model_dump(exclude_none = True)), {})
    try:
        return _without_card(db.create_character(fields))
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.post("/import", status_code = 201)
async def import_character(request: Request, filename: str = Query("", max_length = 255)):
    data = await read_limited_body(request, cards.MAX_CARD_BYTES, _TOO_LARGE)
    try:
        parsed = await asyncio.to_thread(cards.parse_card_file, data, filename)
    except cards.CardError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    try:
        character = await asyncio.to_thread(
            db.create_character,
            cards.character_fields(parsed),
            card = parsed.card,
            avatar = parsed.avatar,
            avatar_type = parsed.avatar_type,
        )
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return {
        "character": _without_card(character),
        "format": parsed.source_format,
        "spec": parsed.spec,
        "warnings": parsed.warnings,
    }


@router.get("/chat-index")
def chat_index():
    return {"chats": db.chat_index()}


@router.get("/assistant-templates")
def list_assistant_templates():
    return {"templates": assistants.list_templates()}


@router.post("/assistant-templates/{template_id}", status_code = 201)
def add_assistant_template(template_id: str):
    parsed = assistants.template_card(template_id)
    if parsed is None:
        raise HTTPException(status_code = 404, detail = "Template not found")
    try:
        character = db.create_character(cards.character_fields(parsed), card = parsed.card)
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return _without_card(character)


@router.get("/{character_id}")
def get_character(character_id: str):
    return _without_card(_character_or_404(character_id))


@router.patch("/{character_id}")
def update_character(character_id: str, payload: CharacterUpdate):
    fields = payload.model_dump(exclude_none = True, exclude = {"clear"})
    for cleared in payload.clear:
        fields[cleared] = None
    if any(key in fields for key in _EXTENSION_FIELDS):
        fields = _with_extensions(fields, _character_or_404(character_id).get("extensions") or {})
    updated = db.update_character(character_id, _with_normalized_book(fields))
    if updated is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return _without_card(updated)


@router.delete("/{character_id}", status_code = 204)
def delete_character(character_id: str):
    if not db.delete_character(character_id):
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return Response(status_code = 204)


@router.post("/{character_id}/replace")
async def replace_character(
    character_id: str,
    request: Request,
    filename: str = Query("", max_length = 255),
):
    """Overwrites the definition from a card file; id, chats, favorite, voice and model stay."""
    current = await asyncio.to_thread(_character_or_404, character_id)
    data = await read_limited_body(request, cards.MAX_CARD_BYTES, _TOO_LARGE)
    try:
        parsed = await asyncio.to_thread(cards.parse_card_file, data, filename)
    except cards.CardError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    fields = cards.character_fields(parsed)
    fields.pop("favorite", None)
    kept = {
        key: value
        for key in cards.LOCAL_EXTENSIONS
        if (value := (current.get("extensions") or {}).get(key))
    }
    if kept:
        fields["extensions"] = {**fields.get("extensions", {}), **kept}
    updated = await asyncio.to_thread(db.update_character, character_id, fields, card = parsed.card)
    if updated is not None and parsed.avatar:
        updated = await asyncio.to_thread(
            db.set_character_avatar, character_id, parsed.avatar, parsed.avatar_type
        )
    if updated is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return {"character": _without_card(updated), "warnings": parsed.warnings}


@router.post("/{character_id}/duplicate", status_code = 201)
def duplicate_character(character_id: str):
    source = _character_or_404(character_id)
    fields = {k: v for k, v in source.items() if k in CharacterFields.model_fields}
    fields["name"] = f"{source['name']} (copy)"[: cards.MAX_SHORT_CHARS]
    fields["extensions"] = source.get("extensions") or {}
    avatar = db.read_avatar("characters", character_id) if source["hasAvatar"] else None
    try:
        copy = db.create_character(
            fields, card = source.get("card"), avatar = avatar, avatar_type = source.get("avatarType")
        )
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return _without_card(copy)


@router.get("/{character_id}/avatar")
def get_character_avatar(character_id: str):
    character = _character_or_404(character_id)
    data = db.read_avatar("characters", character_id) if character["hasAvatar"] else None
    if not data:
        raise HTTPException(status_code = 404, detail = "This character has no picture.")
    return _avatar_response(data, character["avatarType"])


@router.put("/{character_id}/avatar")
async def put_character_avatar(character_id: str, request: Request):
    await asyncio.to_thread(_character_or_404, character_id)
    data = await read_limited_body(request, cards.MAX_AVATAR_BYTES, _TOO_LARGE)
    data, media_type = await asyncio.to_thread(_checked_avatar, data)
    updated = await asyncio.to_thread(db.set_character_avatar, character_id, data, media_type)
    if updated is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return _without_card(updated)


@router.delete("/{character_id}/avatar")
def delete_character_avatar(character_id: str):
    updated = db.set_character_avatar(character_id, None, None)
    if updated is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return _without_card(updated)


def _download_name(name: str, extension: str) -> str:
    safe = re.sub(r"[^\w\- .]+", "", name).strip() or "character"
    return f"{safe[:80]}.{extension}"


@router.get("/{character_id}/export")
def export_character(character_id: str, format: Literal["png", "json"] = Query("png")):
    character = _character_or_404(character_id)
    disposition = attachment_disposition(
        _download_name(character["name"], format), f"character.{format}"
    )
    if format == "json":
        body = json.dumps(cards.build_card_v3(character), ensure_ascii = False, indent = 2)
        return Response(
            content = body.encode("utf-8"),
            media_type = "application/json",
            headers = {"Content-Disposition": disposition},
        )
    avatar = db.read_avatar("characters", character_id) if character["hasAvatar"] else None
    return Response(
        content = cards.export_png(character, avatar),
        media_type = "image/png",
        headers = {"Content-Disposition": disposition},
    )


@router.get("/{character_id}/chats")
def list_character_chats(character_id: str):
    _character_or_404(character_id)
    chats, has_more = db.chats_for_character(character_id)
    return {"chats": chats, "hasMore": has_more}


def _persona_or_404(persona_id: str) -> dict:
    persona = db.get_persona(persona_id)
    if persona is None:
        raise HTTPException(status_code = 404, detail = _PERSONA_NOT_FOUND)
    return persona


@personas_router.get("")
def list_personas():
    return {"personas": db.list_personas()}


@personas_router.post("", status_code = 201)
def create_persona(payload: PersonaCreate):
    try:
        return db.create_persona(payload.name, payload.description, payload.isDefault)
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@personas_router.patch("/{persona_id}")
def update_persona(persona_id: str, payload: PersonaUpdate):
    updated = db.update_persona(persona_id, payload.model_dump(exclude_none = True))
    if updated is None:
        raise HTTPException(status_code = 404, detail = _PERSONA_NOT_FOUND)
    return updated


@personas_router.delete("/{persona_id}", status_code = 204)
def delete_persona(persona_id: str):
    if not db.delete_persona(persona_id):
        raise HTTPException(status_code = 404, detail = _PERSONA_NOT_FOUND)
    return Response(status_code = 204)


@personas_router.get("/{persona_id}/avatar")
def get_persona_avatar(persona_id: str):
    persona = _persona_or_404(persona_id)
    data = db.read_avatar("personas", persona_id) if persona["hasAvatar"] else None
    if not data:
        raise HTTPException(status_code = 404, detail = "This persona has no picture.")
    return _avatar_response(data, persona["avatarType"])


@personas_router.put("/{persona_id}/avatar")
async def put_persona_avatar(persona_id: str, request: Request):
    await asyncio.to_thread(_persona_or_404, persona_id)
    data = await read_limited_body(request, cards.MAX_AVATAR_BYTES, _TOO_LARGE)
    data, media_type = await asyncio.to_thread(_checked_avatar, data)
    updated = await asyncio.to_thread(db.set_persona_avatar, persona_id, data, media_type)
    if updated is None:
        raise HTTPException(status_code = 404, detail = _PERSONA_NOT_FOUND)
    return updated


@personas_router.delete("/{persona_id}/avatar")
def delete_persona_avatar(persona_id: str):
    updated = db.set_persona_avatar(persona_id, None, None)
    if updated is None:
        raise HTTPException(status_code = 404, detail = _PERSONA_NOT_FOUND)
    return updated


@chats_router.post("", status_code = 201)
def create_character_chat(payload: CharacterChatCreate):
    if payload.projectId and studio_db.get_chat_project(payload.projectId) is None:
        raise HTTPException(status_code = 400, detail = "Project not found")
    try:
        created = chats.create_character_chat(
            character_ids = payload.characterIds,
            persona_id = payload.personaId,
            user_name = payload.userName,
            project_id = payload.projectId,
            settings = payload.settings.model_dump(exclude_none = True) if payload.settings else None,
            greetings = payload.greetings,
            reasoning_levels = payload.reasoningLevels,
            search_opens_links = payload.searchOpensLinks,
            temporary = payload.temporary,
        )
    except db.PersonaNotFound:
        raise HTTPException(status_code = 400, detail = _PERSONA_NOT_FOUND) from None
    except db.CharacterNotFound:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND) from None
    except db.CharacterLimitReached as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    if payload.temporary:
        return created
    return {**created, "scene": db.get_chat_scene(created["threadId"])}


@chats_router.get("/{thread_id}")
def get_chat_scene(thread_id: str):
    """204 when the chat has no scene (or isn't saved yet), so the client can probe any chat quietly."""
    scene = db.get_chat_scene(thread_id)
    return scene if scene is not None else Response(status_code = 204)


@chats_router.put("/{thread_id}")
def update_chat_scene(thread_id: str, payload: SceneUpdate):
    try:
        scene = db.update_chat_scene(
            thread_id,
            add = payload.add,
            remove = payload.remove,
            mute = payload.mute,
            persona_id = payload.personaId,
            persona_set = "personaId" in payload.model_fields_set,
            settings = payload.settings.model_dump(exclude_unset = True)
            if payload.settings is not None
            else None,
        )
    except db.PersonaNotFound:
        raise HTTPException(status_code = 400, detail = _PERSONA_NOT_FOUND) from None
    except db.CharacterNotFound:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND) from None
    except (db.CharacterLimitReached, db.CastAllMuted) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    if scene is None:
        raise HTTPException(status_code = 404, detail = "Chat not found")
    return scene
