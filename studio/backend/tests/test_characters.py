# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Character cards (V1, V2, V3 as PNG, JSON and CHARX), the character routes, storage and character chats."""

import base64
import io
import json
import time
import shutil
import struct
import uuid
import zipfile
import zlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageFile

from auth.authentication import get_current_subject
from core.characters import cards, chats
from routes.characters import chats_router, personas_router, router
from storage import characters_db as db
from storage import studio_db
from utils.paths.storage_roots import account_path


def _png(color = (200, 80, 40), size = (40, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format = "PNG")
    return buffer.getvalue()


def _chunk(kind: bytes, body: bytes) -> bytes:
    return (
        struct.pack(">I", len(body))
        + kind
        + body
        + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    )


def _with_text(
    png: bytes,
    key: str,
    card: dict,
    kind: bytes = b"tEXt",
) -> bytes:
    payload = base64.b64encode(json.dumps(card).encode())
    if kind == b"tEXt":
        body = key.encode() + b"\x00" + payload
    elif kind == b"zTXt":
        body = key.encode() + b"\x00\x00" + zlib.compress(payload)
    else:
        body = key.encode() + b"\x00\x00\x00\x00\x00" + payload
    iend = png.rindex(b"IEND") - 4
    return png[:iend] + _chunk(kind, body) + png[iend:]


V2 = {
    "spec": "chara_card_v2",
    "spec_version": "2.0",
    "data": {
        "name": "Mira",
        "description": "{{char}} tends the greenhouse.",
        "personality": "patient",
        "scenario": "A greenhouse at dusk.",
        "first_mes": "Hello {{user}}, mind the ferns.",
        "mes_example": "<START>\n{{user}}: Hi\n{{char}}: Hello.",
        "creator_notes": "Gentle.",
        "system_prompt": "",
        "post_history_instructions": "",
        "alternate_greetings": ["Oh, a visitor.", "  "],
        "tags": ["fantasy", "cozy", "fantasy"],
        "creator": "someone",
        "character_version": "1.2",
        "extensions": {"talkativeness": "0.8", "fav": True, "custom_tool": {"keep": 1}},
        "character_book": {
            "entries": [
                {
                    "keys": ["fern"],
                    "content": "Ferns are sacred.",
                    "enabled": True,
                    "insertion_order": 5,
                }
            ]
        },
        "unknown_v2_field": "survives",
    },
}


def test_reads_a_v2_png_card():
    parsed = cards.parse_card_file(_with_text(_png(), "chara", V2), "mira.png")
    assert parsed.source_format == "png"
    assert parsed.spec == "chara_card_v2"
    fields = parsed.fields
    assert fields["name"] == "Mira"
    assert fields["alternate_greetings"] == ["Oh, a visitor."]
    assert fields["tags"] == ["fantasy", "cozy"]
    assert fields["talkativeness"] == 0.8
    assert fields["favorite"] is True
    assert fields["character_book"]["entries"][0]["keys"] == ["fern"]
    assert fields["character_book"]["entries"][0]["position"] == "before_char"
    # The stored portrait drops the card chunk.
    assert b"chara" not in parsed.avatar
    assert parsed.avatar_type == "image/png"


@pytest.mark.parametrize("kind", [b"tEXt", b"zTXt", b"iTXt"])
def test_reads_every_png_text_chunk_kind(kind):
    parsed = cards.parse_card_file(_with_text(_png(), "chara", V2, kind), "x.png")
    assert parsed.fields["name"] == "Mira"


@pytest.mark.parametrize("kind", [b"zTXt", b"iTXt"])
def test_compressed_card_text_is_inflated_only_up_to_the_card_limit(monkeypatch, kind):
    monkeypatch.setattr(cards, "MAX_CARD_BYTES", 4096)
    big = {**V2, "data": {**V2["data"], "description": "x" * 20_000}}
    payload = base64.b64encode(json.dumps(big).encode())
    flags = b"\x00" if kind == b"zTXt" else b"\x01\x00\x00\x00"
    body = b"chara\x00" + flags + zlib.compress(payload)
    png = _png()
    iend = png.rindex(b"IEND") - 4
    assert cards.read_png_card(png[:iend] + _chunk(kind, body) + png[iend:])[0] is None


def test_prefers_the_v3_chunk_over_v2():
    v3 = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {**V2["data"], "name": "Mira V3", "group_only_greetings": []},
    }
    png = _with_text(_with_text(_png(), "chara", V2), "ccv3", v3)
    parsed = cards.parse_card_file(png, "x.png")
    assert parsed.fields["name"] == "Mira V3"
    assert parsed.spec == "chara_card_v3"
    # Carrying both is how V3 cards are written, so it is not worth a note on import.
    assert parsed.warnings == []


def test_reads_a_v1_json_card():
    v1 = {
        "name": "Old",
        "description": "d",
        "personality": "p",
        "scenario": "s",
        "first_mes": "hi",
        "mes_example": "",
    }
    parsed = cards.parse_card_file(json.dumps(v1).encode(), "old.json")
    assert parsed.spec == "chara_card_v1"
    assert parsed.fields["first_mes"] == "hi"
    assert parsed.avatar is None


def test_reads_a_charx_archive_with_its_icon():
    v3 = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {
            **V2["data"],
            "assets": [
                {
                    "type": "icon",
                    "uri": "embeded://assets/icon/images/main.png",
                    "name": "main",
                    "ext": "png",
                }
            ],
        },
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("card.json", json.dumps(v3))
        archive.writestr("assets/icon/images/main.png", _png((1, 2, 3)))
    parsed = cards.parse_card_file(buffer.getvalue(), "mira.charx")
    assert parsed.source_format == "charx"
    assert parsed.avatar_type == "image/png"


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "empty"),
        (b"not a card", "not a PNG"),
        (_png(), "no character card"),
        (json.dumps({"description": "nameless"}).encode(), "no name"),
        (
            json.dumps({"name": "ChatML", "story_string": "{{system}}"}).encode(),
            "not a character card",
        ),
    ],
)
def test_rejects_files_that_are_not_cards(data, message):
    with pytest.raises(cards.CardError, match = message):
        cards.parse_card_file(data, "x")


def test_export_png_round_trips_unknown_fields_and_carries_both_chunks():
    parsed = cards.parse_card_file(_with_text(_png(), "chara", V2), "mira.png")
    character = {
        "name": "Mira (edited)",
        "description": parsed.fields["description"],
        "firstMes": parsed.fields["first_mes"],
        "alternateGreetings": parsed.fields["alternate_greetings"],
        "tags": ["cozy"],
        "talkativeness": 0.3,
        "favorite": False,
        "extensions": parsed.fields["extensions"],
        "characterBook": parsed.fields["character_book"],
        "card": parsed.card,
    }
    exported = cards.export_png(character, parsed.avatar)
    card, chunks = cards.read_png_card(exported)
    assert chunks == ["ccv3", "chara"]
    assert card["spec"] == "chara_card_v3"
    assert card["data"]["name"] == "Mira (edited)"
    assert card["data"]["unknown_v2_field"] == "survives"
    assert card["data"]["extensions"]["custom_tool"] == {"keep": 1}
    assert card["data"]["extensions"]["talkativeness"] == 0.3
    v2 = cards.build_card_v2(character)
    assert v2["spec"] == "chara_card_v2" and "group_only_greetings" not in v2["data"]
    reparsed = cards.parse_card_file(exported, "again.png")
    assert reparsed.fields["name"] == "Mira (edited)"


def test_export_carries_an_edited_lorebook_placement_into_the_entry_extensions():
    entry = {"keys": ["k"], "content": "c", "extensions": {"position": 4, "depth": 4, "keep": 1}}
    card = {**V2, "data": {**V2["data"], "character_book": {"entries": [entry]}}}
    parsed = cards.parse_card_file(json.dumps(card).encode(), "mira.json")
    book = parsed.fields["character_book"]
    assert book["entries"][0]["position"] == "at_depth"
    book["entries"][0].update(position = "after_char", depth = 0)
    character = {"name": "Mira", "characterBook": book, "card": parsed.card}
    exported = cards.build_card_v3(character)
    ext = exported["data"]["character_book"]["entries"][0]["extensions"]
    assert ext == {"position": 1, "depth": 0, "keep": 1}
    again = cards.parse_card_file(json.dumps(exported).encode(), "again.json")
    assert again.fields["character_book"]["entries"][0]["position"] == "after_char"
    assert book["entries"][0]["extensions"]["position"] == 4


def test_export_converts_a_missing_or_jpeg_portrait_to_png():
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format = "JPEG")
    for avatar in (None, buffer.getvalue()):
        exported = cards.export_png({"name": "X"}, avatar)
        assert exported.startswith(cards.PNG_SIGNATURE)
        assert cards.read_png_card(exported)[0]["data"]["name"] == "X"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    app = FastAPI()
    # Same order as main.py.
    app.include_router(personas_router, prefix = "/api/characters/personas")
    app.include_router(chats_router, prefix = "/api/characters/chats")
    app.include_router(router, prefix = "/api/characters")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    with TestClient(app) as test_client:
        yield test_client


def _import(
    client,
    data: bytes,
    name: str = "card.png",
):
    return client.post(f"/api/characters/import?filename={name}", content = data)


def test_import_list_edit_export_and_delete(client):
    response = _import(client, _with_text(_png(), "chara", V2))
    assert response.status_code == 201, response.text
    body = response.json()
    character = body["character"]
    assert body["format"] == "png" and character["hasAvatar"] is True
    assert "card" not in character and character["cardSpec"] == "chara_card_v2"
    character_id = character["id"]

    listed = client.get("/api/characters").json()["characters"]
    assert [c["id"] for c in listed if "Starter" not in c["tags"] and not c["assistant"]] == [
        character_id
    ]

    patched = client.patch(
        f"/api/characters/{character_id}", json = {"name": "Mira II", "clear": ["characterBook"]}
    )
    assert patched.status_code == 200
    assert patched.json()["name"] == "Mira II" and patched.json()["characterBook"] is None

    avatar = client.get(f"/api/characters/{character_id}/avatar")
    assert avatar.status_code == 200 and avatar.headers["content-type"] == "image/png"

    exported = client.get(f"/api/characters/{character_id}/export?format=json")
    assert exported.status_code == 200
    assert exported.json()["data"]["name"] == "Mira II"
    assert exported.json()["data"]["unknown_v2_field"] == "survives"
    assert "Mira%20II.json" in exported.headers["content-disposition"]

    png = client.get(f"/api/characters/{character_id}/export?format=png")
    assert cards.read_png_card(png.content)[0]["data"]["name"] == "Mira II"

    copy = client.post(f"/api/characters/{character_id}/duplicate")
    assert (
        copy.status_code == 201
        and copy.json()["name"] == "Mira II (copy)"
        and copy.json()["hasAvatar"]
    )

    assert client.delete(f"/api/characters/{character_id}").status_code == 204
    assert client.get(f"/api/characters/{character_id}").status_code == 404
    assert client.get(f"/api/characters/{character_id}/avatar").status_code == 404


def test_import_rejects_a_plain_image(client):
    response = _import(client, _png())
    assert response.status_code == 400
    assert "no character card" in response.json()["detail"]


def test_replace_from_card_keeps_identity_favorite_and_picture(client):
    original = _import(client, _with_text(_png(), "chara", V2)).json()["character"]
    character_id = original["id"]
    client.patch(f"/api/characters/{character_id}", json = {"favorite": False})
    newer = json.loads(json.dumps(V2))
    newer["data"].update(
        {"name": "Mira Reborn", "description": "New description.", "unknown_v2_field": "newer"}
    )
    newer["data"].pop("character_book", None)

    replaced = client.post(
        f"/api/characters/{character_id}/replace?filename=mira.json",
        content = json.dumps(newer).encode(),
    )
    assert replaced.status_code == 200, replaced.text
    character = replaced.json()["character"]
    assert character["id"] == character_id and character["name"] == "Mira Reborn"
    assert character["description"] == "New description." and character["characterBook"] is None
    # A JSON card has no picture, so the imported one stays; the card says fav but the user unset it.
    assert character["favorite"] is False and character["avatarRev"] == original["avatarRev"]
    exported = client.get(f"/api/characters/{character_id}/export?format=json").json()
    assert exported["data"]["unknown_v2_field"] == "newer"

    repictured = client.post(
        f"/api/characters/{character_id}/replace?filename=mira.png",
        content = _with_text(_png((10, 200, 90)), "chara", newer),
    ).json()["character"]
    assert repictured["avatarRev"] == original["avatarRev"] + 1

    assert (
        client.post(
            f"/api/characters/{character_id}/replace?filename=x.png", content = _png()
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/characters/missing/replace?filename=x.json", content = json.dumps(newer).encode()
        ).status_code
        == 404
    )


def test_a_book_without_limits_keeps_them_unset_so_settings_defaults_apply(client):
    character = _import(client, json.dumps(V2).encode(), "mira.json").json()["character"]
    book = character["characterBook"]
    assert book["scan_depth"] == 0 and book["token_budget"] == 0
    exported = client.get(f"/api/characters/{character['id']}/export?format=json").json()
    assert "scan_depth" not in exported["data"]["character_book"]
    assert "token_budget" not in exported["data"]["character_book"]

    own = json.loads(json.dumps(V2))
    own["data"]["character_book"].update({"scan_depth": 7, "token_budget": 500})
    kept = _import(client, json.dumps(own).encode(), "own.json").json()["character"][
        "characterBook"
    ]
    assert kept["scan_depth"] == 7 and kept["token_budget"] == 500


def test_voice_is_kept_in_extensions_survives_replace_and_never_exports(client):
    character = _import(client, _with_text(_png(), "chara", V2)).json()["character"]
    character_id = character["id"]
    assert character["voice"] is None

    voice = {
        "engine": "studio",
        "studioModel": "audio-cpp/audio.cpp-gguf/Piper-TTS-GGUF",
        "studioVoiceId": "v123",
        "systemVoiceURI": "com.apple.voice.Ava",
        "rate": 1.25,
    }
    patched = client.patch(f"/api/characters/{character_id}", json = {"voice": voice}).json()
    assert patched["voice"] == voice
    assert patched["extensions"]["custom_tool"] == {"keep": 1}
    for bad in ({"rate": 9}, {"engine": "cloud"}):
        assert (
            client.patch(f"/api/characters/{character_id}", json = {"voice": bad}).status_code == 422
        )

    newer = json.loads(json.dumps(V2))
    newer["data"]["extensions"]["unsloth_voice"] = {"studioVoiceId": "from-card"}
    replaced = client.post(
        f"/api/characters/{character_id}/replace?filename=m.json",
        content = json.dumps(newer).encode(),
    ).json()["character"]
    assert replaced["voice"] == voice

    exported = client.get(f"/api/characters/{character_id}/export?format=json").json()
    assert "unsloth_voice" not in exported["data"]["extensions"]
    imported = _import(client, json.dumps(newer).encode(), "m.json").json()["character"]
    assert imported["voice"] is None

    cleared = client.patch(f"/api/characters/{character_id}", json = {"clear": ["voice"]}).json()
    assert cleared["voice"] is None and cleared["extensions"]["custom_tool"] == {"keep": 1}
    created = client.post(
        "/api/characters",
        json = {"name": "Vox", "firstMes": "Hi.", "voice": {"providerVoice": "nova"}},
    ).json()
    assert created["voice"] == {"providerVoice": "nova"}
    own = {
        "engine": "custom",
        "providerId": "macbook",
        "providerModel": "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
        "providerVoice": "v1",
        "providerInstructions": "Warm and slow.",
    }
    patched = client.patch(f"/api/characters/{created['id']}", json = {"voice": own}).json()
    assert patched["voice"] == own
    too_long = {"providerInstructions": "x" * 2001}
    rejected = client.patch(f"/api/characters/{created['id']}", json = {"voice": too_long})
    assert rejected.status_code == 422


def test_model_is_kept_in_extensions_and_never_exports(client):
    character = _import(client, _with_text(_png(), "chara", V2)).json()["character"]
    character_id = character["id"]
    model = {"id": "unsloth/Qwen3-0.6B-GGUF", "variant": "Q4_K_M"}
    patched = client.patch(f"/api/characters/{character_id}", json = {"model": model}).json()
    assert patched["model"] == model

    exported = client.get(f"/api/characters/{character_id}/export?format=json").json()
    assert "unsloth_model" not in exported["data"]["extensions"]
    newer = json.loads(json.dumps(V2))
    newer["data"]["extensions"]["unsloth_model"] = {"id": "from-card"}
    imported = _import(client, json.dumps(newer).encode(), "m.json").json()["character"]
    assert imported["model"] is None


def test_create_validates_and_uploads_a_portrait(client):
    assert client.post("/api/characters", json = {"name": "  "}).status_code == 422
    created = client.post("/api/characters", json = {"name": "Rowan", "firstMes": "Yo."}).json()
    assert created["hasAvatar"] is False
    bad = client.put(f"/api/characters/{created['id']}/avatar", content = b"nope")
    assert bad.status_code == 400
    good = client.put(f"/api/characters/{created['id']}/avatar", content = _png())
    assert good.json()["hasAvatar"] is True and good.json()["avatarRev"] == 1
    cleared = client.delete(f"/api/characters/{created['id']}/avatar")
    assert cleared.json()["hasAvatar"] is False


def test_personas_keep_exactly_one_default(client):
    first = client.post("/api/characters/personas", json = {"name": "Alex"}).json()
    assert first["isDefault"] is True
    second = client.post("/api/characters/personas", json = {"name": "Sam", "isDefault": True}).json()
    personas = {p["id"]: p for p in client.get("/api/characters/personas").json()["personas"]}
    assert personas[second["id"]]["isDefault"] and not personas[first["id"]]["isDefault"]
    assert client.delete(f"/api/characters/personas/{second['id']}").status_code == 204
    assert client.get("/api/characters/personas").json()["personas"][0]["isDefault"] is True
    missing = client.patch(f"/api/characters/personas/{second['id']}", json = {"isDefault": True})
    assert missing.status_code == 404
    assert client.get("/api/characters/personas").json()["personas"][0]["isDefault"] is True


def test_use_as_persona_keeps_one_persona_per_character_and_makes_it_the_default(client):
    def use(character_id, name, description):
        body = {"name": name, "description": description, "isDefault": True}
        body["characterId"] = character_id
        return client.post("/api/characters/personas", json = body).json()

    def listed():
        personas = client.get("/api/characters/personas").json()["personas"]
        return [(p["id"], p["name"], p["description"], p["isDefault"]) for p in personas]

    own = client.post(
        "/api/characters/personas", json = {"name": "Alex", "description": "Mine"}
    ).json()
    first = use("a", "Alex", "1.7m")
    assert listed() == [
        (first["id"], "Alex", "1.7m", True),
        (own["id"], "Alex", "Mine", False),
    ], "a persona the user wrote under the same name is left alone"

    other = use("b", "Sam", "")
    assert listed()[0] == (other["id"], "Sam", "", True)
    assert use("a", "Alexa", "1.85m")["id"] == first["id"]
    assert listed() == [
        (first["id"], "Alexa", "1.85m", True),
        (own["id"], "Alex", "Mine", False),
        (other["id"], "Sam", "", False),
    ]


def test_personas_from_before_the_character_link_are_never_taken_over(client):
    old = db.create_persona("Alex")
    with studio_db.get_connection() as conn:
        conn.execute("ALTER TABLE personas DROP COLUMN character_id")
        conn.commit()
    studio_db.reset_schema_state_for_tests()
    body = {"name": "Alex", "isDefault": True, "characterId": "a"}
    made = client.post("/api/characters/personas", json = body).json()
    again = client.post("/api/characters/personas", json = {**body, "description": "1.9m"}).json()
    assert again["id"] == made["id"] != old["id"]
    personas = {p["id"]: (p["description"], p["isDefault"]) for p in db.list_personas()}
    assert personas == {old["id"]: ("", False), made["id"]: ("1.9m", True)}


def test_deleting_a_persona_moves_its_chats_to_the_default(client):
    character = _import(client, _with_text(_png(), "chara", V2)).json()["character"]

    def chat(persona_id):
        body = {"characterIds": [character["id"]], "personaId": persona_id}
        return client.post("/api/characters/chats", json = body).json()["threadId"]

    def persona_of(thread_id):
        return client.get(f"/api/characters/chats/{thread_id}").json()["personaId"]

    as_account = chat(None)
    alex = client.post("/api/characters/personas", json = {"name": "Alex"}).json()
    sam = client.post("/api/characters/personas", json = {"name": "Sam"}).json()
    as_alex, as_sam = chat(alex["id"]), chat(sam["id"])

    assert client.delete(f"/api/characters/personas/{sam['id']}").status_code == 204
    assert (
        persona_of(as_sam) == alex["id"]
    ), "a chat that spoke as a deleted persona takes the default"
    assert persona_of(as_account) is None, "a chat saved as the account is left alone"

    assert client.delete(f"/api/characters/personas/{alex['id']}").status_code == 204
    assert persona_of(as_alex) is None and persona_of(as_sam) is None


def _messages(thread_id: str) -> list[dict]:
    return studio_db.list_chat_messages(thread_id)


def test_a_one_on_one_chat_opens_with_its_greetings_as_siblings(client):
    character = _import(client, _with_text(_png(), "chara", V2)).json()["character"]
    persona = client.post("/api/characters/personas", json = {"name": "Alex"}).json()
    created = client.post(
        "/api/characters/chats",
        json = {"characterIds": [character["id"]], "personaId": persona["id"]},
    )
    assert created.status_code == 201, created.text
    body = created.json()
    thread_id = body["threadId"]
    messages = _messages(thread_id)
    opening = [m for m in messages if m["role"] == "user"]
    assert len(opening) == 1 and opening[0]["metadata"]["roleplay"] == {"kind": "opening"}
    greetings = [m for m in messages if m["role"] == "assistant"]
    assert {m["parentId"] for m in greetings} == {opening[0]["id"]}
    texts = {m["content"][0]["text"] for m in greetings}
    assert texts == {"Hello Alex, mind the ferns.", "Oh, a visitor."}
    # The main greeting is the newest row, so a chat with no saved branch opens on it.
    newest = max(messages, key = lambda m: m["createdAt"])
    assert newest["content"][0]["text"] == "Hello Alex, mind the ferns."
    assert body["greetingIds"] == [newest["id"]] and body["headId"] == newest["id"]

    thread = studio_db.get_chat_thread(thread_id)
    assert thread["title"] == "Mira"
    assert thread["settings"]["toolsEnabled"] is False

    scene = client.get(f"/api/characters/chats/{thread_id}").json()
    assert scene["personaId"] == persona["id"]
    assert scene["cast"] == [{"characterId": character["id"], "position": 0, "muted": False}]
    assert client.get("/api/characters/chat-index").json()["chats"] == {
        thread_id: [character["id"]]
    }
    chats = client.get(f"/api/characters/{character['id']}/chats").json()["chats"]
    assert [c["threadId"] for c in chats] == [thread_id]
    assert client.get(f"/api/characters/{character['id']}").json()["lastChatAt"] is not None


def test_a_temporary_chat_opens_like_a_saved_one_and_stores_nothing(client):
    ids = [
        client.post(
            "/api/characters", json = {"name": name, "firstMes": f"{name} here, {{{{user}}}}."}
        ).json()["id"]
        for name in ("Ann", "Bo")
    ]
    body = {"characterIds": ids, "userName": "Pat", "settings": {"view": "stage"}}
    before = client.get("/api/characters").json()

    def shape(messages):
        order = {m["id"]: i for i, m in enumerate(messages)}
        return [
            (m["role"], m["content"], m["metadata"], order.get(m["parentId"])) for m in messages
        ]

    temporary = client.post("/api/characters/chats", json = {**body, "temporary": True})
    assert temporary.status_code == 201, temporary.text
    temporary = temporary.json()
    assert studio_db.get_chat_thread(temporary["threadId"]) is None
    assert client.get(f"/api/characters/chats/{temporary['threadId']}").status_code == 204
    assert client.get("/api/characters/chat-index").json()["chats"] == {}
    assert client.get("/api/characters").json() == before

    saved = client.post("/api/characters/chats", json = body).json()
    stored = sorted(_messages(saved["threadId"]), key = lambda m: m["createdAt"])
    assert shape(temporary["messages"]) == shape(stored)
    assert temporary["headId"] == temporary["messages"][-1]["id"]
    assert {**temporary["scene"], "threadId": None} == {**saved["scene"], "threadId": None}
    settings = studio_db.get_chat_thread(saved["threadId"])["settings"]
    assert temporary["chatSettings"] == settings


def test_saving_a_temporary_chat_keeps_its_cast_and_scene_and_can_be_retried(client):
    ids = [client.post("/api/characters", json = {"name": n}).json()["id"] for n in ("Ann", "Bo")]
    now = studio_db.now_ms()
    studio_db.upsert_chat_thread(
        {"id": "kept", "title": "Ann & Bo", "modelType": "base", "createdAt": now, "updatedAt": now}
    )
    patch = {
        "add": ids,
        "mute": {ids[0]: False, ids[1]: True},
        "personaId": None,
        "settings": {"scenario": "A train.", "authorsNote": {"text": "Brief.", "depth": 2}},
    }
    first = client.put("/api/characters/chats/kept", json = patch)
    assert first.status_code == 200, first.text
    assert [(m["characterId"], m["muted"]) for m in first.json()["cast"]] == [
        (ids[0], False),
        (ids[1], True),
    ]
    assert first.json()["settings"] == patch["settings"]
    assert client.put("/api/characters/chats/kept", json = patch).json() == first.json()
    edited = {"remove": ids, "settings": {"scenario": None, "authorsNote": None}}
    for cast in (ids[::-1], ids[1:]):
        retried = client.put("/api/characters/chats/kept", json = {"add": cast, **edited}).json()
        assert [m["characterId"] for m in retried["cast"]] == cast and retried["settings"] == {}


def test_a_chat_stores_the_greetings_the_client_resolved(client):
    character = client.post(
        "/api/characters",
        json = {
            "name": "Bo",
            "firstMes": "{{random::Hi::Yo}} {{user}}",
            "alternateGreetings": ["{{// x}}"],
        },
    ).json()

    def opening(greetings):
        body = {"characterIds": [character["id"]], "userName": "Pat", "greetings": greetings}
        created = client.post("/api/characters/chats", json = body)
        assert created.status_code == 201, created.text
        rows = _messages(created.json()["threadId"])
        return sorted(m["content"][0]["text"] for m in rows if m["role"] == "assistant")

    assert opening({character["id"]: ["Yo Pat", ""]}) == ["Yo Pat"]
    # A list that no longer matches the card falls back to the names only.
    assert opening({character["id"]: ["stale"]}) == ["{{// x}}", "{{random::Hi::Yo}} Pat"]


def test_a_group_chat_chains_each_members_greeting_through_a_turn_marker(client):
    a = client.post("/api/characters", json = {"name": "Ann", "firstMes": "Hi from {{char}}."}).json()
    b = client.post(
        "/api/characters",
        json = {"name": "Bo", "firstMes": "Bo here.", "alternateGreetings": ["Bo again."]},
    ).json()
    c = client.post("/api/characters", json = {"name": "Cy"}).json()
    body = client.post(
        "/api/characters/chats",
        json = {"characterIds": [a["id"], b["id"], c["id"]], "userName": "Pat"},
    ).json()
    messages = {m["id"]: m for m in _messages(body["threadId"])}
    head = messages[body["headId"]]
    path = []
    node = head
    while node:
        path.append(node)
        node = messages.get(node["parentId"]) if node["parentId"] else None
    path.reverse()
    kinds = [(m["role"], m["metadata"]["roleplay"]["kind"]) for m in path]
    # Cy has no greeting, so the chain ends at Cy's marker.
    assert kinds == [
        ("user", "opening"),
        ("assistant", "reply"),
        ("user", "turn"),
        ("assistant", "reply"),
        ("user", "turn"),
    ]
    assert path[1]["content"][0]["text"] == "Hi from Ann."
    assert path[2]["metadata"]["roleplay"]["speakerId"] == b["id"]
    assert path[3]["content"][0]["text"] == "Bo here."
    assert studio_db.get_chat_thread(body["threadId"])["title"] == "Ann, Bo & Cy"


def test_a_swiped_group_greeting_keeps_the_members_after_it(client):
    a = client.post(
        "/api/characters",
        json = {"name": "Ann", "firstMes": "Ann here.", "alternateGreetings": ["Ann again."]},
    ).json()
    b = client.post(
        "/api/characters",
        json = {"name": "Bo", "firstMes": "Bo here.", "alternateGreetings": ["Bo again."]},
    ).json()
    body = client.post(
        "/api/characters/chats", json = {"characterIds": [a["id"], b["id"]], "userName": "Pat"}
    ).json()
    messages = _messages(body["threadId"])
    by_id = {m["id"]: m for m in messages}

    def texts_below(message_id):
        return [m["content"][0]["text"] for m in messages if m["parentId"] == message_id]

    alternate = next(m for m in messages if m["content"][0]["text"] == "Ann again.")
    (marker,) = [m for m in messages if m["parentId"] == alternate["id"]]
    assert marker["metadata"]["roleplay"] == {"kind": "turn", "speakerId": b["id"]}
    assert texts_below(marker["id"]) == ["Bo here."]
    # The main path still opens the chat, and only it carries Bo's alternates.
    head = by_id[body["headId"]]
    assert head["content"][0]["text"] == "Bo here."
    assert sorted(texts_below(head["parentId"])) == ["Bo again.", "Bo here."]
    assert max(messages, key = lambda m: m["createdAt"])["id"] == body["headId"]


def test_scene_updates_cast_persona_and_settings(client):
    a = client.post("/api/characters", json = {"name": "Ann"}).json()
    b = client.post("/api/characters", json = {"name": "Bo"}).json()
    thread_id = client.post("/api/characters/chats", json = {"characterIds": [a["id"]]}).json()[
        "threadId"
    ]
    updated = client.put(
        f"/api/characters/chats/{thread_id}",
        json = {
            "add": [b["id"]],
            "mute": {a["id"]: True},
            "settings": {
                "replyOrder": "list",
                "authorsNote": {"text": "Keep it short.", "depth": 2},
                "view": "novel",
            },
        },
    )
    assert updated.status_code == 200, updated.text
    scene = updated.json()
    assert [m["characterId"] for m in scene["cast"]] == [a["id"], b["id"]]
    assert scene["cast"][0]["muted"] is True
    assert scene["settings"]["authorsNote"] == {"text": "Keep it short.", "depth": 2}
    assert scene["settings"]["view"] == "novel"
    assert client.get(f"/api/characters/chats/{thread_id}").json()["settings"]["view"] == "novel"
    assert (
        client.put(f"/api/characters/chats/{thread_id}", json = {"add": ["missing"]}).status_code
        == 404
    )
    assert (
        client.put(f"/api/characters/chats/{thread_id}", json = {"personaId": "missing"}).status_code
        == 400
    )
    assert (
        client.put(
            f"/api/characters/chats/{thread_id}", json = {"settings": {"replyOrder": "random"}}
        ).status_code
        == 422
    )
    assert (
        client.put(
            f"/api/characters/chats/{thread_id}", json = {"settings": {"view": "theater"}}
        ).status_code
        == 422
    )
    assert client.put("/api/characters/chats/nope", json = {"settings": {}}).status_code == 404
    assert client.get("/api/characters/chats/nope").status_code == 204


def test_an_ordinary_chat_has_no_scene(client):
    studio_db.upsert_chat_thread({"id": "plain", "modelType": "base", "createdAt": 1})
    assert client.get("/api/characters/chats/plain").status_code == 204


def test_a_scene_edit_on_an_ordinary_chat_is_refused(client):
    studio_db.upsert_chat_thread({"id": "plain", "modelType": "base", "createdAt": 1})
    response = client.put("/api/characters/chats/plain", json = {"settings": {"view": "novel"}})
    assert response.status_code == 404
    assert client.get("/api/characters/chats/plain").status_code == 204
    assert client.get("/api/characters/chat-index").json()["chats"] == {}


def test_a_card_past_the_tag_and_greeting_limits_says_what_it_dropped(client):
    extra = cards.MAX_TAGS + 5
    card = {
        **V2,
        "data": {
            **V2["data"],
            "tags": [f"t{i}" for i in range(extra)],
            "alternate_greetings": [f"Hi {i}." for i in range(cards.MAX_GREETINGS + 5)],
        },
    }
    body = _import(client, json.dumps(card).encode(), "many.json").json()
    assert len(body["character"]["tags"]) == cards.MAX_TAGS
    assert len(body["character"]["alternateGreetings"]) == cards.MAX_GREETINGS
    warnings = " ".join(body["warnings"]).lower()
    assert "tag" in warnings and "greeting" in warnings


def test_deleting_a_character_keeps_its_chats_and_deleting_a_chat_drops_its_scene(client):
    a = client.post("/api/characters", json = {"name": "Ann", "firstMes": "Hi."}).json()
    thread_id = client.post("/api/characters/chats", json = {"characterIds": [a["id"]]}).json()[
        "threadId"
    ]
    assert client.delete(f"/api/characters/{a['id']}").status_code == 204
    assert studio_db.get_chat_thread(thread_id) is not None
    assert client.get("/api/characters/chat-index").json()["chats"] == {thread_id: []}
    studio_db.delete_chat_threads([thread_id])
    assert client.get("/api/characters/chat-index").json()["chats"] == {}
    assert db.get_chat_scene(thread_id) is None


def test_a_chat_needs_known_characters(client):
    assert client.post("/api/characters/chats", json = {"characterIds": ["nope"]}).status_code == 404
    assert client.post("/api/characters/chats", json = {"characterIds": []}).status_code == 422


def test_fill_names_handles_both_macro_spellings():
    assert (
        chats.fill_names("{{char}} & <USER> & {{ User }}", "Ann", "Pat\\1")
        == "Ann & Pat\\1 & Pat\\1"
    )
    assert chats.fill_names("<CHAR> waves at <char>", "Ann", "Pat") == "Ann waves at Ann"


def test_malformed_cards_are_read_or_refused_cleanly():
    nan_card = b'{"name": "Nan", "extensions": {"x": NaN, "talkativeness": Infinity}, "alternate_greetings": "Hi there"}'
    parsed = cards.parse_card_file(nan_card, "nan.json")
    assert parsed.fields["extensions"]["x"] is None
    assert parsed.fields["talkativeness"] == 0.5
    assert parsed.fields["alternate_greetings"] == ["Hi there"]
    json.dumps(parsed.card, allow_nan = False)
    odd = {
        "name": "Odd",
        "alternate_greetings": 5,
        "character_book": {
            "entries": [{"keys": ["a"], "content": "b", "extensions": {"selectiveLogic": [1]}}]
        },
    }
    fields = cards.parse_card_file(json.dumps(odd).encode(), "odd.json").fields
    assert fields["alternate_greetings"] == []
    assert fields["character_book"]["entries"][0]["selective_logic"] == "and_any"
    with pytest.raises(cards.CardError):
        cards.parse_card_file(b"PK\x03\x04garbage", "broken.charx")


def test_a_named_lorebook_is_refused_not_imported_as_a_character():
    for entries in (
        {"0": {"uid": 0, "key": ["Gull Rock"], "content": "A lighthouse."}},
        [{"keys": ["a"], "content": "b"}],
    ):
        book = {"name": "Saltmere Harbor", "entries": entries}
        with pytest.raises(cards.CardError, match = "lorebook"):
            cards.parse_card_file(json.dumps(book).encode(), "harbor-lore.json")
    # A V1 card keeps importing even with a stray top-level entries key.
    card = {"name": "Vee", "description": "A card.", "entries": []}
    assert cards.parse_card_file(json.dumps(card).encode(), "vee.json").fields["name"] == "Vee"


def test_export_survives_a_damaged_portrait():
    truncated = _png()[:-12]  # no IEND
    exported = cards.export_png({"name": "Cut"}, truncated)
    assert cards.read_png_card(exported)[0]["data"]["name"] == "Cut"


@pytest.mark.parametrize("value", [b"NaN", b"1e309", b"-1e400"])
def test_a_non_finite_card_imports_and_the_library_still_lists(client, value):
    response = client.post(
        "/api/characters/import?filename=nan.json",
        content = b'{"name": "Nan", "description": "d", "extensions": {"x": '
        + value
        + b', "y": 1.5}}',
    )
    assert response.status_code == 201
    assert response.json()["character"]["extensions"] == {"x": None, "y": 1.5}
    assert client.get("/api/characters").status_code == 200


def test_a_fork_keeps_the_cast_and_scene(client):
    a = client.post("/api/characters", json = {"name": "Ann", "firstMes": "Hi."}).json()
    created = client.post(
        "/api/characters/chats",
        json = {"characterIds": [a["id"]], "settings": {"scenario": "A dock."}},
    ).json()
    fork = studio_db.fork_chat_thread(
        created["threadId"], created["headId"], "forked", 5, lambda: uuid.uuid4().hex
    )
    assert fork is not None
    scene = client.get("/api/characters/chats/forked").json()
    assert [m["characterId"] for m in scene["cast"]] == [a["id"]]
    assert scene["settings"] == {"scenario": "A dock."}


def test_starter_characters_arrive_once_with_portraits_and_stay_deleted(client):
    from core.characters.starters import STARTERS

    listed = client.get("/api/characters").json()["characters"]
    starters = [c for c in listed if "Starter" in c["tags"]]
    assert len(starters) == len(STARTERS)
    assert [c["name"] for c in starters] == ["Leo"]
    leo = starters[0]
    assert leo["hasAvatar"] and leo["creator"] == "Unsloth"
    full = client.get(f"/api/characters/{leo['id']}").json()
    assert full["firstMes"] and full["alternateGreetings"]
    assert client.get(f"/api/characters/{leo['id']}/avatar").headers["content-type"] == "image/webp"
    # The tutor replaces the roleplay instructions with its own.
    assert "language tutor" in full["systemPrompt"] and full["postHistoryInstructions"]

    # A second load adds nothing, and a deleted starter does not come back.
    assert client.delete(f"/api/characters/{leo['id']}").status_code == 204
    again = client.get("/api/characters").json()["characters"]
    assert not [c for c in again if "Starter" in c["tags"]]


def test_retired_starters_leave_only_when_never_edited_or_chatted_with(client):
    from storage import characters_db

    def seed_old(starter, name):
        fields = {"name": name, "creator": "Unsloth", "tags": ["Starter"]}
        return characters_db.create_character(fields, starter_id = starter)

    untouched = seed_old("sloane-mercer", "Sloane Mercer")
    time.sleep(0.005)
    # A customized copy imported with the same name, creator and tag is the user's, not the starter.
    imported = characters_db.create_character(
        {"name": "Sloane Mercer", "creator": "Unsloth", "tags": ["Starter"], "description": "Mine."}
    )
    edited = seed_old("vivienne-hart", "Dr. Vivienne Hart")
    client.patch(f"/api/characters/{edited['id']}", json = {"favorite": True})
    chatted = seed_old("julian-cross", "Julian Cross")
    thread = client.post("/api/characters/chats", json = {"characterIds": [chatted["id"]]})
    # A chat deleted since still counts: the character was used.
    studio_db.delete_chat_threads_with_active_runs([thread.json()["threadId"]])
    assert not db.chat_index()

    listed = {c["id"] for c in client.get("/api/characters").json()["characters"]}
    assert untouched["id"] not in listed
    assert {imported["id"], edited["id"], chatted["id"]} <= listed
    assert characters_db.get_character(untouched["id"]) is None
    assert characters_db.get_character(imported["id"]) is not None

    # Once per account: a card the user makes later under the same name stays.
    later = characters_db.create_character(
        {"name": "Sloane Mercer", "creator": "Unsloth", "tags": ["Starter"]}
    )
    client.get("/api/characters")
    assert characters_db.get_character(later["id"]) is not None


def test_starters_list_in_the_curated_order(client):
    from core.characters.starters import STARTER_DIR, STARTERS

    names = [json.loads((STARTER_DIR / f"{s}.json").read_text())["data"]["name"] for s in STARTERS]
    listed = client.get("/api/characters").json()["characters"]
    assert [c["name"] for c in listed if "Starter" in c["tags"]] == names[::-1]


def test_starter_cards_are_original_and_export_cleanly(client):
    from core.characters.starters import STARTER_DIR, STARTERS

    for starter in STARTERS:
        card = json.loads((STARTER_DIR / f"{starter}.json").read_text())
        data = card["data"]
        assert card["spec"] == "chara_card_v2" and data["creator"] == "Unsloth"
        text = json.dumps(data, ensure_ascii = False)
        assert "\u2014" not in text and "\u2013" not in text
        assert (STARTER_DIR / f"{starter}.webp").read_bytes()[8:12] == b"WEBP"
    character = client.get("/api/characters").json()["characters"][0]
    exported = client.get(f"/api/characters/{character['id']}/export?format=png")
    assert exported.status_code == 200 and exported.content.startswith(b"\x89PNG")


def test_assistant_templates_list_and_add_copies(client):
    from core.characters.assistants import TEMPLATES

    templates = client.get("/api/characters/assistant-templates").json()["templates"]
    assert [t["id"] for t in templates] == list(TEMPLATES)
    assert all(t["name"] and t["category"] and t["summary"] and t["emoji"] for t in templates)
    assert all(t["instructions"] and "greeting" not in t for t in templates)
    added = client.post("/api/characters/assistant-templates/financial-advisor")
    assert added.status_code == 201, added.text
    character = added.json()
    assert character["name"] == "Financial Advisor" and character["tags"] == ["Finance"]
    budget = next(t for t in templates if t["id"] == "financial-advisor")
    assert character["assistant"]["starters"] == budget["starters"]
    chat = client.post("/api/characters/chats", json = {"characterIds": [character["id"]]}).json()
    assert chat["greetingIds"] == []
    second = client.post("/api/characters/assistant-templates/financial-advisor").json()
    assert second["id"] != character["id"]
    assert client.post("/api/characters/assistant-templates/nope").status_code == 404
    researcher = client.post("/api/characters/assistant-templates/research-assistant").json()
    assert researcher["assistant"]["webSearch"] is True
    assert client.post("/api/characters/assistant-templates/..%2Fteacher").status_code == 404


def test_assistant_settings_save_clear_and_travel_with_the_card(client):
    created = client.post(
        "/api/characters",
        json = {
            "name": "Tutor",
            "description": "Explains things.",
            "assistant": {"emoji": "📚", "starters": ["Teach me fractions"]},
            "voice": {"engine": "system", "rate": 1.2},
        },
    ).json()
    assert created["assistant"] == {"emoji": "📚", "starters": ["Teach me fractions"]}
    patched = client.patch(
        f"/api/characters/{created['id']}", json = {"assistant": {"emoji": "", "starters": []}}
    ).json()
    assert patched["assistant"] == {"emoji": "", "starters": []}
    assert patched["voice"] == {"engine": "system", "rate": 1.2}
    patched = client.patch(
        f"/api/characters/{created['id']}",
        json = {"assistant": {"emoji": "🧮", "starters": ["Quiz me"]}},
    ).json()
    exported = client.get(f"/api/characters/{created['id']}/export?format=json").json()
    assert exported["data"]["extensions"]["unsloth_assistant"] == {
        "emoji": "🧮",
        "starters": ["Quiz me"],
    }
    assert "unsloth_voice" not in exported["data"]["extensions"]
    imported = _import(client, json.dumps(exported).encode(), "tutor.json").json()["character"]
    assert imported["assistant"] == {"emoji": "🧮", "starters": ["Quiz me"]}
    cleared = client.patch(f"/api/characters/{created['id']}", json = {"clear": ["assistant"]}).json()
    assert cleared["assistant"] is None and cleared["voice"]
    too_many = client.patch(
        f"/api/characters/{created['id']}", json = {"assistant": {"starters": ["x"] * 9}}
    )
    assert too_many.status_code == 422


def test_an_assistants_chats_share_its_project_folder(client):
    for project in ("home", "other"):
        studio_db.upsert_chat_project(
            {"id": project, "name": project, "createdAt": 1, "updatedAt": 1, "archived": False}
        )

    def start(saved, **extra):
        assistant = {"starters": [], "projectId": saved}
        made = client.post("/api/characters", json = {"name": "A", "assistant": assistant}).json()
        body = {"characterIds": [made["id"]], **extra}
        chat = client.post("/api/characters/chats", json = body).json()
        return studio_db.get_chat_thread(chat["threadId"])["projectId"]

    assert start("home") == "home"
    assert start("home", projectId = "other") == "other"
    assert start("deleted") is None


def test_assistant_defaults_seed_a_one_on_one_chat_only(client):
    defaults = {
        "emoji": "💰",
        "starters": [],
        "temperature": 0.3,
        "topP": 0.8,
        "webSearch": True,
        "codeTools": False,
        "knowledgeBaseId": "kb-1",
        "contextMessages": 12,
        "replyLanguage": "Spanish",
        "mcpTools": True,
        "thinking": True,
        "thinkingEffort": "high",
        "preferredModel": "unsloth/Qwen3-8B-GGUF",
    }
    advisor = client.post(
        "/api/characters", json = {"name": "Advisor", "description": "Money.", "assistant": defaults}
    ).json()
    assert advisor["assistant"] == defaults
    solo = client.post("/api/characters/chats", json = {"characterIds": [advisor["id"]]}).json()
    settings = studio_db.get_chat_thread(solo["threadId"])["settings"]
    assert settings["temperature"] == 0.3 and settings["temperatureEdited"] is True
    assert settings["topP"] == 0.8 and settings["topPEdited"] is True
    assert settings["toolsEnabled"] is True and settings["codeToolsEnabled"] is False
    assert settings["ragEnabled"] is True
    assert settings["ragSource"] == {"type": "kb", "kbId": "kb-1"}
    assert settings["mcpEnabledForChat"] is True
    assert settings["reasoningEnabled"] is True and settings["reasoningEffort"] == "high"
    assert settings["webFetchToolsEnabled"] is False

    other = client.post("/api/characters", json = {"name": "Rin", "description": "A swordswoman."})
    group = client.post(
        "/api/characters/chats", json = {"characterIds": [advisor["id"], other.json()["id"]]}
    ).json()
    group_settings = studio_db.get_chat_thread(group["threadId"])["settings"]
    assert group_settings["toolsEnabled"] is False and "temperature" not in group_settings

    plain = client.post(
        "/api/characters",
        json = {"name": "Tutor", "description": "Teaches.", "assistant": {"emoji": "📚"}},
    ).json()
    plain_chat = client.post("/api/characters/chats", json = {"characterIds": [plain["id"]]}).json()
    plain_settings = studio_db.get_chat_thread(plain_chat["threadId"])["settings"]
    assert plain_settings["toolsEnabled"] is False and "temperature" not in plain_settings

    bad = client.patch(f"/api/characters/{advisor['id']}", json = {"assistant": {"temperature": 3}})
    assert bad.status_code == 422
    bad = client.patch(
        f"/api/characters/{advisor['id']}", json = {"assistant": {"thinkingEffort": "ultra"}}
    )
    assert bad.status_code == 422
    quiet = client.post(
        "/api/characters",
        json = {
            "name": "Quiet",
            "description": "Short answers.",
            "assistant": {"thinking": False, "thinkingEffort": "low"},
        },
    ).json()
    quiet_chat = client.post("/api/characters/chats", json = {"characterIds": [quiet["id"]]}).json()
    quiet_settings = studio_db.get_chat_thread(quiet_chat["threadId"])["settings"]
    assert quiet_settings["reasoningEnabled"] is False and "reasoningEffort" not in quiet_settings


def test_assistant_sampling_and_research_defaults_seed_the_chat(client):
    defaults = {
        "emoji": "",
        "starters": [],
        "topK": 40,
        "minP": 0.05,
        "repetitionPenalty": 1.1,
        "presencePenalty": 0.5,
        "webFetch": True,
        "deepResearch": True,
    }
    analyst = client.post(
        "/api/characters", json = {"name": "Analyst", "description": "Digs.", "assistant": defaults}
    ).json()
    assert analyst["assistant"] == defaults
    chat = client.post("/api/characters/chats", json = {"characterIds": [analyst["id"]]}).json()
    settings = studio_db.get_chat_thread(chat["threadId"])["settings"]
    assert settings["topK"] == 40 and settings["topKEdited"] is True
    assert settings["minP"] == 0.05 and settings["minPMode"] == "custom"
    assert settings["minPEdited"] is True
    assert settings["repetitionPenalty"] == 1.1
    assert settings["presencePenalty"] == 0.5 and settings["presencePenaltyEdited"] is True
    assert settings["webFetchToolsEnabled"] is True and settings["deepResearchEnabled"] is True
    for bad in ({"topK": 101}, {"minP": 1.5}, {"repetitionPenalty": 0.9}, {"presencePenalty": -1}):
        response = client.patch(f"/api/characters/{analyst['id']}", json = {"assistant": bad})
        assert response.status_code == 422, bad


def test_assistant_chat_starts_at_the_closest_level_the_chat_model_has(client):
    deep = client.post(
        "/api/characters",
        json = {
            "name": "Deep",
            "description": "Thinks hard.",
            "assistant": {"thinkingEffort": "xhigh"},
        },
    ).json()

    def start(levels):
        body = {"characterIds": [deep["id"]], "reasoningLevels": levels}
        chat = client.post("/api/characters/chats", json = body).json()
        return studio_db.get_chat_thread(chat["threadId"])["settings"]["reasoningEffort"]

    assert start(None) == "xhigh"
    assert start(["low", "medium", "high"]) == "high"
    assert start(["low", "high", "max"]) == "max"
    assert start(["none", "minimal", "low", "medium", "high", "xhigh"]) == "xhigh"


def test_an_assistant_that_reads_web_pages_starts_with_search_when_the_model_needs_it(client):
    def start(assistant, **body):
        made = client.post(
            "/api/characters",
            json = {"name": "Reader", "description": "Reads links.", "assistant": assistant},
        ).json()
        body = {"characterIds": [made["id"]], **body}
        chat = client.post("/api/characters/chats", json = body).json()
        settings = studio_db.get_chat_thread(chat["threadId"])["settings"]
        temporary = client.post("/api/characters/chats", json = {**body, "temporary": True}).json()
        assert temporary["chatSettings"] == settings
        return settings

    for assistant in ({"webFetch": True}, {"webFetch": True, "deepResearch": True}):
        plain = start(assistant)
        assert (plain["toolsEnabled"], plain["webFetchToolsEnabled"]) == (False, True)
        assert start(assistant, searchOpensLinks = False) == plain
        assert start(assistant, searchOpensLinks = True) == {**plain, "toolsEnabled": True}
    for assistant in ({}, {"webFetch": False}, {"webFetch": True, "webSearch": False}):
        assert start(assistant, searchOpensLinks = True) == start(assistant)


def test_malformed_assistant_extension_reads_as_clean_settings(client):
    card = {
        **V2,
        "data": {
            **V2["data"],
            "extensions": {
                "unsloth_assistant": {
                    "emoji": 5,
                    "starters": "a,b",
                    "temperature": "hot",
                    "topP": 10**400,
                    "webSearch": "yes",
                    "contextMessages": 0,
                    "replyLanguage": "  ",
                }
            },
        },
    }
    imported = _import(client, json.dumps(card).encode(), "odd.json").json()["character"]
    assert imported["assistant"] == {"emoji": "", "starters": []}
    plain = _import(client, json.dumps(V2).encode(), "plain.json").json()["character"]
    assert plain["assistant"] is None


def test_a_cleared_assistant_is_not_restored_by_its_source_card(client):
    from core.characters import cards

    added = client.post("/api/characters/assistant-templates/financial-advisor").json()
    client.patch(f"/api/characters/{added['id']}", json = {"clear": ["assistant"]})
    stored = db.get_character(added["id"])
    for build in (cards.build_card_v2, cards.build_card_v3):
        assert "unsloth_assistant" not in build(stored)["data"]["extensions"]


def test_imported_tags_fit_the_editor_and_charx_assets_do_not_leak_into_exports(client):
    card = {**V2, "data": {**V2["data"], "tags": ["x" * 150, "ok"]}}
    imported = _import(client, json.dumps(card).encode(), "long.json").json()["character"]
    assert imported["tags"] == ["x" * 100, "ok"]
    assert (
        client.patch(
            f"/api/characters/{imported['id']}", json = {"tags": imported["tags"]}
        ).status_code
        == 200
    )

    assets = [
        {
            "type": "icon",
            "uri": "embeded://assets/icon/images/main.png",
            "name": "main",
            "ext": "png",
        },
        {"type": "emotion", "uri": "embeded://assets/emotion/joy.png", "name": "joy", "ext": "png"},
        {"type": "background", "uri": "https://example.com/bg.png", "name": "bg", "ext": "png"},
    ]
    v3 = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {**V2["data"], "assets": assets}}
    exported = cards.build_card_v3({"name": "Mira", "card": v3})
    assert exported["data"]["assets"] == [
        {"type": "icon", "uri": "ccdefault:", "name": "main", "ext": "png"},
        assets[2],
    ]


def test_charx_icon_candidates_are_read_once_each(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        refs = [{"type": "icon", "uri": "embeded://assets/x.bin", "name": "main"}] * 128
        archive.writestr("card.json", json.dumps({**V2, "data": {**V2["data"], "assets": refs}}))
        archive.writestr("assets/x.bin", b"\0" * 4096)
    reads = []
    original = zipfile.ZipFile.open

    def counted(self, name, *args, **kwargs):
        reads.append(getattr(name, "filename", name))
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", counted)
    cards.read_charx(buffer.getvalue())
    assert reads.count("assets/x.bin") == 1


def test_repeated_compressed_card_chunks_are_not_all_inflated(monkeypatch):
    calls = []
    real = zlib.decompressobj
    monkeypatch.setattr(cards.zlib, "decompressobj", lambda *a: calls.append(1) or real(*a))
    png = _png()
    for _ in range(64):
        png = _with_text(png, "chara", V2, b"zTXt")
    card, chunks = cards.read_png_card(png)
    assert card["data"]["name"] == "Mira" and chunks == ["chara"]
    assert len(calls) == 1
    monkeypatch.setattr(cards, "MAX_CARD_BYTES", 4096)
    # Each junk chunk fits the limit alone; together they spend it, so the card after them is not inflated.
    one = _with_text(_png(), "ccv3", "x" * 1500, b"zTXt")
    assert cards.read_png_card(_with_text(one, "chara", V2, b"zTXt"))[0]["data"]["name"] == "Mira"
    two = _with_text(one, "ccv3", "x" * 1500, b"zTXt")
    calls.clear()
    assert cards.read_png_card(_with_text(two, "chara", V2, b"zTXt"))[0] is None
    assert len(calls) == 3, "the card chunk starts inflating and stops at the spent budget"


def test_scene_settings_merge_so_tabs_keep_each_others_edits(client):
    character = client.post("/api/characters", json = {"name": "Ann", "firstMes": "Hi."}).json()
    thread_id = client.post(
        "/api/characters/chats", json = {"characterIds": [character["id"]]}
    ).json()["threadId"]
    note = {"authorsNote": {"text": "Rain.", "depth": 2}}
    client.put(f"/api/characters/chats/{thread_id}", json = {"settings": note})
    scene = client.put(
        f"/api/characters/chats/{thread_id}", json = {"settings": {"view": "stage"}}
    ).json()
    assert scene["settings"] == {**note, "view": "stage"}
    url = f"/api/characters/chats/{thread_id}"
    depth = client.put(url, json = {"settings": {"authorsNote": {"depth": 5}}}).json()
    assert depth["settings"]["authorsNote"] == {"text": "Rain.", "depth": 5}
    cleared = client.put(
        f"/api/characters/chats/{thread_id}", json = {"settings": {"authorsNote": None}}
    )
    assert cleared.json()["settings"] == {"view": "stage"}


def test_cast_edits_apply_by_id_and_keep_a_group_speaker(client):
    ids = [
        client.post("/api/characters", json = {"name": n}).json()["id"] for n in ("Ann", "Bo", "Cy")
    ]
    a, b, c = ids
    thread_id = client.post("/api/characters/chats", json = {"characterIds": ids}).json()["threadId"]
    url = f"/api/characters/chats/{thread_id}"
    # Two tabs, each from its own stale view: both edits survive.
    client.put(url, json = {"remove": [a]})
    scene = client.put(url, json = {"mute": {b: True, a: True}}).json()
    assert [(m["characterId"], m["muted"]) for m in scene["cast"]] == [(b, True), (c, False)]
    assert client.put(url, json = {"mute": {c: True}}).status_code == 409
    assert client.get(url).json()["cast"][1]["muted"] is False
    assert client.put(url, json = {"remove": [c]}).status_code == 200


def test_continuing_an_older_chat_moves_its_character_up(client):
    old = client.post("/api/characters", json = {"name": "Old"}).json()
    new = client.post("/api/characters", json = {"name": "New"}).json()
    thread_id = client.post("/api/characters/chats", json = {"characterIds": [old["id"]]}).json()[
        "threadId"
    ]
    client.post("/api/characters/chats", json = {"characterIds": [new["id"]]})
    thread = studio_db.get_chat_thread(thread_id)
    later = db.now_ms() + 60_000
    studio_db.upsert_chat_thread({**thread, "id": thread_id, "updatedAt": later})
    listed = client.get("/api/characters").json()["characters"]
    names = [c["name"] for c in listed if c["name"] in ("Old", "New")]
    assert names == ["Old", "New"]
    assert next(c for c in listed if c["name"] == "Old")["lastChatAt"] == later


def test_deleting_the_only_unmuted_member_keeps_a_group_speaker(client):
    ids = [
        client.post("/api/characters", json = {"name": n}).json()["id"] for n in ("Ann", "Bo", "Cy")
    ]
    thread_id = client.post("/api/characters/chats", json = {"characterIds": ids}).json()["threadId"]
    url = f"/api/characters/chats/{thread_id}"
    client.put(url, json = {"mute": {ids[1]: True, ids[2]: True}})
    assert client.delete(f"/api/characters/{ids[0]}").status_code == 204
    assert [m["muted"] for m in client.get(url).json()["cast"]] == [False, True]


def test_a_cast_left_with_one_muted_member_unmutes_it(client):
    ids = [
        client.post("/api/characters", json = {"name": n}).json()["id"] for n in ("Ann", "Bo", "Cy")
    ]
    thread_id = client.post("/api/characters/chats", json = {"characterIds": ids[:2]}).json()[
        "threadId"
    ]
    url = f"/api/characters/chats/{thread_id}"
    client.put(url, json = {"mute": {ids[0]: True}})
    scene = client.put(url, json = {"remove": [ids[1]]}).json()
    assert [(m["characterId"], m["muted"]) for m in scene["cast"]] == [(ids[0], False)]
    # The same when a deleted character leaves the muted one alone.
    other = client.post("/api/characters/chats", json = {"characterIds": [ids[0], ids[2]]}).json()[
        "threadId"
    ]
    client.put(f"/api/characters/chats/{other}", json = {"mute": {ids[0]: True}})
    assert client.delete(f"/api/characters/{ids[2]}").status_code == 204
    assert [m["muted"] for m in client.get(f"/api/characters/chats/{other}").json()["cast"]] == [
        False
    ]


def test_a_card_with_malformed_extensions_still_exports(client):
    card = {**V2, "data": {**V2["data"], "extensions": "broken"}}
    imported = _import(client, json.dumps(card).encode(), "odd.json").json()["character"]
    for fmt in ("json", "png"):
        assert (
            client.get(f"/api/characters/{imported['id']}/export?format={fmt}").status_code == 200
        )


def test_a_charx_member_is_not_inflated_past_its_declared_size():
    import tracemalloc

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("card.json", b'{"name": "x"}' + b" " * (16 * 1024 * 1024))
    data = bytearray(buffer.getvalue())
    # Declare 22 bytes in both headers, as a crafted archive would.
    struct.pack_into("<I", data, data.find(b"PK\x03\x04") + 22, 22)
    struct.pack_into("<I", data, data.find(b"PK\x01\x02") + 24, 22)
    tracemalloc.start()
    try:
        with pytest.raises(cards.CardError):
            cards.read_charx(bytes(data))
        assert tracemalloc.get_traced_memory()[1] < 4 * 1024 * 1024
    finally:
        tracemalloc.stop()


def test_a_chat_with_a_missing_member_is_refused(client):
    ann = client.post("/api/characters", json = {"name": "Ann"}).json()
    created = client.post("/api/characters/chats", json = {"characterIds": [ann["id"], "missing"]})
    assert created.status_code == 404


def _oversized_png() -> bytes:
    """A small file whose header claims a picture far past the pixel limit."""
    png = _png(size = (1, 1))
    ihdr = png[16:29]
    body = struct.pack(">II", 20_000, 20_000) + ihdr[8:]
    return png[:8] + _chunk(b"IHDR", body) + png[33:]


@pytest.mark.parametrize(
    "picture",
    [cards.PNG_SIGNATURE + b"<html><script>alert(1)</script>", b"\xff\xd8\xff" + b"\0" * 64],
)
def test_a_portrait_must_decode_not_just_start_like_an_image(client, picture):
    created = client.post("/api/characters", json = {"name": "Rowan"}).json()
    assert client.put(f"/api/characters/{created['id']}/avatar", content = picture).status_code == 400
    persona = client.post("/api/characters/personas", json = {"name": "Alex"}).json()
    assert (
        client.put(f"/api/characters/personas/{persona['id']}/avatar", content = picture).status_code
        == 400
    )


def test_a_portrait_past_the_pixel_limit_is_refused_before_it_is_decoded(client, monkeypatch):
    bomb = _oversized_png()
    assert struct.unpack(">II", bomb[16:24]) == (20_000, 20_000)
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: pytest.fail("decoded a bomb"))
    created = client.post("/api/characters", json = {"name": "Rowan"}).json()
    assert client.put(f"/api/characters/{created['id']}/avatar", content = bomb).status_code == 400
    parsed = cards.parse_card_file(_with_text(bomb, "chara", V2), "bomb.png")
    assert parsed.fields["name"] == "Mira" and parsed.avatar is None and parsed.warnings


def test_a_charx_icon_that_does_not_decode_is_skipped():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("card.json", json.dumps(V2))
        archive.writestr("assets/icon/a.png", cards.PNG_SIGNATURE + b"not really")
        archive.writestr("assets/icon/b.png", _png((9, 9, 9)))
    _card, icon = cards.read_charx(buffer.getvalue())
    assert icon is not None and Image.open(io.BytesIO(icon)).getpixel((0, 0)) == (9, 9, 9)


def test_an_existing_studio_db_gains_the_character_tables_and_keeps_its_chats(client):
    created = client.post("/api/characters", json = {"name": "Ann", "firstMes": "Hi."}).json()
    chat = client.post("/api/characters/chats", json = {"characterIds": [created["id"]]}).json()
    tables = ("chat_cast", "chat_scene", "character_starters", "characters", "personas")
    with studio_db.get_connection() as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        for table in tables:
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
        threads = conn.execute("SELECT id, title FROM chat_threads ORDER BY id").fetchall()
        messages = conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
    # A Studio from before characters: the next open adds the tables and leaves every chat as it was.
    studio_db.reset_schema_state_for_tests()
    with studio_db.get_connection() as conn:
        present = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert set(tables) <= present
        assert conn.execute("SELECT id, title FROM chat_threads ORDER BY id").fetchall() == threads
        assert conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == messages
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        studio_db._ensure_schema(conn)
    # The chat survives as an ordinary one; the library and new chats work again.
    assert client.get(f"/api/characters/chats/{chat['threadId']}").status_code == 204
    assert client.get("/api/characters").status_code == 200
    again = client.post("/api/characters", json = {"name": "Bea"}).json()
    assert (
        client.post("/api/characters/chats", json = {"characterIds": [again["id"]]}).status_code
        == 201
    )


def test_a_card_with_half_an_emoji_imports_and_lists(client):
    card = b'{"name": "Kuro", "description": "d", "creator_notes": "Bold \\ud835"}'
    response = client.post("/api/characters/import?filename=kuro.json", content = card)
    assert response.status_code == 201
    assert response.json()["character"]["creatorNotes"] == "Bold \ufffd"
    assert client.get("/api/characters").status_code == 200


@pytest.mark.parametrize(
    "fmt, media_type",
    [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("MPO", "image/jpeg"),
        ("WEBP", "image/webp"),
        ("GIF", "image/gif"),
    ],
)
def test_every_portrait_format_is_accepted(client, fmt, media_type):
    buffer = io.BytesIO()
    extra = (
        {"save_all": True, "append_images": [Image.new("RGB", (20, 30))]} if fmt == "MPO" else {}
    )
    Image.new("RGB", (40, 60), (200, 30, 30)).save(buffer, format = fmt, **extra)
    created = client.post("/api/characters", json = {"name": "Rowan"}).json()
    response = client.put(f"/api/characters/{created['id']}/avatar", content = buffer.getvalue())
    assert response.status_code == 200 and response.json()["avatarType"] == media_type


def test_a_large_compressed_card_keeps_its_picture():
    entries = [{"keys": [f"k{i}"], "content": f"entry {i} " * 500} for i in range(300)]
    big = {**V2, "data": {**V2["data"], "character_book": {"entries": entries}}}
    parsed = cards.parse_card_file(_with_text(_png(), "chara", big, b"zTXt"), "big.png")
    assert len(parsed.fields["character_book"]["entries"]) == 300
    assert parsed.avatar is not None and not parsed.warnings


def test_a_spec_card_with_an_empty_name_takes_the_file_name():
    nameless = {**V2, "data": {**V2["data"], "name": ""}}
    parsed = cards.parse_card_file(
        _with_text(_png(), "chara", nameless), "C:\\cards\\Captain Mira.png"
    )
    assert parsed.fields["name"] == "Captain Mira"
    with pytest.raises(cards.CardError, match = "no name"):
        cards.parse_card_file(json.dumps({"description": "nameless"}).encode(), "notes.json")


def _tiny_png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buffer, format = "PNG")
    return buffer.getvalue()


def _character(client, **fields) -> dict:
    return client.post("/api/characters", json = {"name": "Ann", **fields}).json()


def test_a_book_sent_by_the_editor_is_normalized_like_an_import(client):
    created = _character(client, characterBook = {"entries": 5})
    assert created["characterBook"]["entries"] == []
    assert client.get(f"/api/characters/{created['id']}/export?format=json").status_code == 200
    patched = client.patch(
        f"/api/characters/{created['id']}",
        json = {"characterBook": {"entries": [{"keys": "fern", "content": 7}]}},
    ).json()
    entry = patched["characterBook"]["entries"][0]
    assert entry["keys"] == ["fern"] and entry["content"] == "7"


def test_editing_an_imported_entrys_placement_sticks(client):
    def entry(key, position, ext_position):
        return {
            "keys": [key],
            "content": key,
            "position": position,
            "extensions": {"position": ext_position, "depth": 4},
        }

    card = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Ivo",
            "character_book": {
                "entries": [entry("deck", "before_char", 0), entry("hold", "before_char", 4)]
            },
        },
    }
    imported = client.post(
        "/api/characters/import?filename=ivo.json", content = json.dumps(card).encode()
    ).json()["character"]
    book = imported["characterBook"]
    assert [e["position"] for e in book["entries"]] == ["before_char", "at_depth"]
    book["entries"][0]["position"] = "after_char"
    book["entries"][1]["depth"] = 2
    patched = client.patch(f"/api/characters/{imported['id']}", json = {"characterBook": book})
    assert patched.status_code == 200
    stored = client.get(f"/api/characters/{imported['id']}").json()["characterBook"]["entries"]
    assert [(e["position"], e["depth"]) for e in stored] == [("after_char", 4), ("at_depth", 2)]


def test_a_non_finite_number_in_a_book_is_stored_as_null(client):
    created = _character(client)
    response = client.patch(
        f"/api/characters/{created['id']}",
        content = b'{"characterBook": {"entries": [{"keys": ["a"], "content": "x", "priority": NaN}]}}',
        headers = {"content-type": "application/json"},
    )
    assert response.status_code == 200
    assert response.json()["characterBook"]["entries"][0]["priority"] is None
    assert client.get("/api/characters").status_code == 200


def test_a_character_deleted_while_a_chat_is_made_is_a_404_and_leaves_no_chat(client, monkeypatch):
    character = _character(client)
    before = {t["id"] for t in studio_db.list_chat_threads()}
    real = db.get_characters

    def racing(ids):
        found = real(ids)
        db.delete_character(character["id"])
        return found

    monkeypatch.setattr(db, "get_characters", racing)
    response = client.post("/api/characters/chats", json = {"characterIds": [character["id"]]})
    assert response.status_code == 404
    assert {t["id"] for t in studio_db.list_chat_threads()} == before


def test_a_persona_deleted_mid_edit_is_a_400(client, monkeypatch):
    character = _character(client)
    thread_id = client.post(
        "/api/characters/chats", json = {"characterIds": [character["id"]]}
    ).json()["threadId"]
    persona = client.post("/api/characters/personas", json = {"name": "Pat"}).json()
    db.delete_persona(persona["id"])
    response = client.put(f"/api/characters/chats/{thread_id}", json = {"personaId": persona["id"]})
    assert response.status_code == 400
    missing = client.post(
        "/api/characters/chats",
        json = {"characterIds": [character["id"]], "personaId": persona["id"]},
    )
    assert missing.status_code == 400


def test_a_large_group_opens_in_a_handful_of_connections(client, monkeypatch):
    greetings = [f"g{i}" for i in range(64)]
    ids = [_character(client, firstMes = "hi", alternateGreetings = greetings)["id"] for _ in range(16)]
    opened = []
    real = studio_db.get_connection

    def counting(*args, **kwargs):
        opened.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(studio_db, "get_connection", counting)
    response = client.post("/api/characters/chats", json = {"characterIds": ids})
    assert response.status_code == 201
    assert len(opened) < 20
    messages = studio_db.list_chat_messages(response.json()["threadId"])
    # The main path, plus the bounded copies of later greetings under alternates.
    assert 1 + 15 + 16 * 65 < len(messages) <= 1 + 15 + 16 * 65 + chats.MAX_GREETING_COPY_ROWS


def test_a_greeting_records_its_index_in_the_card(client):
    character = _character(client, firstMes = "Main.", alternateGreetings = ["  ", "Third."])
    created = client.post("/api/characters/chats", json = {"characterIds": [character["id"]]}).json()
    replies = {
        m["content"][0]["text"]: m["metadata"]["roleplay"]["greeting"]
        for m in studio_db.list_chat_messages(created["threadId"])
        if m["role"] == "assistant"
    }
    assert replies == {"Main.": 0, "Third.": 2}
    assert created["greetingIds"] == [created["headId"]]


def test_an_empty_scene_edit_does_not_turn_a_plain_chat_into_a_character_chat(client):
    studio_db.upsert_chat_thread({"id": "plain", "modelType": "base", "createdAt": 1})
    assert client.put("/api/characters/chats/plain", json = {}).status_code == 404
    assert (
        client.put("/api/characters/chats/plain", json = {"settings": {"view": "novel"}}).status_code
        == 404
    )
    assert db.get_chat_scene("plain") is None
    character = _character(client)
    added = client.put("/api/characters/chats/plain", json = {"add": [character["id"]]})
    assert added.status_code == 200 and added.json()["cast"][0]["characterId"] == character["id"]


def test_reading_a_portrait_does_not_recreate_the_folder(client):
    character = _character(client)
    folder = account_path("characters")
    shutil.rmtree(folder, ignore_errors = True)
    assert db.read_avatar("characters", character["id"]) is None
    db.delete_avatar("characters", character["id"])
    assert not folder.exists()


def test_a_portrait_is_served_as_the_type_its_bytes_say(client):
    character = _character(client)
    assert (
        client.put(f"/api/characters/{character['id']}/avatar", content = _tiny_png()).status_code
        == 200
    )
    gif = b"GIF89a" + b"\x00" * 20
    db.write_avatar("characters", character["id"], gif)
    response = client.get(f"/api/characters/{character['id']}/avatar")
    assert response.headers["content-type"] == "image/gif"


def test_a_portrait_for_a_missing_row_writes_no_file(client):
    assert db.set_character_avatar("nope", _tiny_png(), "image/png") is None
    assert db.set_persona_avatar("nope", _tiny_png(), "image/png") is None
    assert not (account_path("characters") / "nope.img").exists()
    assert not (account_path("personas") / "nope.img").exists()


def test_an_archived_chat_does_not_move_its_character_up(client):
    old = _character(client, name = "Old")
    new = _character(client, name = "New")
    thread_id = client.post("/api/characters/chats", json = {"characterIds": [old["id"]]}).json()[
        "threadId"
    ]
    client.post("/api/characters/chats", json = {"characterIds": [new["id"]]})
    thread = studio_db.get_chat_thread(thread_id)
    studio_db.upsert_chat_thread(
        {**thread, "id": thread_id, "archived": True, "updatedAt": db.now_ms() + 60_000}
    )
    listed = client.get("/api/characters").json()["characters"]
    names = [c["name"] for c in listed if c["name"] in ("Old", "New")]
    assert names == ["New", "Old"]


def test_an_export_names_the_file_for_every_client(client):
    character = _character(client, name = "Mära")
    disposition = client.get(f"/api/characters/{character['id']}/export").headers[
        "content-disposition"
    ]
    assert 'filename="M_ra.png"' in disposition and "filename*=UTF-8''M%C3%A4ra.png" in disposition


def test_group_openings_use_v3_group_only_greetings(client):
    def card(name, group_only):
        return {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": name,
                "first_mes": f"Hi from {name}.",
                "group_only_greetings": group_only,
            },
        }

    ids = []
    for name, extra in (("Ada", ["Hello, {{user}} and friends."]), ("Bo", [])):
        response = client.post(
            "/api/characters/import?filename=" + name + ".json",
            content = json.dumps(card(name, extra)).encode(),
        )
        ids.append(response.json()["character"]["id"])
    solo = client.post(
        "/api/characters/chats", json = {"characterIds": ids[:1], "userName": "Wren"}
    ).json()
    group = client.post(
        "/api/characters/chats", json = {"characterIds": ids, "userName": "Wren"}
    ).json()

    def texts(thread_id):
        return [
            part["text"]
            for m in studio_db.list_chat_messages(thread_id)
            if m["role"] == "assistant"
            for part in m["content"]
        ]

    assert "Hello, Wren and friends." not in texts(solo["threadId"])
    assert "Hello, Wren and friends." in texts(group["threadId"])


def test_group_only_greetings_take_the_client_resolved_macros(client):
    def card(name, group_only):
        return {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": name,
                "first_mes": f"Hi from {name}.",
                "group_only_greetings": group_only,
            },
        }

    ids = [
        client.post(
            f"/api/characters/import?filename={name}.json",
            content = json.dumps(card(name, extra)).encode(),
        ).json()["character"]["id"]
        for name, extra in (("Ada", ["{{user}}, welcome to {{group}}."]), ("Bo", []))
    ]
    assert client.get(f"/api/characters/{ids[0]}").json()["groupOnlyGreetings"] == [
        "{{user}}, welcome to {{group}}."
    ]
    assert all(
        "groupOnlyGreetings" not in c for c in client.get("/api/characters").json()["characters"]
    )

    def texts(greetings):
        thread_id = client.post(
            "/api/characters/chats",
            json = {"characterIds": ids, "userName": "Wren", "greetings": greetings},
        ).json()["threadId"]
        return [
            part["text"]
            for m in studio_db.list_chat_messages(thread_id)
            if m["role"] == "assistant"
            for part in m["content"]
        ]

    resolved = texts(
        {ids[0]: ["Hi from Ada.", "Wren, welcome to Ada and Bo."], ids[1]: ["Hi from Bo."]}
    )
    assert "Wren, welcome to Ada and Bo." in resolved
    # A client that sends only [firstMes, *alternates] still gets the group-only ones, names filled.
    assert "Wren, welcome to {{group}}." in texts(
        {ids[0]: ["Hi from Ada."], ids[1]: ["Hi from Bo."]}
    )


def test_a_long_group_only_greeting_is_bounded_like_the_others():
    from core.characters.cards import MAX_FIELD_CHARS
    from core.characters.chats import group_only_greetings

    card = {
        "spec": "chara_card_v3",
        "data": {"name": "Ada", "group_only_greetings": ["x" * (MAX_FIELD_CHARS + 50), 7]},
    }
    assert group_only_greetings({"card": card}) == ["x" * MAX_FIELD_CHARS]


def test_a_greeting_is_bounded_after_its_names_are_filled():
    from core.characters.cards import MAX_FIELD_CHARS
    from core.characters.chats import opening_messages

    ada = {
        "id": "a",
        "name": "A" * 100,
        "firstMes": "{{char}}" * 3000,
        "alternateGreetings": [],
        "card": None,
    }
    messages, _, _ = opening_messages("t", [ada], "Me", None, 0)
    assert len(messages[-1]["content"][0]["text"]) == MAX_FIELD_CHARS


def test_a_character_chat_list_says_when_older_chats_were_left_out(client):
    from storage import characters_db

    character = _character(client, name = "Ada", firstMes = "Hi")
    for _ in range(3):
        client.post("/api/characters/chats", json = {"characterIds": [character["id"]]})
    chats, has_more = characters_db.chats_for_character(character["id"], limit = 2)
    assert len(chats) == 2 and has_more
    assert characters_db.chats_for_character(character["id"], limit = 3)[1] is False
    assert client.get(f"/api/characters/{character['id']}/chats").json()["hasMore"] is False


def test_assistant_mcp_servers_are_kept_trimmed_and_bounded(client):
    picked = {"emoji": "", "starters": [], "mcpTools": True, "mcpServers": ["srv-a", " srv-b "]}
    helper = client.post(
        "/api/characters", json = {"name": "Helper", "description": "Helps.", "assistant": picked}
    ).json()
    assert helper["assistant"]["mcpServers"] == ["srv-a", "srv-b"]
    too_many = {"mcpServers": [f"s{i}" for i in range(65)]}
    assert (
        client.patch(f"/api/characters/{helper['id']}", json = {"assistant": too_many}).status_code
        == 422
    )


_LIST_URL = "/api/characters"


def _fastapi_body(characters):
    from fastapi.encoders import jsonable_encoder
    from fastapi.responses import JSONResponse
    return JSONResponse(jsonable_encoder({"characters": characters})).body


def _odd_value(rng, depth = 0):
    kinds = [
        lambda: rng.choice(
            ["", "a\u2014b", "\u65e5\u672c \U0001f600", '"_sa" \\ </x>', "\x00\x1f\u2028"]
        ),
        lambda: rng.choice([0, -1, 2**63, 0.1, 1e300, -0.0, 1.0]),
        lambda: rng.choice([None, True, False]),
    ]
    if depth < 3:
        keys = ["k", "", "_sa_kept_out", "\u00e9", "5"]
        kinds += [
            lambda: {rng.choice(keys): _odd_value(rng, depth + 1) for _ in range(3)},
            lambda: [_odd_value(rng, depth + 1) for _ in range(rng.randint(0, 3))],
        ]
    return rng.choice(kinds)()


def test_the_library_is_sent_exactly_as_fastapi_encoded_it(client):
    import random
    from routes import characters as routes

    client.get(_LIST_URL)
    rng = random.Random(7)
    for i in range(60):
        db.create_character(
            {
                "name": f"C{i} {_odd_value(rng, 3)}",
                "description": str(_odd_value(rng)),
                "tags": [str(_odd_value(rng, 3))],
                "characterBook": {"entries": [_odd_value(rng)], "x": _odd_value(rng)},
                "extensions": {"custom": _odd_value(rng), "_sa_x": 1},
            }
        )
    expected = _fastapi_body([routes._without_card(c) for c in db.list_characters()])
    response = client.get(_LIST_URL)
    assert response.content == expected
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "no-store"


def test_the_library_is_encoded_off_the_event_loop(client, monkeypatch):
    import threading

    _character(client, name = "Ada of the loop")
    loop_thread = client.portal.call(threading.get_ident)
    threads = []
    dumps = json.dumps

    def recorded(value, *args, **kwargs):
        text = dumps(value, *args, **kwargs)
        if "Ada of the loop" in text:
            threads.append(threading.get_ident())
        return text

    monkeypatch.setattr(json, "dumps", recorded)
    assert client.get(_LIST_URL).status_code == 200
    assert threads and loop_thread not in threads


def test_an_unchanged_library_answers_304_and_any_change_sends_it_again(client):
    def tag(asked = None):
        response = client.get(_LIST_URL, headers = {"If-None-Match": asked} if asked else {})
        if response.status_code == 304:
            assert response.content == b""
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["etag"] == asked.split(", ")[-1].removeprefix("W/")
            return None
        assert response.status_code == 200
        return response.headers["etag"]

    ada = _character(client, name = "Ada", firstMes = "Hi")["id"]
    url = f"{_LIST_URL}/{ada}"
    current = tag()
    chat = []

    def start_chat():
        chat.append(client.post(f"{_LIST_URL}/chats", json = {"characterIds": [ada]}).json())

    changes = [
        lambda: client.patch(url, json = {"description": "New"}),
        lambda: client.patch(url, json = {"favorite": True}),
        lambda: client.put(f"{url}/avatar", content = _png()),
        lambda: client.delete(f"{url}/avatar"),
        start_chat,
        lambda: studio_db.delete_chat_threads([t["id"] for t in studio_db.list_chat_threads()]),
        lambda: _character(client, name = "Bo"),
        lambda: client.delete(url),
    ]
    for change in changes:
        assert tag(current) is None
        assert tag(f'"other", W/{current}') is None
        time.sleep(0.02)  # Windows' clock ticks every 16 ms.
        change()
        newer = tag(current)
        assert newer is not None and newer != current
        current = newer
    assert tag('"other"') == current


def test_the_library_tag_is_readable_by_the_desktop_app():
    import main
    exposed = {
        header.lower()
        for middleware in main.app.user_middleware
        for header in middleware.kwargs.get("expose_headers", ())
    }
    assert "etag" in exposed
