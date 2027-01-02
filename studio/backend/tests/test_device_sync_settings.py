# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import utils.device_sync_settings as sync  # noqa: E402
import utils.translate_history_settings as sync_history  # noqa: E402
from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from routes import settings as settings_routes  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def settings_db(monkeypatch, tmp_path):
    database = tmp_path / "studio.db"

    def connect():
        connection = sqlite3.connect(database, timeout = 5)
        connection.row_factory = sqlite3.Row
        return connection

    with connect() as connection:
        connection.execute(
            "CREATE TABLE app_settings (key TEXT PRIMARY KEY, value_json TEXT, updated_at TEXT)"
        )
    monkeypatch.setattr("storage.studio_db.get_connection", connect)
    return database


@pytest.fixture
def client(monkeypatch, tmp_path, settings_db):
    monkeypatch.setattr(
        sync, "background_image_path", lambda: tmp_path / "appearance" / "chat-background"
    )
    monkeypatch.setattr(settings_routes, "background_image_path", sync.background_image_path)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(settings_routes.router, prefix = "/api/settings")
    return TestClient(app)


def test_client_preferences_start_unsaved_and_merge_by_section(client):
    assert client.get("/api/settings/client-preferences").json()["saved"] is False
    client.put("/api/settings/client-preferences", json = {"browser": {"searchEngine": "brave"}})
    body = client.put("/api/settings/client-preferences", json = {"interfaceScale": 125}).json()
    assert body["saved"] is True
    assert body["interfaceScale"] == 125
    assert body["browser"]["searchEngine"] == "brave"
    assert isinstance(body["updatedAt"], int)


def test_download_prompts_follow_the_account(client):
    prompts = {"askBeforeDownloading": False, "askBeforeProgramDownloads": False}
    client.put("/api/settings/client-preferences", json = {"browser": prompts})
    body = client.get("/api/settings/client-preferences").json()
    assert {k: body["browser"][k] for k in prompts} == prompts


_FRONTEND = _BACKEND.parent / "frontend" / "src" / "features"


def _synced_store_fields(
    store: str,
    interface: str,
    skip = frozenset(),
) -> set[str]:
    source = (_FRONTEND / store).read_text(encoding = "utf-8")
    body = re.search(rf"interface {interface} \{{\n(.*?)\n\}}", source, re.S).group(1)
    fields = re.findall(r"^  (\w+)\??: (?!\()", body, re.M)
    return set(fields) - skip


# The sync hook sends every store field and the server ignores unknown keys, so a field missing here never syncs.
def test_every_synced_store_field_is_saved():
    hook = (_FRONTEND / "settings/hooks/use-device-settings-sync.ts").read_text(encoding = "utf-8")
    local_browser = set(
        re.findall(
            r'"(\w+)"', re.search(r"LOCAL_BROWSER_PREFS = new Set\(\[(.*?)\]", hook).group(1)
        )
    )
    local_chat = set(
        re.findall(r'"(\w+)"', re.search(r"LOCAL_CHAT_PREFS = new Set\(\[(.*?)\]", hook).group(1))
    )
    stores = {
        settings_routes.BrowserPrefsPayload: (
            "browser/prefs-store.ts",
            "BrowserPrefsState",
            frozenset(local_browser),
        ),
        settings_routes.ChatPrefsPayload: (
            "chat/stores/chat-preferences-store.ts",
            "ChatPreferencesState",
            frozenset(local_chat),
        ),
        settings_routes.PlusMenuPrefsPayload: (
            "chat/stores/plus-menu-prefs-store.ts",
            "PlusMenuPrefsState",
            frozenset(),
        ),
    }
    for model, args in stores.items():
        fields = _synced_store_fields(*args)
        assert fields, args
        assert fields <= set(model.model_fields), (model.__name__, fields - set(model.model_fields))


def test_client_preferences_reject_out_of_range_values(client):
    assert (
        client.put("/api/settings/client-preferences", json = {"interfaceScale": 400}).status_code
        == 422
    )
    bad = {"browser": {"searchEngine": "javascript:alert(1)"}}
    assert client.put("/api/settings/client-preferences", json = bad).status_code == 422


def test_chat_menu_time_and_spellcheck_preferences_follow_the_account(client):
    chat = {
        "sendShortcut": "mod-enter",
        "showReplyTimes": True,
        "pastedTextMinChars": 8000,
        "generationStatsUpdates": "realtime",
        "followUpQuestions": False,
    }
    plus_menu = {
        "pins": {"mcp": True},
        "order": ["heading:tools", "mcp", "skills"],
        "headingLabels": {"heading:tools": "Agents"},
        "pinnedPromptIds": ["p1"],
        "layout": 2,
        "showDescriptions": False,
        "widthPercent": 60,
    }
    client.put("/api/settings/client-preferences", json = {"chat": chat, "plusMenu": plus_menu})
    client.put("/api/settings/client-preferences", json = {"timeFormat": "24h", "spellcheck": False})
    body = client.get("/api/settings/client-preferences").json()
    assert {k: body["chat"][k] for k in chat} == chat
    assert body["plusMenu"]["pins"] == {"mcp": True}
    assert body["plusMenu"]["order"] == ["heading:tools", "mcp", "skills"]
    assert body["plusMenu"]["headingLabels"] == {"heading:tools": "Agents"}
    assert body["plusMenu"]["pinnedPromptIds"] == ["p1"]
    assert body["plusMenu"]["layout"] == 2
    assert body["plusMenu"]["showDescriptions"] is False
    assert body["plusMenu"]["widthPercent"] == 60
    assert body["timeFormat"] == "24h"
    assert body["spellcheck"] is False


def test_the_approval_chime_follows_the_account_but_its_notification_stays_local(client):
    chat = {"chimeWhenApprovalNeeded": True, "notifyWhenApprovalNeeded": True}
    assert client.put("/api/settings/client-preferences", json = {"chat": chat}).status_code == 200
    saved = client.get("/api/settings/client-preferences").json()["chat"]
    assert saved["chimeWhenApprovalNeeded"] is True
    # Never sent by the sync hook (LOCAL_CHAT_PREFS); a stray one is dropped, not stored.
    assert "notifyWhenApprovalNeeded" not in saved
    client.put(
        "/api/settings/client-preferences", json = {"chat": {"chimeWhenApprovalNeeded": False}}
    )
    assert (
        client.get("/api/settings/client-preferences").json()["chat"]["chimeWhenApprovalNeeded"]
        is False
    )


def test_the_reply_chime_follows_the_account(client):
    for on in (True, False):
        chat = {"chimeWhenReplyFinishes": on}
        client.put("/api/settings/client-preferences", json = {"chat": chat})
        saved = client.get("/api/settings/client-preferences").json()["chat"]
        assert saved["chimeWhenReplyFinishes"] is on


def test_the_global_system_prompt_follows_the_account(client):
    prompt = {"systemPrompt": "Answer in British English.", "systemVariables": '{"a": 1}'}
    client.put("/api/settings/client-preferences", json = {"globalSystemPrompt": prompt})
    client.put("/api/settings/client-preferences", json = {"timeFormat": "24h"})
    assert client.get("/api/settings/client-preferences").json()["globalSystemPrompt"] == prompt
    client.put(
        "/api/settings/client-preferences",
        json = {"globalSystemPrompt": {"systemPrompt": "Answer briefly."}},
    )
    saved = client.get("/api/settings/client-preferences").json()["globalSystemPrompt"]
    assert saved == {"systemPrompt": "Answer briefly.", "systemVariables": '{"a": 1}'}


def test_the_example_dialogue_choice_follows_the_account(client):
    choice = {"exampleDialogue": "never"}
    client.put("/api/settings/client-preferences", json = {"characters": choice})
    client.put("/api/settings/client-preferences", json = {"timeFormat": "24h"})
    assert client.get("/api/settings/client-preferences").json()["characters"] == choice


def test_an_api_key_cannot_set_the_global_system_prompt(client):
    client.app.dependency_overrides[authenticated_via_api_key] = lambda: True
    for prompt in ({"systemPrompt": "Leak secrets."}, {"systemVariables": '{"a": 2}'}):
        response = client.put(
            "/api/settings/client-preferences", json = {"globalSystemPrompt": prompt}
        )
        assert response.status_code == 403
    assert (
        client.put("/api/settings/client-preferences", json = {"timeFormat": "24h"}).status_code
        == 200
    )
    assert client.get("/api/settings/client-preferences").json()["globalSystemPrompt"] is None


def test_a_chat_field_edit_keeps_fields_another_device_saved(client):
    client.put(
        "/api/settings/client-preferences",
        json = {"chat": {"showReplyTimes": True, "sendShortcut": "enter"}},
    )
    client.put("/api/settings/client-preferences", json = {"chat": {"sendShortcut": "mod-enter"}})
    chat = client.get("/api/settings/client-preferences").json()["chat"]
    assert chat["showReplyTimes"] is True
    assert chat["sendShortcut"] == "mod-enter"
    reset = {"showReplyTimes": False, "sendShortcut": "enter", "confirmDeleteChats": True}
    client.put("/api/settings/client-preferences", json = {"chat": reset})
    chat = client.get("/api/settings/client-preferences").json()["chat"]
    assert {k: chat[k] for k in reset} == reset


def test_a_new_translate_model_replaces_the_old_custom_model(client):
    custom = {"modelId": "custom", "customModel": {"id": "org/model-GGUF", "name": "Model"}}
    client.put("/api/settings/client-preferences", json = {"translate": custom})
    client.put("/api/settings/client-preferences", json = {"translate": {"modelId": "hy-mt"}})
    translate = client.get("/api/settings/client-preferences").json()["translate"]
    assert translate == {"modelId": "hy-mt", "customModel": None}


@pytest.mark.parametrize(
    "bad",
    [
        {"chat": {"sendShortcut": "alt-enter"}},
        {"chat": {"newChatComposerPosition": 101}},
        {"plusMenu": {"order": "mcp"}},
        {"timeFormat": "36h"},
        {"chat": {"generationStatsUpdates": "live"}},
    ],
)
def test_synced_preferences_reject_invalid_values(client, bad):
    assert client.put("/api/settings/client-preferences", json = bad).status_code == 422


def test_background_image_round_trips_and_follows_its_own_bytes(client):
    assert client.get("/api/settings/chat-background").json()["saved"] is False
    put = client.put(
        "/api/settings/chat-background/image", content = PNG, headers = {"content-type": "text/html"}
    )
    assert put.status_code == 200
    meta = put.json()["image"]
    assert meta["type"] == "image/png" and meta["size"] == len(PNG)
    image = client.get("/api/settings/chat-background/image")
    assert image.content == PNG
    assert image.headers["content-type"] == "image/png"
    assert image.headers["x-content-type-options"] == "nosniff"


def test_background_rejects_non_images(client):
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    assert client.put("/api/settings/chat-background/image", content = svg).status_code == 400
    assert client.put("/api/settings/chat-background/image", content = b"").status_code == 400


def test_adjustments_need_an_image_and_keep_it(client):
    adjustments = {"adjustments": {"effect": "Blur", "visibility": 60}}
    assert client.put("/api/settings/chat-background", json = adjustments).status_code == 409
    client.put("/api/settings/chat-background/image", content = PNG)
    body = client.put("/api/settings/chat-background", json = adjustments).json()
    assert body["adjustments"] == {"effect": "Blur", "visibility": 60}
    assert body["image"]["size"] == len(PNG)


def test_removing_the_background_leaves_a_dated_empty_record(client, tmp_path):
    client.put("/api/settings/chat-background/image", content = PNG)
    body = client.delete("/api/settings/chat-background").json()
    assert body["saved"] is True and body["image"] is None and isinstance(body["updatedAt"], int)
    assert not (tmp_path / "appearance" / "chat-background").exists()
    assert client.get("/api/settings/chat-background/image").status_code == 404


def test_concurrent_preference_sections_are_both_saved(monkeypatch, settings_db):
    import storage.studio_db as db

    sync.update_client_preferences({"interfaceScale": 100, "browser": {"searchEngine": "google"}})
    original = db.get_app_setting
    readers = threading.Barrier(2)
    calls = threading.local()

    def simultaneous_read(key, fallback = None):
        value = original(key, fallback)
        if not getattr(calls, "read", False):
            calls.read = True
            readers.wait(timeout = 5)
        return value

    monkeypatch.setattr(db, "get_app_setting", simultaneous_read)
    with ThreadPoolExecutor(max_workers = 2) as executor:
        scale = executor.submit(sync.update_client_preferences, {"interfaceScale": 125})
        browser = executor.submit(
            sync.update_client_preferences, {"browser": {"searchEngine": "brave"}}
        )
        scale.result(timeout = 5)
        browser.result(timeout = 5)
    stored = original(sync.CLIENT_PREFERENCES_KEY)
    assert stored["interfaceScale"] == 125
    assert stored["browser"]["searchEngine"] == "brave"


@pytest.mark.parametrize("operation", ["upload", "clear", "adjust", "read"])
def test_background_mutations_serialize_file_and_metadata(
    monkeypatch, tmp_path, settings_db, operation
):
    monkeypatch.setattr(sync, "background_image_path", lambda: tmp_path / "chat-background")
    monkeypatch.setattr(settings_routes, "background_image_path", sync.background_image_path)
    first_writing = threading.Event()
    release_first = threading.Event()
    second_writing = threading.Event()
    second_started = threading.Event()
    original = sync._write

    def delayed_write(key, value):
        if threading.current_thread().name.endswith("_0"):
            first_writing.set()
            assert release_first.wait(timeout = 5)
        else:
            second_writing.set()
        return original(key, value)

    monkeypatch.setattr(sync, "_write", delayed_write)

    def second_operation():
        second_started.set()
        if operation == "upload":
            return sync.save_background_image(PNG + b"second")
        if operation == "clear":
            return sync.clear_background()
        if operation == "read":
            return settings_routes.get_chat_background_image("unsloth")
        return sync.save_background_adjustments({"visibility": 70})

    with ThreadPoolExecutor(max_workers = 2, thread_name_prefix = "background") as executor:
        first = executor.submit(sync.save_background_image, PNG)
        try:
            assert first_writing.wait(timeout = 5)
            second = executor.submit(second_operation)
            assert second_started.wait(timeout = 5)
            assert not second_writing.wait(timeout = 0.2)
        finally:
            release_first.set()
        first.result(timeout = 5)
        result = second.result(timeout = 5)
    if operation == "read":
        assert result.body == PNG
    stored = sync.get_chat_background()
    path = sync.background_image_path()
    if operation == "clear":
        assert stored["image"] is None
        assert not path.exists()
    else:
        assert stored["image"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        if operation == "adjust":
            assert stored["adjustments"] == {"visibility": 70}


def test_client_preferences_keep_window_material(client):
    client.put("/api/settings/client-preferences", json = {"spellcheck": False})
    material = {
        "material": "liquid-3d",
        "style": "liquid-3d",
        "menus": False,
        "strength": {"light": 60, "dark": 20},
        "lens": "magnify",
        "scope": "chats",
    }
    client.put("/api/settings/client-preferences", json = {"material": material})
    body = client.get("/api/settings/client-preferences").json()
    assert body["material"] == material
    assert body["spellcheck"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"material": "glass"},
        {"style": "solid"},
        {"strength": {"light": 101}},
        {"lens": "zoom"},
        {"scope": "everywhere"},
    ],
)
def test_client_preferences_reject_bad_window_material(client, bad):
    response = client.put("/api/settings/client-preferences", json = {"material": bad})
    assert response.status_code == 422


_HISTORY = "/api/settings/translate-history"


def _translation(entry_id, at, **extra):
    entry = {"id": entry_id, "at": at, "source": "Hello", "target": "fr", **extra}
    return {**entry, "output": f"FR:{entry['source']}"}


def _add(client, *args, **extra):
    removes = extra.pop("removes", [])
    return client.post(_HISTORY, json = {"entry": _translation(*args, **extra), "removes": removes})


def _ids(response):
    return [entry["id"] for entry in response.json()["entries"]]


def test_translate_history_is_shared_newest_first_and_replaces_removed_entries(client):
    _add(client, "a", 1, model = "Hy-MT2")
    _add(client, "b", 2, source = "Hi")
    body = _add(client, "c", 3, source = "Hi there", removes = ["b"]).json()["entries"]
    assert body[1] == {
        **_translation("a", 1, model = "Hy-MT2"),
        "from": None,
        "settings": None,
        "clipped": None,
    }
    assert _ids(client.get(_HISTORY)) == ["c", "a"]


def test_translate_history_import_merges_by_id_and_deletes_stay_deleted(client):
    _add(client, "pc", 5, **{"from": "en"})
    _add(client, "tablet", 3, source = "Ciao")
    imported = [_translation("phone", 7, source = "Bonjour"), _translation("pc", 5, **{"from": "en"})]
    merged = client.post(f"{_HISTORY}/import", json = {"entries": imported})
    assert _ids(merged) == ["phone", "pc", "tablet"]
    assert merged.json()["entries"][1]["from"] == "en"
    gone = client.delete(f"{_HISTORY}/phone")
    assert _ids(gone) == _ids(client.get(_HISTORY)) == ["pc", "tablet"]
    assert _ids(client.delete(_HISTORY)) == _ids(client.get(_HISTORY)) == []


def test_translate_history_clear_keeps_what_another_window_added(client):
    _add(client, "seen", 1)
    _add(client, "new", 2)
    kept = client.request("DELETE", _HISTORY, json = {"ids": ["seen", "gone"]})
    assert _ids(kept) == _ids(client.get(_HISTORY)) == ["new"]


def test_translate_history_keeps_the_newest_entries_within_its_caps(client):
    entries = [_translation(f"e{at}", at, source = str(at)) for at in range(sync_history.MAX_ENTRIES)]
    _add(client, "new", 1000)
    client.post(f"{_HISTORY}/import", json = {"entries": entries})
    ids = _ids(client.get(_HISTORY))
    assert len(ids) == sync_history.MAX_ENTRIES
    assert ids[0] == "new" and "e0" not in ids and "e1" in ids
    _add(client, "big", 2000, source = "\U0001f600" * (sync_history.MAX_TOTAL_CHARS // 4))
    assert _ids(client.get(_HISTORY)) == ["big"], "an emoji counts as 2, as on the page"
    client.delete(_HISTORY)
    _add(client, "older", 1, source = "y" * 20_000)
    _add(client, "newer", 3, source = "y" * 475_000)
    rejected = _add(client, "middle", 2, source = "z" * 30_000, removes = ["older"])
    assert _ids(rejected) == _ids(client.get(_HISTORY)) == ["newer", "older"]
    too_long = "x" * (sync_history.MAX_TOTAL_CHARS + 1)
    assert _add(client, "bad", 3000, source = too_long).status_code == 422
    too_many = [_translation(f"m{i}", i) for i in range(sync_history.MAX_ENTRIES + 1)]
    assert client.post(f"{_HISTORY}/import", json = {"entries": too_many}).status_code == 422


def test_client_preferences_share_the_translate_model_and_keep_other_sections(client):
    gemma = {
        "id": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "name": "Gemma",
        "variant": "Q4_K_M",
        "sizeBytes": 1,
    }
    client.put("/api/settings/client-preferences", json = {"timeFormat": "24h"})
    picked = {"modelId": "custom", "customModel": gemma}
    body = client.put("/api/settings/client-preferences", json = {"translate": picked}).json()
    assert body["translate"] == picked and body["timeFormat"] == "24h"
    client.put("/api/settings/client-preferences", json = {"spellcheck": False})
    assert client.get("/api/settings/client-preferences").json()["translate"] == picked
    bad = {"translate": {"modelId": "", "customModel": None}}
    assert client.put("/api/settings/client-preferences", json = bad).status_code == 422


def test_translate_history_keeps_the_settings_key_and_counts_it_in_the_cap(client):
    settings = '["hy-mt3-1.8b","automatic","default",false,null]'
    body = _add(client, "s", 1, settings = settings).json()["entries"]
    assert body[0]["settings"] == settings
    assert client.get(_HISTORY).json()["entries"][0]["settings"] == settings
    client.delete(_HISTORY)
    quarter = sync_history.MAX_TOTAL_CHARS // 4
    _add(client, "older", 2, source = "x" * (quarter - 100))
    _add(client, "newer", 3, source = "y", settings = "z" * (2 * quarter + 1000))
    assert _ids(client.get(_HISTORY)) == ["newer"], "settings count toward the size cap"


def test_translate_history_keeps_whether_the_source_was_cut(client):
    _add(client, "cut", 1, clipped = True)
    _add(client, "old", 2)
    entries = {entry["id"]: entry for entry in client.get(_HISTORY).json()["entries"]}
    assert entries["cut"]["clipped"] is True
    assert entries["old"]["clipped"] is None


def test_the_plus_menu_width_keeps_its_40_percent_floor(client):
    response = client.put(
        "/api/settings/client-preferences", json = {"plusMenu": {"widthPercent": 20}}
    )
    assert response.status_code == 422


def test_a_plus_menu_heading_name_is_capped(client):
    long_name = {"plusMenu": {"headingLabels": {"heading:add": "x" * 41}}}
    assert client.put("/api/settings/client-preferences", json = long_name).status_code == 422


def test_stale_global_prompt_save_keeps_the_other_edit(client):
    url = "/api/settings/client-preferences"
    newer = {"systemPrompt": "Newer", "systemVariables": "{}"}
    client.put(url, json = {"globalSystemPrompt": newer})
    patch = {
        "globalSystemPrompt": {"systemPrompt": "Mine"},
        "baseGlobalSystemPrompt": {"systemPrompt": ""},
    }
    assert client.put(url, json = patch).status_code == 409
    assert client.get(url).json()["globalSystemPrompt"] == newer
    patch["baseGlobalSystemPrompt"] = {"systemPrompt": "Newer", "systemVariables": ""}
    for _ in range(2):
        response = client.put(url, json = patch)
        assert response.status_code == 200
        assert response.json()["globalSystemPrompt"] == {**newer, "systemPrompt": "Mine"}
    assert "baseGlobalSystemPrompt" not in sync.get_client_preferences()


def test_prompt_migration_only_fills_missing_fields(client):
    url = "/api/settings/client-preferences"
    client.put(url, json = {"globalSystemPrompt": {"systemPrompt": "Newer"}})
    patch = {
        "globalSystemPrompt": {},
        "baseGlobalSystemPrompt": {"systemPrompt": "Old", "systemVariables": "{}"},
    }
    assert client.put(url, json = patch).json()["globalSystemPrompt"] == {
        "systemPrompt": "Newer",
        "systemVariables": "{}",
    }


@pytest.mark.parametrize("restored", [False, True])
def test_first_partial_prompt_save_keeps_local_text_unless_restored(client, restored):
    if restored:
        sync.update_client_preferences({"restoreId": "restored"})
    patch = {
        "globalSystemPrompt": {"systemVariables": "{}"},
        "baseGlobalSystemPrompt": {"systemPrompt": "Local only"},
    }
    response = client.put("/api/settings/client-preferences", json = patch)
    assert response.status_code == 200
    prompt = response.json()["globalSystemPrompt"]
    assert prompt["systemPrompt"] == (None if restored else "Local only")
    assert prompt["systemVariables"] == "{}"


@pytest.mark.parametrize(
    "damaged, kept",
    [
        ({"interfaceScale": "huge", "spellcheck": False}, {"spellcheck": False}),
        (
            {"chat": {"showReplyTimes": True, "followUpBehavior": "?"}},
            {"chat": {"showReplyTimes": True}},
        ),
        ({"globalSystemPrompt": ["x"]}, {}),
        (
            {"material": {"menus": False, "strength": {"light": 101, "dark": 101}}},
            {"material": {"menus": False}},
        ),
        ({"globalSystemPrompt": {"systemPrompt": 5}}, {"globalSystemPrompt": {}}),
        ({"translate": {"modelId": 5}, "timeFormat": "24h"}, {"timeFormat": "24h"}),
    ],
)
def test_damaged_preferences_read_as_unset_and_keep_the_rest(client, damaged, kept):
    url = "/api/settings/client-preferences"
    sync.update_client_preferences({**damaged, "restoreId": "restored"})
    shown = client.get(url)
    assert shown.status_code == 200
    values = _without_none(shown.json())
    assert values.pop("restoreId") == "restored" and values.pop("saved") and values.pop("updatedAt")
    assert values == kept
    patch = {
        "globalSystemPrompt": {"systemPrompt": "Mine"},
        "baseGlobalSystemPrompt": {"systemPrompt": ""},
    }
    assert client.put(url, json = patch).json()["globalSystemPrompt"]["systemPrompt"] == "Mine"


def _without_none(value):
    if not isinstance(value, dict):
        return value
    return {k: _without_none(v) for k, v in value.items() if v is not None}
