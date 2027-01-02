# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from auth import storage
from utils.account_context import run_as
from utils.paths import workspace_root

from .factory_base import Factory, call_seeder, format_path, merge, seeder
from .seed import MESSAGE_ID, SENTINEL, THREAD_ID, seed_studio_db

PROJECT_ID = "matrix-project"
RUN_ID = "matrix-run"
SERVER_ID = "matrix-server"
EDITED = "matrix-edited"
MESSAGE = {
    "id": MESSAGE_ID,
    "threadId": THREAD_ID,
    "role": "user",
    "content": [{"type": "text", "text": SENTINEL}],
    "createdAt": 1000,
}

__all__ = ["Factory", "FACTORIES", "SKIPPED", "format_path", "seed_resource", "snapshot_resource"]


def studio_db_path(account) -> Path:
    return run_as(account, workspace_root) / "studio.db"


def studio_connection(account):
    return closing(sqlite3.connect(studio_db_path(account)))


@seeder("chat")
def seed_chat(account) -> dict[str, str]:
    with studio_connection(account) as conn:
        conn.execute(
            "INSERT INTO chat_threads (id,title,model_type,created_at,updated_at) VALUES (?,?,?,1000,1000)",
            (THREAD_ID, SENTINEL, "base"),
        )
        conn.execute(
            "INSERT INTO chat_messages (id,thread_id,role,content_json,created_at) VALUES (?,?,?,?,1000)",
            (MESSAGE_ID, THREAD_ID, "user", json.dumps(MESSAGE["content"])),
        )
        conn.commit()
    return {"thread_id": THREAD_ID, "message_id": MESSAGE_ID}


@seeder("project")
def seed_project(account) -> dict[str, str]:
    root = run_as(account, workspace_root) / "projects" / PROJECT_ID
    (root / "sandbox").mkdir(parents = True, exist_ok = True)
    with studio_connection(account) as conn:
        conn.execute(
            "INSERT INTO chat_projects (id,name,root_path,created_at,updated_at) VALUES (?,?,?,1000,1000)",
            (PROJECT_ID, SENTINEL, str(root)),
        )
        conn.commit()
    return {"project_id": PROJECT_ID}


@seeder("project-files")
def seed_project_files(account) -> dict[str, str]:
    from core.inference.tools import _get_workdir, project_session_id

    params = seed_project(account)
    # A managed account never uses the project's host path, so use its own sandbox.
    sandbox = Path(run_as(account, _get_workdir, project_session_id(PROJECT_ID)))
    notes = sandbox / "notes.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL = os.devnull, GIT_CONFIG_NOSYSTEM = "1")
    # Auto maintenance is off because its background lock file races the snapshots.
    config = ["-c", "maintenance.auto=false", "-c", "user.name=matrix"]
    config += ["-c", "user.email=matrix@example.invalid"]
    notes.write_text("before\n", encoding = "utf-8")
    for args in (["init", "-q"], ["add", "notes.txt"], ["commit", "-q", "-m", "seed"]):
        subprocess.run(
            ["git", *config, *args], cwd = sandbox, env = env, check = True, capture_output = True
        )
    notes.write_text(f"{SENTINEL}\n", encoding = "utf-8")
    return params


@seeder("training")
def seed_training(account) -> dict[str, str]:
    with studio_connection(account) as conn:
        conn.execute(
            "INSERT INTO training_runs (id,status,model_name,dataset_name,config_json,started_at,display_name) "
            "VALUES (?,'completed','local/model','local/dataset','{}','2026-01-01T00:00:00+00:00',?)",
            (RUN_ID, SENTINEL),
        )
        conn.commit()
    return {"run_id": RUN_ID}


@seeder("api-key")
def seed_api_key(account) -> dict[str, str]:
    _, row = storage.create_api_key(account.username, name = SENTINEL)
    return {"key_id": str(row["id"])}


@seeder("translate-history")
def seed_translate_history(account) -> dict[str, str]:
    from utils.translate_history_settings import add_translate_history

    entry = {"id": "matrix-translation", "at": 1, "target": "fr", "from": None, "model": None}
    run_as(account, add_translate_history, {**entry, "source": SENTINEL, "output": SENTINEL})
    return {"entry_id": entry["id"]}


@seeder("mcp")
def seed_mcp(account) -> dict[str, str]:
    from storage import mcp_servers_db
    run_as(
        account,
        mcp_servers_db.create_server,
        SERVER_ID,
        SENTINEL,
        "http://8.8.8.8:9/mcp",
        headers_json = None,
        is_enabled = False,
        use_oauth = False,
    )
    return {"server_id": SERVER_ID}


@seeder("mcp-app-data")
def seed_mcp_app_data(account) -> dict[str, str]:
    from storage import mcp_servers_db

    params = seed_mcp(account)
    remembered = {"tool_permissions_json": json.dumps({"send": "allow"})}
    run_as(account, mcp_servers_db.update_server, SERVER_ID, remembered)
    return params


SKILL_NAME = "matrix-skill"


@seeder("skill")
def seed_skill(account) -> dict[str, str]:
    from core.inference import skills as skills_module

    if account.is_owner:
        root = skills_module._owner_home() / ".agents" / "skills" / SKILL_NAME
    else:
        root = run_as(account, workspace_root) / "skills" / SKILL_NAME
    root.mkdir(parents = True, exist_ok = True)
    # Quoted: the sentinel carries a colon.
    (root / "SKILL.md").write_text(
        f"---\nname: {SKILL_NAME}\ndescription: {json.dumps(SENTINEL, ensure_ascii = False)}\n"
        "---\nInstructions\n",
        encoding = "utf-8",
    )
    from routes.inference import _invalidate_agent_skills_cache

    _invalidate_agent_skills_cache()
    return {"name": SKILL_NAME}


# An absent name: opening the seeded skill would put a window on a developer's desktop.
_SKILL_ON_DESKTOP = Factory(
    "skill",
    absent = SENTINEL,
    right = (403,),
    wrong = (403,),
    self_expected = (404,),
    reason = "owner-only route: a managed account gets 403 before any skill is looked up",
    extra_params = {"name": "matrix-absent"},
)


@seeder("energy-archive")
def seed_energy_archive(account, app):
    from utils import energy_archives
    from utils.energy_math import empty_sum, new_book
    from utils.energy_service import EnergyService
    from utils.energy_store import EnergyStore

    # Store the shared test meter under the seeded workspace so the denial snapshot includes it.
    store = EnergyStore(run_as(account, workspace_root) / "meter.db")
    app.state.energy = EnergyService(store, None, None)
    plan = dict(
        enabled = False,
        mode = "gpu",
        currency = "EUR",
        rates = ["2"],
        slots = [dict(start = "00:00", zone = 0)],
        extra = 0,
        efficiency = 100,
    )
    history = new_book()
    row = dict(empty_sum(), seconds = 60, gpu = 0.01, kwh = 0.01, cost = 0.02)
    history["days"]["2026-01-02"] = dict(sum = row, run = dict(row), session = "matrix")
    data = dict(plan = plan, timezone = "UTC", revision = 1, history = history)
    with store.batch() as db:
        energy_archives.archive(db, account.account_id, data, "legacy")
    (archive,) = store.archives(account.account_id)
    return {"archive_id": archive["id"]}


CORE_FACTORIES = {
    "routes.energy:GET:/archive/{archive_id}": Factory(
        "energy-archive", fragment = "2026-01-02", absent = "2026-01-02"
    ),
    "routes.energy:POST:/archive/{archive_id}/delete": Factory(
        "energy-archive",
        body = {"from": "2026-01-02", "to": "2026-01-02", "expected": 1},
        fragment = '"archives":[]',
        absent = "2026-01-02",
    ),
    "routes.settings:DELETE:/translate-history/{entry_id}": Factory(
        "translate-history",
        fragment = '"entries":[]',
        absent = SENTINEL,
        owner = (200,),
        wrong = (200,),
        reason = "deleting an id the caller does not have leaves its own list unchanged and returns it",
    ),
    "routes.chat_history:GET:/threads/{thread_id}": Factory("chat", fragment = SENTINEL),
    "routes.chat_history:PATCH:/threads/{thread_id}": Factory(
        "chat", {"title": EDITED}, fragment = EDITED
    ),
    "routes.chat_history:GET:/threads/{thread_id}/messages": Factory("chat", fragment = SENTINEL),
    "routes.chat_history:POST:/threads/{thread_id}/messages:after": Factory(
        "chat", {"after": "", "pageBytes": 1_000_000}
    ),
    "routes.chat_history:POST:/threads/{thread_id}/messages:changed": Factory(
        "chat", {"known": {}, "pageBytes": 1_000_000}, fragment = SENTINEL
    ),
    "routes.chat_history:GET:/threads/{thread_id}/messages/{message_id}": Factory(
        "chat", fragment = SENTINEL
    ),
    "routes.chat_history:PUT:/threads/{thread_id}/messages/{message_id}": Factory(
        "chat", MESSAGE, fragment = SENTINEL
    ),
    "routes.chat_history:PUT:/threads/{thread_id}/messages": Factory(
        "chat", {"messages": [MESSAGE]}, fragment = SENTINEL
    ),
    "routes.chat_history:GET:/projects/{project_id}": Factory("project", fragment = SENTINEL),
    "routes.chat_history:GET:/projects/{project_id}/instructions": Factory(
        "project", fragment = '"source":"text"'
    ),
    "routes.chat_history:GET:/projects/{project_id}/files": Factory("project"),
    "routes.chat_history:GET:/projects/{project_id}/files/search": Factory(
        "project", query = {"q": "notes"}
    ),
    "routes.chat_history:GET:/projects/{project_id}/files/content": Factory(
        "project-files", fragment = SENTINEL, query = {"path": "notes.txt"}
    ),
    "routes.chat_history:GET:/projects/{project_id}/changes": Factory("project"),
    "routes.chat_history:GET:/projects/{project_id}/changes/diff": Factory(
        "project-files", fragment = SENTINEL, query = {"path": "notes.txt"}
    ),
    "routes.chat_history:PATCH:/projects/{project_id}": Factory(
        "project", {"name": EDITED}, fragment = EDITED
    ),
    "routes.chat_history:DELETE:/projects/{project_id}/working-folder": Factory(
        "project", fragment = SENTINEL
    ),
    "routes.chat_history:PUT:/projects/{project_id}/working-folder": Factory(
        "project",
        {"nativePathLease": "matrix"},
        right = (403,),
        wrong = (403,),
        # No desktop grant can be minted here, so the owner's request stops at the grant check.
        self_expected = (400,),
        reason = "owner-only route: a managed account gets 403 whether or not the project is its own",
    ),
    "routes.training_history:GET:/runs/{run_id}": Factory("training", fragment = SENTINEL),
    "routes.training_history:PATCH:/runs/{run_id}": Factory(
        "training", {"display_name": EDITED}, fragment = EDITED
    ),
    "routes.auth:DELETE:/api-keys/{key_id}": Factory("api-key"),
    "routes.auth:PATCH:/api-keys/{key_id}": Factory(
        "api-key", {"access": "inference"}, fragment = "inference"
    ),
    "routes.mcp_servers:PUT:/{server_id}": Factory(
        "mcp", {"display_name": EDITED}, fragment = EDITED
    ),
    "routes.mcp_servers:DELETE:/{server_id}": Factory("mcp", success = 204),
    "routes.mcp_servers:POST:/{server_id}/clear-data": Factory("mcp-app-data", success = 204),
    "routes.mcp_servers:GET:/{server_id}/ui-resource": Factory(
        "mcp", success = 400, query = {"uri": "ui://matrix/app.html"}
    ),
    "routes.mcp_servers:POST:/{server_id}/ui-tool-call": Factory(
        "mcp", {"tool_name": "refresh"}, success = 400
    ),
    "routes.mcp_servers:GET:/{server_id}/tools": Factory("mcp", success = 409),
    "routes.skills:PUT:/{name}/enabled": Factory(
        "skill", {"enabled": False}, fragment = SKILL_NAME, absent = SENTINEL
    ),
    "routes.skills:GET:/{name}": Factory("skill", fragment = SENTINEL, absent = SENTINEL),
    "routes.skills:GET:/{name}/source": Factory("skill", fragment = SENTINEL, absent = SENTINEL),
    "routes.skills:PUT:/{name}/source": Factory(
        "skill",
        {"content": f"---\nname: {SKILL_NAME}\ndescription: {EDITED}\n---\nInstructions\n"},
        fragment = EDITED,
        absent = SENTINEL,
    ),
    "routes.skills:POST:/{name}/open": _SKILL_ON_DESKTOP,
    "routes.skills:POST:/{name}/reveal": _SKILL_ON_DESKTOP,
    # A managed account cannot have a project folder; test_project_skills covers the owner's.
    "routes.skills:GET:/projects/{project_id}/folder": Factory(
        "project", fragment = '"skills":[]', absent = SENTINEL
    ),
    "routes.skills:GET:/{name}/export": Factory("skill", fragment = SKILL_NAME),
    "routes.skills:PUT:/{name}": Factory(
        "skill",
        {"description": EDITED, "instructions": "Instructions"},
        fragment = EDITED,
        absent = SENTINEL,
    ),
    "routes.skills:DELETE:/{name}": Factory("skill", success = 204, absent = SENTINEL),
}


from . import (  # noqa: E402  domain tables import Factory and register their seeders first
    factories_characters,
    factories_chat,
    factories_git,
    factories_library,
    factories_media,
    factories_providers,
    factories_rag,
    factories_runs,
    factories_scheduled_tasks,
    factories_training,
)

DOMAINS = (
    factories_characters,
    factories_chat,
    factories_git,
    factories_library,
    factories_media,
    factories_providers,
    factories_rag,
    factories_runs,
    factories_scheduled_tasks,
    factories_training,
)

FACTORIES = merge(CORE_FACTORIES, *(domain.FACTORIES for domain in DOMAINS))

SKIPPED = merge(*(domain.SKIPPED for domain in DOMAINS))


@functools.cache
def _empty_studio_db() -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "studio.db"
        seed_studio_db(path, populated = False)
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript("""
                CREATE TABLE mcp_servers (
                    id TEXT PRIMARY KEY, display_name TEXT NOT NULL, url TEXT NOT NULL,
                    headers_json TEXT, is_enabled INTEGER NOT NULL DEFAULT 1,
                    use_oauth INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
            """)
        assert not path.with_name("studio.db-wal").exists()
        return path.read_bytes()


def initialize_workspaces(accounts: dict) -> None:
    for account in accounts.values():
        path = run_as(account, workspace_root) / "studio.db"
        path.parent.mkdir(parents = True, exist_ok = True)
        assert not path.exists()
        path.write_bytes(_empty_studio_db())


def seed_resource(
    factory: Factory,
    account,
    actor: str = "right",
    *,
    app,
) -> dict[str, str]:
    params = dict(call_seeder(factory.name, account, actor, app = app))
    params.update(factory.extra_params)
    return params


_VOLATILE = (".db-wal", ".db-shm", ".db-journal")


def snapshot_resource(account) -> tuple:
    """Logical snapshot avoids WAL/checkpoint differences on a read-only rejected request."""
    root: Path = run_as(account, workspace_root)
    entries = []
    for path in sorted(root.rglob("*")) if root.exists() else []:
        if not path.is_file() or path.name.endswith(_VOLATILE):
            continue
        relative = str(path.relative_to(root))
        if path.suffix == ".db":
            with closing(sqlite3.connect(path)) as conn:
                entries.append((relative, tuple(conn.iterdump())))
        else:
            entries.append((relative, hashlib.sha256(path.read_bytes()).hexdigest()))
    return tuple(entries)
