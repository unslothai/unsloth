# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import time

from .factory_base import Factory, seeder

PROVIDER_ID = "prov-openai-config"
MIGRATE_PROVIDER_ID = "prov-openai-migrate"
WINDOW_PROVIDER_ID = "prov-openai-window"
WINDOW_MODEL = "prov-window-model"
CODEX_PROVIDER_ID = "prov-codex-config"
CODEX_FLOW_ID = "prov-codex-flow"
COPILOT_PROVIDER_ID = "prov-copilot-config"
COPILOT_FLOW_ID = "prov-copilot-flow"
MCP_SERVER_ID = "prov-mcp-server"
MCP_PROBE_ID = "prov-mcp-probe"
PROMPT_ENTRY_ID = "prov-prompt-entry"
PROMPT_LIST_ID = "prov-prompt-list"
RETIRABLE_USERNAME = "prov-retirable"
LINKED_INSTANCE_NAME = "matrix-link"
RENAMABLE_USERNAMES = ("prov-renamable", "prov-renamed")

SENTINEL = "prov-sentinel café / 日本語"
EDITED = "prov-edited"
SAVED_API_KEY = "prov-saved-api-key"
MIGRATED_API_KEY = "prov-migrated-api-key"

# Managed accounts may only hold a public HTTP MCP address.
MCP_URL = "http://8.8.8.8:9/mcp"

# Filled by the seeder: must be encrypted with this process's RSA key.
MIGRATION_BODY: dict = {"encrypted_api_key": ""}


def _encrypt_api_key(plaintext: str) -> str:
    import base64

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    from core.inference import key_exchange

    if key_exchange.get_public_key_fingerprint() is None:
        key_exchange.init_key_pair()
    public_key = serialization.load_pem_public_key(key_exchange.get_public_key_pem().encode())
    ciphertext = public_key.encrypt(
        plaintext.encode("utf-8"),
        padding.OAEP(
            mgf = padding.MGF1(algorithm = hashes.SHA256()),
            algorithm = hashes.SHA256(),
            label = None,
        ),
    )
    return base64.b64encode(ciphertext).decode("ascii")


def _create_provider(
    provider_id: str,
    provider_type: str,
    display_name: str,
    models: tuple[str, ...] = (),
) -> None:
    from core.inference.providers import get_base_url
    from storage import providers_db

    providers_db.delete_provider(provider_id)
    providers_db.create_provider(
        id = provider_id,
        provider_type = provider_type,
        display_name = display_name,
        base_url = get_base_url(provider_type),
        models = list(models),
        available_models = list(models),
    )


def _drop_in_process_flows(provider_id: str) -> None:
    from core.inference import openai_codex_auth as codex_auth
    for flow_id, flow in list(codex_auth._flows.items()):
        if flow.provider_id != provider_id:
            continue
        codex_auth._flows.pop(flow_id, None)
        for task in (flow.task, flow.cleanup_task):
            if task is not None:
                try:
                    task.cancel()
                except Exception:
                    pass
        if flow.server is not None:
            try:
                flow.server.close()
            except Exception:
                pass
            flow.server = None


@seeder("prov-provider")
def seed_provider(account) -> dict[str, str]:
    from storage import credential_secrets
    from utils.account_context import run_as

    run_as(account, _create_provider, PROVIDER_ID, "openai", SENTINEL)
    run_as(account, credential_secrets.save_provider_api_key, PROVIDER_ID, SAVED_API_KEY)
    return {"provider_id": PROVIDER_ID}


@seeder("prov-provider-without-key")
def seed_provider_without_key(account) -> dict[str, str]:
    from utils.account_context import run_as

    run_as(account, _create_provider, MIGRATE_PROVIDER_ID, "openai", SENTINEL)
    MIGRATION_BODY["encrypted_api_key"] = _encrypt_api_key(MIGRATED_API_KEY)
    return {"provider_id": MIGRATE_PROVIDER_ID}


@seeder("prov-provider-with-model")
def seed_provider_with_model(account) -> dict[str, str]:
    from utils.account_context import run_as

    # openai reports no served window, so the route answers without a network read.
    run_as(account, _create_provider, WINDOW_PROVIDER_ID, "openai", SENTINEL, (WINDOW_MODEL,))
    return {"provider_id": WINDOW_PROVIDER_ID}


@seeder("prov-codex-provider")
def seed_codex_provider(account) -> dict[str, str]:
    from utils.account_context import run_as

    run_as(account, _create_provider, CODEX_PROVIDER_ID, "openai_codex", SENTINEL)
    _drop_in_process_flows(CODEX_PROVIDER_ID)
    return {"provider_id": CODEX_PROVIDER_ID}


@seeder("prov-codex-connected")
def seed_codex_connected(account) -> dict[str, str]:
    from core.inference import openai_codex_auth as codex_auth
    from utils.account_context import run_as

    run_as(account, _create_provider, CODEX_PROVIDER_ID, "openai_codex", SENTINEL)
    _drop_in_process_flows(CODEX_PROVIDER_ID)
    run_as(
        account,
        codex_auth.save_oauth_bundle,
        CODEX_PROVIDER_ID,
        {
            "access_token": "prov-access-token",
            "refresh_token": "prov-refresh-token",
            "expires_at": 4102444800,
            "account_id": "prov-chatgpt-account",
        },
    )
    return {"provider_id": CODEX_PROVIDER_ID}


@seeder("prov-codex-flow")
def seed_codex_flow(account) -> dict[str, str]:
    import time

    from core.inference import openai_codex_auth as codex_auth
    from utils.account_context import run_as

    run_as(account, _create_provider, CODEX_PROVIDER_ID, "openai_codex", SENTINEL)
    _drop_in_process_flows(CODEX_PROVIDER_ID)
    now = time.time()
    flow = codex_auth.OAuthFlow(
        id = CODEX_FLOW_ID,
        provider_id = CODEX_PROVIDER_ID,
        method = "browser",
        created_at = now,
        expires_at = now + 900,
        state = "prov-oauth-state",
        verifier = "prov-oauth-verifier",
        redirect_uri = "http://localhost:1455/auth/callback",
        authorization_url = "https://auth.openai.com/oauth/authorize?state=prov-oauth-state",
        status = "pending",
        marker = "prov-oauth-marker",
    )
    run_as(
        account,
        codex_auth.save_oauth_flow_marker,
        CODEX_PROVIDER_ID,
        "prov-oauth-marker",
        flow,
    )
    return {"provider_id": CODEX_PROVIDER_ID, "flow_id": CODEX_FLOW_ID}


def _seed_copilot(
    account,
    *,
    flow: dict | None = None,
    bundle: dict | None = None,
) -> None:
    from routes import github_copilot_auth as copilot_auth
    from storage import credential_secrets
    from utils.account_context import run_as

    run_as(account, _create_provider, COPILOT_PROVIDER_ID, "github_copilot", SENTINEL)
    for kind, value in ((copilot_auth.FLOW_KIND, flow), (copilot_auth.OAUTH_KIND, bundle)):
        if value is not None:
            run_as(
                account,
                credential_secrets.upsert_secret,
                kind,
                COPILOT_PROVIDER_ID,
                json.dumps(value),
            )


def _copilot_flow(next_poll_in: float) -> dict:
    now = time.time()
    return {
        "id": COPILOT_FLOW_ID,
        "device_code": "prov-device-code",
        "client_id": "prov-client-id",
        "expires_at": now + 900,
        "interval": 5,
        "next_poll": now + next_poll_in,
    }


@seeder("prov-copilot-provider")
def seed_copilot_provider(account) -> dict[str, str]:
    _seed_copilot(account)
    return {"provider_id": COPILOT_PROVIDER_ID}


@seeder("prov-copilot-connected")
def seed_copilot_connected(account) -> dict[str, str]:
    _seed_copilot(
        account,
        bundle = {
            "client_id": "prov-client-id",
            "access_token": "prov-access-token",
            "expires_at": None,
            "refresh_token": None,
            "refresh_expires_at": None,
        },
    )
    return {"provider_id": COPILOT_PROVIDER_ID}


@seeder("prov-copilot-flow")
def seed_copilot_flow(account) -> dict[str, str]:
    # The next poll is due later, so the route answers from the stored flow without calling GitHub.
    _seed_copilot(account, flow = _copilot_flow(next_poll_in = 900))
    return {"provider_id": COPILOT_PROVIDER_ID, "flow_id": COPILOT_FLOW_ID}


@seeder("prov-mcp-refresh")
def seed_mcp_refresh(account) -> dict[str, str]:
    from storage import mcp_servers_db
    from utils.account_context import run_as

    run_as(
        account,
        mcp_servers_db.create_server,
        MCP_SERVER_ID,
        SENTINEL,
        MCP_URL,
        headers_json = None,
        is_enabled = False,
        use_oauth = False,
    )
    return {"server_id": MCP_SERVER_ID}


MCP_OAUTH_SERVER_ID = "prov-mcp-oauth"
MCP_FLOW_ID = "prov-mcp-flow"
GOOGLE_APPROVAL_ID = "prov-google-approval"
GOOGLE_SESSION_ID = "prov-google-session"


@seeder("prov-mcp-oauth")
def seed_mcp_oauth(account) -> dict[str, str]:
    from storage import mcp_servers_db
    from utils.account_context import run_as

    run_as(
        account,
        mcp_servers_db.create_server,
        MCP_OAUTH_SERVER_ID,
        SENTINEL,
        MCP_URL,
        headers_json = None,
        is_enabled = False,
        use_oauth = True,
    )
    return {"server_id": MCP_OAUTH_SERVER_ID}


@seeder("prov-mcp-flow")
def seed_mcp_flow(account) -> dict[str, str]:
    from core.inference import mcp_connectors
    from utils.account_context import run_as

    def make():
        return mcp_connectors.SignInFlow(
            server_id = MCP_OAUTH_SERVER_ID,
            redirect_uri = "http://127.0.0.1:8888" + mcp_connectors.OAUTH_CALLBACK_PATH,
            server_name = SENTINEL,
            id = MCP_FLOW_ID,
            status = "waiting",
            authorization_url = "https://auth.example.test/authorize?state=prov",
        )

    mcp_connectors._flows[MCP_FLOW_ID] = run_as(account, make)
    return {"flow_id": MCP_FLOW_ID}


@seeder("prov-mcp-dropbox-flow")
def seed_mcp_dropbox_flow(account) -> dict[str, str]:
    from concurrent.futures import Future

    from core.inference import mcp_connectors

    params = seed_mcp_flow(account)
    flow = mcp_connectors._flows[params["flow_id"]]
    flow.dropbox_code_required = True
    flow.callback = Future()
    return params


@seeder("prov-google-approval")
def seed_google_approval(account) -> dict[str, str]:
    from state import tool_approvals
    from utils.account_context import run_as

    run_as(
        account,
        tool_approvals.begin_tool_decision,
        GOOGLE_SESSION_ID,
        GOOGLE_APPROVAL_ID,
        google_preview = {"summary": SENTINEL},
    )
    return {"approval_id": GOOGLE_APPROVAL_ID}


@seeder("prov-mcp-probe")
def seed_mcp_probe(account) -> dict[str, str]:
    from concurrent.futures import Future

    from models.mcp_servers import McpServerProbeResult
    from routes import mcp_servers as routes_mcp

    probe = Future()
    probe.set_result(McpServerProbeResult(ok = True, tool_count = 1))
    routes_mcp._signin_probes[MCP_PROBE_ID] = (account.account_id, probe)
    return {"probe_id": MCP_PROBE_ID}


@seeder("prov-prompt-entry")
def seed_prompt_entry(account) -> dict[str, str]:
    from storage import studio_db
    from utils.account_context import run_as

    run_as(
        account,
        studio_db.upsert_prompt_entry,
        {
            "id": PROMPT_ENTRY_ID,
            "name": SENTINEL,
            "text": SENTINEL,
            "createdAt": 1000,
            "updatedAt": 1000,
        },
    )
    return {"entry_id": PROMPT_ENTRY_ID}


@seeder("prov-prompt-list")
def seed_prompt_list(account) -> dict[str, str]:
    from storage import studio_db
    from utils.account_context import run_as

    run_as(
        account,
        studio_db.upsert_prompt_list,
        {
            "id": PROMPT_LIST_ID,
            "name": SENTINEL,
            "items": [PROMPT_ENTRY_ID],
            "createdAt": 1000,
            "updatedAt": 1000,
        },
    )
    return {"list_id": PROMPT_LIST_ID}


@seeder("prov-account")
def seed_account(account) -> dict[str, str]:
    return {"account_id": account.account_id}


@seeder("prov-renamable-account")
def seed_renamable_account(account) -> dict[str, str]:
    from auth import storage

    for row in storage.list_accounts():
        if row["username"] in RENAMABLE_USERNAMES:
            storage.delete_account(row["account_id"], lambda _context: None)
    issued = storage.issue_account_setup_code(username = RENAMABLE_USERNAMES[0])
    return {"account_id": issued["account"]["account_id"]}


@seeder("prov-retirable-account")
def seed_retirable_account(account) -> dict[str, str]:
    """A managed account of its own, whose deletion retires a private root the matrix's unchanged-workspace assertion would misread as erased."""
    from auth import storage
    from storage import studio_db
    from utils.account_context import AccountContext, run_as

    for row in storage.list_accounts():
        if row["username"] == RETIRABLE_USERNAME:
            storage.delete_account(row["account_id"], lambda _context: None)
    issued = storage.issue_account_setup_code(username = RETIRABLE_USERNAME)
    account_id = issued["account"]["account_id"]
    run_as(AccountContext(account_id, RETIRABLE_USERNAME, "user"), studio_db.list_prompt_entries)
    return {"account_id": account_id}


@seeder("prov-linked-instance")
def seed_linked_instance(account) -> dict[str, str]:
    from storage import linked_instances_db
    from utils.account_context import OWNER, run_as

    stale = run_as(OWNER, linked_instances_db.get_instance_by_name, LINKED_INSTANCE_NAME)
    if stale is not None:
        run_as(OWNER, linked_instances_db.delete_instance, stale["id"])
    row = run_as(
        OWNER,
        linked_instances_db.create_instance,
        LINKED_INSTANCE_NAME,
        "http://127.0.0.1:9",
        "sk-matrix",
    )
    return {"instance_id": row["id"]}


PROMPT_ENTRY_BODY = {
    "id": PROMPT_ENTRY_ID,
    "name": EDITED,
    "text": EDITED,
    "createdAt": 1000,
    "updatedAt": 2000,
}
PROMPT_LIST_BODY = {
    "id": PROMPT_LIST_ID,
    "name": EDITED,
    "items": [PROMPT_ENTRY_ID],
    "createdAt": 1000,
    "updatedAt": 2000,
}

_PROMPT_UPSERT_REASON = (
    "PUT is an upsert keyed only by id inside the caller's own database, so a foreign caller "
    "writes its own row and never sees alice's; the snapshot proves hers is untouched"
)
_COPILOT_START_REASON = (
    "the test build configures no GitHub OAuth client id, so the owning account gets the 503 "
    "that precedes any device-code request to GitHub; every other caller is refused by "
    "_require_provider before that"
)
_PROMPT_DELETE_REASON = (
    "DELETE is an idempotent no-op scoped to the caller's own database, so a foreign caller "
    "gets 204 after deleting nothing; the snapshot proves alice's row survived"
)
_PROVIDER_DELETE_OWNER_REASON = (
    "the owner is not a managed account, so its delete falls through to the idempotent path "
    "and removes nothing from its own database"
)
_ACCOUNTS_DELETE_REASON = (
    "owner administration route behind require_owner, inverted like its siblings; the target is "
    "a disposable account because a real owner delete renames the target's whole private root"
)
_ACCOUNTS_RENAME_REASON = (
    "owner administration route behind require_owner, inverted like its siblings; the target is "
    "a disposable account because a rename signs the target out"
)
_ACCOUNTS_SELF_REASON = (
    "owner administration route behind require_owner, so the contract inverts: the owner "
    "succeeds against alice, both managed accounts are refused, and it cannot administer itself"
)
_SPEECH_MODELS_REASON = (
    "a saved key would send the lookup to api.openai.com, so the keyless connection's 400 "
    "shows the caller reached alice's row; every other caller is refused before that"
)

_LINKED_INSTANCE_REASON = (
    "owner administration route behind require_installation_owner, inverted like the accounts "
    "routes: the registry lives in the owner's database, so the owner succeeds and both managed "
    "accounts are refused"
)
_LINKED_INSTANCE_NETWORK = (
    "owner-only and forwards to the linked machine's URL, so a success needs a live remote "
    "Unsloth; the PATCH and DELETE factories cover the same owner guard"
)

FACTORIES = {
    "routes.linked_instances:PATCH:/{instance_id}": Factory(
        "prov-linked-instance",
        {"allow_tools": True},
        owner = (200,),
        right = (403,),
        wrong = (403,),
        reason = _LINKED_INSTANCE_REASON,
    ),
    "routes.linked_instances:DELETE:/{instance_id}": Factory(
        "prov-linked-instance",
        owner = (200,),
        right = (403,),
        wrong = (403,),
        reason = _LINKED_INSTANCE_REASON,
    ),
    "routes.providers:PUT:/{provider_id}": Factory(
        "prov-provider", {"display_name": EDITED}, fragment = EDITED
    ),
    "routes.providers:DELETE:/{provider_id}": Factory(
        "prov-provider",
        success = 204,
        owner = (204,),
        reason = _PROVIDER_DELETE_OWNER_REASON,
    ),
    "routes.providers:PUT:/{provider_id}/api-key/migrate": Factory(
        "prov-provider-without-key",
        MIGRATION_BODY,
        fragment = '"has_api_key":true',
    ),
    "routes.providers:POST:/{provider_id}/served-window": Factory(
        "prov-provider-with-model",
        query = {"model": WINDOW_MODEL},
        fragment = '"context_length":null',
    ),
    "routes.providers:GET:/{provider_id}/speech-models": Factory(
        "prov-provider-without-key",
        success = 400,
        fragment = "Save an OpenAI API key",
        reason = _SPEECH_MODELS_REASON,
    ),
    "routes.providers:GET:/{provider_id}/voices": Factory("prov-provider", fragment = '"id":"alloy"'),
    "routes.openai_codex_auth:GET:/{provider_id}/codex/usage": Factory(
        "prov-codex-provider", fragment = '"windows":[]'
    ),
    "routes.openai_codex_auth:GET:/{provider_id}/codex/models": Factory(
        "prov-codex-provider", fragment = '"source":"curated"'
    ),
    "routes.openai_codex_auth:POST:/{provider_id}/oauth/start": Factory(
        "prov-codex-provider",
        {"method": "browser"},
        fragment = '"status":"pending"',
    ),
    "routes.openai_codex_auth:DELETE:/{provider_id}/oauth": Factory(
        "prov-codex-connected", success = 204
    ),
    "routes.openai_codex_auth:GET:/{provider_id}/oauth/flows/{flow_id}": Factory(
        "prov-codex-flow", fragment = CODEX_FLOW_ID
    ),
    "routes.openai_codex_auth:DELETE:/{provider_id}/oauth/flows/{flow_id}": Factory(
        "prov-codex-flow", success = 204
    ),
    "routes.github_copilot_auth:POST:/{provider_id}/github/start": Factory(
        "prov-copilot-provider",
        success = 503,
        reason = _COPILOT_START_REASON,
    ),
    "routes.github_copilot_auth:POST:/{provider_id}/github/flows/{flow_id}/poll": Factory(
        "prov-copilot-flow", fragment = '"status":"pending"'
    ),
    "routes.github_copilot_auth:DELETE:/{provider_id}/github/flows/{flow_id}": Factory(
        "prov-copilot-flow", success = 204
    ),
    "routes.github_copilot_auth:DELETE:/{provider_id}/github": Factory(
        "prov-copilot-connected", success = 204
    ),
    "routes.mcp_servers:POST:/{server_id}/refresh": Factory(
        "prov-mcp-refresh", fragment = '"ok":false'
    ),
    "routes.mcp_servers:POST:/{server_id}/oauth/start": Factory(
        "prov-mcp-oauth",
        {"callback_url": "http://127.0.0.1:8888/elsewhere"},
        success = 400,
        fragment = "must end with",
    ),
    "routes.mcp_servers:POST:/{server_id}/oauth/sign-out": Factory(
        "prov-mcp-oauth", fragment = '"use_oauth":true'
    ),
    "routes.mcp_servers:GET:/oauth/flows/{flow_id}": Factory(
        "prov-mcp-flow", fragment = '"status":"waiting"'
    ),
    "routes.mcp_servers:POST:/oauth/flows/{flow_id}/dropbox-code": Factory(
        "prov-mcp-dropbox-flow", {"code": "fixture-code"}, success = 204
    ),
    "routes.mcp_servers:DELETE:/oauth/flows/{flow_id}": Factory(
        "prov-mcp-flow",
        success = 204,
        owner = (204,),
        wrong = (204,),
        reason = "cancel answers 204 for any id; get_flow's account check leaves another account's flow running",
    ),
    "routes.mcp_servers:GET:/connectors/google-approval/{approval_id}": Factory(
        "prov-google-approval",
        query = {"session_id": GOOGLE_SESSION_ID},
        fragment = '"summary"',
    ),
    "routes.mcp_servers:POST:/connectors/google-approval/{approval_id}": Factory(
        "prov-google-approval",
        {"session_id": GOOGLE_SESSION_ID, "decision": "deny"},
        success = 204,
    ),
    "routes.mcp_servers:GET:/probes/{probe_id}": Factory("prov-mcp-probe", fragment = '"ok":true'),
    "routes.prompts:PUT:/entries/{entry_id}": Factory(
        "prov-prompt-entry",
        PROMPT_ENTRY_BODY,
        fragment = EDITED,
        owner = (200,),
        wrong = (200,),
        reason = _PROMPT_UPSERT_REASON,
    ),
    "routes.prompts:DELETE:/entries/{entry_id}": Factory(
        "prov-prompt-entry",
        success = 204,
        owner = (204,),
        wrong = (204,),
        reason = _PROMPT_DELETE_REASON,
    ),
    "routes.prompts:PUT:/lists/{list_id}": Factory(
        "prov-prompt-list",
        PROMPT_LIST_BODY,
        fragment = EDITED,
        owner = (200,),
        wrong = (200,),
        reason = _PROMPT_UPSERT_REASON,
    ),
    "routes.prompts:DELETE:/lists/{list_id}": Factory(
        "prov-prompt-list",
        success = 204,
        owner = (204,),
        wrong = (204,),
        reason = _PROMPT_DELETE_REASON,
    ),
    "routes.accounts:PATCH:/{account_id}": Factory(
        "prov-account",
        {"is_active": False},
        owner = (200,),
        right = (403,),
        wrong = (403,),
        self_expected = (400,),
        reason = _ACCOUNTS_SELF_REASON,
    ),
    "routes.accounts:DELETE:/{account_id}": Factory(
        "prov-retirable-account",
        success = 204,
        owner = (204,),
        right = (403,),
        wrong = (403,),
        reason = _ACCOUNTS_DELETE_REASON,
    ),
    "routes.accounts:POST:/{account_id}/setup-code": Factory(
        "prov-account",
        owner = (200,),
        right = (403,),
        wrong = (403,),
        self_expected = (400,),
        reason = _ACCOUNTS_SELF_REASON,
    ),
    "routes.accounts:PUT:/{account_id}/username": Factory(
        "prov-renamable-account",
        {"username": RENAMABLE_USERNAMES[1]},
        owner = (200,),
        right = (403,),
        wrong = (403,),
        reason = _ACCOUNTS_RENAME_REASON,
    ),
    "routes.accounts:PUT:/{account_id}/model-access": Factory(
        "prov-account",
        {"model_allowlist": ["unsloth/*"]},
        owner = (200,),
        right = (403,),
        wrong = (403,),
        self_expected = (400,),
        reason = _ACCOUNTS_SELF_REASON,
    ),
}


SKIPPED = {
    "routes.openai_codex_auth:POST:/{provider_id}/oauth/flows/{flow_id}/complete": (
        "completing a flow exchanges the pasted authorization code with auth.openai.com"
    ),
    "routes.linked_instances:POST:/{instance_id}/test": _LINKED_INSTANCE_NETWORK,
    "routes.colab_launch:POST:/sessions/{session}/stop": (
        "a Colab session is the installation's rented VM, not an account's object, and the route "
        "is owner-only (require_installation_owner), so no account owns it"
    ),
}
