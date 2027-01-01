# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UP-2: MCP discovery relevance gate, honest no-match and auto-search sign tightening."""

import pytest

from core.inference import tools
from storage import mcp_servers_db


def _tool(
    name,
    description,
    properties = None,
):
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties or {}},
    }


HA_LABEL = _tool(
    "config__update_label_settings",
    "[Home Asistant] Update the settings of the label with the given label_id. "
    "Only the given settings change. Returns the new settings.",
    {
        "label_id": {"type": "string"},
        "name": {"type": "string"},
        "color": {"type": "string"},
        "icon": {"type": "string"},
        "description": {"type": "string"},
    },
)
HA_REPORT = _tool(
    "ha_report_issue",
    "[Home Asistant] Get diagnostics and a finished GitHub issue for a bug, agent feedback or a "
    "feature request. Use it before filing any GitHub issue about ha-mcp.",
)
HA_LIVE = _tool(
    "homeassistant__GetLiveContext",
    "[Home Asistant] Provides real-time information about the CURRENT state, value, or mode of "
    "devices, sensors, entities, or areas. Use this tool for: 1. Answering questions about current "
    "conditions (e.g., 'Is the light on?').",
    {
        "name": {"type": "string", "description": "Filter entities by name or alias."},
        "domain": {
            "type": "string",
            "description": "Filter entities by domain (e.g. 'light', 'sensor').",
        },
        "area": {"type": "string", "description": "Filter entities by area name or alias."},
    },
)
HA_LIGHT = _tool(
    "light__HassLightSet",
    "[Home Asistant] Sets the brightness percentage or color of a light",
    {"brightness": {"type": "integer", "description": "The brightness percentage of the light"}},
)
UNSLOTH_MODELS = _tool("list_models", "[Unsloth] Models this Unsloth Studio can serve.")
UNSLOTH_STATUS = _tool("studio_status", "[Unsloth] What Unsloth Studio is doing right now.")
DOCS_SEARCH = _tool("searchDocumentation", "[Unsloth Docs] Search across the documentation.")
DOCS_PAGE = _tool(
    "getPage", "[Unsloth Docs] Fetch the full markdown content of a documentation page."
)

HA_TOOLS = [HA_LABEL, HA_REPORT, HA_LIVE, HA_LIGHT]
UNSLOTH_TOOLS = [UNSLOTH_MODELS, UNSLOTH_STATUS]
DOCS_TOOLS = [DOCS_SEARCH, DOCS_PAGE]

GITHUB_PROMPT = (
    "List the open pull requests of a GitHub repository I name, using the GitHub tools. "
    "If no GitHub tool is available in this chat, name the exact setting to change and stop — "
    "do not use another method."
)


@pytest.fixture
def catalog(monkeypatch):
    servers = []
    cached = {}

    def set_catalog(entries):
        servers.clear()
        cached.clear()
        for sid, display, server_tools in entries:
            servers.append(
                {
                    "id": sid,
                    "display_name": display,
                    "url": f"https://{sid}.example/mcp",
                    "is_enabled": True,
                    "pending_setup": None,
                    "builtin_id": None,
                    "disabled_tools_json": None,
                    "allowed_tools_json": None,
                }
            )
            cached[sid] = server_tools

    monkeypatch.setattr(mcp_servers_db, "list_servers", lambda: list(servers))
    monkeypatch.setattr(tools, "get_cached_tools", lambda sid: cached.get(sid))
    token = tools._MCP_SERVER_IDS.set(None)
    try:
        yield set_catalog
    finally:
        tools._MCP_SERVER_IDS.reset(token)


def _names(specs):
    return [spec["function"]["name"] for spec in specs]


def _search(query, limit = None):
    arguments = {"query": query}
    if limit is not None:
        arguments["limit"] = limit
    return _names(tools.mcp_tool_search_specs(arguments))


def _ha_catalog(catalog):
    catalog(
        [
            ("ae1f2e5aeb3d4922", "Home Asistant", HA_TOOLS),
            ("ae802a63cb3b41b8", "Unsloth", UNSLOTH_TOOLS),
            ("a25bf5313453401f", "Unsloth Docs", DOCS_TOOLS),
        ]
    )


# --- Relevant discovery -------------------------------------------------------------------------


def test_relevant_discovery_cases(catalog):
    catalog(
        [
            (
                "notes",
                "Notes",
                [
                    _tool("create-pages", "[Notes] Create one or more pages in a workspace."),
                    _tool("move-pages", "[Notes] Move pages to a new parent page."),
                    _tool("get-users", "[Notes] List the users in the workspace."),
                ],
            )
        ]
    )
    assert _search("mcp__notes__move-pages") == ["mcp__notes__move-pages"]
    assert _search("create a new page")[0] == "mcp__notes__create-pages"
    assert _search("move my page under another parent")[0] == "mcp__notes__move-pages"
    assert _search("who are the users") == ["mcp__notes__get-users"]

    catalog([("gh", "GitHub", [_tool("create_issue", "[GitHub] Create a new issue.")])])
    assert _search("create an issue for the login bug") == ["mcp__gh__create_issue"]

    catalog(
        [
            (
                "atl",
                "Atlassian",
                [
                    _tool("createJiraIssue", "[Atlassian] Create a new Jira issue."),
                    _tool("searchJiraIssuesUsingJql", "[Atlassian] Find Jira issues with JQL."),
                    _tool(
                        "createConfluenceContent",
                        "[Atlassian] Create a page in a Confluence space.",
                    ),
                ],
            )
        ]
    )
    assert _search("create jira issue")[0] == "mcp__atl__createJiraIssue"
    assert _search("find jira issues with jql")[0] == "mcp__atl__searchJiraIssuesUsingJql"
    assert _search("create confluence page")[0] == "mcp__atl__createConfluenceContent"

    _ha_catalog(catalog)
    assert _search("home assistant front door lock state")[0] == (
        "mcp__ae1f2e5aeb3d4922__homeassistant__GetLiveContext"
    )
    assert _search("living room light state")[0] == (
        "mcp__ae1f2e5aeb3d4922__homeassistant__GetLiveContext"
    )
    assert _search("brightness percentage")[0] == ("mcp__ae1f2e5aeb3d4922__light__HassLightSet")


def test_ambiguous_query_keeps_plausible_tools(catalog):
    catalog(
        [
            (
                "notes",
                "Notes",
                [
                    _tool("create-pages", "[Notes] Create one or more pages in a workspace."),
                    _tool("delete-page", "[Notes] Delete a page."),
                    _tool("search-pages", "[Notes] Search pages in the workspace."),
                    _tool("get-users", "[Notes] List the users in the workspace."),
                ],
            )
        ]
    )
    found = set(_search("page"))
    assert {
        "mcp__notes__create-pages",
        "mcp__notes__delete-page",
        "mcp__notes__search-pages",
    } <= found
    assert "mcp__notes__get-users" not in found
    # A read verb on its own still names its tools.
    assert "mcp__notes__search-pages" in _search("search")


# --- Honest no-match and no cross-domain suggestions --------------------------------------------


def test_github_request_gets_an_honest_no_match_and_no_home_assistant_tool(catalog):
    _ha_catalog(catalog)

    assert _search(GITHUB_PROMPT) == []
    assert _search("GitHub pull requests repository") == []

    out = tools.execute_tool("mcp_tool_search", {"query": GITHUB_PROMPT})

    assert out.startswith("No MCP tool matched")
    assert "MCP servers in scope in this chat: Home Asistant, Unsloth, Unsloth Docs." in out
    assert "not available in this chat" in out
    assert "global MCP settings" in out and "project MCP allowlist" in out
    assert "mcp__" not in out
    assert "update_label_settings" not in out and "ha_report_issue" not in out
    assert "http" not in out and "ae1f2e5aeb3d4922" not in out


def test_no_match_names_only_the_servers_in_scope(catalog):
    _ha_catalog(catalog)

    out = tools.execute_tool("mcp_tool_search", {"query": "zzzz"})

    assert out.startswith("No MCP tool matched 'zzzz'.")
    assert "Home Asistant" in out and "Unsloth Docs" in out
    assert "srv" not in out and "http" not in out


def test_auto_search_rejects_the_cross_domain_false_positive(catalog):
    _ha_catalog(catalog)

    assert tools._mcp_clear_matches(tools._cached_mcp_catalog(), GITHUB_PROMPT) == []
    assert (
        tools._mcp_clear_matches(tools._cached_mcp_catalog(), "GitHub pull requests repository")
        == []
    )


def test_auto_search_keeps_plain_tool_requests_and_rejects_a_lead_only_sign(catalog):
    catalog(
        [
            (
                "notes",
                "Notes",
                [
                    _tool("create-pages", "[Notes] Create one or more pages in a workspace."),
                    _tool("move-pages", "[Notes] Move pages to a new parent page."),
                ],
            ),
            ("gh", "GitHub", [_tool("create_issue", "[GitHub] Create a new issue.")]),
            ("demo", "Demo", [_tool("zap", "[Demo] Update settings for the widget.")]),
        ]
    )
    specs = tools._cached_mcp_catalog()
    assert "mcp__notes__move-pages" in tools._mcp_clear_matches(
        specs, "Move my roadmap page under the Archive page."
    )
    assert "mcp__gh__create_issue" in tools._mcp_clear_matches(
        specs, "create an issue for the login bug"
    )
    # The sign came only from the lead sentence, never the tool or app name.
    assert "mcp__demo__zap" not in tools._mcp_clear_matches(specs, "change the setting")


# --- Multilingual and ambiguous queries ---------------------------------------------------------


def test_multilingual_queries_still_find_their_tools(catalog):
    catalog(
        [
            (
                "i18n",
                "I18n",
                [
                    _tool("refund", "[I18n] 处理退款申请"),
                    _tool("henkin", "[I18n] 返金を処理します"),
                    _tool("hwanbul", "[I18n] 환불 처리"),
                ],
            ),
            (
                "notes",
                "Notes",
                [
                    _tool("create-pages", "[Notes] Create one or more pages in a workspace."),
                ],
            ),
        ]
    )
    assert _search("退款") == ["mcp__i18n__refund"]
    assert _search("返金") == ["mcp__i18n__henkin"]
    assert _search("환불") == ["mcp__i18n__hwanbul"]
    # A non-English query keeps the existing ranking instead of being filtered out.
    assert _search("créer une page") == ["mcp__notes__create-pages"]
    assert _search("creer une page") == ["mcp__notes__create-pages"]


# --- Direct and deferred discovery --------------------------------------------------------------


def test_direct_and_deferred_discovery_are_both_supported(catalog):
    _ha_catalog(catalog)
    catalog_specs = tools._cached_mcp_catalog()
    before = _names(catalog_specs)

    # Deferred: mcp_tool_search is in the tool list and loads matching tools from the same catalog.
    search_tool = [{"type": "function", "function": {"name": "mcp_tool_search", "parameters": {}}}]
    loadable = tools.mcp_loadable_specs(search_tool)
    assert _names(loadable) == before
    assert _search("home assistant front door lock state")[0] == (
        "mcp__ae1f2e5aeb3d4922__homeassistant__GetLiveContext"
    )

    # Direct: every tool is already listed; no search tool is offered, and the catalog is unchanged.
    direct_tool = [{"type": "function", "function": {"name": before[0], "parameters": {}}}]
    assert tools.mcp_loadable_specs(direct_tool) == []
    assert _names(tools._cached_mcp_catalog()) == before


# --- Project isolation, privacy and permission boundaries ---------------------------------------


def test_search_respects_scope_and_never_names_excluded_servers(catalog):
    _ha_catalog(catalog)
    catalog(
        [
            ("ae1f2e5aeb3d4922", "Home Asistant", HA_TOOLS),
            ("excluded1", "PrivateCRM", [_tool("list_deals", "[PrivateCRM] List deals.")]),
        ]
    )
    token = tools._MCP_SERVER_IDS.set(frozenset({"ae1f2e5aeb3d4922"}))
    try:
        assert _search("mcp__excluded1__list_deals") == []
        assert _search("list deals") == []
        out = tools.execute_tool("mcp_tool_search", {"query": "list deals"})
    finally:
        tools._MCP_SERVER_IDS.reset(token)

    assert out.startswith("No MCP tool matched")
    assert "Home Asistant" in out
    assert "PrivateCRM" not in out
    assert "excluded1" not in out and "http" not in out


def test_search_respects_host_permission_boundary(catalog, monkeypatch):
    _ha_catalog(catalog)
    monkeypatch.setattr(
        tools,
        "_mcp_server_allowed",
        lambda server, include_stdio = True: server["id"] != "ae1f2e5aeb3d4922",
    )

    assert _search("home assistant front door lock state") == []
    out = tools.execute_tool("mcp_tool_search", {"query": "GetLiveContext"})
    assert out.startswith("No MCP tool matched")
    assert "Home Asistant" not in out


def test_no_match_message_contains_no_urls_or_ids(catalog):
    _ha_catalog(catalog)

    out = tools.execute_tool("mcp_tool_search", {"query": "list deals"})

    for fragment in ("http", "ae1f2e5aeb3d4922", "ae802a63cb3b41b8", "mcp__", "example/mcp"):
        assert fragment not in out


# --- No network probes or service activation ----------------------------------------------------


def test_search_never_probes_or_starts_a_server(catalog, monkeypatch):
    _ha_catalog(catalog)
    specs = tools._cached_mcp_catalog()

    def fail(*args, **kwargs):
        raise AssertionError("MCP discovery must not probe or start a server")

    for name in (
        "list_tools_async",
        "call_tool_sync",
        "cache_tools",
        "record_probe_failure",
        "invalidate_tool_cache",
    ):
        monkeypatch.setattr(tools, name, fail)

    assert _names(
        tools._mcp_search_matches({"query": "home assistant front door lock state", "limit": 1})[0]
    ) == ["mcp__ae1f2e5aeb3d4922__homeassistant__GetLiveContext"]
    assert tools._mcp_clear_matches(specs, GITHUB_PROMPT) == []
    assert tools.execute_tool("mcp_tool_search", {"query": "zzzz"}).startswith(
        "No MCP tool matched"
    )
