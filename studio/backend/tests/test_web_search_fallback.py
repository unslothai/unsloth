# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch
import pytest
from core.inference import tools


def missing_ddgs():
    return patch.dict(sys.modules, {"ddgs": None})


@pytest.mark.parametrize("args", [{}, {"query": "  "}, {"query": 123}])
def test_missing_input_does_not_contact_fallback(args):
    with patch.object(tools, "_wikipedia_search") as wiki:
        assert tools.execute_tool("web_search", args) == "No query provided."
        wiki.assert_not_called()


def test_missing_package_recovers():
    with (
        missing_ddgs(),
        patch.object(
            tools,
            "_wikipedia_search",
            return_value = [
                {
                    "title": "Python",
                    "href": "https://en.wikipedia.org/wiki/Python",
                    "body": "snippet",
                }
            ],
        ) as wiki,
    ):
        result = tools._web_search("Python", timeout = 8)
        assert "Wikipedia-only" in result and "URL: https://" in result
        wiki.assert_called_once()


@pytest.mark.parametrize(
    "policy", [{"blockedDomains": ["wikipedia.org"]}, {"allowedDomains": ["python.org"]}]
)
def test_policy_skips_wikipedia(policy):
    with missing_ddgs(), patch.object(tools, "_wikipedia_search") as wiki:
        assert tools._web_search("Python", website_policy = policy).startswith("Search failed:")
        wiki.assert_not_called()


def test_cancel_skips_network():
    event = threading.Event()
    event.set()
    with patch.object(tools, "_wikipedia_search") as wiki:
        assert tools._web_search("Python", cancel_event = event) == "Search cancelled."
        wiki.assert_not_called()


def test_cancel_during_fallback_discards_results():
    event = threading.Event()

    def wiki(*a):
        event.set()
        return [
            {"title": "Python", "href": "https://en.wikipedia.org/wiki/Python", "body": "snippet"}
        ]

    with missing_ddgs(), patch.object(tools, "_wikipedia_search", side_effect = wiki):
        assert tools._web_search("Python", cancel_event = event) == "Search cancelled."


def test_both_fail_preserves_primary_error():
    with (
        missing_ddgs(),
        patch.object(tools, "_wikipedia_search", side_effect = RuntimeError("offline")),
    ):
        assert "import of ddgs halted" in tools._web_search("Python")


def test_api_html_and_url():
    response = {
        "query": {
            "search": [
                {"title": "A & B", "snippet": 'An <span class="searchmatch">A</span> &amp; B'}
            ]
        }
    }
    with patch.object(
        tools, "_fetch_url_raw", return_value = (None, json.dumps(response), "application/json")
    ) as fetch:
        result = tools._wikipedia_search("A & B", 5, 3, None, None, None)
        assert result == [
            {"title": "A & B", "href": "https://en.wikipedia.org/wiki/A_%26_B", "body": "An A & B"}
        ]
        assert fetch.call_args.kwargs["raw_bytes_max"] == 1024 * 1024


PRIMARY_RESULT = [
    {"title": "Primary", "href": "https://primary.example/page", "body": "Current information"}
]
FALLBACK_RESULT = [
    {"title": "Wikipedia", "href": "https://en.wikipedia.org/wiki/Example", "body": "Background"}
]


@pytest.fixture
def provider(monkeypatch):
    """controls provider responses without network calls or ddgs's lazy proxy."""
    state = SimpleNamespace(calls = [], respond = lambda client, query, **kwargs: PRIMARY_RESULT)

    class DDGS:
        def __init__(self, timeout):
            self.timeout = timeout

        def text(self, query, **kwargs):
            state.calls.append((query, kwargs["backend"], self.timeout, kwargs["max_results"]))
            return state.respond(self, query, **kwargs)

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS = DDGS))
    monkeypatch.setitem(
        sys.modules,
        "ddgs.engines",
        SimpleNamespace(ENGINES = {"text": {"wikipedia": object(), "google": object()}}),
    )
    state.wiki = Mock(return_value = FALLBACK_RESULT)
    monkeypatch.setattr(tools, "_wikipedia_search", state.wiki)
    return state


@pytest.fixture
def search_clock(monkeypatch):
    clock = SimpleNamespace(now = 100.0)
    monkeypatch.setattr(tools, "time", SimpleNamespace(monotonic = lambda: clock.now))
    return clock


@pytest.mark.parametrize("timeout", [0.6, 9, 300, None, 0])
def test_primary_success_keeps_full_provider_timeout(provider, search_clock, timeout):
    result = tools._web_search("current information", timeout = timeout)
    assert "Title: Primary" in result
    assert len(provider.calls) == 1
    query, backend, budget, wanted = provider.calls[0]
    assert (query, backend, wanted) == ("current information", "wikipedia", 5)
    assert budget == pytest.approx(timeout) if timeout is not None else budget is None
    provider.wiki.assert_not_called()


@pytest.mark.parametrize("mixed", [True, False])
def test_long_extract_leaves_room_for_the_current_source(provider, mixed):
    wiki = dict(FALLBACK_RESULT[0], body = "History of the railway. " * 350)
    current = dict(PRIMARY_RESULT[0], body = "The green line reopens on Friday.")
    provider.respond = lambda client, query, backend, **kw: (
        [wiki, current] if mixed else [wiki] if backend == "wikipedia" else [current]
    )
    result = tools.execute_tool(
        "web_search", {"query": "rail service"}, context_tokens = 2048, result_budget_tokens = 1024
    )
    assert len(provider.calls) == (1 if mixed else 2)
    assert result.index(wiki["href"]) < result.index(current["href"])
    assert "History of the railway" in result and current["body"] in result
    assert len(result) <= 2048


def test_tight_search_keeps_short_notices_before_fetch_instructions(provider):
    notices = [
        dict(
            title = "Timetable",
            href = f"https://rail.example/{i}",
            body = f"Route {i} now travels to gate {i + 12}.",
        )
        for i in range(4)
    ]
    provider.respond = lambda *a, **kw: [dict(FALLBACK_RESULT[0], body = "History. " * 500), *notices]
    result = tools.execute_tool(
        "web_search", {"query": "rail timetable"}, context_tokens = 2048, result_budget_tokens = 256
    )
    assert all(item["body"] in result for item in notices)
    assert "web_search" in result and len(result) <= 512


@pytest.mark.parametrize("blocked", [False, True])
def test_primary_late_success_is_not_replaced(provider, search_clock, blocked):
    def respond(client, query, **kwargs):
        if client.timeout < 298:
            raise TimeoutError("provider needed 298 seconds")
        search_clock.now += 298
        return PRIMARY_RESULT

    provider.respond = respond
    policy = {"blockedDomains": ["wikipedia.org"]} if blocked else None
    result = tools._web_search("current information", website_policy = policy)
    assert "Title: Primary" in result
    provider.wiki.assert_not_called()


def test_primary_second_tier_gets_original_remaining_budget(provider, search_clock):
    def respond(client, query, **kwargs):
        if kwargs["backend"] == "wikipedia":
            search_clock.now += 297
            return []
        if client.timeout < 3:
            raise TimeoutError("second tier needs the remaining three seconds")
        return PRIMARY_RESULT

    provider.respond = respond
    result = tools._web_search("current information")
    assert "Title: Primary" in result
    assert [call[2] for call in provider.calls] == [300, 3]
    provider.wiki.assert_not_called()


@pytest.mark.parametrize("region", [None, "", "  ", "hu-hu", "de-de"])
def test_configured_search_region_reaches_each_text_tier(provider, monkeypatch, region):
    if region is None:
        monkeypatch.delenv("UNSLOTH_WEB_SEARCH_REGION", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_WEB_SEARCH_REGION", region)
    regions = []

    def respond(client, query, **kwargs):
        regions.append(kwargs.get("region"))
        return [] if kwargs["backend"] == "wikipedia" else PRIMARY_RESULT

    provider.respond = respond
    result = tools._web_search("current information")
    assert "Title: Primary" in result
    assert regions == [(region or "").strip() or None] * 2
    provider.wiki.assert_not_called()


def test_primary_image_search_retains_client_budget(provider, monkeypatch, search_clock):
    budgets = []

    def images(client, *args):
        budgets.append(client.timeout)
        return "\nIMAGES_FOUND" if client.timeout >= 8 else ""

    monkeypatch.setattr(tools, "_web_search_images_suffix", images)
    result = tools._web_search("current information", timeout = 9, include_images = True)
    assert "IMAGES_FOUND" in result
    assert budgets == [9]
    provider.wiki.assert_not_called()


def test_primary_eight_parallel_successes_all_use_provider(provider):
    lock = threading.Lock()
    entered = []
    all_entered = threading.Event()
    release = threading.Event()

    def respond(client, query, **kwargs):
        with lock:
            entered.append(query)
            if len(entered) == 8:
                all_entered.set()
        release.wait(3)
        return PRIMARY_RESULT

    provider.respond = respond
    with ThreadPoolExecutor(max_workers = 8) as pool:
        futures = [pool.submit(tools._web_search, f"query {i}", timeout = 5) for i in range(8)]
        try:
            admitted = all_entered.wait(1)
        finally:
            release.set()
        results = [future.result(timeout = 5) for future in futures]
    assert admitted, f"Only {len(entered)} successful requests reached the provider"
    assert all("Title: Primary" in result for result in results)
    provider.wiki.assert_not_called()


def test_fallback_uses_only_remaining_budget(provider, search_clock):
    def respond(client, query, **kwargs):
        search_clock.now += 4
        return []

    provider.respond = respond
    assert "Wikipedia-only" in tools._web_search("query", timeout = 9)
    assert provider.wiki.call_args.args[2:4] == (1, 109)


@pytest.mark.parametrize("timeout", [30, None])
def test_fallback_has_its_own_five_second_cap(provider, search_clock, timeout):
    provider.respond = lambda *args, **kwargs: []
    assert "Wikipedia-only" in tools._web_search("query", timeout = timeout)
    assert provider.wiki.call_args.args[2:4] == (5, 105)


def test_fallback_does_not_extend_exhausted_budget(provider, search_clock):
    def respond(client, query, **kwargs):
        search_clock.now += 10
        raise TimeoutError("primary timeout")

    provider.respond = respond
    assert "primary timeout" in tools._web_search("query", timeout = 9)
    provider.wiki.assert_not_called()


def test_primary_overrun_success_keeps_legacy_behavior(provider, search_clock):
    def respond(client, query, **kwargs):
        search_clock.now += 10
        return PRIMARY_RESULT

    provider.respond = respond
    assert "Title: Primary" in tools._web_search("query", timeout = 9)
    provider.wiki.assert_not_called()


@pytest.mark.parametrize("outcome", ["empty", "error", "missing_url"])
def test_fallback_recovers_when_all_tiers_are_unusable(provider, outcome):
    def respond(client, query, **kwargs):
        if outcome == "error":
            raise RuntimeError("provider failed")
        if outcome == "missing_url":
            return [{"title": "No URL", "body": "Unusable"}]
        return []

    provider.respond = respond
    assert "Wikipedia-only" in tools._web_search("query")
    assert len(provider.calls) == 2
    provider.wiki.assert_called_once()


def test_filtered_first_tier_continues_to_usable_second_tier(provider):
    def respond(client, query, **kwargs):
        if kwargs["backend"] == "wikipedia":
            return [{"title": "Blocked", "href": "https://blocked.example/page", "body": "Blocked"}]
        return PRIMARY_RESULT

    provider.respond = respond
    result = tools._web_search("query", website_policy = {"blockedDomains": ["blocked.example"]})
    assert "Title: Primary" in result
    assert "blocked.example/page" not in result
    assert len(provider.calls) == 2
    provider.wiki.assert_not_called()


def test_cancel_during_primary_discards_answer_without_fallback(provider):
    event = threading.Event()

    def respond(client, query, **kwargs):
        event.set()
        return PRIMARY_RESULT

    provider.respond = respond
    assert tools._web_search("query", cancel_event = event) == "Search cancelled."
    provider.wiki.assert_not_called()


@pytest.mark.parametrize("timeout", [None, 0])
def test_primary_without_deadline_reuses_client_between_tiers(provider, timeout):
    def respond(client, query, **kwargs):
        if kwargs["backend"] == "wikipedia":
            client.first_tier_ran = True
            return []
        assert client.first_tier_ran
        return PRIMARY_RESULT

    provider.respond = respond
    assert "Title: Primary" in tools._web_search("query", timeout = timeout)
    provider.wiki.assert_not_called()


@pytest.mark.parametrize("import_fails", [False, True])
def test_setup_time_preserves_primary_budget_but_bounds_failed_import_fallback(
    provider, search_clock, monkeypatch, import_fails
):
    import builtins

    real_import = builtins.__import__

    def delayed_import(name, *args, **kwargs):
        if name == "ddgs":
            search_clock.now += 2
            if import_fails:
                raise ImportError("ddgs unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", delayed_import)
    result = tools._web_search("query", timeout = 3)
    if import_fails:
        assert "Wikipedia-only" in result
        assert provider.wiki.call_args.args[2:4] == (1, 103)
        assert not provider.calls
    else:
        assert "Title: Primary" in result
        assert provider.calls[0][2] == 3
        provider.wiki.assert_not_called()


@pytest.mark.parametrize("failing", ["wikipedia", "google"])
def test_blocked_tier_answer_outranks_other_tier_error(provider, failing):
    def respond(client, query, **kwargs):
        if kwargs["backend"] == failing:
            raise RuntimeError("provider failed")
        return [{"title": "Blocked", "href": "https://blocked.example/page", "body": "Blocked"}]

    provider.respond = respond
    provider.wiki.return_value = []
    result = tools._web_search("query", website_policy = {"blockedDomains": ["blocked.example"]})
    assert result.startswith(tools.EMPTY_SEARCH_RESULTS[1])


_PAGE = "https://docs.example.com/guide/install"
_OPEN_IT = f'To open it, call web_search with {{"url": "{_PAGE}"}}.'


@pytest.mark.parametrize(
    "query",
    [
        _PAGE,
        "docs.example.com/guide/install",
        f"read {_PAGE}.",
        f"site guide ({_PAGE}) install steps",
    ],
)
@pytest.mark.parametrize("found", ["hits", "nothing", "failure"])
def test_a_search_for_an_address_says_how_to_open_it(provider, query, found):
    def respond(client, query, **kwargs):
        if found == "failure":
            raise RuntimeError("engine offline")
        return PRIMARY_RESULT if found == "hits" else []

    provider.respond = respond
    provider.wiki.return_value = []
    result = tools._web_search(query)
    assert result.rstrip().endswith(_OPEN_IT)
    assert f"did not open {_PAGE}." in result


@pytest.mark.parametrize(
    "query",
    [
        "how to install the package",
        "docs.example.com",
        "Node.js and/or Vue.js",
        "mail someone@example.com/office",
        "read/write speed of ssd 1.2/1.3",
        "ftp://docs.example.com/guide",
        "site:github.com/owner/repo crash",
        "site:https://github.com/owner/repo crash",
    ],
)
def test_other_searches_are_unchanged(provider, query):
    assert "did not open" not in tools._web_search(query)


@pytest.mark.parametrize(
    "query, address",
    [
        (
            "https://en.wikipedia.org/wiki/Python_(language)",
            "https://en.wikipedia.org/wiki/Python_(language)",
        ),
        ("see (https://example.com/a_(b)).", "https://example.com/a_(b)"),
        ("[guide](https://example.com/a), please", "https://example.com/a"),
        ("**https://example.com/a**", "https://example.com/a"),
        ("阅读https://example.com/a。然后总结", "https://example.com/a"),
    ],
)
def test_the_offered_address_is_whole_and_without_its_sentence(query, address):
    assert tools._not_opened(query, None).endswith(f'{{"url": "{address}"}}.')


def test_a_blocked_address_is_not_offered(provider):
    policy = {"blockedDomains": ["example.com"]}
    provider.respond = lambda *a, **kw: [dict(PRIMARY_RESULT[0], href = "https://other.org/a")]
    result = tools._web_search(_PAGE, website_policy = policy)
    assert "did not open" not in result


@pytest.mark.parametrize("empty", tools.EMPTY_SEARCH_RESULTS)
def test_nothing_found_is_still_recognised(empty):
    assert tools.found_nothing(empty)
    assert tools.found_nothing(empty + tools._not_opened(_PAGE, None))
    assert not tools.found_nothing("Title: a\nURL: b" + tools._not_opened(_PAGE, None))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    for name in ("words.py", "src/app.test.js", "README"):
        (tmp_path / name).write_text("x")
    monkeypatch.setattr(tools, "resolve_sandbox_workdir", lambda session_id = None: str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "query, name",
    [
        ("words.py", "words.py"),
        ("cat ./words.py", "words.py"),
        ('content of "words.py", slugify wrap', "words.py"),
        ("what is in src/app.test.js?", "src/app.test.js"),
    ],
)
@pytest.mark.parametrize("found", ["hits", "nothing", "failure"])
@pytest.mark.parametrize("reader", ["python", "terminal"])
def test_a_search_for_an_own_file_says_so(
    provider, folder, monkeypatch, query, name, found, reader
):
    def respond(client, query, **kwargs):
        if found == "failure":
            raise RuntimeError("engine offline")
        return PRIMARY_RESULT if found == "hits" else []

    monkeypatch.setattr(tools, "_posix_tools_available", lambda: True)
    provider.respond = respond
    provider.wiki.return_value = []
    result = tools.execute_tool("web_search", {"query": query}, result_reader = reader)
    assert (
        f"\n\n{name} is a file in your working folder, and this search did not read it." in result
    )
    call = json.loads(result.rsplit(f"To read it, call {reader} with ", 1)[1].rstrip("."))
    assert call == (
        {"command": f"cat {name}"}
        if reader == "terminal"
        else {"code": f"print(open('{name}').read())"}
    )
    if found == "nothing":
        assert tools.found_nothing(result)


def test_a_chat_that_cannot_read_files_is_not_told_to(provider, folder):
    assert "working folder" not in tools.execute_tool("web_search", {"query": "words.py"})


@pytest.mark.parametrize(
    "query",
    [
        "python slugify",
        "other.py",
        "github mafm/words.py",
        "https://example.com/words.py",
        "words.pyc",
        "../words.py",
        "README",
    ],
)
def test_a_search_that_names_no_own_file_is_unchanged(provider, folder, query):
    result = tools.execute_tool("web_search", {"query": query}, result_reader = "python")
    assert "working folder" not in result


@pytest.mark.parametrize("url", ["words.py", "./words.py", "file:///words.py"])
def test_an_own_file_as_address_contacts_no_host(folder, monkeypatch, url):
    monkeypatch.setattr(tools, "_fetch_page_text", lambda *a, **kw: pytest.fail("contacted a host"))
    result = tools.execute_tool("web_search", {"url": url}, result_reader = "python")
    assert result.startswith("Error: words.py is a file in your working folder")


def test_a_link_out_of_the_folder_is_no_own_file(provider, folder, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("x")
    (folder / "secret.txt").symlink_to(outside)
    result = tools.execute_tool("web_search", {"query": "secret.txt"}, result_reader = "python")
    assert "working folder" not in result


@pytest.mark.parametrize("url", ["example.com/view?f=words.py", "https://example.com/#words.py"])
def test_an_address_that_mentions_an_own_file_is_opened(folder, monkeypatch, url):
    monkeypatch.setattr(tools, "_fetch_page_text", lambda address, **kw: f"page {address}")
    result = tools.execute_tool("web_search", {"url": url}, result_reader = "python")
    assert result == f"page {url}"


def test_without_a_posix_shell_the_command_has_backslashes(folder, monkeypatch):
    monkeypatch.setattr(tools, "_posix_tools_available", lambda: False)
    _, read_it = tools._own_file("src/app.test.js", None, "terminal")
    assert json.loads(read_it.split(" with ", 1)[1].rstrip(".")) == {
        "command": "type src\\app.test.js"
    }


def test_a_missing_project_folder_does_not_fail_the_search(provider, monkeypatch):
    def gone(session_id = None):
        raise RuntimeError("the project folder is gone")

    monkeypatch.setattr(tools, "resolve_sandbox_workdir", gone)
    result = tools.execute_tool("web_search", {"query": "words.py"}, result_reader = "python")
    assert PRIMARY_RESULT[0]["href"] in result
    assert "working folder" not in result
