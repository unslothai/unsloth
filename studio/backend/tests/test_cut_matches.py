# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A web page that does not fit also shows what its cut-off part says about the request."""

import contextvars
import re

import pytest

from core.inference import cut_matches, tools, turn_record

FILLER = "\n\n".join(
    f"Paragraph {i} describes the harbour, its cranes and the weather that day." for i in range(400)
)
FACT = "The lighthouse keeper, Ada Morland, retired in 1937 after forty years."
PAGE = f"# Harbour history\n\n{FILLER[:20000]}\n\n{FACT}\n\n{FILLER[20000:]}"
ASK = "When did the lighthouse keeper retire?"


@pytest.fixture(autouse = True)
def _measured(monkeypatch):
    """A tokenizer that counts four characters a token."""
    monkeypatch.setattr(
        tools, "_loaded_token_counter", lambda ctx: lambda text, budget = None: len(text) // 4 + 1
    )


def _read(
    monkeypatch,
    page = PAGE,
    *,
    ctx = 8192,
    room = 1500,
    request = ASK,
    **arguments,
):
    monkeypatch.setattr(tools, "_download_page", lambda url, **kwargs: ("text", url, page))
    arguments = {"url": "https://example.com/harbour", **arguments}
    # In a context of its own: the budget it sets would size the results of the tests that follow.
    return contextvars.copy_context().run(
        tools.execute_tool,
        "web_search",
        tools.canonicalize_web_search_arguments(arguments),
        context_tokens = ctx,
        result_budget_tokens = room,
        request_text = request,
    )


def _found(result):
    notice = tools._PAGE_READ_ON_RE.search(result)
    quotes = re.split(r"^\[character (\d+)\] ", notice.group("matches") or "", flags = re.M)[1:]
    return notice, [(int(at), text.strip()) for at, text in zip(quotes[::2], quotes[1::2])]


def _matches(text, begin, request, chars):
    columns = cut_matches._best(text, begin, request)
    return cut_matches._joined(text, cut_matches._picked(text, columns, chars))


def _exchange(result):
    """The notes' view of a page read that returned ``result``."""
    call = {"id": "c1", "function": {"name": "web_search", "arguments": '{"url": "https://a.b/c"}'}}
    turn = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
    ]
    return turn_record._exchanges(turn)


@pytest.mark.parametrize("ctx, room", [(4096, 300), (4096, 1400), (8192, 2800), (131072, 40000)])
def test_the_answer_further_down_is_shown_with_where_it_is(monkeypatch, ctx, room):
    page = PAGE if room < 5000 else PAGE.replace(FACT, FILLER[:12000] + "\n\n" + FACT)
    result = _read(monkeypatch, page, ctx = ctx, room = room)
    notice, quotes = _found(result)
    assert FACT not in result[: notice.start()]
    at = next(at for at, text in quotes if FACT in text)
    assert page[at:].startswith(FACT)
    assert int(notice.group(2)) == notice.start()
    assert result[: notice.start()] == page[: notice.start()]
    assert len(result) // 4 <= room


def test_a_large_window_shows_no_less_of_the_page_for_it(monkeypatch):
    without = _read(monkeypatch, request = "", ctx = 131072, room = 40000)
    result = _read(monkeypatch, ctx = 131072, room = 40000)
    assert _found(result)[1]
    assert result.startswith(without)


@pytest.mark.parametrize(
    "case",
    [
        {"request": ""},
        {"request": "Summarise https://example.com/lighthouse/keeper/retired"},
        {"request": "What is the price of copper in Peru?"},
        {"start": 4000},
        {"page": PAGE[:3000]},
    ],
)
def test_the_page_is_read_as_before_when_there_is_nothing_to_add(monkeypatch, case):
    request = case.pop("request", ASK)
    result = _read(monkeypatch, request = request, **case)
    assert result == _read(monkeypatch, request = "", **case)
    assert tools._PAGE_MATCHES not in result


def test_only_what_says_more_than_the_part_shown_is_quoted(monkeypatch):
    page = f"{FACT}\n\n{FILLER}\n\nThe keeper also had a dog."
    assert not _found(_read(monkeypatch, page))[1]


def test_each_thing_a_request_lists_gets_its_passage(monkeypatch):
    facts = [
        "The north crane was built by Harlan and Sons.",
        "Grain exports reached 9,400 tonnes.",
        "Its first pilot boat was called Kittiwake.",
    ]
    parts = [FILLER[i * 8000 : (i + 1) * 8000] for i in range(4)]
    page = "\n\n".join([parts[0], facts[0], parts[1], facts[1], parts[2], facts[2], parts[3]])
    asked = (
        "Find who built the north crane, how large grain exports were, and the first pilot boat."
    )
    result = _read(monkeypatch, page, request = asked)
    assert all(fact in result for fact in facts)


def test_a_passage_without_room_is_named_with_where_it_is(monkeypatch):
    things = ["crane", "pilot", "grain", "ferry", "museum", "anchor"]
    facts = [f"## The {t}\nThe {t} " + "is described here at some length. " * 6 for t in things]
    page = "\n\n".join(FILLER[i * 4000 : (i + 1) * 4000] + "\n\n" + f for i, f in enumerate(facts))
    asked = "Tell me about: " + ", ".join(f"the {thing}" for thing in things)
    result = _read(monkeypatch, page, request = asked, ctx = 4096, room = 900)
    notice, quotes = _found(result)
    quoted, more = notice.group("matches").split("\n" + turn_record._MORE)
    left = [thing for thing in things if f"## The {thing}\n" not in quoted]
    places = dict(re.findall(r"(\d+) \(The (\w+)\)", more))
    assert 0 < len(left) < len(things) and [*places.values()] == left
    assert all(page[int(at) :].startswith(f"## The {thing}\n") for at, thing in places.items())
    assert len(result) // 4 <= 900
    # The notes quote what was shown, not the list of places.
    found = turn_record._further(_exchange(result)[0].body)
    assert found and not any("Also on the page" in text for _, _, text in found)


def test_nothing_asked_for_is_left_out_wherever_the_page_ends(monkeypatch):
    names = [
        f"{first} {last}"
        for first in "red blue pale dark".split()
        for last in "heron otter".split()
    ]
    parts = [
        f"## The {name}\nIt was seen {i} times by the bridge. " + "It eats fish. " * 9
        for i, name in enumerate(names)
    ]
    page = "\n\n".join(
        f"{part}\n\n## Weather {i}\n\n{FILLER[:500]}" for i, part in enumerate(parts)
    )
    asked = "How often was each of these seen: " + ", ".join(names)
    for room in range(400, 1200, 25):
        result = _read(monkeypatch, page, request = asked, ctx = 4096, room = room)
        notice, _ = _found(result)
        places = (notice.group("matches") or "").partition(turn_record._MORE)[2]
        named = {int(at) for at in re.findall(r"\d{2,}", places)}
        for name, part in zip(names, parts):
            seen = part[: part.index("bridge")] in result
            assert seen or page.index(part) in named, (room, name)


def test_a_place_the_page_shows_is_not_named_as_not_shown(monkeypatch):
    names = [f"{first} {last}" for first in ("red", "blue", "pale") for last in ("heron", "otter")]
    parts = [
        f"## The {name}\nIt was seen by the bridge. " + "It eats fish. " * 17 for name in names
    ]
    page = "\n\n".join(f"{part}\n\nCranes stand here." for part in parts) + "\n\n" + FILLER
    asked = "How often was each of these seen: " + ", ".join(names)
    named = 0
    for room in range(200, 1200, 7):
        result = _read(monkeypatch, page, request = asked, ctx = 4096, room = room)
        notice, _ = _found(result)
        places = (notice.group("matches") or "").partition(turn_record._MORE)[2]
        for part in parts:
            if re.search(rf"\b{page.index(part)}\b", places):
                named += 1
                assert part.strip() not in result[: notice.start()], room
    assert named


def test_many_places_are_given_as_numbers_alone():
    things = [f"thing{chr(97 + i)}" for i in range(20)]
    page = FILLER[:1000] + "".join(f"\n\nThe {t} " + "is described here. " * 14 for t in things)
    told = cut_matches.told(page, 1000, ", ".join(things), 800)
    *quotes, more = told.split("\n")
    places = [int(at) for at in more.removeprefix(turn_record._MORE).split(", ")]
    assert len(quotes) + len(places) == 20 and len(more) <= 800 // 3
    assert all(page[at:].startswith("The thing") for at in places)


@pytest.mark.parametrize("between", [", ", "; ", ". ", "? ", "\n", " and "])
def test_the_things_asked_for_may_be_sentences_or_a_list(between):
    shown = "The mooring fee, a yearly mooring fee, is 412 euros.\n\n" + FILLER[:3000]
    page = shown + "\n\nThe ferry crew has nine sailors."
    found = _matches(page, len(shown), f"mooring fee{between}ferry crew", 400)
    assert [text for _, text in found] == ["The ferry crew has nine sailors."]


def test_what_the_model_looks_for_on_the_page_counts_too(monkeypatch):
    result = _read(monkeypatch, request = "Tell me about ports", query = "lighthouse keeper retire")
    assert FACT in result


@pytest.mark.parametrize(
    "fact, request_text",
    [
        ("灯塔管理员于一九三七年退休。", "灯塔管理员什么时候退休？"),
        ("Arlow灯塔的管理员于一九三七年退休。", "Arlow的管理员什么时候退休？"),
        ("ผู้ดูแลประภาคารเกษียณในปี 1937", "ผู้ดูแลประภาคารเกษียณเมื่อไหร่"),
    ],
)
def test_words_without_spaces_are_matched(monkeypatch, fact, request_text):
    result = _read(monkeypatch, PAGE.replace(FACT, fact), request = request_text)
    assert fact in result


def test_a_page_read_again_after_a_reset_is_quoted_from_its_cut_off_part_too(monkeypatch):
    result = _read(monkeypatch)
    at = next(at for at, text in _found(result)[1] if FACT in text)
    units = turn_record._units(_exchange(result), [0], turn_record._features(ASK))
    assert [unit.where for unit in units if FACT in unit.text] == [at]


SECTION = [
    "Mars is home to the largest volcano in the solar system, Olympus Mons.",
    "The largest volcano dwarfs Mount Everest, the highest peak on Earth.",
    "The volcano is as tall as 25 miles and as wide as Arizona.",
]
ROWS = ["| Volcano | Height |", "|---|---|"] + [f"| Volcano {i} | {i} miles |" for i in range(40)]


@pytest.mark.parametrize("gap", ["\n\n", "\n"])
def test_a_heading_is_quoted_once_with_what_stands_under_it(gap):
    page = f"{FILLER[:3000]}\n\n### The Largest Volcano{gap}" + "\n\n".join(SECTION)
    page += f"\n\n### Tallest cranes\n\n{FILLER[3000:6000]}"
    found = _matches(page, 3000, "How tall is the largest volcano on Mars?", 2000)
    assert [text for _, text in found] == ["### The Largest Volcano\n" + "\n\n".join(SECTION)]
    at, text = found[0]
    assert page[at:].startswith(SECTION[0])


def test_a_heading_with_nothing_under_it_is_still_quoted():
    page = f"{FILLER[:3000]}\n\n## The largest volcano is 25 miles tall"
    found = _matches(page, 3000, "How tall is the largest volcano?", 2000)
    assert found == [(3002, "## The largest volcano is 25 miles tall")]


def test_a_passage_between_two_quotes_keeps_them_apart():
    page = "\n\n".join(
        [FILLER[:3000], "### Tharsis", SECTION[0], "Dust.", SECTION[2], FILLER[:900]]
    )
    found = _matches(page, 3000, "How tall is the largest volcano?", 2000)
    assert [text for _, text in found] == [f"### Tharsis\n{SECTION[i]}" for i in (0, 2)]


@pytest.mark.parametrize(
    "lead, gap, under",
    [
        ("### The Largest Volcano", "\n\n", SECTION),
        ("### The Largest Volcano", "\n", SECTION),
        ("| The largest volcano |", "\n", SECTION),
        (ROWS[0], "\n", ROWS[7:10] + ROWS[20:21]),
    ],
)
def test_the_notes_know_the_passages_of_a_quote_apart(monkeypatch, lead, gap, under):
    section = lead + gap + "\n\n".join(SECTION) if under is SECTION else "\n".join(ROWS)
    page = f"{FILLER[:12000]}\n\n{section}\n\n{FILLER[12000:20000]}"
    asked = "How tall is the largest volcano on Mars?"
    asked = asked if under is SECTION else "Heights of volcano 5, volcano 6, volcano 7, volcano 18"
    result = _read(monkeypatch, page, request = asked)
    found = turn_record._further(_exchange(result)[0].body)
    assert result.count(lead) < len(under)
    for passage in under:
        at = next(at for at, above, text in found if (above, text) == (lead, passage))
        assert page[at:].startswith(passage)


def test_the_request_is_the_last_message_that_asks_something():
    messages = [
        {"role": "user", "content": ASK},
        {"role": "assistant", "content": "Looking."},
        {"role": "user", "content": "continue"},
    ]
    assert turn_record.request_text(messages) == ASK
    assert turn_record.request_text(messages[1:2]) == ""


def test_a_passage_never_costs_more_than_its_room():
    for room in (60, 200, 700):
        found = _matches(PAGE, 1000, ASK, room)
        assert sum(len(text) + 20 for _, text in found) <= room


def _llama_loop(monkeypatch, execute, messages):
    from . import test_no_progress_tool_results as loop

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    streams = [[loop._call("harbour"), loop._done()], [loop._sse({"content": "ok"}), loop._done()]]
    backend = loop._make_backend(monkeypatch, streams, [])
    list(
        backend.generate_chat_completion_with_tools(
            messages = messages, tools = [loop._WEB_SEARCH_TOOL], max_tool_iterations = 3
        )
    )


def _safetensors_loop(monkeypatch, execute, messages):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    call = '<tool_call>{"name":"web_search","arguments":{"query":"harbour"}}</tool_call>'
    turns = iter([[call], ["Done."]])
    list(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = messages,
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = execute,
        )
    )


def _provider_loop(monkeypatch, execute, messages):
    from . import test_studio_tool_loop as loop

    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "web_search", "arguments": '{"query":"a"}'},
    }
    first = [loop._sse({"tool_calls": [call]}), loop._sse(finish = "tool_calls"), loop._DONE]
    last = [loop._sse({"content": "ok"}), loop._sse(finish = "stop"), loop._DONE]
    monkeypatch.setattr(loop.loop_mod, "execute_tool", execute)
    monkeypatch.setattr(loop.loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    loop._run(loop.FakeTransport([first, last]), messages = messages)


@pytest.mark.parametrize("loop", [_llama_loop, _safetensors_loop, _provider_loop])
def test_every_tool_loop_hands_over_what_was_asked(monkeypatch, loop):
    asked = []

    def execute(name, arguments, **kwargs):
        asked.append(kwargs.get("request_text"))
        return "A page."

    messages = [
        {"role": "user", "content": "An older question about cranes?"},
        {"role": "assistant", "content": "They were red."},
        {"role": "user", "content": ASK},
    ]
    loop(monkeypatch, execute, messages)
    assert asked == [ASK]


def test_a_cut_result_shows_the_omitted_lines_the_request_asks_for(monkeypatch):
    shelves = [f"{n}. Shelf {n} holds {n % 9} boxes, counted last week." for n in range(1, 500)]
    shelves[211] = "The door code of the Lisbon office is 7967."
    text = "\n".join(shelves)

    def cut(request, text = text):
        monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
        token = tools._REQUEST_TEXT.set(request)
        try:
            return tools._truncate(text, 4000, show_end = True)
        finally:
            tools._REQUEST_TEXT.reset(token)

    out = cut("Read notes.txt and tell me the door code of the Lisbon office.")
    assert f"[line 212] {shelves[211]}\n" in out and shelves[-1] in out
    assert len(out.split("\n\n... (truncated")[0]) <= 4000
    # What the shown part says too, or nothing says, adds nothing.
    plain = cut("")
    assert cut("How many boxes does the shelf hold?") == plain
    assert cut("Is there a garage?") == plain


def test_a_name_whose_parts_are_shown_apart_is_found_with_what_it_holds():
    names = [f"{color}_{act}" for color in ("red", "blue", "green") for act in ("load", "send")]
    code = [f"def {n}(item):\n    limit = {k}\n\n    return item\n\n" for k, n in enumerate(names)]
    hidden = "\n".join(code)
    shown = "def red_load():\ndef teal_send():\n"
    found = cut_matches.hidden_lines(hidden, 40, shown, "What does red_send hold?", 500)
    assert found == "[line 46] def red_send(item):\n    limit = 1\n\n    return item"
    people = [
        f"{a} {b}" for a in ("Ada", "Bob", "Cid", "Dan") for b in ("Ash", "Elm", "Oak", "Yew")
    ]
    rows = "\n".join(f"{n},{name},third floor on the left,{n * 7}" for n, name in enumerate(people))
    found = cut_matches.hidden_lines(rows, 9, "Bob Ash\nCid Oak", "Where does Bob Oak sit?", 500)
    assert found == "[line 15] 6,Bob Oak,third floor on the left,42"


def test_headings_and_midline_fragments_keep_exact_lines_and_following_quotes():
    detached = (
        "## Section About Very Long Heading Title For Testing Overshoot\n"
        + "\n".join(f"filler line {i} with ordinary text" for i in range(25))
        + "\nThe alpha_code is 1111.\nplain separator line\nThe beta_code is 2222.\n"
    )
    out = cut_matches.hidden_lines(detached, 10, "", "What are alpha_code and beta_code?", 800)
    assert "1111" in out and "2222" in out

    adjacent = (
        "intro line 1\n\n## Lisbon Office\nThe door code is 7967.\n\n"
        "## Porto Office\nThe gate code is 4321.\n"
    )
    out = cut_matches.hidden_lines(
        adjacent, 1, "", "What is the Lisbon door code and Porto gate code?", 500
    )
    assert "[line 3] ## Lisbon Office\nThe door code is 7967." in out
    assert "[line 6] ## Porto Office\nThe gate code is 4321." in out

    indented = (
        "def big():\n"
        "    " + ("filler words here " * 22) + ". The door code is 7967.\n"
        "    unrelated_sibling = 100\n"
    )
    assert "unrelated_sibling" not in cut_matches.hidden_lines(
        indented, 1, "", "What is the door code?", 500
    )
    double_space = "The door code is 7967.  " + ("more text on same line " * 18) + "\nnext line\n"
    assert "more text on same line" not in cut_matches.hidden_lines(
        double_space, 1, "", "What is the door code?", 500
    )


def test_lines_evicted_when_making_room_for_matches_are_still_found():
    lines = [f"ordinary filler line number {i:04d} with plain words" for i in range(62)]
    lines[55] = "The gamma_code for Faro is 3333."
    lines[58] = "The alpha_code for Lisbon is 1111."
    more = [f"later filler line number {i:04d} with plain words" for i in range(120)]
    more[40] = "The beta_code for Porto is 2222."
    text = "\n".join(lines + more) + "\n"
    token = tools._REQUEST_TEXT.set("What are alpha_code, beta_code, and gamma_code?")
    try:
        out = tools._truncate(text, 4000, show_end = True)
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert "1111" in out and "2222" in out and "3333" in out
    assert out.count("1111") == 1 and out.count("2222") == 1 and out.count("3333") == 1
