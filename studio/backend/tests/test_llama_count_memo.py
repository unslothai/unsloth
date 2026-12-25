# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool round near the window recounts the prompt it just fitted; one llama-server render serves both."""

import json
import random
import re
from types import MethodType, SimpleNamespace

import pytest


def _setup(monkeypatch, *, status = 200):
    from core.inference import llama_cpp

    httpx = llama_cpp.httpx
    paths = []

    def respond(request):
        paths.append(request.url.path)
        if request.url.path == "/apply-template":
            if status != 200:
                return httpx.Response(status)
            body = json.loads(request.content)
            return httpx.Response(200, json = {"prompt": json.dumps(body)})
        if request.url.path == "/tokenize":
            text = json.loads(request.content)["content"]
            return httpx.Response(200, json = {"tokens": list(range(len(text) // 4))})
        return httpx.Response(404)

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client_type(transport = httpx.MockTransport(respond), **kw)
    )
    backend = SimpleNamespace(
        base_url = "http://llama.test",
        is_loaded = True,
        markup_profile = None,
        _auth_headers = None,
        _empty_chat_render_refused = False,
        _process = SimpleNamespace(pid = 4242),
        _model_identifier = "org/model-GGUF",
    )
    backend.count_chat_tokens = MethodType(llama_cpp.LlamaCppBackend.count_chat_tokens, backend)
    return backend, paths


_MESSAGES = [{"role": "user", "content": "hello " * 200}]
_TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]


def test_identical_recount_reuses_the_render(monkeypatch):
    backend, paths = _setup(monkeypatch)
    first = backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    second = backend.count_chat_tokens(
        [dict(m) for m in _MESSAGES], None, list(_TOOLS), strict = True
    )
    assert first == second > 0
    assert paths == ["/apply-template", "/tokenize"]


@pytest.mark.parametrize(
    "change",
    ["messages", "tools", "system", "kwargs", "continue", "options", "process", "model"],
)
def test_anything_the_render_sees_misses(monkeypatch, change):
    backend, paths = _setup(monkeypatch)
    backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    messages, system, tools, kwargs = _MESSAGES, None, _TOOLS, {}
    if change == "messages":
        messages = _MESSAGES + [{"role": "assistant", "content": "x"}]
    elif change == "tools":
        tools = None
    elif change == "system":
        system = "Be brief."
    elif change == "kwargs":
        kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    elif change == "continue":
        messages = _MESSAGES + [{"role": "assistant", "content": "Partial"}]
        backend.count_chat_tokens(messages, None, tools, strict = True)
        kwargs["continue_final_message"] = True
    elif change == "options":
        kwargs["template_options"] = {"tool_choice": "required"}
    elif change == "process":
        backend._process = SimpleNamespace(pid = 4343)
    elif change == "model":
        backend._model_identifier = "org/other-GGUF"
    before = paths.count("/tokenize")
    backend.count_chat_tokens(messages, system, tools, strict = True, **kwargs)
    assert paths.count("/tokenize") == before + 1


def test_a_new_day_renders_again(monkeypatch):
    from core.inference import llama_cpp

    backend, paths = _setup(monkeypatch)
    day = ["2026-03-31"]
    monkeypatch.setattr(llama_cpp.time, "strftime", lambda fmt, *a: day[0])
    backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    day[0] = "2026-04-01"
    backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    assert paths == ["/apply-template", "/tokenize"] * 2


def test_a_failed_render_is_not_remembered(monkeypatch):
    backend, paths = _setup(monkeypatch, status = 503)
    with pytest.raises(RuntimeError):
        backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    # The non-strict text fallback is an approximation and must not be served later as a count.
    assert backend.count_chat_tokens(_MESSAGES, None, _TOOLS) > 0
    before = paths.count("/apply-template")
    backend.count_chat_tokens(_MESSAGES, None, _TOOLS)
    assert paths.count("/apply-template") == before + 1


def test_admission_counts_are_not_memoised(monkeypatch):
    backend, paths = _setup(monkeypatch)
    for _ in range(2):
        backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True, prefer_native = True)
    assert paths.count("/v1/chat/completions/input_tokens") == 2


def test_a_caller_wanting_the_prompt_gets_a_render(monkeypatch):
    # /context's breakdown follows the header ring's identical plain count and shows the prompt it priced.
    backend, paths = _setup(monkeypatch)
    count = backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True)
    for _ in range(2):
        seen = []
        assert (
            backend.count_chat_tokens(_MESSAGES, None, _TOOLS, strict = True, on_prompt = seen.append)
            == count
        )
        assert len(seen) == 1 and "hello" in seen[0]
    assert paths.count("/apply-template") == 3


def test_memo_stays_bounded(monkeypatch):
    from core.inference import llama_cpp

    backend, _ = _setup(monkeypatch)
    for i in range(3 * llama_cpp._COUNT_MEMO_SIZE):
        backend.count_chat_tokens([{"role": "user", "content": f"turn {i}"}], strict = True)
    assert len(llama_cpp._count_memo(backend)[1]) == llama_cpp._COUNT_MEMO_SIZE


_CONTROL = {"<s>": 1, "<|turn|>": 2, "<|end|>": 3, "<|end|>!": 4, "<mask>": 5}
_TURNS = [f"<|turn|>user\n{'word ' * n}<|end|>{'!' * (n % 2)} \n" for n in range(12)]


def _tokenizer(
    *,
    front = (),
    end = (),
    named = True,
):
    """Like llama-server: cut at control tokens first, longest first, each run of text on its own."""

    def tokens(
        text,
        add_special = True,
        parse_special = True,
        with_pieces = False,
    ):
        marks = "|".join(map(re.escape, sorted(_CONTROL, key = len, reverse = True)))
        pieces = list(front) * add_special
        cut = re.split(f"({marks})", text) if parse_special else [text]
        for part, after in zip(cut, [*cut[1:], ""]):
            if after == "<mask>":
                part = part.rstrip()  # it takes the space before it
            # Two letters a token from the start of the run: a cut anywhere else changes the count.
            known = part in _CONTROL and parse_special
            pieces += [part] if known else re.findall(r"(?s).{1,2}", part)
        pieces += list(end) * add_special
        ids = [_CONTROL.get(p, 9 + len(p)) for p in pieces]
        return (
            [{"id": i, "piece": p} for i, p in zip(ids, pieces)] if with_pieces and named else ids
        )

    return tokens


def _cut_backend(template = "{{ '<s><|turn|>' }}<|end|>!<mask> [note]"):
    tokens = [*_CONTROL, "[note]", "<unused>"]
    return SimpleNamespace(
        _process = SimpleNamespace(pid = 1), _chat_template = template, _markup_tokens = tokens
    )


@pytest.mark.parametrize("front", [(), ("<s>",)])
@pytest.mark.parametrize("end", [(), ("<|end|>",), ("</s>",)])
def test_a_prompt_counts_what_its_parts_count(front, end):
    from core.inference.llama_cpp import _count_by_parts

    backend, sent, rng = _cut_backend(), [], random.Random(1)
    tokenizer = _tokenizer(front = front, end = end)

    def tokens(text, **options):
        sent.append(text)
        return tokenizer(text, **options)

    for k in range(200):
        lead = rng.choice(["", "<s>", "Hi "])
        prompt = lead + rng.choice(["", "<mask>"]).join(rng.sample(_TURNS, rng.randint(1, 9)))
        del sent[:]
        assert _count_by_parts(backend, prompt, tokens) == len(tokenizer(prompt))
        # One request at most, once the control tokens are known, and none for what was sent before.
        assert k == 0 or len(sent) <= 1
    del sent[:]
    assert _count_by_parts(backend, prompt, tokens) and not sent
    # Not in front of a token that takes the space before it: the part before would depend on it.
    assert set(backend._known_control_tokens[1]) == {*_CONTROL} - {"<mask>"}


def test_a_prompt_that_cannot_be_cut_is_counted_whole():
    from core.inference.llama_cpp import _count_by_parts

    prompt, tokens = "<s><|turn|>user\nHi<|end|>", _tokenizer()
    # No control token in the template, none in the prompt, a server that does not name its tokens.
    assert _count_by_parts(_cut_backend("{{ x }}"), prompt, tokens) is None
    assert _count_by_parts(_cut_backend(), "Hi", tokens) is None
    assert _count_by_parts(_cut_backend(), prompt, _tokenizer(named = False)) is None
    # Control tokens come back that were not seen here, or others: nothing is kept, nor tried again.
    for wrong in (lambda ids: [*ids, 3], lambda ids: ids[:-1] + [2]):
        backend, sent = _cut_backend(), []
        assert _count_by_parts(backend, prompt, tokens) == len(tokens(prompt))
        other = lambda text, **options: sent.append(text) or wrong(tokens(text, **options))
        assert _count_by_parts(backend, prompt + "<|turn|>new<|end|>", other) is None
        assert _count_by_parts(backend, prompt + "<|turn|>new", other) is None and len(sent) == 1


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("answer", [(503, {}), (200, {"tokens": None})])
@pytest.mark.parametrize("failing", range(5))
def test_one_failed_request_does_not_end_counting_by_parts(monkeypatch, strict, answer, failing):
    from core.inference import llama_cpp

    httpx, tokenizer, sent = llama_cpp.httpx, _tokenizer(front = ("<s>",)), []

    def respond(request):
        body = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json = {"prompt": prompt})
        sent.append(body["content"])
        if len(sent) == failing + 1:
            return httpx.Response(answer[0], json = answer[1])
        return httpx.Response(200, json = {"tokens": tokenizer(body.pop("content"), **body)})

    backend, _ = _setup(monkeypatch)
    vars(backend).update(vars(_cut_backend()))
    client = httpx._client.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport = httpx.MockTransport(respond), **kw)
    )
    # Requests 0 to 2 ask for the control tokens, 3 and 4 for new parts.
    for n in range(1, 5):
        prompt = "".join(_TURNS[:n])
        messages = [{"role": "user", "content": f"turn {n}"}]
        assert backend.count_chat_tokens(messages, strict = strict) == len(tokenizer(prompt))
    assert sent[-1] and _TURNS[3].startswith(sent[-1])  # parts again, not the whole prompt


@pytest.mark.parametrize("strict", [True, False])
def test_a_tokenizer_that_keeps_failing_is_no_count(monkeypatch, strict):
    from core.inference import llama_cpp

    httpx = llama_cpp.httpx
    backend, _ = _setup(monkeypatch)
    vars(backend).update(vars(_cut_backend()))

    def respond(request):
        found = request.url.path == "/apply-template"
        return httpx.Response(200 if found else 500, json = {"prompt": "<s>Hi"})

    client = httpx._client.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport = httpx.MockTransport(respond), **kw)
    )
    if strict:
        with pytest.raises(RuntimeError):
            backend.count_chat_tokens(_MESSAGES, strict = True)
    else:
        assert backend.count_chat_tokens(_MESSAGES) == 0
