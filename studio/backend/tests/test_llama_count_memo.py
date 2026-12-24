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


_CONTROL = {"<s>": 1, "<|turn|>": 2, "<|end|>": 3}


def _tokenizer(text, add_special = True, parse_special = True, with_pieces = False):
    """Like llama-server: cut at control tokens first, each run of text on its own."""
    marks = "|".join(map(re.escape, _CONTROL)) if parse_special else "(?!)"
    pieces = ["<s>"] * add_special
    for part in re.split(f"({marks})", text):
        # Two letters a token from the start of the run: a cut anywhere else changes the count.
        pieces += [part] if part in _CONTROL and parse_special else re.findall(r"(?s).{1,2}", part)
    ids = [_CONTROL.get(p, 9 + len(p)) for p in pieces]
    return [{"id": i, "piece": p} for i, p in zip(ids, pieces)] if with_pieces else ids


def _cut_backend(template = "{{ '<s><|turn|>' }}<|end|> [note]"):
    tokens = [*_CONTROL, "[note]", "<unused>"]
    return SimpleNamespace(
        _process = SimpleNamespace(pid = 1), _chat_template = template, _markup_tokens = tokens
    )


def test_a_prompt_counts_what_its_parts_count():
    from core.inference.llama_cpp import _count_by_parts

    backend, sent, rng = _cut_backend(), [], random.Random(1)

    def tokens(text, **options):
        sent.append(text)
        return _tokenizer(text, **options)

    turns = [f"<|turn|>user\n{'word ' * n}<|end|>\n" for n in range(12)]
    for k in range(200):
        prompt = rng.choice(["", "<s>", "Hi "]) + "".join(rng.sample(turns, rng.randint(1, 9)))
        del sent[:]
        assert _count_by_parts(backend, prompt, tokens) == len(_tokenizer(prompt))
        # One request at most, once the control tokens are known, and none for what was sent before.
        assert k == 0 or len(sent) <= 1
    del sent[:]
    assert _count_by_parts(backend, prompt, tokens) and not sent
    assert backend._known_control_tokens[1] == _CONTROL


def test_a_prompt_that_cannot_be_cut_is_counted_whole():
    from core.inference.llama_cpp import _count_by_parts

    prompt = "<s><|turn|>user\nHi<|end|>"
    # No control token in the template, none in the prompt, a server that does not name its tokens.
    assert _count_by_parts(_cut_backend("{{ x }}"), prompt, _tokenizer) is None
    assert _count_by_parts(_cut_backend(), "Hi", _tokenizer) is None
    old = lambda text, with_pieces = False, **options: _tokenizer(text, **options)
    assert _count_by_parts(_cut_backend(), prompt, old) is None
    # A tokenizer that adds or drops a control token.
    backend = _cut_backend()
    assert _count_by_parts(backend, prompt, _tokenizer) == len(_tokenizer(prompt))
    more = lambda text, **options: [*_tokenizer(text, **options), 3, 3]
    assert _count_by_parts(backend, prompt + "<|turn|>new", more) is None
