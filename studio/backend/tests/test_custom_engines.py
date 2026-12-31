# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from core.inference import external_provider as ep
from core.inference.custom_engines import CUSTOM_ENGINES, CustomEngineReader, with_unstated

TEMPLATE = (
    "{% if preserve_thinking %}{{ m.reasoning_content }}{% endif %}{% if enable_thinking is false %}"
    "<think></think>{% endif %}{% if reasoning_effort in ['low', 'high', 'xhigh'] %}L{% endif %}"
)
REPLY = {"role": "assistant", "content": "a", "reasoning_content": "plan"}
CONFIG = {"enabled": True, "style": "reasoning_effort"}


class _Server:
    def __init__(self, monkeypatch, models, *routes):
        self.routes, self.headers = {"/v1/models": models, **dict(*routes)}, {}
        self.asked, self.sent = [], {}
        http = httpx.AsyncClient(transport = httpx.MockTransport(self.handle))
        monkeypatch.setattr(ep, "_client", lambda: http)
        monkeypatch.setattr(ep, "_http_client", http)
        served = ("engines", "ollama", "owners", "windows")
        for cache in ("custom_controls", "published_efforts", *(f"served_{s}" for s in served)):
            monkeypatch.setattr(ep, f"_{cache}", {})

    def handle(self, request):
        if request.url.path == "/v1/chat/completions":
            self.sent = json.loads(request.content)
            return httpx.Response(200, content = b"data: [DONE]\n\n")
        self.asked.append(request.url.raw_path.decode())
        body = self.routes.get(request.url.path)
        body = body(request) if callable(body) else body
        status = body if isinstance(body, int) else 404 if body is None else 200
        return httpx.Response(status, json = body, headers = self.headers)

    def run(self, use, config):
        client = ep.ExternalProviderClient("custom", "http://h:1/v1", "", reasoning_config = config)
        return asyncio.run(use(client))

    def read(self, model = None):
        async def use(client):
            return await CustomEngineReader(client).capabilities(await client.list_models(), model)

        engine, records = self.run(use, CONFIG)
        found = {r["id"]: r["reasoning"] and told(r["reasoning"]) for r in records}
        return engine and engine.id, found

    def send(self, **controls):
        model, config = controls.pop("model", "m"), controls.pop("config", CONFIG)
        messages = [{"role": "user", "content": "q"}, REPLY, {"role": "user", "content": "q2"}]

        async def use(client):
            return [x async for x in client.stream_chat_completion(messages, model, **controls)]

        self.run(use, config)
        return self.sent


def listing(*ids, **fields):
    return {"data": [{"id": i, **fields} for i in ids or ("m",)]}


def told(record):
    words = [*([] if record["mandatory"] else ["off"]), *(record["supported_efforts"] or ["on"])]
    default = {"none": "off"}.get(record["default_effort"], record["default_effort"])
    words = [f"{word}*" if word == default else word for word in words]
    return " ".join([*words, *(["keep"] if record["supports_preserve_thinking"] else [])])


def group(efforts):
    row = {"model_group": "m", "supported_reasoning_efforts": efforts}
    return {"/model_group/info": {"data": [row]}}


def props(template, *levels):
    caps = {"reasoning_effort_levels": [v for v in levels if v[0] != "!"]}
    caps["reasoning_effort_rejected"] = [v[1:] for v in levels if v[0] == "!"]
    return {"/props": {"chat_template": template, "chat_template_caps": caps}}


ALL = "off low high xhigh keep"
SECOND = {"/props": {"chat_template": TEMPLATE, "model_path": "/models/second.gguf"}}
NO_KEEP, ALWAYS = "{{ enable_thinking }}{{ reasoning_effort }}", "{{ reasoning_effort }}<think>"
WEBUI = {"/v1/internal/model/info": {"model_name": "m", "loader": "x"}}
POLICY, NO_POLICY = {"supported": True, "effort_levels": ["low"]}, {"supported": False}
GLM = {"chat_template": "{{ enable_thinking }}{{ clear_thinking }}"}
LOCALAI = {"/v1/models/capabilities": {"data": [{"id": "m", "capabilities": ["thinking"]}]}}
LARGE = {"reasoning": {"supported_efforts": ["max", "low"], "default_effort": "low"}}
QWEN = {"reasoning": {"supported_efforts": ["high", "low", "none"], "default_effort": "high"}}
LM_LEVELS = {"allowed_options": ["off", "low", "xhigh", "on"], "default": "xhigh"}
LM_MODEL = {"key": "a", "capabilities": {"reasoning": LM_LEVELS}}
LM_STUDIO = [{**LM_MODEL, "loaded_instances": [{"id": "a:2"}]}, {"key": "b"}]
LMS_API, LMS_TOLD = {"/api/v1/models": {"models": LM_STUDIO}}, ["off low xhigh*"] * 2
OLLAMA = {
    "a": ({"thinking": {"values": [False, "low", "max"], "default": "max"}}, "off low max*"),
    "b": ({"thinking": {"values": [False, True], "default": True}}, "off on"),
    "c": ({"thinking": {"values": ["low", "medium"], "default": "medium"}}, "low medium*"),
    "d": ({"thinking": {"values": [False], "default": False}}, None),
    "e": ({"capabilities": ["completion", "thinking"]}, "off on"),
    "f": ({"capabilities": ["completion"]}, None),
    "h": ({"capabilities": ["thinking"], "details": {"family": "gptoss"}}, "low medium high"),
    "i": ({"thinking": {"values": [False, True], "default": False}}, "off* on"),
    "g": (None, None),  # No answer, which is not the same as no thinking.
}
OLLAMA_API = {
    "/api/version": {"version": "0.40.22"},
    "/api/show": lambda request: OLLAMA[json.loads(request.content)["model"][0]][0],
}
OLLAMA_TOLD = [told for _, told in OLLAMA.values()][:-1]
OMLX_FIELDS = ("id", "reasoning_levels", "thinking_default", "preserve_thinking_default")
OMLX_A = ("a", ["off", "low", "xhigh"], True, True)
OMLX_ROWS = (OMLX_A, ("b", ["low"], None, None), ("c", ["off", "on"], False, None), ("d", [], 1, 1))
OMLX = {"models": [dict(zip(OMLX_FIELDS, row)) for row in OMLX_ROWS]}
OMLX["models"][1].update(id = "folder", model_alias = "b", additional_aliases = ["b2"])
VLLM = {"/tokenizer_info": {"chat_template": TEMPLATE}, "/version": {"version": "0.21.0"}}
OMLX_TOLD = ["off low xhigh keep", "low", "off* on", None, "low"]


@pytest.mark.parametrize(
    "engine, owner, entry, routes, expected",
    [
        ("splash", "splash", {"reasoning": {"thinks": True, "efforts": []}}, {}, "off on keep"),
        ("splash", "splash", {"reasoning": {"efforts": ["low"], "off": False}}, {}, "low keep"),
        ("splash", "splash", {"reasoning": {"thinks": False, "off": True}}, {}, ""),
        ("vllm", "vllm", {}, {"/tokenizer_info": GLM}, "off on keep"),
        ("koboldcpp", "koboldcpp", {}, {"/props": GLM}, "off low medium high"),
        ("strata", "strata", {"reasoning": {"efforts": ["max"]}}, props(NO_KEEP), "off max"),
        ("strata", "strata", {"reasoning": {"efforts": ["max"]}}, props(ALWAYS), "max"),
        ("strata", "strata", {"reasoning": {"thinks": True}}, props(ALWAYS), "low medium high"),
        ("vllm", "vllm", {}, {"/tokenizer_info": {"chat_template": "plain"}}, None),
        ("mtplx", "mtplx", {}, {"/v1/mtplx/settings": {"reasoning_policy": POLICY}}, "off low"),
        ("mtplx", "mtplx", {}, {"/v1/mtplx/settings": {"reasoning_policy": NO_POLICY}}, None),
        ("rapid-mlx", "rapid-mlx", {"reasoning_parser": "qwen3"}, {}, "off low medium high"),
        ("rapid-mlx", "rapid-mlx", {"is_hybrid": True}, {}, ""),
        ("mlx-vlm", None, {"reasoning_efforts": ["low", "high"]}, {}, "off low high"),
        ("mlx-vlm", None, {"reasoning_efforts": ["none"]}, {}, "off on"),
        ("localai", "localai", {}, LOCALAI, "off low medium high keep"),
        ("litellm", "hosted_vllm", {}, group(["none", "low", "max"]), "off low max"),
        ("litellm", "hosted_vllm", {}, group(["low", "max"]), "low max"),
        ("litellm", "hosted_vllm", {}, group([]), None),
        ("litellm", "hosted_vllm", {}, group(None), ""),
        ("basalt", "basalt", LARGE, {}, "low* max keep"),
        ("basalt", "basalt", QWEN, props(ALWAYS), "off low high*"),
        ("llamacpp", "llamacpp", {}, props("x", "low"), "low"),
        ("llamacpp", "llamacpp", {}, props(ALWAYS, "none", "low"), "off low medium high"),
        ("vllm", "vllm", {"parent": "base"}, VLLM, ALL),
        ("vllm", "vllm", {}, {**VLLM, "/version": {"version": "0.20.0"}}, "off low high keep"),
    ],
)
def test_what_each_engine_states(monkeypatch, engine, owner, entry, routes, expected):
    models = listing(**({"owned_by": owner} if owner else {}), **entry)
    found = _Server(monkeypatch, models, routes).read()
    assert found == (engine, {} if expected == "" else {"m": expected})


@pytest.mark.parametrize(
    "engine, owner, ids, routes, expected",
    [
        ("ollama", "library", [*"abcdef", "h", "i", "g"], OLLAMA_API, OLLAMA_TOLD),
        ("ollama", "user", ["a"], OLLAMA_API, OLLAMA_TOLD[:1]),
        ("lmstudio", "organization_owner", ["a", "a:2", "b"], LMS_API, LMS_TOLD),
        ("omlx", "omlx", [*"abcd", "b2"], {"/v1/models/status": OMLX}, OMLX_TOLD),
        ("koboldcpp", "koboldcpp", ["x/second", "a"], SECOND, [ALL]),
    ],
)
def test_each_model_has_its_own_answer(monkeypatch, engine, owner, ids, routes, expected):
    models = listing(*ids, owned_by = owner, status = {"value": "loaded"})
    found = _Server(monkeypatch, models, routes).read()
    assert found == (engine, dict(zip(ids, expected)))


@pytest.mark.parametrize("owner", ["llamacpp", "llama-swap"])
def test_a_router_is_asked_only_about_loaded_models_and_never_loads_one(monkeypatch, owner):
    models = listing("up", "down", "up2", owned_by = owner, status = {"value": "loaded"})
    models["data"][1]["status"] = {"value": "unloaded"}
    models["data"][2].update(aliases = ["other"], status = {"value": "sleeping"})
    server = _Server(monkeypatch, models, props(TEMPLATE, "max", "!xhigh"))
    assert server.read() == (owner, dict.fromkeys(("up", "up2"), "off low high max keep"))
    asked = [f"/props?model={model}&autoload=false" for model in ("up", "up2")]
    assert [url for url in server.asked if "props" in url] == asked
    assert list(server.read("other")[1]) == ["up2"]
    assert server.asked[-2:] == ["/v1/models", asked[1]]


def test_an_engine_without_levels_still_offers_to_keep_thoughts(monkeypatch):
    server = _Server(monkeypatch, listing("m", "n"))
    server.headers = {"server": "BaseHTTP/0.6 Python/3.13"}
    assert server.read() == ("mlx-lm", {})
    known = [{"id": "m", "reasoning": None}]
    added = lambda name: with_unstated(CUSTOM_ENGINES[name], known, listing("m", "n")["data"])
    assert added("mlx-lm")[0] == known[0]
    assert told(added("mlx-lm")[1]["reasoning"]) == "off low medium high keep"
    harmony = with_unstated(CUSTOM_ENGINES["vllm"], [], [{"id": "m", "parent": "gpt-oss-20b"}])
    assert told(harmony[0]["reasoning"]) == "low medium high"
    assert added("ollama") == added("omlx") == added("llamacpp") == known


ON, OFF, KEEP = {"enable_thinking": True}, {"enable_thinking": False}, {"preserve_thinking": True}
IN_TEMPLATE = {"chat_template_kwargs": ON}, {"chat_template_kwargs": OFF}
DROPS = {"clear_thinking": False, "drop_thinking": False}
KEEP_EITHER = {"chat_template_kwargs": {**KEEP, "preserve_reasoning": True}}
KEEP_ANY = {"chat_template_kwargs": {**KEEP, "preserve_reasoning": True, **DROPS}}


@pytest.mark.parametrize(
    "owner, on, off, none, keep",
    [
        ("koboldcpp", *IN_TEMPLATE, "none", KEEP_EITHER),
        ("vllm", *IN_TEMPLATE, "none", KEEP_ANY),
        ("mtplx", ON, OFF, None, {}),
        ("splash", {}, {}, "none", KEEP),
        ("omlx", *IN_TEMPLATE, "none", {"chat_template_kwargs": KEEP}),
        ("some-cloud", {}, {}, "none", {}),
    ],
)
def test_each_engine_is_sent_the_fields_it_reads(monkeypatch, owner, on, off, none, keep):
    server = _Server(monkeypatch, listing(owned_by = owner))
    fields = ("chat_template_kwargs", *OFF, *KEEP)
    extra = lambda **controls: {k: v for k, v in server.send(**controls).items() if k in fields}
    assert extra(reasoning_effort = "none") == off
    assert server.sent.get("reasoning_effort") == none
    assert extra(reasoning_effort = "high") == on
    kwargs = {**on.get("chat_template_kwargs", {}), **keep.get("chat_template_kwargs", {})}
    both = {**on, **keep, **({"chat_template_kwargs": kwargs} if kwargs else {})}
    assert extra(reasoning_effort = "high", preserve_thinking = True) == both
    assert server.sent["messages"][1] == {**REPLY, "reasoning": "plan"}


def test_keeping_thoughts_works_beside_the_thinking_switch_and_as_tags(monkeypatch):
    server = _Server(monkeypatch, listing(owned_by = "sglang"))
    config = {"enabled": True, "style": "chat_template_kwargs.enable_thinking"}
    sent = server.send(config = config, enable_thinking = True, preserve_thinking = False)
    dropped = {name: name in DROPS for name in KEEP_ANY["chat_template_kwargs"]}
    assert sent["chat_template_kwargs"] == {"enable_thinking": True, **dropped}
    assert "reasoning" not in sent["messages"][1]
    server = _Server(monkeypatch, listing(owned_by = "user"), WEBUI)
    sent = server.send(reasoning_effort = "none", preserve_thinking = True)
    assert sent["preserve_thinking"] is True and sent["enable_thinking"] is False
    assert sent["messages"][1] == {"role": "assistant", "content": "<think>\nplan\n</think>\n\na"}


def test_a_tool_round_keeps_its_thinking_after_the_earlier_thoughts_are_dropped(monkeypatch):
    async def use(client):
        client.earlier_thoughts_left = True
        asked = client.stream_chat_completion([REPLY], "m", preserve_thinking = True)
        return [x async for x in asked]

    webui = _Server(monkeypatch, listing(owned_by = "user"), WEBUI)
    webui.run(use, CONFIG)
    assert webui.sent["preserve_thinking"] is False
    assert webui.sent["messages"][0]["content"] == "<think>\nplan\n</think>\n\na"
    vllm = _Server(monkeypatch, listing(owned_by = "vllm"))
    vllm.run(use, CONFIG)
    assert vllm.sent["messages"][0] == {**REPLY, "reasoning": "plan"}


def test_a_level_reaches_only_a_model_that_can_think(monkeypatch):
    server = _Server(monkeypatch, listing(*"abcegi", "d:latest", owned_by = "library"), OLLAMA_API)
    sent = {i: server.send(model = i).get("reasoning_effort") for i in "abdegi"}
    assert sent == dict(a = "low", b = None, d = None, e = None, g = "medium", i = "medium")


def test_an_engine_that_is_still_starting_is_asked_again(monkeypatch):
    server = _Server(monkeypatch, listing(owned_by = "llamacpp"), {"/props": 503})
    assert server.send(reasoning_effort = "medium")["reasoning_effort"] == "medium"
    server.routes["/props"] = {"chat_template": TEMPLATE}
    assert server.send(reasoning_effort = "medium")["reasoning_effort"] == "low"


def test_a_send_asks_the_server_each_thing_once(monkeypatch):
    models = listing(owned_by = "llamacpp", meta = {"n_ctx": 4096})
    server = _Server(monkeypatch, models, props(TEMPLATE))

    async def use(client):
        await client.served_engine("m")
        return [x async for x in client.stream_chat_completion(messages, "m", **controls)]

    messages, controls = [{"role": "user", "content": "q"}], {"reasoning_effort": "medium"}
    server.run(use, CONFIG)
    assert server.sent["reasoning_effort"] == "low"
    asked = [url.split("?")[0] for url in server.asked]
    assert sorted(asked) == sorted(set(asked))


def test_an_answer_in_another_shape_does_not_stop_the_chat(monkeypatch):
    body = {"models": [{**LM_MODEL, "key": ["a"]}]}
    models = listing(owned_by = "organization_owner")
    server = _Server(monkeypatch, models, {"/api/v1/models": body})
    assert server.send(reasoning_effort = "high")["reasoning_effort"] == "high"


def test_off_names_none_only_where_the_template_takes_it(monkeypatch):
    by_effort = props("{% if reasoning_effort in ['none', 'low', 'high'] %}L{% endif %}")
    lists = [listing(reasoning_efforts = [level]) for level in ("low", "none")]
    for models, effort in zip([*lists, listing(owned_by = "tabbyAPI")], (None, "none", "none")):
        sent = _Server(monkeypatch, models, by_effort).send(reasoning_effort = "none")
        assert sent.get("reasoning_effort") == effort and "False" in str(sent)


def test_a_slow_detail_does_not_lose_the_engine(monkeypatch):
    server = _Server(monkeypatch, listing(owned_by = "mtplx"))
    server.routes["/v1/mtplx/settings"] = Mock(side_effect = asyncio.TimeoutError)
    assert server.send(reasoning_effort = "none")["enable_thinking"] is False


@pytest.mark.parametrize("owner, sent", [("some-cloud", "high"), ("llamacpp", "low")])
def test_another_model_name_has_the_listed_levels_only_on_a_one_model_server(
    monkeypatch, owner, sent
):
    server = _Server(monkeypatch, listing("a", owned_by = owner, **LARGE))
    assert server.send(model = "a", reasoning_effort = "high")["reasoning_effort"] == "low"
    assert server.send(model = "b", reasoning_effort = "high")["reasoning_effort"] == sent


def test_a_slow_probe_does_not_lose_the_listed_levels(monkeypatch):
    models = listing(owned_by = "some-cloud", **LARGE)
    server = _Server(
        monkeypatch, models, {"/model_group/info": Mock(side_effect = asyncio.TimeoutError)}
    )
    assert server.send(reasoning_effort = "max")["reasoning_effort"] == "max"


def test_a_server_that_is_slow_or_has_no_listing_is_not_asked_every_turn(monkeypatch):
    hang = Mock(side_effect = httpx.ReadTimeout("slow"))
    for models in (hang, None):
        server = _Server(monkeypatch, models)
        server.send(reasoning_effort = "high")
        asked = list(server.asked)
        assert server.send(reasoning_effort = "high")["reasoning_effort"] == "high"
        assert asked and server.asked == asked
