# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the engine behind a Custom connection says about reasoning. Never loads a model or generates."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Optional

import httpx

from core.inference.provider_model_capabilities import (
    _sorted_efforts,
    custom_model_capabilities,
)

logger = logging.getLogger(__name__)

_TEMPLATE_SWITCH = ("chat_template_kwargs", "enable_thinking")
_TEMPLATE_KEEP = (
    ("chat_template_kwargs", "preserve_thinking"),
    ("chat_template_kwargs", "preserve_reasoning"),
)
# GLM's and DeepSeek's own names for the opposite, where the engine does not translate.
_DROPS = ("clear_thinking", "drop_thinking")
_ANY_TEMPLATE_KEEP = _TEMPLATE_KEEP + tuple(("chat_template_kwargs", name) for name in _DROPS)
_GUESSED_EFFORTS = ["low", "medium", "high"]
_MAX_DETAIL_CALLS = 8


@dataclass(frozen = True)
class CustomEngine:
    id: str
    name: str
    style: str = "reasoning_effort"
    # Body path of the on/off field, for engines where an effort alone does not switch thinking.
    switch: tuple[str, ...] = ()
    # Off sends only the switch, since "none" is refused or taken for a low level, unless the model
    # has no levels or its template turns off by "none" itself.
    misreads_none: bool = False
    # Body paths that keep earlier thoughts in the prompt; empty when a request cannot ask for it.
    keep: tuple[tuple[str, ...], ...] = ()
    # Reads earlier thoughts only from <think> tags in the content.
    tagged_thoughts: bool = False


CUSTOM_ENGINES = {
    engine.id: engine
    for engine in (
        CustomEngine("llamacpp", "llama.cpp", switch = _TEMPLATE_SWITCH, keep = _TEMPLATE_KEEP),
        CustomEngine("vllm", "vLLM", switch = _TEMPLATE_SWITCH, keep = _ANY_TEMPLATE_KEEP),
        CustomEngine("sglang", "SGLang", switch = _TEMPLATE_SWITCH, keep = _ANY_TEMPLATE_KEEP),
        CustomEngine("ollama", "Ollama"),
        CustomEngine("lmstudio", "LM Studio"),
        CustomEngine(
            "koboldcpp",
            "KoboldCpp",
            switch = _TEMPLATE_SWITCH,
            keep = _TEMPLATE_KEEP,
        ),
        CustomEngine(
            "tabbyapi", "TabbyAPI", switch = _TEMPLATE_SWITCH, misreads_none = True, keep = _TEMPLATE_KEEP
        ),
        CustomEngine(
            "textgen",
            "text-generation-webui",
            switch = ("enable_thinking",),
            misreads_none = True,
            keep = (("preserve_thinking",),),
            tagged_thoughts = True,
        ),
        CustomEngine(
            "transformers",
            "transformers serve",
            style = "chat_template_kwargs.enable_thinking",
            keep = _ANY_TEMPLATE_KEEP,
        ),
        CustomEngine("tgi", "TGI"),
        CustomEngine(
            "omlx",
            "oMLX",
            switch = _TEMPLATE_SWITCH,
            keep = _TEMPLATE_KEEP[:1],
        ),
        CustomEngine(
            "mlx-lm",
            "mlx-lm",
            style = "chat_template_kwargs.enable_thinking",
            keep = _ANY_TEMPLATE_KEEP,
        ),
        CustomEngine("mlx-vlm", "mlx-vlm", switch = ("enable_thinking",), misreads_none = True),
        CustomEngine("rapid-mlx", "Rapid-MLX"),
        CustomEngine("vllm-mlx", "vllm-mlx", switch = ("enable_thinking",), misreads_none = True),
        CustomEngine("mtplx", "MTPLX", switch = ("enable_thinking",), misreads_none = True),
        CustomEngine("splash", "Splash", keep = (("preserve_thinking",),)),
        CustomEngine("strata", "Strata", keep = _TEMPLATE_KEEP),
        CustomEngine("basalt", "Basalt", keep = _TEMPLATE_KEEP),
        CustomEngine("litellm", "LiteLLM"),
        CustomEngine("localai", "LocalAI", keep = _TEMPLATE_KEEP),
        CustomEngine("llama-swap", "llama-swap", switch = _TEMPLATE_SWITCH, keep = _ANY_TEMPLATE_KEEP),
    )
}
_OWNERS = {"tabbyAPI": "tabbyapi", "organization_owner": "lmstudio"}
# /props describes only the model in memory, whichever one the request names.
_ONE_MODEL_PROPS = frozenset({"koboldcpp", "tabbyapi"})
_PROPS_ENGINES = _ONE_MODEL_PROPS | {"llamacpp", "llama-swap", "strata", "basalt"}


def set_path(body: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        body = body.setdefault(key, {})
    body[path[-1]] = value


def set_keep(body: dict[str, Any], engine: CustomEngine, keep: bool) -> None:
    for path in engine.keep:
        set_path(body, path, keep != (path[-1] in _DROPS))


def listed_engine(entry: dict[str, Any]) -> Optional[CustomEngine]:
    """The engine a /v1/models entry names, without another request."""
    owner, model_id = entry.get("owned_by"), entry.get("id")
    if owner is None:
        return CUSTOM_ENGINES["mlx-vlm"] if "reasoning_efforts" in entry else None
    if not isinstance(owner, str) or not isinstance(model_id, str):
        return None
    if owner in _OWNERS or owner in CUSTOM_ENGINES:
        return CUSTOM_ENGINES[_OWNERS.get(owner, owner)]
    if owner == model_id:
        return CUSTOM_ENGINES["tgi"]
    if isinstance(entry.get("status"), dict) and model_id.startswith(f"{owner}/"):
        return CUSTOM_ENGINES["transformers"]
    return None


def _reasoning(
    values: Any,
    default: Any = None,
    *,
    can_turn_off: Optional[bool] = None,
    keeps: Optional[bool] = None,
    keeps_by_default: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """A list that may mix level names with off/on or false/true; None when it offers no thinking."""

    def word(value: Any) -> Any:
        if value is False or value == "off":
            return "none"
        return "on" if value is True else value

    words = [word(value) for value in values] if isinstance(values, list) else []
    efforts = [level for level in _sorted_efforts(words) or [] if level != "none"]
    if not efforts and "on" not in words:
        return None
    off = "none" in words if can_turn_off is None else can_turn_off
    default = word(default)
    return {
        "supported_efforts": efforts or None,
        "mandatory": not off,
        "default_effort": default if default in [*(["none"] if off else []), *efforts] else None,
        "supports_preserve_thinking": keeps,
        "preserve_thinking_default": keeps_by_default,
    }


def _from_listing(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Like the readers below: a record, None for a model without thinking, {} when it is not said."""
    found = custom_model_capabilities(entry)
    record = entry.get("reasoning")
    if found:
        reasoning = found["reasoning"]
        listed = record.get("supported_efforts") or ()
        always_on = entry.get("owned_by") == "basalt" and "none" not in listed
        if always_on or record.get("off") is False:
            reasoning["mandatory"] = True
            if reasoning["default_effort"] == "none":
                reasoning["default_effort"] = None
        return reasoning
    # False only says that it does not think by default.
    if isinstance(record, dict) and record.get("thinks") is True:
        return _reasoning(["on"], can_turn_off = record.get("off") is not False)
    efforts = entry.get("reasoning_efforts")
    if entry.get("owned_by") is None and isinstance(efforts, list) and efforts:
        # Only "none" is a model with a switch and no levels.
        return _reasoning([*efforts, "on"], can_turn_off = True)
    if entry.get("owned_by") == "rapid-mlx" and entry.get("reasoning_parser"):
        return _reasoning(_GUESSED_EFFORTS, can_turn_off = entry.get("always_reasoning") is not True)
    return {}


def _from_props(props: Any, model: str) -> Optional[dict[str, Any]]:
    from core.inference import external_provider as ep

    template = props.get("chat_template") if isinstance(props, dict) else None
    if not isinstance(template, str) or not template.strip():
        return {}
    caps = props.get("chat_template_caps")
    caps = caps if isinstance(caps, dict) else {}
    reasoning = ep._served_reasoning(template, model)
    levels = [v for v in _sorted_efforts(caps.get("reasoning_effort_levels")) or [] if v != "none"]
    if levels:
        # llama.cpp leaves out the level its template falls back to, so the two lists are joined.
        known = (reasoning or {}).get("supported_efforts") or []
        levels = _sorted_efforts([*known, *levels])
        always_on = reasoning is None and "none" not in caps["reasoning_effort_levels"]
        listed = {"supported_efforts": levels, "mandatory": always_on, "default_effort": None}
        reasoning = ep._with_listed_efforts(reasoning, listed)
        if "none" in caps["reasoning_effort_levels"]:
            reasoning["mandatory"] = False
    if reasoning is None:
        return None
    flags = ep._served_reasoning_flags(template, model)
    reasoning["off_is_effort"] = ep._served_off_effort(template, flags) == "none"
    refused = caps.get("reasoning_effort_rejected")
    if reasoning["supported_efforts"] and isinstance(refused, list):
        kept = [v for v in reasoning["supported_efforts"] if v not in refused]
        reasoning["supported_efforts"] = kept or reasoning["supported_efforts"]
        if reasoning["default_effort"] in refused:
            reasoning["default_effort"] = None
    reasoning["supports_preserve_thinking"] = (
        caps.get("supports_preserve_reasoning") is True or flags["supports_preserve_thinking"]
    )
    return reasoning


def _rows(body: Any, field: str) -> list[dict[str, Any]]:
    rows = body.get(field) if isinstance(body, dict) else None
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _from_omlx(body: Any) -> dict[str, Any]:
    found = {}
    for row in _rows(body, "models"):
        if not isinstance(row.get("reasoning_levels"), list):
            continue
        reasoning = _reasoning(
            row["reasoning_levels"],
            False if row.get("thinking_default") is False else None,
            keeps = row.get("preserve_thinking_default") is not None,
            keeps_by_default = row.get("preserve_thinking_default"),
        )
        # /v1/models lists the aliases, each as a model of its own.
        others = row.get("additional_aliases")
        names = [
            row.get("id"),
            row.get("model_alias"),
            *(others if isinstance(others, list) else []),
        ]
        found.update({name: reasoning for name in names if isinstance(name, str)})
    return found


def _from_lmstudio(body: Any) -> dict[str, Any]:
    found = {}
    for row in _rows(body, "models"):
        capabilities = row.get("capabilities")
        record = capabilities.get("reasoning") if isinstance(capabilities, dict) else None
        if not isinstance(record, dict):
            continue
        reasoning = _reasoning(record.get("allowed_options"), record.get("default"))
        loaded = [instance.get("id") for instance in _rows(row, "loaded_instances")]
        for model in (row.get("key"), *loaded):
            found[model] = reasoning
    return found


def _from_litellm(body: Any) -> dict[str, Any]:
    # Null means "not known"; an empty list is a model that refuses the field.
    return {
        row.get("model_group"): _reasoning(row["supported_reasoning_efforts"])
        for row in _rows(body, "data")
        if isinstance(row.get("supported_reasoning_efforts"), list)
    }


def _from_localai(body: Any) -> dict[str, Any]:
    return {
        row.get("id"): _reasoning(_GUESSED_EFFORTS, can_turn_off = True)
        for row in _rows(body, "data")
        if isinstance(row.get("capabilities"), list) and "thinking" in row["capabilities"]
    }


def _from_mtplx(body: Any) -> Optional[dict[str, Any]]:
    policy = body.get("reasoning_policy") if isinstance(body, dict) else None
    if not isinstance(policy, dict) or not isinstance(policy.get("supported"), bool):
        return {}
    if not policy["supported"]:
        return None
    levels = policy.get("effort_levels")
    values = [*(levels if isinstance(levels, list) else []), "on"]
    return _reasoning(values, policy.get("default_effort"), can_turn_off = True)


_LISTINGS = {
    "omlx": ("/models/status", _from_omlx),
    "lmstudio": ("/api/v1/models", _from_lmstudio),
    "litellm": ("/model_group/info", _from_litellm),
    "localai": ("/models/capabilities", _from_localai),
}


def with_unstated(
    engine: Optional[CustomEngine], records: list[dict[str, Any]], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Adds the usual levels for each model nothing is said about, if the engine can keep thoughts."""
    if engine is None or not engine.keep or engine.id in _PROPS_ENGINES or engine.id == "omlx":
        return records
    stated = {record["id"] for record in records}

    def usual(entry: dict[str, Any]) -> dict[str, Any]:
        # GPT-OSS always thinks, and its format drops earlier thoughts.
        names = f"{entry['id']} {entry.get('root')} {entry.get('parent')}"
        harmony = "gpt-oss" in names.lower()
        return _reasoning(_GUESSED_EFFORTS, can_turn_off = not harmony, keeps = not harmony)

    missing = [e for e in entries if e.get("id") and e["id"] not in stated]
    return [*records, *({"id": e["id"], "reasoning": usual(e)} for e in missing)]


class CustomEngineReader:
    def __init__(self, client):
        self._client = client
        self.unready = False
        self.recognised: Optional[CustomEngine] = None

    async def _json(
        self,
        path: str,
        params: Any = None,
        post: Any = None,
    ) -> Any:
        """None for anything but a JSON answer; paths under /models are below the /v1 base."""
        from core.inference import external_provider as ep

        join = ep._append_provider_path if path.startswith("/models/") else ep._native_server_path
        url = join(self._client.base_url, path)
        options = {
            "headers": self._client._auth_headers(),
            "timeout": ep._SERVED_WINDOW_TIMEOUT_S,
        }
        try:
            if post is None:
                response = await ep._client().get(url, params = params, **options)
            else:
                response = await ep._client().post(url, json = post, **options)
            self.unready |= response.status_code in (502, 503, 504)
            return response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("No %s from a Custom connection: %s", path, type(exc).__name__)
            self.unready |= isinstance(exc, httpx.NetworkError)
            return None

    async def _is_mlx_lm(self) -> bool:
        from core.inference import external_provider as ep
        try:
            response = await ep._client().get(
                ep._native_server_path(self._client.base_url, "/health"),
                headers = self._client._auth_headers(),
                timeout = ep._SERVED_WINDOW_TIMEOUT_S,
            )
        except httpx.HTTPError:
            return False
        # It names itself nowhere; this is Python's own http.server.
        return response.headers.get("server", "").startswith("BaseHTTP/")

    async def engine(self, entry: dict[str, Any]) -> Optional[CustomEngine]:
        found = listed_engine(entry)
        if found is not None:
            return found
        owner = entry.get("owned_by")
        if owner is None:
            return CUSTOM_ENGINES["mlx-lm"] if await self._is_mlx_lm() else None
        if owner == "user":
            info = await self._json("/v1/internal/model/info")
            named = isinstance(info, dict) and "model_name" in info and "loader" in info
            return CUSTOM_ENGINES["textgen"] if named else None
        is_ollama, info = await asyncio.gather(
            self._client.serves_ollama(), self._json("/model_group/info")
        )
        if is_ollama:
            return CUSTOM_ENGINES["ollama"]
        groups = _rows(info, "data")
        return CUSTOM_ENGINES["litellm"] if any("model_group" in g for g in groups) else None

    async def _props(
        self, engine: CustomEngine, entries: list[dict[str, Any]], wanted: list[dict[str, Any]]
    ) -> dict[str, Any]:
        from core.inference.external_provider import _resident_model_ids

        if engine.id in _ONE_MODEL_PROPS:
            props = await self._json("/props")
            path = props.get("model_path") if isinstance(props, dict) else None
            name = PurePath(path.replace("\\", "/")).name if isinstance(path, str) else ""
            ids = [e["id"] for e in entries]
            loaded = [i for i in ids if name and i.split("/")[-1] in (name, PurePath(name).stem)]
            found = {i: _from_props(props, i) for i in loaded or (ids if len(ids) == 1 else [])}
            for record in filter(None, found.values()):
                if engine.id == "koboldcpp" and not record["supported_efforts"]:
                    # It caps thinking by level itself, whatever the template takes.
                    record["supported_efforts"] = _GUESSED_EFFORTS
            return found
        ids = [i for i in _resident_model_ids(entries) if any(e["id"] == i for e in wanted)]
        (asked, known), self._client._read_props = self._client._read_props, ("", None)

        async def ask(model: str) -> Any:
            if known and asked == model:
                return known
            # A router or llama-swap would otherwise load the model it is asked about.
            return await self._json("/props", params = {"model": model, "autoload": "false"})

        answers = await self._each(ids, ask)
        return {i: _from_props(props, i) for i, props in zip(ids, answers)}

    async def _each(self, ids: list[str], ask) -> list[Any]:
        turn = asyncio.Semaphore(_MAX_DETAIL_CALLS)

        async def one(model: str) -> Any:
            async with turn:
                return await ask(model)

        return await asyncio.gather(*(one(model) for model in ids))

    async def _ollama(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [e["id"] for e in entries]
        answers = await self._each(ids, lambda i: self._json("/api/show", post = {"model": i}))
        found = {}
        for model, body in zip(ids, answers):
            if not isinstance(body, dict):
                continue
            thinking, names = body.get("thinking"), body.get("capabilities")
            if isinstance(thinking, dict):
                found[model] = _reasoning(thinking.get("values"), thinking.get("default"))
            elif isinstance(names, list):
                # Before Ollama listed the levels; a level sent to a model without thinking is an error.
                harmony = "gptoss" in f"{model} {body.get('details')}".replace("-", "")
                levels = _GUESSED_EFFORTS if harmony else [False, True]
                known = levels if "thinking" in names else []
                found[model] = _reasoning(known)
        return found

    async def _vllm(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        from core.inference.external_provider import _vllm_takes_full_effort

        info, version = await asyncio.gather(self._json("/tokenizer_info"), self._json("/version"))
        found = {e["id"]: _from_props(info, e["id"]) for e in entries}
        template = str(info.get("chat_template")) if isinstance(info, dict) else ""
        for record in filter(None, found.values()):
            record["supports_preserve_thinking"] |= any(name in template for name in _DROPS)
        if not _vllm_takes_full_effort(
            version.get("version") if isinstance(version, dict) else None
        ):
            # Older releases refuse the request for any other level, whatever the template takes.
            for record in filter(None, found.values()):
                kept = [v for v in record["supported_efforts"] or [] if v in _GUESSED_EFFORTS]
                record["supported_efforts"] = kept or None
                if record["default_effort"] not in ("none", *kept):
                    record["default_effort"] = None
        return found

    async def capabilities(
        self,
        entries: list[dict[str, Any]],
        model: Optional[str] = None,
    ) -> tuple[Optional[CustomEngine], list[dict[str, Any]]]:
        """The engine, and a record per model it describes; ``reasoning`` None means no thinking.

        With ``model``, only that one, matched as the server would: by id, alias, or being the only one.
        """
        from core.inference.external_provider import _with_listed_efforts

        entries = [e for e in entries if isinstance(e.get("id"), str) and e["id"]]
        if not entries:
            return None, []
        wanted = entries
        if model and len(entries) > 1:
            names = (model, f"{model}:latest")
            wanted = [e for e in entries if e["id"] in names] or [
                e for e in entries if isinstance(e.get("aliases"), list) and model in e["aliases"]
            ]
            wanted = wanted[:1]
        engine = self.recognised = await self.engine((wanted or entries)[0])
        found = {e["id"]: r for e in wanted if (r := _from_listing(e)) != {}}
        if engine is None:
            return None, [{"id": i, "reasoning": r} for i, r in found.items()]
        details: dict[str, Any] = {}
        if engine.id in _PROPS_ENGINES:
            details = await self._props(engine, entries, wanted)
        elif engine.id in _LISTINGS:
            path, read = _LISTINGS[engine.id]
            details = read(await self._json(path))
        elif engine.id == "ollama":
            details = await self._ollama(wanted)
        elif engine.id == "vllm":
            details = await self._vllm(wanted)
        elif engine.id == "mtplx":
            policy = _from_mtplx(await self._json("/v1/mtplx/settings"))
            details = {e["id"]: policy for e in wanted}
        details = {i: r for i, r in details.items() if r != {}}
        records = []
        for model_id in (e["id"] for e in wanted):
            if model_id not in found and model_id not in details:
                continue
            listed, detail = found.get(model_id), details.get(model_id)
            reasoning = listed or detail
            if listed and detail and not listed["supported_efforts"]:
                reasoning = detail
            elif listed and detail:
                reasoning = _with_listed_efforts(detail, listed)
                if engine.id == "basalt":
                    # It can close the thinking block itself where the template cannot.
                    reasoning["mandatory"] = listed["mandatory"]
            if reasoning and reasoning.get("supports_preserve_thinking") is None:
                reasoning["supports_preserve_thinking"] = bool(engine.keep)
            records.append({"id": model_id, "reasoning": reasoning})
        return engine, records
