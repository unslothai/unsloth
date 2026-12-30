# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_generate_image_tool import (  # noqa: E402,F401
    OWNER,
    STATUS,
    _in_thread,
    engine,
    isolated,
    keepwarm,
    server_loop,
)

from core.inference import diffusion_lora, tools  # noqa: E402
from core.inference import generate_image_tool as tool  # noqa: E402

LORA_STATUS = {**STATUS, "supports_lora": True}


def _install(
    stem: str,
    *,
    families = ("z-image",),
    trigger = None,
    weight_default = None,
    ext = ".safetensors",
) -> Path:
    root = diffusion_lora.loras_dir()
    path = root / f"{stem}{ext}"
    path.write_bytes(b"\0" * 16)
    meta: dict = {"families": list(families), "kind": "diffusion-lora"}
    if trigger is not None:
        meta["trigger_prompt"] = trigger
    if weight_default is not None:
        meta["weight_default"] = weight_default
    path.with_suffix(".json").write_text(json.dumps(meta), encoding = "utf-8")
    return path


def _props(status) -> dict:
    return tool.generate_image_schema(status)["function"]["parameters"]["properties"]


def _run(arguments, monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path / "w"))
    return _in_thread(OWNER, tools.execute_tool, "generate_image", arguments, session_id = "s")


def test_no_installed_lora_keeps_the_schema_unchanged(engine):
    before = tool.generate_image_schema(STATUS)
    assert "loras" not in _props(LORA_STATUS)
    assert tool.generate_image_schema(LORA_STATUS) == before


def test_installed_compatible_loras_are_listed_with_their_trigger(engine):
    _install("home-renovator", trigger = "hmrnv style", weight_default = 0.8)
    _install("flux-only", families = ("flux.1",))
    loras = _props(LORA_STATUS)["loras"]
    assert loras["type"] == "array" and loras["maxItems"] == 8
    item = loras["items"]
    assert item["properties"]["id"]["enum"] == ["home-renovator"]
    assert item["properties"]["weight"]["minimum"] == 0
    assert item["properties"]["weight"]["maximum"] == 2
    assert item["required"] == ["id"]
    assert "home-renovator" in loras["description"]
    assert "hmrnv style" in loras["description"]
    assert "0.8" in loras["description"]
    assert "flux-only" not in loras["description"]


@pytest.mark.parametrize(
    "status",
    [
        {**STATUS},
        {**STATUS, "supports_lora": False},
        {**STATUS, "supports_lora": True, "loaded": False},
        {},
        {**STATUS, "supports_lora": True, "family": "minimax-h3-image"},
        {**STATUS, "supports_lora": True, "transformer_quant": "int8"},
    ],
)
def test_loads_that_cannot_take_a_chat_lora_do_not_advertise_one(engine, status):
    _install("home-renovator", families = ())
    assert "loras" not in _props(status)


def test_a_baked_build_offers_only_its_baked_adapters(engine):
    _install("home-renovator", trigger = "hmrnv style")
    _install("other-style")
    status = {
        **LORA_STATUS,
        "transformer_quant": "int8",
        "baked_lora_specs": [{"id": "home-renovator", "weight": 1.0}],
    }
    loras = _props(status)["loras"]
    assert loras["items"]["properties"]["id"]["enum"] == ["home-renovator"]
    assert 'trigger "hmrnv style"' in loras["description"]


def test_gguf_adapters_are_offered_only_on_sd_cpp(engine):
    _install("home-renovator")
    _install("gguf-style", ext = ".gguf")
    enum = lambda status: _props(status)["loras"]["items"]["properties"]["id"]["enum"]
    assert enum(LORA_STATUS) == ["home-renovator"]
    assert set(enum({**LORA_STATUS, "engine": "sd_cpp"})) == {"home-renovator", "gguf-style"}


def test_hub_cache_lookup_reads_the_active_studio_cache(monkeypatch, tmp_path):
    import huggingface_hub
    from utils import hf_cache_settings

    seen = {}

    def lookup(
        repo_id,
        filename,
        cache_dir = None,
        **_kwargs,
    ):
        seen["cache_dir"] = cache_dir
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = tmp_path / "hub")
    )
    entry = SimpleNamespace(repo_id = "org/lora", weight_name = "lora.safetensors")
    assert tool._hub_lora_cached(entry) is True
    assert seen["cache_dir"] == str(tmp_path / "hub")


def test_hub_catalog_adapters_are_offered_only_once_downloaded(engine, monkeypatch):
    status = {**LORA_STATUS, "family": "krea-2"}
    monkeypatch.setattr(tool, "_hub_lora_cached", lambda entry: False)
    assert "loras" not in _props(status)
    monkeypatch.setattr(
        tool, "_hub_lora_cached", lambda entry: entry.id == "krea/Krea-2-LoRA-neondrip"
    )
    assert _props(status)["loras"]["items"]["properties"]["id"]["enum"] == [
        "krea/Krea-2-LoRA-neondrip"
    ]


def test_step_distill_adapters_are_not_offered(engine, monkeypatch):
    monkeypatch.setattr(tool, "_hub_lora_cached", lambda entry: True)
    assert "loras" not in _props({**LORA_STATUS, "family": "qwen-image"})


def test_omitted_or_empty_loras_send_the_same_request_as_before(engine):
    _install("home-renovator")
    for arguments in ({}, {"loras": None}, {"loras": []}):
        request = tool._build_request(arguments, "p", LORA_STATUS)
        assert "loras" not in request.model_fields_set
        assert request.loras is None


def test_a_picked_lora_reaches_the_engine(engine, server_loop, keepwarm, monkeypatch, tmp_path):
    _install("home-renovator", trigger = "hmrnv style")
    engine.status_dict["supports_lora"] = True
    result = _run(
        {
            "prompt": "hmrnv style, a sage green kitchen",
            "loras": [{"id": "home-renovator", "weight": 0.7}],
        },
        monkeypatch,
        tmp_path,
    )
    assert result.startswith("Generated a 1024x1024 image"), result
    assert engine.calls[0]["loras"] == [("home-renovator", 0.7)]


def test_the_picked_id_resolves_offline_to_the_installed_file(engine):
    path = _install("home-renovator")
    request = tool._build_request({"loras": ["home-renovator"]}, "p", LORA_STATUS)
    resolved = diffusion_lora.resolve_specs(
        [(s.id, s.weight) for s in request.loras], family = "z-image", local_files_only = True
    )
    assert [(r.id, r.path, r.weight) for r in resolved] == [("home-renovator", str(path), 1.0)]


def test_weights_are_clamped_and_default_to_the_adapter_default(engine):
    _install("a", weight_default = 0.6)
    _install("b")
    _install("c")
    request = tool._build_request(
        {"loras": [{"id": "a"}, {"id": "b", "weight": 9}, {"id": "c", "weight": -1}]},
        "p",
        LORA_STATUS,
    )
    assert [(s.id, s.weight) for s in request.loras] == [("a", 0.6), ("b", 2.0), ("c", 0.0)]


@pytest.mark.parametrize(
    "loras, expected",
    [
        ([{"id": "nope"}], "unknown LoRA 'nope'"),
        ([{"id": "org/some-hub-lora"}], "unknown LoRA 'org/some-hub-lora'"),
        ([{"id": "flux-only"}], "built for flux.1, not the loaded z-image model"),
        ([{"id": "home-renovator"}, {"id": "home-renovator"}], "listed more than once"),
        ([{"id": "home-renovator", "weight": "strong"}], "weight must be a number"),
        ([{"id": "home-renovator", "weight": True}], "weight must be a number"),
        ([{"weight": 1}], "needs an id"),
        ("home-renovator", "list"),
        ([{"id": f"x{i}"} for i in range(9)], "at most 8"),
    ],
)
def test_bad_lora_arguments_return_a_clear_tool_error(
    engine, server_loop, keepwarm, monkeypatch, tmp_path, loras, expected
):
    _install("home-renovator")
    _install("flux-only", families = ("flux.1",))
    engine.status_dict["supports_lora"] = True
    result = _run({"prompt": "p", "loras": loras}, monkeypatch, tmp_path)
    assert result.startswith("Error: invalid generate_image arguments:"), result
    assert expected in result, result
    assert engine.calls == []


def test_unknown_lora_error_names_the_available_ones(engine):
    _install("home-renovator")
    with pytest.raises(ValueError, match = "Available: home-renovator"):
        tool._build_request({"loras": [{"id": "nope"}]}, "p", LORA_STATUS)


def test_a_model_without_lora_support_refuses_a_pick(engine):
    _install("home-renovator")
    status = {**STATUS, "supports_lora": False, "lora_unavailable_reason": "Not on this engine."}
    with pytest.raises(ValueError, match = "cannot apply LoRAs here: Not on this engine."):
        tool._build_request({"loras": [{"id": "home-renovator"}]}, "p", status)


def test_a_bare_hub_repo_id_never_triggers_a_download(engine, monkeypatch):
    _install("home-renovator")
    calls = []
    monkeypatch.setattr(
        diffusion_lora, "hf_hub_download_with_xet_fallback", lambda *a, **k: calls.append(a)
    )
    with pytest.raises(ValueError, match = "unknown LoRA"):
        tool._build_request({"loras": [{"id": "org/any-public-lora"}]}, "p", LORA_STATUS)
    assert calls == []


def test_the_loads_own_adapters_stay_pickable(engine):
    status = {**LORA_STATUS, "load_lora_specs": [{"id": "org/tarot-lora", "weight": 0.8}]}
    assert _props(status)["loras"]["items"]["properties"]["id"]["enum"] == ["org/tarot-lora"]
    request = tool._build_request({"loras": [{"id": "org/tarot-lora", "weight": 0.3}]}, "p", status)
    assert [(s.id, s.weight) for s in request.loras] == [("org/tarot-lora", 0.3)]


class _HubSeam:
    def __init__(
        self,
        tmp_path,
        cached = True,
    ):
        self.calls: list[bool] = []
        self.cached = cached
        self.tmp_path = tmp_path

    def __call__(
        self,
        repo_id,
        filename,
        token = None,
        *,
        local_files_only = False,
        **_kwargs,
    ):
        from huggingface_hub.errors import LocalEntryNotFoundError

        self.calls.append(bool(local_files_only))
        if local_files_only and not self.cached:
            raise LocalEntryNotFoundError("Cannot find the requested files in the disk cache.")
        path = self.tmp_path / filename
        path.write_bytes(b"\0" * 16)
        return str(path)


def _resolving_engine(
    engine,
    monkeypatch,
    tmp_path,
    *,
    cached = True,
):
    seam = _HubSeam(tmp_path, cached = cached)
    monkeypatch.setattr(diffusion_lora, "hf_hub_download_with_xet_fallback", seam)
    monkeypatch.setattr(tool, "_hub_lora_cached", lambda entry: True)
    engine.status_dict.update(supports_lora = True, family = "krea-2")
    plain_generate = engine.generate

    def generate(**kwargs):
        if kwargs.get("loras"):
            diffusion_lora.resolve_specs(kwargs["loras"], family = "krea-2")
        return plain_generate(**kwargs)

    monkeypatch.setattr(engine, "generate", generate)
    return seam


_HUB_LORA = "krea/Krea-2-LoRA-neondrip"


def test_a_chat_picked_hub_lora_resolves_cache_only(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    seam = _resolving_engine(engine, monkeypatch, tmp_path)
    result = _run({"prompt": "neon city", "loras": [{"id": _HUB_LORA}]}, monkeypatch, tmp_path)
    assert result.startswith("Generated a 1024x1024 image"), result
    assert seam.calls == [True]


def test_a_chat_picked_hub_lora_missing_from_the_cache_is_refused_without_a_download(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    seam = _resolving_engine(engine, monkeypatch, tmp_path, cached = False)
    result = _run({"prompt": "neon city", "loras": [{"id": _HUB_LORA}]}, monkeypatch, tmp_path)
    assert seam.calls == [True]
    assert not result.startswith("Generated"), result
    assert _HUB_LORA in result and "not downloaded" in result, result


def test_images_page_requests_still_resolve_online(engine, keepwarm, monkeypatch, tmp_path):
    import asyncio

    from models.inference import DiffusionGenerateRequest
    from routes.inference import _generate_diffusion_image_core

    seam = _resolving_engine(engine, monkeypatch, tmp_path)
    request = DiffusionGenerateRequest(prompt = "neon city", loras = [{"id": _HUB_LORA, "weight": 1.0}])
    asyncio.run(_generate_diffusion_image_core(request))
    assert seam.calls == [False]
    assert diffusion_lora.resolve_specs([(_HUB_LORA, 1.0)], family = "krea-2")
    assert seam.calls == [False, False]


def _install_adapter(stem: str, keys) -> None:
    from safetensors.torch import save_file

    import torch

    path = _install(stem)
    save_file({k: torch.zeros(2, 2) for k in keys}, str(path))


def _install_klein(stem: str, keys, **meta) -> None:
    _install_adapter(stem, keys)
    path = diffusion_lora.loras_dir() / f"{stem}.json"
    path.write_text(json.dumps({"families": ["flux.2-klein"], **meta}), encoding = "utf-8")


TP_INT8 = {**LORA_STATUS, "transformer_quant": "int8", "tp_lora": True}
_PLAIN = (
    "transformer.blocks.0.attn.to_q.lora_A.weight",
    "transformer.blocks.0.attn.to_q.lora_B.weight",
)


def test_a_tp_int8_load_offers_side_branch_adapters_without_a_reload(engine):
    _install_adapter("plain", _PLAIN)
    _install_adapter(
        "kron", ("transformer.blocks.0.attn.to_q.lokr_w1", "transformer.blocks.0.attn.to_q.lokr_w2")
    )
    _install_adapter("dora", (*_PLAIN, "transformer.blocks.0.attn.to_q.lora_magnitude_vector"))
    _install_adapter("biased", (*_PLAIN, "transformer.blocks.0.attn.to_q.lora_B.bias"))
    _install("broken")
    assert _props(TP_INT8)["loras"]["items"]["properties"]["id"]["enum"] == ["plain"]
    assert "loras" not in _props({**TP_INT8, "tp_lora": False})
    request = tool._build_request({"loras": [{"id": "plain", "weight": 0.5}]}, "p", TP_INT8)
    assert [(s.id, s.weight) for s in request.loras] == [("plain", 0.5)]
    with pytest.raises(
        ValueError, match = "cannot run on this two-card tensor-parallel load: it is a LoKR adapter"
    ):
        tool._build_request({"loras": [{"id": "kron"}]}, "p", TP_INT8)


def test_a_tp_load_with_only_unfit_adapters_says_why(engine):
    _install_adapter("dora", (*_PLAIN, "transformer.blocks.0.attn.to_q.dora_scale"))
    assert "loras" not in _props(TP_INT8)
    with pytest.raises(ValueError, match = "tensor-parallel load: it is a DoRA adapter"):
        tool._build_request({"loras": [{"id": "dora"}]}, "p", TP_INT8)


@pytest.fixture
def swapped(monkeypatch, engine):
    from core.inference import chat_media_swap, media_chat_tools, media_locality
    from core.inference.media_model_index import MediaModelPick

    box = {
        "pick": MediaModelPick("Tongyi-MAI/Z-Image-Turbo", "/models/z", None, "pipeline"),
        "engine": "diffusers",
        "missing": False,
    }
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    monkeypatch.setattr(chat_media_swap, "chat_can_swap", lambda: True)
    monkeypatch.setattr(chat_media_swap, "swap_enabled", lambda **k: True)
    monkeypatch.setattr(chat_media_swap, "default_image_model", lambda: "z")
    monkeypatch.setattr(chat_media_swap, "resolve_swap_pick", lambda name: box["pick"])
    monkeypatch.setattr(media_locality, "denoiser_missing", lambda pick: box["missing"])
    monkeypatch.setattr(media_locality, "predicted_engine", lambda *a, **k: box["engine"])
    return box


def _offered_ids() -> list:
    from core.inference.media_chat_tools import offered_media_chat_tools

    (offered,) = offered_media_chat_tools({"generate_image"})
    loras = offered["function"]["parameters"]["properties"].get("loras")
    return loras["items"]["properties"]["id"]["enum"] if loras else []


def test_a_swapped_out_generator_still_offers_its_loras(swapped):
    assert _offered_ids() == []
    _install("home-renovator", trigger = "hmrnv style")
    _install("flux-only", families = ("flux.1",))
    _install("gguf-style", ext = ".gguf")
    assert _offered_ids() == ["home-renovator"]
    swapped["engine"] = "sd_cpp"
    assert set(_offered_ids()) == {"home-renovator", "gguf-style"}


class _Planner:
    """Studio's download plan for a model whose INT8 file is on disk and whose full-size transformer is not."""

    def __init__(self, with_lora):
        self.with_lora, self.asked, self.online = with_lora, [], True

    def download_plan(
        self,
        repo_id,
        *,
        loras = None,
        transformer_quant = None,
        **_kwargs,
    ):
        self.asked.append((transformer_quant, loras))
        if not self.online:
            return {"total_bytes": 0, "entries": [], "plan_failed": True}
        missing = self.with_lora if loras else 0
        if transformer_quant not in (None, "int8"):
            missing = 7_751_109_744
        return {"total_bytes": missing, "entries": [{"repo_id": repo_id}] if missing else []}


@pytest.fixture
def first_offer(swapped, monkeypatch):
    from core.inference import media_locality
    from core.inference.media_model_index import MediaModelPick

    repo = "black-forest-labs/FLUX.2-klein-4B"
    planner = _Planner(with_lora = 0)
    swapped.update(missing = True, pick = MediaModelPick(repo, repo, None, "pipeline"))
    monkeypatch.setattr(tool, "_LORA_LOADS", {}, raising = False)
    monkeypatch.setattr(media_locality, "_SEARCHES", {})
    monkeypatch.setattr(media_locality, "planners_for", lambda *a, **k: [planner])
    monkeypatch.setattr(media_locality, "plan_gpu_ordinal", lambda *a, **k: None)
    return planner


def test_the_first_download_of_a_model_offers_the_users_own_lora(first_offer):
    from core.inference import chat_media_swap as swap

    _install_klein("sketch", _PLAIN, weight_default = 0.7)
    _install("for-another-model")
    assert _offered_ids() == ["sketch"]
    assert (None, [("sketch", 0.7)]) in first_offer.asked
    asked = len(first_offer.asked)
    assert _offered_ids() == ["sketch"] and len(first_offer.asked) == asked
    pick = swap.resolve_swap_pick("z")
    assert swap._downloaded_build(pick, [{"id": "sketch", "weight": 0.7}]) == {}


def _refusal(lora_id: str) -> str:
    offers, about = tool._swap_loras("z")
    with pytest.raises(ValueError) as refused:
        tool._lora_selection([{"id": lora_id}], about, offers)
    return str(refused.value)


def test_a_lora_that_needs_a_download_is_refused_with_its_size(first_offer):
    from core.inference import chat_media_swap as swap

    first_offer.with_lora = 7_751_109_744
    _install_klein("sketch", _PLAIN)
    _install("for-another-model")
    assert _offered_ids() == []
    why = _refusal("sketch")
    assert "full-size transformer" in why and "7.8 GB" in why and "Images page" in why
    assert "install" not in why
    assert "is built for z-image, not flux.2-klein" in _refusal("for-another-model")
    assert "install and pick adapters" in _refusal("nobody-has-this")
    with pytest.raises(swap.SwapUnavailable, match = "full-size transformer.*7.8 GB"):
        swap._downloaded_build(swap.resolve_swap_pick("z"), [{"id": "sketch", "weight": 1.0}])


def test_a_lora_on_joined_layers_does_not_hide_the_other_one(first_offer, monkeypatch):
    joined = "transformer.single_transformer_blocks.0.attn.to_qkv.lokr_w1"
    plan = first_offer.download_plan

    def by_kind(
        repo_id,
        *,
        loras = None,
        **kwargs,
    ):
        first_offer.with_lora = 7_751_109_744 if loras and loras[0][0] == "joined" else 0
        return plan(repo_id, loras = loras, **kwargs)

    monkeypatch.setattr(first_offer, "download_plan", by_kind)
    _install_klein("joined", (joined,))
    _install_klein("sketch", _PLAIN)
    assert _offered_ids() == ["sketch"]
    assert "7.8 GB" in _refusal("joined")


@pytest.mark.parametrize("scheme, offered", [("int8", ["sketch"]), (None, [])])
def test_without_the_hub_the_file_on_disk_decides(
    first_offer, swapped, monkeypatch, tmp_path, scheme, offered
):
    from contextlib import nullcontext

    from core.inference import diffusion, diffusion_denoiser_prequant as seeds, media_locality
    from core.inference.media_model_index import MediaModelPick

    first_offer.online = False
    planned = []
    backend = SimpleNamespace(
        _pipeline_planned_denoiser_scheme = lambda fam, **k: planned.append(k) or scheme,
        _rocm_native_read_scope = lambda *_a: nullcontext(),
    )
    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(seeds, "denoiser_prequant_cached", lambda fam, s, **k: s == "int8")
    _install_klein("sketch", _PLAIN)
    assert _offered_ids() == offered
    # A half snapshot folder, as an earlier download leaves it, is planned under its repository.
    monkeypatch.setattr(media_locality, "snapshot_load_repo", lambda *_a: "org/klein")
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Flux2KleinPipeline", "transformer": ["diffusers", "X"]})
    )
    swapped["pick"] = MediaModelPick(swapped["pick"].model_id, str(tmp_path), None, "pipeline")
    assert _offered_ids() == offered
    assert planned[-1]["base"] == planned[-1]["repo_id"] == "org/klein"
    assert planned[0]["local_files_only"] and planned[0]["loras"] == [("sketch", 1.0)]


def test_an_installed_lora_the_loaded_int8_model_lacks_is_not_called_missing(engine):
    _install("sketch")
    status = {**LORA_STATUS, "transformer_quant": "int8"}
    with pytest.raises(ValueError, match = "is installed, but the loaded INT8 model"):
        tool._lora_selection([{"id": "sketch"}], status)


def test_a_swap_that_cannot_load_a_lora_offers_none(swapped, monkeypatch):
    from core.inference import media_locality

    _install("home-renovator", families = ())
    swapped["missing"] = True
    assert _offered_ids() == []
    swapped.update(missing = False, pick = None)
    assert _offered_ids() == []

    def refuse(*_a, **_k):
        raise ValueError("no engine applies LoRAs")

    swapped["pick"] = SimpleNamespace()
    monkeypatch.setattr(media_locality, "normalized_pick", lambda pick: pick)
    monkeypatch.setattr(
        media_locality, "detected_image_family", lambda pick: SimpleNamespace(name = "z-image")
    )
    monkeypatch.setattr(media_locality, "predicted_engine", refuse)
    assert _offered_ids() == []


@pytest.mark.parametrize(
    "raw, loaded_with",
    [
        ([{"id": "home-renovator"}], [{"id": "home-renovator", "weight": 0.8}]),
        ([{"id": "home-renovator", "weight": 0}], None),
        ([], None),
        (None, None),
    ],
)
def test_the_swap_loads_the_image_model_with_the_picks(
    swapped, monkeypatch, tmp_path, server_loop, raw, loaded_with
):
    from core.inference import chat_media_swap

    _install("home-renovator", weight_default = 0.8)
    seen = {}
    monkeypatch.setattr(
        chat_media_swap, "run_in_tool", lambda **kwargs: seen.update(kwargs) or "rendered"
    )
    assert "rendered" in _run({"prompt": "a", "loras": raw}, monkeypatch, tmp_path)
    assert seen.get("loras") == loaded_with


def test_a_bad_pick_is_refused_before_the_swap(swapped, monkeypatch, tmp_path, server_loop):
    from core.inference import chat_media_swap

    _install("home-renovator")
    monkeypatch.setattr(chat_media_swap, "run_in_tool", lambda **k: pytest.fail("swapped"))
    out = _run({"prompt": "a", "loras": [{"id": "org/repo"}]}, monkeypatch, tmp_path)
    assert "unknown LoRA 'org/repo'" in out and "home-renovator" in out


def test_denoiser_missing_reads_the_snapshot(tmp_path):
    from core.inference.media_locality import denoiser_missing
    from core.inference.media_model_index import MediaModelPick

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", "X"]})
    )
    pick = MediaModelPick("org/z", str(tmp_path), None, "pipeline")
    assert denoiser_missing(pick)
    weights = tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"\0" * 16)
    assert not denoiser_missing(pick)
