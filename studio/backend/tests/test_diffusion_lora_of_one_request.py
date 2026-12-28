# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA that one request puts in place of the load's is not what the next request without ``loras`` gets."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_account_inference_isolation import ALICE, BOB, OWNER, client_for  # noqa: E402
from test_diffusion_gguf_int8_real_load import DIM, _transformer, _write_base  # noqa: E402
from test_diffusion_routes import client  # noqa: E402,F401
from test_openai_images_generations_route import _make_client  # noqa: E402

import core.inference.diffusion as d  # noqa: E402
import core.inference.image_gallery as gallery  # noqa: E402
import core.inference.prequant_legacy_int8 as i8  # noqa: E402
from core.inference import diffusion_lora as dl  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference.diffusion_convrot import quantize_convrot_int8_weight  # noqa: E402
from core.inference.diffusion_torchao_patches import (  # noqa: E402
    install_peft_torchao_dispatch_guard,
)

LAYERS = [f"layers.0.attention.to_{x}" for x in "qkv"]
ONE, TWO = [("one", 1.0)], [("two", 1.0)]
HIDDEN = "another account's LoRA"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A tiny Z-Image from the real loader, its attention then INT8 with the LoRA "one" beside it."""
    from safetensors.torch import save_file

    if i8._int8_tensor_api() is None:
        pytest.skip(reason = "torchao's INT8 tensor class is missing in this PyTorch build")
    install_peft_torchao_dispatch_guard()
    base, model = tmp_path / "base", _transformer()
    _write_base(base, model)
    model.save_pretrained(str(base / "transformer"))
    for seed, name in enumerate(("one", "two")):
        g = torch.Generator().manual_seed(seed)
        save_file(
            {
                f"transformer.{layer}.lora_{ab}.weight": torch.randn(
                    *((4, DIM) if ab == "A" else (DIM, 4)), generator = g
                )
                * 0.2
                for layer in LAYERS
                for ab in "AB"
            },
            str(tmp_path / f"{name}.safetensors"),
        )
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, i, str(tmp_path / f"{i}.safetensors"), "safetensors", w)
            for i, w in specs
        ],
    )
    backend = d.DiffusionBackend()
    backend.load_pipeline(str(base), family_override = "z-image", transformer_quant = "off")
    state = backend._state
    pipe = state.pipe
    for layer in LAYERS:
        m = pipe.transformer.get_submodule(layer)
        codes, scale = quantize_convrot_int8_weight(m.weight.detach().float(), 16)
        weight = i8._to_int8_tensor(codes, scale, m.weight.dtype, i8._int8_tensor_api())
        m.weight = torch.nn.Parameter(weight, requires_grad = False)
    baked = d.DiffusionBackend._resolve_lora_set(ONE, family = "z-image", hf_token = None)
    lf.load_adapter(pipe, baked[0][1], baked[0][0], "z-image")
    lf.set_adapter_weights(pipe, [baked[0][0]], [1.0])
    pipe._unsloth_loras, pipe._unsloth_loras_baked = baked, True
    d._record_baked_lora_specs(pipe, ONE)
    d._record_load_lora_specs(pipe, ONE)
    assert d._pin_baked_lora_scales(pipe, "cpu") == len(LAYERS)
    object.__setattr__(state, "transformer_quant", "int8")
    monkeypatch.setattr(d, "get_diffusion_backend", lambda: backend)
    return backend


def _draw(backend, loras, **kw):
    size = dict(width = 256, height = 256, steps = 2, seed = 0)
    return np.asarray(backend.generate(prompt = "a cat", loras = loras, **size, **kw)["images"][0])


def _used(engine):
    return d._active_lora_pairs(engine._state.pipe)


BODY = {"prompt": "a cat", "seed": 0, "steps": 2}


def test_a_page_request_without_loras_keeps_the_loads(client, engine):  # noqa: F811
    size = {"width": 256, "height": 256}

    def page(**body):
        r = client.post("/api/inference/images/generate", json = {**BODY, **size, **body})
        assert r.status_code == 200, r.text
        return _used(engine), r.json()["images"][0]["loras"]

    assert page() == (ONE, ["one:1"])
    # a strength for one picture never moved the default; another LoRA must not either
    assert page(loras = [{"id": "one", "weight": 0.5}]) == ([("one", 0.5)], ["one:0.5"])
    assert page() == (ONE, ["one:1"])
    assert page(loras = [{"id": "two", "weight": 1.0}]) == (TWO, ["two:1"])
    assert page() == (ONE, ["one:1"])


def test_an_api_request_without_loras_keeps_the_loads(engine, monkeypatch):
    api, store, save = _make_client(engine)
    monkeypatch.setattr(gallery, "save", save)
    monkeypatch.setattr(gallery, "image_b64", lambda i: "QUJD" if i in store else None)

    def ask(**body):
        body = {**BODY, "size": "256x256", "response_format": "b64_json", **body}
        r = api.post("/v1/images/generations", json = body)
        assert r.status_code == 200, r.text
        return _used(engine)

    assert ask(loras = [{"id": "two", "weight": 1.0}]) == TWO
    assert ask() == ONE
    assert ask(loras = []) == []
    assert ask() == ONE


def test_the_picture_is_the_one_from_before_and_a_waiting_request_is_not_refused(engine):
    from core.inference.diffusion_families import load_lora_signature

    first = _draw(engine, ONE)
    pin = load_lora_signature(engine.status()["load_lora_specs"])
    other = _draw(engine, TWO)
    assert not np.array_equal(first, other)
    status = engine.status()
    assert status["load_lora_specs"] == [{"id": "one", "weight": 1.0}]
    # the page asks the baked set which LoRA is in the model now
    assert status["baked_lora_specs"] == [{"id": "two", "weight": 1.0}]
    assert np.array_equal(_draw(engine, ONE, expected_load_loras = pin), first)


def test_the_loads_lora_switched_off_or_out_of_the_model_is_still_the_default(engine):
    load = [{"id": "one", "weight": 1.0}]
    for change in ([], [("one", 0.0)], TWO, [("two", 0.3)], []):
        _draw(engine, change)
        assert engine.status()["load_lora_specs"] == load
    assert _used(engine) == []
    _draw(engine, ONE)
    assert _used(engine) == ONE


def test_the_chat_can_name_the_loads_lora_and_the_one_in_its_place(engine, monkeypatch):
    from core.inference import generate_image_tool as tool

    monkeypatch.setattr(dl, "list_loras", lambda **_: [])
    assert [o.id for o in tool.chat_loras(engine.status())] == ["one"]
    _draw(engine, TWO)
    assert [o.id for o in tool.chat_loras(engine.status())] == ["one", "two"]


def test_another_account_never_gets_the_lora_it_may_not_use(engine, monkeypatch):
    """The owner's private "two" goes in for one picture; Alice may use the model and "one" only."""
    from fastapi import HTTPException
    from hub.services.models import account_access

    def allowed(reference, *_a, **_k):
        if "two" in Path(str(reference)).name:
            raise HTTPException(status_code = 404, detail = "Model not found")

    monkeypatch.setattr(dl, "list_loras", lambda **_: [])
    monkeypatch.setattr(account_access, "require_model_access", allowed)
    monkeypatch.setattr(account_access, "resident_shared_with", lambda *_a: True)
    monkeypatch.setattr(gallery, "save", _make_client(engine)[2])
    monkeypatch.setattr(gallery, "image_b64", lambda i: "QUJD")
    page = "/api/inference/images/generate"
    size = {"width": 256, "height": 256}
    two = {"loras": [{"id": "two", "weight": 1.0}]}

    def owner_draws_with_two():
        with client_for(OWNER) as c:
            r = c.post(page, json = {**BODY, **size, **two})
        assert r.status_code == 200 and _used(engine) == TWO, r.text

    owner_draws_with_two()
    with client_for(ALICE) as c:
        offers = c.get("/api/inference/images/loaded-loras").json()["loras"]
        assert [o["id"] for o in offers] == ["one"]
        for path, body in (
            (page, size),
            (
                "/api/inference/images/generations",
                {"size": "256x256", "response_format": "b64_json"},
            ),
        ):
            owner_draws_with_two()
            assert c.post(path, json = {**BODY, **body, **two}).status_code == 404
            assert _used(engine) == TWO  # refused before anything changed
            r = c.post(path, json = {**BODY, **body})
            assert r.status_code == 200, r.text
            assert _used(engine) == ONE


def test_another_accounts_private_lora_is_in_the_model_without_its_name(engine, monkeypatch):
    """Alice loaded the model with "one"; the owner's private "two" goes in for one picture."""
    from core.inference import gpu_arbiter
    from fastapi import HTTPException
    from hub.services.models import account_access

    def allowed(reference, *_a, **_k):
        if "two" in Path(str(reference)).name:
            raise HTTPException(status_code = 404, detail = "Model not found")

    recipes = []
    save = _make_client(engine)[2]
    monkeypatch.setattr(account_access, "require_model_access", allowed)
    monkeypatch.setattr(gpu_arbiter, "_owner", "diffusion")
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)
    monkeypatch.setattr(gallery, "save", lambda *a, **k: recipes.append(a[1]) or save(*a, **k))
    monkeypatch.setattr(gallery, "image_b64", lambda i: "QUJD")
    size = {"width": 256, "height": 256}

    def draw(account, *loras):
        body = {**BODY, **size, "loras": [{"id": i, "weight": w} for i, w in loras]}
        with client_for(account) as c:
            r = c.post("/api/inference/images/generate", json = body)
        assert r.status_code == 200, r.text
        return recipes[-1]["baked_loras"]

    def seen(account):
        with client_for(account) as c:
            r = c.get("/api/inference/images/status")
        body = r.json()
        names, specs = body["baked_loras"], body["baked_lora_specs"]
        return names, [(s["id"], s["weight"]) for s in specs], body["lora_slots"], r.text

    draw(OWNER, *ONE)
    before = seen(ALICE)
    assert before[:3] == (["one"], ONE, 1)
    assert draw(OWNER, *TWO) == ["two"]
    assert seen(OWNER)[:3] == (["two"], TWO, 1)
    names, specs, slots, text = seen(ALICE)
    assert '"two"' not in text
    # not the LoRA of the load, and there is still one: the page has to know both
    assert (names, specs, slots) == ([HIDDEN], [(HIDDEN, 1.0)], 1)
    # switched off it stays part of the build that the recipe records
    assert draw(ALICE) == draw(BOB) == [HIDDEN]
    assert seen(ALICE)[:2] == (names, specs)
    assert draw(ALICE, *ONE) == ["one"]
    assert seen(ALICE)[:3] == before[:3]

    # the one who brought it, and everybody who may use the file, see the name
    assert draw(OWNER, *TWO) == ["two"]
    monkeypatch.setattr(account_access, "require_model_access", lambda *_a, **_k: None)
    assert seen(ALICE)[:2] == (["two"], TWO)
    assert draw(ALICE, *ONE) == ["one"] and draw(ALICE, *TWO) == ["two"]
    monkeypatch.setattr(account_access, "require_model_access", allowed)
    assert seen(ALICE)[:2] == (["two"], TWO)


def test_a_status_read_during_a_change_never_names_the_old_lora(engine, monkeypatch):
    from utils.account_context import run_as

    _draw(engine, TWO)
    check, asked = dl.hidden_loras, []

    def meanwhile(brought):
        ids = check(brought)
        if not asked:
            run_as(ALICE, _draw, engine, ONE)
        asked.append(ids)
        return ids

    monkeypatch.setattr(dl, "may_use", lambda lora_id: lora_id == "one")
    monkeypatch.setattr(dl, "hidden_loras", meanwhile)
    status = run_as(ALICE, engine.status)
    assert _used(engine) == ONE and asked[0] == {"two"}
    assert (status["baked_loras"], status["baked_lora_specs"]) == (
        [HIDDEN],
        [{"id": HIDDEN, "weight": 1.0}],
    )


def test_a_folder_that_cannot_be_read_hides_the_name(engine, monkeypatch):
    from utils.account_context import run_as

    def broken(**_):
        raise PermissionError("loras")

    monkeypatch.setattr(dl, "list_loras", broken)
    assert run_as(ALICE, engine.status)["baked_loras"] == [HIDDEN]
    assert engine.status()["baked_loras"] == ["one"]


def test_accounts_in_one_batch_do_not_record_the_leaders_lora_name(engine):
    from core.inference.image_request_batching import _Member, _split

    def batch(*owners):
        members = [_Member(owner = o, seeds = [i], **rest) for i, o in enumerate(owners)]
        return [part["baked_loras"] for part in _split(dict(result), members)]

    fields = {f.name for f in dataclasses.fields(_Member)} - {"owner", "seeds"}
    rest = {name: None for name in fields}
    _draw(engine, TWO)
    result = engine.generate(
        prompt = "a cat", loras = [], width = 256, height = 256, steps = 2, seed = 0, batch_size = 2
    )
    assert batch("owner", "owner") == [["two"], ["two"]]
    assert batch("owner", "alice") == [[HIDDEN]] * 2
    _draw(engine, ONE)
    result = engine.generate(
        prompt = "a cat", loras = [], width = 256, height = 256, steps = 2, seed = 0, batch_size = 2
    )
    assert batch("owner", "alice") == [["one"], ["one"]]


def test_a_load_over_another_accounts_model_does_not_name_its_lora(engine, monkeypatch):
    """Until the new model is in, the status still describes the owner's, which was loaded with "one"."""
    from core.inference import gpu_arbiter
    from fastapi import HTTPException
    from hub.services.models import account_access

    def refuse(*_a, **_k):
        raise HTTPException(status_code = 404, detail = "Model not found")

    monkeypatch.setattr(dl, "list_loras", lambda **_: [])
    monkeypatch.setattr(gpu_arbiter, "_owner", "diffusion")
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)

    def seen():
        with client_for(ALICE) as c:
            status = c.get("/api/inference/images/status")
            offers = c.get("/api/inference/images/loaded-loras").json()["loras"]
        return status.json()["baked_lora_specs"], [o["id"] for o in offers], status.text

    monkeypatch.setattr(account_access, "require_model_access", lambda *_a, **_k: None)
    assert seen()[:2] == ([{"id": "one", "weight": 1.0}], ["one"])
    monkeypatch.setattr(account_access, "require_model_access", refuse)
    specs, offers, text = seen()
    assert (specs, offers) == ([{"id": HIDDEN, "weight": 1.0}], [])
    assert '"one"' not in text
