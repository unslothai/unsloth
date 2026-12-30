# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import threading
import types

import pytest

from core.inference import diffusion_hires as hires
from core.inference.diffusion_families import _FAMILIES


def _fam(name):
    return next(f for f in _FAMILIES if f.name == name)


class _Backend:
    def __init__(self, family = "z-image"):
        self._state = types.SimpleNamespace(
            family = _fam(family), offload_policy = "none", device = "cpu", repo_id = "r", base_repo = "r"
        )
        self._lock = threading.Lock()
        self._generation_cancel_lock = threading.Lock()
        self._gen = None
        self._active_generate_cancel = None
        self._active_generate_account = None

    @contextlib.contextmanager
    def _generation_slot(self, cancel):
        yield


def _generate(counter):
    from PIL import Image
    def fake_generate(backend, **kw):
        ctx = kw.pop("_hires_pass")
        if not ctx.refine:
            counter.append(dict(kw))
            if kw.get("seed") is None:
                kw["seed"] = 1000 + len(counter)
            shade = (int(kw.get("seed") or 0) * 7 + len(kw.get("prompt") or "")) % 256
            return {
                "images": [Image.new("RGB", (256, 256), (shade, 10, 20))],
                "seed": kw.get("seed"),
                "seeds": [kw.get("seed")],
                "warmup_render": len(counter) == 1,
            }
        return {"images": [ctx.source.copy()], "seed": kw["seed"], "seeds": [kw["seed"]]}

    return fake_generate


def _kw(**over):
    kw = {"prompt": "a cat", "width": 256, "height": 256, "steps": 4, "guidance": 0.0, "seed": 5}
    kw.update(over)
    return kw


def _run(backend, gen, params, kw):
    return hires.run_hires(backend, gen, params, kw)


def test_refine_only_retry_reuses_the_base_and_matches_a_fresh_render(monkeypatch):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    first = _run(b, gen, hires.HiresParams(denoise = 0.4, steps = 3), _kw())
    assert len(calls) == 1 and first["hires"]["base_reused"] is False
    outs = []
    for denoise, steps, guidance in ((0.3, 3, None), (0.6, 5, None), (0.4, 3, 2.5)):
        outs.append(
            _run(b, gen, hires.HiresParams(denoise = denoise, steps = steps, guidance = guidance), _kw())
        )
    assert len(calls) == 1, "a refine-only retry rendered the base again"
    assert all(o["hires"]["base_reused"] for o in outs)
    assert all(o["warmup_render"] is False for o in outs)
    monkeypatch.setenv("UNSLOTH_HIRES_BASE_CACHE", "0")
    fresh_calls = []
    fresh = _run(_Backend(), _generate(fresh_calls), hires.HiresParams(denoise = 0.6, steps = 5), _kw())
    assert fresh["images"][0].tobytes() == outs[1]["images"][0].tobytes()
    assert fresh["seeds"] == outs[1]["seeds"]


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 6},
        {"prompt": "a dog"},
        {"steps": 5},
        {"guidance": 1.0},
        {"negative_prompt": "blurry"},
        {"loras": [("x", 0.5)]},
        {"sampler": "euler"},
        {"width": 320},
    ],
)
def test_any_base_setting_change_renders_the_base_again(monkeypatch, change):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    p = hires.HiresParams(denoise = 0.4, steps = 3)
    _run(b, gen, p, _kw())
    out = _run(b, gen, p, _kw(**change))
    assert len(calls) == 2 and out["hires"]["base_reused"] is False


def test_no_reuse_without_a_pinned_seed_or_with_the_kill_switch(monkeypatch):
    calls = []
    gen = _generate(calls)
    b = _Backend()
    p = hires.HiresParams(denoise = 0.4, steps = 3)
    _run(b, gen, p, _kw(seed = None))
    _run(b, gen, p, _kw(seed = None))
    assert len(calls) == 2
    monkeypatch.setenv("UNSLOTH_HIRES_BASE_CACHE", "0")
    _run(b, gen, p, _kw())
    _run(b, gen, p, _kw())
    assert len(calls) == 4


def test_random_variation_seed_is_never_reused(monkeypatch):
    from core.inference.diffusion_sd_controls import SdControls

    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    p = hires.HiresParams(denoise = 0.4, steps = 3)
    for _ in range(2):
        _run(b, gen, p, _kw(sd_controls = SdControls(variation_strength = 0.3)))
    assert len(calls) == 2
    for _ in range(2):
        _run(b, gen, p, _kw(sd_controls = SdControls(variation_seed = 9, variation_strength = 0.3)))
    assert len(calls) == 3


def test_reuse_is_freed_with_the_load_and_holds_one_entry(monkeypatch):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    p = hires.HiresParams(denoise = 0.4, steps = 3)
    _run(b, gen, p, _kw(seed = 1))
    _run(b, gen, p, _kw(seed = 2))
    _run(b, gen, p, _kw(seed = 1))
    assert len(calls) == 3
    b._state = types.SimpleNamespace(
        **{k: v for k, v in vars(b._state).items() if not k.startswith("_hires")}
    )
    _run(b, gen, p, _kw(seed = 1))
    assert len(calls) == 4
    old = b._state
    assert getattr(old, "_hires_base_cache", None) is not None
    b._state = None
    assert not hasattr(b, "_hires_base_cache")


def test_a_model_switch_with_the_same_request_does_not_reuse(monkeypatch):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    p = hires.HiresParams(denoise = 0.4, steps = 3)
    _run(b, gen, p, _kw())
    b._state = types.SimpleNamespace(**{**vars(b._state), "repo_id": "other"})
    _run(b, gen, p, _kw())
    assert len(calls) == 2


def test_latent_upscaler_never_reuses(monkeypatch):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    assert (
        hires._base_cache_key(
            _kw(), types.SimpleNamespace(repo_id = "r"), hires.HiresParams(upscaler = "latent")
        )
        is None
    )


def test_reuse_is_off_for_kwargs_keyed_by_an_address(monkeypatch):
    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    key = hires._base_cache_key(
        _kw(extra = object()),
        types.SimpleNamespace(repo_id = "r"),
        hires.HiresParams(upscaler = "lanczos"),
    )
    assert key is None


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK"])
def test_lanczos_resize_without_the_rgb_copy_is_byte_identical(mode):
    from PIL import Image
    import random

    rng = random.Random(0)
    src = Image.frombytes(
        "RGB", (37, 29), bytes(rng.randrange(256) for _ in range(37 * 29 * 3))
    ).convert(mode)
    old = src.convert("RGB").resize((61, 47), Image.LANCZOS)
    rgb = src if src.mode == "RGB" else src.convert("RGB")
    new = rgb.resize((61, 47), Image.LANCZOS)
    assert old.mode == new.mode == "RGB" and old.tobytes() == new.tobytes()


def test_an_embedding_file_change_or_another_account_renders_the_base_again(monkeypatch, tmp_path):
    from core.inference import diffusion_embeddings as emb
    from utils.paths import storage_roots

    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    path = tmp_path / "goodstyle.safetensors"
    path.write_bytes(b"v1")
    entry = emb.EmbeddingEntry(id = "goodstyle", path = str(path), kind = "sdxl", vectors = 1, size_bytes = 2)
    monkeypatch.setattr(emb, "list_embeddings", lambda kind = None: [entry])
    account = [tmp_path / "a"]
    monkeypatch.setattr(storage_roots, "workspace_root", lambda: account[0])
    calls = []
    gen = _generate(calls)
    b = _Backend("sdxl")
    params = hires.HiresParams(denoise = 0.4, steps = 3, upscaler = "lanczos")
    kw = _kw(prompt = "a cat, goodstyle")
    _run(b, gen, params, kw)
    assert _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 1
    path.write_bytes(b"version2")
    assert not _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 2
    account[0] = tmp_path / "b"
    assert not _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 3
    _run(b, gen, params, _kw())
    assert _run(b, gen, params, _kw())["hires"]["base_reused"] and len(calls) == 4


def test_a_replaced_lora_file_renders_the_base_again(monkeypatch, tmp_path):
    from core.inference.diffusion_lora import file_stamp

    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    on, off = tmp_path / "style.safetensors", tmp_path / "off.safetensors"
    on.write_bytes(b"v1")
    off.write_bytes(b"v1")
    calls = []
    draw = _generate(calls)
    b = _Backend()
    b._state.pipe = types.SimpleNamespace()

    def gen(backend, **kw):
        b._state.pipe._unsloth_loras = (("style", str(on), 1.0), ("off", str(off), 0.0))
        b._state.pipe._unsloth_lora_file_sigs = {str(p): file_stamp(p) for p in (on, off)}
        return draw(backend, **kw)

    params = hires.HiresParams(denoise = 0.4, steps = 3, upscaler = "lanczos")
    kw = _kw(loras = [("style", 1.0)])
    _run(b, gen, params, kw)
    off.write_bytes(b"version2")
    assert _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 1
    on.write_bytes(b"version2")
    assert not _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 2
    assert _run(b, gen, params, kw)["hires"]["base_reused"] and len(calls) == 2


def test_a_base_cache_hit_still_honours_the_queued_checkpoint_pin(monkeypatch):
    from core.inference.diffusion_families import DiffusionModelReplacedError, pin_checkpoint

    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    b._state.gguf_filename = "model-Q8_0.gguf"
    # Upscale-only: no refine pass calls generate(), so nothing else checks the pin.
    p = hires.HiresParams(denoise = 0.0, upscaler = "lanczos")
    _run(b, gen, p, _kw())
    assert len(calls) == 1
    # Admitted for another quant of the same repo: the resident Q8 base must not be served.
    with pin_checkpoint("model-Q4_K_M.gguf"):
        with pytest.raises(DiffusionModelReplacedError):
            _run(b, gen, p, _kw())
    # The matching pin still reuses the base with no extra render.
    with pin_checkpoint("model-Q8_0.gguf"):
        out = _run(b, gen, p, _kw())
    assert out["hires"]["base_reused"] is True and len(calls) == 1


def test_a_base_cache_hit_checks_the_pin_under_the_engine_lock(monkeypatch):
    from core.inference import diffusion_families as fams

    monkeypatch.delenv("UNSLOTH_HIRES_BASE_CACHE", raising = False)
    calls = []
    gen = _generate(calls)
    b = _Backend()
    b._state.gguf_filename = "m.gguf"
    p = hires.HiresParams(denoise = 0.0, upscaler = "lanczos")
    _run(b, gen, p, _kw())
    checked = []
    real = fams.require_pinned_checkpoint
    monkeypatch.setattr(
        fams,
        "require_pinned_checkpoint",
        lambda loaded_id, filename: (checked.append(b._lock.locked()), real(loaded_id, filename)),
    )
    with fams.pin_checkpoint("m.gguf"):
        out = _run(b, gen, p, _kw())
    assert out["hires"]["base_reused"] is True and checked == [True]
