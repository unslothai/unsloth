# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The full LTX-2.5 model with Lightricks' distilled LoRA: a guided pass at half size, then three unguided steps."""

from __future__ import annotations

import functools
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("gguf")
pytest.importorskip("peft")
from safetensors.torch import save_file  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.video as video_mod  # noqa: E402
import test_video_batch_ltx25 as ltx  # noqa: E402
from core.inference import video_lora, video_ltx25  # noqa: E402
from core.inference.video_ltx2 import ltx2_dev_guidance_kwargs  # noqa: E402
from test_video_backend import (  # noqa: E402, F401 - fixtures by name
    _FakePipe,
    _FakeTransformer,
    _pin_video_fetch_to_the_named_repo,
    fake_runtime,
)
from test_video_batch_ltx25 import saved  # noqa: E402, F401
from test_video_gguf_lora import _family, _pack  # noqa: E402

DISTILLED = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
SHAPE = dict(width = 128, height = 128, num_frames = 9, fps = 24)
ASK = dict(prompt = "a boat on a lake", negative_prompt = "blurry", steps = 4, guidance = 3.0, seed = 7)
REFINE = [0.909375, 0.725, 0.421875]


@pytest.fixture(autouse = True)
def _wide(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LTX25_DEV_TWO_STAGE", raising = False)
    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    real = ltx._ltx2_modules()

    def modules():
        got = types.SimpleNamespace(**vars(real))
        got.transformer = lambda **k: real.transformer(
            **{**k, "attention_head_dim": 32, "cross_attention_dim": 64}
        )
        return got

    monkeypatch.setattr(ltx, "_ltx2_modules", modules)


def _write(
    path,
    dit,
    output_layer = True,
):
    g = torch.Generator().manual_seed(3)
    state = {}
    for name, lin in dit.named_modules():
        if isinstance(lin, torch.nn.Linear) and (
            name.startswith("transformer_blocks.") or (name == "proj_out" and output_layer)
        ):
            key = f"diffusion_model.{name}"
            state[f"{key}.lora_A.weight"] = torch.randn(4, lin.in_features, generator = g) * 0.2
            state[f"{key}.lora_B.weight"] = torch.randn(lin.out_features, 4, generator = g) * 0.2
    save_file(state, str(path))
    return str(path)


def _dev(
    monkeypatch,
    files = (),
    calls = None,
):
    """A dev GGUF load as ``load_pipeline`` leaves it, with these LoRA files at strength 1."""
    backend = ltx._backend(monkeypatch, [] if calls is None else calls)
    pipe = backend._state.pipe
    pipe._unsloth_ltx25_dev = True
    video_ltx25.prepare_scheduler(pipe, dev = True)
    _pack(pipe.transformer.transformer_blocks)
    if files:
        specs = [(Path(f).name, 1.0) for f in files]
        baked = tuple((Path(f).stem, f, 1.0, None) for f in files)
        if not getattr(video_mod, "_ltx25_refines", lambda *a: True)(
            _family("ltx-2.5"), "gguf", baked
        ):
            pipe._unsloth_ltx25_upsampler = None
        video_mod.VideoBackend._bake_video_loras(
            pipe, baked, specs, fam = _family("ltx-2.5"), packed = True
        )
        video_lora.record_packed_source(pipe, ("asked",), specs, list(files))
    else:
        pipe._unsloth_ltx25_upsampler = None
    return backend


def _watch(pipe):
    seen = []

    def note(_module, _args, kwargs):
        layer = pipe.transformer.transformer_blocks[0].attn1.to_q
        on = hasattr(layer, "lora_B") and not layer.disable_adapters
        seen.append((*map(int, kwargs["hidden_states"].shape[:2]), on))

    pipe.transformer.register_forward_pre_hook(note, with_kwargs = True)
    return seen


def _render(backend, saved, video_id, **changed):
    backend.begin_generate(video_id = video_id, **SHAPE, **{**ASK, **changed})
    ltx._wait_idle(backend)
    return ltx._clip(saved, video_id)


def _by_hand(monkeypatch, path):
    """diffusers' "Stage 2 with the distilled LoRA" for LTX-2.5: one pipeline without the LoRA, one with it."""
    from core.inference.video_ltx2 import ltx23_verbatim_sigmas

    first = _dev(monkeypatch)._state.pipe
    second = _dev(monkeypatch, [path])._state.pipe
    g = torch.Generator().manual_seed(ASK["seed"])
    text = dict(prompt = ASK["prompt"], negative_prompt = ASK["negative_prompt"], generator = g)
    clip = dict(num_frames = SHAPE["num_frames"], frame_rate = float(SHAPE["fps"]), return_dict = False)
    import inspect

    guided = ltx2_dev_guidance_kwargs(
        inspect.signature(type(first).__call__).parameters, ASK["guidance"]
    )
    video, audio = first(
        **text,
        **clip,
        **{**guided, "guidance_scale": ASK["guidance"]},
        width = SHAPE["width"] // 2,
        height = SHAPE["height"] // 2,
        num_inference_steps = ASK["steps"],
        output_type = "latent",
    )
    with torch.no_grad(), ltx23_verbatim_sigmas(second):
        return second(
            **text,
            **clip,
            width = SHAPE["width"],
            height = SHAPE["height"],
            latents = second._unsloth_ltx25_upsampler(video),
            audio_latents = audio,
            sigmas = REFINE,
            noise_scale = REFINE[0],
            guidance_scale = 1.0,
            stg_scale = 0.0,
            modality_scale = 1.0,
            guidance_rescale = 0.0,
            audio_guidance_scale = 1.0,
            audio_stg_scale = 0.0,
            audio_modality_scale = 1.0,
            audio_guidance_rescale = 0.0,
            output_type = "np",
        )


def test_a_clip_is_the_makers_two_passes(monkeypatch, saved, tmp_path):  # noqa: F811
    import numpy as np

    calls = []
    path = _write(tmp_path / DISTILLED, ltx._tiny_ltx25([]).transformer)
    backend = _dev(monkeypatch, [path], calls)
    seen = _watch(backend._state.pipe)
    from core.inference import video_ltx25_fused_guidance as fused

    guided, decide = [], fused.decide
    monkeypatch.setattr(
        fused,
        "decide",
        lambda state, **k: guided.append((k["width"], k["height"])) or decide(state, **k),
    )
    frames, audio = _render(backend, saved, "studio")
    # A speed verdict for the guided pass belongs to the size it is drawn at.
    assert guided == [(SHAPE["width"] // 2, SHAPE["height"] // 2)]
    half = [(tokens, on) for _rows, tokens, on in seen[:-3]]
    full = [(rows, tokens, on) for rows, tokens, on in seen[-3:]]
    assert half and set(half) == {(full[0][1] // 4, False)}
    assert full == [(1, full[0][1], True)] * 3
    assert len(calls) == 1, "the text encoder ran again for the second pass"
    assert backend.status()["loaded"] and backend._gen.get("error") is None
    want, sound = _by_hand(monkeypatch, path)
    want = np.asarray(want)[0]
    want = (
        (want * 255).round().astype(np.int16) if want.dtype.kind == "f" else want.astype(np.int16)
    )
    assert np.abs(np.asarray(frames).astype(np.int16) - want).max() <= 1
    assert np.allclose(np.asarray(audio).squeeze(), np.asarray(sound).squeeze(), atol = 1e-4)
    # The LoRA is on again for the next clip's second pass.
    seen.clear()
    _render(backend, saved, "again")
    assert [on for *_x, on in seen] == [False] * (len(seen) - 3) + [True] * 3


def test_a_start_picture_is_held_in_both_passes(monkeypatch, saved, tmp_path):  # noqa: F811
    from test_video_batch_ltx25_i2v import RED

    monkeypatch.setattr(video_ltx25, "LTX25_FIRST_FRAME_LONG_EDGE", 128)
    path = _write(tmp_path / DISTILLED, ltx._tiny_ltx25([]).transformer)
    backend = _dev(monkeypatch, [path])
    seen, held = _watch(backend._state.pipe), []
    condition = video_ltx25.condition_pipe(backend._state.pipe)
    call = type(condition).__call__

    @functools.wraps(call)
    def noted(self, *args, **kwargs):
        held.append((kwargs["width"], kwargs["conditions"][0].strength))
        return call(self, *args, **kwargs)

    monkeypatch.setattr(type(condition), "__call__", noted)
    _render(backend, saved, "picture", first_frame = RED)
    assert held == [(64, 1.0), (128, 1.0)]
    assert [on for *_x, on in seen] == [False] * (len(seen) - 3) + [True] * 3


def test_a_failed_first_pass_leaves_the_lora_on(monkeypatch, saved, tmp_path):  # noqa: F811
    path = _write(tmp_path / DISTILLED, ltx._tiny_ltx25([]).transformer)
    backend = _dev(monkeypatch, [path])
    dit = backend._state.pipe.transformer

    def fail(*_a):
        raise RuntimeError("no more memory")

    hook = dit.transformer_blocks[1].register_forward_pre_hook(fail)
    backend.begin_generate(video_id = "failed", **SHAPE, **ASK)
    ltx._wait_idle(backend)
    hook.remove()
    assert "failed" not in saved and backend._gen["error"]
    assert not dit.transformer_blocks[0].attn1.to_q.disable_adapters


@pytest.mark.parametrize("case", ["plain", "off", "style", "named", "two", "switch"])
def test_other_dev_loads_keep_one_pass(monkeypatch, saved, tmp_path, case):  # noqa: F811
    dit = ltx._tiny_ltx25([]).transformer
    distilled = _write(tmp_path / DISTILLED, dit)
    style = _write(tmp_path / "ltx-2.5-paper-cut.safetensors", dit, output_layer = False)
    # A style LoRA trained on the distilled model leaves the output layer alone.
    named = _write(
        tmp_path / "paper-cut-ltx-2.5-distilled-lora.safetensors", dit, output_layer = False
    )
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_LTX25_DEV_TWO_STAGE", "0")
    files = dict(plain = [], style = [style], named = [named], two = [distilled, style])
    backend = _dev(monkeypatch, files.get(case, [distilled]))
    pipe = backend._state.pipe
    if case == "off":
        assert video_lora.skip_side_branch_(pipe.transformer, off = True)
        video_lora.mark_baked(pipe, (), [(DISTILLED, 0.0)])
    seen = _watch(pipe)
    _render(backend, saved, case)
    assert len({tokens for _rows, tokens, _on in seen}) == 1
    assert {on for *_x, on in seen} == {case not in ("plain", "off")}


@pytest.mark.parametrize("name", [DISTILLED, "ltx-2.5-paper-cut.safetensors", None])
def test_the_load_brings_the_upscaler_with_the_distilled_lora(
    fake_runtime, monkeypatch, tmp_path, name
):  # noqa: F811
    from core.inference import video_ltx25_qk_rope, video_ltx25_stg_gates

    monkeypatch.setattr(video_ltx25_qk_rope, "install_ltx2_fused_qk_rope", lambda *a, **k: 0)
    monkeypatch.setattr(video_ltx25_stg_gates, "install_ltx2_stg_gates", lambda *a, **k: 0)
    monkeypatch.setattr(video_mod, "apply_memory_plan", lambda *a, **k: ("none", False))
    dit = _FakeTransformer()
    monkeypatch.setattr(_FakePipe, "transformer", dit, raising = False)
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *a, **k: dit)
    refines, planned = [], []
    monkeypatch.setattr(
        video_ltx25,
        "attach_to_pipeline",
        lambda *_a, **k: refines.append((k["dev"], bool(k.get("refine")))),
    )
    fetch = video_mod.VideoBackend._predownload_base
    monkeypatch.setattr(
        video_mod.VideoBackend,
        "_predownload_base",
        lambda self, *a, **k: planned.append(k.get("ltx25_dev")) or fetch(self, *a, **k),
    )
    path = str(tmp_path / (name or "none.safetensors"))
    Path(path).write_bytes(b"factors")
    layer = "proj_out" if name == DISTILLED else "transformer_blocks.0.attn1.to_q"
    # The runtime's stand-in torch reads no safetensors header.
    monkeypatch.setattr(
        "core.inference.diffusion_lora.lora_file_keys",
        lambda source, *a: [f"diffusion_model.{layer}.lora_A.weight"],
    )
    monkeypatch.setattr(
        video_lora, "resolve", lambda specs, **k: ((Path(path).stem, path, 1.0, None),)
    )
    monkeypatch.setattr(
        video_lora,
        "bake_into_module_",
        lambda module, *a, **k: monkeypatch.setattr(
            module, video_lora.SIDE_BRANCH_ATTR, 1, raising = False
        )
        or 1,
    )
    (tmp_path / "ltx-2.5-22b-dev-Q4_K_M.gguf").write_bytes(b"weights")
    status = video_mod.VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "ltx-2.5-22b-dev-Q4_K_M.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        loras = [(name, 1.0)] if name else None,
    )
    assert status["loaded"] and status["defaults"]["steps"] == 30
    assert refines == [(True, name == DISTILLED)]
    assert set(planned) <= {name != DISTILLED}


def test_a_missing_upscaler_leaves_the_one_pass(monkeypatch):
    pipe = ltx._tiny_ltx25([])
    monkeypatch.setattr(video_ltx25, "install_remote_encode_prompt", lambda *a: None)
    loaded = dict(
        base_repo = "base", torch_dtype = None, hf_token = None, cache_dir = None, local_files_only = True
    )

    def attach(result, **kwargs):
        def load(*_a, **_k):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(video_ltx25, "load_latent_upsampler", load)
        video_ltx25.attach_to_pipeline(pipe, None, **loaded, **kwargs)
        return pipe._unsloth_ltx25_upsampler

    assert attach("upscaler", dev = True, refine = True) == "upscaler"
    assert attach("upscaler", dev = True) is None
    assert attach("upscaler", dev = False) == "upscaler"
    assert attach(OSError("no such folder"), dev = True, refine = True) is None
    with pytest.raises(OSError):
        attach(OSError("no such folder"), dev = False)


def test_the_download_plan_reads_the_name(monkeypatch):
    fam = _family("ltx-2.5")
    asked = [(f"Lightricks/LTX-2.5:loras/{DISTILLED}", 1.0)]
    assert video_mod._ltx25_refines(fam, "gguf", asked)
    assert not video_mod._ltx25_refines(fam, "pipeline", asked)
    assert not video_mod._ltx25_refines(_family("ltx-2"), "gguf", asked)
    assert not video_mod._ltx25_refines(fam, "gguf", [])
    assert video_ltx25.stage_steps(30, dev = True) == (30, 0)
    assert video_ltx25.stage_steps(30, dev = True, refine = True) == (30, 3)


def test_the_page_names_the_lora_only_where_it_helps(monkeypatch, tmp_path):
    state = lambda backend: types.SimpleNamespace(  # noqa: E731
        kind = "gguf", family = _family("ltx-2.5"), pipe = backend._state.pipe
    )
    ram = [62_000]
    monkeypatch.setattr("utils.host_memory.host_ram_capacity_mib", lambda: ram[0])
    plain = state(_dev(monkeypatch))
    name = video_ltx25.LTX25_DISTILLED_LORA
    assert video_ltx25.suggested_lora(plain) == name
    # The LoRA is large: a PC with 48 GB or less, or of unknown size, does not get the offer.
    for ram[0] in (47_000, 31_000, None):
        assert video_ltx25.suggested_lora(plain) is None
    ram[0] = 62_000
    # What the page adds is what the load refines with.
    assert video_mod._ltx25_refines(plain.family, "gguf", [(name, 1.0)])
    held = _write(tmp_path / "ltx-2.5-paper-cut.safetensors", ltx._tiny_ltx25([]).transformer)
    assert video_ltx25.suggested_lora(state(_dev(monkeypatch, [held]))) is None
    plain.kind = "pipeline"
    assert video_ltx25.suggested_lora(plain) is None
    plain.kind, plain.pipe._unsloth_ltx25_dev = "gguf", False
    assert video_ltx25.suggested_lora(plain) is None
    plain.pipe._unsloth_ltx25_dev = True
    monkeypatch.setenv("UNSLOTH_LTX25_DEV_TWO_STAGE", "0")
    assert video_ltx25.suggested_lora(plain) is None


def test_every_size_of_the_family_halves_to_a_size_the_model_takes():
    for size in _family("ltx-2.5").resolution_presets:
        assert all(side // 2 % 32 == 0 for side in size), size


def test_a_peak_of_two_passes_is_not_used_for_one(monkeypatch, tmp_path):
    path = _write(tmp_path / DISTILLED, ltx._tiny_ltx25([]).transformer)
    state = types.SimpleNamespace(kind = "gguf", pipe = _dev(monkeypatch, [path])._state.pipe)
    two = video_mod._memory_levers_key(state)
    # The next load may not find the upscaler.
    state.pipe._unsloth_ltx25_upsampler = None
    one = video_mod._memory_levers_key(state)
    assert one["loras"] == two["loras"] and one != two
